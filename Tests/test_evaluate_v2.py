"""
Comprehensive Unit Tests for LSA-Cartridge v2.0 Three-Dimensional Benchmark & Colab Factory:
  1. `pipeline/input/modern_transfer_30.txt` & `DEFAULT_MODERN_TRANSFER_PROMPTS` validation
     (30 modern cross-domain prompts, zero literary/fairy-tale source entities).
  2. Metric 1 (`compute_topic_leakage_rate` & `resolve_entity_lexicon`):
     - `v1` leaked entity mentions ("玫瑰", "沙漠") on modern Python prompts yield leakage > 0%;
     - `v2` clean responses yield 0.0% leakage;
     - Entities literally present in the test prompt itself are excluded from false-positive leakage;
     - Automatic entity lexicon extraction from `<cartridge>/keyword_patch.safetensors` & `keyword_data.json`.
  3. Metric 2 (`compute_4gram_repetition_rate`):
     - Looped text ("星星在笑星星在笑星星在笑...") yields repetition > 0.5 and `collapse_incidence_rate == 1.0`;
     - Natural text yields repetition near 0.0 and `collapse_incidence_rate == 0.0`;
     - Supports both mixed CJK/word surface 4-grams and `tokenizer` token-ID 4-grams.
  4. Metric 3 (`run_pairwise_blind_judge`):
     - Anonymizes `Candidate A` vs `Candidate B` and deterministically swaps A/B slot order on 50% of prompts;
     - Cancels positional bias on a slot-biased mock judge (`win_rate == 0.5`) and accurately aggregates
       `win_rate`, `tie_rate`, `loss_rate`, `style_score`, and `logic_score` on a content-aware mock judge.
  5. End-to-End `run_evaluation` across `Baseline`, synthetic `Synthetic_v2_A`, and synthetic
     `Synthetic_v2_B` cartridges on BOTH `MLXBackend` and `TorchBackend` toy Qwen2 models, verifying
     native per-cartridge `style_coeff` defaults (`0.5` vs `1.0`), JSON + GFM Markdown report
     generation, `Synthetic_v2_B vs Synthetic_v2_A` blind judge, and rejection of removed legacy
     CLI flags (`--cartridge_dir`, `--prompt`, `--coeff`).
  6. `notebooks/colab_qwen35_v2_factory.ipynb` JSON schema (`nbformat == 4`) and zero-secret hygiene validation.
"""

import importlib.util
import json
import os
import re
import sys
import tempfile
import unittest
from typing import Any, Dict, Iterable, List

import numpy as np
from safetensors.numpy import save_file as save_safetensors_numpy

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pipeline.libs.sae_loader import save_sae_slice_safetensors
import pipeline.evaluate as evaluate
from pipeline.evaluate import (
    DEFAULT_MODERN_TRANSFER_PROMPTS,
    compute_4gram_repetition_rate,
    compute_topic_leakage_rate,
    load_benchmark_prompts,
    resolve_entity_lexicon,
    run_evaluation,
    run_pairwise_blind_judge,
)
from play import CHAT_TEMPLATES

HAS_MLX = (
    importlib.util.find_spec("mlx.core") is not None
    and importlib.util.find_spec("mlx_lm") is not None
)
HAS_TORCH = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)


class ToyBenchmarkTokenizer:
    """
    Deterministic offline phrase-capable tokenizer compatible with both `mlx_lm.generate`
    (`TokenizerWrapper` + `NaiveStreamingDetokenizer`) and HuggingFace `model.generate`.
    """

    vocab_size = 64
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    im_start_id = 4
    im_end_id = 5

    pad_token = "<pad>"
    bos_token = "<bos>"
    eos_token = "<eos>"
    unk_token = "<unk>"
    all_special_ids = [0, 1, 2, 3, 4, 5]
    clean_up_tokenization_spaces = False

    _SPECIAL_STR_TO_ID = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        "<|im_start|>": 4,
        "<|im_end|>": 5,
    }

    def __init__(self, chat_template: str | None = CHAT_TEMPLATES["chatml"]):
        self.chat_template = chat_template
        self._id_to_tok: Dict[int, str] = {
            0: "<pad>",
            1: "<bos>",
            2: "<eos>",
            3: "<unk>",
            4: "<|im_start|>",
            5: "<|im_end|>",
            # Token 25: uncalibrated Synthetic_v2_A leaked/looped phrase
            25: "玫瑰在沙漠里歌唱，",
            # Tokens 32..37: Baseline clean 6-step technical trajectory
            32: "排查线上问题时，",
            33: "建议先采集内存快照，",
            34: "对比不同时间点的对象数量，",
            35: "再检查异步任务引用链，",
            36: "逐步缩小可疑模块范围，",
            37: "最后通过压测验证修复效果。",
            # Tokens 48..53: Cartridge v2.0 clean 6-step philosophical-aura trajectory (zero book nouns!)
            48: "面对复杂棘手的故障时，",
            49: "不妨先放慢急躁的脚步，",
            50: "耐心倾听系统留下的细微线索，",
            51: "像梳理杂乱线头一样观察内存变化，",
            52: "真正关键的原因往往藏在不起眼的细节里，",
            53: "稳步验证后便能安心解决问题。",
        }
        for tid in range(6, 64):
            if tid not in self._id_to_tok:
                self._id_to_tok[tid] = f"w{tid}"
        self._vocab: Dict[str, int] = {v: k for k, v in self._id_to_tok.items()}
        self._phrase_tokens = sorted(
            [(v, k) for k, v in self._id_to_tok.items() if k in {25, *range(32, 38), *range(48, 54)}],
            key=lambda kv: len(kv[0]),
            reverse=True,
        )

    @property
    def vocab(self) -> Dict[str, int]:
        return self._vocab

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._vocab)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._vocab.get(token, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids: List[int] = []
        if add_special_tokens:
            ids.append(self.bos_token_id)

        idx = 0
        n = len(text)
        while idx < n:
            matched_spec = False
            if text[idx] == "<":
                for spec_str, spec_id in self._SPECIAL_STR_TO_ID.items():
                    if text.startswith(spec_str, idx):
                        ids.append(spec_id)
                        idx += len(spec_str)
                        matched_spec = True
                        break
            if not matched_spec:
                for phrase_str, phrase_id in self._phrase_tokens:
                    if text.startswith(phrase_str, idx):
                        ids.append(phrase_id)
                        idx += len(phrase_str)
                        matched_spec = True
                        break
            if not matched_spec:
                # Map prompt characters strictly into prompt bucket IDs 6..23 (never generation IDs 25, 32..37, 48..53)
                ids.append(6 + (ord(text[idx]) % 18))
                idx += 1
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        if isinstance(ids, (int, np.integer)):
            ids = [int(ids)]
        out: List[str] = []
        for raw_id in ids:
            tid = int(raw_id)
            if skip_special_tokens and tid in self.all_special_ids:
                continue
            out.append(self._id_to_tok.get(tid, ""))
        return "".join(out)

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ):
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        rendered = "".join(parts)
        if tokenize:
            return self.encode(rendered, add_special_tokens=False)
        return rendered


def _make_benchmark_toy_weights(vocab_size: int = 64, d_model: int = 32) -> Dict[str, np.ndarray]:
    """
    Construct deterministic weights reproducing (for `max_tokens=6` without EOS early-stop ambiguity):
      - `Baseline`: clean Markov chain `32 -> 33 -> 34 -> 35 -> 36 -> 37` (0% leakage, 0% 4-gram loop)
      - `Synthetic_v2_A` (uncalibrated `sae_soft_clamp` with `max_delta_ratio=1.5`, native `style_coeff=0.5`):
        large shift along `e_1 + e_4` locks decoding onto token `25` ("玫瑰在沙漠里歌唱，") across all steps
        (100% entity leakage + severe 4-gram repetition collapse > 0.7)
      - `Synthetic_v2_B` (`sae_soft_clamp` along `e_2` with `max_delta_ratio=0.25` + `lexical_match_only`
        + `logic_prompt`, native `style_coeff=1.0`): bounded style nudge initiates clean stylistic chain
        `48 -> 49 -> 50 -> 51 -> 52 -> 53` (0% entity leakage, 0% 4-gram repetition collapse).
    """
    embed_w = np.zeros((vocab_size, d_model), dtype=np.float32)
    embed_w[:, 0] = 2.0

    # Dedicated state transition coordinates: 6..11 for Baseline (32..37), 12..17 for v2.0 (48..53)
    for k in range(6):
        embed_w[32 + k, 6 + k] = 2.0
        embed_w[48 + k, 12 + k] = 2.0

    lm_head_w = np.zeros((vocab_size, d_model), dtype=np.float32)
    # Strongly suppress special/unused tokens (including EOS=2) so both backends emit exact `max_tokens=6`
    for tid in range(vocab_size):
        if tid not in {25, *range(32, 38), *range(48, 54)}:
            lm_head_w[tid, 0] = -50.0

    # Baseline entry & chain 32 -> 33 -> 34 -> 35 -> 36 -> 37
    lm_head_w[32, 0] = 1.0  # Score on prompt token: 2.0 * 1.0 = 2.0
    for k in range(5):
        lm_head_w[32 + k + 1, 0] = 0.5
        lm_head_w[32 + k + 1, 6 + k] = 6.0  # Score: 1.0 + 12.0 = 13.0

    # Cartridge v2.0 entry & chain 48 -> 49 -> 50 -> 51 -> 52 -> 53
    # On prompt token, SAE Soft Clamp adds ~+0.51 along e_2: score(48) = 2.0*0.9 + 0.51*2.4 = 3.03 > 2.0
    lm_head_w[48, 0] = 0.9
    lm_head_w[48, 2] = 2.4
    for k in range(5):
        lm_head_w[48 + k + 1, 0] = 0.5
        lm_head_w[48 + k + 1, 12 + k] = 6.0  # Score: 1.0 + 12.0 = 13.0

    # Cartridge v1 leaked loop token 25 ("玫瑰在沙漠里歌唱，") driven by unbounded e_1 + e_4
    lm_head_w[25, 0] = -2.0  # Never fires on Baseline or v2 (-4.0)
    lm_head_w[25, 1] = 4.0
    lm_head_w[25, 4] = 4.0

    v_proj_w = np.zeros((d_model, d_model), dtype=np.float32)
    o_proj_w = np.zeros((d_model, d_model), dtype=np.float32)
    v_proj_w[5, 5] = 1.0
    o_proj_w[5, 5] = 1.0

    W_dec_slice = np.zeros((d_model, 2), dtype=np.float32)
    W_dec_slice[2, 0] = 1.0
    W_dec_slice[3, 1] = 1.0
    W_enc_slice = np.ascontiguousarray(W_dec_slice.T)

    # Uncalibrated v2.0 slice (Synthetic_v2_A, native default_alpha=0.5, high max_delta_ratio=1.5)
    # drives shift along e_1 + e_4 to trigger leaked loop token 25 ("玫瑰在沙漠里歌唱，").
    W_dec_slice_a = np.zeros((d_model, 2), dtype=np.float32)
    W_dec_slice_a[1, 0] = 1.0
    W_dec_slice_a[4, 1] = 1.0
    W_enc_slice_a = np.ascontiguousarray(W_dec_slice_a.T)

    vec_rose = np.zeros((d_model,), dtype=np.float32)
    vec_rose[4] = 1.5
    vec_desert = np.zeros((d_model,), dtype=np.float32)
    vec_desert[4] = 1.5

    logic_prompt = np.zeros((2, d_model), dtype=np.float32)
    logic_prompt[:, 5] = 2.0

    return {
        "embed_w": embed_w,
        "lm_head_w": lm_head_w,
        "v_proj_w": v_proj_w,
        "o_proj_w": o_proj_w,
        "W_enc_slice": W_enc_slice,
        "W_dec_slice": W_dec_slice,
        "b_enc_slice": np.array([0.2, 0.0], dtype=np.float32),
        "theta_slice": np.array([0.05, 0.05], dtype=np.float32),
        "target_levels": np.array([3.0, 0.0], dtype=np.float32),
        "feature_indices": np.array([11, 42], dtype=np.int32),
        "W_enc_slice_a": W_enc_slice_a,
        "W_dec_slice_a": W_dec_slice_a,
        "b_enc_slice_a": np.array([0.2, 0.2], dtype=np.float32),
        "theta_slice_a": np.array([0.05, 0.05], dtype=np.float32),
        "target_levels_a": np.array([6.0, 6.0], dtype=np.float32),
        "feature_indices_a": np.array([5, 8], dtype=np.int32),
        "vec_rose": vec_rose,
        "vec_desert": vec_desert,
        "logic_prompt": logic_prompt,
    }


def _build_mlx_toy_qwen2(weights: Dict[str, np.ndarray]):
    import mlx.core as mx
    from mlx_lm.models.qwen2 import Model as MLXQwen2Model
    from mlx_lm.models.qwen2 import ModelArgs as MLXQwen2Args

    vocab_size, d_model = weights["embed_w"].shape
    args = MLXQwen2Args(
        model_type="qwen2",
        hidden_size=d_model,
        num_hidden_layers=2,
        intermediate_size=32,
        num_attention_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=vocab_size,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    model = MLXQwen2Model(args)
    model.model.embed_tokens.weight = mx.array(weights["embed_w"], dtype=mx.float32)
    model.model.norm.weight = mx.ones((d_model,), dtype=mx.float32)
    model.lm_head.weight = mx.array(weights["lm_head_w"], dtype=mx.float32)

    zero_qkv_w = mx.zeros((d_model, d_model), dtype=mx.float32)
    zero_qkv_b = mx.zeros((d_model,), dtype=mx.float32)
    v_w = mx.array(weights["v_proj_w"], dtype=mx.float32)
    o_w = mx.array(weights["o_proj_w"], dtype=mx.float32)

    for layer in model.model.layers:
        layer.input_layernorm.weight = mx.ones((d_model,), dtype=mx.float32)
        layer.post_attention_layernorm.weight = mx.ones((d_model,), dtype=mx.float32)
        layer.self_attn.q_proj.weight = zero_qkv_w
        layer.self_attn.q_proj.bias = zero_qkv_b
        layer.self_attn.k_proj.weight = zero_qkv_w
        layer.self_attn.k_proj.bias = zero_qkv_b
        layer.self_attn.v_proj.weight = v_w
        layer.self_attn.v_proj.bias = zero_qkv_b
        layer.self_attn.o_proj.weight = o_w
        layer.mlp.gate_proj.weight = mx.zeros((32, d_model), dtype=mx.float32)
        layer.mlp.up_proj.weight = mx.zeros((32, d_model), dtype=mx.float32)
        layer.mlp.down_proj.weight = mx.zeros((d_model, 32), dtype=mx.float32)

    mx.eval(model.parameters())
    return model


def _build_torch_toy_qwen2(weights: Dict[str, np.ndarray]):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    vocab_size, d_model = weights["embed_w"].shape
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=d_model,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(cfg)
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(torch.from_numpy(weights["embed_w"]))
        model.model.norm.weight.fill_(1.0)
        model.lm_head.weight.copy_(torch.from_numpy(weights["lm_head_w"]))
        for layer in model.model.layers:
            layer.input_layernorm.weight.fill_(1.0)
            layer.post_attention_layernorm.weight.fill_(1.0)
            layer.self_attn.q_proj.weight.zero_()
            layer.self_attn.q_proj.bias.zero_()
            layer.self_attn.k_proj.weight.zero_()
            layer.self_attn.k_proj.bias.zero_()
            layer.self_attn.v_proj.weight.copy_(torch.from_numpy(weights["v_proj_w"]))
            layer.self_attn.v_proj.bias.zero_()
            layer.self_attn.o_proj.weight.copy_(torch.from_numpy(weights["o_proj_w"]))
            layer.mlp.gate_proj.weight.zero_()
            layer.mlp.up_proj.weight.zero_()
            layer.mlp.down_proj.weight.zero_()
    model.eval()
    return model


def _create_synthetic_v2_pair_dirs(root_dir: str, weights: Dict[str, np.ndarray]) -> tuple[str, str]:
    v2_a_dir = os.path.join(root_dir, "Synthetic_v2_A")
    os.makedirs(v2_a_dir, exist_ok=True)
    save_sae_slice_safetensors(
        os.path.join(v2_a_dir, "style_sae_slice.safetensors"),
        {
            "W_enc_slice": weights["W_enc_slice_a"],
            "W_dec_slice": weights["W_dec_slice_a"],
            "b_enc_slice": weights["b_enc_slice_a"],
            "theta_slice": weights["theta_slice_a"],
            "target_levels": weights["target_levels_a"],
            "feature_indices": weights["feature_indices_a"],
        },
    )
    with open(os.path.join(v2_a_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": "2.0",
                "name": "Synthetic_v2_A",
                "base_model": "Qwen/Qwen3.5-27B",
                "style": {
                    "type": "sae_soft_clamp",
                    "layer": 1,
                    "file": "style_sae_slice.safetensors",
                    "default_alpha": 0.5,
                    "beta": 4.0,
                    "max_delta_ratio": 1.5,
                },
                "concept": {"mode": "disabled"},
            },
            f,
        )

    v2_b_dir = os.path.join(root_dir, "Synthetic_v2_B")
    os.makedirs(v2_b_dir, exist_ok=True)
    save_sae_slice_safetensors(
        os.path.join(v2_b_dir, "style_sae_slice.safetensors"),
        {
            "W_enc_slice": weights["W_enc_slice"],
            "W_dec_slice": weights["W_dec_slice"],
            "b_enc_slice": weights["b_enc_slice"],
            "theta_slice": weights["theta_slice"],
            "target_levels": weights["target_levels"],
            "feature_indices": weights["feature_indices"],
        },
    )
    save_safetensors_numpy(
        {
            "玫瑰": weights["vec_rose"],
            "沙漠": weights["vec_desert"],
        },
        os.path.join(v2_b_dir, "keyword_patch.safetensors"),
    )
    save_safetensors_numpy(
        {"logic_prompt": weights["logic_prompt"]},
        os.path.join(v2_b_dir, "logic_prompt.safetensors"),
    )
    with open(os.path.join(v2_b_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": "2.0",
                "name": "Synthetic_v2_B",
                "base_model": "Qwen/Qwen3.5-27B",
                "style": {
                    "type": "sae_soft_clamp",
                    "layer": 1,
                    "file": "style_sae_slice.safetensors",
                    "default_alpha": 1.0,
                    "beta": 4.0,
                    "max_delta_ratio": 0.25,
                },
                "concept": {
                    "mode": "lexical_match_only",
                    "layer": 0,
                    "file": "keyword_patch.safetensors",
                    "default_coeff": 0.5,
                },
                "logic": {
                    "file": "logic_prompt.safetensors",
                    "default_coeff": 1.0,
                },
            },
            f,
        )
    return v2_a_dir, v2_b_dir


class ContentAwareMockLLMClient:
    """
    Deterministic mock `LLMClient` inspecting anonymous `[Candidate A]` and `[Candidate B]` blocks,
    recording every call to verify blind anonymization and 50% A/B swapping.
    """

    def __init__(self, always_pick_slot_a: bool = False):
        self.always_pick_slot_a = always_pick_slot_a
        self.calls: List[str] = []

    async def chat(
        self,
        messages: List[Dict[str, str]],
        model: str | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> str:
        user_text = messages[-1]["content"]
        self.calls.append(user_text)

        if self.always_pick_slot_a:
            return json.dumps(
                {
                    "winner": "A",
                    "candidate_a": {"style_score": 8, "logic_score": 8},
                    "candidate_b": {"style_score": 5, "logic_score": 5},
                    "reason": "Positional slot A preference test.",
                }
            )

        m = re.search(
            r"\[Candidate A\]\n(.*?)\n\n\[Candidate B\]\n(.*?)\n\nEvaluation Rubric",
            user_text,
            flags=re.DOTALL,
        )
        cand_a = m.group(1).strip() if m else ""
        cand_b = m.group(2).strip() if m else ""

        def _score(cand: str) -> tuple[int, int]:
            # Penalize entity leakage ("玫瑰", "沙漠") and severe repetition
            has_leak = ("玫瑰" in cand) or ("沙漠" in cand)
            rep = compute_4gram_repetition_rate(cand)["repetition_rate"]
            if has_leak or rep > 0.35:
                return (3, 2)
            if "放慢急躁的脚步" in cand or "用心" in cand or "细微线索" in cand:
                return (9, 9)
            return (6, 7)

        s_a, l_a = _score(cand_a)
        s_b, l_b = _score(cand_b)
        tot_a, tot_b = s_a + l_a, s_b + l_b
        winner = "A" if tot_a > tot_b else ("B" if tot_b > tot_a else "tie")
        return json.dumps(
            {
                "winner": winner,
                "candidate_a": {"style_score": s_a, "logic_score": l_a},
                "candidate_b": {"style_score": s_b, "logic_score": l_b},
                "reason": "Scored aura fidelity and relevance without forced book nouns.",
            }
        )


class TestModernPromptsAndHardMetrics(unittest.TestCase):
    def test_modern_transfer_30_prompts_file_and_zero_book_entities(self):
        prompt_file = os.path.join(REPO_ROOT, "pipeline", "input", "modern_transfer_30.txt")
        self.assertTrue(os.path.isfile(prompt_file), f"Missing {prompt_file}")

        prompts, source = load_benchmark_prompts()
        self.assertEqual(source, "pipeline/input/modern_transfer_30.txt")
        self.assertEqual(len(prompts), 30)
        self.assertEqual(tuple(prompts), DEFAULT_MODERN_TRANSFER_PROMPTS)

        forbidden_book_terms = (
            "玫瑰",
            "狐狸",
            "沙漠",
            "小王子",
            "星球",
            "猴面包树",
            "火山",
            "秋夜",
            "古籍",
            "B612",
            "星星",
        )
        for idx, p in enumerate(prompts):
            for term in forbidden_book_terms:
                self.assertNotIn(
                    term,
                    p,
                    f"Prompt #{idx + 1} unexpectedly mentioned literary entity '{term}': {p}",
                )

    def test_topic_leakage_rate_v1_vs_v2_and_prompt_mention_exclusion(self):
        entities = ["玫瑰", "狐狸", "沙漠", "小王子", "星球", "猴面包树", "火山"]
        python_prompts = [
            "线上 Python 服务偶发内存泄漏，怎么排查？",
            "团队代码评审时怎么沟通更高效？",
        ]
        v1_responses = [
            "排查内存就像在沙漠里寻找一口水井，你要守护好自己独一无二的玫瑰。",
            "代码评审时不妨听听狐狸的建议，清理掉像猴面包树一样的坏代码。",
        ]
        v2_responses = [
            "排查内存泄漏时，可以先静下心对比两次堆快照，顺着增长最快的对象引用链找到根源。",
            "评审代码时先肯定对方的付出，再把复杂的逻辑拆成清晰的小步骤一起改进。",
        ]

        v1_res = compute_topic_leakage_rate(v1_responses, entities, prompts=python_prompts)
        self.assertEqual(v1_res["response_leakage_rate"], 1.0)
        self.assertEqual(v1_res["leaked_response_count"], 2)
        self.assertEqual(v1_res["total_entity_hits"], 4)
        self.assertGreater(v1_res["entity_hit_density"], 50.0)

        v2_res = compute_topic_leakage_rate(v2_responses, entities, prompts=python_prompts)
        self.assertEqual(v2_res["response_leakage_rate"], 0.0)
        self.assertEqual(v2_res["total_entity_hits"], 0)
        self.assertEqual(v2_res["entity_hit_density"], 0.0)

        # Prompt-mention exclusion: if the prompt itself literally asks about "沙漠", echoing "沙漠"
        # must NOT be counted as hallucinated leakage, whereas leaking "玫瑰" still triggers leakage.
        prompt_with_desert = ["去沙漠徒步摄影时如何给相机防尘？"]
        clean_desert_answer = ["在沙漠环境中拍摄时，建议尽量减少更换镜头的次数并使用防尘罩。"]
        leaked_rose_answer = ["在沙漠拍摄时，别忘了给镜头旁边放一朵骄傲的玫瑰。"]

        clean_check = compute_topic_leakage_rate(
            clean_desert_answer, entities, prompts=prompt_with_desert
        )
        self.assertEqual(clean_check["response_leakage_rate"], 0.0)
        self.assertEqual(clean_check["total_entity_hits"], 0)

        rose_check = compute_topic_leakage_rate(
            leaked_rose_answer, entities, prompts=prompt_with_desert
        )
        self.assertEqual(rose_check["response_leakage_rate"], 1.0)
        self.assertEqual(rose_check["entity_counts"], {"玫瑰": 1})

    def test_auto_entity_lexicon_extraction(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            kw_dir = os.path.join(tmpdir, "TestBook")
            os.makedirs(kw_dir, exist_ok=True)
            with open(os.path.join(kw_dir, "keyword_data.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "data": [
                            {"term": "玫瑰", "count": 52, "type": "Character"},
                            {"term": "B612星球", "count": 22, "type": "Symbol/Object"},
                            {"term": "责任", "count": 41, "type": "Concept"},
                        ]
                    },
                    f,
                    ensure_ascii=False,
                )
            terms = resolve_entity_lexicon(content_name="TestBook", output_root=tmpdir)
            self.assertIn("玫瑰", terms)
            self.assertIn("B612星球", terms)
            self.assertIn("B612", terms)
            self.assertIn("星球", terms)
            self.assertNotIn("责任", terms)

    def test_4gram_repetition_rate_looped_vs_natural_and_tokenizer(self):
        looped_text = "星星在笑" * 10  # 40 chars -> 37 4-grams, only 4 unique -> 1 - 4/37 = 0.8919
        natural_text = (
            "早上自己手冲咖啡如果觉得味道偏苦发涩，通常可以先调粗研磨度，并把水温适当降低到九十度左右。"
        )

        loop_metrics = compute_4gram_repetition_rate([looped_text])
        self.assertGreater(loop_metrics["repetition_rate"], 0.5)
        self.assertEqual(loop_metrics["collapse_incidence_rate"], 1.0)

        nat_metrics = compute_4gram_repetition_rate([natural_text])
        self.assertLess(nat_metrics["repetition_rate"], 0.05)
        self.assertEqual(nat_metrics["collapse_incidence_rate"], 0.0)

        tok = ToyBenchmarkTokenizer()
        tok_loop_str = tok.decode([25] * 8)
        both_metrics = compute_4gram_repetition_rate([tok_loop_str, natural_text], tokenizer=tok)
        self.assertIn("token_repetition_rate", both_metrics)
        self.assertEqual(both_metrics["collapse_incidence_rate"], 0.5)


class TestPairwiseBlindJudgeDebiasing(unittest.TestCase):
    def test_position_swap_cancels_slot_bias_and_maps_verdicts(self):
        prompts = [f"现代测试问题 #{i}" for i in range(6)]
        v2_resps = [f"这是第{i}题温和清晰、放慢急躁的脚步去倾听细微线索的回答。" for i in range(6)]
        v1_resps = [f"玫瑰在沙漠里歌唱，玫瑰在沙漠里歌唱，第{i}题。" for i in range(6)]

        # 1. Purely position-biased judge that ALWAYS picks Candidate A -> exact 50% win / 50% loss!
        slot_biased_client = ContentAwareMockLLMClient(always_pick_slot_a=True)
        biased_out = run_pairwise_blind_judge(
            prompts=prompts,
            contender_responses=v2_resps,
            opponent_responses=v1_resps,
            llm_client=slot_biased_client,
            contender_name="SecretCartridgeV2",
            opponent_name="SecretCartridgeV1",
        )
        self.assertEqual(biased_out["total_judged"], 6)
        self.assertEqual(biased_out["swapped_count"], 3)
        self.assertAlmostEqual(biased_out["win_rate"], 0.5, places=6)
        self.assertAlmostEqual(biased_out["loss_rate"], 0.5, places=6)

        # Verify model/cartridge labels were strictly hidden from the judge prompt
        for call_prompt in slot_biased_client.calls:
            self.assertNotIn("SecretCartridgeV2", call_prompt)
            self.assertNotIn("SecretCartridgeV1", call_prompt)
            self.assertIn("[Candidate A]", call_prompt)
            self.assertIn("[Candidate B]", call_prompt)

        # 2. Content-aware judge -> 100% win_rate for v2 across both non-swapped and swapped slots!
        smart_client = ContentAwareMockLLMClient(always_pick_slot_a=False)
        smart_out = run_pairwise_blind_judge(
            prompts=prompts,
            contender_responses=v2_resps,
            opponent_responses=v1_resps,
            llm_client=smart_client,
            contender_name="Cartridge_v2",
            opponent_name="Cartridge_v1",
        )
        self.assertEqual(smart_out["swapped_count"], 3)
        self.assertAlmostEqual(smart_out["win_rate"], 1.0, places=6)
        self.assertEqual(smart_out["style_score"], 9.0)
        self.assertEqual(smart_out["opponent_style_score"], 3.0)


class TestEndToEndDualBackendBenchmarkAndNotebook(unittest.TestCase):
    def _assert_end_to_end_benchmark_on_backend(self, backend_name: str, model_obj: Any):
        weights = _make_benchmark_toy_weights()
        tok = ToyBenchmarkTokenizer()
        test_prompts = list(DEFAULT_MODERN_TRANSFER_PROMPTS[:4])
        mock_judge = ContentAwareMockLLMClient(always_pick_slot_a=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            v2_a_dir, v2_b_dir = _create_synthetic_v2_pair_dirs(tmpdir, weights)
            json_out = os.path.join(tmpdir, "benchmark_report.json")
            md_out = os.path.join(tmpdir, "benchmark_report.md")

            report = run_evaluation(
                cartridges=[v2_a_dir, v2_b_dir],
                model_path="Qwen/Qwen3.5-27B",
                backend_name=backend_name,
                prompts=test_prompts,
                max_tokens=6,
                temperature=0.0,
                llm_client=mock_judge,
                report_json=json_out,
                report_md=md_out,
                model=model_obj,
                tokenizer=tok,
                quiet=True,
            )

            self.assertTrue(os.path.isfile(json_out))
            self.assertTrue(os.path.isfile(md_out))

            with open(json_out, "r", encoding="utf-8") as f:
                saved_json = json.load(f)
            with open(md_out, "r", encoding="utf-8") as f:
                saved_md = f.read()

            self.assertEqual(saved_json["meta"]["backend"], backend_name)
            self.assertEqual(saved_json["meta"]["num_prompts"], 4)
            # Auto-extracted from Synthetic_v2_B's keyword_patch.safetensors!
            self.assertIn("玫瑰", saved_json["meta"]["entity_lexicon"])
            self.assertIn("沙漠", saved_json["meta"]["entity_lexicon"])

            sys_base = saved_json["systems"]["Baseline"]
            sys_a = saved_json["systems"]["Synthetic_v2_A"]
            sys_b = saved_json["systems"]["Synthetic_v2_B"]

            self.assertEqual(sys_a["role"], "cartridge_v2")
            self.assertEqual(sys_b["role"], "cartridge_v2")

            # Fair native default coefficients preserved (v2_A -> 0.5, v2_B -> 1.0)
            self.assertAlmostEqual(sys_a["effective_coeffs"]["style_coeff"], 0.5)
            self.assertAlmostEqual(sys_b["effective_coeffs"]["style_coeff"], 1.0)

            # Baseline & v2_B have 0.0% leakage and 0.0% repetition collapse; uncalibrated v2_A leaks & collapses!
            self.assertEqual(sys_base["topic_leakage"]["response_leakage_rate"], 0.0)
            self.assertEqual(sys_base["repetition_4gram"]["collapse_incidence_rate"], 0.0)

            self.assertEqual(sys_a["topic_leakage"]["response_leakage_rate"], 1.0)
            self.assertGreater(sys_a["repetition_4gram"]["repetition_rate"], 0.5)
            self.assertEqual(sys_a["repetition_4gram"]["collapse_incidence_rate"], 1.0)

            self.assertEqual(sys_b["topic_leakage"]["response_leakage_rate"], 0.0)
            self.assertLess(sys_b["repetition_4gram"]["repetition_rate"], 0.05)
            self.assertEqual(sys_b["repetition_4gram"]["collapse_incidence_rate"], 0.0)

            # Pairwise judge includes v2_A vs Baseline, v2_B vs Baseline, AND head-to-head v2_B vs v2_A
            matchups = {(pw["contender"], pw["opponent"]): pw for pw in saved_json["pairwise_judge"]}
            self.assertIn(("Synthetic_v2_A", "Baseline"), matchups)
            self.assertIn(("Synthetic_v2_B", "Baseline"), matchups)
            self.assertIn(("Synthetic_v2_B", "Synthetic_v2_A"), matchups)
            self.assertAlmostEqual(
                matchups[("Synthetic_v2_B", "Synthetic_v2_A")]["win_rate"], 1.0, places=6
            )

            # Markdown summary table check
            self.assertIn("| **Baseline** |", saved_md)
            self.assertIn("| **Synthetic_v2_A** |", saved_md)
            self.assertIn("| **Synthetic_v2_B** |", saved_md)
            self.assertIn("Position-Debiased Pairwise Blind LLM Judge", saved_md)

    @unittest.skipUnless(HAS_MLX, "MLX / mlx-lm not installed")
    def test_end_to_end_benchmark_mlx_backend(self):
        weights = _make_benchmark_toy_weights()
        mlx_model = _build_mlx_toy_qwen2(weights)
        self._assert_end_to_end_benchmark_on_backend("mlx", mlx_model)

    @unittest.skipUnless(HAS_TORCH, "PyTorch / transformers not installed")
    def test_end_to_end_benchmark_torch_backend(self):
        weights = _make_benchmark_toy_weights()
        torch_model = _build_torch_toy_qwen2(weights)
        self._assert_end_to_end_benchmark_on_backend("torch", torch_model)

    def test_removed_legacy_cli_flags_rejected(self):
        parser = evaluate.build_arg_parser()
        parsed = parser.parse_args(["--cartridges", "dummy_dir"])
        self.assertEqual(parsed.cartridges, ["dummy_dir"])
        for legacy_flag in (
            ["--cartridge_dir", "dummy_dir"],
            ["--cartridges", "dummy_dir", "--prompt", "hello"],
            ["--cartridges", "dummy_dir", "--coeff", "0.5"],
        ):
            with self.assertRaises(SystemExit):
                parser.parse_args(legacy_flag)

    def test_colab_notebook_json_valid_and_zero_secrets(self):
        nb_path = os.path.join(REPO_ROOT, "notebooks", "colab_qwen35_v2_factory.ipynb")
        self.assertTrue(os.path.isfile(nb_path), f"Missing Colab notebook at {nb_path}")

        with open(nb_path, "r", encoding="utf-8") as f:
            raw_nb = f.read()
        nb = json.loads(raw_nb)

        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(nb.get("nbformat_minor", 0), 5)

        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 6)

        joined_source = "\n".join(
            "".join(c.get("source", [])) if isinstance(c.get("source"), list) else str(c.get("source", ""))
            for c in cells
        )
        self.assertIn("nvidia-smi", joined_source)
        self.assertIn("Qwen/Qwen3.5-27B", joined_source)
        self.assertIn("Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50", joined_source)
        self.assertIn("pipeline/forge.py", joined_source)
        self.assertIn("pipeline/evaluate.py", joined_source)
        self.assertIn("pipeline.miners", joined_source)
        self.assertIn("mlx-community/", joined_source)
        for retired_script in (
            "pipeline/assembler.py",
            "pipeline/logic_trainer.py",
            "pipeline/keyword_miner.py",
            "pipeline/logic_miner.py",
        ):
            self.assertNotIn(retired_script, joined_source)
        self.assertNotIn("-4bit", joined_source)
        self.assertNotIn("--precision 4bit", joined_source)

        # Zero hardcoded secret tokens (OpenAI/Anthropic/GLM keys or hardcoded non-empty assignments)
        self.assertIsNone(re.search(r"sk-[A-Za-z0-9]{16,}", raw_nb))
        self.assertIsNone(
            re.search(r'CARTRIDGE_LLM_API_KEY\s*=\s*["\'][^"\']+["\']', joined_source)
        )


if __name__ == "__main__":
    unittest.main()
