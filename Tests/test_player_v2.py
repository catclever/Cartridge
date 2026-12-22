"""
Comprehensive Unit Tests for Unified Dual-Backend Runtime Player & Comparator:
  1. `play.py` (`CartridgePlayer`, `find_model_from_cache`, `--instruct auto`
     detection for `Qwen/Qwen3-8B` & `Qwen/Qwen3.5-27B` vs `-Base`).
  2. Symmetric `mlx` (`MLXBackend`) and `torch` (`TorchBackend`) end-to-end generation with toy
     CausalLM models (zero network/HF downloads):
       - Rejection of legacy `v1` manifests (`ValueError`)
       - `v2.0` (`sae_soft_clamp` + `lexical_match_only` + `logic_prompt`) `hooks=False` vs `hooks=True`
       - Dynamic `/style` (`style_coeff = 0.0` exact equivalence with `hooks=False`, `style_coeff = 2.0`
         active steering while strictly respecting `max_delta_ratio`)
       - `lexical_match_only` Concept steering scoped to current `user_input` (immune to chat template
         tokens and prior multi-turn messages)
       - Interactive `chat_loop()` slash commands (`/style`, `/info`, `/step`, `/mode`, `/clear`, `/exit`)
  3. `compare.py` 3-way (`Base` vs `Cartridge A (v2)` vs `Cartridge B (v2)`) single-shot
     and prompt-file comparison modes.
"""

import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from typing import Dict, Iterable, List
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file as save_safetensors_numpy

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pipeline.backends import create_backend, get_transformer_layers
from pipeline.libs.sae_loader import save_sae_slice_safetensors
import compare
import play
from play import (
    CHAT_TEMPLATES,
    CartridgePlayer,
    Colors,
    find_model_from_cache,
    infer_model_path_from_cartridge,
)

HAS_MLX = (
    importlib.util.find_spec("mlx.core") is not None
    and importlib.util.find_spec("mlx_lm") is not None
)
HAS_TORCH = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)


class ToyPlayerTokenizer:
    """
    Deterministic offline tokenizer compatible with both HuggingFace `model.generate`
    and `mlx_lm.generate` (`TokenizerWrapper` + `NaiveStreamingDetokenizer`).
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
            6: "0",
            7: "1",
            8: "2",
            9: "3",
            62: "_",
            63: "-",
        }
        for tid in range(10, 36):
            self._id_to_tok[tid] = chr(65 + (tid - 10))  # 10='A' .. 35='Z'
        for tid in range(36, 62):
            self._id_to_tok[tid] = chr(97 + (tid - 36))  # 36='a' .. 61='z'
        self._vocab: Dict[str, int] = {v: k for k, v in self._id_to_tok.items()}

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
                ids.append(10 + (ord(text[idx]) % 50))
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
            out.append(self._id_to_tok.get(tid, "?"))
        return "".join(out)

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs,
    ):
        if not self.chat_template:
            raise ValueError("chat_template is not set on ToyPlayerTokenizer")
        try:
            from jinja2 import Template

            rendered = Template(self.chat_template).render(
                messages=messages,
                add_generation_prompt=add_generation_prompt,
                bos_token=self.bos_token,
                eos_token=self.eos_token,
            )
        except Exception:
            parts = [
                f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
            ]
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n")
            rendered = "".join(parts)

        if tokenize:
            return self.encode(rendered, add_special_tokens=False)
        return rendered


def _make_orthogonal_toy_weights(vocab_size: int = 64, d_model: int = 16) -> Dict[str, np.ndarray]:
    """
    Construct deterministic weights with mutually orthogonal subspaces:
      - `e_0`: Base token embedding direction -> selects token 12 ('C') unsteered
      - `e_1..e_3`: SAE Soft Clamp / v1 RepE style subspace -> selects token 25 ('P') when steered
      - `e_4`: Lexical Concept direction -> selects token 30 ('U') when concept keyword matches
      - `e_5`: Causal Attention channel for Logic Soft Prompt -> selects token 35 ('Z') when active
    """
    embed_w = np.zeros((vocab_size, d_model), dtype=np.float32)
    embed_w[:, 0] = 2.0
    # Keep coordinate 5 strictly 0 across all discrete vocab tokens so only `logic_prompt` activates e_5
    for tid in range(vocab_size):
        embed_w[tid, 6 + (tid % 8)] = 0.02

    lm_head_w = np.full((vocab_size, d_model), 0.0, dtype=np.float32)
    # Strongly suppress special tokens (0..9) so greedy decoding never halts early on EOS=2
    lm_head_w[:10, 0] = -50.0
    # Baseline winner: token 12 -> 'C'
    lm_head_w[12, 0] = 1.0
    # Style-steered winner: token 25 -> 'P' (wins when +e_1 component is added within max_delta_ratio=0.25)
    lm_head_w[25, 0] = 0.85
    lm_head_w[25, 1] = 2.5
    # Concept-steered winner: token 30 -> 'U' (wins when +e_4 component is added)
    lm_head_w[30, 0] = 0.85
    lm_head_w[30, 4] = 2.5
    # Logic-steered winner: token 35 -> 'Z' (wins when +e_5 attention prefix is injected)
    lm_head_w[35, 0] = 0.50
    lm_head_w[35, 5] = 2.0

    v_proj_w = np.zeros((d_model, d_model), dtype=np.float32)
    o_proj_w = np.zeros((d_model, d_model), dtype=np.float32)
    v_proj_w[5, 5] = 2.0
    o_proj_w[5, 5] = 2.0

    W_dec_slice = np.zeros((d_model, 3), dtype=np.float32)
    W_dec_slice[1, 0] = 1.0
    W_dec_slice[2, 1] = 1.0
    W_dec_slice[3, 2] = 1.0
    W_enc_slice = np.ascontiguousarray(W_dec_slice.T)

    vec_style_v1 = np.zeros((d_model,), dtype=np.float32)
    vec_style_v1[1] = 1.6  # At coeff=0.5 -> +0.8 * e_1 -> selects 'P'

    vec_rose = np.zeros((d_model,), dtype=np.float32)
    vec_rose[4] = 1.6

    logic_prompt = np.zeros((2, d_model), dtype=np.float32)
    logic_prompt[:, 5] = 8.0

    return {
        "embed_w": embed_w,
        "lm_head_w": lm_head_w,
        "v_proj_w": v_proj_w,
        "o_proj_w": o_proj_w,
        "W_enc_slice": W_enc_slice,
        "W_dec_slice": W_dec_slice,
        "b_enc_slice": np.array([0.2, 0.0, 0.0], dtype=np.float32),
        "theta_slice": np.array([0.05, 0.05, 0.05], dtype=np.float32),
        "target_levels": np.array([3.0, 0.0, 0.0], dtype=np.float32),
        "feature_indices": np.array([7, 19, 42], dtype=np.int32),
        "vec_style_v1": vec_style_v1,
        "vec_rose": vec_rose,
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


def _populate_v2_cartridges(root_dir: str, weights: Dict[str, np.ndarray]) -> tuple[str, str]:
    v2_dir = os.path.join(root_dir, "cartridge_v2_a")
    os.makedirs(v2_dir, exist_ok=True)
    save_sae_slice_safetensors(
        os.path.join(v2_dir, "style_sae_slice.safetensors"),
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
        {"玫瑰": weights["vec_rose"]},
        os.path.join(v2_dir, "keyword_patch.safetensors"),
    )
    save_safetensors_numpy(
        {"logic_prompt": weights["logic_prompt"]},
        os.path.join(v2_dir, "logic_prompt.safetensors"),
    )
    with open(os.path.join(v2_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": "2.0",
                "name": "LittlePrince_v2_A",
                "base_model": "Qwen/Qwen3-8B",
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
                    "layer": 1,
                    "file": "keyword_patch.safetensors",
                    "default_coeff": 0.0,
                },
                "logic": {
                    "file": "logic_prompt.safetensors",
                    "default_coeff": 0.0,
                },
            },
            f,
        )

    v2_b_dir = os.path.join(root_dir, "cartridge_v2_b")
    os.makedirs(v2_b_dir, exist_ok=True)
    save_sae_slice_safetensors(
        os.path.join(v2_b_dir, "style_L1_sae_slice.safetensors"),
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
        {"玫瑰": weights["vec_rose"]},
        os.path.join(v2_b_dir, "keyword_patch.safetensors"),
    )
    with open(os.path.join(v2_b_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": "2.1",
                "name": "LittlePrince_v2_B",
                "base_model": "Qwen/Qwen3-8B",
                "style": {
                    "type": "sae_soft_clamp",
                    "layers": [1],
                    "files": {"1": "style_L1_sae_slice.safetensors"},
                    "clamp_mode": "group_b_threshold_band",
                    "default_alpha": 1.0,
                    "max_delta_ratio": 0.25,
                },
                "concept": {
                    "mode": "lexical_match_only",
                    "layer": 1,
                    "file": "keyword_patch.safetensors",
                    "default_coeff": 0.0,
                },
            },
            f,
        )

    return v2_dir, v2_b_dir


class TestInstructDetectionAndCacheResolution(unittest.TestCase):
    def test_instruct_auto_detection_covers_qwen3_and_respects_base(self):
        dummy_model = object()
        tok_with_tmpl = ToyPlayerTokenizer(chat_template=CHAT_TEMPLATES["chatml"])
        tok_no_tmpl = ToyPlayerTokenizer(chat_template=None)

        # Post-trained Qwen3 / Qwen3.5 models without '-Instruct' in repo name -> True
        for repo_name in ("Qwen/Qwen3-8B", "Qwen/Qwen3.5-27B"):
            p = CartridgePlayer(
                model_path=repo_name,
                backend="torch" if HAS_TORCH else "mlx",
                instruct_mode="auto",
                model=dummy_model,
                tokenizer=tok_with_tmpl,
                quiet=True,
            )
            self.assertTrue(p.is_instruct, f"Expected is_instruct=True for {repo_name}")

        # Pretrained '-Base' checkpoints -> False even when tokenizer has chat_template
        for base_repo in (
            "Qwen/Qwen3.5-9B-Base",
            "/cache/hub/models--Qwen--Qwen3-8B-Base/snapshots/abc123",
        ):
            p_base = CartridgePlayer(
                model_path=base_repo,
                backend="torch" if HAS_TORCH else "mlx",
                instruct_mode="auto",
                model=dummy_model,
                tokenizer=tok_with_tmpl,
                quiet=True,
            )
            self.assertFalse(p_base.is_instruct, f"Expected is_instruct=False for {base_repo}")

        # Tokenizer without chat_template and no instruct/chat in name -> False
        p_plain = CartridgePlayer(
            model_path="meta-llama/Llama-3-8B",
            backend="torch" if HAS_TORCH else "mlx",
            instruct_mode="auto",
            model=dummy_model,
            tokenizer=tok_no_tmpl,
            quiet=True,
        )
        self.assertFalse(p_plain.is_instruct)

        # Forced --template sets chat_template and forces is_instruct=True
        p_forced = CartridgePlayer(
            model_path="Qwen/Qwen3.5-9B-Base",
            backend="torch" if HAS_TORCH else "mlx",
            template="chatml",
            model=dummy_model,
            tokenizer=ToyPlayerTokenizer(chat_template=None),
            quiet=True,
        )
        self.assertTrue(p_forced.is_instruct)
        self.assertIsNotNone(p_forced.tokenizer.chat_template)

    def test_find_model_from_cache_and_manifest_resolution(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            hub_dir = os.path.join(tmpdir, "hub")
            snap_dir = os.path.join(
                hub_dir, "models--Qwen--Qwen3-8B", "snapshots", "9a8b7c6d"
            )
            os.makedirs(snap_dir)
            with open(os.path.join(snap_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model_type": "qwen3"}, f)

            resolved_full = find_model_from_cache(
                "Qwen/Qwen3-8B", search_roots=[hub_dir], quiet=True
            )
            self.assertEqual(resolved_full, snap_dir)

            resolved_short = find_model_from_cache(
                "Qwen3-8B", search_roots=[hub_dir], quiet=True
            )
            self.assertEqual(resolved_short, snap_dir)

            cart_dir = os.path.join(tmpdir, "sample_cart")
            os.makedirs(cart_dir)
            with open(os.path.join(cart_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"name": "Test", "base_model": "Qwen/Qwen3-8B"}, f)

            inferred = infer_model_path_from_cartridge(
                cart_dir, search_roots=[hub_dir], quiet=True
            )
            self.assertEqual(inferred, snap_dir)


class TestCartridgePlayerDualBackend(unittest.TestCase):
    def setUp(self):
        self.weights = _make_orthogonal_toy_weights()
        self.max_tokens = 5

    def _run_player_suite_for_backend(self, backend_name: str, model, forward_hidden_fn):
        self.assertFalse(hasattr(play, "MLXCartridgePlayer"))
        tokenizer = ToyPlayerTokenizer(chat_template=CHAT_TEMPLATES["chatml"])
        backend = create_backend(backend_name)

        with tempfile.TemporaryDirectory() as tmpdir:
            v2_dir, v2_b_dir = _populate_v2_cartridges(tmpdir, self.weights)

            # Verify legacy v1 manifest is explicitly rejected with ValueError
            v1_bad_dir = os.path.join(tmpdir, "legacy_v1_rejected")
            os.makedirs(v1_bad_dir, exist_ok=True)
            save_safetensors_numpy(
                {"style_vector": self.weights["vec_style_v1"]},
                os.path.join(v1_bad_dir, "style_vector.safetensors"),
            )
            with open(os.path.join(v1_bad_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "name": "LittlePrince_v1",
                        "base_model": "Qwen/Qwen3-8B",
                        "layers": {"style": [1], "concept": [0]},
                    },
                    f,
                )

            # Verify mocked `backend.load_model_and_tokenizer` path works cleanly without HF network
            with patch.object(
                backend,
                "load_model_and_tokenizer",
                return_value=(model, tokenizer),
            ) as mock_loader:
                player = CartridgePlayer(
                    model_path="Qwen/Qwen3-8B",
                    backend=backend,
                    temperature=0.0,
                    max_tokens=self.max_tokens,
                    quiet=True,
                )
                mock_loader.assert_called_once()

            self.assertTrue(player.is_instruct)

            with self.assertRaises(ValueError):
                player.load_cartridge(v1_bad_dir)

            # 1. Test v2.1 cartridge (`group_b_threshold_band`) hooks=False vs hooks=True
            player.load_cartridge(v2_b_dir)
            self.assertEqual(player.cartridge.version, "2.1")
            self.assertEqual(player.cartridge.style_type, "sae_soft_clamp")
            self.assertAlmostEqual(player.style_coeff, 1.0)

            prompt = "请告诉我星辰的秘密"
            out_v21_base = player.generate(prompt, hooks=False)
            out_v21_steered = player.generate(prompt, hooks=True)
            self.assertEqual(out_v21_base, "CCCCC")
            self.assertEqual(out_v21_steered, "PPPPP")
            self.assertNotEqual(out_v21_base, out_v21_steered)

            # 2. Test v2.0 (`sae_soft_clamp` + `lexical_match_only` + `logic_prompt`)
            player.load_cartridge(v2_dir)
            self.assertFalse(player.step_mode, "v2.0 must default to smooth full output")
            self.assertEqual(player.cartridge.style_type, "sae_soft_clamp")
            self.assertAlmostEqual(player.style_coeff, 1.0)

            out_v2_base = player.generate(prompt, hooks=False)
            out_v2_steered = player.generate(prompt, hooks=True)
            self.assertEqual(out_v2_base, "CCCCC")
            self.assertEqual(out_v2_steered, "PPPPP")

            # 3. Dynamic `/style` coefficient updates:
            #    (a) style_coeff=0.0 (with concept_coeff=0.0, logic_coeff=0.0) == hooks=False
            player.style_coeff = 0.0
            player.concept_coeff = 0.0
            player.logic_coeff = 0.0
            out_zero = player.generate(prompt, hooks=True)
            self.assertEqual(
                out_zero,
                out_v2_base,
                f"[{backend_name}] style_coeff=0.0 with zero concept/logic must match hooks=False",
            )

            #    (b) style_coeff=2.0 steers output AND strictly respects `max_delta_ratio = 0.25`
            player.style_coeff = 2.0
            out_alpha2 = player.generate(prompt, hooks=True)
            self.assertEqual(out_alpha2, "PPPPP")

            seq_ids = tokenizer.encode("测试残差模长上限", add_special_tokens=True)
            h_unhooked = forward_hidden_fn(seq_ids)
            try:
                backend.attach_cartridge(
                    model,
                    player.cartridge,
                    tokenizer=tokenizer,
                    prompt_text="测试残差模长上限",
                    style_coeff=2.0,
                    concept_coeff=0.0,
                    logic_coeff=0.0,
                )
                h_hooked = forward_hidden_fn(seq_ids)
            finally:
                backend.remove_hooks(model)

            delta_h = h_hooked - h_unhooked
            norm_dx = np.linalg.norm(delta_h, axis=-1)
            norm_x = np.linalg.norm(h_unhooked, axis=-1)
            self.assertTrue(
                np.all(norm_dx <= player.cartridge.max_delta_ratio * norm_x + 1e-4),
                f"[{backend_name}] style_coeff=2.0 violated max_delta_ratio!",
            )
            # BOS token at index 0 must receive exact 0 modification
            self.assertEqual(float(np.max(np.abs(delta_h[:, 0, :]))), 0.0)
            # Content tokens saturate at max_delta_ratio * ||x||_2
            self.assertGreater(float(np.max(norm_dx[:, 1:])), 0.1)

            # 4. `lexical_match_only` Concept steering scoped strictly to current `user_input`
            player.style_coeff = 0.0
            player.concept_coeff = 1.0
            player.logic_coeff = 0.0

            prior_messages_with_rose = [
                {"role": "user", "content": "昨天我们聊过那朵玫瑰"},
                {"role": "assistant", "content": "是的"},
                {"role": "user", "content": "今天下午讨论服务器预算"},
            ]
            out_unmatched = player.generate(
                "今天下午讨论服务器预算",
                hooks=True,
                messages=prior_messages_with_rose,
            )
            self.assertEqual(
                out_unmatched,
                "CCCCC",
                f"[{backend_name}] Prior turn keyword must not leak into current unmatched turn",
            )

            out_matched = player.generate("请照顾好这朵玫瑰", hooks=True)
            self.assertEqual(out_matched, "UUUUU")

            # 5. `logic_prompt` soft prefix steering
            player.style_coeff = 0.0
            player.concept_coeff = 0.0
            player.logic_coeff = 1.0
            out_logic = player.generate("面对未知的旅途该如何抉择", hooks=True)
            self.assertEqual(out_logic, "ZZZZZ")

            # 6. Interactive `chat_loop()` slash command verification
            scripted_inputs = iter(
                [
                    "/info",
                    "/style 0.0",
                    "/concept 0.0",
                    "/logic 0.0",
                    "普通问题测试",
                    "/style 2.0",
                    "/step",
                    "/mode",
                    "风格开启测试",
                    "/clear",
                    "/exit",
                ]
            )
            buf = io.StringIO()
            with patch("builtins.input", side_effect=lambda *_: next(scripted_inputs)):
                with redirect_stdout(buf):
                    player.chat_loop()

            chat_out = buf.getvalue()
            self.assertIn("sae_soft_clamp", chat_out)
            self.assertIn("AI > CCCCC", chat_out)
            self.assertIn("AI > PPPPP", chat_out)
            self.assertAlmostEqual(player.style_coeff, 2.0)
            self.assertTrue(player.step_mode)

    @unittest.skipUnless(HAS_MLX, "MLX / mlx_lm not installed")
    def test_mlx_player_v2(self):
        import mlx.core as mx

        model = _build_mlx_toy_qwen2(self.weights)
        target_layer = get_transformer_layers(model)[1]

        def forward_hidden_mlx(token_ids: List[int]) -> np.ndarray:
            captured = []
            LayerCls = type(target_layer)
            prev_call = LayerCls.__call__

            def spy_call(layer_self, x, *args, **kwargs):
                out = prev_call(layer_self, x, *args, **kwargs)
                if layer_self is target_layer:
                    captured.append(out[0] if isinstance(out, tuple) else out)
                return out

            LayerCls.__call__ = spy_call
            try:
                _ = model(mx.array([token_ids], dtype=mx.int32))
                mx.eval(captured[0])
                return np.array(captured[0], dtype=np.float32)
            finally:
                LayerCls.__call__ = prev_call

        self._run_player_suite_for_backend("mlx", model, forward_hidden_mlx)

    @unittest.skipUnless(HAS_TORCH, "PyTorch / transformers not installed")
    def test_torch_player_v2(self):
        import torch

        model = _build_torch_toy_qwen2(self.weights)
        target_layer = get_transformer_layers(model)[1]

        def forward_hidden_torch(token_ids: List[int]) -> np.ndarray:
            captured = []
            handle = target_layer.register_forward_hook(
                lambda mod, args, out: captured.append(
                    (out[0] if isinstance(out, tuple) else out).detach().cpu().numpy()
                )
            )
            try:
                with torch.no_grad():
                    _ = model(torch.tensor([token_ids], dtype=torch.long))
                return captured[0].astype(np.float32)
            finally:
                handle.remove()

        self._run_player_suite_for_backend("torch", model, forward_hidden_torch)


class TestCompareEntrypoint(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH or HAS_MLX, "Requires either torch or mlx backend")
    def test_compare_single_shot_base_vs_v2_a_vs_v2_b(self):
        weights = _make_orthogonal_toy_weights()
        backend_name = "mlx" if HAS_MLX else "torch"
        model = (
            _build_mlx_toy_qwen2(weights)
            if backend_name == "mlx"
            else _build_torch_toy_qwen2(weights)
        )
        tokenizer = ToyPlayerTokenizer(chat_template=CHAT_TEMPLATES["chatml"])
        backend = create_backend(backend_name)

        with tempfile.TemporaryDirectory() as tmpdir:
            v2_a_dir, v2_b_dir = _populate_v2_cartridges(tmpdir, weights)
            prompts_file = os.path.join(tmpdir, "eval_prompts.txt")
            with open(prompts_file, "w", encoding="utf-8") as f:
                f.write("第一条测试提示词\n第二条测试提示词\n")

            player = CartridgePlayer(
                model_path="Qwen/Qwen3-8B",
                backend=backend,
                model=model,
                tokenizer=tokenizer,
                temperature=0.0,
                max_tokens=5,
                quiet=True,
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                single_res = compare.compare_single_prompt(
                    player=player,
                    prompt="星光下的旅人",
                    cartridge_a=v2_a_dir,
                    cartridge_b=v2_b_dir,
                    max_tokens=5,
                    verbose=True,
                )

            self.assertEqual(single_res["base"], "CCCCC")
            self.assertEqual(single_res["cartridge_a"], "PPPPP")
            self.assertEqual(single_res["cartridge_b"], "PPPPP")
            # Confirm zero residual hook leakage after compare_single_prompt
            self.assertEqual(player.generate("星光下的旅人", hooks=False, max_tokens=5), "CCCCC")

            # Verify CLI `compare.main` with `--once` and `--prompts`
            with patch(
                "compare.CartridgePlayer",
                side_effect=lambda *a, **kw: CartridgePlayer(
                    model_path="Qwen/Qwen3-8B",
                    backend=backend,
                    model=model,
                    tokenizer=tokenizer,
                    temperature=0.0,
                    max_tokens=kw.get("max_tokens", 5),
                    quiet=True,
                ),
            ):
                cli_buf = io.StringIO()
                with redirect_stdout(cli_buf):
                    cli_results = compare.main(
                        [
                            "--backend",
                            backend_name,
                            "--model_path",
                            "Qwen/Qwen3-8B",
                            "--cartridge",
                            v2_a_dir,
                            "--cartridge_b",
                            v2_b_dir,
                            "--once",
                            "单次对比提问",
                            "--prompts",
                            prompts_file,
                            "--max_tokens",
                            "5",
                            "--temp",
                            "0.0",
                        ]
                    )

            self.assertEqual(len(cli_results), 3)
            for item in cli_results:
                self.assertEqual(item["base"], "CCCCC")
                self.assertEqual(item["cartridge_a"], "PPPPP")
                self.assertEqual(item["cartridge_b"], "PPPPP")


if __name__ == "__main__":
    unittest.main()
