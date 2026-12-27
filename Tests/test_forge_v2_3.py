"""
Unit Tests for Cartridge v2.3 Unified Card Forge, Book-Grounded Miners, Attitude Plugin Seam,
and Perplexity Gate CLI Integration (#020).

Covers:
  1. `StyleMiner` (`pipeline/style_miner.py`): `load_pipeline_config` integration, arbitrary book
     paths & language-agnostic chunking (`_chunk_book_text`), `mine_style_pairs_from_book`,
     `mine_style_slices_from_pairs` on both partitioned `PP-MSAE` (`B_delta`) and full-partition
     `Qwen-Scope` (`d_content == 0`).
  2. `cognition_miner` (`pipeline/cognition_miner.py`): `extract_cognition_pairs_from_book`,
     `filter_cognition_pairs` (boundary-aware ASCII + exact CJK entity leakage check, length
     ratio check), and `mine_cognition_slices_from_pairs` (`apply_b_dec_to_input=False`,
     `has_sensitivity_G=False`, entity blacklisting, `B_delta` untouched).
  3. `forge.py` (`pipeline/forge.py`) + `soul_assembler.py` + `backends/base.py`:
     - End-to-end mocked forge (`--slots style,cognition`) emitting `"version": "2.3"`, no
       `logic` slot, `concept.mode == "disabled"`, `clamp_mode == "group_b_threshold_band"`,
       and `factory_gate` in `assembly_report.json`.
     - Optional `concepts_pack` (`FacetedConceptConfig`) bundling & round-trip loading.
     - `BaseAttitudeAssembler` custom plugin & missing-plugin `NotImplementedError` (`invoker #025`),
       plus `load_cartridge_bundle` tolerating `"attitude"` stubs.
     - `4bit` precision rejection, `export_composed_cartridge` preserving `"2.3"`, and
       `--extract_only` + work_dir caching.
  4. `evaluate.py` (`pipeline/evaluate.py`): `--ppl_texts_file` & `--max_ppl_ratio` CLI args
     and `perplexity_gate` serialization in JSON & Markdown reports.
"""

import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import compare  # noqa: E402
from play import build_arg_parser as build_play_arg_parser  # noqa: E402
from pipeline.evaluate import (  # noqa: E402
    build_arg_parser as build_evaluate_arg_parser,
    format_markdown_report,
    run_evaluation,
)
from pipeline.forge import (  # noqa: E402
    build_arg_parser as build_forge_arg_parser,
    forge_cartridge,
)
from pipeline.libs.config_loader import (  # noqa: E402
    is_placeholder_secret,
    load_pipeline_config,
)
from pipeline.libs.sae_loader import PretrainedSAE  # noqa: E402
from pipeline.miners.attitude import (  # noqa: E402
    AttitudeDataSlotSpec,
    BaseAttitudeAssembler,
    SceneReplyPair,
)
from pipeline.miners.cognition_miner import (  # noqa: E402
    build_arg_parser as build_cognition_arg_parser,
    extract_cognition_pairs_from_book,
    filter_cognition_pairs,
    mine_cognition_slices_from_pairs,
)
from pipeline.miners.faceted_concepts import (  # noqa: E402
    ConceptEntityCore,
    ConceptFacetItem,
    FacetedConceptConfig,
    save_faceted_concepts_safetensors,
)
from pipeline.miners.soul_assembler import assemble_v2_1_soul_cartridge  # noqa: E402
from pipeline.miners.style_miner import (  # noqa: E402
    StyleMiner,
    build_arg_parser as build_style_arg_parser,
    mine_style_pairs_from_book,
    mine_style_slices_from_pairs,
)
from pipeline.runtime import (  # noqa: E402
    CANONICAL_GEARBOX_CLUTCH_NAME,
    GEARBOX_CLUTCH_FORMAT_ID,
    CartridgePlayer,
    CartridgeRuntimeConfig,
    GearboxDialSlice,
    GearboxFadeSchedule,
    GearboxGearEntry,
    GearboxRuntimeConfig,
    GearboxTrackConfig,
    LayerActivationItem,
    create_backend,
    export_composed_cartridge,
    load_cartridge_bundle,
    save_gearbox_v2_safetensors,
)

HAS_TORCH = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)


class ToyForgeTokenizer:
    vocab_size = 64
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    all_special_ids = [0, 1, 2, 3]
    chat_template = None
    clean_up_tokenization_spaces = False

    def __init__(self, special_words: Dict[str, int] | None = None):
        self._special_words = special_words or {
            "george": 40,
            "b612": 41,
            "rose": 42,
            "小王子": 43,
            "狐狸": 44,
        }
        self._id_to_text: Dict[int, str] = {
            0: "<pad>",
            1: "<bos>",
            2: "<eos>",
            3: "<unk>",
        }
        for w, tid in self._special_words.items():
            self._id_to_text[tid] = w
        for tid in range(4, 64):
            if tid not in self._id_to_text:
                self._id_to_text[tid] = f" tok{tid}"
        self._id_to_text[50] = " steady"
        self._id_to_text[51] = " clear"
        self._id_to_text[52] = " calm"
        self._id_to_text[53] = " prose"

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids: List[int] = [self.bos_token_id] if add_special_tokens else []
        lower = str(text or "").lower()
        for word, tid in self._special_words.items():
            if word in lower:
                ids.extend([tid, tid, tid])
        for ch in lower[:16]:
            ids.append(10 + (ord(ch) % 20))
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, (int, np.integer)):
            ids = [int(ids)]
        out: List[str] = []
        for raw in ids:
            tid = int(raw)
            if skip_special_tokens and tid in self.all_special_ids:
                continue
            out.append(self._id_to_text.get(tid, f" t{tid}"))
        return "".join(out)


def _make_torch_toy_qwen2(d_model: int = 16, num_layers: int = 3, vocab_size: int = 64):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    rng = np.random.default_rng(2026)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=d_model,
        intermediate_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(cfg)
    with torch.no_grad():
        emb = rng.normal(0.0, 0.25, size=(vocab_size, d_model)).astype(np.float32)
        # Distinguish entity tokens (40..44) along dim 2, style-pos along dim 3, cog along dims 4..5
        emb[40:45, 2] = 3.5
        emb[10:20, 3] = 2.0
        emb[20:30, 4] = 2.0
        model.model.embed_tokens.weight.copy_(torch.from_numpy(emb))
        model.model.norm.weight.fill_(1.0)

        lm_w = np.zeros((vocab_size, d_model), dtype=np.float32)
        for tid in range(vocab_size):
            if tid not in (50, 51, 52, 53):
                lm_w[tid, 0] = -40.0
        lm_w[50, 0] = 2.0
        lm_w[51, 1] = 3.0
        lm_w[52, 2] = 3.0
        lm_w[53, 3] = 3.0
        model.lm_head.weight.copy_(torch.from_numpy(lm_w))

        for layer in model.model.layers:
            layer.input_layernorm.weight.fill_(1.0)
            layer.post_attention_layernorm.weight.fill_(1.0)
            layer.self_attn.q_proj.weight.zero_()
            layer.self_attn.q_proj.bias.zero_()
            layer.self_attn.k_proj.weight.zero_()
            layer.self_attn.k_proj.bias.zero_()
            layer.self_attn.v_proj.weight.zero_()
            layer.self_attn.v_proj.bias.zero_()
            layer.self_attn.o_proj.weight.zero_()
            layer.mlp.gate_proj.weight.zero_()
            layer.mlp.up_proj.weight.zero_()
            layer.mlp.down_proj.weight.zero_()
    model.eval()
    return model


def _make_synthetic_pp_msae(d_model: int = 16, d_content: int = 16, d_sae: int = 32) -> PretrainedSAE:
    W_enc = np.zeros((d_sae, d_model), dtype=np.float32)
    W_dec = np.zeros((d_model, d_sae), dtype=np.float32)
    W_enc[:d_model, :] = np.eye(d_model, dtype=np.float32)
    W_dec[:, :d_model] = np.eye(d_model, dtype=np.float32)
    W_enc[d_content : d_content + d_model, :] = np.eye(d_model, dtype=np.float32)
    W_dec[:, d_content : d_content + d_model] = np.eye(d_model, dtype=np.float32)
    return PretrainedSAE(
        W_enc=W_enc,
        W_dec=W_dec,
        b_enc=np.zeros(d_sae, dtype=np.float32),
        b_dec=np.zeros(d_model, dtype=np.float32),
        threshold=np.full(d_sae, 0.05, dtype=np.float32),
        sae_type="jumprelu",
        apply_b_dec_to_input=False,
        d_content=d_content,
    )


def _make_synthetic_qwenscope_sae(d_model: int = 16, d_sae: int = 32) -> PretrainedSAE:
    W_enc = np.zeros((d_sae, d_model), dtype=np.float32)
    W_dec = np.zeros((d_model, d_sae), dtype=np.float32)
    W_enc[:d_model, :] = np.eye(d_model, dtype=np.float32)
    W_dec[:, :d_model] = np.eye(d_model, dtype=np.float32)
    W_enc[d_model:, : d_sae - d_model] = -0.5 * np.eye(d_sae - d_model, d_model, dtype=np.float32)
    W_dec[:, d_model:] = -0.5 * np.eye(d_model, d_sae - d_model, dtype=np.float32)
    return PretrainedSAE(
        W_enc=W_enc,
        W_dec=W_dec,
        b_enc=np.zeros(d_sae, dtype=np.float32),
        b_dec=np.zeros(d_model, dtype=np.float32),
        threshold=np.full(d_sae, 0.05, dtype=np.float32),
        sae_type="topk",
        top_k=4,
        apply_b_dec_to_input=False,
        d_content=0,
    )


class _MockForgeLLMClient:
    def __init__(self, *, language: str = "en"):
        self.language = language
        self.calls: List[str] = []

    async def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        user_msg = messages[-1]["content"]
        self.calls.append(user_msg[:80])

        # Cognition extraction call
        if "Slot 2 Cognition" in messages[0]["content"] or "Slot 2 Cognition" in user_msg or "日常认知视角" in messages[0]["content"]:
            if self.language == "zh":
                return json.dumps(
                    {
                        "pairs": [
                            {
                                "pos": "夜色把巷子口老旧的灯火轻轻拢进怀里，仿佛整条街都在喘一口缓气。",
                                "neg": "夜幕降临后街口的老路灯亮了起来，行人陆续离开，整条街道慢慢安静下来。",
                                "reason": "拟人直觉 vs 客观白描",
                            },
                            {
                                "pos": "他总觉得那只旧木箱子里装着被遗忘的夏天，只要掀开盖子就能听见风声。",
                                "neg": "那个旧木箱长期用来存放换季衣物，打开盖子时能闻到一点干燥木头的味道。",
                                "reason": "情感记忆投射 vs 实用物品描述",
                            },
                        ],
                        "entity_terms": ["小王子", "B612"],
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {
                    "pairs": [
                        {
                            "pos": "The quiet lantern seemed to keep watch over the narrow alley as if waiting for a late traveler.",
                            "neg": "The streetlamp remained lit along the narrow alley throughout the night for passing pedestrians.",
                            "reason": "animistic observation vs literal description",
                        },
                        {
                            "pos": "An old clock on the shelf measured hesitation more faithfully than it measured the afternoon hours.",
                            "neg": "The old shelf clock kept steady time during the afternoon despite needing occasional winding.",
                            "reason": "subjective metaphor vs functional framing",
                        },
                    ],
                    "entity_terms": ["George", "B612"],
                }
            )

        # Style selection call
        if "selected_sentences" in user_msg:
            if self.language == "zh":
                return json.dumps(
                    {
                        "selected_sentences": [
                            "细雨沿着屋檐慢慢滑落，像一段尚未写完的信。",
                            "风穿过空旷的车站，只留下一串轻而长的回声。",
                        ],
                        "entity_terms": ["小王子"],
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {
                    "selected_sentences": [
                        "Rain drifted along the crooked eaves like a letter left half-finished on a desk.",
                        "A thin wind crossed the empty platform and folded itself into the quiet evening air.",
                    ],
                    "entity_terms": ["George"],
                }
            )

        # Style negative neutralization call
        if "Original sentence:" in user_msg:
            sent = user_msg.split("Original sentence:", 1)[1].splitlines()[0].strip()
            return json.dumps(
                {
                    "negative": f"Rain fell steadily near the building while people walked by ({len(sent)} chars).",
                    "reason": "neutralized cadence",
                }
            )
        if "原句：" in user_msg:
            return json.dumps(
                {
                    "negative": "雨水顺着屋檐落到地面上，傍晚的站台显得比较安静。",
                    "reason": "剥离修辞与抒情节奏",
                },
                ensure_ascii=False,
            )

        return "{}"


class TestStyleMinerV23(unittest.TestCase):
    def test_style_miner_config_chunking_and_pairs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, "config.yaml")
            with open(cfg_path, "w", encoding="utf-8") as f:
                f.write("llm:\n  format: openai\n  api_key: ''\n  model: gpt-4o-mini\n")
            book_path = os.path.join(tmpdir, "custom_prose.txt")
            # No chapter headers (`第X章`), multi-paragraph English text
            book_text = (
                "Rain drifted along the crooked eaves like a letter left half-finished on a desk.\n\n"
                "George walked past the bakery without looking back toward the clocktower.\n\n"
                "A thin wind crossed the empty platform and folded itself into the quiet evening air.\n"
            ) * 30
            with open(book_path, "w", encoding="utf-8") as f:
                f.write(book_text)

            old_env = os.environ.get("CARTRIDGE_LLM_API_KEY")
            os.environ["CARTRIDGE_LLM_API_KEY"] = "test-secret-from-env"
            try:
                miner = StyleMiner(cfg_path, output_dir=tmpdir, chunk_chars=800, chunk_overlap=100, max_chunks=2)
                self.assertEqual(miner.llm.api_key, "test-secret-from-env")
            finally:
                if old_env is None:
                    os.environ.pop("CARTRIDGE_LLM_API_KEY", None)
                else:
                    os.environ["CARTRIDGE_LLM_API_KEY"] = old_env

            mock_llm = _MockForgeLLMClient(language="en")
            res = mine_style_pairs_from_book(
                book_text,
                mock_llm,
                language="auto",
                chunk_chars=800,
                chunk_overlap=100,
                max_chunks=2,
                max_pairs=10,
            )
            self.assertEqual(res["language"], "en")
            self.assertEqual(res["stats"]["num_chunks"], 2)
            self.assertGreaterEqual(len(res["pairs"]), 2)
            self.assertIn("George", res["entity_terms"])

            args = build_style_arg_parser().parse_args(
                [
                    book_path,
                    "--step",
                    "all",
                    "--language",
                    "en",
                    "--output_dir",
                    tmpdir,
                    "--chunk_chars",
                    "1200",
                    "--chunk_overlap",
                    "150",
                    "--max_chunks",
                    "3",
                    "--max_pairs",
                    "25",
                ]
            )
            self.assertEqual(args.filename, book_path)
            self.assertEqual(args.language, "en")
            self.assertEqual(args.max_pairs, 25)

    @unittest.skipUnless(HAS_TORCH, "PyTorch + transformers required")
    def test_mine_style_slices_partitioned_and_full_sae(self):
        model = _make_torch_toy_qwen2(d_model=16, num_layers=3)
        tok = ToyForgeTokenizer()
        backend = create_backend("torch")

        pairs = [
            {
                "positive": "George walked past the quiet lantern along the crooked eaves.",
                "negative": "Someone walked past the plain streetlamp along the straight roof.",
            },
            {
                "positive": "A soft breeze crossed the empty platform at dusk.",
                "negative": "Air moved across the open station floor in the evening.",
            },
            {
                "positive": "Shadows lingered beside the stone steps after sunset.",
                "negative": "Dark areas remained near the concrete steps after nightfall.",
            },
        ]

        pp_msae = _make_synthetic_pp_msae(d_model=16, d_content=16, d_sae=32)
        qwen_scope = _make_synthetic_qwenscope_sae(d_model=16, d_sae=32)

        slices_part, rep_part = mine_style_slices_from_pairs(
            backend,
            model,
            tok,
            pairs,
            {2: pp_msae},
            entity_terms=["George"],
            num_features=4,
        )
        self.assertEqual(rep_part["by_layer"]["2"]["miner_path"], "mine_pp_msae_style_slice")
        self.assertEqual(rep_part["by_layer"]["2"]["partition"], "B_delta")
        self.assertTrue(np.all(slices_part[2]["feature_indices"] >= 16))
        self.assertFalse(rep_part["by_layer"]["2"]["apply_b_dec_to_input"])

        slices_full, rep_full = mine_style_slices_from_pairs(
            backend,
            model,
            tok,
            pairs,
            {1: qwen_scope},
            entity_terms=["George"],
            num_features=4,
        )
        self.assertEqual(rep_full["by_layer"]["1"]["miner_path"], "mine_bidirectional_slot_slice")
        self.assertEqual(rep_full["by_layer"]["1"]["partition"], "full")
        self.assertEqual(rep_full["by_layer"]["1"]["num_neg_selected"], 0)
        self.assertIn("pos_indices", slices_full[1])


class TestCognitionMinerV23(unittest.TestCase):
    def test_filter_cognition_pairs_entity_and_length_guards(self):
        raw_pairs = [
            # Valid English pair (mentions "Georgia", NOT "George" -> must survive!)
            {
                "pos": "The quiet lantern in Georgia seemed to wait patiently for travelers at dusk.",
                "neg": "The plain streetlamp in Georgia stayed illuminated for evening commuters.",
            },
            # Entity leak: "George's" -> must drop!
            {
                "pos": "George's old notebook kept every small sketch from the trip.",
                "neg": "A traveler's old notebook held several drawings from the trip.",
            },
            # Entity leak: CJK "小王子" -> must drop!
            {
                "pos": "小王子觉得那朵花需要格外细心地照料。",
                "neg": "那个人觉得这种植物需要定期浇水养护。",
            },
            # Identical -> must drop!
            {
                "pos": "The evening air felt cool and quiet after the rain stopped.",
                "neg": "The evening air felt cool and quiet after the rain stopped.",
            },
            # Length ratio < 0.45 -> must drop!
            {
                "pos": "Long reflective sentence about watching clouds drift slowly over the quiet rooftops.",
                "neg": "Short text.",
            },
        ]
        kept, rep = filter_cognition_pairs(raw_pairs, entity_terms=["George", "小王子"])
        self.assertEqual(len(kept), 1)
        self.assertIn("Georgia", kept[0]["pos"])
        self.assertEqual(rep["drop_reasons"]["entity_leakage"], 2)
        self.assertEqual(rep["drop_reasons"]["identical"], 1)
        self.assertEqual(rep["drop_reasons"]["length_mismatch"], 1)

    def test_extract_cognition_pairs_from_book_mocked(self):
        mock_llm = _MockForgeLLMClient(language="en")
        res = extract_cognition_pairs_from_book(
            "George watched the lantern in B612. " * 20,
            mock_llm,
            language="en",
            chunk_chars=300,
            max_chunks=2,
        )
        self.assertEqual(res["language"], "en")
        self.assertEqual(len(res["pairs"]), 2)
        self.assertIn("George", res["entity_terms"])
        self.assertEqual(res["stats"]["raw_pairs"], 4)
        self.assertEqual(res["stats"]["kept_pairs"], 2)

        cog_args = build_cognition_arg_parser().parse_args(
            [
                "--book",
                "custom_book.txt",
                "--language",
                "en",
                "--step",
                "extract",
                "--max_chunks",
                "3",
                "--max_pairs",
                "50",
            ]
        )
        self.assertEqual(cog_args.book, "custom_book.txt")
        self.assertEqual(cog_args.step, "extract")
        self.assertEqual(cog_args.max_pairs, 50)

    @unittest.skipUnless(HAS_TORCH, "PyTorch + transformers required")
    def test_mine_cognition_slices_b_content_no_sens_no_b_dec(self):
        model = _make_torch_toy_qwen2(d_model=16, num_layers=3)
        tok = ToyForgeTokenizer()
        backend = create_backend("torch")

        pairs = [
            {
                "pos": "The quiet lantern seemed to keep watch over the narrow alley.",
                "neg": "The streetlamp remained lit along the narrow alley all night.",
            },
            {
                "pos": "An old clock measured hesitation more faithfully than hours.",
                "neg": "The old shelf clock kept steady time during the afternoon.",
            },
            {
                "pos": "Shadows leaned toward the doorway like curious guests.",
                "neg": "Dark shapes appeared near the doorway in the evening.",
            },
        ]

        # Test both partitioned PP-MSAE (must stay strictly in B_content [0:16]) and W64K
        pp_sae = _make_synthetic_pp_msae(d_model=16, d_content=16, d_sae=32)
        w64k_sae = _make_synthetic_qwenscope_sae(d_model=16, d_sae=32)

        slices, rep = mine_cognition_slices_from_pairs(
            backend,
            model,
            tok,
            pairs,
            {1: pp_sae, 2: w64k_sae},
            entity_terms=["George"],
            num_pos=4,
            num_neg=3,
        )
        self.assertEqual(rep["by_layer"]["1"]["partition"], "B_content")
        self.assertEqual(rep["by_layer"]["2"]["partition"], "full")
        self.assertTrue(np.all(slices[1]["pos_indices"] < 16))
        self.assertTrue(np.all(slices[1]["neg_indices"] < 16))
        self.assertNotIn("sensitivity_G_pos", slices[1])
        self.assertNotIn("sensitivity_G_pos", slices[2])
        self.assertFalse(rep["by_layer"]["1"]["has_sensitivity_G"])
        self.assertFalse(rep["by_layer"]["1"]["apply_b_dec_to_input"])
        self.assertFalse(rep["by_layer"]["2"]["apply_b_dec_to_input"])


class _DummyAttitudeAssembler(BaseAttitudeAssembler):
    def extract_recipes(self, book_text: str, llm_client: Any, **kwargs: Any) -> List[Any]:
        return [{"rule_id": "protect_fragile", "text": book_text[:40]}]

    def compile_attitude_slot(
        self,
        recipes: Any,
        backend: Any,
        model: Any,
        tokenizer: Any,
        sae_by_layer: Any,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return {
            "attitude_meta": {
                "mode": "active",
                "num_rules": len(list(recipes)),
                "assembler": "DummyAttitudeAssembler",
            },
            "report": {"compiled_rules": len(list(recipes))},
        }


class TestForgeAndEvaluateV23(unittest.TestCase):
    def test_forge_cli_4bit_rejection_and_missing_attitude_plugin(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = os.path.join(tmpdir, "book.txt")
            with open(book_path, "w", encoding="utf-8") as f:
                f.write("A calm wind crossed the quiet courtyard at dusk.\n" * 10)

            with self.assertRaises(ValueError) as ctx_4bit:
                forge_cartridge(
                    book=book_path,
                    output_dir=os.path.join(tmpdir, "out_4bit"),
                    precision="4bit",
                )
            self.assertIn("4-bit", str(ctx_4bit.exception))

            with self.assertRaises(TypeError) as ctx_att:
                forge_cartridge(
                    book=book_path,
                    output_dir=os.path.join(tmpdir, "out_att"),
                    slots="style,attitude",
                    attitude_assembler=object(),
                )
            self.assertIn("BaseAttitudeAssembler", str(ctx_att.exception))

            args = build_forge_arg_parser().parse_args(
                [
                    "--book",
                    book_path,
                    "--output_dir",
                    os.path.join(tmpdir, "out_cli"),
                    "--slots",
                    "style,cognition",
                    "--max_ppl_ratio",
                    "1.20",
                    "--max_rep4",
                    "0.03",
                ]
            )
            self.assertEqual(args.slots, "style,cognition")
            self.assertAlmostEqual(args.max_ppl_ratio, 1.20)
            self.assertIsNone(args.style_alpha)
            self.assertIsNone(args.style_alpha_neg)
            self.assertIsNone(args.style_max_ratio)
            self.assertIsNone(args.style_num_neg_features)
            self.assertAlmostEqual(args.cognition_alpha_pos, 2.8)
            self.assertAlmostEqual(args.cognition_alpha_neg, 1.3)
            self.assertAlmostEqual(args.cognition_max_ratio, 0.18)

    def test_extract_only_and_attitude_stub_loader(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = os.path.join(tmpdir, "book.txt")
            work_dir = os.path.join(tmpdir, "work")
            out_dir = os.path.join(tmpdir, "card")
            with open(book_path, "w", encoding="utf-8") as f:
                f.write("Rain drifted along the crooked eaves.\n" * 20)

            mock_llm = _MockForgeLLMClient(language="en")
            res = forge_cartridge(
                book=book_path,
                output_dir=out_dir,
                work_dir=work_dir,
                slots="style,cognition",
                extract_only=True,
                llm_client=mock_llm,
                max_chunks=1,
            )
            self.assertEqual(res["status"], "extract_only")
            self.assertTrue(os.path.isfile(os.path.join(work_dir, "style_data.json")))
            self.assertTrue(os.path.isfile(os.path.join(work_dir, "cognition_pairs.json")))
            self.assertTrue(os.path.isfile(os.path.join(work_dir, "extraction_summary.json")))

            # Verify load_cartridge_bundle tolerates optional "attitude" stub in v2.3 manifest
            stub_dir = os.path.join(tmpdir, "stub_card")
            assemble_v2_1_soul_cartridge(
                stub_dir,
                name="AttitudeStubTest",
                manifest_version="2.3",
                attitude_meta={"mode": "pending"},
            )
            cfg = load_cartridge_bundle(stub_dir)
            self.assertEqual(cfg.version, "2.3")
            self.assertEqual(cfg.attitude_meta, {"mode": "pending"})

    @unittest.skipUnless(HAS_TORCH, "PyTorch + transformers required")
    def test_end_to_end_forge_v23_concepts_attitude_export_and_eval_ppl(self):
        model = _make_torch_toy_qwen2(d_model=16, num_layers=3)
        tok = ToyForgeTokenizer()
        backend = create_backend("torch")
        mock_llm = _MockForgeLLMClient(language="en")

        pp_style = _make_synthetic_pp_msae(d_model=16, d_content=16, d_sae=32)
        w64k_cog = _make_synthetic_qwenscope_sae(d_model=16, d_sae=32)

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = os.path.join(tmpdir, "little_prince_en.txt")
            with open(book_path, "w", encoding="utf-8") as f:
                f.write("George walked near B612 under quiet stars.\n" * 20)

            ppl_file = os.path.join(tmpdir, "ppl.txt")
            with open(ppl_file, "w", encoding="utf-8") as f:
                f.write("Modern software testing keeps services reliable.\n")
                f.write("Cooking dinner quickly requires simple fresh ingredients.\n")

            concepts_cfg = FacetedConceptConfig(
                pack_id="prince_facets",
                model_repo="Qwen/Qwen3-8B",
                entities={
                    "george": ConceptEntityCore(
                        entity_id="george",
                        anchor_aliases=["George"],
                        core_capsule="Twin prankster.",
                        exclude_aliases=["Georgia"],
                        core_token_ids=np.array([10, 11], dtype=np.int32),
                    )
                },
                facets=[
                    ConceptFacetItem(
                        facet_id="george_ee",
                        entity_id="george",
                        facet_type="type_ee",
                        anchor_aliases=["George"],
                        secondary_aliases=["B612"],
                        capsule_text="Shared twin memory.",
                        capsule_token_ids=np.array([12, 13], dtype=np.int32),
                    )
                ],
            )
            concepts_path = os.path.join(tmpdir, "prince_facets.safetensors")
            save_faceted_concepts_safetensors(concepts_path, concepts_cfg)

            out_dir = os.path.join(tmpdir, "forged_v23")
            work_dir = os.path.join(tmpdir, "work")
            res = forge_cartridge(
                book=book_path,
                name="Prince_v23",
                output_dir=out_dir,
                work_dir=work_dir,
                slots="style,cognition,attitude,concepts",
                language="en",
                backend=backend,
                model_path="Qwen/Qwen3-8B",
                precision="bf16",
                style_sae_map={2: pp_style},
                cognition_sae_map={1: w64k_cog},
                concepts_pack=concepts_path,
                attitude_assembler=_DummyAttitudeAssembler(),
                llm_client=mock_llm,
                model=model,
                tokenizer=tok,
                ppl_texts_file=ppl_file,
                max_ppl_ratio=5.0,
                max_rep4=0.50,
                max_chunks=1,
                gate_prompts=["How do you debug memory leaks?", "How do you brew coffee?"],
            )
            self.assertEqual(res["status"], "forged")
            self.assertEqual(res["manifest_version"], "2.3")

            with open(os.path.join(out_dir, "manifest.json"), "r", encoding="utf-8") as f:
                manifest = json.load(f)
            self.assertEqual(manifest["version"], "2.3")
            self.assertNotIn("logic", manifest)
            self.assertEqual(manifest["concept"], {"mode": "disabled"})
            self.assertEqual(manifest["style"]["clamp_mode"], "group_a_active_only")
            self.assertAlmostEqual(manifest["style"]["alpha_pos_by_layer"]["2"], 0.85)
            self.assertAlmostEqual(manifest["style"]["alpha_neg_by_layer"]["2"], 0.75)
            self.assertAlmostEqual(manifest["style"]["max_delta_ratio"], 0.11)
            self.assertEqual(manifest["cognition"]["clamp_mode"], "group_b_threshold_band")
            self.assertAlmostEqual(manifest["cognition"]["alpha_pos_by_layer"]["1"], 2.8)
            self.assertAlmostEqual(manifest["cognition"]["alpha_neg_by_layer"]["1"], 1.3)
            self.assertAlmostEqual(manifest["cognition"]["max_delta_ratio"], 0.18)
            self.assertEqual(manifest["max_delta_ratio_by_layer"], {"1": 0.22, "2": 0.22})
            self.assertEqual(manifest["concepts"]["type"], "faceted_concept_pack")
            self.assertEqual(manifest["attitude"]["mode"], "active")
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "concepts", "faceted_concepts.safetensors")))

            with open(os.path.join(out_dir, "assembly_report.json"), "r", encoding="utf-8") as f:
                asm_rep = json.load(f)
            self.assertIn("factory_gate", asm_rep)
            self.assertIsNotNone(asm_rep["factory_gate"]["perplexity_gate"])
            self.assertIn("passed_gate", asm_rep["factory_gate"]["perplexity_gate"])

            # export_composed_cartridge MUST preserve version "2.3"
            composed_dir = os.path.join(tmpdir, "composed_v23")
            export_composed_cartridge(composed_dir, out_dir, name="Prince_Composed_v23")
            with open(os.path.join(composed_dir, "manifest.json"), "r", encoding="utf-8") as f:
                comp_manifest = json.load(f)
            self.assertEqual(comp_manifest["version"], "2.3")
            reloaded = load_cartridge_bundle(composed_dir)
            self.assertEqual(reloaded.version, "2.3")
            self.assertIsNotNone(reloaded.faceted_concepts)
            self.assertEqual(reloaded.attitude_meta["mode"], "active")

            # evaluate.py CLI + run_evaluation --ppl_texts_file & --max_ppl_ratio
            eval_args = build_evaluate_arg_parser().parse_args(
                [
                    "--cartridges",
                    out_dir,
                    "--ppl_texts_file",
                    ppl_file,
                    "--max_ppl_ratio",
                    "1.30",
                    "--skip_llm_judge",
                ]
            )
            self.assertEqual(eval_args.ppl_texts_file, ppl_file)
            self.assertAlmostEqual(eval_args.max_ppl_ratio, 1.30)

            json_out = os.path.join(tmpdir, "bench.json")
            md_out = os.path.join(tmpdir, "bench.md")
            eval_rep = run_evaluation(
                cartridges=[out_dir],
                model_path="Qwen/Qwen3-8B",
                backend_name=backend,
                prompts=["Explain unit testing cleanly."],
                max_tokens=4,
                temperature=0.0,
                skip_llm_judge=True,
                ppl_texts_file=ppl_file,
                max_ppl_ratio=5.0,
                report_json=json_out,
                report_md=md_out,
                model=model,
                tokenizer=tok,
                quiet=True,
            )
            cart_sys = eval_rep["systems"]["Prince_v23"]
            self.assertIn("perplexity_gate", cart_sys)
            self.assertIn("ppl_ratio", cart_sys["perplexity_gate"])
            with open(md_out, "r", encoding="utf-8") as f:
                md_txt = f.read()
            self.assertIn("## Perplexity Gate", md_txt)
            self.assertIn("Prince_v23", md_txt)

            # Without ppl_texts_file -> backwards-compatible report (no Perplexity Gate section)
            eval_rep_no_ppl = run_evaluation(
                cartridges=[out_dir],
                model_path="Qwen/Qwen3-8B",
                backend_name=backend,
                prompts=["Explain unit testing cleanly."],
                max_tokens=4,
                temperature=0.0,
                skip_llm_judge=True,
                report_json=None,
                report_md=None,
                model=model,
                tokenizer=tok,
                quiet=True,
            )
            self.assertNotIn("perplexity_gate", eval_rep_no_ppl["systems"]["Prince_v23"])
            self.assertNotIn("## Perplexity Gate", format_markdown_report(eval_rep_no_ppl))


class TestForgeConfigDefaultsV23(unittest.TestCase):
    def test_config_yaml_forge_section_parses_cleanly_with_zero_secrets(self):
        cfg_path = os.path.join(_REPO_ROOT, "pipeline", "config.yaml")
        old_llm = os.environ.pop("CARTRIDGE_LLM_API_KEY", None)
        old_emb = os.environ.pop("CARTRIDGE_EMBEDDING_API_KEY", None)
        try:
            cfg = load_pipeline_config(cfg_path, dotenv_path=None)
        finally:
            if old_llm is not None:
                os.environ["CARTRIDGE_LLM_API_KEY"] = old_llm
            if old_emb is not None:
                os.environ["CARTRIDGE_EMBEDDING_API_KEY"] = old_emb

        self.assertTrue(is_placeholder_secret(cfg["llm"]["api_key"]))
        self.assertTrue(is_placeholder_secret(cfg["embedding"]["api_key"]))

        forge_cfg = cfg.get("forge")
        self.assertIsInstance(forge_cfg, dict)
        self.assertEqual(forge_cfg["default_model"], "Qwen/Qwen3-8B")
        self.assertEqual(forge_cfg["default_style_layer_roles"], {24: "style"})
        maps = forge_cfg["default_sae_maps"]
        self.assertNotIn(18, maps["style_zh"])
        self.assertIn(24, maps["style_zh"])
        self.assertNotIn(18, maps["style_en"])
        self.assertIn(24, maps["style_en"])
        self.assertIn(15, maps["cognition"])
        self.assertIn(18, maps["cognition"])
        s1_cfg = forge_cfg.get("slot1_style")
        self.assertIsInstance(s1_cfg, dict)
        self.assertEqual(s1_cfg["layers"], [24])
        self.assertEqual(s1_cfg["clamp_mode"], "group_a_active_only")
        self.assertAlmostEqual(s1_cfg["alpha_pos"], 0.85)
        self.assertAlmostEqual(s1_cfg["alpha_neg"], 0.75)
        self.assertAlmostEqual(s1_cfg["max_delta_ratio"], 0.11)
        self.assertEqual(s1_cfg["num_neg_features"], 12)
        self.assertAlmostEqual(s1_cfg["max_pos_rate"], 0.12)

    @unittest.skipUnless(HAS_TORCH, "PyTorch + transformers required")
    def test_zh_and_en_forge_defaults_override_and_missing_config_error(self):
        cfg_path = os.path.join(_REPO_ROOT, "pipeline", "config.yaml")
        model = _make_torch_toy_qwen2(d_model=16, num_layers=26)
        tok = ToyForgeTokenizer()
        backend = create_backend("torch")

        pp_style = _make_synthetic_pp_msae(d_model=16, d_content=16, d_sae=32)
        w64k_sae = _make_synthetic_qwenscope_sae(d_model=16, d_sae=32)

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Chinese book -> resolves style_zh (PP-MSAE L24) + cognition (L15/L18) + layer_roles
            zh_book = os.path.join(tmpdir, "zh_book.txt")
            with open(zh_book, "w", encoding="utf-8") as f:
                f.write("小王子在夜色里看着屋檐下的灯火慢慢发亮。\n" * 15)

            sae_calls_zh: List[tuple] = []

            def _mock_load_sae(path_or_repo: str, layer: int = None, **kwargs: Any) -> PretrainedSAE:
                sae_calls_zh.append((path_or_repo, int(layer)))
                if "pp_msae" in path_or_repo:
                    return pp_style
                return w64k_sae

            zh_out = os.path.join(tmpdir, "zh_card")
            with patch("pipeline.miners.cognition_miner.load_pretrained_sae", side_effect=_mock_load_sae):
                zh_res = forge_cartridge(
                    book=zh_book,
                    output_dir=zh_out,
                    work_dir=os.path.join(tmpdir, "zh_work"),
                    slots="style,cognition",
                    language="auto",
                    backend=backend,
                    model_path="Qwen/Qwen3-8B",
                    precision="bf16",
                    config_path=cfg_path,
                    llm_client=_MockForgeLLMClient(language="zh"),
                    model=model,
                    tokenizer=tok,
                    skip_gate=True,
                    max_chunks=1,
                )

            self.assertEqual(zh_res["status"], "forged")
            self.assertFalse(
                any(layer == 18 and "pp_msae" in path for path, layer in sae_calls_zh)
            )
            self.assertTrue(
                any(
                    layer == 24 and path.endswith("winner_pp_msae_L24.safetensors")
                    for path, layer in sae_calls_zh
                )
            )
            self.assertIn(("Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50", 15), sae_calls_zh)
            self.assertIn(("Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50", 18), sae_calls_zh)

            with open(os.path.join(zh_out, "manifest.json"), "r", encoding="utf-8") as f:
                zh_manifest = json.load(f)
            self.assertEqual(zh_manifest["style"]["layer_roles"], {"24": "style"})
            self.assertEqual(zh_manifest["style"]["clamp_mode"], "group_a_active_only")
            self.assertEqual(sorted(zh_manifest["cognition"]["files"].keys()), ["15", "18"])
            self.assertAlmostEqual(zh_manifest["style"]["alpha_pos_by_layer"]["24"], 0.85)
            self.assertAlmostEqual(zh_manifest["style"]["alpha_neg_by_layer"]["24"], 0.75)
            self.assertAlmostEqual(zh_manifest["style"]["max_delta_ratio"], 0.11)
            self.assertAlmostEqual(zh_manifest["cognition"]["alpha_pos_by_layer"]["15"], 2.8)
            self.assertAlmostEqual(zh_manifest["cognition"]["alpha_pos_by_layer"]["18"], 2.8)
            self.assertAlmostEqual(zh_manifest["cognition"]["alpha_neg_by_layer"]["15"], 1.3)
            self.assertAlmostEqual(zh_manifest["cognition"]["alpha_neg_by_layer"]["18"], 1.3)
            self.assertAlmostEqual(zh_manifest["cognition"]["max_delta_ratio"], 0.18)
            self.assertEqual(
                zh_manifest["max_delta_ratio_by_layer"],
                {"15": 0.22, "18": 0.25, "24": 0.22},
            )

            # 2. English book -> resolves style_en (W64K L24) + cognition (W64K L15/L18)
            en_book = os.path.join(tmpdir, "en_book.txt")
            with open(en_book, "w", encoding="utf-8") as f:
                f.write("Rain drifted along the crooked eaves near B612 at dusk.\n" * 15)

            sae_calls_en: List[tuple] = []

            def _mock_load_sae_en(path_or_repo: str, layer: int = None, **kwargs: Any) -> PretrainedSAE:
                sae_calls_en.append((path_or_repo, int(layer)))
                return w64k_sae

            en_out = os.path.join(tmpdir, "en_card")
            with patch("pipeline.miners.cognition_miner.load_pretrained_sae", side_effect=_mock_load_sae_en):
                forge_cartridge(
                    book=en_book,
                    output_dir=en_out,
                    work_dir=os.path.join(tmpdir, "en_work"),
                    slots="style,cognition",
                    language="auto",
                    backend=backend,
                    model_path="Qwen/Qwen3-8B",
                    precision="bf16",
                    config_path=cfg_path,
                    llm_client=_MockForgeLLMClient(language="en"),
                    model=model,
                    tokenizer=tok,
                    skip_gate=True,
                    max_chunks=1,
                )

            self.assertEqual(
                sae_calls_en,
                [
                    ("Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50", 24),
                    ("Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50", 15),
                    ("Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50", 18),
                ],
            )

            # 3. Explicit style_sae_map / cognition_sae_map overrides config defaults
            override_out = os.path.join(tmpdir, "override_card")
            with patch(
                "pipeline.miners.cognition_miner.load_pretrained_sae",
                side_effect=AssertionError("load_pretrained_sae must not be called when explicit maps provided"),
            ):
                forge_cartridge(
                    book=en_book,
                    output_dir=override_out,
                    work_dir=os.path.join(tmpdir, "en_work"),
                    slots="style,cognition",
                    language="en",
                    backend=backend,
                    model_path="Qwen/Qwen3-8B",
                    precision="bf16",
                    style_sae_map={2: pp_style},
                    cognition_sae_map={1: w64k_sae},
                    config_path=cfg_path,
                    llm_client=_MockForgeLLMClient(language="en"),
                    model=model,
                    tokenizer=tok,
                    skip_gate=True,
                    max_chunks=1,
                )
            with open(os.path.join(override_out, "manifest.json"), "r", encoding="utf-8") as f:
                ov_manifest = json.load(f)
            self.assertEqual(ov_manifest["style"]["layers"], [2])
            self.assertEqual(ov_manifest["style"]["layer_roles"], {"2": "style"})
            self.assertEqual(sorted(ov_manifest["cognition"]["files"].keys()), ["1"])
            self.assertEqual(ov_manifest["max_delta_ratio_by_layer"], {"1": 0.22, "2": 0.22})

            # 3b. Explicit gain & max_delta_ratio_by_layer overrides are respected
            custom_gain_out = os.path.join(tmpdir, "custom_gain_card")
            forge_cartridge(
                book=en_book,
                output_dir=custom_gain_out,
                work_dir=os.path.join(tmpdir, "en_work"),
                slots="style,cognition",
                language="en",
                backend=backend,
                model_path="Qwen/Qwen3-8B",
                precision="bf16",
                style_sae_map={18: pp_style},
                cognition_sae_map={15: w64k_sae},
                style_alpha=1.9,
                style_max_ratio=0.17,
                cognition_alpha_pos=2.5,
                cognition_alpha_neg=1.1,
                cognition_max_ratio=0.16,
                max_delta_ratio_by_layer={15: 0.19, 18: 0.21},
                config_path=cfg_path,
                llm_client=_MockForgeLLMClient(language="en"),
                model=model,
                tokenizer=tok,
                skip_gate=True,
                max_chunks=1,
            )
            with open(os.path.join(custom_gain_out, "manifest.json"), "r", encoding="utf-8") as f:
                cg_manifest = json.load(f)
            self.assertAlmostEqual(cg_manifest["style"]["alpha_pos_by_layer"]["18"], 1.9)
            self.assertAlmostEqual(cg_manifest["style"]["max_delta_ratio"], 0.17)
            self.assertAlmostEqual(cg_manifest["cognition"]["alpha_pos_by_layer"]["15"], 2.5)
            self.assertAlmostEqual(cg_manifest["cognition"]["alpha_neg_by_layer"]["15"], 1.1)
            self.assertAlmostEqual(cg_manifest["cognition"]["max_delta_ratio"], 0.16)
            self.assertEqual(cg_manifest["max_delta_ratio_by_layer"], {"15": 0.19, "18": 0.21})

            # 4. Custom config missing `forge:` section still raises ValueError when SAE maps omitted
            no_forge_cfg = os.path.join(tmpdir, "no_forge_config.yaml")
            with open(no_forge_cfg, "w", encoding="utf-8") as f:
                f.write("llm:\n  format: openai\n  api_key: ''\n")

            with self.assertRaises(ValueError):
                forge_cartridge(
                    book=en_book,
                    output_dir=os.path.join(tmpdir, "missing_map_out"),
                    work_dir=os.path.join(tmpdir, "en_work"),
                    slots="style,cognition",
                    language="en",
                    backend=backend,
                    model_path="Qwen/Qwen3-8B",
                    precision="bf16",
                    config_path=no_forge_cfg,
                    llm_client=_MockForgeLLMClient(language="en"),
                    model=model,
                    tokenizer=tok,
                    skip_gate=True,
                    max_chunks=1,
                )


def _make_toy_gearbox_cfg(d_model: int = 16, k_soft: int = 4) -> GearboxRuntimeConfig:
    rng = np.random.default_rng(2020)
    tracks = {}
    for l_idx, lang in enumerate(("en", "zh")):
        w_p = np.zeros((2, d_model), dtype=np.float32)
        w_p[0, 0] = 1.0
        w_p[1, 1] = 1.0
        w_t = np.zeros((2, d_model), dtype=np.float32)
        w_t[0, 2] = 1.0
        w_t[1, 3] = 1.0
        sp = GearboxDialSlice(
            layer=0,
            factor_name="A",
            feature_indices=np.array([10 + l_idx * 10, 11 + l_idx * 10], dtype=np.int64),
            W_enc=w_p,
            b_enc=np.zeros((2,), dtype=np.float32),
            theta=np.array([0.2, 0.2], dtype=np.float32),
            ref_levels_p75=np.array([1.0, 1.0], dtype=np.float32),
            apply_b_dec_to_input=False,
        )
        st = GearboxDialSlice(
            layer=0,
            factor_name="B",
            feature_indices=np.array([100 + l_idx * 10, 101 + l_idx * 10], dtype=np.int64),
            W_enc=w_t,
            b_enc=np.zeros((2,), dtype=np.float32),
            theta=np.array([0.2, 0.2], dtype=np.float32),
            ref_levels_p75=np.array([1.0, 1.0], dtype=np.float32),
            apply_b_dec_to_input=False,
        )
        p_raw = rng.normal(0.0, 1.0, size=(k_soft, d_model)).astype(np.float32)
        p_raw /= np.linalg.norm(p_raw, axis=-1, keepdims=True)
        gear = GearboxGearEntry(
            gear_name=CANONICAL_GEARBOX_CLUTCH_NAME,
            lang=lang,
            p_soft=(p_raw * 0.9).astype(np.float32),
            r0=0.9,
            manifold_band_ratio=0.25,
            k_soft=k_soft,
            system_prompt=f"sys:{lang}",
            kl_window_tokens=48,
            slot_mode="turn_local_pre_assistant",
        )
        tracks[lang] = GearboxTrackConfig(
            lang=lang,
            dial_layer=0,
            slice_prose_intent=sp,
            slice_tech_intent=st,
            w_prose=np.array([2.5, 1.0], dtype=np.float32),
            w_tech=np.array([3.0, 1.0], dtype=np.float32),
            bias=-0.5,
            temperature=0.5,
            gate_deadzone=0.25,
            latest_turn_window_tokens=96,
            skip_prefix_positions=2,
            gears={CANONICAL_GEARBOX_CLUTCH_NAME: gear},
            default_gear=CANONICAL_GEARBOX_CLUTCH_NAME,
        )
    return GearboxRuntimeConfig(
        gearbox_id="chassis_gearbox_test",
        format_id=GEARBOX_CLUTCH_FORMAT_ID,
        model_repo="Qwen/Qwen3-8B",
        tracks=tracks,
        fade_schedule=GearboxFadeSchedule(fade_start_step=2, fade_biases=(-2.0, -5.0, -10.0, -10000.0)),
    )


class TestChassisGearboxDefaultsV23(unittest.TestCase):
    def test_config_yaml_chassis_section_parses_with_zero_secrets(self):
        cfg_path = os.path.join(_REPO_ROOT, "pipeline", "config.yaml")
        old_llm = os.environ.pop("CARTRIDGE_LLM_API_KEY", None)
        old_emb = os.environ.pop("CARTRIDGE_EMBEDDING_API_KEY", None)
        try:
            cfg = load_pipeline_config(cfg_path, dotenv_path=None)
        finally:
            if old_llm is not None:
                os.environ["CARTRIDGE_LLM_API_KEY"] = old_llm
            if old_emb is not None:
                os.environ["CARTRIDGE_EMBEDDING_API_KEY"] = old_emb

        self.assertTrue(is_placeholder_secret(cfg["llm"]["api_key"]))
        self.assertTrue(is_placeholder_secret(cfg["embedding"]["api_key"]))
        chassis_cfg = cfg.get("chassis")
        self.assertIsInstance(chassis_cfg, dict)
        gb_map = chassis_cfg.get("default_gearbox_by_model")
        self.assertIsInstance(gb_map, dict)
        self.assertEqual(
            gb_map.get("qwen3-8b"),
            "chassis/qwen3_8b_gearbox_v2_delta.safetensors",
        )

    @unittest.skipUnless(HAS_TORCH, "PyTorch + transformers required")
    def test_chassis_gearbox_automount_no_gearbox_and_dim_mismatch(self):
        model_d16 = _make_torch_toy_qwen2(d_model=16, num_layers=3)
        tok = ToyForgeTokenizer()
        backend = create_backend("torch")

        with tempfile.TemporaryDirectory() as tmpdir:
            gb_d16_path = os.path.join(tmpdir, "gb_d16.safetensors")
            save_gearbox_v2_safetensors(gb_d16_path, _make_toy_gearbox_cfg(d_model=16))

            gb_d32_path = os.path.join(tmpdir, "gb_d32.safetensors")
            save_gearbox_v2_safetensors(gb_d32_path, _make_toy_gearbox_cfg(d_model=32))

            cfg_match_path = os.path.join(tmpdir, "cfg_match.yaml")
            with open(cfg_match_path, "w", encoding="utf-8") as f:
                f.write(
                    "llm:\n  format: openai\n  api_key: ''\n"
                    "chassis:\n  default_gearbox_by_model:\n"
                    f"    qwen3-8b: \"{gb_d16_path}\"\n"
                )

            cfg_mismatch_path = os.path.join(tmpdir, "cfg_mismatch.yaml")
            with open(cfg_mismatch_path, "w", encoding="utf-8") as f:
                f.write(
                    "llm:\n  format: openai\n  api_key: ''\n"
                    "chassis:\n  default_gearbox_by_model:\n"
                    f"    qwen3-8b: \"{gb_d32_path}\"\n"
                )

            card_dir = os.path.join(tmpdir, "v23_card")
            assemble_v2_1_soul_cartridge(
                card_dir,
                name="NoGearboxCard",
                base_model="Qwen/Qwen3-8B",
                manifest_version="2.3",
            )

            # 1. Auto-mounts when model_hint + d_model match, and persists across load_cartridge
            player = CartridgePlayer(
                model_path="Qwen/Qwen3-8B",
                cartridge=card_dir,
                backend=backend,
                precision="bf16",
                model=model_d16,
                tokenizer=tok,
                config_path=cfg_match_path,
                quiet=True,
            )
            self.assertTrue(player.gearbox_active())
            self.assertIsNotNone(player._gearbox_cfg)
            self.assertEqual(player._gearbox_cfg.gearbox_id, "chassis_gearbox_test")
            player.load_cartridge(card_dir)
            self.assertTrue(player.gearbox_active())

            # 2. Skips cleanly when no_gearbox=True
            player_disabled = CartridgePlayer(
                model_path="Qwen/Qwen3-8B",
                cartridge=card_dir,
                backend=backend,
                precision="bf16",
                model=model_d16,
                tokenizer=tok,
                no_gearbox=True,
                config_path=cfg_match_path,
                quiet=True,
            )
            self.assertFalse(player_disabled.gearbox_active())
            self.assertIsNone(player_disabled._gearbox_cfg)

            # 3. Skips cleanly when loaded toy model d_model (16) != Gearbox d_model (32)
            player_mismatch = CartridgePlayer(
                model_path="Qwen/Qwen3-8B",
                cartridge=card_dir,
                backend=backend,
                precision="bf16",
                model=model_d16,
                tokenizer=tok,
                config_path=cfg_mismatch_path,
                quiet=True,
            )
            self.assertFalse(player_mismatch.gearbox_active())
            self.assertIsNone(player_mismatch._gearbox_cfg)

            # 4. Play CLI --config support
            play_args = build_play_arg_parser().parse_args(
                ["--cartridge", card_dir, "--config", cfg_match_path]
            )
            self.assertEqual(play_args.config, cfg_match_path)

    def test_compare_cli_gearbox_and_config_flags(self):
        parser = compare.build_arg_parser()
        args = parser.parse_args(
            [
                "--cartridge",
                "cartridges/demo",
                "--gearbox",
                "cartridges/gb.safetensors",
                "--no_gearbox",
                "--gearbox_lang",
                "zh",
                "--gearbox_fade_start",
                "64",
                "--config",
                "pipeline/config.yaml",
            ]
        )
        self.assertEqual(args.gearbox, "cartridges/gb.safetensors")
        self.assertTrue(args.no_gearbox)
        self.assertEqual(args.gearbox_lang, "zh")
        self.assertEqual(args.gearbox_fade_start, 64)
        self.assertEqual(args.config, "pipeline/config.yaml")


class TestModularArchitectureAndSlot3ReservationV24(unittest.TestCase):
    def test_backward_compatible_facades_and_slot3_attitude_reservation(self):
        import pipeline.backends as backends_pkg
        import pipeline.backends.base as base_facade
        import pipeline.cognition_miner as cog_facade
        import pipeline.faceted_concepts as fc_facade
        import pipeline.soul_assembler as soul_facade
        import pipeline.style_miner as style_facade
        import play as play_facade
        from pipeline.miners.cognition_miner import extract_cognition_pairs_from_book as can_extract_cog
        from pipeline.miners.faceted_concepts import save_faceted_concepts_safetensors as can_save_fc
        from pipeline.miners.soul_assembler import assemble_v2_1_soul_cartridge as can_assemble
        from pipeline.miners.style_miner import StyleMiner as CanStyleMiner
        from pipeline.runtime.bundle_io import load_cartridge_bundle as can_load_bundle
        from pipeline.runtime.player import CartridgePlayer as CanPlayer

        self.assertIs(base_facade.load_cartridge_bundle, can_load_bundle)
        self.assertIs(backends_pkg.load_cartridge_bundle, can_load_bundle)
        self.assertIs(play_facade.CartridgePlayer, CanPlayer)
        self.assertIs(style_facade.StyleMiner, CanStyleMiner)
        self.assertIs(cog_facade.extract_cognition_pairs_from_book, can_extract_cog)
        self.assertIs(soul_facade.assemble_v2_1_soul_cartridge, can_assemble)
        self.assertIs(soul_facade.BaseAttitudeAssembler, BaseAttitudeAssembler)
        self.assertIs(fc_facade.save_faceted_concepts_safetensors, can_save_fc)

        slot3_spec = AttitudeDataSlotSpec()
        self.assertEqual(slot3_spec.slot_index, 3)
        self.assertEqual(slot3_spec.slot_name, "attitude")
        self.assertEqual(slot3_spec.status, "reserved")
        pair = SceneReplyPair(scene_id="s1", scene_text="scene", character_reply="reply")
        self.assertEqual(pair.scene_id, "s1")


if __name__ == "__main__":
    unittest.main()
