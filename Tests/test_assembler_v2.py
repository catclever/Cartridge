"""
Unit Tests for LSA-Cartridge v2 Unified Dual-Backend Assembler (`Tests/test_assembler_v2.py`):
  1. Prompt preservation & `SAE_FEATURE_SEMANTIC_AUDIT_PROMPT` JSON schema formatting.
  2. Three-Stage Debiasing Sieve (`compute_style_sae_slice`):
     - Feature A (`fid=2`, shared entity `"玫瑰"` in both pos & neg) -> rejected by Filter 1.
     - Feature B (`fid=5`, single-sentence outlier `"流星"` in 1/8 pos) -> rejected by Filter 2.
     - Feature C (`fid=9`, leaked topic noun `"火山"` in 5/8 pos, 0/8 neg) -> rejected by Filter 3 (`CONCRETE_ENTITY_TOPIC`).
     - Features D..G (`fid=12, 17, 23, 31`, rhetorical/syntactic markers) -> selected (`COGNITION_RHETORIC_SYNTAX`).
  3. End-to-end Cartridge v2.0 assembly (`assemble_cartridge`), `< 1 MB` `style_sae_slice.safetensors`,
     unit-L2 `W_dec_slice` columns, `-W_enc_slice @ b_dec` centering fold, `style_features_report.json`,
     `manifest.json` (`version: "2.0"`, `concept.mode == "lexical_match_only"`), and cross-backend
     round-trip loading & forward Soft Clamping via `load_cartridge_bundle` on both `MLXBackend` and `TorchBackend`.
  4. Offline `--skip_llm_audit`, no-API-key graceful fallback, `--style_mode repe` backward compatibility,
     disk `.safetensors` SAE loading, and `assembler_pt.py` `--backend torch` delegation.
"""

import importlib.util
import json
import os
import tempfile
import unittest
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file as save_safetensors_numpy

from pipeline import assembler, assembler_pt
from pipeline.backends import create_backend, load_cartridge_bundle
from pipeline.libs import prompts
from pipeline.libs.sae_loader import PretrainedSAE, load_sae_slice_safetensors

HAS_MLX = importlib.util.find_spec("mlx.core") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


class WordLevelToyTokenizer:
    """
    Deterministic multi-character Chinese word tokenizer with explicit special control tokens
    so `tokenizer.decode([tok_id])` cleanly recovers semantic tokens (`玫瑰`, `流星`, `火山`, `轻轻`, etc.).
    """

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    im_end_token_id = 4
    all_special_ids = [0, 1, 2, 3, 4]

    WORD_TO_ID: Dict[str, int] = {
        "玫瑰": 10,  # Feature A (fid=2): shared entity in pos & neg -> rejected by Filter 1
        "流星": 11,  # Feature B (fid=5): single-sentence outlier -> rejected by Filter 2
        "火山": 12,  # Feature C (fid=9): leaked topic noun -> rejected by Filter 3
        "轻轻": 13,  # Feature D (fid=12): gentle adverbial cadence -> selected
        "温柔": 14,  # Feature E (fid=17): emotional restraint -> selected
        "呢": 15,    # Feature F (fid=23): childlike modal particle -> selected
        "静静": 16,  # Feature G (fid=31): contemplative rhythm -> selected
        "狐狸": 17,
        "驯养": 18,
        "犬科": 19,
    }

    def __init__(self):
        self.id_to_word: Dict[int, str] = {v: k for k, v in self.WORD_TO_ID.items()}
        self._sorted_words = sorted(self.WORD_TO_ID.keys(), key=len, reverse=True)

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids: List[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for w in self._sorted_words:
                if text.startswith(w, i):
                    ids.append(self.WORD_TO_ID[w])
                    i += len(w)
                    matched = True
                    break
            if not matched:
                ch = text[i]
                tid = 20 + (ord(ch) % 40)
                self.id_to_word.setdefault(tid, ch)
                ids.append(tid)
                i += 1

        if add_special_tokens:
            return [self.bos_token_id] + ids + [self.eos_token_id]
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        out: List[str] = []
        for raw_id in ids:
            tid = int(raw_id)
            if skip_special_tokens and tid in self.all_special_ids:
                continue
            if tid in self.id_to_word:
                out.append(self.id_to_word[tid])
            elif tid not in self.all_special_ids:
                out.append("字")
        return "".join(out)


class MockAuditLLMClient:
    """Mocked `LLMClient` inspecting peak-highlighted candidate snippets and rejecting `fid=9` (`火山`)."""

    def __init__(self):
        self.api_key = "mock_audit_key_never_sent_over_network"
        self.calls: List[List[Dict[str, str]]] = []

    # [BUG FIX - Peak-Token Scoped Mock Semantic Audit Classification]
    # 1. Problem fixed: Previously `MockAuditLLMClient.chat` checked `"火山" in snippets_joined` across raw
    #    sentence text. Because `"火山"` co-occurred in sentences 0..4 alongside stylistic tokens (`"轻轻"`,
    #    `"温柔"`, `"呢"`, `"静静"`), all 5 Filter-1+2 candidates (`9, 12, 17, 23, 31`) matched `"火山"` in
    #    background sentence text and were classified as `CONCRETE_ENTITY_TOPIC`, leaving 0 style features.
    # 2. Method / logic used: Inspect each snippet's decoded `peak_token` and peak-highlighted marker
    #    `"«火山»"` so classification targets the specific token activating each SAE feature rather than
    #    unhighlighted background words in the same sentence.
    # 3. Caveats: In multi-feature synthetic sentences, always match on `peak_token` or `«token»` markers.
    async def chat(
        self,
        messages: List[Dict[str, str]],
        model: Any = None,
        temperature: Any = 0.0,
        json_mode: bool = True,
    ) -> str:
        self.calls.append(messages)
        prompt_text = messages[-1]["content"]
        marker_start = "Candidate SAE Features:\n"
        marker_end = "\n\nOutput strict JSON"
        s_idx = prompt_text.index(marker_start) + len(marker_start)
        e_idx = prompt_text.index(marker_end, s_idx)
        candidates = json.loads(prompt_text[s_idx:e_idx].strip())

        classifications = []
        style_labels = {
            12: "Gentle reduplicated adverbial cadence marker",
            17: "Tender melancholic emotional restraint tone",
            23: "Childlike conversational modal ending particle",
            31: "Quiet contemplative narrative pause pattern",
        }
        for item in candidates:
            fid = int(item["feature_id"])
            snippets = item.get("top_snippets", [])
            peak_tokens = {str(s.get("peak_token", "")).strip() for s in snippets}
            snippets_joined = " ".join(str(s.get("snippet", "")) for s in snippets)
            if fid == 9 or "火山" in peak_tokens or "«火山»" in snippets_joined:
                classifications.append(
                    {
                        "feature_id": fid,
                        "category": "CONCRETE_ENTITY_TOPIC",
                        "label": "Concrete volcano landform noun trigger",
                    }
                )
            else:
                classifications.append(
                    {
                        "feature_id": fid,
                        "category": "COGNITION_RHETORIC_SYNTAX",
                        "label": style_labels.get(fid, f"Abstract rhetorical style pattern #{fid}"),
                    }
                )
        return json.dumps({"classifications": classifications}, ensure_ascii=False)


class TestPromptsAndLegacyWrapper(unittest.TestCase):
    def test_prompts_preserve_legacy_constants_and_format_sae_audit_prompt(self):
        for const_name in (
            "STYLE_SELECTION_PROMPT",
            "NEGATIVE_GEN_PROMPT",
            "KEYWORD_DISCOVERY_PROMPT",
            "CONTEXT_GEN_PROMPT",
            "LOGIC_EXTRACTION_PROMPT",
            "KEYWORD_REFINEMENT_PROMPT",
            "SAE_FEATURE_SEMANTIC_AUDIT_PROMPT",
        ):
            self.assertTrue(hasattr(prompts, const_name), f"Missing prompt constant {const_name}")
            self.assertIsInstance(getattr(prompts, const_name), str)

        sample_payload = json.dumps(
            [{"feature_id": 12, "top_snippets": [{"peak_token": "轻轻", "snippet": "风«轻轻»吹过"}]}],
            ensure_ascii=False,
        )
        rendered = prompts.SAE_FEATURE_SEMANTIC_AUDIT_PROMPT.format(features_payload=sample_payload)
        self.assertIn("COGNITION_RHETORIC_SYNTAX", rendered)
        self.assertIn("CONCRETE_ENTITY_TOPIC", rendered)
        self.assertIn('"classifications"', rendered)
        self.assertIn("«轻轻»", rendered)

    def test_assembler_pt_injects_torch_backend_by_default(self):
        injected = assembler_pt.inject_default_torch_backend(["--model_path", "dummy/model"])
        self.assertEqual(injected[:2], ["--backend", "torch"])

        preserved = assembler_pt.inject_default_torch_backend(
            ["--backend", "mlx", "--model_path", "dummy/model"]
        )
        self.assertEqual(preserved, ["--backend", "mlx", "--model_path", "dummy/model"])

        preserved_eq = assembler_pt.inject_default_torch_backend(
            ["--backend=mlx", "--model_path", "dummy/model"]
        )
        self.assertEqual(preserved_eq, ["--backend=mlx", "--model_path", "dummy/model"])

        with patch("pipeline.assembler_pt._assembler_main", return_value="delegated_ok") as mock_m:
            res = assembler_pt.main(["--model_path", "dummy/model", "--style_layer", "20"])
            self.assertEqual(res, "delegated_ok")
            mock_m.assert_called_once_with(
                ["--backend", "torch", "--model_path", "dummy/model", "--style_layer", "20"]
            )

    def test_resolve_style_mode_rules(self):
        self.assertEqual(assembler.resolve_style_mode(None, "Qwen/SAE-Res-Test"), "sae")
        self.assertEqual(assembler.resolve_style_mode(None, None), "repe")
        self.assertEqual(assembler.resolve_style_mode("repe", None), "repe")
        self.assertEqual(assembler.resolve_style_mode("sae", "/tmp/layer20.sae.pt"), "sae")
        with self.assertRaises(ValueError):
            assembler.resolve_style_mode("sae", None)


class TestAssemblerV2SieveAndDualBackends(unittest.TestCase):
    def setUp(self):
        self.d_model = 32
        self.d_sae = 48
        self.vocab_size = 64
        self.tokenizer = WordLevelToyTokenizer()
        rng = np.random.default_rng(2026)

        # Orthonormal basis Q [32, 32]: columns 0..15 carry clean semantic/style subspaces;
        # columns 16..31 carry dense background residual mixing.
        q_mat, _ = np.linalg.qr(rng.normal(size=(self.d_model, self.d_model)).astype(np.float64))
        self.Q = q_mat.astype(np.float32)

        # Non-zero SAE decoder centering bias across all 32 coordinates
        self.b_dec = rng.normal(0.0, 0.45, size=(self.d_model,)).astype(np.float32)

        # Build token embedding table [vocab_size, d_model]
        self.embed_weights = np.zeros((self.vocab_size, self.d_model), dtype=np.float32)
        for tid in range(self.vocab_size):
            bg_coeffs = rng.normal(0.0, 0.08, size=(16,)).astype(np.float32)
            self.embed_weights[tid] = self.b_dec + (self.Q[:, 16:] @ bg_coeffs)

        # Inject controlled orthogonal signals into target vocabulary IDs:
        # 10: 玫瑰 -> u_0 (Feature A, fid=2)
        # 11: 流星 -> u_1 (Feature B, fid=5)
        # 12: 火山 -> u_2 (Feature C, fid=9)
        # 13: 轻轻 -> u_3 (Feature D, fid=12)
        # 14: 温柔 -> u_4 (Feature E, fid=17)
        # 15: 呢   -> u_5 (Feature F, fid=23)
        # 16: 静静 -> u_6 (Feature G, fid=31)
        token_signal_specs = [
            (10, 0, 4.2),
            (11, 1, 6.0),
            (12, 2, 4.8),
            (13, 3, 4.6),
            (14, 4, 4.3),
            (15, 5, 4.0),
            (16, 6, 3.8),
            (17, 7, 2.5),  # 狐狸
            (18, 8, 3.2),  # 驯养 (book definition)
            (19, 9, 3.2),  # 犬科 (dictionary definition)
        ]
        for tid, q_col, amp in token_signal_specs:
            self.embed_weights[tid] += amp * self.Q[:, q_col]

        # Residual layer weights operating exclusively in orthogonal background subspace Q[:, 16:]
        # so residual layers are non-trivial while keeping subspaces u_0..u_9 exact across layers.
        bg_basis = self.Q[:, 16:]  # [32, 16]
        m0 = rng.normal(0.0, 0.12, size=(16, 16)).astype(np.float32)
        m1 = rng.normal(0.0, 0.12, size=(16, 16)).astype(np.float32)
        self.layer0_weights = (bg_basis @ m0 @ bg_basis.T).astype(np.float32)
        self.layer1_weights = (bg_basis @ m1 @ bg_basis.T).astype(np.float32)

        # Build synthetic TopK PretrainedSAE with non-unit decoder norms and non-zero b_dec
        W_enc = np.zeros((self.d_sae, self.d_model), dtype=np.float32)
        W_dec = np.zeros((self.d_model, self.d_sae), dtype=np.float32)
        b_enc = np.full((self.d_sae,), -2.0, dtype=np.float32)

        for fid in range(self.d_sae):
            bg_dir = bg_basis @ rng.normal(0.0, 0.25, size=(16,)).astype(np.float32)
            bg_dir = bg_dir / max(float(np.linalg.norm(bg_dir)), 1e-6)
            W_enc[fid] = bg_dir
            W_dec[:, fid] = bg_dir * float(rng.uniform(0.7, 1.6))

        controlled_features = [
            (2, 0, 1.35),   # Feature A: 玫瑰 (shared entity -> Filter 1 rejects)
            (5, 1, 0.80),   # Feature B: 流星 (1/8 pos sentence -> Filter 2 rejects)
            (9, 2, 1.50),   # Feature C: 火山 (5/8 pos topic noun -> Filter 3 rejects)
            (12, 3, 1.75),  # Feature D: 轻轻 (6/8 pos style -> selected)
            (17, 4, 0.65),  # Feature E: 温柔 (5/8 pos style -> selected)
            (23, 5, 1.25),  # Feature F: 呢   (7/8 pos style -> selected)
            (31, 6, 1.90),  # Feature G: 静静 (6/8 pos style -> selected)
        ]
        for fid, q_col, dec_scale in controlled_features:
            u_vec = self.Q[:, q_col]
            W_enc[fid] = u_vec
            W_dec[:, fid] = u_vec * dec_scale
            b_enc[fid] = -0.25

        self.sae = PretrainedSAE(
            W_enc=W_enc,
            W_dec=W_dec,
            b_enc=b_enc,
            b_dec=self.b_dec,
            sae_type="topk",
            top_k=8,
            apply_b_dec_to_input=True,
        )

        # 8 paired (positive, negative) sentences:
        # - 玫瑰 appears in pairs 0..5 in BOTH positive and negative (even with varying lengths!)
        # - 流星 appears ONLY in pair 0 positive (1/8 = 12.5% < 25%)
        # - 火山 appears in pairs 0..4 positive (5/8 = 62.5%), 0 negative
        # - 轻轻 (6/8), 温柔 (5/8), 呢 (7/8), 静静 (6/8) appear only in positive
        self.style_data = {
            "meta": {"source": "小王子.txt", "count": 8},
            "data": [
                {
                    "positive": "夜风轻轻拂过火山旁的玫瑰与流星，温柔地低语呢",
                    "negative": "夜风吹过地面上的那朵玫瑰。",
                },
                {
                    "positive": "他在火山下静静凝望玫瑰，眼神温柔极了呢",
                    "negative": "他在山脚下观察那朵普通的玫瑰花。",
                },
                {
                    "positive": "晨光轻轻落在火山与玫瑰上，万物静静呼吸呢",
                    "negative": "清晨的阳光照射在玫瑰花的叶片表面上。",
                },
                {
                    "positive": "暮色温柔笼罩火山和玫瑰，风儿轻轻吹过呢",
                    "negative": "傍晚时分周围环境里有一朵玫瑰。",
                },
                {
                    "positive": "星夜里火山伴着玫瑰，他静静听着温柔回响呢",
                    "negative": "夜晚可以看到生长在泥土里的玫瑰。",
                },
                {
                    "positive": "沙丘上玫瑰轻轻摇曳，他静静守望远方呢",
                    "negative": "沙漠区域里存在一朵玫瑰植物。",
                },
                {
                    "positive": "旅人轻轻停下脚步，静静感受心底的温柔呢",
                    "negative": "旅行者停下脚步休息片刻。",
                },
                {
                    "positive": "孩子静静仰望夜空，轻轻露出微笑",
                    "negative": "儿童抬头观察夜空景象。",
                },
            ],
        }

        self.keyword_data = {
            "meta": {"source": "小王子.txt", "count": 2},
            "data": [
                {
                    "term": "狐狸",
                    "book_style": "需要用心驯养的独一无二的朋友",
                    "dictionary_style": "哺乳纲食肉目犬科野生动物",
                },
                {
                    "term": "玫瑰",
                    "book_style": "花费了时间用心驯养的花朵",
                    "dictionary_style": "蔷薇科多年生木本植物",
                },
            ],
        }

        self.logic_data = {
            "meta": {"source": "小王子.txt", "count": 1},
            "data": [
                {
                    "premise": "你为玫瑰花费了时间",
                    "conclusion": "她对你变得独一无二",
                    "reason": "投入时间与责任创造意义",
                }
            ],
        }
        self.logic_prompt_arr = rng.normal(0.0, 0.2, size=(20, self.d_model)).astype(np.float32)

    def _build_torch_toy_model(self):
        import torch
        import torch.nn as nn

        d_model = self.d_model

        class ToyTorchLayer(nn.Module):
            def __init__(self, w_np: np.ndarray):
                super().__init__()
                self.linear = nn.Linear(d_model, d_model, bias=False)
                with torch.no_grad():
                    self.linear.weight.copy_(torch.from_numpy(w_np))

            def forward(self, x, *args, **kwargs):
                return x + self.linear(x)

        class ToyTorchBackbone(nn.Module):
            def __init__(self, emb_np, w0_np, w1_np):
                super().__init__()
                self.embed_tokens = nn.Embedding(emb_np.shape[0], d_model)
                with torch.no_grad():
                    self.embed_tokens.weight.copy_(torch.from_numpy(emb_np))
                self.layers = nn.ModuleList([ToyTorchLayer(w0_np), ToyTorchLayer(w1_np)])

            def forward(self, input_ids):
                h = self.embed_tokens(input_ids)
                for layer in self.layers:
                    h = layer(h)
                return h

        class ToyTorchCausalLM(nn.Module):
            def __init__(self, emb_np, w0_np, w1_np):
                super().__init__()
                self.model = ToyTorchBackbone(emb_np, w0_np, w1_np)

            def forward(self, input_ids):
                return self.model(input_ids)

        model = ToyTorchCausalLM(self.embed_weights, self.layer0_weights, self.layer1_weights)
        model.eval()
        return model

    def _build_mlx_toy_model(self):
        import mlx.core as mx
        import mlx.nn as nn

        d_model = self.d_model

        class ToyMLXLayer(nn.Module):
            def __init__(self, w_np: np.ndarray):
                super().__init__()
                self.linear = nn.Linear(d_model, d_model, bias=False)
                self.linear.weight = mx.array(w_np, dtype=mx.float32)

            def __call__(self, x, *args, **kwargs):
                return x + self.linear(x)

        class ToyMLXBackbone(nn.Module):
            def __init__(self, emb_np, w0_np, w1_np):
                super().__init__()
                self.embed_tokens = nn.Embedding(emb_np.shape[0], d_model)
                self.embed_tokens.weight = mx.array(emb_np, dtype=mx.float32)
                self.layers = [ToyMLXLayer(w0_np), ToyMLXLayer(w1_np)]

            def __call__(self, input_ids):
                h = self.embed_tokens(input_ids)
                for layer in self.layers:
                    h = layer(h)
                return h

        class ToyMLXCausalLM(nn.Module):
            def __init__(self, emb_np, w0_np, w1_np):
                super().__init__()
                self.model = ToyMLXBackbone(emb_np, w0_np, w1_np)

            def __call__(self, input_ids):
                return self.model(input_ids)

        return ToyMLXCausalLM(self.embed_weights, self.layer0_weights, self.layer1_weights)

    def _verify_assembled_v2_cartridge(
        self,
        backend_name: str,
        model: Any,
        output_dir: str,
        mock_llm: MockAuditLLMClient,
    ) -> Dict[str, np.ndarray]:
        self.assertGreaterEqual(len(mock_llm.calls), 1, "Filter 3 LLM audit must be invoked")
        self.assertIn("«火山»", mock_llm.calls[0][-1]["content"])

        slice_path = os.path.join(output_dir, "style_sae_slice.safetensors")
        report_path = os.path.join(output_dir, "style_features_report.json")
        kp_path = os.path.join(output_dir, "keyword_patch.safetensors")
        lp_path = os.path.join(output_dir, "logic_prompt.safetensors")
        manifest_path = os.path.join(output_dir, "manifest.json")

        for expected_file in (slice_path, report_path, kp_path, lp_path, manifest_path):
            self.assertTrue(os.path.isfile(expected_file), f"Missing artifact: {expected_file}")

        # 1. Verify style_sae_slice.safetensors size (< 1 MB) and mathematical invariants
        slice_size_bytes = os.path.getsize(slice_path)
        self.assertGreater(slice_size_bytes, 0)
        self.assertLess(slice_size_bytes, 1024 * 1024, "style_sae_slice.safetensors must be < 1 MB")

        slice_dict = load_sae_slice_safetensors(slice_path)
        selected_ids = set(int(x) for x in slice_dict["feature_indices"].tolist())

        # Feature A (2: 玫瑰) rejected by Filter 1
        self.assertNotIn(2, selected_ids, "Shared entity Feature A (2) must be rejected by Filter 1")
        # Feature B (5: 流星) rejected by Filter 2 (1/8 < 0.25)
        self.assertNotIn(5, selected_ids, "Single-sentence Feature B (5) must be rejected by Filter 2")
        # Feature C (9: 火山) rejected by Filter 3 (CONCRETE_ENTITY_TOPIC)
        self.assertNotIn(9, selected_ids, "Topic noun Feature C (9) must be rejected by Filter 3")
        # Features D..G (12, 17, 23, 31) selected!
        self.assertEqual(selected_ids, {12, 17, 23, 31})

        # Unit L2 norm columns on W_dec_slice
        dec_col_norms = np.linalg.norm(slice_dict["W_dec_slice"], axis=0)
        self.assertLess(float(np.max(np.abs(dec_col_norms - 1.0))), 1e-6)

        # Verify -W_enc_slice @ b_dec centering fold equivalence
        idx_arr = slice_dict["feature_indices"]
        raw_pre = (self.embed_weights[:18] - self.b_dec) @ self.sae.W_enc[idx_arr].T + self.sae.b_enc[
            idx_arr
        ]
        folded_z = self.embed_weights[:18] @ slice_dict["W_enc_slice"].T + slice_dict["b_enc_slice"]
        orig_scales = np.linalg.norm(self.sae.W_dec[:, idx_arr], axis=0)
        self.assertLess(float(np.max(np.abs(folded_z - raw_pre * orig_scales[None, :]))), 1e-5)

        # 2. Verify style_features_report.json fields & Filter 3 audit trace
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)

        self.assertEqual(report["audit_status"], "completed")
        self.assertEqual(report["num_selected_features"], 4)
        rejected_ids = {int(item["feature_id"]) for item in report["rejected_entity_features"]}
        self.assertEqual(rejected_ids, {9})

        required_feat_keys = {
            "feature_id",
            "rank",
            "delta_mean",
            "delta_freq",
            "pos_doc_freq",
            "target_level_raw",
            "target_level_scaled",
            "theta_scaled",
            "category",
            "label",
            "top_snippets",
        }
        self.assertEqual(len(report["features"]), 4)
        for rank_i, feat_entry in enumerate(report["features"], start=1):
            self.assertTrue(required_feat_keys.issubset(feat_entry.keys()))
            self.assertEqual(feat_entry["rank"], rank_i)
            self.assertEqual(feat_entry["category"], "COGNITION_RHETORIC_SYNTAX")
            self.assertGreaterEqual(feat_entry["pos_doc_freq"], 0.25)
            self.assertGreater(feat_entry["delta_mean"], 0.0)
            self.assertGreater(len(feat_entry["top_snippets"]), 0)
            self.assertLessEqual(len(feat_entry["top_snippets"]), 5)
            self.assertIn("«", feat_entry["top_snippets"][0]["highlighted"])

        # 3. Verify manifest.json v2.0 schema
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        self.assertEqual(manifest["version"], "2.0")
        self.assertEqual(manifest["framework"], backend_name)
        self.assertEqual(manifest["style"]["type"], "sae_soft_clamp")
        self.assertEqual(manifest["style"]["layer"], 1)
        self.assertEqual(manifest["style"]["layers"], [1])
        self.assertEqual(manifest["style"]["file"], "style_sae_slice.safetensors")
        self.assertEqual(manifest["style"]["report_file"], "style_features_report.json")
        self.assertEqual(manifest["style"]["num_features"], 4)
        self.assertEqual(manifest["style"]["clamp_mode"], "softplus_floor")
        self.assertEqual(manifest["concept"]["mode"], "lexical_match_only")
        self.assertEqual(manifest["concept"]["file"], "keyword_patch.safetensors")
        self.assertEqual(manifest["logic"]["file"], "logic_prompt.safetensors")
        self.assertEqual(manifest["logic"]["num_soft_tokens"], 20)
        self.assertEqual(manifest["logic"]["trained_via"], "kl_distillation")

        # 4. Round-trip load via load_cartridge_bundle and verify runtime forward steering
        bundle = load_cartridge_bundle(output_dir)
        self.assertEqual(bundle.version, "2.0")
        self.assertEqual(bundle.style_type, "sae_soft_clamp")
        self.assertEqual(bundle.concept_mode, "lexical_match_only")
        self.assertEqual(set(bundle.keyword_patches.keys()), {"狐狸", "玫瑰"})
        self.assertIsNotNone(bundle.logic_prompt)
        self.assertEqual(bundle.logic_prompt.shape, (20, self.d_model))

        test_seq = [1, 22, 23, 4, 2]  # [BOS, neutral, neutral, IM_END, EOS]
        if backend_name == "torch":
            import torch

            pt_backend = create_backend("torch")
            with torch.no_grad():
                t_in = torch.tensor([test_seq], dtype=torch.long)
                h_base = model(t_in).cpu().numpy()
                try:
                    pt_backend.attach_cartridge(
                        model,
                        bundle,
                        tokenizer=self.tokenizer,
                        prompt_text="讨论季度预算",
                        logic_coeff=0.0,
                    )
                    h_steered = model(t_in).cpu().numpy()
                finally:
                    pt_backend.remove_hooks(model)
        else:
            import mlx.core as mx

            mx_backend = create_backend("mlx")
            LayerType = type(model.model.layers[0])
            orig_call = LayerType.__call__
            mx_in = mx.array([test_seq], dtype=mx.int32)
            out_base = model(mx_in)
            mx.eval(out_base)
            h_base = np.array(out_base, dtype=np.float32)
            try:
                mx_backend.attach_cartridge(
                    model,
                    bundle,
                    tokenizer=self.tokenizer,
                    prompt_text="讨论季度预算",
                    logic_coeff=0.0,
                )
                out_steered = model(mx_in)
                mx.eval(out_steered)
                h_steered = np.array(out_steered, dtype=np.float32)
            finally:
                mx_backend.remove_hooks(model)
            self.assertIs(LayerType.__call__, orig_call)

        delta = h_steered - h_base
        # Special tokens at indices [0, 3, 4] receive exact 0.0 modification
        self.assertEqual(float(np.max(np.abs(delta[:, [0, 3, 4], :]))), 0.0)
        # Neutral content tokens at indices [1, 2] are actively steered toward style targets
        self.assertGreater(float(np.linalg.norm(delta[0, 1, :])), 1e-3)
        self.assertGreater(float(np.linalg.norm(delta[0, 2, :])), 1e-3)

        return slice_dict

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_three_stage_sieve_and_v2_assembly_torch(self):
        model_pt = self._build_torch_toy_model()
        backend_pt = create_backend("torch")
        mock_llm = MockAuditLLMClient()

        with tempfile.TemporaryDirectory() as tmpdir:
            logic_src = os.path.join(tmpdir, "distilled_logic.safetensors")
            save_safetensors_numpy({"logic_prompt": self.logic_prompt_arr}, logic_src)
            out_dir_pt = os.path.join(tmpdir, "cartridge_v2_pt")

            assembler.assemble_cartridge(
                model_path="Qwen/Qwen3.5-27B-Instruct",
                style_data=self.style_data,
                keyword_data=self.keyword_data,
                logic_data=self.logic_data,
                backend=backend_pt,
                model=model_pt,
                tokenizer=self.tokenizer,
                sae=self.sae,
                llm_client=mock_llm,
                style_mode="sae",
                style_layer="1",
                concept_layer="0",
                num_style_features=4,
                candidate_pool_size=20,
                min_consistency=0.25,
                output_dir=out_dir_pt,
                logic_source=logic_src,
            )

            self._verify_assembled_v2_cartridge("torch", model_pt, out_dir_pt, mock_llm)

            # Cross-platform check: load Torch-assembled v2 cartridge directly on MLXBackend
            if HAS_MLX:
                import mlx.core as mx

                mlx_model = self._build_mlx_toy_model()
                mlx_backend = create_backend("mlx")
                bundle_from_pt = load_cartridge_bundle(out_dir_pt)
                seq_ids = [1, 22, 23, 4, 2]
                base_mx = mlx_model(mx.array([seq_ids], dtype=mx.int32))
                mx.eval(base_mx)
                try:
                    mlx_backend.attach_cartridge(
                        mlx_model,
                        bundle_from_pt,
                        tokenizer=self.tokenizer,
                        prompt_text="狐狸在夕阳下",
                        logic_coeff=0.0,
                    )
                    steered_mx = mlx_model(mx.array([seq_ids], dtype=mx.int32))
                    mx.eval(steered_mx)
                finally:
                    mlx_backend.remove_hooks(mlx_model)
                diff_mx = np.array(steered_mx, dtype=np.float32) - np.array(base_mx, dtype=np.float32)
                self.assertEqual(float(np.max(np.abs(diff_mx[:, [0, 3, 4], :]))), 0.0)
                self.assertGreater(float(np.linalg.norm(diff_mx[0, 1, :])), 1e-3)

    @unittest.skipUnless(HAS_MLX, "MLX not installed")
    def test_three_stage_sieve_and_v2_assembly_mlx(self):
        mlx_model = self._build_mlx_toy_model()
        mlx_backend = create_backend("mlx")
        mock_llm_mx = MockAuditLLMClient()

        with tempfile.TemporaryDirectory() as tmpdir:
            logic_src = os.path.join(tmpdir, "distilled_logic.safetensors")
            save_safetensors_numpy({"logic_prompt": self.logic_prompt_arr}, logic_src)
            out_dir_mx = os.path.join(tmpdir, "cartridge_v2_mx")

            assembler.assemble_cartridge(
                model_path="Qwen/Qwen3.5-27B-Instruct",
                style_data=self.style_data,
                keyword_data=self.keyword_data,
                logic_data=self.logic_data,
                backend=mlx_backend,
                model=mlx_model,
                tokenizer=self.tokenizer,
                sae=self.sae,
                llm_client=mock_llm_mx,
                style_mode="sae",
                style_layer="1",
                concept_layer="0",
                num_style_features=4,
                candidate_pool_size=20,
                min_consistency=0.25,
                output_dir=out_dir_mx,
                logic_source=logic_src,
            )
            slice_mx = self._verify_assembled_v2_cartridge(
                "mlx", mlx_model, out_dir_mx, mock_llm_mx
            )

            # Cross-platform check: load MLX-assembled v2 cartridge on TorchBackend & verify parity
            if HAS_TORCH:
                import torch

                pt_model = self._build_torch_toy_model()
                pt_backend = create_backend("torch")
                bundle_from_mx = load_cartridge_bundle(out_dir_mx)
                seq_ids = [1, 22, 23, 4, 2]
                with torch.no_grad():
                    t_in = torch.tensor([seq_ids], dtype=torch.long)
                    base_pt = pt_model(t_in).cpu().numpy()
                    try:
                        pt_backend.attach_cartridge(
                            pt_model,
                            bundle_from_mx,
                            tokenizer=self.tokenizer,
                            prompt_text="狐狸在夕阳下",
                            logic_coeff=0.0,
                        )
                        steered_pt = pt_model(t_in).cpu().numpy()
                    finally:
                        pt_backend.remove_hooks(pt_model)
                diff_pt = steered_pt - base_pt
                self.assertEqual(float(np.max(np.abs(diff_pt[:, [0, 3, 4], :]))), 0.0)
                self.assertGreater(float(np.linalg.norm(diff_pt[0, 1, :])), 1e-3)

                out_dir_pt = os.path.join(tmpdir, "cartridge_v2_pt_parity")
                mock_llm_pt = MockAuditLLMClient()
                assembler.assemble_cartridge(
                    model_path="Qwen/Qwen3.5-27B-Instruct",
                    style_data=self.style_data,
                    keyword_data=self.keyword_data,
                    logic_data=self.logic_data,
                    backend=pt_backend,
                    model=pt_model,
                    tokenizer=self.tokenizer,
                    sae=self.sae,
                    llm_client=mock_llm_pt,
                    style_mode="sae",
                    style_layer="1",
                    concept_layer="0",
                    num_style_features=4,
                    candidate_pool_size=20,
                    min_consistency=0.25,
                    output_dir=out_dir_pt,
                    logic_source=logic_src,
                )
                slice_pt = load_sae_slice_safetensors(
                    os.path.join(out_dir_pt, "style_sae_slice.safetensors")
                )
                np.testing.assert_array_equal(
                    slice_mx["feature_indices"], slice_pt["feature_indices"]
                )
                self.assertLess(
                    float(np.max(np.abs(slice_mx["W_enc_slice"] - slice_pt["W_enc_slice"]))),
                    1e-5,
                )
                self.assertLess(
                    float(np.max(np.abs(slice_mx["target_levels"] - slice_pt["target_levels"]))),
                    1e-5,
                )

    @unittest.skipUnless(HAS_TORCH or HAS_MLX, "Requires Torch or MLX backend")
    def test_skip_llm_audit_and_repe_backward_compatibility(self):
        if HAS_TORCH:
            backend = create_backend("torch")
            model = self._build_torch_toy_model()
        else:
            backend = create_backend("mlx")
            model = self._build_mlx_toy_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Offline --skip_llm_audit run
            out_offline = os.path.join(tmpdir, "offline_v2")
            bundle_offline = assembler.assemble_cartridge(
                model_path="Qwen/Qwen3.5-9B",
                style_data=self.style_data,
                keyword_data=self.keyword_data,
                backend=backend,
                model=model,
                tokenizer=self.tokenizer,
                sae=self.sae,
                style_mode="sae",
                style_layer="1",
                concept_layer="0",
                num_style_features=4,
                skip_llm_audit=True,
                output_dir=out_offline,
            )
            self.assertEqual(bundle_offline.style_type, "sae_soft_clamp")
            with open(
                os.path.join(out_offline, "style_features_report.json"), "r", encoding="utf-8"
            ) as f:
                rep_off = json.load(f)
            self.assertEqual(rep_off["audit_status"], "skipped")
            # Filter 1 & Filter 2 still strictly exclude Feature A (2) and Feature B (5)
            off_ids = {int(x["feature_id"]) for x in rep_off["features"]}
            self.assertNotIn(2, off_ids)
            self.assertNotIn(5, off_ids)

            # 2. Legacy RepE mode fallback when no SAE is provided
            out_repe = os.path.join(tmpdir, "legacy_repe")
            bundle_repe = assembler.assemble_cartridge(
                model_path="Qwen/Qwen3.5-9B",
                style_data=self.style_data,
                keyword_data=self.keyword_data,
                backend=backend,
                model=model,
                tokenizer=self.tokenizer,
                style_mode=None,  # Auto-resolves to 'repe' when sae_path/sae_repo/sae are None
                style_layer="1",
                concept_layer="0",
                output_dir=out_repe,
            )
            self.assertEqual(bundle_repe.style_type, "repe_vector")
            self.assertIsNotNone(bundle_repe.style_vector)
            self.assertEqual(bundle_repe.style_vector.shape, (self.d_model,))
            self.assertTrue(os.path.isfile(os.path.join(out_repe, "style_vector.safetensors")))

            # 3. Disk SAE checkpoint loading via --sae_path (sae=None) + d_model auto-verification
            sae_ckpt_path = os.path.join(tmpdir, "layer1_L0_8.safetensors")
            save_safetensors_numpy(
                {
                    "W_enc": self.sae.W_enc,
                    "W_dec": self.sae.W_dec,
                    "b_enc": self.sae.b_enc,
                    "b_dec": self.sae.b_dec,
                },
                sae_ckpt_path,
            )
            out_disk_sae = os.path.join(tmpdir, "disk_sae_v2")
            mock_llm = MockAuditLLMClient()
            bundle_disk = assembler.assemble_cartridge(
                model_path="Qwen/Qwen3.5-9B",
                style_data=self.style_data,
                keyword_data=self.keyword_data,
                logic_data=self.logic_data,
                backend=backend,
                model=model,
                tokenizer=self.tokenizer,
                sae=None,
                sae_path=sae_ckpt_path,
                sae_topk=8,
                llm_client=mock_llm,
                style_layer="1",
                concept_layer="0",
                num_style_features=4,
                output_dir=out_disk_sae,
            )
            self.assertEqual(bundle_disk.style_type, "sae_soft_clamp")
            self.assertEqual(
                set(int(x) for x in bundle_disk.feature_indices.tolist()),
                {12, 17, 23, 31},
            )


if __name__ == "__main__":
    unittest.main()
