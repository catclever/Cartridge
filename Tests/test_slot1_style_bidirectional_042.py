"""
Unit tests for Slot 1 Style Bidirectional B_delta Mining, Entity Auto-Population,
Per-Slice max_delta_ratio Enforcement, and alpha_neg Scaling Parity (Task #042).

Runs purely on CPU (NumPy + PyTorch) so it verifies cleanly inside sandboxed environments.
Loads `_task_042` draft modules when present pre-merge, falling back transparently to
canonical modules post-merge.
"""

import importlib.util
import inspect
import json
import os
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Sequence
from unittest.mock import patch

import numpy as np

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipeline.libs.config_loader import is_placeholder_secret, load_pipeline_config
from pipeline.libs.sae_loader import PretrainedSAE, save_sae_slice_safetensors
from pipeline.miners.attitude.schema import AttitudeSceneReplyPack, SceneReplyPair
from pipeline.miners.book_soul_ledger import BookSoulLedger, BookSoulLedgerEntry
from pipeline.miners.capsules.schema import AtomicCapsuleSpec, ConceptCapsulePack
from pipeline.runtime.backend_abc import CartridgeBackend
from pipeline.runtime.slices import LayerActivationItem


def _load_module_from_file(mod_name: str, file_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module '{mod_name}' from '{file_path}'")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_target_modules():
    """
    Load `_task_042` draft modules when present (pre-merge sandbox verification),
    wiring cross-module imports cleanly so `bundle_io`, `soul_assembler`, `style_miner`,
    `forge`, `torch_backend`, and `mlx_backend` all exercise the draft code together.
    Falls back transparently to canonical modules after merge.
    """
    cfg_draft = os.path.join(_REPO_ROOT, "pipeline", "config_task_042.yaml")
    cfg_path = cfg_draft if os.path.isfile(cfg_draft) else os.path.join(_REPO_ROOT, "pipeline", "config.yaml")

    bundle_draft = os.path.join(_REPO_ROOT, "pipeline", "runtime", "bundle_io_task_042.py")
    soul_draft = os.path.join(_REPO_ROOT, "pipeline", "miners", "soul_assembler_task_042.py")
    style_draft = os.path.join(_REPO_ROOT, "pipeline", "miners", "style_miner_task_042.py")
    forge_draft = os.path.join(_REPO_ROOT, "pipeline", "forge_task_042.py")
    torch_draft = os.path.join(_REPO_ROOT, "pipeline", "backends", "torch_backend_task_042.py")
    mlx_draft = os.path.join(_REPO_ROOT, "pipeline", "backends", "mlx_backend_task_042.py")

    saved_mods: Dict[str, Any] = {}

    def _swap(key: str, mod: Any) -> None:
        if key not in saved_mods:
            saved_mods[key] = sys.modules.get(key)
        sys.modules[key] = mod

    try:
        if os.path.isfile(bundle_draft):
            bundle_mod = _load_module_from_file("_bundle_io_task_042_test", bundle_draft)
            _swap("pipeline.runtime.bundle_io", bundle_mod)
        else:
            import pipeline.runtime.bundle_io as bundle_mod  # type: ignore[no-redef]

        if os.path.isfile(soul_draft):
            soul_mod = _load_module_from_file("_soul_assembler_task_042_test", soul_draft)
            _swap("pipeline.miners.soul_assembler", soul_mod)
        else:
            import pipeline.miners.soul_assembler as soul_mod  # type: ignore[no-redef]

        if os.path.isfile(style_draft):
            style_mod = _load_module_from_file("_style_miner_task_042_test", style_draft)
            _swap("pipeline.miners.style_miner", style_mod)
        else:
            import pipeline.miners.style_miner as style_mod  # type: ignore[no-redef]

        if os.path.isfile(forge_draft):
            forge_mod = _load_module_from_file("_forge_task_042_test", forge_draft)
        else:
            import pipeline.forge as forge_mod  # type: ignore[no-redef]

        if os.path.isfile(torch_draft):
            torch_mod = _load_module_from_file("_torch_backend_task_042_test", torch_draft)
        else:
            import pipeline.backends.torch_backend as torch_mod  # type: ignore[no-redef]

        if os.path.isfile(mlx_draft):
            mlx_mod = _load_module_from_file("_mlx_backend_task_042_test", mlx_draft)
        else:
            import pipeline.backends.mlx_backend as mlx_mod  # type: ignore[no-redef]
    finally:
        for key, prev in saved_mods.items():
            if prev is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev

    return cfg_path, bundle_mod, soul_mod, style_mod, forge_mod, torch_mod, mlx_mod


CFG_PATH, BUNDLE_MOD, SOUL_MOD, STYLE_MOD, FORGE_MOD, TORCH_MOD, MLX_MOD = _load_target_modules()


def _make_identity_pp_msae(
    d_model: int = 16,
    d_content: int = 16,
    d_sae: int = 32,
    theta_val: float = 1.0,
    b_dec_val: float = 0.0,
    apply_b_dec_to_input: bool = False,
) -> PretrainedSAE:
    """Create a deterministic PP-MSAE with identity encoders/decoders in B_content and B_delta."""
    W_enc = np.zeros((d_sae, d_model), dtype=np.float32)
    W_dec = np.zeros((d_model, d_sae), dtype=np.float32)
    W_enc[:d_model, :] = np.eye(d_model, dtype=np.float32)
    W_dec[:, :d_model] = np.eye(d_model, dtype=np.float32)
    if d_content < d_sae:
        span = min(d_model, d_sae - d_content)
        W_enc[d_content : d_content + span, :span] = np.eye(span, dtype=np.float32)
        W_dec[:span, d_content : d_content + span] = np.eye(span, dtype=np.float32)
    return PretrainedSAE(
        W_enc=W_enc,
        W_dec=W_dec,
        b_enc=np.zeros(d_sae, dtype=np.float32),
        b_dec=np.full(d_model, b_dec_val, dtype=np.float32),
        threshold=np.full(d_sae, theta_val, dtype=np.float32),
        sae_type="jumprelu",
        apply_b_dec_to_input=apply_b_dec_to_input,
        d_content=d_content,
    )


class _TokMap:
    def __init__(self, vocab: Optional[Dict[int, str]] = None):
        self.vocab = vocab or {}
        self.all_special_ids = [0, 1]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return "".join(self.vocab.get(int(i), f"w{i}") for i in ids)


class _BidirectionalMockBackend(CartridgeBackend):
    """Deterministic activation backend emitting distinct pos, plain-neg, cliché, entity, and punct channels."""

    def __init__(self, d_model: int = 16):
        self.d_model = d_model
        self.calls: List[Dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "mock_bidir"

    @property
    def precision(self) -> str:
        return "bf16"

    def load_model_and_tokenizer(self, model_path: str, auto_download: bool = False):
        return object(), _TokMap()

    def remove_hooks(self, model: Any) -> None:
        return None

    def attach_cartridge(self, model: Any, cartridge: Any, **kwargs: Any) -> None:
        return None

    def generate(self, model: Any, tokenizer: Any, prompt: str, **kwargs: Any) -> str:
        return "ok"

    def compute_perplexity(self, model: Any, tokenizer: Any, texts: Sequence[str], **kwargs: Any) -> float:
        return 10.0

    def extract_layer_activations(
        self,
        model: Any,
        tokenizer: Any,
        texts: Sequence[str],
        target_layer: int,
        exclude_special_tokens: bool = True,
        pooling: str = "none",
    ) -> List[LayerActivationItem]:
        text_list = list(texts)
        self.calls.append({"layer": int(target_layer), "texts": text_list, "count": len(text_list)})
        rng = np.random.default_rng(4200 + int(target_layer) + len(text_list))
        items: List[LayerActivationItem] = []
        for idx, txt in enumerate(text_list):
            h = rng.normal(0.0, 0.04, size=(8, self.d_model)).astype(np.float32)
            tids = [0, 1, 20, 21, 22, 23, 24, 25]
            if any(k in txt for k in ("CLICHE_NEG", "BASE_VERBOSE", "幸福", "温柔", "tapestry", "gentle with yourself")):
                tids = [0, 1, 99, 98, 22, 23, 24, 25]
                # dim 6 & 7: clean cliché/RLHF negative features on non-entity/non-punct tokens 22..25
                h[4:, 6] += 2.6
                h[4:, 7] += 2.3
                # dim 8: entity-contaminated feature firing on token 99 ("玫瑰")
                h[2:3, 8] += 2.8
                # dim 9: punctuation-dominated feature firing on token 98 ("，")
                h[3:4, 9] += 2.8
                # dim 10: leaks onto plain_neg too (unsafe for WMT21/code)
                h[4:, 10] += 2.5
            elif any(k in txt for k in ("PROSE_POS", "LEDGER_QUOTE", "小王子", "狐狸")):
                tids = [0, 1, 99, 20, 21, 23, 24, 25]
                # dim 1, 2, 3: clean literary style features on non-entity tokens
                h[3:, 1] += 2.1
                h[3:, 2] += 1.9
                h[3:, 3] += 1.8
                # dim 8: entity-contaminated feature on token 99 ("玫瑰")
                h[2:3, 8] += 2.5
            else:
                # plain_neg: fires on dim 4 & dim 10 (must reject dim 10 from neg_indices!)
                h[2:, 4] += 2.2
                h[2:, 10] += 2.1
            items.append(LayerActivationItem(hidden_states=h, token_ids=tids))
        return items


if HAS_TORCH:
    class _ToyIdentityBlock(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _ToyModel(nn.Module):
        def __init__(self, d_model: int = 8, num_layers: int = 26, vocab_size: int = 64):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, d_model)
            with torch.no_grad():
                self.embed_tokens.weight.zero_()
            self.layers = nn.ModuleList([_ToyIdentityBlock() for _ in range(num_layers)])

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(input_ids)
            for layer in self.layers:
                h = layer(h)
            return h


class TestSlot1Config042(unittest.TestCase):
    def test_config_slot1_style_defaults_042(self):
        old_llm = os.environ.pop("CARTRIDGE_LLM_API_KEY", None)
        old_emb = os.environ.pop("CARTRIDGE_EMBEDDING_API_KEY", None)
        try:
            cfg = load_pipeline_config(CFG_PATH, dotenv_path=None)
        finally:
            if old_llm is not None:
                os.environ["CARTRIDGE_LLM_API_KEY"] = old_llm
            if old_emb is not None:
                os.environ["CARTRIDGE_EMBEDDING_API_KEY"] = old_emb

        self.assertTrue(is_placeholder_secret(cfg["llm"]["api_key"]))
        self.assertTrue(is_placeholder_secret(cfg["embedding"]["api_key"]))
        s1 = cfg["forge"]["slot1_style"]
        self.assertEqual(s1["layers"], [24])
        self.assertEqual(s1["clamp_mode"], "group_a_active_only")
        self.assertEqual(s1["num_features"], 12)
        self.assertEqual(s1["num_neg_features"], 12)
        self.assertAlmostEqual(s1["alpha_pos"], 0.85)
        self.assertAlmostEqual(s1["alpha_neg"], 0.75)
        self.assertAlmostEqual(s1["max_delta_ratio"], 0.11)
        self.assertAlmostEqual(s1["max_pos_rate"], 0.12)
        self.assertAlmostEqual(s1["max_neg_off_rate"], 0.02)
        self.assertAlmostEqual(s1["max_neg_plain_rate"], 0.03)
        self.assertAlmostEqual(s1["min_neg_cliche_rate"], 0.02)
        self.assertAlmostEqual(s1["neg_selectivity_min"], 2.5)


class TestBidirectionalStyleMining042(unittest.TestCase):
    def test_pp_msae_bidirectional_b_delta_selects_clean_pos_and_neg_and_rejects_unsafe(self):
        rng = np.random.default_rng(4201)
        d_model, d_content, d_sae = 16, 16, 32
        # Huge b_dec=+40 with apply_b_dec_to_input=False must NEVER be folded
        sae = _make_identity_pp_msae(
            d_model=d_model,
            d_content=d_content,
            d_sae=d_sae,
            theta_val=1.0,
            b_dec_val=40.0,
            apply_b_dec_to_input=False,
        )

        # Positive (book prose):
        #   dim 0 (feat 16): clean style pos
        #   dim 1 (feat 17): clean style pos
        #   dim 2 (feat 18): clean style pos
        #   dim 5 (feat 21): fires on BOTH pos & cliche -> rejected from pos AND neg
        pos_acts = rng.normal(0.0, 0.04, size=(80, d_model)).astype(np.float32)
        pos_acts[:8, 0] += 2.0   # pos_rate = 0.10 <= 0.12
        pos_acts[8:16, 1] += 2.1
        pos_acts[16:24, 2] += 1.9
        pos_acts[:20, 5] += 2.5

        # Plain neg (factual / code):
        #   dim 6 (feat 22): fires on plain_neg (15%) AND cliche -> MUST be rejected from neg_indices!
        neg_acts = np.minimum(rng.normal(-3.0, 4.0, size=(80, d_model)).astype(np.float32), 0.15)
        neg_acts[:12, 6] = 2.2

        # Cliché + verbose base_reply:
        #   dim 5 (feat 21): also fires on pos (25% > 0.05) -> MUST be rejected from neg
        #   dim 6 (feat 22): also fires on plain_neg (15% > 0.05) -> MUST be rejected from neg
        #   dim 7 (feat 23): blacklisted (entity/punct) -> MUST be rejected from neg
        #   dim 8 (feat 24): clean negative suppression feature (high on cliche, 0% on pos & plain_neg) -> SELECT
        #   dim 9 (feat 25): clean negative suppression feature (high on cliche, 0% on pos & plain_neg) -> SELECT
        #   dim 10 (feat 26): weak cliche rate (1/80 = 0.0125 < 0.02) -> MUST be rejected
        cliche_acts = rng.normal(0.0, 0.04, size=(80, d_model)).astype(np.float32)
        cliche_acts[:40, 5] += 2.6
        cliche_acts[:40, 6] += 2.8
        cliche_acts[:40, 7] += 3.0
        cliche_acts[:40, 8] += 2.9
        cliche_acts[:30, 9] += 2.4
        cliche_acts[:1, 10] += 2.5

        slice_t, rep = SOUL_MOD.mine_pp_msae_style_slice(
            sae,
            pos_acts,
            neg_acts,
            num_features=3,
            num_neg_features=6,
            alpha_neg=0.75,
            forbidden_indices={23},  # entity/punctuation blacklist
            cliche_acts=cliche_acts,
        )

        # Bidirectional keys present because 2 clean negative features qualified
        self.assertTrue(rep["is_bidirectional"])
        self.assertIn("W_enc_pos", slice_t)
        self.assertIn("W_enc_neg", slice_t)
        self.assertNotIn("W_enc_slice", slice_t)

        # Strict B_delta isolation [16, 32)
        pos_ids = slice_t["pos_indices"].tolist()
        neg_ids = slice_t["neg_indices"].tolist()
        self.assertTrue(all(d_content <= i < d_sae for i in pos_ids))
        self.assertTrue(all(d_content <= i < d_sae for i in neg_ids))
        self.assertEqual(set(pos_ids), {16, 17, 18})

        # Strictly ONLY the 2 clean neg features selected (NEVER force noisy 21, 22, 23, 26 into W_enc_neg!)
        self.assertEqual(set(neg_ids), {24, 25})
        self.assertEqual(rep["num_neg_selected"], 2)
        self.assertEqual(rep["neg_feature_ids"], neg_ids)
        self.assertEqual(len(rep["neg_cliche_rates"]), 2)
        self.assertEqual(len(rep["neg_plain_rates"]), 2)
        self.assertEqual(len(rep["neg_pos_rates"]), 2)
        self.assertTrue(all(r >= 0.02 for r in rep["neg_cliche_rates"]))
        self.assertTrue(all(r <= 0.03 for r in rep["neg_plain_rates"]))
        self.assertTrue(all(r <= 0.03 for r in rep["neg_pos_rates"]))

        # apply_b_dec_to_input == False: b_enc_pos and b_enc_neg remain 0.0
        self.assertTrue(np.allclose(slice_t["b_enc_pos"], 0.0, atol=1e-5))
        self.assertTrue(np.allclose(slice_t["b_enc_neg"], 0.0, atol=1e-5))

        # Zero stealth softplus_floor on both pos and neg bands
        self.assertTrue(np.all(slice_t["theta_pos"] - slice_t["band_width_pos"] > 0.0))
        self.assertTrue(np.all(slice_t["theta_neg"] - slice_t["band_width_neg"] > 0.0))

    def test_off_guard_rejects_tech_explanation_features_from_w_enc_neg_and_logs_rates(self):
        # 1. Verify built-in guard corpora sizes & strictly zero overlap with eval prompts E1/E2
        zh_guard = STYLE_MOD.build_style_off_guard_texts("zh")
        en_guard = STYLE_MOD.build_style_off_guard_texts("en")
        self.assertGreaterEqual(len(zh_guard), 84)
        self.assertGreaterEqual(len(en_guard), 78)
        self.assertEqual(len(STYLE_MOD.DEFAULT_TECH_EXPLAIN_GUARD_ZH), 24)
        self.assertEqual(len(STYLE_MOD.DEFAULT_TECH_EXPLAIN_GUARD_EN), 18)

        forbidden_eval_substrings = (
            "sync.mutex",
            "rwmutex",
            "瑞利散射",
            "rayleigh",
            "天空为什么是蓝",
            "晚霞为什么是红",
            "sky is blue",
            "sunset is red",
        )
        all_tech_guard = "\n".join(
            list(STYLE_MOD.DEFAULT_TECH_EXPLAIN_GUARD_ZH)
            + list(STYLE_MOD.DEFAULT_TECH_EXPLAIN_GUARD_EN)
        ).lower()
        for tok in forbidden_eval_substrings:
            self.assertNotIn(tok, all_tech_guard, f"Tech guard unexpectedly overlapped eval token '{tok}'")

        # 2. Verify _select_style_negative_features / mine_pp_msae_style_slice strictly rejects
        #    a generic modern explanation feature active on BOTH cliche_acts AND off_guard_acts,
        #    while selecting a pure cliché/hedging feature dormant on off_guard_acts (<= 0.02).
        rng = np.random.default_rng(4242)
        d_model, d_content, d_sae = 16, 16, 32
        sae = _make_identity_pp_msae(
            d_model=d_model,
            d_content=d_content,
            d_sae=d_sae,
            theta_val=1.0,
            apply_b_dec_to_input=False,
        )

        pos_acts = rng.normal(0.0, 0.04, size=(100, d_model)).astype(np.float32)
        pos_acts[:8, 0] += 2.0   # feat 16: clean pos
        pos_acts[8:16, 1] += 2.1 # feat 17: clean pos

        neg_acts = np.minimum(rng.normal(-3.0, 4.0, size=(100, d_model)).astype(np.float32), 0.1)

        # Cliché + verbose base_reply:
        #   dim 6 (feat 22): generic modern explanation feature (fires strongly on cliche AND 30% on off_guard!) -> REJECT
        #   dim 7 (feat 23): mild off-guard leak (5% > 0.02 on off_guard!) -> REJECT
        #   dim 8 (feat 24): pure RLHF cliché/hedging feature (0% on pos, plain_neg, and off_guard) -> SELECT
        #   dim 9 (feat 25): pure RLHF cliché feature (1% <= 0.02 on off_guard, high selectivity > 2.5x) -> SELECT
        cliche_acts = rng.normal(0.0, 0.04, size=(100, d_model)).astype(np.float32)
        cliche_acts[:60, 6] += 3.2
        cliche_acts[:50, 7] += 2.9
        cliche_acts[:50, 8] += 2.8
        cliche_acts[:40, 9] += 2.6

        off_guard_acts = rng.normal(0.0, 0.04, size=(100, d_model)).astype(np.float32)
        off_guard_acts[:30, 6] += 2.5  # 30% off_guard rate -> MUST reject feat 22
        off_guard_acts[:5, 7] += 2.2   # 5% > 2% off_guard rate -> MUST reject feat 23
        off_guard_acts[:1, 9] += 1.5   # 1% <= 2% off_guard rate (mean_foff=0.015 << mean_fc/2.5) -> KEEP feat 25

        slice_t, rep = SOUL_MOD.mine_pp_msae_style_slice(
            sae,
            pos_acts,
            neg_acts,
            num_features=2,
            num_neg_features=6,
            cliche_acts=cliche_acts,
            off_guard_acts=off_guard_acts,
            max_neg_off_rate=0.02,
            max_neg_plain_rate=0.03,
            neg_selectivity_min=2.5,
        )
        self.assertTrue(rep["is_bidirectional"])
        self.assertTrue(rep["off_guard_applied"])
        self.assertGreaterEqual(rep["num_neg_off_rejected"], 2)
        neg_ids = slice_t["neg_indices"].tolist()
        self.assertNotIn(22, neg_ids)
        self.assertNotIn(23, neg_ids)
        self.assertEqual(set(neg_ids), {24, 25})
        self.assertEqual(len(rep["neg_off_guard_rates"]), 2)
        self.assertTrue(all(r <= 0.02 for r in rep["neg_off_guard_rates"]))

        # 3. Also verify full-partition EN SAE via mine_bidirectional_slot_slice enforces off_guard_acts
        sae_en = _make_identity_pp_msae(d_model=d_model, d_content=0, d_sae=d_model, theta_val=1.0)
        en_t, en_rep = SOUL_MOD.mine_bidirectional_slot_slice(
            sae_en,
            pos_acts,
            neg_acts,
            layer=24,
            role="style",
            num_pos=2,
            num_neg=6,
            cliche_acts=cliche_acts,
            off_guard_acts=off_guard_acts,
            max_neg_off_rate=0.02,
            max_neg_plain_rate=0.03,
            neg_selectivity_min=2.5,
        )
        self.assertTrue(en_rep["off_guard_applied"])
        self.assertGreaterEqual(en_rep["num_neg_off_rejected"], 2)
        self.assertEqual(set(en_t["neg_indices"].tolist()), {8, 9})
        self.assertNotIn(6, en_t["neg_indices"].tolist())
        self.assertNotIn(7, en_t["neg_indices"].tolist())
        self.assertEqual(len(en_rep["neg_off_guard_rates"]), 2)
        self.assertTrue(all(r <= 0.02 for r in en_rep["neg_off_guard_rates"]))

    def test_graceful_single_polarity_fallback_when_neg_zero_or_no_cliche(self):
        rng = np.random.default_rng(4202)
        d_model, d_content, d_sae = 12, 12, 24
        sae = _make_identity_pp_msae(d_model=d_model, d_content=d_content, d_sae=d_sae, theta_val=1.0)
        pos_acts = rng.normal(0.0, 0.04, size=(50, d_model)).astype(np.float32)
        pos_acts[:4, 0] += 2.0
        pos_acts[4:8, 1] += 2.1
        neg_acts = rng.normal(0.0, 0.04, size=(50, d_model)).astype(np.float32)
        cliche_acts = rng.normal(0.0, 0.04, size=(50, d_model)).astype(np.float32)
        cliche_acts[:25, 5] += 2.8

        # Case 1: num_neg_features=0 -> single-polarity fallback
        t0, r0 = SOUL_MOD.mine_pp_msae_style_slice(
            sae, pos_acts, neg_acts, num_features=2, num_neg_features=0, cliche_acts=cliche_acts
        )
        self.assertFalse(r0["is_bidirectional"])
        self.assertEqual(r0["num_neg_selected"], 0)
        self.assertIn("W_enc_slice", t0)
        self.assertNotIn("W_enc_neg", t0)

        # Case 2: cliche_acts=None -> single-polarity fallback
        t1, r1 = SOUL_MOD.mine_pp_msae_style_slice(
            sae, pos_acts, neg_acts, num_features=2, num_neg_features=6, cliche_acts=None
        )
        self.assertFalse(r1["is_bidirectional"])
        self.assertEqual(r1["num_neg_selected"], 0)
        self.assertIn("W_enc_slice", t1)

        # Case 3: full-partition EN SAE (d_content=0) via mine_style_slices_from_pairs
        sae_en = _make_identity_pp_msae(d_model=16, d_content=0, d_sae=16, theta_val=0.9)
        tok = _TokMap({99: "玫瑰", 98: "，"})
        backend = _BidirectionalMockBackend(d_model=16)
        pairs = [
            {"positive": "PROSE_POS quiet dusk fell over the yard.", "negative": "The server restarted at noon."},
            {"positive": "PROSE_POS dry wind swept the stone steps.", "negative": "Logs are archived after thirty days."},
        ]
        slices_en, rep_en = STYLE_MOD.mine_style_slices_from_pairs(
            backend,
            object(),
            tok,
            pairs,
            {24: sae_en},
            entity_terms=["玫瑰"],
            num_features=3,
            num_neg_features=4,
            alpha_neg=0.75,
            max_pos_rate=1.0,
            language="en",
            cliche_texts=["CLICHE_NEG tapestry of life.", "CLICHE_NEG gentle with yourself."],
        )
        self.assertEqual(rep_en["by_layer"]["24"]["miner_path"], "mine_bidirectional_slot_slice")
        # Entity (dim 8), punct (dim 9), and plain_neg-leaking (dim 10) MUST be excluded from neg_indices
        neg_ids_en = slices_en[24]["neg_indices"].tolist()
        self.assertEqual(set(neg_ids_en), {6, 7})
        self.assertNotIn(8, neg_ids_en)
        self.assertNotIn(9, neg_ids_en)
        self.assertNotIn(10, neg_ids_en)
        self.assertEqual(rep_en["by_layer"]["24"]["num_neg_selected"], 2)


class TestForgeEntityTermsAndBaseReplyHarvest042(unittest.TestCase):
    def test_build_ledger_style_pairs_populates_entity_terms_and_forge_harvests_base_card(self):
        parser = FORGE_MOD.build_arg_parser()
        args_def = parser.parse_args(["--book", "b.txt", "--output_dir", "out"])
        self.assertIsNone(args_def.style_alpha)
        self.assertIsNone(args_def.style_alpha_neg)
        self.assertIsNone(args_def.style_max_ratio)
        self.assertIsNone(args_def.style_num_neg_features)
        self.assertIsNone(args_def.style_max_pos_rate)

        args_ov = parser.parse_args(
            [
                "--book",
                "b.txt",
                "--output_dir",
                "out",
                "--style_num_neg_features",
                "8",
                "--style_alpha_neg",
                "0.6",
            ]
        )
        self.assertEqual(args_ov.style_num_neg_features, 8)
        self.assertAlmostEqual(args_ov.style_alpha_neg, 0.6)

        # Ledger with book_title, voice_sources, and 70 base_reply entries (should cap at 60)
        entries = [
            BookSoulLedgerEntry(
                entry_id=f"e_{i}",
                raw_quote=f"LEDGER_QUOTE 小王子看着夕阳落下，沉默了很久，第{i}次抬头望星。",
                polarity="positive",
                evidence_form="dialogue",
                voice_source="狐狸" if i % 2 == 0 else "小王子",
                quote_verified=True,
                base_reply=f"BASE_VERBOSE 幸福其实就在身边，慢慢来一切都会好起来的_{i}。",
            )
            for i in range(70)
        ]
        ledger = BookSoulLedger(
            ledger_id="lp_042_test",
            book_title="小王子",
            source_book="小王子.txt",
            language="zh",
            entries=entries,
        )

        lp_pairs = FORGE_MOD._build_ledger_style_pairs(ledger, language="zh", max_pairs=10)
        self.assertIsNotNone(lp_pairs)
        self.assertTrue(len(lp_pairs["entity_terms"]) > 0)
        self.assertIn("小王子", lp_pairs["entity_terms"])
        self.assertIn("狐狸", lp_pairs["entity_terms"])

        # Test base_card disk harvesting (concept_atlas_v2_config.json + capsules.jsonl + scene_reply_pairs.jsonl)
        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = os.path.join(tmpdir, "base_card")
            os.makedirs(os.path.join(base_dir, "concepts"), exist_ok=True)
            os.makedirs(os.path.join(base_dir, "attitude"), exist_ok=True)

            with open(os.path.join(base_dir, "concepts", "concept_atlas_v2_config.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "entries": [
                            {"capsule": {"title": "B612小行星", "aliases": ["玫瑰", "火山"]}},
                            {"capsule": {"title": "猴面包树"}},
                        ]
                    },
                    f,
                    ensure_ascii=False,
                )
            with open(os.path.join(base_dir, "concepts", "capsules.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"capsule_id": "c1", "title": "红脸先生"}, ensure_ascii=False) + "\n")
            with open(os.path.join(base_dir, "attitude", "scene_reply_pairs.jsonl"), "w", encoding="utf-8") as f:
                for j in range(5):
                    f.write(
                        json.dumps(
                            {
                                "pair_id": f"p{j}",
                                "voice_source": "点灯人",
                                "base_reply": f"BASE_CARD_REPLY_{j}",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            # Verify entity auto-population from base_card alone (without ledger)
            auto_ents = FORGE_MOD._collect_auto_entity_terms(base_card=base_dir)
            for expected in ("B612小行星", "B612", "玫瑰", "猴面包树", "红脸先生", "点灯人"):
                self.assertIn(expected, auto_ents)

            # Verify base_reply harvesting from base_card alone
            br_from_card = FORGE_MOD._collect_base_reply_negatives(base_card=base_dir, max_base_replies=60)
            self.assertEqual(len(br_from_card), 5)
            self.assertIn("BASE_CARD_REPLY_0", br_from_card)

            # Verify cap at 60 when ledger has 70 unique base_replies
            br_from_ledger = FORGE_MOD._collect_base_reply_negatives(
                ledger_obj=ledger, base_card=base_dir, max_base_replies=60
            )
            self.assertEqual(len(br_from_ledger), 60)

            # End-to-end zero-LLM forge_cartridge with config_task_042.yaml defaults + base_card + ledger
            sae_l24 = _make_identity_pp_msae(d_model=16, d_content=16, d_sae=32, theta_val=0.8)
            book_path = os.path.join(tmpdir, "小王子.txt")
            with open(book_path, "w", encoding="utf-8") as f:
                f.write("小王子在沙漠里遇见了狐狸。\n" * 10)

            # Build minimal valid manifest in base_card so load_cartridge_bundle succeeds
            with open(os.path.join(base_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"version": "2.6", "name": "小王子", "base_model": "Qwen/Qwen3-8B"}, f)

            out_dir = os.path.join(tmpdir, "forged_042")
            work_dir = os.path.join(tmpdir, "work_042")
            backend = _BidirectionalMockBackend(d_model=16)
            tok = _TokMap({99: "玫瑰", 98: "，"})

            with patch("pipeline.miners.cognition_miner.load_pretrained_sae", return_value=sae_l24):
                res = FORGE_MOD.forge_cartridge(
                    book=book_path,
                    output_dir=out_dir,
                    work_dir=work_dir,
                    slots="style",
                    language="zh",
                    backend=backend,
                    model_path="Qwen/Qwen3-8B",
                    precision="bf16",
                    base_card=base_dir,
                    book_ledger=ledger,
                    config_path=CFG_PATH,
                    llm_client=None,
                    model=object(),
                    tokenizer=tok,
                    skip_gate=True,
                    style_num_features=3,
                    style_max_pos_rate=1.0,
                )

            self.assertEqual(res["status"], "forged")
            # 4 calls: pos, neg, 32 default ZH cliché + 60 harvested ledger base_replies = 92, and D_off + tech guard
            self.assertEqual(len(backend.calls), 4)
            self.assertEqual(backend.calls[2]["count"], 92)
            self.assertGreaterEqual(backend.calls[3]["count"], 84)

            with open(os.path.join(out_dir, "manifest.json"), "r", encoding="utf-8") as f:
                manifest = json.load(f)
            self.assertAlmostEqual(manifest["style"]["alpha_pos_by_layer"]["24"], 0.85)
            self.assertAlmostEqual(manifest["style"]["alpha_neg_by_layer"]["24"], 0.75)
            self.assertAlmostEqual(manifest["style"]["max_delta_ratio"], 0.11)
            self.assertAlmostEqual(manifest["style"]["max_delta_ratio_by_layer"]["24"], 0.11)
            self.assertAlmostEqual(manifest["max_delta_ratio_by_layer"]["24"], 0.22)

            reloaded = BUNDLE_MOD.load_cartridge_bundle(out_dir)
            sl24 = reloaded.layer_slices[24][0]
            self.assertAlmostEqual(sl24.max_delta_ratio, 0.11, places=6)
            self.assertAlmostEqual(sl24.alpha_pos, 0.85, places=6)
            self.assertAlmostEqual(sl24.alpha_neg, 0.75, places=6)
            self.assertAlmostEqual(reloaded.max_delta_ratio_by_layer[24], 0.22, places=6)
            # Entity-contaminated dim 8 (feat 24) & punct dim 9 (feat 25) & plain_neg dim 10 (feat 26)
            # MUST NOT appear in neg_indices; clean dims 6 & 7 (feats 22 & 23) MUST be selected!
            self.assertEqual(set(sl24.neg_indices.tolist()), {22, 23})
            self.assertNotIn(24, sl24.pos_indices.tolist())


@unittest.skipUnless(HAS_TORCH, "PyTorch required for backend runtime enforcement tests")
class TestBundleIoAndBackendParity042(unittest.TestCase):
    def _build_bidirectional_style_cartridge(
        self,
        tmpdir: str,
        *,
        d_model: int = 8,
        style_alpha: float = 0.85,
        style_alpha_neg: float = 0.75,
        style_max_ratio: float = 0.11,
        layer_envelope: float = 0.22,
        target_level: float = 20.0,
    ) -> str:
        # 1 positive feature on dim 0, 1 negative feature on dim 1
        W_enc_pos = np.zeros((1, d_model), dtype=np.float32)
        W_dec_pos = np.zeros((d_model, 1), dtype=np.float32)
        W_enc_pos[0, 0] = 1.0
        W_dec_pos[0, 0] = 1.0

        W_enc_neg = np.zeros((1, d_model), dtype=np.float32)
        W_dec_neg = np.zeros((d_model, 1), dtype=np.float32)
        W_enc_neg[0, 1] = 1.0
        W_dec_neg[1, 0] = 1.0

        bidir_tensors = {
            "W_enc_pos": W_enc_pos,
            "W_dec_pos": W_dec_pos,
            "b_enc_pos": np.zeros((1,), dtype=np.float32),
            "theta_pos": np.array([1.0], dtype=np.float32),
            "band_width_pos": np.array([0.4], dtype=np.float32),
            "target_levels_pos": np.array([target_level], dtype=np.float32),
            "pos_indices": np.array([16], dtype=np.int32),
            "W_enc_neg": W_enc_neg,
            "W_dec_neg": W_dec_neg,
            "b_enc_neg": np.zeros((1,), dtype=np.float32),
            "theta_neg": np.array([1.0], dtype=np.float32),
            "band_width_neg": np.array([0.4], dtype=np.float32),
            "neg_indices": np.array([20], dtype=np.int32),
        }
        out_dir = os.path.join(tmpdir, "bidir_card")
        SOUL_MOD.assemble_v2_1_soul_cartridge(
            out_dir,
            name="BidirStyleTest",
            base_model="Qwen/Qwen3-8B",
            manifest_version="2.6",
            style_slices={24: bidir_tensors},
            style_layer_roles={24: "style"},
            style_clamp_mode="group_a_active_only",
            style_alpha=style_alpha,
            style_alpha_neg=style_alpha_neg,
            style_max_ratio=style_max_ratio,
            max_delta_ratio_by_layer={24: layer_envelope},
        )
        return out_dir

    def test_per_slice_max_delta_ratio_enforced_under_larger_layer_envelope(self):
        d_model = 8
        with tempfile.TemporaryDirectory() as tmpdir:
            card_dir = self._build_bidirectional_style_cartridge(
                tmpdir,
                d_model=d_model,
                style_alpha=0.85,
                style_alpha_neg=0.75,
                style_max_ratio=0.11,
                layer_envelope=0.22,
                target_level=50.0,  # huge raw boost -> must clamp tightly to 0.11 * ||x||, NOT 0.22 * ||x||!
            )
            cfg = BUNDLE_MOD.load_cartridge_bundle(card_dir)
            self.assertAlmostEqual(cfg.max_delta_ratio_by_layer[24], 0.22, places=6)
            self.assertAlmostEqual(cfg.layer_slices[24][0].max_delta_ratio, 0.11, places=6)

            model = _ToyModel(d_model=d_model, num_layers=26)
            with torch.no_grad():
                # Token 10 triggers pos feature (dim 0 = 2.0 > theta=1.0), ||x|| = sqrt(4 + 96) = 10.0
                model.embed_tokens.weight[10] = torch.tensor(
                    [2.0, 0.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0], dtype=torch.float32
                )
            ids = torch.tensor([[2, 3, 10]], dtype=torch.long)  # skip_prefix=2 -> pos 2 is steered

            backend = TORCH_MOD.TorchBackend(precision="bf16")
            with torch.no_grad():
                h_clean = model(ids).clone()

            backend.attach_cartridge(model, cfg, tokenizer=_TokMap(), style_coeff=1.0)
            try:
                with torch.no_grad():
                    h_steered = model(ids).clone()
            finally:
                backend.remove_hooks(model)

            x_vec = h_clean[0, 2]
            d_vec = h_steered[0, 2] - x_vec
            ratio = float(torch.linalg.vector_norm(d_vec) / torch.linalg.vector_norm(x_vec))
            # Strictly capped at style's 0.11 (NOT shadowed by layer envelope 0.22!)
            self.assertAlmostEqual(ratio, 0.11, places=4)

            # Tighter top-level override (0.06 < 0.11) MUST still win via min(sl_cap, layer_cap)
            cfg.max_delta_ratio_by_layer[24] = 0.06
            backend.attach_cartridge(model, cfg, tokenizer=_TokMap(), style_coeff=1.0)
            try:
                with torch.no_grad():
                    h_tight = model(ids).clone()
            finally:
                backend.remove_hooks(model)
            ratio_tight = float(
                torch.linalg.vector_norm(h_tight[0, 2] - x_vec) / torch.linalg.vector_norm(x_vec)
            )
            self.assertAlmostEqual(ratio_tight, 0.06, places=4)

    def test_alpha_neg_scales_with_style_coeff_and_stays_strictly_active_only(self):
        d_model = 8
        with tempfile.TemporaryDirectory() as tmpdir:
            card_dir = self._build_bidirectional_style_cartridge(
                tmpdir,
                d_model=d_model,
                style_alpha=0.85,
                style_alpha_neg=0.75,
                style_max_ratio=0.50,  # uncapped for exact numerical verification
                layer_envelope=0.50,
                target_level=1.0,
            )
            cfg = BUNDLE_MOD.load_cartridge_bundle(card_dir)
            model = _ToyModel(d_model=d_model, num_layers=26)
            with torch.no_grad():
                # Token 11: fires ONLY neg feature above threshold (dim 1 = 2.0 > theta_neg=1.0)
                model.embed_tokens.weight[11] = torch.tensor(
                    [0.0, 2.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=torch.float32
                )
                # Token 12: sub-threshold inside band [theta_neg - bw_neg, theta_neg] = [0.6, 1.0]
                model.embed_tokens.weight[12] = torch.tensor(
                    [0.0, 0.85, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=torch.float32
                )

            ids = torch.tensor([[2, 3, 11, 12]], dtype=torch.long)
            backend = TORCH_MOD.TorchBackend(precision="bf16")
            with torch.no_grad():
                h_clean = model(ids).clone()

            # style_coeff = 1.0 -> eff_alpha_neg = 0.75 <= 1.0:
            #   Token 11 (dim 1 = 2.0): delta[1] = -0.75 * 2.0 = -1.50
            #   Token 12 (dim 1 = 0.85 <= theta_neg=1.0): strictly active-only -> exact 0.0 delta!
            backend.attach_cartridge(model, cfg, tokenizer=_TokMap(), style_coeff=1.0)
            try:
                with torch.no_grad():
                    h_s1 = model(ids).clone()
            finally:
                backend.remove_hooks(model)
            self.assertAlmostEqual(float((h_s1 - h_clean)[0, 2, 1]), -1.50, places=5)
            self.assertAlmostEqual(float(torch.abs((h_s1 - h_clean)[0, 3]).max()), 0.0, places=6)

            # style_coeff = 0.5 -> eff_alpha_neg = 0.375:
            #   Token 11 (dim 1 = 2.0): delta[1] = -0.375 * 2.0 = -0.75
            backend.attach_cartridge(model, cfg, tokenizer=_TokMap(), style_coeff=0.5)
            try:
                with torch.no_grad():
                    h_s05 = model(ids).clone()
            finally:
                backend.remove_hooks(model)
            self.assertAlmostEqual(float((h_s05 - h_clean)[0, 2, 1]), -0.75, places=5)
            self.assertAlmostEqual(float(torch.abs((h_s05 - h_clean)[0, 3]).max()), 0.0, places=6)

            # style_coeff = 0.0 -> eff_alpha_neg == 0.0 -> exact 0 delta everywhere
            backend.attach_cartridge(model, cfg, tokenizer=_TokMap(), style_coeff=0.0)
            try:
                with torch.no_grad():
                    h_s0 = model(ids).clone()
            finally:
                backend.remove_hooks(model)
            self.assertAlmostEqual(float(torch.abs(h_s0 - h_clean).max()), 0.0, places=6)

    def test_mlx_backend_source_parity_for_alpha_neg_and_sl_max_ratio(self):
        src = inspect.getsource(MLX_MOD.MLXBackend.attach_cartridge)
        self.assertIn("eff_alpha_neg = float(s_coeff) * float(", src)
        self.assertIn("float(sl.max_delta_ratio) >= layer_cap", src)

    def test_legacy_single_polarity_style_l24_backward_compatibility(self):
        d_model = 8
        with tempfile.TemporaryDirectory() as tmpdir:
            card_dir = os.path.join(tmpdir, "legacy_single_pol")
            os.makedirs(card_dir, exist_ok=True)
            W_enc = np.zeros((1, d_model), dtype=np.float32)
            W_dec = np.zeros((d_model, 1), dtype=np.float32)
            W_enc[0, 0] = 1.0
            W_dec[0, 0] = 1.0
            save_sae_slice_safetensors(
                os.path.join(card_dir, "style_L24_sae_slice.safetensors"),
                {
                    "W_enc_slice": W_enc,
                    "W_dec_slice": W_dec,
                    "b_enc_slice": np.zeros((1,), dtype=np.float32),
                    "theta_slice": np.array([1.0], dtype=np.float32),
                    "band_width_slice": np.array([0.3], dtype=np.float32),
                    "target_levels": np.array([2.0], dtype=np.float32),
                    "feature_indices": np.array([16], dtype=np.int32),
                },
            )
            # Legacy manifest WITHOUT alpha_neg_by_layer in style
            manifest = {
                "version": "2.6",
                "name": "LegacySinglePol",
                "base_model": "Qwen/Qwen3-8B",
                "max_delta_ratio_by_layer": {"24": 0.22},
                "style": {
                    "type": "sae_soft_clamp",
                    "layers": [24],
                    "files": {"24": "style_L24_sae_slice.safetensors"},
                    "layer_roles": {"24": "style"},
                    "clamp_mode": "group_a_active_only",
                    "apply_b_dec_to_input": False,
                    "default_alpha": 1.0,
                    "alpha_pos_by_layer": {"24": 0.65},
                    "max_delta_ratio": 0.09,
                    "max_delta_ratio_by_layer": {"24": 0.09},
                    "skip_prefix_positions": 2,
                },
            }
            with open(os.path.join(card_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f)

            cfg = BUNDLE_MOD.load_cartridge_bundle(card_dir)
            sl24 = cfg.layer_slices[24][0]
            self.assertEqual(sl24.W_enc_pos.shape, (1, d_model))
            self.assertEqual(sl24.W_enc_neg.shape, (0, d_model))
            self.assertAlmostEqual(sl24.alpha_pos, 0.65, places=6)
            self.assertAlmostEqual(sl24.max_delta_ratio, 0.09, places=6)

            model = _ToyModel(d_model=d_model, num_layers=26)
            with torch.no_grad():
                model.embed_tokens.weight[10] = torch.tensor(
                    [2.0, 0.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0], dtype=torch.float32
                )
            ids = torch.tensor([[2, 3, 10]], dtype=torch.long)
            backend = TORCH_MOD.TorchBackend(precision="bf16")
            with torch.no_grad():
                h_clean = model(ids).clone()
            backend.attach_cartridge(model, cfg, tokenizer=_TokMap(), style_coeff=1.0)
            try:
                with torch.no_grad():
                    h_out = model(ids).clone()
            finally:
                backend.remove_hooks(model)
            # boost = 0.65 * 2.0 = 1.30 on dim 0 (norm_x ~ 24.58 -> 1.30 / 24.58 < 0.09)
            self.assertAlmostEqual(float((h_out - h_clean)[0, 2, 0]), 1.30, places=5)


if __name__ == "__main__":
    unittest.main()
