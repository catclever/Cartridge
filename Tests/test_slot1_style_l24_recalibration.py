"""
Unit tests for Slot 1 Style Low-Conflict L24 Recalibration (Task #037).

Verifies:
  1. `pipeline/config.yaml` (or `_task_037` draft pre-merge): single-L24 Style defaults,
     `slot1_style` schema, zero hardcoded secrets, and intact Slot 2/3/4/Chassis sections.
  2. `mine_pp_msae_style_slice` & `mine_bidirectional_slot_slice`:
     - Strict `B_delta` `[d_content, d_sae)` isolation and `apply_b_dec_to_input == False`
       (never subtracts or folds `b_dec`).
     - Anti-cliché negative-register exclusion and score penalization.
     - Spike outlier exclusion (`q_active / max(theta, 0.5) > max_target_theta_ratio`) and
       median target winsorization (`max_target_median_ratio`).
     - Strict `theta_slice - band_width_slice > 0` zero-stealth-floor invariant.
     - 100% preserved `B_content` behavior for `cognition` slices.
  3. `mine_style_slices_from_pairs`: built-in ZH (32) and EN (24) anti-cliché register banks
     and plain neutral baseline banks, active by default and toggleable via `cliche_filter_enabled`.
  4. `assemble_v2_1_soul_cartridge` + `load_cartridge_bundle` round-trip preserving
     `style_clamp_mode="group_a_active_only"`, single `L24`, `alpha_pos=0.75`,
     `max_delta_ratio=0.10`, global `max_delta_ratio_by_layer[24]` headroom, and Slot 3
     `style_before_attitude` coexistence.
  5. `forge_cartridge`: single-L24 default resolution, CLI flags (`--style_clamp_mode`,
     `--style_num_features`, `--no_style_cliche_filter`), `--base_card` style replacement
     dropping inherited `L18`, and zero-LLM `BookSoulLedger` Style pair + `base_reply`
     anti-cliché mining.
"""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Sequence
from unittest.mock import patch

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipeline.libs.config_loader import is_placeholder_secret, load_pipeline_config
from pipeline.libs.sae_loader import PretrainedSAE
from pipeline.miners.book_soul_ledger import BookSoulLedger, BookSoulLedgerEntry
from pipeline.runtime.backend_abc import CartridgeBackend
from pipeline.runtime.bundle_io import load_cartridge_bundle
from pipeline.runtime.slices import LayerActivationItem
from pipeline.runtime.slot3_attitude import (
    MultiLayerValueTreeBank,
    MultiLayerValueTreeCluster,
    ResidualSteerSlice,
)


def _load_module_from_file(mod_name: str, file_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module '{mod_name}' from '{file_path}'")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_target_modules():
    """
    Load `_task_037` draft modules when present (pre-merge sandbox verification),
    or fall back transparently to canonical modules after merge.
    """
    cfg_draft = os.path.join(_REPO_ROOT, "pipeline", "config_task_037.yaml")
    cfg_path = cfg_draft if os.path.isfile(cfg_draft) else os.path.join(_REPO_ROOT, "pipeline", "config.yaml")

    soul_draft = os.path.join(_REPO_ROOT, "pipeline", "miners", "soul_assembler_task_037.py")
    style_draft = os.path.join(_REPO_ROOT, "pipeline", "miners", "style_miner_task_037.py")
    forge_draft = os.path.join(_REPO_ROOT, "pipeline", "forge_task_037.py")

    if os.path.isfile(soul_draft):
        soul_mod = _load_module_from_file("_soul_assembler_task_037_test", soul_draft)
    else:
        import pipeline.miners.soul_assembler as soul_mod  # type: ignore[no-redef]

    if os.path.isfile(style_draft):
        prev_soul = sys.modules.get("pipeline.miners.soul_assembler")
        sys.modules["pipeline.miners.soul_assembler"] = soul_mod
        try:
            style_mod = _load_module_from_file("_style_miner_task_037_test", style_draft)
        finally:
            if prev_soul is None:
                sys.modules.pop("pipeline.miners.soul_assembler", None)
            else:
                sys.modules["pipeline.miners.soul_assembler"] = prev_soul
    else:
        import pipeline.miners.style_miner as style_mod  # type: ignore[no-redef]

    if os.path.isfile(forge_draft):
        prev_soul = sys.modules.get("pipeline.miners.soul_assembler")
        prev_style = sys.modules.get("pipeline.miners.style_miner")
        sys.modules["pipeline.miners.soul_assembler"] = soul_mod
        sys.modules["pipeline.miners.style_miner"] = style_mod
        try:
            forge_mod = _load_module_from_file("_forge_task_037_test", forge_draft)
        finally:
            if prev_soul is None:
                sys.modules.pop("pipeline.miners.soul_assembler", None)
            else:
                sys.modules["pipeline.miners.soul_assembler"] = prev_soul
            if prev_style is None:
                sys.modules.pop("pipeline.miners.style_miner", None)
            else:
                sys.modules["pipeline.miners.style_miner"] = prev_style
    else:
        import pipeline.forge as forge_mod  # type: ignore[no-redef]

    return cfg_path, soul_mod, style_mod, forge_mod


CFG_PATH, SOUL_MOD, STYLE_MOD, FORGE_MOD = _load_target_modules()


def _make_identity_pp_msae(
    d_model: int = 12,
    d_content: int = 12,
    d_sae: int = 24,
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


class _DummyStyleTokenizer:
    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"tok{i}" for i in ids)


class _MockActivationBackend(CartridgeBackend):
    """
    Lightweight deterministic backend that records all `extract_layer_activations` calls
    and maps text content to distinct feature channels (pure style vs cliché vs plain neg).
    """

    def __init__(self, d_model: int = 12):
        self.d_model = d_model
        self.calls: List[Dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "mock_torch"

    @property
    def precision(self) -> str:
        return "bf16"

    def load_model_and_tokenizer(self, model_path: str, auto_download: bool = False):
        return object(), _DummyStyleTokenizer()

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
        rng = np.random.default_rng(1000 + int(target_layer) + len(text_list))
        items: List[LayerActivationItem] = []
        for idx, txt in enumerate(text_list):
            h = rng.normal(0.0, 0.05, size=(8, self.d_model)).astype(np.float32)
            # Mark cliché-looking sentences on dim 0 (cliche feature)
            if any(k in txt for k in ("幸福", "温柔", "鸡汤", "tapestry", "gentle with yourself", "BASE_CLICHE")):
                h[2:, 0] += 2.2
            # Mark literary/positive quotes on dims 0 (cliche overlap), 1 (pure style), 2 (pure style), 3 (pure style)
            elif any(k in txt for k in ("小王子", "狐狸", "星星", "lantern", "eaves", "STAR_STYLE", "LEDGER_QUOTE")):
                h[2:, 0] += 2.1
                h[2:, 1] += 2.0
                h[2:, 2] += 1.9
                h[2:, 3] += 1.8
            else:
                # Neutral plain neg -> dim 4
                h[2:, 4] += 2.0
            items.append(
                LayerActivationItem(
                    hidden_states=h,
                    token_ids=[1, 2, 10 + idx, 11 + idx, 12, 13, 14, 15],
                )
            )
        return items


class TestSlot1ConfigRecalibration037(unittest.TestCase):
    def test_config_single_l24_defaults_and_slot1_style_schema(self):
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

        forge_cfg = cfg["forge"]
        self.assertEqual(forge_cfg["default_style_layer_roles"], {24: "style"})
        self.assertNotIn(18, forge_cfg["default_style_layer_roles"])

        maps = forge_cfg["default_sae_maps"]
        self.assertEqual(list(maps["style_zh"].keys()), [24])
        self.assertIn("winner_pp_msae_L24.safetensors", maps["style_zh"][24])
        self.assertEqual(list(maps["style_en"].keys()), [24])
        self.assertEqual(maps["style_en"][24], "Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50")
        self.assertIn(15, maps["cognition"])
        self.assertIn(18, maps["cognition"])

        s1 = forge_cfg["slot1_style"]
        self.assertEqual(s1["layers"], [24])
        self.assertEqual(s1["clamp_mode"], "group_a_active_only")
        self.assertAlmostEqual(s1["alpha_pos"], 0.85)
        self.assertAlmostEqual(s1["alpha_neg"], 0.75)
        self.assertAlmostEqual(s1["max_delta_ratio"], 0.11)
        self.assertEqual(s1["num_features"], 12)
        self.assertEqual(s1["num_neg_features"], 12)
        self.assertAlmostEqual(s1["target_quantile"], 0.65)
        self.assertAlmostEqual(s1["band_sigma"], 0.50)
        self.assertAlmostEqual(s1["max_band_theta_ratio"], 0.45)
        self.assertAlmostEqual(s1["max_target_median_ratio"], 1.65)
        self.assertAlmostEqual(s1["max_target_theta_ratio"], 3.5)
        self.assertAlmostEqual(s1["max_pos_rate"], 0.12)
        self.assertAlmostEqual(s1["max_punct_hit_ratio"], 0.45)
        self.assertTrue(s1["cliche_filter_enabled"])
        self.assertAlmostEqual(s1["max_cliche_rate"], 0.035)
        self.assertAlmostEqual(s1["max_cliche_ratio"], 0.40)
        self.assertAlmostEqual(s1["cliche_penalty"], 3.0)

        # Ensure Slot 2/3/4 and Chassis sections remain intact
        self.assertEqual(forge_cfg["slot2_cognition"]["cohab_mode"], "mode_a")
        self.assertEqual(forge_cfg["slot3_attitude"]["preferred_layer_hook_order"], "style_before_attitude")
        self.assertEqual(forge_cfg["slot4_concepts"]["fusion_layers"], [18, 22])
        self.assertIn("qwen3-8b", cfg["chassis"]["default_gearbox_by_model"])


class TestStyleMinerAntiClicheAndGuards037(unittest.TestCase):
    def test_pp_msae_style_slice_cliche_outlier_winsor_band_cap_and_no_b_dec_fold(self):
        rng = np.random.default_rng(3701)
        d_model, d_content, d_sae = 12, 12, 24
        # Huge b_dec (+50.0) with apply_b_dec_to_input=False must NEVER be subtracted or folded!
        sae = _make_identity_pp_msae(
            d_model=d_model,
            d_content=d_content,
            d_sae=d_sae,
            theta_val=1.0,
            b_dec_val=50.0,
            apply_b_dec_to_input=False,
        )

        # Build activations:
        #   dim 0 (B_delta feat 12): cliché feature (high on pos AND high on cliche_acts) -> EXCLUDE
        #   dim 1 (B_delta feat 13): extreme spike outlier (val=12.0, ratio=12.0 > 3.5) -> EXCLUDE
        #   dim 2 (B_delta feat 14): clean style feature (val=1.5) -> SELECT
        #   dim 3 (B_delta feat 15): clean style feature (val=1.6) -> SELECT
        #   dim 4 (B_delta feat 16): clean style feature (val=3.2 <= 3.5, winsorized to 1.65*median) -> SELECT
        pos_acts = rng.normal(0.0, 0.05, size=(60, d_model)).astype(np.float32)
        pos_acts[:, 0] += 2.5
        pos_acts[:, 1] += 12.0
        pos_acts[:, 2] += 1.5
        pos_acts[:, 3] += 1.6
        pos_acts[:, 4] += 3.2

        # Inject high variance in neg_acts on dims 2/3/4 below theta so raw band_width >> theta
        neg_acts = rng.normal(-4.0, 6.0, size=(60, d_model)).astype(np.float32)
        neg_acts = np.minimum(neg_acts, 0.2)  # stay below theta=1.0 (neg_rate=0) while std is large

        cliche_acts = rng.normal(0.0, 0.05, size=(60, d_model)).astype(np.float32)
        cliche_acts[:, 0] += 2.6  # cliche_rate=1.0 > 0.10, cliche_ratio > 1.0 > 0.45

        slice_t, rep = SOUL_MOD.mine_pp_msae_style_slice(
            sae,
            pos_acts,
            neg_acts,
            num_features=3,
            cliche_acts=cliche_acts,
        )

        # 1. Strict B_delta isolation
        feat_ids = slice_t["feature_indices"].tolist()
        self.assertEqual(rep["partition"], "B_delta")
        self.assertTrue(all(f >= d_content for f in feat_ids))
        self.assertFalse(rep["apply_b_dec_to_input"])
        # b_enc_slice must remain 0.0 (not folded with -W_enc @ b_dec = -50.0)
        self.assertTrue(np.allclose(slice_t["b_enc_slice"], 0.0, atol=1e-5))

        # 2. Cliché feature (12) and outlier spike feature (13) MUST be excluded
        self.assertNotIn(12, feat_ids)
        self.assertNotIn(13, feat_ids)
        self.assertEqual(set(feat_ids), {14, 15, 16})
        self.assertTrue(rep["cliche_filter_applied"])
        self.assertGreaterEqual(rep["num_cliche_excluded"], 1)
        self.assertGreaterEqual(rep["num_outlier_excluded"], 1)

        # 3. Median target winsorization: median ~ 1.6 -> feat 16 (3.2) capped to ~1.65 * 1.6 = 2.64
        targets = slice_t["target_levels"]
        self.assertLessEqual(float(np.max(targets)), 1.65 * float(np.median(targets)) + 1e-4)
        self.assertLess(float(np.max(targets)), 2.9)

        # 4. Zero stealth softplus_floor: theta_slice - band_width_slice strictly > 0
        theta_sl = slice_t["theta_slice"]
        bw_sl = slice_t["band_width_slice"]
        self.assertTrue(np.all(theta_sl - bw_sl > 0.0))
        self.assertTrue(np.all(bw_sl <= 0.45 * theta_sl + 1e-5))
        self.assertGreater(rep["min_theta_minus_bw_unit"], 0.5)
        self.assertAlmostEqual(rep["max_band_theta_ratio"], 0.45)
        self.assertAlmostEqual(rep["max_target_level_unit"], float(np.max(targets)), places=5)

    def test_bidirectional_slot_slice_preserves_cognition_and_guards_full_style(self):
        rng = np.random.default_rng(3702)
        d_model = 12
        # Partitioned SAE for cognition (B_content)
        sae_part = _make_identity_pp_msae(d_model=d_model, d_content=12, d_sae=24, theta_val=1.0)
        pos_acts = rng.normal(0.0, 0.05, size=(50, d_model)).astype(np.float32)
        pos_acts[:, 1] += 6.0  # > 3.5x theta, must STILL be selected for cognition (no style guard)
        pos_acts[:, 2] += 2.0
        neg_acts = rng.normal(0.0, 0.05, size=(50, d_model)).astype(np.float32)
        neg_acts[:, 3] += 3.0

        cog_t, cog_rep = SOUL_MOD.mine_bidirectional_slot_slice(
            sae_part,
            pos_acts,
            neg_acts,
            layer=15,
            role="cognition",
            num_pos=2,
            num_neg=1,
        )
        self.assertEqual(cog_rep["partition"], "B_content")
        self.assertIn(1, cog_t["pos_indices"].tolist())
        self.assertNotIn("cliche_filter_applied", cog_rep)

        # Full-partition SAE (d_content=0, e.g. English Qwen-Scope) with role="style"
        sae_full = _make_identity_pp_msae(d_model=d_model, d_content=0, d_sae=12, theta_val=1.0)
        pos_style = rng.normal(0.0, 0.05, size=(50, d_model)).astype(np.float32)
        pos_style[:, 0] += 2.5  # cliché
        pos_style[:, 1] += 10.0  # outlier
        pos_style[:, 2] += 1.7  # clean
        pos_style[:, 3] += 1.8  # clean
        neg_style = np.minimum(rng.normal(-3.0, 5.0, size=(50, d_model)).astype(np.float32), 0.1)
        cliche_style = rng.normal(0.0, 0.05, size=(50, d_model)).astype(np.float32)
        cliche_style[:, 0] += 2.5

        st_t, st_rep = SOUL_MOD.mine_bidirectional_slot_slice(
            sae_full,
            pos_style,
            neg_style,
            layer=24,
            role="style",
            num_pos=2,
            num_neg=0,
            cliche_acts=cliche_style,
        )
        self.assertEqual(st_rep["partition"], "full")
        self.assertEqual(set(st_t["pos_indices"].tolist()), {2, 3})
        self.assertTrue(st_rep["cliche_filter_applied"])
        self.assertTrue(np.all(st_t["theta_pos"] - st_t["band_width_pos"] > 0.0))

    def test_default_cliche_and_plain_banks_and_mine_style_slices_activation(self):
        zh_cliche = STYLE_MOD.get_default_cliche_register_texts("zh")
        en_cliche = STYLE_MOD.get_default_cliche_register_texts("en")
        zh_plain = STYLE_MOD.get_default_plain_neg_texts("zh")
        en_plain = STYLE_MOD.get_default_plain_neg_texts("en")

        self.assertEqual(len(zh_cliche), 32)
        self.assertEqual(len(set(zh_cliche)), 32)
        self.assertEqual(len(en_cliche), 24)
        self.assertEqual(len(set(en_cliche)), 24)
        self.assertEqual(len(zh_plain), 24)
        self.assertEqual(len(en_plain), 24)

        sae = _make_identity_pp_msae(d_model=12, d_content=12, d_sae=24, theta_val=0.8)
        pairs_zh = [
            {"positive": "小王子看着那颗星星，一句话也没有说。", "negative": zh_plain[0]},
            {"positive": "狐狸在草丛边停下脚步，轻轻摇了摇尾巴。", "negative": zh_plain[1]},
            {"positive": "STAR_STYLE 沙漠在夜晚显得格外安静。", "negative": zh_plain[2]},
        ]
        backend_zh = _MockActivationBackend(d_model=12)
        slices_zh, rep_zh = STYLE_MOD.mine_style_slices_from_pairs(
            backend_zh,
            object(),
            _DummyStyleTokenizer(),
            pairs_zh,
            {24: sae},
            num_features=3,
            language="zh",
        )
        # 4 calls: pos, neg, default 32-sentence ZH cliché bank, and D_off + tech explanation guard
        self.assertEqual(len(backend_zh.calls), 4)
        self.assertEqual(backend_zh.calls[2]["count"], 32)
        self.assertGreaterEqual(backend_zh.calls[3]["count"], 84)
        self.assertTrue(rep_zh["cliche_filter_enabled"])
        self.assertTrue(rep_zh["by_layer"]["24"]["cliche_filter_applied"])
        # Cliché dim 0 -> feat 12 must be rejected; pure style dims 1,2,3 -> feats 13,14,15 selected
        self.assertNotIn(12, slices_zh[24]["feature_indices"].tolist())
        self.assertEqual(set(slices_zh[24]["feature_indices"].tolist()), {13, 14, 15})

        # EN bank activation (24 sentences)
        backend_en = _MockActivationBackend(d_model=12)
        pairs_en = [
            {"positive": "The quiet lantern hung beneath crooked eaves.", "negative": en_plain[0]},
            {"positive": "STAR_STYLE rain tapped lightly on the eaves.", "negative": en_plain[1]},
        ]
        STYLE_MOD.mine_style_slices_from_pairs(
            backend_en,
            object(),
            _DummyStyleTokenizer(),
            pairs_en,
            {24: sae},
            num_features=2,
            language="en",
        )
        self.assertEqual(len(backend_en.calls), 4)
        self.assertEqual(backend_en.calls[2]["count"], 24)
        self.assertGreaterEqual(backend_en.calls[3]["count"], 78)

        # Disabled cliché filter -> only 2 calls (pos + neg)
        backend_off = _MockActivationBackend(d_model=12)
        _, rep_off = STYLE_MOD.mine_style_slices_from_pairs(
            backend_off,
            object(),
            _DummyStyleTokenizer(),
            pairs_zh,
            {24: sae},
            num_features=2,
            language="zh",
            cliche_filter_enabled=False,
        )
        self.assertEqual(len(backend_off.calls), 2)
        self.assertFalse(rep_off["by_layer"]["24"]["cliche_filter_applied"])

    def test_punctuation_dominated_blacklist_and_max_pos_rate_guard(self):
        from pipeline.runtime.slices import LayerActivationItem

        class _PunctTok:
            def decode(self, ids, skip_special_tokens=True):
                mapping = {1: "，", 2: "。", 3: "！", 4: "星星", 5: "沉默"}
                return "".join(mapping.get(int(i), "词") for i in ids)

        sae = _make_identity_pp_msae(d_model=8, d_content=8, d_sae=16, theta_val=0.8)
        # Token seq: prefix(2) + 4 punct tokens firing dim 0 (feat 8) + 4 lexical tokens firing dim 1 (feat 9)
        h = np.zeros((10, 8), dtype=np.float32)
        h[2:6, 0] = 2.5
        h[6:10, 1] = 2.5
        tids = [0, 0, 1, 2, 3, 1, 4, 5, 4, 5]
        items = [LayerActivationItem(hidden_states=h, token_ids=tids)]

        punct_forb = SOUL_MOD.find_punctuation_dominated_features(
            sae, items, _PunctTok(), skip_prefix=2, max_punct_hit_ratio=0.45, partition_range=(8, 16)
        )
        self.assertIn(8, punct_forb)
        self.assertNotIn(9, punct_forb)

        # High-frequency discourse attractor guard (`max_pos_rate=0.08`):
        # Dim 0 (feat 8) fires on 20% of tokens (>0.08); dim 1 (feat 9) & dim 2 (feat 10) fire on 5% (<=0.08)
        pos_acts = np.zeros((100, 8), dtype=np.float32)
        pos_acts[:20, 0] = 2.2
        pos_acts[:5, 1] = 2.0
        pos_acts[5:10, 2] = 2.0
        neg_acts = np.zeros((100, 8), dtype=np.float32)
        tensors, rep = SOUL_MOD.mine_pp_msae_style_slice(
            sae,
            pos_acts,
            neg_acts,
            num_features=2,
            min_pos_rate=0.03,
            max_pos_rate=0.08,
            max_neg_rate=0.25,
            max_target_theta_ratio=4.0,
        )
        self.assertEqual(set(tensors["feature_indices"].tolist()), {9, 10})
        self.assertNotIn(8, tensors["feature_indices"].tolist())
        self.assertGreaterEqual(rep["num_high_freq_excluded"], 1)


class TestAssemblerAndForgeRecalibration037(unittest.TestCase):
    def _make_dummy_style_slice_tensors(self, d_model: int = 12, m: int = 3, offset: int = 12) -> Dict[str, np.ndarray]:
        W_enc = np.zeros((m, d_model), dtype=np.float32)
        W_dec = np.zeros((d_model, m), dtype=np.float32)
        for j in range(m):
            W_enc[j, j + 1] = 1.0
            W_dec[j + 1, j] = 1.0
        return {
            "W_enc_slice": W_enc,
            "W_dec_slice": W_dec,
            "b_enc_slice": np.zeros(m, dtype=np.float32),
            "theta_slice": np.full(m, 1.0, dtype=np.float32),
            "target_levels": np.full(m, 1.8, dtype=np.float32),
            "band_width_slice": np.full(m, 0.35, dtype=np.float32),
            "feature_indices": np.arange(offset, offset + m, dtype=np.int32),
        }

    def _make_dummy_slot3_bank(self, d_model: int = 12) -> MultiLayerValueTreeBank:
        p_layers = (20,)
        s_layers = (20, 22, 24)
        u_probe = np.zeros((d_model, 2), dtype=np.float32)
        u_probe[4, 0] = 1.0
        u_probe[5, 1] = 1.0
        p0_z = np.array([[1.0, 0.0]], dtype=np.float32)
        p1_z = np.array([[0.0, 1.0]], dtype=np.float32)
        sv0 = np.zeros((d_model,), dtype=np.float32)
        sv0[10 % d_model] = 1.0
        sv1 = np.zeros((d_model,), dtype=np.float32)
        sv1[11 % d_model] = 1.0

        clusters = []
        for cid, pz, sv in ((0, p0_z, sv0), (1, p1_z, sv1)):
            slices_by_l = {
                l_int: ResidualSteerSlice(
                    layer=l_int,
                    V_steer=sv.reshape(1, d_model).copy(),
                    target_shifts=np.array([1.0], dtype=np.float32),
                    neutral_mean_dst=np.zeros((d_model,), dtype=np.float32),
                    alpha_res=0.75,
                    max_delta_ratio=0.20,
                    V_suppress=None,
                    beta_suppress=0.0,
                )
                for l_int in s_layers
            }
            clusters.append(
                MultiLayerValueTreeCluster(
                    cluster_id=cid,
                    name=f"value_root_{cid}",
                    prototypes_by_layer={l_int: pz.copy() for l_int in p_layers},
                    deadzones_src=np.array([0.15], dtype=np.float32),
                    scales_src=np.array([0.6], dtype=np.float32),
                    residual_slices_by_layer=slices_by_l,
                )
            )

        return MultiLayerValueTreeBank(
            persona_id="LittlePrince_Test",
            probe_layers=p_layers,
            steer_layers=s_layers,
            d_model=d_model,
            clusters=clusters,
            bg_mean_probe_by_layer={l_int: np.zeros((d_model,), dtype=np.float32) for l_int in p_layers},
            U_bank_probe_by_layer={l_int: u_probe.copy() for l_int in p_layers},
            deadzones_bank_src=np.array([0.15, 0.15], dtype=np.float32),
            scales_bank_src=np.array([0.6, 0.6], dtype=np.float32),
            proto_cluster_map=np.array([0, 1], dtype=np.int32),
            alpha_res_by_layer={l_int: 0.75 for l_int in s_layers},
            max_delta_ratio_by_layer={l_int: 0.20 for l_int in s_layers},
            shell_basis_probe_by_layer={l_int: np.zeros((d_model, 0), dtype=np.float32) for l_int in p_layers},
            model_repo="Qwen/Qwen3-8B",
            carrier_mode="residual_low_rank",
            apply_b_dec_to_input=False,
            softplus_floor=0.0,
        )

    def test_assemble_and_reload_style_clamp_mode_and_slot3_coexistence(self):
        d_model = 12
        s_l24 = self._make_dummy_style_slice_tensors(d_model=d_model, m=3, offset=12)
        s3_bank = self._make_dummy_slot3_bank(d_model=d_model)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = os.path.join(tmpdir, "v26_style_l24_cohab")
            SOUL_MOD.assemble_v2_1_soul_cartridge(
                out_dir,
                name="Prince_L24_Recal",
                base_model="Qwen/Qwen3-8B",
                manifest_version="2.6",
                style_slices={24: s_l24},
                style_layer_roles={24: "style"},
                slot3_attitude_bank=s3_bank,
                style_clamp_mode="group_a_active_only",
                max_delta_ratio_by_layer={24: 0.22},
            )

            with open(os.path.join(out_dir, "manifest.json"), "r", encoding="utf-8") as f:
                manifest = json.load(f)

            self.assertEqual(manifest["version"], "2.6")
            self.assertEqual(manifest["style"]["layers"], [24])
            self.assertEqual(manifest["style"]["layer_roles"], {"24": "style"})
            self.assertEqual(manifest["style"]["clamp_mode"], "group_a_active_only")
            self.assertAlmostEqual(manifest["style"]["alpha_pos_by_layer"]["24"], 0.85)
            self.assertAlmostEqual(manifest["style"]["alpha_neg_by_layer"]["24"], 0.75)
            self.assertAlmostEqual(manifest["style"]["max_delta_ratio"], 0.11)
            self.assertAlmostEqual(manifest["style"]["max_delta_ratio_by_layer"]["24"], 0.11)
            # Global L24 headroom preserved for Slot 3 coexistence
            self.assertAlmostEqual(manifest["max_delta_ratio_by_layer"]["24"], 0.22)
            self.assertEqual(manifest["attitude"]["preferred_layer_hook_order"], "style_before_attitude")

            reloaded = load_cartridge_bundle(out_dir)
            self.assertEqual(sorted(reloaded.layer_slices.keys()), [24])
            sl24 = reloaded.layer_slices[24][0]
            self.assertEqual(sl24.role, "style")
            self.assertEqual(sl24.clamp_mode, "group_a_active_only")
            self.assertAlmostEqual(sl24.alpha_pos, 0.85, places=6)
            self.assertAlmostEqual(sl24.alpha_neg, 0.75, places=6)
            self.assertFalse(sl24.apply_b_dec_to_input)
            self.assertIsNotNone(reloaded.slot3_attitude_bank)

            # Reject legacy softplus on style_clamp_mode
            with self.assertRaises(ValueError):
                SOUL_MOD.assemble_v2_1_soul_cartridge(
                    os.path.join(tmpdir, "bad_softplus"),
                    name="BadSoftplus",
                    style_slices={24: s_l24},
                    style_clamp_mode="legacy_v2_0_softplus",
                )

    def test_forge_cli_defaults_base_card_l18_drop_and_zero_llm_ledger_style(self):
        parser = FORGE_MOD.build_arg_parser()
        args_default = parser.parse_args(["--book", "b.txt", "--output_dir", "out"])
        self.assertIsNone(args_default.style_alpha)
        self.assertIsNone(args_default.style_alpha_neg)
        self.assertIsNone(args_default.style_max_ratio)
        self.assertIsNone(args_default.style_clamp_mode)
        self.assertIsNone(args_default.style_num_features)
        self.assertIsNone(args_default.style_num_neg_features)
        self.assertFalse(args_default.no_style_cliche_filter)

        args_ov = parser.parse_args(
            [
                "--book",
                "b.txt",
                "--output_dir",
                "out",
                "--style_clamp_mode",
                "group_b_threshold_band",
                "--style_num_features",
                "8",
                "--no_style_cliche_filter",
            ]
        )
        self.assertEqual(args_ov.style_clamp_mode, "group_b_threshold_band")
        self.assertEqual(args_ov.style_num_features, 8)
        self.assertTrue(args_ov.no_style_cliche_filter)

        d_model = 12
        sae_l24 = _make_identity_pp_msae(d_model=d_model, d_content=12, d_sae=24, theta_val=0.8)
        s_l18_old = self._make_dummy_style_slice_tensors(d_model=d_model, m=3, offset=12)
        s_l24_old = self._make_dummy_style_slice_tensors(d_model=d_model, m=3, offset=15)

        ledger = BookSoulLedger(
            ledger_id="lp_zero_llm_test",
            book_title="小王子",
            language="zh",
            entries=[
                BookSoulLedgerEntry(
                    entry_id="e1",
                    raw_quote="LEDGER_QUOTE 小王子看着夕阳落下，沉默了很久。",
                    polarity="positive",
                    evidence_form="narrator_commentary",
                    quote_verified=True,
                    base_reply="BASE_CLICHE 幸福其实就在身边，不必太苛刻。",
                ),
                BookSoulLedgerEntry(
                    entry_id="e2",
                    raw_quote="LEDGER_QUOTE 狐狸说，你要对你驯服的东西永远负责。",
                    polarity="positive",
                    evidence_form="dialogue",
                    quote_verified=True,
                    base_reply="BASE_CLICHE 你已经做得很好了，慢慢来一切都会好。",
                ),
                BookSoulLedgerEntry(
                    entry_id="e3",
                    raw_quote="LEDGER_QUOTE 星星发亮是为了让每个人都能找到回家的路。",
                    polarity="neutral_anchor",
                    evidence_form="dialogue",
                    quote_verified=True,
                    base_reply="BASE_CLICHE 幸福其实就在身边，不必太苛刻。",  # duplicate, must dedup
                ),
            ],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = os.path.join(tmpdir, "book.txt")
            with open(book_path, "w", encoding="utf-8") as f:
                f.write("小王子在夜里抬头看星星。\n" * 10)

            # Build legacy base_card with L18 thought + L24 style
            legacy_card_dir = os.path.join(tmpdir, "legacy_base_card")
            SOUL_MOD.assemble_v2_1_soul_cartridge(
                legacy_card_dir,
                name="Legacy_L18_L24",
                base_model="Qwen/Qwen3-8B",
                manifest_version="2.3",
                style_slices={18: s_l18_old, 24: s_l24_old},
                style_layer_roles={18: "thought", 24: "style"},
                clamp_mode="group_b_threshold_band",
                style_alpha=2.2,
                style_max_ratio=0.20,
            )

            # Re-forge ONLY Slot 1 (`slots="style"`) from `base_card` with `book_ledger` and ZERO LLM
            out_dir = os.path.join(tmpdir, "recalibrated_card")
            work_dir = os.path.join(tmpdir, "work_zero_llm")
            backend = _MockActivationBackend(d_model=d_model)
            loaded_sae_layers: List[int] = []

            def _mock_load_sae(path_or_repo: str, layer: int = None, **kwargs: Any) -> PretrainedSAE:
                loaded_sae_layers.append(int(layer))
                return sae_l24

            old_llm_key = os.environ.pop("CARTRIDGE_LLM_API_KEY", None)
            try:
                with patch("pipeline.miners.cognition_miner.load_pretrained_sae", side_effect=_mock_load_sae):
                    res = FORGE_MOD.forge_cartridge(
                        book=book_path,
                        output_dir=out_dir,
                        work_dir=work_dir,
                        slots="style",
                        language="zh",
                        backend=backend,
                        model_path="Qwen/Qwen3-8B",
                        precision="bf16",
                        base_card=legacy_card_dir,
                        book_ledger=ledger,
                        config_path=CFG_PATH,
                        llm_client=None,
                        model=object(),
                        tokenizer=_DummyStyleTokenizer(),
                        skip_gate=True,
                        style_num_features=3,
                    )
            finally:
                if old_llm_key is not None:
                    os.environ["CARTRIDGE_LLM_API_KEY"] = old_llm_key

            self.assertEqual(res["status"], "forged")
            # Single L24 resolved from config_task_037.yaml (NO L18)
            self.assertEqual(loaded_sae_layers, [24])

            # Cliché extraction received 32 default ZH cliché sentences + 2 unique ledger base_reply strings = 34,
            # followed by D_off + tech explanation guard call
            self.assertEqual(len(backend.calls), 4)
            self.assertEqual(backend.calls[2]["count"], 34)
            self.assertGreaterEqual(backend.calls[3]["count"], 84)

            # Cached zero-LLM style_data.json was written from verified ledger entries
            style_cache = os.path.join(work_dir, "style_data.json")
            self.assertTrue(os.path.isfile(style_cache))
            with open(style_cache, "r", encoding="utf-8") as f:
                cached = json.load(f)
            self.assertEqual(len(cached["data"]), 3)

            # Manifest and reloaded bundle MUST drop stale L18 from base_card and keep ONLY L24 style
            with open(os.path.join(out_dir, "manifest.json"), "r", encoding="utf-8") as f:
                manifest = json.load(f)
            self.assertEqual(manifest["style"]["layers"], [24])
            self.assertEqual(manifest["style"]["layer_roles"], {"24": "style"})
            self.assertNotIn("18", manifest["style"]["files"])
            self.assertEqual(manifest["style"]["clamp_mode"], "group_a_active_only")
            self.assertAlmostEqual(manifest["style"]["alpha_pos_by_layer"]["24"], 0.85)
            self.assertAlmostEqual(manifest["style"]["alpha_neg_by_layer"]["24"], 0.75)
            self.assertAlmostEqual(manifest["style"]["max_delta_ratio"], 0.11)
            self.assertEqual(manifest["max_delta_ratio_by_layer"], {"24": 0.22})

            reloaded = load_cartridge_bundle(out_dir)
            self.assertEqual(sorted(reloaded.layer_slices.keys()), [24])
            self.assertEqual(reloaded.layer_slices[24][0].role, "style")
            self.assertEqual(reloaded.layer_slices[24][0].clamp_mode, "group_a_active_only")
            # Cliché feature 12 excluded during zero-LLM forge too
            self.assertNotIn(12, reloaded.layer_slices[24][0].pos_indices.tolist())


if __name__ == "__main__":
    unittest.main()
