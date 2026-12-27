"""
Unit Tests for Cartridge #054 Phase 1 Integration:
  - Dual de-warmed `0p_crisp` single-clutch Gearbox presets (`0p_crisp_terse_t84`, `0p_crisp_balanced_t144`)
  - Optional `EarlyVoiceProjectorBank` / `EarlyVoiceProjectorHook`
  - Optional `AntiWarmthShellBank` / `AntiWarmthShellHook`
  - Cross-backend parity (NumPy / Apple MLX / PyTorch), white-box invariants, manifest compatibility, and CLI.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _load_module_prefer_canonical(canonical_name: str, draft_rel_path: str):
    """
    Load canonical module post-merge, or fall back to loading its `_task_054` draft
    under the canonical name inside `sys.modules` during pre-merge sandbox verification.
    """
    draft_abs = os.path.join(_REPO_ROOT, draft_rel_path)
    if os.path.isfile(draft_abs):
        # Load draft directly when present in pre-merge workspace so draft edits are exercised.
        spec = importlib.util.spec_from_file_location(canonical_name, draft_abs)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[canonical_name] = mod
        spec.loader.exec_module(mod)
        return mod
    return importlib.import_module(canonical_name)


# Pre-import package graph before swapping _task_054 draft modules during pre-merge verification.
import pipeline.runtime.chat_window  # noqa: E402,F401
import pipeline.runtime.slices  # noqa: E402,F401
import pipeline.runtime.concept_atlas_v2  # noqa: E402,F401
import pipeline.runtime.book_activator  # noqa: E402,F401
import pipeline.runtime.slot2_cognition  # noqa: E402,F401
import pipeline.runtime.slot3_attitude  # noqa: E402,F401

# Ensure dependency order for pre-merge draft loading (no-op post-merge).
gearbox_mod = _load_module_prefer_canonical(
    "pipeline.runtime.gearbox", "pipeline/runtime/gearbox_task_054.py"
)
early_voice_mod = _load_module_prefer_canonical(
    "pipeline.runtime.early_voice", "pipeline/runtime/early_voice_task_054.py"
)
bundle_io_mod = _load_module_prefer_canonical(
    "pipeline.runtime.bundle_io", "pipeline/runtime/bundle_io_task_054.py"
)
mlx_backend_mod = _load_module_prefer_canonical(
    "pipeline.backends.mlx_backend", "pipeline/backends/mlx_backend_task_054.py"
)
torch_backend_mod = _load_module_prefer_canonical(
    "pipeline.backends.torch_backend", "pipeline/backends/torch_backend_task_054.py"
)
player_mod = _load_module_prefer_canonical(
    "pipeline.runtime.player", "pipeline/runtime/player_task_054.py"
)
play_mod = _load_module_prefer_canonical("play", "play_task_054.py")

from pipeline.libs.config_loader import load_pipeline_config  # noqa: E402

CANONICAL_GEARBOX_CLUTCH_NAME = gearbox_mod.CANONICAL_GEARBOX_CLUTCH_NAME
DELTA_CLUTCH_OBJECTIVE = gearbox_mod.DELTA_CLUTCH_OBJECTIVE
GEARBOX_CLUTCH_FORMAT_ID = gearbox_mod.GEARBOX_CLUTCH_FORMAT_ID
GEARBOX_PERSON_PRESETS = gearbox_mod.GEARBOX_PERSON_PRESETS
TurnProbeIsolationSpec = gearbox_mod.TurnProbeIsolationSpec
load_gearbox_v2_safetensors = gearbox_mod.load_gearbox_v2_safetensors

ANTI_WARMTH_SHELL_FORMAT_ID = early_voice_mod.ANTI_WARMTH_SHELL_FORMAT_ID
DEFAULT_ANTI_WARMTH_GAMMA = early_voice_mod.DEFAULT_ANTI_WARMTH_GAMMA
DEFAULT_LEAD_BOOST = early_voice_mod.DEFAULT_LEAD_BOOST
DEFAULT_LEAD_WINDOW_TOKENS = early_voice_mod.DEFAULT_LEAD_WINDOW_TOKENS
DEFAULT_MASK_MODE = early_voice_mod.DEFAULT_MASK_MODE
DEFAULT_MAX_DELTA_RATIO_LEAD = early_voice_mod.DEFAULT_MAX_DELTA_RATIO_LEAD
DEFAULT_MAX_DELTA_RATIO_STEADY = early_voice_mod.DEFAULT_MAX_DELTA_RATIO_STEADY
DEFAULT_STEADY_SCALE = early_voice_mod.DEFAULT_STEADY_SCALE
EARLY_VOICE_PROJECTOR_FORMAT_ID = early_voice_mod.EARLY_VOICE_PROJECTOR_FORMAT_ID
AntiWarmthShellBank = early_voice_mod.AntiWarmthShellBank
AntiWarmthShellHook = early_voice_mod.AntiWarmthShellHook
AntiWarmthShellLayerParam = early_voice_mod.AntiWarmthShellLayerParam
EarlyVoiceProjectorBank = early_voice_mod.EarlyVoiceProjectorBank
EarlyVoiceProjectorHook = early_voice_mod.EarlyVoiceProjectorHook
EarlyVoiceProjectorLayerParam = early_voice_mod.EarlyVoiceProjectorLayerParam
default_anti_warmth_telemetry = early_voice_mod.default_anti_warmth_telemetry
default_early_voice_telemetry = early_voice_mod.default_early_voice_telemetry

CartridgeRuntimeConfig = bundle_io_mod.CartridgeRuntimeConfig
load_cartridge_bundle = bundle_io_mod.load_cartridge_bundle

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _check_mlx_runtime() -> bool:
    if importlib.util.find_spec("mlx.core") is None:
        return False
    try:
        import mlx.core as mx

        if hasattr(mx, "metal") and not mx.metal.is_available():
            mx.set_default_device(mx.cpu)
        arr = mx.array([1.0, 2.0], dtype=mx.float32) + 1.0
        mx.eval(arr)
        return True
    except Exception:
        return False


HAS_MLX_RUNTIME = _check_mlx_runtime()


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_draft_or_canonical(draft_rel: str, canonical_rel: str) -> str:
    draft_abs = os.path.join(_REPO_ROOT, draft_rel)
    if os.path.isfile(draft_abs):
        return draft_abs
    return os.path.join(_REPO_ROOT, canonical_rel)


def _make_synthetic_ev_bank(d_model: int = 32, layers=(6, 8), rank: int = 4, seed: int = 7):
    rng = np.random.default_rng(seed)
    lp_map = {}
    for l_i in layers:
        q, _ = np.linalg.qr(rng.standard_normal((d_model, rank + 3)))
        lp_map[l_i] = EarlyVoiceProjectorLayerParam(
            layer=l_i,
            rms=30.0 + float(l_i),
            v_anti_rlhf=q[:, 0].astype(np.float32),
            v_contrast=q[:, 1].astype(np.float32),
            v_cadence=q[:, 2].astype(np.float32),
            U_voice=np.ascontiguousarray(q[:, 3:].T, dtype=np.float32),
            mu_target=(rng.standard_normal(d_model) * 0.5).astype(np.float32),
            mu_rlhf=(rng.standard_normal(d_model) * 0.5).astype(np.float32),
            diagnostics={"max_doff_cos": 1e-8},
        )
    return EarlyVoiceProjectorBank(
        book_name="synthetic_book",
        model_repo="toy/model",
        d_model=d_model,
        layers=tuple(layers),
        rank=rank,
        layer_params=lp_map,
    )


def _make_synthetic_aw_bank(d_model: int = 32, layers=(8, 10), rank: int = 4, seed: int = 19):
    rng = np.random.default_rng(seed)
    lp_map = {}
    for l_i in layers:
        q, _ = np.linalg.qr(rng.standard_normal((d_model, rank)))
        lp_map[l_i] = AntiWarmthShellLayerParam(
            layer=l_i,
            V_shell=np.ascontiguousarray(q.T, dtype=np.float32),
            margin=np.full((rank,), 0.05, dtype=np.float32),
            diagnostics={"max_doff_cos": 1e-8},
        )
    return AntiWarmthShellBank(
        model_repo="toy/model",
        d_model=d_model,
        layers=tuple(layers),
        rank=rank,
        margin_quantile=0.55,
        layer_params=lp_map,
    )


class TestStagedAssetsAndCrispPresets054(unittest.TestCase):
    EXPECTED_PRESETS = {
        "0p_crisp_terse_t84": (
            "chassis/presets/qwen3_8b_clutch_0p_crisp_terse_t84.safetensors",
            4339344,
            "f3eb4f4d27a64faafe5b54b9333c50003a87d8914e490e6daeb5fc7c58036c1f",
        ),
        "0p_crisp_balanced_t144": (
            "chassis/presets/qwen3_8b_clutch_0p_crisp_balanced_t144.safetensors",
            4339448,
            "05eff1add6230710957828ef95d8b499b5633bfdc9090d5cfbcbf49fecc4b267",
        ),
    }

    EXPECTED_EARLY_VOICE = {
        "chassis/early_voice/b1_little_prince_L6_12.safetensors": (
            591688,
            "e3526a64532ae50d5fbac974f82117cc080f6f53435f86548b5ccf6938b25a16",
            (6, 8, 10, 12),
        ),
        "chassis/early_voice/b1_luxun_nahan_L6_12.safetensors": (
            591688,
            "0a3f95d84faf9077760a427ecbdd88d8178081167e10528cda0afbb5020865fd",
            (6, 8, 10, 12),
        ),
        "chassis/early_voice/b1_little_prince_L8_16.safetensors": (
            739624,
            "f97d01115d741bc4d1f5393b76c5d1f305a9a591002bf2d2989ffd6140cb10ef",
            (8, 10, 12, 14, 16),
        ),
        "chassis/early_voice/b1_luxun_nahan_L8_16.safetensors": (
            739624,
            "33f51f7e80497ed00a30c69f75bbaa4f03649a667eb0d4ac3df18ca28b10346a",
            (8, 10, 12, 14, 16),
        ),
    }

    EXPECTED_ANTI_WARMTH = (
        "chassis/anti_warmth/route_c_anti_syc_L8_16.safetensors",
        328512,
        "c3748521fe08b47e46d19bf85805f374bcc24f29735dabc18fe425ee7dcbdd65",
        (8, 10, 12, 14, 16),
    )

    def test_crisp_presets_sha256_loading_and_registry(self):
        self.assertEqual(
            GEARBOX_PERSON_PRESETS,
            (
                "0p_format",
                "0p_crisp_terse_t84",
                "0p_crisp_balanced_t144",
                "1p_embodied",
                "3p_narrator",
                "2p_direct",
            ),
        )
        self.assertEqual(
            gearbox_mod._infer_clutch_objective_from_name("0p_crisp_custom", "foo.safetensors"),
            DELTA_CLUTCH_OBJECTIVE,
        )

        manifest_path = _resolve_draft_or_canonical(
            "chassis/presets/presets_manifest_task_054.json",
            "chassis/presets/presets_manifest.json",
        )
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertEqual(manifest["preset_order"], list(GEARBOX_PERSON_PRESETS))
        for p_id in GEARBOX_PERSON_PRESETS:
            self.assertIn(p_id, manifest["presets"])

        for p_id, (rel, exp_sz, exp_sha) in self.EXPECTED_PRESETS.items():
            abs_path = os.path.join(_REPO_ROOT, rel)
            self.assertTrue(os.path.isfile(abs_path))
            self.assertEqual(os.path.getsize(abs_path), exp_sz)
            self.assertEqual(_sha256_file(abs_path), exp_sha)
            entry = manifest["presets"][p_id]
            self.assertEqual(entry["artifacts"]["sha256"], exp_sha)
            self.assertEqual(entry["artifacts"]["size_bytes"], exp_sz)
            self.assertEqual(entry["clutch_objective"], DELTA_CLUTCH_OBJECTIVE)
            gb = load_gearbox_v2_safetensors(abs_path)
            self.assertEqual(gb.format_id, GEARBOX_CLUTCH_FORMAT_ID)
            self.assertEqual(gb.clutch_objective, DELTA_CLUTCH_OBJECTIVE)
            self.assertIsNone(gb.fade_schedule.fade_start_step)
            self.assertEqual(gb.langs, ["en", "fr", "ja", "zh"])
            self.assertEqual(gb.d_model, 4096)
            for lang in ("en", "fr", "ja", "zh"):
                self.assertEqual(gb.available_gears(lang), [CANONICAL_GEARBOX_CLUTCH_NAME])
                self.assertEqual(gb.resolve_gear(lang).k_soft, 16)

        cfg_path = _resolve_draft_or_canonical(
            "pipeline/config_task_054.yaml", "pipeline/config.yaml"
        )
        cfg = load_pipeline_config(cfg_path)
        presets_qwen = cfg["chassis"]["gearbox_presets_by_model"]["qwen3-8b"]
        self.assertIn("0p_crisp_terse_t84", presets_qwen)
        self.assertIn("0p_crisp_balanced_t144", presets_qwen)
        self.assertEqual(
            cfg["chassis"]["anti_warmth_by_model"]["qwen3-8b"],
            "chassis/anti_warmth/route_c_anti_syc_L8_16.safetensors",
        )

    def test_early_voice_and_anti_warmth_assets_sha256_and_doff(self):
        for rel, (exp_sz, exp_sha, exp_layers) in self.EXPECTED_EARLY_VOICE.items():
            abs_path = os.path.join(_REPO_ROOT, rel)
            self.assertTrue(os.path.isfile(abs_path))
            self.assertEqual(os.path.getsize(abs_path), exp_sz)
            self.assertEqual(_sha256_file(abs_path), exp_sha)
            bank = EarlyVoiceProjectorBank.load_safetensors(abs_path)
            self.assertEqual(bank.format_id, EARLY_VOICE_PROJECTOR_FORMAT_ID)
            self.assertEqual(bank.d_model, 4096)
            self.assertEqual(bank.layers, exp_layers)
            for l_i in exp_layers:
                lp = bank.layer_params[l_i]
                self.assertLess(float(lp.diagnostics["max_doff_cos"]), 1e-5)

        aw_rel, aw_sz, aw_sha, aw_layers = self.EXPECTED_ANTI_WARMTH
        aw_abs = os.path.join(_REPO_ROOT, aw_rel)
        self.assertTrue(os.path.isfile(aw_abs))
        self.assertEqual(os.path.getsize(aw_abs), aw_sz)
        self.assertEqual(_sha256_file(aw_abs), aw_sha)
        aw_bank = AntiWarmthShellBank.load_safetensors(aw_abs)
        self.assertEqual(aw_bank.format_id, ANTI_WARMTH_SHELL_FORMAT_ID)
        self.assertEqual(aw_bank.d_model, 4096)
        self.assertEqual(aw_bank.layers, aw_layers)
        for l_i in aw_layers:
            lp = aw_bank.layer_params[l_i]
            self.assertLess(float(lp.diagnostics["max_doff_cos"]), 1e-5)


class TestEarlyVoiceAndAntiWarmthInvariants054(unittest.TestCase):
    def test_safe_defaults_and_high_steady_scale_warning(self):
        self.assertEqual(DEFAULT_MASK_MODE, "assistant_and_decode")
        self.assertLessEqual(DEFAULT_STEADY_SCALE, 0.45)
        self.assertLessEqual(DEFAULT_MAX_DELTA_RATIO_STEADY, 0.05)

        ev_bank = _make_synthetic_ev_bank()
        aw_bank = _make_synthetic_aw_bank()
        with warnings.catch_warnings(record=True) as w_ev:
            warnings.simplefilter("always")
            _ = EarlyVoiceProjectorHook(ev_bank, steady_scale=0.85)
            self.assertTrue(any("steady_scale" in str(w.message) for w in w_ev))
        with warnings.catch_warnings(record=True) as w_aw:
            warnings.simplefilter("always")
            _ = AntiWarmthShellHook(aw_bank, steady_scale=0.80)
            self.assertTrue(any("steady_scale" in str(w.message) for w in w_aw))

    def test_roundtrip_serialization(self):
        ev_bank = _make_synthetic_ev_bank()
        aw_bank = _make_synthetic_aw_bank()
        with tempfile.TemporaryDirectory() as tmpdir:
            ev_st, ev_cfg = ev_bank.save_safetensors(os.path.join(tmpdir, "ev.safetensors"))
            self.assertTrue(os.path.isfile(ev_st) and os.path.isfile(ev_cfg))
            ev_re = EarlyVoiceProjectorBank.load_safetensors(ev_st)
            self.assertEqual(ev_re.layers, ev_bank.layers)
            self.assertEqual(ev_re.book_name, ev_bank.book_name)
            np.testing.assert_allclose(
                ev_re.layer_params[6].U_voice, ev_bank.layer_params[6].U_voice
            )

            aw_st, aw_cfg = aw_bank.save_safetensors(os.path.join(tmpdir, "aw.safetensors"))
            self.assertTrue(os.path.isfile(aw_st) and os.path.isfile(aw_cfg))
            aw_re = AntiWarmthShellBank.load_safetensors(aw_st)
            self.assertEqual(aw_re.layers, aw_bank.layers)
            np.testing.assert_allclose(
                aw_re.layer_params[8].V_shell, aw_bank.layer_params[8].V_shell
            )

    def test_whitebox_invariants_both_hooks_and_dict_isolation(self):
        rng = np.random.default_rng(123)
        ev_bank = _make_synthetic_ev_bank(d_model=32, layers=(6, 8))
        aw_bank = _make_synthetic_aw_bank(d_model=32, layers=(8, 10))
        iso = TurnProbeIsolationSpec(
            user_probe_span=(2, 10),
            splice_span=(12, 20),
            expected_prefill_tokens=24,
            gearbox_tokens=8,
        )
        iso_dict = iso.to_dict()
        # Ensure strong positive projection on V_shell so AntiWarmthShell activates on assistant+decode
        h_full = (rng.standard_normal((1, 30, 32)) * 2.0).astype(np.float32)
        h_full[:, 20:, :] += aw_bank.layer_params[8].V_shell[0] * 5.0

        for name, hook, layer in (
            ("early_voice", EarlyVoiceProjectorHook(ev_bank), 6),
            ("anti_warmth", AntiWarmthShellHook(aw_bank), 8),
        ):
            # 1. O(1) exact short-circuit when gate_g == 0.0
            hook.reset_turn(isolation=iso_dict, gate_g=0.0)
            out_zero = hook.apply_to_hidden(layer, h_full)
            self.assertIs(out_zero, h_full, f"{name}: gate_g=0 must return h unchanged")
            tel_z = hook.summarize_turn_audit()
            self.assertEqual(tel_z["short_circuit_calls"], 1)
            self.assertEqual(tel_z["active_tokens"], 0)

            # 2. Single-shot with dict isolation normalization
            hook.reset_turn(isolation=iso_dict, gate_g=0.8)
            out_single = hook.apply_to_hidden(layer, h_full)
            tel = hook.summarize_turn_audit()
            self.assertEqual(tel["user_span_delta_max"], 0.0, f"{name}: user span leaked")
            self.assertEqual(tel["spliced_span_delta_max"], 0.0, f"{name}: spliced span leaked")
            self.assertGreater(tel["active_tokens"], 0, f"{name}: expected active tokens")
            np.testing.assert_array_equal(out_single[:, :20, :], h_full[:, :20, :])

            # 3. Chunked prefill parity (< 1e-4)
            hook.reset_turn(isolation=iso, gate_g=0.8)
            c1 = hook.apply_to_hidden(layer, h_full[:, :11, :])
            c2 = hook.apply_to_hidden(layer, h_full[:, 11:22, :])
            c3 = hook.apply_to_hidden(layer, h_full[:, 22:, :])
            out_chunked = np.concatenate([c1, c2, c3], axis=1)
            diff = float(np.max(np.abs(out_single - out_chunked)))
            self.assertLess(diff, 1e-4, f"{name}: chunked parity diff={diff}")

            # 4. Deadzone zero-check on AntiWarmthShell
            if name == "anti_warmth":
                h_neg = np.zeros((1, 26, 32), dtype=np.float32)
                hook.reset_turn(isolation=iso, gate_g=0.8)
                out_dz = hook.apply_to_hidden(layer, h_neg)
                self.assertIs(out_dz, h_neg)
                self.assertEqual(hook.summarize_turn_audit()["deadzone_zero_calls"], 1)

    def test_cross_backend_numerical_parity(self):
        rng = np.random.default_rng(456)
        ev_bank = _make_synthetic_ev_bank(d_model=32, layers=(6, 8))
        aw_bank = _make_synthetic_aw_bank(d_model=32, layers=(8, 10))
        iso = TurnProbeIsolationSpec(
            user_probe_span=(2, 8),
            splice_span=(10, 16),
            expected_prefill_tokens=20,
            gearbox_tokens=6,
        )
        h_np = (rng.standard_normal((2, 28, 32)) * 1.5).astype(np.float32)
        h_np[:, 16:, :] += aw_bank.layer_params[8].V_shell[0] * 4.0

        for name, hook_cls, bank, layer in (
            ("early_voice", EarlyVoiceProjectorHook, ev_bank, 6),
            ("anti_warmth", AntiWarmthShellHook, aw_bank, 8),
        ):
            hk = hook_cls(bank)
            hk.reset_turn(isolation=iso, gate_g=0.75)
            ref = hk.apply_to_hidden(layer, h_np)
            hk.reset_turn(isolation=iso, gate_g=0.75)
            ref_2d = hk.apply_to_hidden(layer, h_np[0])

            if HAS_TORCH:
                import torch

                ht = torch.from_numpy(h_np.copy())
                hk.reset_turn(isolation=iso, gate_g=0.75)
                out_pt = hk.apply_to_hidden(layer, ht).numpy()
                self.assertLess(
                    float(np.max(np.abs(ref - out_pt))),
                    1e-4,
                    f"{name}: NumPy vs PyTorch 3D mismatch",
                )
                hk.reset_turn(isolation=iso, gate_g=0.75)
                out_pt_2d = hk.apply_to_hidden(layer, ht[0]).numpy()
                self.assertLess(
                    float(np.max(np.abs(ref_2d - out_pt_2d))),
                    1e-4,
                    f"{name}: NumPy vs PyTorch 2D mismatch",
                )

            if HAS_MLX_RUNTIME:
                import mlx.core as mx

                hm = mx.array(h_np.copy(), dtype=mx.float32)
                hk.reset_turn(isolation=iso, gate_g=0.75)
                out_mx_arr = hk.apply_to_hidden(layer, hm)
                mx.eval(out_mx_arr)
                out_mx = np.array(out_mx_arr, dtype=np.float32)
                self.assertLess(
                    float(np.max(np.abs(ref - out_mx))),
                    1e-4,
                    f"{name}: NumPy vs MLX 3D mismatch",
                )
                hk.reset_turn(isolation=iso, gate_g=0.75)
                out_mx_2d_arr = hk.apply_to_hidden(layer, hm[0])
                mx.eval(out_mx_2d_arr)
                out_mx_2d = np.array(out_mx_2d_arr, dtype=np.float32)
                self.assertLess(
                    float(np.max(np.abs(ref_2d - out_mx_2d))),
                    1e-4,
                    f"{name}: NumPy vs MLX 2D mismatch",
                )

    def test_manifest_backward_compatibility_and_early_voice_loading(self):
        ev_bank = _make_synthetic_ev_bank(d_model=16, layers=(6, 8))
        with tempfile.TemporaryDirectory() as tmpdir:
            # Legacy manifest without early_voice
            legacy_dir = os.path.join(tmpdir, "legacy")
            os.makedirs(legacy_dir)
            with open(os.path.join(legacy_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"version": "2.0", "name": "Legacy", "base_model": "toy/model"}, f)
            cfg_legacy = load_cartridge_bundle(legacy_dir)
            self.assertIsNone(cfg_legacy.early_voice_bank)
            self.assertIsNone(cfg_legacy.anti_warmth_bank)

            # Manifest with early_voice
            ev_dir = os.path.join(tmpdir, "with_ev")
            os.makedirs(ev_dir)
            ev_bank.save_safetensors(os.path.join(ev_dir, "early_voice.safetensors"))
            with open(os.path.join(ev_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "2.7",
                        "name": "WithEV",
                        "base_model": "toy/model",
                        "early_voice": {
                            "enabled": True,
                            "weights_path": "early_voice.safetensors",
                            "mask_mode": "assistant_and_decode",
                            "coeff": 0.9,
                            "lead_window_tokens": 18,
                            "lead_boost": 1.35,
                            "steady_scale": 0.30,
                            "max_delta_ratio_lead": 0.09,
                            "max_delta_ratio_steady": 0.04,
                        },
                    },
                    f,
                )
            cfg_ev = load_cartridge_bundle(ev_dir)
            self.assertIsNotNone(cfg_ev.early_voice_bank)
            self.assertTrue(cfg_ev.early_voice_enabled)
            self.assertAlmostEqual(cfg_ev.early_voice_coeff, 0.9)
            self.assertEqual(cfg_ev.early_voice_lead_window_tokens, 18)
            self.assertAlmostEqual(cfg_ev.early_voice_lead_boost, 1.35)
            self.assertAlmostEqual(cfg_ev.early_voice_steady_scale, 0.30)
            self.assertAlmostEqual(cfg_ev.early_voice_max_delta_ratio_lead, 0.09)
            self.assertAlmostEqual(cfg_ev.early_voice_max_delta_ratio_steady, 0.04)

    def test_cli_crisp_presets_and_early_voice_flags(self):
        parser = play_mod.build_arg_parser()
        for pid in ("0p_crisp_terse_t84", "0p_crisp_balanced_t144"):
            args = parser.parse_args(["--gearbox_preset", pid])
            self.assertEqual(args.gearbox_preset, pid)

        args_ev = parser.parse_args(
            [
                "--early_voice",
                "chassis/early_voice/b1_little_prince_L6_12.safetensors",
                "--early_voice_coeff",
                "0.8",
                "--anti_warmth",
                "--anti_warmth_gamma",
                "0.4",
            ]
        )
        self.assertEqual(
            args_ev.early_voice,
            "chassis/early_voice/b1_little_prince_L6_12.safetensors",
        )
        self.assertAlmostEqual(args_ev.early_voice_coeff, 0.8)
        self.assertTrue(args_ev.anti_warmth)
        self.assertAlmostEqual(args_ev.anti_warmth_gamma, 0.4)
        self.assertFalse(args_ev.no_early_voice)
        self.assertFalse(args_ev.no_anti_warmth)

        args_aw_path = parser.parse_args(
            [
                "--anti_warmth_path",
                "chassis/anti_warmth/route_c_anti_syc_L8_16.safetensors",
                "--no_early_voice",
                "--no_anti_warmth",
            ]
        )
        self.assertEqual(
            args_aw_path.anti_warmth_path,
            "chassis/anti_warmth/route_c_anti_syc_L8_16.safetensors",
        )
        self.assertTrue(args_aw_path.no_early_voice)
        self.assertTrue(args_aw_path.no_anti_warmth)

        with redirect_stdout(io.StringIO()):
            with patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit):
                    play_mod.main(
                        [
                            "--gearbox",
                            "/tmp/a.safetensors",
                            "--gearbox_preset",
                            "0p_crisp_terse_t84",
                        ]
                    )

        with patch.object(play_mod, "CartridgePlayer") as mock_cls:
            mock_cls.return_value.chat_loop.return_value = None
            play_mod.main(
                [
                    "--gearbox_preset",
                    "0p_crisp_terse_t84",
                    "--early_voice",
                    "chassis/early_voice/b1_little_prince_L6_12.safetensors",
                    "--anti_warmth",
                ]
            )
            _, kw = mock_cls.call_args
            self.assertEqual(kw["gearbox_preset"], "0p_crisp_terse_t84")
            self.assertEqual(
                kw["early_voice_path"],
                "chassis/early_voice/b1_little_prince_L6_12.safetensors",
            )
            self.assertTrue(kw["anti_warmth"])
            # Task #051: omitted CLI flags default to None so manifest/config values are preserved.
            self.assertIsNone(kw["early_voice_coeff"])
            self.assertIsNone(kw["anti_warmth_gamma"])


if __name__ == "__main__":
    unittest.main()
