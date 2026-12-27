"""
Unit Tests for Cartridge Tasks #051 & #052:
  - #051: Co-activation backoff (Slot 4 x Slot 2 x EarlyVoiceProjector) & smooth steady tail decay
  - #052: Slot 4 AutoTermIndex specificity stopwords & DynamicCapsuleAbsorber B1/B3 ranking fixes

Supports both pre-merge `_task_051_052` draft verification and post-merge canonical imports.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _load_module_prefer_canonical(canonical_name: str, draft_rel_path: str):
    """
    Load `_task_051_052` draft module under its canonical name during pre-merge verification,
    or import the canonical module post-merge once drafts are merged and removed.
    """
    draft_abs = os.path.join(_REPO_ROOT, draft_rel_path)
    if os.path.isfile(draft_abs):
        spec = importlib.util.spec_from_file_location(canonical_name, draft_abs)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[canonical_name] = mod
        spec.loader.exec_module(mod)
        return mod
    return importlib.import_module(canonical_name)


# Pre-import base dependencies before swapping draft modules in dependency order.
import pipeline.runtime.chat_window  # noqa: E402,F401
import pipeline.runtime.slices  # noqa: E402,F401
import pipeline.runtime.gearbox  # noqa: E402,F401
import pipeline.runtime.slot3_attitude  # noqa: E402,F401

concept_atlas_mod = _load_module_prefer_canonical(
    "pipeline.runtime.concept_atlas_v2",
    "pipeline/runtime/concept_atlas_v2_task_051_052.py",
)
slot2_mod = _load_module_prefer_canonical(
    "pipeline.runtime.slot2_cognition",
    "pipeline/runtime/slot2_cognition_task_051_052.py",
)
book_act_mod = _load_module_prefer_canonical(
    "pipeline.runtime.book_activator",
    "pipeline/runtime/book_activator_task_051_052.py",
)
early_voice_mod = _load_module_prefer_canonical(
    "pipeline.runtime.early_voice",
    "pipeline/runtime/early_voice_task_051_052.py",
)
bundle_io_mod = _load_module_prefer_canonical(
    "pipeline.runtime.bundle_io",
    "pipeline/runtime/bundle_io_task_051_052.py",
)
mlx_backend_mod = _load_module_prefer_canonical(
    "pipeline.backends.mlx_backend",
    "pipeline/backends/mlx_backend_task_051_052.py",
)
torch_backend_mod = _load_module_prefer_canonical(
    "pipeline.backends.torch_backend",
    "pipeline/backends/torch_backend_task_051_052.py",
)
player_mod = _load_module_prefer_canonical(
    "pipeline.runtime.player",
    "pipeline/runtime/player_task_051_052.py",
)
play_mod = _load_module_prefer_canonical("play", "play_task_051_052.py")

from pipeline.libs.config_loader import load_pipeline_config  # noqa: E402
from pipeline.miners.capsules.schema import AtomicCapsuleSpec  # noqa: E402
from pipeline.runtime.gearbox import TurnProbeIsolationSpec  # noqa: E402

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


HAS_MLX = _check_mlx_runtime()

_LP_ATLAS_ST = Path(_REPO_ROOT) / "cartridges" / "Qwen3-8B_小王子_v2_7_042_bistyle" / "concepts" / "concept_atlas_v2.safetensors"
_NH_ATLAS_ST = Path(_REPO_ROOT) / "cartridges" / "Qwen3-8B_呐喊_v2_7_042_clean" / "concepts" / "concept_atlas_v2.safetensors"


def _make_orth_basis(d: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((d, d)).astype(np.float64))
    return q.astype(np.float32)


def _make_ev_bank(d: int = 16, layers: Tuple[int, ...] = (6, 8), seed: int = 7):
    rng = np.random.default_rng(seed)
    lp_map = {}
    for lyr in layers:
        q = _make_orth_basis(d, seed=seed + lyr)
        lp_map[lyr] = early_voice_mod.EarlyVoiceProjectorLayerParam(
            layer=lyr,
            rms=1.0,
            v_anti_rlhf=q[0],
            v_contrast=q[1],
            v_cadence=q[2],
            U_voice=q[3:5],
            mu_target=rng.standard_normal(d).astype(np.float32) * 0.2,
            mu_rlhf=np.zeros(d, dtype=np.float32),
        )
    return early_voice_mod.EarlyVoiceProjectorBank(
        book_name="test_book",
        model_repo="test/model",
        d_model=d,
        layers=layers,
        rank=2,
        layer_params=lp_map,
    )


def _make_aw_bank(d: int = 16, layers: Tuple[int, ...] = (8, 10), seed: int = 13):
    lp_map = {}
    for lyr in layers:
        q = _make_orth_basis(d, seed=seed + lyr)
        lp_map[lyr] = early_voice_mod.AntiWarmthShellLayerParam(
            layer=lyr,
            V_shell=q[:2],
            margin=np.array([0.05, 0.05], dtype=np.float32),
        )
    return early_voice_mod.AntiWarmthShellBank(
        model_repo="test/model",
        d_model=d,
        layers=layers,
        rank=2,
        margin_quantile=0.55,
        layer_params=lp_map,
    )


def _make_slot2_bank(d: int = 16, layers: Tuple[int, ...] = (15, 20), seed: int = 21):
    q = _make_orth_basis(d, seed=seed)
    banks = {}
    for lyr in layers:
        c0 = slot2_mod.Slot2LayerClusterParam(
            cluster_id=0,
            P_T=q[:, :2],
            u_stance=q[:, 2],
            v_neg=q[:, 3],
            tau=0.05,
            sat=0.5,
            target_shift=0.8,
            neg_deadzone=0.2,
            tau_chat=0.05,
            sat_chat=0.5,
        )
        banks[lyr] = slot2_mod.Slot2LayerBank(
            layer=lyr,
            mu_neu=np.zeros(d, dtype=np.float32),
            rms=1.0,
            V_lit=np.zeros((d, 0), dtype=np.float32),
            b_dir=q[:, 4],
            clusters=[c0],
            mu_raw_obj=np.zeros(d, dtype=np.float32),
            mu_chat_obj=np.zeros(d, dtype=np.float32),
        )
    return slot2_mod.Slot2CognitionBank(
        persona_id="test_persona",
        layer_banks=banks,
        alpha_by_layer={l: 0.25 for l in layers},
        ema_warmup_tokens=1,
    )


def _make_book_act_bank(d: int = 16, layers: Tuple[int, ...] = (18, 20), seed: int = 31):
    q = _make_orth_basis(d, seed=seed)
    lp_map = {}
    for lyr in layers:
        lp_map[lyr] = book_act_mod.BookActivatorLayerParam(
            layer=lyr,
            rms=1.0,
            mu_bg=np.zeros(d, dtype=np.float32),
            V_lit=np.zeros((d, 0), dtype=np.float32),
            W_ccs=q[:, :4],
            A_units=np.eye(4, 2, dtype=np.float32),
            U_steer=q[:, 4:6].T.copy(),
            U_gate_basis=np.eye(4, 2, dtype=np.float32),
            mu_chat_obj=np.zeros(4, dtype=np.float32),
            mu_raw_obj=np.zeros(4, dtype=np.float32),
            tau_chat=0.05,
            sat_chat=0.5,
            tau_raw=0.05,
            sat_raw=0.5,
            selected_unit_ids=(0, 1),
        )
    return book_act_mod.BookActivatorSlot2Bank(
        book_id="test_ba",
        layer_params=lp_map,
        alpha_by_layer={l: 0.20 for l in layers},
        gate_warmup_tokens=1,
    )


class TestEarlyVoiceAndAntiWarmthDecay051(unittest.TestCase):
    def test_invalid_steady_decay_end_token_raises(self) -> None:
        ev_bank = _make_ev_bank()
        aw_bank = _make_aw_bank()
        with self.assertRaises(ValueError):
            early_voice_mod.EarlyVoiceProjectorHook(
                ev_bank, lead_window_tokens=10, steady_decay_end_token=9
            )
        with self.assertRaises(ValueError):
            early_voice_mod.AntiWarmthShellHook(
                aw_bank, lead_window_tokens=10, steady_decay_end_token=5
            )

    def test_ev_smooth_decay_short_circuit_chunked_and_backend_parity(self) -> None:
        d = 16
        bank = _make_ev_bank(d=d, layers=(6,))
        exp_p = 6
        iso = TurnProbeIsolationSpec(
            user_probe_span=(1, 4),
            splice_span=(4, 6),
            expected_prefill_tokens=exp_p,
        )
        hook_np = early_voice_mod.EarlyVoiceProjectorHook(
            bank,
            coeff=1.0,
            lead_window_tokens=4,
            lead_boost=1.4,
            steady_scale=0.4,
            max_delta_ratio_lead=0.10,
            max_delta_ratio_steady=0.05,
            steady_decay_end_token=10,
            mask_mode="assistant_and_decode",
        )
        rng = np.random.default_rng(123)
        h_full = rng.standard_normal((1, 22, d)).astype(np.float32) * 0.5 + 0.3

        hook_np.reset_turn(isolation=iso, gate_g=1.0)
        out_full = hook_np.apply_to_hidden(6, h_full)
        delta_full = np.linalg.norm(out_full[0] - h_full[0], axis=-1)

        # User + splice protected
        np.testing.assert_allclose(delta_full[:6], 0.0, atol=0.0)
        # Lead window active (pos 6..9)
        self.assertTrue(np.all(delta_full[6:10] > 1e-4))
        # Decay window strictly decreasing (pos 10..15)
        self.assertGreater(delta_full[10], delta_full[13])
        self.assertGreater(delta_full[13], delta_full[15])
        self.assertGreater(delta_full[15], 0.0)
        # Past decay_end (pos >= exp_p + 10 = 16): exact 0.0!
        np.testing.assert_allclose(delta_full[16:], 0.0, atol=0.0)

        # Past decay_end single decode token short-circuits cleanly
        tel_before = hook_np.summarize_turn_audit()
        self.assertEqual(tel_before["steady_decay_end_token"], 10)
        h_tail = h_full[:, 18:19, :]
        out_tail = hook_np.apply_to_hidden(6, h_tail)
        tel_after = hook_np.summarize_turn_audit()
        self.assertEqual(tel_after["short_circuit_calls"], tel_before["short_circuit_calls"] + 1)
        np.testing.assert_array_equal(out_tail, h_tail)

        # Chunked prefill + decode parity vs full pass
        hook_np.reset_turn(isolation=iso, gate_g=1.0)
        chunks = [h_full[:, :3, :], h_full[:, 3:8, :], h_full[:, 8:13, :], h_full[:, 13:17, :], h_full[:, 17:, :]]
        out_chunked = np.concatenate([hook_np.apply_to_hidden(6, c) for c in chunks], axis=1)
        np.testing.assert_allclose(out_chunked, out_full, atol=1e-6)

        if HAS_TORCH:
            import torch

            hook_np.reset_turn(isolation=iso, gate_g=1.0)
            out_pt = hook_np.apply_to_hidden(6, torch.from_numpy(h_full)).numpy()
            self.assertLess(float(np.max(np.abs(out_pt - out_full))), 1e-5)

        if HAS_MLX:
            import mlx.core as mx

            hook_np.reset_turn(isolation=iso, gate_g=1.0)
            out_mx = np.array(hook_np.apply_to_hidden(6, mx.array(h_full)))
            self.assertLess(float(np.max(np.abs(out_mx - out_full))), 1e-5)

    def test_ev_isolation_none_prefill_and_decode_decay(self) -> None:
        d = 16
        bank = _make_ev_bank(d=d, layers=(6,))
        hook = early_voice_mod.EarlyVoiceProjectorHook(
            bank,
            lead_window_tokens=2,
            steady_scale=0.4,
            steady_decay_end_token=5,
        )
        rng = np.random.default_rng(77)
        h_pref = rng.standard_normal((1, 8, d)).astype(np.float32) * 0.5 + 0.3
        hook.reset_turn(isolation=None, gate_g=1.0)
        out_pref = hook.apply_to_hidden(6, h_pref)
        d_pref = np.linalg.norm(out_pref[0] - h_pref[0], axis=-1)
        np.testing.assert_allclose(d_pref[:-1], 0.0, atol=0.0)
        self.assertGreater(d_pref[-1], 1e-4)

        dec_deltas = []
        for _ in range(7):
            h_d = rng.standard_normal((1, 1, d)).astype(np.float32) * 0.5 + 0.3
            out_d = hook.apply_to_hidden(6, h_d)
            dec_deltas.append(float(np.linalg.norm(out_d - h_d)))
        # Decode offsets 0,1 inside lead; 2,3,4 decay; 5,6 exact 0.0
        self.assertGreater(dec_deltas[0], 0.0)
        self.assertGreater(dec_deltas[2], dec_deltas[4])
        self.assertEqual(dec_deltas[5], 0.0)
        self.assertEqual(dec_deltas[6], 0.0)

    def test_aw_smooth_decay_and_parity(self) -> None:
        d = 16
        bank = _make_aw_bank(d=d, layers=(8,))
        iso = TurnProbeIsolationSpec(
            user_probe_span=(1, 4),
            splice_span=(4, 6),
            expected_prefill_tokens=6,
        )
        hook = early_voice_mod.AntiWarmthShellHook(
            bank,
            gamma=0.4,
            lead_window_tokens=3,
            lead_boost=1.4,
            steady_scale=0.35,
            max_delta_ratio_lead=0.10,
            max_delta_ratio_steady=0.05,
            steady_decay_end_token=7,
        )
        # Align strongly along V_shell[0] so excess > 0 at every token
        v0 = bank.layer_params[8].V_shell[0]
        h = np.broadcast_to((2.0 * v0)[None, None, :], (1, 18, d)).copy().astype(np.float32)
        hook.reset_turn(isolation=iso, gate_g=1.0)
        out_np = hook.apply_to_hidden(8, h)
        dn = np.linalg.norm(out_np[0] - h[0], axis=-1)
        np.testing.assert_allclose(dn[:6], 0.0, atol=0.0)
        self.assertTrue(np.all(dn[6:9] > 1e-4))
        self.assertGreater(dn[9], dn[12])
        self.assertGreater(dn[12], 0.0)
        np.testing.assert_allclose(dn[13:], 0.0, atol=0.0)

        if HAS_TORCH:
            import torch

            hook.reset_turn(isolation=iso, gate_g=1.0)
            out_pt = hook.apply_to_hidden(8, torch.from_numpy(h)).numpy()
            self.assertLess(float(np.max(np.abs(out_pt - out_np))), 1e-5)

        if HAS_MLX:
            import mlx.core as mx

            hook.reset_turn(isolation=iso, gate_g=1.0)
            out_mx = np.array(hook.apply_to_hidden(8, mx.array(h)))
            self.assertLess(float(np.max(np.abs(out_mx - out_np))), 1e-5)


class TestTurnCoactScale051(unittest.TestCase):
    def test_ev_and_aw_coact_scale_and_turn_reset(self) -> None:
        ev_hook = early_voice_mod.EarlyVoiceProjectorHook(_make_ev_bank(layers=(6,)), coeff=1.0)
        aw_hook = early_voice_mod.AntiWarmthShellHook(
            _make_aw_bank(layers=(8,)),
            gamma=0.5,
            max_delta_ratio_lead=1.0,
            max_delta_ratio_steady=1.0,
        )
        iso = TurnProbeIsolationSpec(user_probe_span=(1, 4), splice_span=(4, 6), expected_prefill_tokens=6)

        with self.assertRaises(ValueError):
            ev_hook.set_turn_coact_scale(-0.1)
        with self.assertRaises(ValueError):
            ev_hook.set_turn_coact_scale(float("nan"))
        with self.assertRaises(ValueError):
            aw_hook.set_turn_coact_scale(-0.2)

        rng = np.random.default_rng(5)
        h = rng.standard_normal((1, 10, 16)).astype(np.float32) * 0.5 + 0.3

        ev_hook.reset_turn(isolation=iso, gate_g=1.0)
        d1 = np.linalg.norm(ev_hook.apply_to_hidden(6, h) - h, axis=-1)

        ev_hook.reset_turn(isolation=iso, gate_g=1.0, coeff_scale=0.5)
        d_half = np.linalg.norm(ev_hook.apply_to_hidden(6, h) - h, axis=-1)
        tel = ev_hook.summarize_turn_audit()
        self.assertAlmostEqual(tel["coeff_scale"], 0.5)
        self.assertAlmostEqual(tel["effective_coeff"], 0.5)
        np.testing.assert_allclose(d_half, d1 * 0.5, atol=1e-5)

        ev_hook.reset_turn(isolation=iso, gate_g=1.0)
        ev_hook.set_turn_coact_scale(0.0)
        out_zero = ev_hook.apply_to_hidden(6, h)
        np.testing.assert_array_equal(out_zero, h)
        self.assertEqual(ev_hook.summarize_turn_audit()["short_circuit_calls"], 1)

        # Cross-turn leak check: reset_turn restores 1.0
        ev_hook.reset_turn(isolation=iso, gate_g=1.0)
        self.assertAlmostEqual(ev_hook.summarize_turn_audit()["coeff_scale"], 1.0)

        # Anti-warmth scale
        v0 = aw_hook.bank.layer_params[8].V_shell[0]
        ha = np.broadcast_to((2.0 * v0)[None, None, :], (1, 10, 16)).copy().astype(np.float32)
        aw_hook.reset_turn(isolation=iso, gate_g=1.0)
        da1 = np.linalg.norm(aw_hook.apply_to_hidden(8, ha) - ha, axis=-1)
        aw_hook.reset_turn(isolation=iso, gate_g=1.0, gamma_scale=0.4)
        da_scaled = np.linalg.norm(aw_hook.apply_to_hidden(8, ha) - ha, axis=-1)
        np.testing.assert_allclose(da_scaled, da1 * 0.4, atol=1e-5)
        self.assertAlmostEqual(aw_hook.summarize_turn_audit()["effective_gamma"], 0.2)
        aw_hook.reset_turn(isolation=iso, gate_g=1.0)
        self.assertAlmostEqual(aw_hook.summarize_turn_audit()["gamma_scale"], 1.0)

    def test_slot2_and_book_activator_coact_scale_and_signature_compat(self) -> None:
        s2_hook = slot2_mod.Slot2CognitionHook(_make_slot2_bank(layers=(15,)))
        ba_hook = book_act_mod.BookActivatorSlot2Hook(_make_book_act_bank(layers=(18,)))

        # reset_turn parameter signatures MUST remain 100% backward-compatible
        self.assertEqual(list(inspect.signature(s2_hook.reset_turn).parameters.keys()), ["isolation", "token_ids"])
        self.assertEqual(list(inspect.signature(ba_hook.reset_turn).parameters.keys()), ["isolation", "token_ids"])

        with self.assertRaises(ValueError):
            s2_hook.set_turn_coact_scale(-1.0)
        with self.assertRaises(ValueError):
            ba_hook.set_turn_coact_scale(float("inf"))

        # Slot2CognitionHook exact scaling + 0.0 short-circuit + reset
        rng = np.random.default_rng(19)
        h = rng.standard_normal((1, 8, 16)).astype(np.float32) * 0.5
        s2_hook.reset_turn(isolation=None, token_ids=None)
        d1 = np.linalg.norm(s2_hook.apply_layer(15, h) - h, axis=-1)
        self.assertTrue(np.any(d1 > 1e-4))

        s2_hook.reset_turn(isolation=None, token_ids=None)
        s2_hook.set_turn_coact_scale(0.5)
        d_half = np.linalg.norm(s2_hook.apply_layer(15, h) - h, axis=-1)
        self.assertAlmostEqual(s2_hook.summarize_turn_audit()["turn_coact_scale"], 0.5)
        np.testing.assert_allclose(d_half, d1 * 0.5, atol=1e-5)

        s2_hook.reset_turn(isolation=None, token_ids=None)
        s2_hook.set_turn_coact_scale(0.0)
        out0 = s2_hook.apply_layer(15, h)
        np.testing.assert_array_equal(out0, h)
        s2_hook.reset_turn(isolation=None, token_ids=None)
        self.assertAlmostEqual(s2_hook.summarize_turn_audit()["turn_coact_scale"], 1.0)

        # BookActivatorSlot2Hook exact scaling + 0.0 short-circuit + reset
        ba_hook.reset_turn(isolation=None, token_ids=None)
        bd1 = np.linalg.norm(ba_hook.apply_layer(18, h) - h, axis=-1)
        self.assertTrue(np.any(bd1 > 1e-4))

        ba_hook.reset_turn(isolation=None, token_ids=None)
        ba_hook.set_turn_coact_scale(0.5)
        bd_half = np.linalg.norm(ba_hook.apply_layer(18, h) - h, axis=-1)
        self.assertAlmostEqual(ba_hook.summarize_turn_audit()["turn_coact_scale"], 0.5)
        np.testing.assert_allclose(bd_half, bd1 * 0.5, atol=1e-5)

        ba_hook.reset_turn(isolation=None, token_ids=None)
        ba_hook.set_turn_coact_scale(0.0)
        bout0 = ba_hook.apply_layer(18, h)
        np.testing.assert_array_equal(bout0, h)
        ba_hook.reset_turn(isolation=None, token_ids=None)
        self.assertAlmostEqual(ba_hook.summarize_turn_audit()["turn_coact_scale"], 1.0)


class TestBundleIOConfigAndCLI051(unittest.TestCase):
    def test_play_parser_defaults_and_new_flags(self) -> None:
        parser = play_mod.build_arg_parser()
        args_default = parser.parse_args(["--cartridge", "dummy"])
        self.assertIsNone(args_default.early_voice_coeff)
        self.assertIsNone(args_default.anti_warmth_gamma)
        self.assertIsNone(args_default.early_voice_steady_decay_end_token)
        self.assertIsNone(args_default.slot4_coact_slot2_scale)
        self.assertIsNone(args_default.slot4_coact_early_voice_scale)

        args_set = parser.parse_args([
            "--cartridge", "dummy",
            "--early_voice_coeff", "0.75",
            "--anti_warmth_gamma", "0.25",
            "--early_voice_steady_decay_end_token", "48",
            "--slot4_coact_slot2_scale", "0.50",
            "--slot4_coact_early_voice_scale", "0.65",
        ])
        self.assertAlmostEqual(args_set.early_voice_coeff, 0.75)
        self.assertAlmostEqual(args_set.anti_warmth_gamma, 0.25)
        self.assertEqual(args_set.early_voice_steady_decay_end_token, 48)
        self.assertAlmostEqual(args_set.slot4_coact_slot2_scale, 0.50)
        self.assertAlmostEqual(args_set.slot4_coact_early_voice_scale, 0.65)

    def test_bundle_io_validation_and_manifest_parsing(self) -> None:
        cfg_def = bundle_io_mod.CartridgeRuntimeConfig()
        self.assertIsNone(cfg_def.early_voice_steady_decay_end_token)
        self.assertAlmostEqual(cfg_def.slot4_coact_slot2_scale, 0.55)
        self.assertAlmostEqual(cfg_def.slot4_coact_early_voice_scale, 0.60)
        self.assertFalse(cfg_def.anti_warmth_enabled)

        with self.assertRaises(ValueError):
            bundle_io_mod.CartridgeRuntimeConfig(
                early_voice_lead_window_tokens=22,
                early_voice_steady_decay_end_token=10,
            )
        with self.assertRaises(ValueError):
            bundle_io_mod.CartridgeRuntimeConfig(slot4_coact_slot2_scale=-0.1)
        with self.assertRaises(ValueError):
            bundle_io_mod.CartridgeRuntimeConfig(slot4_coact_early_voice_scale=float("nan"))

        with tempfile.TemporaryDirectory() as tmp:
            manifest = {
                "name": "test_ev_manifest",
                "version": "2.7",
                "base_model": "Qwen/Qwen3-8B",
                "early_voice": {
                    "enabled": True,
                    "coeff": 0.8,
                    "lead_window_tokens": 16,
                    "steady_decay_end_token": 40,
                },
            }
            (Path(tmp) / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            loaded = bundle_io_mod.load_cartridge_bundle(tmp)
            self.assertAlmostEqual(loaded.early_voice_coeff, 0.8)
            self.assertEqual(loaded.early_voice_lead_window_tokens, 16)
            self.assertEqual(loaded.early_voice_steady_decay_end_token, 40)

        draft_cfg_yaml = Path(_REPO_ROOT) / "pipeline" / "config_task_051_052.yaml"
        cfg_yaml_path = draft_cfg_yaml if draft_cfg_yaml.is_file() else (Path(_REPO_ROOT) / "pipeline" / "config.yaml")
        yaml_cfg = load_pipeline_config(str(cfg_yaml_path))
        s4 = yaml_cfg["forge"]["slot4_concepts"]
        self.assertAlmostEqual(float(s4["coact_slot2_scale"]), 0.55)
        self.assertAlmostEqual(float(s4["coact_early_voice_scale"]), 0.60)
        self.assertIsNone(s4["early_voice_steady_decay_end_token"])


class TestSlot4AutoTermIndexAndRanking052(unittest.TestCase):
    @unittest.skipUnless(_LP_ATLAS_ST.is_file(), "Little Prince fixture missing")
    def test_little_prince_stopwords_and_real_hits(self) -> None:
        atlas = concept_atlas_mod.load_concept_atlas_v2_safetensors(str(_LP_ATLAS_ST))
        idx = concept_atlas_mod.AutoTermIndex.build_from_capsules([e.capsule for e in atlas.entries])

        m_c4, c_c4 = idx.lookup_query_candidates("你知道那个整天只顾着数数字、从不闻花香的大人是怎么说的吗？")
        self.assertEqual(m_c4, [])
        self.assertEqual(c_c4, [])

        m_b1, _ = idx.lookup_query_candidates("小王子离开自己的星球前，对那朵骄傲的玫瑰和星球上的火山做了什么？")
        self.assertIn("火山", m_b1)
        m_b2, _ = idx.lookup_query_candidates("为什么狐狸说驯养很重要？它告诉小王子什么秘密？")
        self.assertIn("狐狸", m_b2)
        m_b3, _ = idx.lookup_query_candidates("最后飞行员想起给小王子画的羊嘴套时，为什么心里一直放不下？")
        self.assertIn("羊嘴套", m_b3)

    @unittest.skipUnless(_NH_ATLAS_ST.is_file(), "Nahan fixture missing")
    def test_nahan_stopwords_clean(self) -> None:
        atlas = concept_atlas_mod.load_concept_atlas_v2_safetensors(str(_NH_ATLAS_ST))
        idx = concept_atlas_mod.AutoTermIndex.build_from_capsules([e.capsule for e in atlas.entries])

        m_plain, c_plain = idx.lookup_query_candidates("今天眼睛有点酸，画个圆圈看看有没有反响，死后谁还管这些。")
        self.assertEqual(m_plain, [])
        self.assertEqual(c_plain, [])

    def test_stage2_b1_stronger_overview_survives_weaker_detail_and_keeps_detail(self) -> None:
        basis = _make_orth_basis(24, seed=52)
        absorber = concept_atlas_mod.DynamicCapsuleAbsorber(
            concept_atlas_mod.DynamicAbsorptionPolicy(max_active_capsules=3, max_total_capsule_tokens=240)
        )
        c_ov = AtomicCapsuleSpec("s2_unique_flower_arc", "独一无二的花", "小王子照顾玫瑰并清扫火山后离开星球。", granularity="overview")
        c_ch = AtomicCapsuleSpec("s2_b612_volcanoes", "B612火山", "星球上有两座活火山和一座死火山。", granularity="detail")
        c_sib_ov = AtomicCapsuleSpec("s1_pilot_narrator", "飞行员叙述总览", "飞行员讲述了火山和相遇的往事。", granularity="overview")
        c_noise = AtomicCapsuleSpec("s1_red_faced_gentleman", "红脸先生", "那位只爱算账的红脸先生从不闻花香。", granularity="detail")

        cands = [
            concept_atlas_mod.ScoredCapsuleCandidate(
                c_ov, 0.6030, basis[0], 60, "overview", ("s2_b612_volcanoes", "s1_pilot_narrator"),
                frozenset({"玫瑰", "离开", "星球"}), frozenset({"独一无二的花"}),
            ),
            concept_atlas_mod.ScoredCapsuleCandidate(
                c_ch, 0.5763, basis[1], 55, "detail", (),
                frozenset({"火山", "活火", "死火"}), frozenset({"B612火山", "火山"}),
            ),
            concept_atlas_mod.ScoredCapsuleCandidate(
                c_sib_ov, 0.5800, basis[2], 60, "overview", (),
                frozenset({"火山", "叙述"}), frozenset({"飞行员", "火山"}),
            ),
            concept_atlas_mod.ScoredCapsuleCandidate(
                c_noise, 0.5498, basis[3], 55, "detail", (),
                frozenset({"红脸", "先生", "算账"}), frozenset({"红脸先生"}),
            ),
        ]
        sel = absorber.select(
            cands,
            user_text="小王子离开自己的星球前，对那朵骄傲的玫瑰和星球上的火山做了什么？",
            low_df_terms=frozenset({"火山", "红脸先生"}),
        )
        # Stronger overview MUST survive weaker detail (diff 0.0267 > 0.015), detail stays available,
        # and unrelated noise card (0.5498 < 0.6030 - 0.05) is filtered out!
        self.assertEqual(sel["selected_ids"][0], "s2_unique_flower_arc")
        self.assertIn("s2_b612_volcanoes", sel["selected_ids"])
        self.assertNotIn("s2_unique_flower_arc", sel["suppressed_overview_ids"])
        self.assertNotIn("s1_red_faced_gentleman", sel["selected_ids"])

    def test_stage3b_b3_same_rare_term_sibling_detail_recall(self) -> None:
        basis = _make_orth_basis(24, seed=53)
        absorber = concept_atlas_mod.DynamicCapsuleAbsorber(
            concept_atlas_mod.DynamicAbsorptionPolicy(max_active_capsules=3, max_total_capsule_tokens=240)
        )
        c_top = AtomicCapsuleSpec("s4_sheep_muzzle", "小羊嘴套", "飞行员给小羊画了一个羊嘴套。", source_pack="world_base")
        c_sib = AtomicCapsuleSpec("s4_forgotten_muzzle_strap", "羊嘴套皮带", "画羊嘴套时忘了画皮带。", source_pack="world_base")
        c_too_low = AtomicCapsuleSpec("s4_muzzle_weak", "弱相关嘴套", "关于羊嘴套的零散记录。", source_pack="world_base")
        c_comm = AtomicCapsuleSpec("comm_muzzle", "社区羊嘴套", "社区补录羊嘴套。", source_pack="community_addon")
        c_noise = AtomicCapsuleSpec("s3_fox_secret", "狐狸秘密", "狐狸说了另一个秘密。", source_pack="world_base")

        # s4_forgotten_muzzle_strap: 0.5865 / 0.6699 = 0.8755 (>= 0.82, < 0.90) -> RETAINED!
        # s4_muzzle_weak: 0.4700 / 0.6699 = 0.7016 (< 0.82) -> DROPPED!
        # comm_muzzle: community_addon at 0.875 -> stays on strict 0.90 rule -> DROPPED!
        # s3_fox_secret: no shared rare term at 0.59 (< 0.6699 - 0.05) -> DROPPED!
        cands = [
            concept_atlas_mod.ScoredCapsuleCandidate(
                c_top, 0.6699, basis[0], 60, "detail", (),
                frozenset({"小羊", "嘴套"}), frozenset({"羊嘴套", "嘴套"}),
            ),
            concept_atlas_mod.ScoredCapsuleCandidate(
                c_sib, 0.5865, basis[1], 60, "detail", (),
                frozenset({"皮带", "嘴套"}), frozenset({"羊嘴套", "嘴套"}),
            ),
            concept_atlas_mod.ScoredCapsuleCandidate(
                c_too_low, 0.4700, basis[2], 60, "detail", (),
                frozenset({"零散", "嘴套"}), frozenset({"羊嘴套", "嘴套"}),
            ),
            concept_atlas_mod.ScoredCapsuleCandidate(
                c_comm, 0.5865, basis[3], 60, "detail", (),
                frozenset({"社区", "嘴套"}), frozenset({"羊嘴套", "嘴套"}),
            ),
            concept_atlas_mod.ScoredCapsuleCandidate(
                c_noise, 0.5900, basis[4], 60, "detail", (),
                frozenset({"狐狸", "秘密"}), frozenset({"狐狸"}),
            ),
        ]
        sel = absorber.select(
            cands,
            user_text="最后飞行员想起给小王子画的羊嘴套时，为什么心里一直放不下？",
            low_df_terms=frozenset({"羊嘴套", "嘴套", "狐狸"}),
        )
        self.assertEqual(sel["selected_ids"], ["s4_sheep_muzzle", "s4_forgotten_muzzle_strap"])


class TestBackendCoactStateAndRedlines051_052(unittest.TestCase):
    def test_snapshot_cohab_telemetry_and_reset_turn_backoff(self) -> None:
        ev_hook = early_voice_mod.EarlyVoiceProjectorHook(_make_ev_bank(layers=(6,)))
        s2_hook = slot2_mod.Slot2CognitionHook(_make_slot2_bank(layers=(15,)))

        for mod, state_cls in (
            (torch_backend_mod, torch_backend_mod._TorchHookState),
            (mlx_backend_mod, mlx_backend_mod._MLXHookState),
        ):
            backend = mod.TorchBackend() if mod is torch_backend_mod else mod.MLXBackend()
            st = state_cls(
                style_type="none",
                style_coeff=1.0,
                capsule_active=True,
                early_voice_hook=ev_hook,
                slot2_hook=s2_hook,
                slot4_coact_slot2_scale=0.55,
                slot4_coact_early_voice_scale=0.60,
            )
            backend._active_state = st
            backend.reset_turn(isolation=None, token_ids=None)
            self.assertTrue(st.slot4_coact_applied)
            self.assertAlmostEqual(ev_hook.summarize_turn_audit()["coeff_scale"], 0.60)
            self.assertAlmostEqual(s2_hook.summarize_turn_audit()["turn_coact_scale"], 0.55)
            snap = mod._snapshot_cohab_telemetry(st)
            self.assertTrue(snap["slot4_coact_applied"])
            self.assertAlmostEqual(snap["slot4_coact_slot2_scale"], 0.55)
            self.assertAlmostEqual(snap["slot4_coact_early_voice_scale"], 0.60)

            # When capsule_active=False -> exact 1.0 (zero backoff)
            st.capsule_active = False
            backend.reset_turn(isolation=None, token_ids=None)
            self.assertFalse(st.slot4_coact_applied)
            self.assertAlmostEqual(ev_hook.summarize_turn_audit()["coeff_scale"], 1.0)
            self.assertAlmostEqual(s2_hook.summarize_turn_audit()["turn_coact_scale"], 1.0)

    def test_no_forbidden_imports_or_redline_violations(self) -> None:
        draft_paths = [
            "pipeline/runtime/early_voice_task_051_052.py",
            "pipeline/runtime/book_activator_task_051_052.py",
            "pipeline/runtime/slot2_cognition_task_051_052.py",
            "pipeline/runtime/bundle_io_task_051_052.py",
            "pipeline/runtime/player_task_051_052.py",
            "pipeline/backends/mlx_backend_task_051_052.py",
            "pipeline/backends/torch_backend_task_051_052.py",
            "pipeline/runtime/concept_atlas_v2_task_051_052.py",
            "play_task_051_052.py",
        ]
        for rel in draft_paths:
            p = Path(_REPO_ROOT) / rel
            if not p.is_file():
                continue
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn("from invoker", txt, msg=f"Forbidden import in {rel}")
            self.assertNotIn("import invoker", txt, msg=f"Forbidden import in {rel}")
            self.assertNotIn("from orrery", txt, msg=f"Forbidden import in {rel}")
            self.assertNotIn("import orrery", txt, msg=f"Forbidden import in {rel}")
            self.assertNotIn("fade_capsule=True", txt, msg=f"Forbidden fade_capsule=True in {rel}")


if __name__ == "__main__":
    unittest.main()
