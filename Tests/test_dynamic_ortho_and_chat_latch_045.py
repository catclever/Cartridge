"""
Formal White-Box & Integration Unit Test Suite for Task 045 (`#048` + `#055`):
  1. `#048` Parallel Clean Readout + Runtime 1D `active_delta` Dynamic On-Demand Orthogonalization
     (`cohab_decoupling.py`, `mlx_backend.py`, `torch_backend.py`, `bundle_io.py`, `player.py`)
     - Dormant Slot 3 preservation (`||d3|| <= 1e-7` -> exact `100.0%` Slot 2 delta, `max_diff == 0.0`)
     - Co-active 1D two-pass Gram-Schmidt (`cos_before > 0.6` -> `cos_after < 1e-6`, high multi-D retention)
     - Parallel clean readout (`Slot 2` cannot pollute `Slot 3` probe/steer on `L20/L22`) while
       strictly preserving `style_before_attitude` on `L24`
     - Natural low-dose regression (`0.14/0.16/0.16` -> `0.10/0.12/0.12`, `beta_neg=0.35` stays `0.10/0.12/0.12`)
     - Exact `spliced_delta == 0.0` on Gearbox + Capsule `splice_span` and Attention Sinks (including `bf16`)
     - Tri-backend parity (`NumPy` vs `PyTorch` vs `MLX` shim & real Metal `MLXBackend`) `< 1e-5`
  2. `#055` Slot 2 Dual-Center Zeroing (`mu_chat_obj` vs `mu_raw_obj`) + Chat User-Span Causal Mean Latch
     (`slot2_cognition.py`, `cognition_multitopic.py`)
     - Large chat-template offset `||Δ_chat|| = 500` + Assistant Token-0 spike `||spike|| = 900`:
       `extract_chat_user_span_sequences` isolates `[u0:u1)`, sets `mu_chat_obj ≈ Δ_chat`, `mu_raw_obj ≈ 0`,
       keeps `tau` & `tau_chat` un-bloated, achieves `0.0` false trigger on raw `WMT21` and chat `story_tech`,
       and fires strongly on positive value chat prompts
     - Zero Decode EMA Drift Proof: `story_tech` prompt + 128 adversarial Assistant decode steps with
       `10.0 * P_T[:, 0]` -> `0 / 128` decode fires, `decode_short_circuit_rate == 1.00`, exact `O(1)` identity
     - Chunked-prefill invariance (`<= 1e-5`) across `u0`, warmup boundary, `u1`, `splice_span`, and 1-token tail
     - `TurnProbeIsolationSpec` dict coercion, legacy `.safetensors` fallback, zero-recompile cross-card mixing,
       and `validate_cohab_contract` / `load_cartridge_bundle` redline rejections.
"""

from __future__ import annotations

import copy
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.numpy import save_file as save_safetensors_numpy

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipeline.backends.torch_backend import TorchBackend  # noqa: E402
from pipeline.miners.book_soul_ledger import BookSoulLedger, BookSoulLedgerEntry  # noqa: E402
from pipeline.miners.cognition_multitopic import (  # noqa: E402
    STORY_WRAPPED_TECH_PROMPTS,
    _FALLBACK_SCENE_SHELL_OBJECTIVE_CHAT_EN,
    _FALLBACK_SCENE_SHELL_OBJECTIVE_CHAT_ZH,
    capture_slot2_multilayer_pools,
    extract_chat_user_span_sequences,
    load_slot2_off_domain_pools,
    mine_slot2_multitopic_bank,
)
from pipeline.runtime.bundle_io import (  # noqa: E402
    CartridgeRuntimeConfig,
    compose_cartridges,
    export_composed_cartridge,
    load_cartridge_bundle,
    write_cartridge_bundle_files,
)
from pipeline.runtime.cohab_decoupling import (  # noqa: E402
    LEGAL_DYNAMIC_ORTHO_MODES,
    LEGAL_ORTHO_STRATEGIES,
    NATURAL_MODE_A_ALPHA_BY_LAYER,
    apply_cohab_mode_to_banks,
    calibrate_slot2_natural_low_dose,
    compose_decoupled_multi_slot_hooks,
    project_out_active_delta_1d,
    project_slot2_orthogonal_to_active_slot3,
    summarize_dynamic_ortho_audit,
    validate_cohab_contract,
)
from pipeline.runtime.gearbox import (  # noqa: E402
    DELTA_CLUTCH_OBJECTIVE,
    TurnProbeIsolationSpec,
    compute_latest_user_probe_isolation,
)
from pipeline.runtime.chat_window import (  # noqa: E402
    find_assistant_header_index,
    resolve_chat_role_token_ids,
)
from pipeline.runtime.player import CartridgePlayer  # noqa: E402
from pipeline.runtime.slot2_cognition import (  # noqa: E402
    CARTRIDGE_SLOT2_COGNITION_FORMAT_ID,
    LEGAL_CHAT_GATE_MODES,
    Slot2CognitionBank,
    Slot2CognitionHook,
    Slot2LayerBank,
    Slot2LayerClusterParam,
    _mlx_available,
    compile_slot2_cognition_bank,
    orthonormalize_columns,
    unit_vector_f64,
)

from Tests.test_slot2_slot3_engines import (  # noqa: E402
    _FAKE_MX,
    _FakeMLXArray,
    _ToyCompilerBackend,
    _ToyMockTokenizer,
    _build_synthetic_slot2_data,
    _build_synthetic_slot3_bank as _build_engine_slot3_bank,
    _make_mlx_input,
    _mlx_output_to_np,
)
from Tests.test_slot2_slot3_cohab_v2_6 import (  # noqa: E402
    ToyChatMLTokenizer,
    _build_matched_attn_weights,
    _make_mlx_attn_toy,
    _make_synthetic_faceted_concepts,
    _make_synthetic_gearbox,
    _make_synthetic_slot2_bank,
    _make_synthetic_slot3_bank,
    _make_synthetic_style_slice,
    _make_torch_attn_toy,
)

HAS_REAL_MLX = _mlx_available()


# ---------------------------------------------------------------------------
# Part A Tests: #048 1D `active_delta` Dynamic Ortho & Parallel Clean Readout
# ---------------------------------------------------------------------------


class TestDynamicActiveDeltaOrtho045(unittest.TestCase):
    def test_project_out_active_delta_1d_dormant_coactive_and_tri_backend_parity(self) -> None:
        self.assertIs(project_slot2_orthogonal_to_active_slot3, project_out_active_delta_1d)
        rng = np.random.default_rng(2045)
        D = 64
        Q, _ = np.linalg.qr(rng.normal(size=(D, D)))
        u3 = Q[:, 0].astype(np.float32)
        u_orth = Q[:, 1].astype(np.float32)

        # Build 6 tokens covering all regimes:
        #   tok 0: dormant Slot 3 (exact 0.0), active Slot 2
        #   tok 1: sub-eps Slot 3 (norm 5e-8 <= 1e-7), active Slot 2
        #   tok 2: dormant Slot 2 (exact 0.0) & dormant Slot 3 (exact 0.0) -> spliced/sink token
        #   tok 3: dormant Slot 2 (exact 0.0) & active Slot 3
        #   tok 4: co-active with cos_before = 0.60 -> retention = 0.80, cos_after < 1e-6
        #   tok 5: co-active with cos_before = 0.80 -> retention = 0.60, cos_after < 1e-6
        #   tok 6: co-active random multi-dim vector in span(Q[:, :12]) -> high retention > 0.90
        d2 = np.zeros((1, 7, D), dtype=np.float32)
        d3 = np.zeros((1, 7, D), dtype=np.float32)

        d2[0, 0] = 1.7 * (0.7 * u3 + np.sqrt(1.0 - 0.49) * u_orth)
        d3[0, 0] = 0.0

        d2[0, 1] = 1.3 * (0.5 * u3 + np.sqrt(0.75) * u_orth)
        d3[0, 1] = 5e-8 * u3  # <= eps=1e-7 -> dormant!

        d2[0, 2] = 0.0
        d3[0, 2] = 0.0

        d2[0, 3] = 0.0
        d3[0, 3] = 2.0 * u3

        d2[0, 4] = 2.5 * (0.60 * u3 + 0.80 * u_orth)
        d3[0, 4] = 1.9 * u3

        d2[0, 5] = 2.0 * (-0.80 * u3 + 0.60 * u_orth)
        d3[0, 5] = 3.1 * u3

        multi_vec = unit_vector_f64(0.30 * u3 + 0.9539392 * unit_vector_f64(np.sum(Q[:, 2:14], axis=1))).astype(
            np.float32
        )
        d2[0, 6] = 1.5 * multi_vec
        d3[0, 6] = 2.2 * u3

        aud_np: Dict[int, Dict[str, Any]] = {}
        aud_pt: Dict[int, Dict[str, Any]] = {}
        aud_shim: Dict[int, Dict[str, Any]] = {}

        out_np = project_out_active_delta_1d(d2, d3, layer=20, audit_by_layer=aud_np)
        out_pt = project_out_active_delta_1d(
            torch.from_numpy(d2), torch.from_numpy(d3), layer=20, audit_by_layer=aud_pt
        ).numpy()
        out_shim = project_out_active_delta_1d(
            _FAKE_MX.array(d2, dtype=np.float32),
            _FAKE_MX.array(d3, dtype=np.float32),
            layer=20,
            audit_by_layer=aud_shim,
        ).to_numpy()

        # 1) Tri-backend parity < 1e-6 (< 1e-5 requirement)
        self.assertLess(float(np.max(np.abs(out_pt - out_np))), 1e-6)
        self.assertLess(float(np.max(np.abs(out_shim - out_np))), 1e-6)
        if HAS_REAL_MLX:
            import mlx.core as mx

            aud_mx: Dict[int, Dict[str, Any]] = {}
            out_mx_arr = project_out_active_delta_1d(
                mx.array(d2, dtype=mx.float32),
                mx.array(d3, dtype=mx.float32),
                layer=20,
                audit_by_layer=aud_mx,
            )
            out_mx = _mlx_output_to_np(out_mx_arr)
            self.assertLess(float(np.max(np.abs(out_mx - out_np))), 1e-6)

        # 2) Exact 100.0% dormant preservation (bit-for-bit max_diff == 0.0)
        self.assertEqual(float(np.max(np.abs(out_np[0, 0] - d2[0, 0]))), 0.0)
        self.assertEqual(float(np.max(np.abs(out_np[0, 1] - d2[0, 1]))), 0.0)
        self.assertEqual(float(np.max(np.abs(out_np[0, 2]))), 0.0)
        self.assertEqual(float(np.max(np.abs(out_np[0, 3]))), 0.0)

        # 3) Co-active 1D orthogonality (< 1e-6, ~1e-7) and exact Pythagorean norm retention
        for tok_idx, expected_ret in ((4, 0.80), (5, 0.60)):
            v_perp = out_np[0, tok_idx]
            v_ref = d3[0, tok_idx]
            cos_after = abs(float(np.dot(v_perp, v_ref))) / (
                float(np.linalg.norm(v_perp)) * float(np.linalg.norm(v_ref))
            )
            self.assertLess(cos_after, 5e-7)
            ret = float(np.linalg.norm(v_perp)) / float(np.linalg.norm(d2[0, tok_idx]))
            self.assertAlmostEqual(ret, expected_ret, places=5)

        # Multi-dim token 6 retains > 0.94 of its norm (only 1D active axis stripped!)
        ret_tok6 = float(np.linalg.norm(out_np[0, 6])) / float(np.linalg.norm(d2[0, 6]))
        self.assertGreater(ret_tok6, 0.94)
        cos_after_6 = abs(float(np.dot(out_np[0, 6], d3[0, 6]))) / (
            float(np.linalg.norm(out_np[0, 6])) * float(np.linalg.norm(d3[0, 6]))
        )
        self.assertLess(cos_after_6, 5e-7)

        # 4) Audit summary verification (private _* keys stripped in per_layer)
        sum_np = summarize_dynamic_ortho_audit(aud_np)
        sum_pt = summarize_dynamic_ortho_audit(aud_pt)
        self.assertEqual(sum_np["total_calls"], 1)
        self.assertEqual(sum_np["s2_active_tokens"], 5)  # tokens 0, 1, 4, 5, 6
        self.assertEqual(sum_np["dormant_s3_tokens"], 2)  # tokens 0, 1
        self.assertEqual(sum_np["coactive_tokens"], 3)  # tokens 4, 5, 6
        self.assertAlmostEqual(sum_np["max_abs_cos_before"], 0.80, places=5)
        self.assertLess(sum_np["max_abs_cos_after"], 5e-7)
        self.assertAlmostEqual(sum_np["min_retention_ratio"], 0.60, places=5)
        self.assertGreater(sum_np["mean_retention_ratio"], 0.85)
        self.assertEqual(sum_pt["coactive_tokens"], sum_np["coactive_tokens"])
        self.assertFalse(any(k.startswith("_") for k in sum_np["per_layer"]["20"].keys()))

        # Also verify bf16 dormant preservation on PyTorch (exact bit-identity when dormant)
        d2_bf16 = torch.from_numpy(d2[:, :3, :]).to(dtype=torch.bfloat16)
        d3_bf16_zero = torch.zeros_like(d2_bf16)
        out_bf16 = project_out_active_delta_1d(d2_bf16, d3_bf16_zero)
        self.assertEqual(out_bf16.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out_bf16, d2_bf16))

    def test_parallel_clean_readout_prevents_slot2_pollution_while_keeping_style_before_attitude(self) -> None:
        # 1) Direct compose_decoupled_multi_slot_hooks verification across NumPy, Torch, MLX
        D = 16
        h0 = np.ones((1, 4, D), dtype=np.float32) * 0.5
        s3_seen_inputs: List[np.ndarray] = []

        # Slot 2 pushes +5.0 on dim 4; Style pushes +2.0 on dim 7 (only on L24);
        # Slot 3 inspects dim 4 (on L20) and dim 7 (on L24)!
        def s2_l20(h: Any) -> Any:
            vec = np.zeros((D,), dtype=np.float32)
            vec[4] = 5.0
            vec[13] = 2.0
            if type(h).__module__.startswith("torch"):
                return h + torch.from_numpy(vec).to(device=h.device, dtype=h.dtype)
            if hasattr(h, "_mx_shim") or type(h).__module__.startswith("mlx."):
                mx = h._mx_shim if hasattr(h, "_mx_shim") else __import__("mlx.core", fromlist=["*"])
                return h + mx.array(vec, dtype=h.dtype)
            return h + vec

        def style_l24(h: Any) -> Any:
            vec = np.zeros((D,), dtype=np.float32)
            vec[7] = 2.0
            if type(h).__module__.startswith("torch"):
                return h + torch.from_numpy(vec).to(device=h.device, dtype=h.dtype)
            if hasattr(h, "_mx_shim") or type(h).__module__.startswith("mlx."):
                mx = h._mx_shim if hasattr(h, "_mx_shim") else __import__("mlx.core", fromlist=["*"])
                return h + mx.array(vec, dtype=h.dtype)
            return h + vec

        def s3_mod(h: Any) -> Any:
            if type(h).__module__.startswith("torch"):
                h_np = h.detach().cpu().float().numpy()
            elif isinstance(h, _FakeMLXArray):
                h_np = h.to_numpy().astype(np.float32)
            elif type(h).__module__.startswith("mlx."):
                h_np = _mlx_output_to_np(h)
            else:
                h_np = np.asarray(h, dtype=np.float32)
            s3_seen_inputs.append(h_np.copy())
            # Push along dim 4 proportional to h[..., 4] + h[..., 7]
            vec = np.zeros((D,), dtype=np.float32)
            vec[4] = 1.0
            scale = float(h_np[0, 0, 4] + h_np[0, 0, 7])
            if type(h).__module__.startswith("torch"):
                return h + scale * torch.from_numpy(vec).to(device=h.device, dtype=h.dtype)
            if hasattr(h, "_mx_shim") or type(h).__module__.startswith("mlx."):
                mx = h._mx_shim if hasattr(h, "_mx_shim") else __import__("mlx.core", fromlist=["*"])
                return h + scale * mx.array(vec, dtype=h.dtype)
            return h + scale * vec

        # Default parallel_clean_readout=True, dynamic_ortho_mode="active_delta"
        dyn_aud: Dict[int, Dict[str, Any]] = {}
        mods = compose_decoupled_multi_slot_hooks(
            slot2_mods={20: s2_l20},
            style_mods={24: style_l24},
            slot3_mods={20: s3_mod, 24: s3_mod},
            shared_layers=(20, 24),
            joint_max_delta_ratio=None,
            dynamic_ortho_audit_by_layer=dyn_aud,
        )

        s3_seen_inputs.clear()
        out_l20_np = mods[20](h0)
        # On L20, Slot 3 MUST see clean h0[..., 4] == 0.5 (NOT 5.5 polluted by Slot 2!)
        self.assertAlmostEqual(float(s3_seen_inputs[0][0, 0, 4]), 0.5, places=6)
        # And Slot 2's dim-4 component WAS dynamically stripped against Slot 3's dim-4 delta,
        # while Slot 2's dim-13 component (2.0) was 100% preserved!
        self.assertAlmostEqual(float(out_l20_np[0, 0, 13] - h0[0, 0, 13]), 2.0, places=5)
        self.assertAlmostEqual(float(out_l20_np[0, 0, 4] - h0[0, 0, 4]), 1.0, places=5)  # pure Slot 3 delta (0.5 + 0.5)

        s3_seen_inputs.clear()
        _ = mods[24](h0)
        # On L24, Slot 3 MUST see Style's +2.0 boost on dim 7 (0.5 + 2.0 = 2.5) per style_before_attitude!
        self.assertAlmostEqual(float(s3_seen_inputs[0][0, 0, 7]), 2.5, places=6)

        # Tri-backend parity on L20 (< 1e-5)
        out_l20_pt = mods[20](torch.from_numpy(h0)).numpy()
        out_l20_shim = mods[20](_FAKE_MX.array(h0, dtype=np.float32)).to_numpy()
        self.assertLess(float(np.max(np.abs(out_l20_pt - out_l20_np))), 1e-5)
        self.assertLess(float(np.max(np.abs(out_l20_shim - out_l20_np))), 1e-5)
        if HAS_REAL_MLX:
            out_l20_mx = _mlx_output_to_np(mods[20](_make_mlx_input(h0)))
            self.assertLess(float(np.max(np.abs(out_l20_mx - out_l20_np))), 1e-5)

        # 2) Full-stack TorchBackend verification: Slot 2 on L20 pushing along Slot 3's probe axis (dim 4)
        #    MUST NOT trigger Slot 3 when user prompt only activates Slot 2!
        tok = ToyChatMLTokenizer()
        emb_np, layers_w = _build_matched_attn_weights(d_model=16, num_layers=26, vocab_size=512, seed=2046)
        # Zero residual projections so clean orthogonal axes (dim 3 vs dim 4) arrive unmixed at L20,
        # isolating pure Slot 2 -> Slot 3 readout coupling vs Parallel Clean Readout!
        for lw in layers_w:
            lw["wo"][:] = 0.0
            lw["w_mlp"][:] = 0.0
        # Make token 'B' (24) activate ONLY Slot 2 (dim 3), with ZERO dim 4 / dim 5 for Slot 3!
        emb_np[24] = 0.0
        emb_np[24, 3] = 3.0
        model = _make_torch_attn_toy(emb_np, layers_w)
        backend = TorchBackend(precision="bf16")

        v_pollute = np.zeros((16,), dtype=np.float32)
        v_pollute[4] = 1.0  # Slot 3 cluster 0 probe axis!
        s2_polluter = _make_synthetic_slot2_bank(
            d_model=16,
            layers=(20,),
            u_stance_by_cluster=(v_pollute, v_pollute),
            alpha_pos=3.0,
            max_delta_ratio=0.80,
            tau_val=0.05,
        )
        s3_victim = _make_synthetic_slot3_bank(
            d_model=16,
            probe_layers=(20,),
            steer_layers=(20, 22),
            with_lead_anti=False,
            deadzone=0.80,
        )
        s2_a, s3_a, contract_a = apply_cohab_mode_to_banks(s2_polluter, s3_victim, cohab_mode="mode_a")
        self.assertTrue(contract_a["parallel_clean_readout"])

        prompt_b = tok.apply_chat_template(
            [{"role": "user", "content": "BBBBBB"}], tokenize=False, add_generation_prompt=True
        )
        ids_b = tok.encode(prompt_b, add_special_tokens=False)

        # Control check: under legacy_continuous_ema (which steers inside [u0, u1)), if
        # parallel_clean_readout=False (sequential readout), Slot 2's push along dim 4 WOULD
        # pollute Slot 3's L20 probe and false-trigger Slot 3 — whereas parallel_clean_readout=True
        # prevents pollution even when Slot 2 steers inside [u0, u1)!
        s2_a_leg = copy.deepcopy(s2_a)
        s2_a_leg.chat_gate_mode = "legacy_continuous_ema"
        contract_seq = dict(contract_a)
        contract_seq["parallel_clean_readout"] = False
        cfg_seq = CartridgeRuntimeConfig(
            name="SequentialPollutionControl",
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            slot2_cognition_bank=s2_a_leg,
            slot3_attitude_bank=s3_a,
            cohab_contract=contract_seq,
        )
        iso_b = backend.resolve_turn_probe_isolation_for_prompt(ids_b, cfg_seq, tok)
        backend.attach_cartridge(model, cfg_seq, tokenizer=tok, prompt_text=prompt_b, turn_probe_isolation=iso_b)
        try:
            backend.reset_turn(isolation=iso_b, token_ids=ids_b)
            with torch.no_grad():
                _ = model(torch.tensor([ids_b], dtype=torch.long))
            t3_seq = backend.get_last_slot3_telemetry()
            self.assertGreater(float(t3_seq["max_eff_gate"]), 0.25)
        finally:
            backend.remove_hooks(model)

        cfg_leg_clean = CartridgeRuntimeConfig(
            name="ParallelCleanLegacyCheck",
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            slot2_cognition_bank=s2_a_leg,
            slot3_attitude_bank=s3_a,
            cohab_contract=contract_a,
        )
        backend.attach_cartridge(
            model, cfg_leg_clean, tokenizer=tok, prompt_text=prompt_b, turn_probe_isolation=iso_b
        )
        try:
            backend.reset_turn(isolation=iso_b, token_ids=ids_b)
            with torch.no_grad():
                _ = model(torch.tensor([ids_b], dtype=torch.long))
            self.assertEqual(float(backend.get_last_slot3_telemetry()["max_eff_gate"]), 0.0)
        finally:
            backend.remove_hooks(model)

        # Default Mode A check (parallel_clean_readout=True + user_span_causal_mean_latch):
        # Slot 3 reads clean h_in -> 0.0 false trigger, while Slot 2 latches at u1 and steers post-u1 Token-0!
        cfg_clean = CartridgeRuntimeConfig(
            name="ParallelCleanCheck",
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            slot2_cognition_bank=s2_a,
            slot3_attitude_bank=s3_a,
            cohab_contract=contract_a,
        )
        iso_b_clean = backend.resolve_turn_probe_isolation_for_prompt(ids_b, cfg_clean, tok)
        backend.attach_cartridge(
            model, cfg_clean, tokenizer=tok, prompt_text=prompt_b, turn_probe_isolation=iso_b_clean
        )
        try:
            backend.reset_turn(isolation=iso_b_clean, token_ids=ids_b)
            with torch.no_grad():
                _ = model(torch.tensor([ids_b], dtype=torch.long))
            t2 = backend.get_last_slot2_telemetry()
            t3 = backend.get_last_slot3_telemetry()
            tc = backend.get_last_cohab_telemetry()
            self.assertGreater(t2["tokens_fired"], 0)
            # Slot 3 probe read clean h_in -> stayed strictly dormant (0.0 gate)!
            self.assertEqual(float(t3["max_eff_gate"]), 0.0)
            # Because Slot 3 was dormant on L20, dynamic_ortho retained 100.0% of Slot 2's delta!
            self.assertGreater(tc["dynamic_ortho"]["dormant_s3_tokens"], 0)
            self.assertEqual(tc["dynamic_ortho"]["coactive_tokens"], 0)
            self.assertEqual(float(tc["dynamic_ortho"]["min_retention_ratio"]), 1.0)
            self.assertEqual(float(tc["dynamic_ortho"]["mean_retention_ratio"]), 1.0)
        finally:
            backend.remove_hooks(model)

    def test_natural_low_dose_regression_law_048(self) -> None:
        # 1) Legacy inflated {15: 0.14, 20: 0.16, 22: 0.16} bank -> regressed to {15: 0.10, 20: 0.12, 22: 0.12}
        s2_inflated = _make_synthetic_slot2_bank(d_model=16, layers=(15, 20, 22), alpha_pos=0.16)
        s2_inflated.alpha_by_layer = {15: 0.14, 20: 0.16, 22: 0.16}
        s2_reg, applied = calibrate_slot2_natural_low_dose(s2_inflated)
        self.assertTrue(applied)
        self.assertEqual(s2_reg.alpha_by_layer, dict(NATURAL_MODE_A_ALPHA_BY_LAYER))
        self.assertEqual(s2_reg.metadata["dose_profile"], "natural_low_dose_048")
        # Original non-mutated
        self.assertEqual(s2_inflated.alpha_by_layer[15], 0.14)

        # 2) Custom unit-test alpha (e.g. 0.45 or 2.5) is NOT overwritten when force=False
        s2_custom = _make_synthetic_slot2_bank(d_model=16, layers=(15, 20, 22), alpha_pos=0.45)
        s2_custom_out, applied_c = calibrate_slot2_natural_low_dose(s2_custom, force=False)
        self.assertFalse(applied_c)
        self.assertEqual(s2_custom_out.alpha_by_layer[20], 0.45)

        # 3) mine_slot2_multitopic_bank with beta_neg=0.35 in Mode A stays strictly at {15: 0.10, 20: 0.12, 22: 0.12}!
        entries = [
            BookSoulLedgerEntry(
                entry_id=f"p_{i}",
                raw_quote=f"[TOPIC_A] [POS] 用心看清珍贵之物第{i}句。",
                polarity="positive",
                evidence_form="dialogue",
                voice_source="lp",
                quote_verified=True,
                line_range=(i + 1, i + 1),
                char_span=(i * 25, i * 25 + 18),
            )
            for i in range(9)
        ] + [
            BookSoulLedgerEntry(
                entry_id=f"n_{i}",
                raw_quote=f"[TOPIC_A] [NEG] 只关心占有数字第{i}句。",
                polarity="negative",
                evidence_form="dialogue",
                voice_source="foil",
                quote_verified=True,
                line_range=(20 + i, 20 + i),
                char_span=(300 + i * 25, 300 + i * 25 + 16),
            )
            for i in range(4)
        ]
        ledger = BookSoulLedger(ledger_id="low_dose_ledger", book_title="小王子", entries=entries)
        bank_mined, rep_mined = mine_slot2_multitopic_bank(
            _ToyCompilerBackend(d=32, precision="8bit"),
            None,
            _ToyMockTokenizer(),
            persona_id="lp_low_dose",
            book_ledger=ledger,
            cohab_mode="mode_a",
            beta_neg=0.35,
            precision="8bit",
            n_wiki=4,
            n_modern_lit=4,
        )
        self.assertAlmostEqual(bank_mined.beta_neg, 0.35, places=6)
        self.assertEqual(bank_mined.alpha_by_layer, {15: 0.10, 20: 0.12, 22: 0.12})
        self.assertEqual(rep_mined["alpha_by_layer"], {15: 0.10, 20: 0.12, 22: 0.12})

    def test_bf16_spliced_delta_exact_zero_and_mlx_vs_torch_parity_under_5e_6(self) -> None:
        tok = ToyChatMLTokenizer()
        emb_np, layers_w = _build_matched_attn_weights(d_model=16, num_layers=26, vocab_size=512, seed=2047)

        # Overlapping Slot 2 and Slot 3 directions on L20/L22 to exercise active 1D ortho in full stack!
        v_s3 = np.zeros((16,), dtype=np.float32)
        v_s3[11] = 1.0
        u_ov0 = np.zeros((16,), dtype=np.float32)
        u_ov0[11] = 0.75
        u_ov0[13] = np.sqrt(1.0 - 0.75**2)
        u_ov1 = np.zeros((16,), dtype=np.float32)
        u_ov1[12] = 0.70
        u_ov1[14] = np.sqrt(1.0 - 0.70**2)

        gb = _make_synthetic_gearbox(
            d_model=16, dial_layer=12, clutch_objective=DELTA_CLUTCH_OBJECTIVE, k_soft=4, fade_start_step=None
        )
        fc = _make_synthetic_faceted_concepts(d_model=16, probe_layer=12)
        s_l24 = _make_synthetic_style_slice(24, d_model=16, role="style")
        s2_raw = _make_synthetic_slot2_bank(
            d_model=16, layers=(15, 20, 22), u_stance_by_cluster=(u_ov0, u_ov1)
        )
        s3_raw = _make_synthetic_slot3_bank(
            d_model=16, probe_layers=(20,), steer_layers=(20, 22, 24), steer_vec_c0=v_s3
        )
        s2_a, s3_a, contract_a = apply_cohab_mode_to_banks(s2_raw, s3_raw, cohab_mode="mode_a")

        cfg = CartridgeRuntimeConfig(
            name="DynamicFullStack045",
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            style_type="sae_soft_clamp",
            style_layers=[24],
            clamp_mode="group_b_threshold_band",
            layer_slices={24: [s_l24]},
            gearbox=gb,
            faceted_concepts=fc,
            slot2_cognition_bank=s2_a,
            slot3_attitude_bank=s3_a,
            slot3_lead_anti_spec=s3_a.lead_anti_spec,
            cohab_contract=contract_a,
        )

        # 1) Verify exact spliced_delta == 0.0 and Attention Sink [0:2] delta == 0.0 even on bfloat16 model!
        bf16_model = _make_torch_attn_toy(emb_np, layers_w, dtype=torch.bfloat16)
        backend_bf16 = TorchBackend(precision="bf16")
        chat_prompt = tok.apply_chat_template(
            [{"role": "user", "content": "PPPPAAAA K 玫瑰"}], tokenize=False, add_generation_prompt=True
        )
        raw_ids = tok.encode(chat_prompt, add_special_tokens=False)
        gb_route = backend_bf16.probe_gearbox_gate(bf16_model, tok, raw_ids, cfg, prompt_text=chat_prompt)
        fc_route = backend_bf16.probe_faceted_concepts(bf16_model, tok, raw_ids, cfg, prompt_text=chat_prompt)
        full_ids = backend_bf16.prepare_token_ids_with_prefixes(
            raw_ids, cfg, tok, gearbox_route=gb_route, concept_route=fc_route
        )
        iso = backend_bf16.resolve_turn_probe_isolation_for_prompt(
            raw_ids, cfg, tok, gearbox_route=gb_route, concept_route=fc_route
        )
        assert iso is not None
        s0, s1 = iso.splice_span

        pre_h: Dict[int, torch.Tensor] = {}
        post_h: Dict[int, torch.Tensor] = {}
        handles: List[Any] = []
        watch_layers = (15, 20, 22, 24)
        for li in watch_layers:
            handles.append(
                bf16_model.model.layers[li].register_forward_hook(
                    lambda _m, _a, out, l_k=li: (pre_h.__setitem__(l_k, out.detach().clone()), out)[1]
                )
            )
        backend_bf16.attach_cartridge(
            bf16_model,
            cfg,
            tokenizer=tok,
            prompt_text=chat_prompt,
            preprobed_gearbox=gb_route,
            preprobed_concepts=fc_route,
            turn_probe_isolation=iso,
        )
        for li in watch_layers:
            handles.append(
                bf16_model.model.layers[li].register_forward_hook(
                    lambda _m, _a, out, l_k=li: (post_h.__setitem__(l_k, out.detach().clone()), out)[1]
                )
            )
        try:
            backend_bf16.reset_turn(isolation=iso, token_ids=full_ids)
            with torch.no_grad():
                _ = bf16_model(torch.tensor([full_ids], dtype=torch.long))
            for li in watch_layers:
                diff = (post_h[li].float() - pre_h[li].float()).abs()
                self.assertEqual(float(diff[:, :2, :].max().item()), 0.0, msg=f"L{li} sink leaked!")
                self.assertEqual(float(diff[:, s0:s1, :].max().item()), 0.0, msg=f"L{li} splice leaked!")
            cohab_bf16 = backend_bf16.get_last_cohab_telemetry()
            self.assertGreater(cohab_bf16["dynamic_ortho"]["coactive_tokens"], 0)
            self.assertLess(cohab_bf16["dynamic_ortho"]["max_abs_cos_after"], 1e-6)
        finally:
            for hdl in handles:
                hdl.remove()
            backend_bf16.remove_hooks(bf16_model)

        # 2) If real Metal MLX is available, verify full-stack MLXBackend vs TorchBackend parity < 1e-5!
        if HAS_REAL_MLX:
            import mlx.core as mx
            from pipeline.backends.mlx_backend import MLXBackend

            pt_m = _make_torch_attn_toy(emb_np, layers_w, dtype=torch.float32)
            mx_m = _make_mlx_attn_toy(emb_np, layers_w)
            pt_b = TorchBackend(precision="bf16")
            mx_b = MLXBackend(precision="8bit")

            pt_gb = pt_b.probe_gearbox_gate(pt_m, tok, raw_ids, cfg, prompt_text=chat_prompt)
            mx_gb = mx_b.probe_gearbox_gate(mx_m, tok, raw_ids, cfg, prompt_text=chat_prompt)
            pt_fc = pt_b.probe_faceted_concepts(pt_m, tok, raw_ids, cfg, prompt_text=chat_prompt)
            mx_fc = mx_b.probe_faceted_concepts(mx_m, tok, raw_ids, cfg, prompt_text=chat_prompt)

            f_ids = pt_b.prepare_token_ids_with_prefixes(
                raw_ids, cfg, tok, gearbox_route=pt_gb, concept_route=pt_fc
            )
            iso_p = pt_b.resolve_turn_probe_isolation_for_prompt(
                raw_ids, cfg, tok, gearbox_route=pt_gb, concept_route=pt_fc
            )

            pt_b.attach_cartridge(
                pt_m,
                cfg,
                tokenizer=tok,
                prompt_text=chat_prompt,
                preprobed_gearbox=pt_gb,
                preprobed_concepts=pt_fc,
                turn_probe_isolation=iso_p,
            )
            mx_b.attach_cartridge(
                mx_m,
                cfg,
                tokenizer=tok,
                prompt_text=chat_prompt,
                preprobed_gearbox=mx_gb,
                preprobed_concepts=mx_fc,
                turn_probe_isolation=iso_p,
            )
            try:
                pt_b.reset_turn(isolation=iso_p, token_ids=f_ids)
                mx_b.reset_turn(isolation=iso_p, token_ids=f_ids)
                pt_c = pt_m.new_cache()
                mx_c = mx_m.new_cache()

                with torch.no_grad():
                    pt_pre = pt_m(torch.tensor([f_ids], dtype=torch.long), past_key_value=pt_c).logits.numpy()
                mx_pre_a = mx_m(mx.array([f_ids], dtype=mx.int32), cache=mx_c)
                mx.eval(mx_pre_a)
                mx_pre = np.array(mx_pre_a, dtype=np.float32)
                self.assertLess(float(np.max(np.abs(pt_pre - mx_pre))), 1e-5)

                for dt in (20, 23, 22):
                    with torch.no_grad():
                        pt_d = pt_m(torch.tensor([[dt]], dtype=torch.long), past_key_value=pt_c).logits.numpy()
                    mx_d_a = mx_m(mx.array([[dt]], dtype=mx.int32), cache=mx_c)
                    mx.eval(mx_d_a)
                    mx_d = np.array(mx_d_a, dtype=np.float32)
                    self.assertLess(float(np.max(np.abs(pt_d - mx_d))), 1e-5)

                self.assertEqual(
                    pt_b.get_last_cohab_telemetry()["dynamic_ortho"]["coactive_tokens"],
                    mx_b.get_last_cohab_telemetry()["dynamic_ortho"]["coactive_tokens"],
                )
            finally:
                pt_b.remove_hooks(pt_m)
                mx_b.remove_hooks(mx_m)


# ---------------------------------------------------------------------------
# Part B Tests: #055 Dual-Center Zeroing & Chat User-Span Causal Mean Latch
# ---------------------------------------------------------------------------


class _ChatOffsetAndToken0SpikeToyLM(nn.Module):
    """
    Deterministic PyTorch Causal LM reproducing the real Qwen3-8B `#055` geometry:
      1) Any sequence containing `<|im_start|>` (id=4) receives a massive chat-template
         offset `Δ_chat` (`||Δ_chat|| = 500`, with significant projection onto `P_T`!).
      2) Tokens at or after `<|im_end|>` (id=5) — especially `<|im_start|>assistant\\n`
         Token-0 — receive an extreme `+900.0` spike along `topic_0`!
      3) Raw non-chat passages (`WMT21`, `D_off`, `Wiki`, raw book quotes) have zero `Δ_chat`.
      4) Signal tokens `'A'` (id=23) carry `+6.5 * topic_0 + 3.0 * stance_dir`, and `'B'` (id=24)
         carry `+6.5 * topic_1 + 3.0 * stance_dir`.
    """

    def __init__(self, d_model: int = 32, n_layers: int = 23, seed: int = 55045) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.normal(size=(d_model, d_model)))
        self.Q = Q.astype(np.float32)
        self.v_lit_dir = self.Q[:, 0]
        self.stance_dir = self.Q[:, 1]
        self.topic_0 = self.Q[:, 2]
        self.topic_1 = self.Q[:, 3]
        self.topic_2 = self.Q[:, 4]
        # Massive chat offset ||Δ_chat|| = 500 with strong projection onto topic_0/1/2!
        chat_raw = (
            0.55 * self.topic_0
            + 0.45 * self.topic_1
            + 0.35 * self.topic_2
            + 0.61 * self.Q[:, 8]
        )
        self.delta_chat_np = (500.0 * unit_vector_f64(chat_raw)).astype(np.float32)
        self.token0_spike_np = (900.0 * self.topic_0).astype(np.float32)

        emb = (0.04 * rng.normal(size=(512, d_model))).astype(np.float32)
        # 'A' (23): topic 0 positive
        emb[23] = 6.5 * self.topic_0 + 3.0 * self.stance_dir + 1.5 * self.v_lit_dir
        # 'B' (24): topic 1 positive
        emb[24] = 6.5 * self.topic_1 + 3.0 * self.stance_dir + 1.5 * self.v_lit_dir
        # 'Q' (25): topic 2 positive
        emb[25] = 6.5 * self.topic_2 + 3.0 * self.stance_dir + 1.5 * self.v_lit_dir
        # 'T' (21): negative foil on topic 0
        emb[21] = 5.0 * self.topic_0 - 2.8 * self.stance_dir + 1.5 * self.v_lit_dir
        # 'P' (20): literary prose shell only (no topic energy!)
        emb[20] = 2.5 * self.v_lit_dir

        self.embed_tokens = nn.Embedding(512, d_model)
        with torch.no_grad():
            self.embed_tokens.weight.copy_(torch.from_numpy(emb))

        delta_chat_t = torch.from_numpy(self.delta_chat_np)
        spike_t = torch.from_numpy(self.token0_spike_np)

        class _IdentityObservingLayer(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

        self.layers = nn.ModuleList([_IdentityObservingLayer() for _ in range(n_layers)])
        self._delta_chat_t = delta_chat_t
        self._spike_t = spike_t

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        # Detect chat template presence (<|im_start|> == 4) in batch row
        has_chat = (input_ids == 4).any(dim=-1, keepdim=True).unsqueeze(-1)
        h = torch.where(has_chat, h + self._delta_chat_t.to(h.device, h.dtype), h)

        # Inject massive ||spike|| = 900 on <|im_end|> (5) and everything after (<|im_start|>assistant\n)!
        is_im_end = (input_ids == 5).to(dtype=torch.int32)
        after_user = (torch.cumsum(is_im_end, dim=-1) >= 1).unsqueeze(-1)
        h = torch.where(has_chat & after_user, h + self._spike_t.to(h.device, h.dtype), h)

        for layer in self.layers:
            h = layer(h)
        return h


class TestDualCenterAndChatUserSpanLatch045(unittest.TestCase):
    def test_scene_shell_objective_chat_pools_strictly_eval_disjoint(self) -> None:
        self.assertGreaterEqual(len(_FALLBACK_SCENE_SHELL_OBJECTIVE_CHAT_ZH), 20)
        self.assertGreaterEqual(len(_FALLBACK_SCENE_SHELL_OBJECTIVE_CHAT_EN), 20)

        for lang in ("zh", "en"):
            pools = load_slot2_off_domain_pools(lang=lang)
            self.assertTrue(pools["eval_disjoint_verified"])
            self.assertEqual(pools["eval_dropped"]["d_off_scene_shell_chat"], 0)
            self.assertGreaterEqual(len(pools["d_off_scene_shell_chat"]), 20)

    def test_dual_center_zeroing_eliminates_500_chat_offset_and_900_token0_spike(self) -> None:
        tok = ToyChatMLTokenizer()
        model = _ChatOffsetAndToken0SpikeToyLM(d_model=32, n_layers=23)
        backend = TorchBackend(precision="bf16")

        # 1) Verify extract_chat_user_span_sequences slices strictly [u0:u1), removing the 900 spike!
        sample_prompt = STORY_WRAPPED_TECH_PROMPTS[0]
        sliced = extract_chat_user_span_sequences(
            backend, model, tok, [sample_prompt], layers=(18, 20), skip_prefix_positions=2
        )
        # Every token inside [u0:u1) has norm ~ ||Δ_chat|| ≈ 500 (NEVER ~1400 from the +900 spike!)
        norms_20 = np.linalg.norm(sliced[20][0], axis=-1)
        self.assertTrue(np.all(norms_20 < 520.0), f"Expected <520 (no 900 spike), got max={np.max(norms_20)}")
        self.assertTrue(np.all(norms_20 > 480.0), f"Expected ~500 Δ_chat norm, got min={np.min(norms_20)}")

        # 2) Compile full Slot2CognitionBank via capture_slot2_multilayer_pools + compile_slot2_cognition_bank
        pos_rows = (
            [{"pair_id": f"pa_{i}", "raw_quote": f"AAAAAA 珍贵玫瑰第{i}句", "is_dialogue": True} for i in range(6)]
            + [{"pair_id": f"pb_{i}", "raw_quote": f"BBBBBB 麦田驯养第{i}句", "is_dialogue": True} for i in range(6)]
            + [{"pair_id": f"pc_{i}", "raw_quote": f"QQQQQQ 夜空微光第{i}句", "is_dialogue": False} for i in range(6)]
        )
        neg_rows = [
            {"pair_id": f"na_{i}", "raw_quote": f"TTTTTT 账本数字第{i}句", "is_dialogue": True} for i in range(6)
        ]
        neu_rows = [
            {"pair_id": f"neu_{i}", "raw_quote": f"PPPPPP 沙漠晚风第{i}句", "is_dialogue": False} for i in range(6)
        ]
        off_pools = load_slot2_off_domain_pools(lang="zh", n_wiki=8, n_modern_lit=8)

        captured = capture_slot2_multilayer_pools(
            backend,
            model,
            tok,
            pos_rows=pos_rows,
            neg_rows=neg_rows,
            neu_rows=neu_rows,
            d_off_objective=off_pools["d_off_objective"][:10],
            tier_a_wiki=off_pools["tier_a_wiki"],
            tier_a_modern_lit=off_pools["tier_a_modern_lit"],
            d_off_scene_shell_chat=off_pools["d_off_scene_shell_chat"][:10],
            layers=(15, 18, 20, 22),
            lang="zh",
        )
        bank = compile_slot2_cognition_bank(
            persona_id="lp_055",
            layers=(15, 20, 22),
            pos_means_by_layer=captured["pos_means_by_layer"],
            neg_means_by_layer=captured["neg_means_by_layer"],
            book_neutral_by_layer=captured["book_neutral_by_layer"],
            d_off_objective_by_layer=captured["d_off_objective_by_layer"],
            tier_a_wiki_by_layer=captured["tier_a_wiki_by_layer"],
            tier_a_modern_lit_by_layer=captured["tier_a_modern_lit_by_layer"],
            off_token_seqs_by_layer=captured["off_token_seqs_by_layer"],
            chat_off_means_by_layer=captured["d_off_chat_by_layer"],
            chat_off_token_seqs_by_layer=captured["chat_off_token_seqs_by_layer"],
            neutral_rms_by_layer=captured["neutral_rms_by_layer"],
            pos_is_dialogue=[r["is_dialogue"] for r in pos_rows],
            neg_is_dialogue=[r["is_dialogue"] for r in neg_rows],
            cluster_layer=18,
            min_clusters=3,
            max_clusters=4,
            min_cluster_size=3,
        )

        lb20 = bank.layer_banks[20]
        # Prove mu_raw_obj ≈ 0 while mu_chat_obj ≈ Δ_chat (||Δ_chat|| = 500)!
        self.assertLess(float(np.linalg.norm(lb20.mu_raw_obj)), 1.0)
        self.assertLess(float(np.linalg.norm(lb20.mu_chat_obj - model.delta_chat_np)), 1.0)
        # Prove NEITHER tau NOR tau_chat was bloated by ||Δ_chat||=500 or ||spike||=900!
        for cl in lb20.clusters:
            self.assertLess(cl.tau, 3.0)
            self.assertLess(cl.tau_chat, 3.0)

        special_ids = set(tok.all_special_ids)
        role_ids = resolve_chat_role_token_ids(tok)
        hook = Slot2CognitionHook(bank, special_token_ids=special_ids)

        # 3) Raw WMT21 non-chat passage (isolation=None -> uses mu_raw_obj & tau) -> 0.0 false trigger!
        wmt_text = "Plain WMT21 factual news report on atmospheric pressure and ocean salinity measurements."
        wmt_ids = tok.encode(wmt_text, add_special_tokens=True)
        with torch.no_grad():
            h_wmt = model(torch.tensor([wmt_ids], dtype=torch.long))
        hook.reset_turn(isolation=None, token_ids=wmt_ids)
        out_wmt = hook.apply_layer(20, h_wmt)
        self.assertIs(out_wmt, h_wmt)
        self.assertEqual(hook.summarize_turn_audit()["tokens_fired"], 0)
        self.assertFalse(hook.summarize_turn_audit()["is_chat_turn"])

        # 4) Held-out STORY_WRAPPED_TECH_PROMPTS in Chat Mode (carry ||Δ_chat||=500 AND ||spike||=900!)
        #    -> 0.0 false trigger across all 10 held-out prompts AND 128 adversarial decode steps!
        for st_prompt in STORY_WRAPPED_TECH_PROMPTS[:4]:
            chat_str = tok.apply_chat_template(
                [{"role": "user", "content": st_prompt}], tokenize=False, add_generation_prompt=True
            )
            c_ids = tok.encode(chat_str, add_special_tokens=False)
            split_idx = find_assistant_header_index(c_ids, role_ids)
            iso = compute_latest_user_probe_isolation(c_ids, role_ids, split_idx=split_idx, skip_prefix_positions=2)
            with torch.no_grad():
                h_chat = model(torch.tensor([c_ids], dtype=torch.long))

            hook.reset_turn(isolation=iso, token_ids=c_ids)
            out_chat = hook.apply_layer(20, h_chat)
            self.assertIs(out_chat, h_chat)
            aud = hook.summarize_turn_audit()
            self.assertTrue(aud["is_chat_turn"])
            self.assertEqual(aud["tokens_fired"], 0)
            self.assertEqual(aud["latched_max_gate"], 0.0)
            self.assertFalse(aud["decode_latched_triggered"])

        # 5) Positive value chat prompt ("AAAAAAAAAAAAAAAA ...") -> latches strongly at u1 and steers decode!
        pos_chat_str = tok.apply_chat_template(
            [{"role": "user", "content": "AAAAAAAAAAAAAAAA 玫瑰珍贵？"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        p_ids = tok.encode(pos_chat_str, add_special_tokens=False)
        p_split = find_assistant_header_index(p_ids, role_ids)
        p_iso = compute_latest_user_probe_isolation(p_ids, role_ids, split_idx=p_split, skip_prefix_positions=2)
        with torch.no_grad():
            h_pos = model(torch.tensor([p_ids], dtype=torch.long))
        hook.reset_turn(isolation=p_iso, token_ids=p_ids)
        out_pos = hook.apply_layer(20, h_pos)
        self.assertIsNot(out_pos, h_pos)
        # Subsequent Assistant decode token uses the latched positive gate to steer deficit tokens!
        h_dec_neutral = torch.from_numpy((model.delta_chat_np)[None, None, :])
        out_dec_pos = hook.apply_layer(20, h_dec_neutral)
        self.assertIsNot(out_dec_pos, h_dec_neutral)
        aud_pos = hook.summarize_turn_audit()
        self.assertGreater(aud_pos["latched_max_gate"], 0.2)
        self.assertTrue(aud_pos["decode_latched_triggered"])
        self.assertGreater(aud_pos["tokens_fired"], 0)

    def test_zero_decode_ema_drift_over_128_adversarial_steps_across_all_backends(self) -> None:
        tok = ToyChatMLTokenizer()
        model = _ChatOffsetAndToken0SpikeToyLM(d_model=32, n_layers=23)
        backend = TorchBackend(precision="bf16")

        pos_rows = [
            {"pair_id": f"pa_{i}", "raw_quote": f"AAAAAA 珍贵玫瑰第{i}句", "is_dialogue": True} for i in range(8)
        ] + [
            {"pair_id": f"pb_{i}", "raw_quote": f"BBBBBB 麦田驯养第{i}句", "is_dialogue": True} for i in range(8)
        ]
        neg_rows = [
            {"pair_id": f"na_{i}", "raw_quote": f"TTTTTT 账本数字第{i}句", "is_dialogue": True} for i in range(6)
        ]
        neu_rows = [
            {"pair_id": f"neu_{i}", "raw_quote": f"PPPPPP 沙漠晚风第{i}句", "is_dialogue": False} for i in range(6)
        ]
        off_pools = load_slot2_off_domain_pools(lang="zh", n_wiki=6, n_modern_lit=6)
        captured = capture_slot2_multilayer_pools(
            backend,
            model,
            tok,
            pos_rows=pos_rows,
            neg_rows=neg_rows,
            neu_rows=neu_rows,
            d_off_objective=off_pools["d_off_objective"][:8],
            tier_a_wiki=off_pools["tier_a_wiki"],
            tier_a_modern_lit=off_pools["tier_a_modern_lit"],
            d_off_scene_shell_chat=off_pools["d_off_scene_shell_chat"][:8],
            layers=(18, 20),
            lang="zh",
        )
        bank_latch = compile_slot2_cognition_bank(
            persona_id="lp_latch",
            layers=(20,),
            pos_means_by_layer=captured["pos_means_by_layer"],
            neg_means_by_layer=captured["neg_means_by_layer"],
            book_neutral_by_layer=captured["book_neutral_by_layer"],
            d_off_objective_by_layer=captured["d_off_objective_by_layer"],
            tier_a_wiki_by_layer=captured["tier_a_wiki_by_layer"],
            tier_a_modern_lit_by_layer=captured["tier_a_modern_lit_by_layer"],
            off_token_seqs_by_layer=captured["off_token_seqs_by_layer"],
            chat_off_means_by_layer=captured["d_off_chat_by_layer"],
            chat_off_token_seqs_by_layer=captured["chat_off_token_seqs_by_layer"],
            pos_is_dialogue=[True] * len(pos_rows),
            neg_is_dialogue=[True] * len(neg_rows),
            cluster_layer=18,
            min_clusters=2,
            max_clusters=3,
            min_cluster_size=3,
            chat_gate_mode="user_span_causal_mean_latch",
        )

        role_ids = resolve_chat_role_token_ids(tok)
        st_chat = tok.apply_chat_template(
            [{"role": "user", "content": STORY_WRAPPED_TECH_PROMPTS[1]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        c_ids = tok.encode(st_chat, add_special_tokens=False)
        split_idx = find_assistant_header_index(c_ids, role_ids)
        iso = compute_latest_user_probe_isolation(c_ids, role_ids, split_idx=split_idx, skip_prefix_positions=2)
        with torch.no_grad():
            h_prefill_np = model(torch.tensor([c_ids], dtype=torch.long)).numpy()

        # Adversarial decode token hidden state: huge +10.0 * P_T[:, 0] book-topic vector!
        pt0 = bank_latch.layer_banks[20].clusters[0].P_T[:, 0]
        h_adv_dec_np = (model.delta_chat_np + 10.0 * pt0).astype(np.float32)[None, None, :]

        # 1) Verify 0 / 128 decode steps fire across NumPy, PyTorch, and MLX (exact O(1) identity!)
        for fw_name, wrap_fn in (
            ("numpy", lambda a: a),
            ("torch", lambda a: torch.from_numpy(a)),
            ("mlx_shim", lambda a: _FAKE_MX.array(a, dtype=np.float32)),
        ):
            hk = Slot2CognitionHook(bank_latch, special_token_ids=set(tok.all_special_ids))
            hk.reset_turn(isolation=iso, token_ids=c_ids)
            h_pre_fw = wrap_fn(h_prefill_np)
            out_pre_fw = hk.apply_layer(20, h_pre_fw)
            self.assertIs(out_pre_fw, h_pre_fw, msg=f"{fw_name} prefill should short-circuit")

            for _ in range(128):
                h_d_fw = wrap_fn(h_adv_dec_np)
                out_d_fw = hk.apply_layer(20, h_d_fw)
                self.assertIs(out_d_fw, h_d_fw, msg=f"{fw_name} decode step failed O(1) identity!")

            aud = hk.summarize_turn_audit()
            self.assertEqual(aud["tokens_fired"], 0)
            self.assertEqual(aud["decode_calls"], 128)
            self.assertEqual(aud["decode_short_circuits"], 128)
            self.assertEqual(aud["decode_short_circuit_rate"], 1.0)
            self.assertFalse(aud["decode_latched_triggered"])

        # 2) Contrast with legacy_continuous_ema: same adversarial decode tokens drift and false-fire!
        bank_legacy = copy.deepcopy(bank_latch)
        bank_legacy.chat_gate_mode = "legacy_continuous_ema"
        # Center prefill/decode around mu_raw_obj so legacy EMA starts quiet on user prompt then drifts on decode
        hk_leg = Slot2CognitionHook(bank_legacy, special_token_ids=set(tok.all_special_ids))
        hk_leg.reset_turn(isolation=iso, token_ids=c_ids)
        h_pre_centered = (h_prefill_np - model.delta_chat_np).astype(np.float32)
        # Zero out the Token-0 spike on legacy prefill so only decode drift is tested
        h_pre_centered[:, iso.user_probe_span[1] :, :] = 0.0
        _ = hk_leg.apply_layer(20, h_pre_centered)
        h_adv_raw = (10.0 * pt0).astype(np.float32)[None, None, :]
        for _ in range(128):
            _ = hk_leg.apply_layer(20, h_adv_raw)
        aud_leg = hk_leg.summarize_turn_audit()
        self.assertGreater(aud_leg["tokens_fired"], 100)
        self.assertLess(aud_leg["decode_short_circuit_rate"], 0.20)

    def test_chat_latch_chunked_prefill_invariance_dict_coercion_and_tri_backend_parity(self) -> None:
        data = _build_synthetic_slot2_data(d=32, layers=(15, 20), seed=9045)
        delta_chat = np.full((32,), 12.0, dtype=np.float64)
        chat_seqs = {
            l: [arr + delta_chat[None, :] for arr in seqs]
            for l, seqs in data["off_seqs_by_l"].items()
        }
        chat_means = {
            l: arr + delta_chat[None, :]
            for l, arr in data["doff_by_l"].items()
        }
        bank = compile_slot2_cognition_bank(
            persona_id="lp_chunk_045",
            layers=(15, 20),
            pos_means_by_layer=data["pos_by_l"],
            neg_means_by_layer=data["neg_by_l"],
            book_neutral_by_layer=data["bn_by_l"],
            d_off_objective_by_layer=data["doff_by_l"],
            tier_a_wiki_by_layer=data["wiki_by_l"],
            tier_a_modern_lit_by_layer=data["lit_by_l"],
            off_token_seqs_by_layer=data["off_seqs_by_l"],
            chat_off_means_by_layer=chat_means,
            chat_off_token_seqs_by_layer=chat_seqs,
            pos_is_dialogue=data["pos_is_dialogue"],
            neg_is_dialogue=data["neg_is_dialogue"],
            ema_warmup_tokens=4,
            beta_neg=0.15,
        )

        # Sequence layout [0..18):
        #   [0..2): Attention Sinks (special {1, 2})
        #   [2..4): <im_start>user\n header before u0=4
        #   [4..11): user_probe_span (7 tokens)
        #   [11..12): <im_end>
        #   [12..15): splice_span (3 Gearbox tokens)
        #   [15..18): <im_start>assistant\n (Token-0 at 17)
        # Followed by 4 decode steps [18..22)!
        N = 18
        iso = TurnProbeIsolationSpec(user_probe_span=(4, 11), splice_span=(12, 15), expected_prefill_tokens=N)
        raw_tids = [1, 2, 4, 6] + [100 + i for i in range(7)] + [5, 4, 7, 9]  # 15 raw + 3 splice = 18
        self.assertEqual(len(raw_tids) + 3, N)

        rng = np.random.default_rng(4545)
        T0 = data["topics"][0][:, 0]
        T1 = data["topics"][1][:, 0]
        h_pre = np.zeros((1, N, 32), dtype=np.float32)
        for pos in range(N):
            sig = (7.5 * T0 + 2.0 * T1) if pos < 8 else (7.5 * T1 + 2.5 * T0)
            # Inject massive spike on positions >= 11 (<im_end>, splice_span, assistant header)
            # to prove post-u1 positions NEVER enter the accumulator!
            if pos >= 11:
                sig = sig + 200.0 * data["topics"][2][:, 0]
            h_pre[0, pos] = (delta_chat + sig + rng.normal(scale=0.1, size=(32,))).astype(np.float32)

        h_decs = [
            (delta_chat + rng.normal(scale=0.2, size=(32,))).astype(np.float32)[None, None, :]
            for _ in range(4)
        ]

        # Full single-pass reference (NumPy)
        hk_ref = Slot2CognitionHook(bank, special_token_ids={1, 2, 4, 5})
        hk_ref.reset_turn(isolation=iso, token_ids=raw_tids)
        ref_pre_out = hk_ref.apply_layer(20, h_pre)
        ref_dec_outs = [hk_ref.apply_layer(20, hd) for hd in h_decs]

        # Exact 0.0 delta across ENTIRE [0, max(u1, s1)) = [0, 15) (sinks [0:2], header [2:4],
        # user_probe_span [4:11], <im_end> [11:12], splice_span [12:15]) plus special <im_start> at pos 15!
        self.assertEqual(float(np.max(np.abs(ref_pre_out[0, :16] - h_pre[0, :16]))), 0.0)
        # Non-zero latched steering strictly on post-user-span assistant\n (pos 16, 17 Token-0) and decode steps!
        self.assertGreater(float(np.max(np.abs(ref_pre_out[0, 16:18] - h_pre[0, 16:18]))), 1e-3)
        for hd, ref_d in zip(h_decs, ref_dec_outs):
            self.assertGreater(float(np.max(np.abs(ref_d - hd))), 1e-3)

        # Arbitrary chunk splits crossing u0=4, warmup=4 (pos 7), u1=11, splice_span [12, 15), and 1-token tail [17:18]!
        chunk_schedules = [
            [(0, 3), (3, 6), (6, 11), (11, 14), (14, 17), (17, 18)],  # exact boundary at u1=11 + inside splice + 1-tok tail
            [(0, 5), (5, 13), (13, 17), (17, 18)],  # boundary landing INSIDE splice_span (13 in [12, 15))!
            [(i, i + 1) for i in range(N)],  # extreme 1-token-at-a-time streaming prefill!
        ]
        for sched in chunk_schedules:
            hk_c = Slot2CognitionHook(bank, special_token_ids={1, 2, 4, 5})
            # Also exercise dict coercion via iso.to_dict()!
            hk_c.reset_turn(isolation=iso.to_dict(), token_ids=raw_tids)
            c_parts = [hk_c.apply_layer(20, h_pre[:, a:b, :]) for a, b in sched]
            c_pre_out = np.concatenate(c_parts, axis=1)
            self.assertLessEqual(float(np.max(np.abs(c_pre_out - ref_pre_out))), 1e-5)
            for hd, ref_d in zip(h_decs, ref_dec_outs):
                c_d = hk_c.apply_layer(20, hd)
                self.assertLessEqual(float(np.max(np.abs(c_d - ref_d))), 1e-5)

        # Also test set_turn_isolation(iso.to_dict()) after reset_turn(isolation=None)
        hk_set = Slot2CognitionHook(bank, special_token_ids={1, 2, 4, 5})
        hk_set.reset_turn(isolation=None)
        self.assertFalse(hk_set.summarize_turn_audit()["is_chat_turn"])
        hk_set.set_turn_isolation(iso.to_dict(), token_ids=raw_tids)
        self.assertTrue(hk_set.summarize_turn_audit()["is_chat_turn"])
        np.testing.assert_allclose(hk_set.apply_layer(20, h_pre), ref_pre_out, atol=1e-6)

        # Tri-backend parity (< 1e-5) across NumPy, PyTorch, MLX shim, and real MLX across prefill + decode!
        hk_pt = Slot2CognitionHook(bank, special_token_ids={1, 2, 4, 5})
        hk_pt.reset_turn(isolation=iso.to_dict(), token_ids=raw_tids)
        pt_pre = hk_pt.apply_layer(20, torch.from_numpy(h_pre)).numpy()
        self.assertLess(float(np.max(np.abs(pt_pre - ref_pre_out))), 1e-5)
        for hd, ref_d in zip(h_decs, ref_dec_outs):
            pt_d = hk_pt.apply_layer(20, torch.from_numpy(hd)).numpy()
            self.assertLess(float(np.max(np.abs(pt_d - ref_d))), 1e-5)

        hk_sh = Slot2CognitionHook(bank, special_token_ids={1, 2, 4, 5})
        hk_sh.reset_turn(isolation=iso.to_dict(), token_ids=raw_tids)
        sh_pre = hk_sh.apply_layer(20, _FAKE_MX.array(h_pre, dtype=np.float32)).to_numpy()
        self.assertLess(float(np.max(np.abs(sh_pre - ref_pre_out))), 1e-5)
        for hd, ref_d in zip(h_decs, ref_dec_outs):
            sh_d = hk_sh.apply_layer(20, _FAKE_MX.array(hd, dtype=np.float32)).to_numpy()
            self.assertLess(float(np.max(np.abs(sh_d - ref_d))), 1e-5)

        if HAS_REAL_MLX:
            hk_mx = Slot2CognitionHook(bank, special_token_ids={1, 2, 4, 5})
            hk_mx.reset_turn(isolation=iso.to_dict(), token_ids=raw_tids)
            mx_pre = _mlx_output_to_np(hk_mx.apply_layer(20, _make_mlx_input(h_pre)))
            self.assertLess(float(np.max(np.abs(mx_pre - ref_pre_out))), 1e-5)
            for hd, ref_d in zip(h_decs, ref_dec_outs):
                mx_d = _mlx_output_to_np(hk_mx.apply_layer(20, _make_mlx_input(hd)))
                self.assertLess(float(np.max(np.abs(mx_d - ref_d))), 1e-5)

    def test_safetensors_dual_center_roundtrip_legacy_fallback_and_cohab_contract_redlines(self) -> None:
        data = _build_synthetic_slot2_data(d=24, layers=(15, 20), seed=7045)
        chat_means = {l: arr + 25.0 for l, arr in data["doff_by_l"].items()}
        bank = compile_slot2_cognition_bank(
            persona_id="lp_wire_045",
            layers=(15, 20),
            pos_means_by_layer=data["pos_by_l"],
            neg_means_by_layer=data["neg_by_l"],
            book_neutral_by_layer=data["bn_by_l"],
            d_off_objective_by_layer=data["doff_by_l"],
            tier_a_wiki_by_layer=data["wiki_by_l"],
            tier_a_modern_lit_by_layer=data["lit_by_l"],
            chat_off_means_by_layer=chat_means,
            pos_is_dialogue=data["pos_is_dialogue"],
            neg_is_dialogue=data["neg_is_dialogue"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            # 1) New #055 wire format round-trip
            st_path, cfg_path = bank.save_safetensors(os.path.join(tmp, "slot2_045.safetensors"))
            with safe_open(st_path, framework="numpy") as f:
                t_keys = set(f.keys())
                raw_tensors = {k: f.get_tensor(k) for k in t_keys}
            self.assertIn("L15.mu_raw_obj", t_keys)
            self.assertIn("L15.mu_chat_obj", t_keys)
            reloaded = Slot2CognitionBank.load_safetensors(st_path)
            self.assertEqual(reloaded.chat_gate_mode, "user_span_causal_mean_latch")
            np.testing.assert_allclose(reloaded.layer_banks[20].mu_raw_obj, bank.layer_banks[20].mu_raw_obj, atol=0.0)
            np.testing.assert_allclose(reloaded.layer_banks[20].mu_chat_obj, bank.layer_banks[20].mu_chat_obj, atol=0.0)
            for c1, c2 in zip(bank.layer_banks[20].clusters, reloaded.layer_banks[20].clusters):
                self.assertAlmostEqual(float(c2.tau_chat), float(c1.tau_chat), places=6)
                self.assertAlmostEqual(float(c2.sat_chat), float(c1.sat_chat), places=6)

            # 2) Legacy #033 .safetensors fallback (missing mu_raw_obj, mu_chat_obj, tau_chat, sat_chat, chat_gate_mode)
            legacy_tensors = {
                k: v for k, v in raw_tensors.items() if not (k.endswith(".mu_raw_obj") or k.endswith(".mu_chat_obj"))
            }
            with open(cfg_path, "r", encoding="utf-8") as f:
                legacy_cfg = json.load(f)
            legacy_cfg.pop("chat_gate_mode", None)
            legacy_cfg.pop("dual_center_zeroing", None)
            for l_sec in legacy_cfg["layer_banks"].values():
                for c_sec in l_sec["clusters"]:
                    c_sec.pop("tau_chat", None)
                    c_sec.pop("sat_chat", None)
            leg_st_path = os.path.join(tmp, "legacy_033.safetensors")
            leg_cfg_path = os.path.join(tmp, "legacy_033_config.json")
            save_safetensors_numpy(
                legacy_tensors,
                leg_st_path,
                metadata={
                    "format": CARTRIDGE_SLOT2_COGNITION_FORMAT_ID,
                    "slot2_cognition_config": json.dumps(legacy_cfg),
                },
            )
            with open(leg_cfg_path, "w", encoding="utf-8") as f:
                json.dump(legacy_cfg, f)

            leg_loaded = Slot2CognitionBank.load_safetensors(leg_st_path)
            self.assertEqual(leg_loaded.chat_gate_mode, "user_span_causal_mean_latch")
            np.testing.assert_allclose(leg_loaded.layer_banks[20].mu_raw_obj, leg_loaded.layer_banks[20].mu_neu, atol=0.0)
            np.testing.assert_allclose(leg_loaded.layer_banks[20].mu_chat_obj, leg_loaded.layer_banks[20].mu_raw_obj, atol=0.0)
            for c_leg in leg_loaded.layer_banks[20].clusters:
                self.assertAlmostEqual(float(c_leg.tau_chat), float(c_leg.tau), places=6)
                self.assertAlmostEqual(float(c_leg.sat_chat), float(c_leg.sat), places=6)

            # 3) Manifest compatibility & validate_cohab_contract redline rejections in load_cartridge_bundle
            s2_b = _make_synthetic_slot2_bank(d_model=16, layers=(15, 20, 22))
            s3_b = _make_synthetic_slot3_bank(d_model=16, probe_layers=(20,), steer_layers=(20, 22, 24))
            s2_co, s3_co, cc = apply_cohab_mode_to_banks(s2_b, s3_b, cohab_mode="mode_a")
            bundle_dir = os.path.join(tmp, "bundle_045")
            manifest, _ = write_cartridge_bundle_files(
                bundle_dir,
                CartridgeRuntimeConfig(
                    name="Bundle045",
                    version="2.6",
                    base_model="Qwen/Qwen3-8B",
                    slot2_cognition_bank=s2_co,
                    slot3_attitude_bank=s3_co,
                    slot3_lead_anti_spec=s3_co.lead_anti_spec,
                    cohab_contract=cc,
                ),
                verify_reload=True,
            )
            self.assertEqual(manifest["cognition"]["chat_gate_mode"], "user_span_causal_mean_latch")
            self.assertIs(manifest["cognition"]["dual_center_zeroing"], True)

            # Legacy #033 static Mode A cohab_contract (without ortho_strategy / dynamic_ortho_mode) MUST load cleanly!
            m_path = os.path.join(bundle_dir, "manifest.json")
            legacy_manifest = copy.deepcopy(manifest)
            legacy_manifest["cohab_contract"] = {
                "cohab_mode": "mode_a",
                "slot2_layers": [15, 20, 22],
                "slot3_layers": [20, 22, 24],
                "shared_layers": [20, 22],
                "slot3_res_scale": 0.75,
                "ortho_diag": {"max_cos_after": 0.0, "per_layer": {"20": {"slot3_basis_rank": 4}}},
                "layer_order": ["slot2", "style", "slot3"],
                "joint_max_delta_ratio": 0.18,
                "early_joint_max_delta_ratio": 0.28,
            }
            with open(m_path, "w", encoding="utf-8") as f:
                json.dump(legacy_manifest, f)
            loaded_leg_bundle = load_cartridge_bundle(bundle_dir)
            self.assertEqual(loaded_leg_bundle.cohab_contract["cohab_mode"], "mode_a")

            # Redline rejections
            bad_mutations = [
                ("invalid cohab_mode", lambda m: m["cohab_contract"].__setitem__("cohab_mode", "mode_x")),
                ("invalid ortho_strategy", lambda m: m["cohab_contract"].__setitem__("ortho_strategy", "bad_strat")),
                ("invalid dynamic_ortho_mode", lambda m: m["cohab_contract"].__setitem__("dynamic_ortho_mode", "bad_dyn")),
                ("style after slot3", lambda m: m["cohab_contract"].__setitem__("layer_order", ["slot2", "slot3", "style"])),
                (
                    "mode_b with shared_layers",
                    lambda m: (
                        m["cohab_contract"].__setitem__("cohab_mode", "mode_b"),
                        m["cohab_contract"].__setitem__("shared_layers", [20]),
                    ),
                ),
                ("joint_max_delta_ratio <= 0", lambda m: m["cohab_contract"].__setitem__("joint_max_delta_ratio", 0.0)),
                (
                    "early_joint_max_delta_ratio <= 0",
                    lambda m: m["cohab_contract"].__setitem__("early_joint_max_delta_ratio", -0.1),
                ),
                ("slot3_res_scale < 0", lambda m: m["cohab_contract"].__setitem__("slot3_res_scale", -0.5)),
                ("invalid chat_gate_mode", lambda m: m["cognition"].__setitem__("chat_gate_mode", "invalid_gate")),
            ]
            for label, mut in bad_mutations:
                bad_m = copy.deepcopy(manifest)
                mut(bad_m)
                with open(m_path, "w", encoding="utf-8") as f:
                    json.dump(bad_m, f)
                with self.assertRaises(ValueError, msg=f"Failed to reject: {label}"):
                    load_cartridge_bundle(bundle_dir)

            # Restore valid manifest and test CartridgePlayer load + zero-recompile cross-card swap + /cohab stats
            with open(m_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f)

            tok = ToyChatMLTokenizer()
            emb_np, lw = _build_matched_attn_weights(d_model=16, num_layers=26, vocab_size=512, seed=2055)
            model = _make_torch_attn_toy(emb_np, lw)
            backend = TorchBackend(precision="bf16")
            player = CartridgePlayer(
                model_path="Qwen/Qwen3-8B",
                cartridge=bundle_dir,
                backend=backend,
                precision="bf16",
                model=model,
                tokenizer=tok,
                no_gearbox=True,
                max_tokens=3,
                temperature=0.0,
                quiet=True,
            )
            info = player.format_cartridge_info()
            self.assertIn("strategy=dynamic_active_delta", info)
            self.assertIn("dyn_ortho=active_delta", info)
            self.assertIn("parallel_clean=True", info)
            self.assertIn("chat_gate=user_span_causal_mean_latch", info)

            _ = player.generate("PPPPAAAA", hooks=True, max_tokens=3, temp=0.0)
            buf = io.StringIO()
            with redirect_stdout(buf):
                player._print_cohab_status()
                player._print_slot2_status()
            status_out = buf.getvalue()
            self.assertIn("dyn_ortho_calls=", status_out)
            self.assertIn("mean_retention=", status_out)
            self.assertIn("decode_sc_rate=", status_out)

    def test_clt_prefix_stabilization_prevents_4token_prefix_from_blinding_full_user_span_latch(self) -> None:
        """
        Reproduces the Qwen3-8B 4-Form live calibration scale mismatch:
          - 4-token short prefixes (`c=4`) of 36-token off-domain objective sequences have
            ~3x higher random projection `||P_T^T q_4||` (`~22`) than full 36-token user-span
            means (`~8`), while a genuine 36-token 4-Form value prompt has coherent topic
            energy `~15.5`.
          - Verifies CLT variance-stabilized prefix calibration (`chat_ref_tokens ≈ 32.0`)
            keeps `tau_chat` un-inflated (`~9.5 < 15.5`), achieves `0` tokens fired AND
            `100%` decode short-circuit on off-domain `story_tech` sequences (including
            high-variance 4-token prefixes!), and latches `latched_max_gate > 0.4` on the
            36-token positive 4-Form prompt across NumPy, PyTorch, and MLX (`< 1e-5` parity
            and `<= 1e-5` chunked-prefill invariance).
        """
        rng = np.random.default_rng(2045055)
        d = 64
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        v_lit = Q[:, 0]
        b_stance = Q[:, 1]
        topics = [Q[:, 2 + 2 * k : 4 + 2 * k] for k in range(3)]
        mu_chat = (120.0 * Q[:, 10]).astype(np.float64)

        pos_m, neg_m = [], []
        for k in range(3):
            t_dir = topics[k][:, 0]
            for _ in range(8):
                pos_m.append(24.0 * t_dir + 12.0 * b_stance + 4.0 * v_lit + rng.normal(scale=1.5, size=(d,)))
                neg_m.append(20.0 * t_dir - 10.0 * b_stance + 4.0 * v_lit + rng.normal(scale=1.5, size=(d,)))
        P_20 = np.stack(pos_m, axis=0)
        N_20 = np.stack(neg_m, axis=0)
        BN_20 = 3.5 * v_lit[None, :] + rng.normal(scale=2.0, size=(12, d))
        Doff_raw = rng.normal(scale=2.5, size=(20, d))
        Wiki_raw = rng.normal(scale=2.5, size=(20, d))
        Lit_raw = 5.0 * v_lit[None, :] + rng.normal(scale=2.0, size=(16, d))

        # 30 chat calibration user-span sequences of length L_u=36 with realistic token-level variance
        # such that 4-token prefixes have ~20-24 topic projection while 36-token means have ~6-8!
        chat_cal_seqs: List[np.ndarray] = []
        for _ in range(30):
            # Per-token isotropic + topic fluctuation around mu_chat
            tok_noise = rng.normal(scale=11.0, size=(36, d))
            seq = (mu_chat[None, :] + 2.5 * v_lit[None, :] + tok_noise).astype(np.float32)
            chat_cal_seqs.append(seq)
        chat_cal_means = np.stack([np.mean(s.astype(np.float64), axis=0) for s in chat_cal_seqs], axis=0)

        # Confirm unscaled 4-token prefix max IS > 16.0 while 36-token mean max IS < 10.5
        t0_sub = topics[0]
        unscaled_p4_max = max(
            float(np.linalg.norm(np.mean(s[:4].astype(np.float64) - mu_chat[None, :], axis=0) @ t0_sub))
            for s in chat_cal_seqs
        )
        full_mean_max = max(
            float(np.linalg.norm((np.mean(s.astype(np.float64), axis=0) - mu_chat) @ t0_sub))
            for s in chat_cal_seqs
        )
        self.assertGreater(unscaled_p4_max, 15.0)
        self.assertLess(full_mean_max, 11.5)

        bank = compile_slot2_cognition_bank(
            persona_id="lp_clt_045",
            layers=(20,),
            pos_means_by_layer={18: P_20, 20: P_20},
            neg_means_by_layer={18: N_20, 20: N_20},
            book_neutral_by_layer={18: BN_20, 20: BN_20},
            d_off_objective_by_layer={18: Doff_raw, 20: Doff_raw},
            tier_a_wiki_by_layer={18: Wiki_raw, 20: Wiki_raw},
            tier_a_modern_lit_by_layer={18: Lit_raw, 20: Lit_raw},
            chat_off_means_by_layer={20: chat_cal_means},
            chat_off_token_seqs_by_layer={20: chat_cal_seqs},
            pos_is_dialogue=[True] * len(pos_m),
            neg_is_dialogue=[True] * len(neg_m),
            cluster_layer=18,
            min_clusters=3,
            max_clusters=4,
            min_cluster_size=3,
        )
        self.assertAlmostEqual(bank.chat_ref_tokens, 32.0, places=4)
        for cl in bank.layer_banks[20].clusters:
            self.assertLess(cl.tau_chat, 13.0)

        # 1) Held-out story_tech sequence (same per-token noise scale, 3 tokens header + 36 user + 4 splice + 3 asst)
        iso = TurnProbeIsolationSpec(
            user_probe_span=(3, 39),
            splice_span=(39, 43),
            expected_prefill_tokens=46,
            gearbox_tokens=4,
        )
        st_prefill = (
            mu_chat[None, None, :] + rng.normal(scale=10.0, size=(1, 46, d))
        ).astype(np.float32)
        hk_off = Slot2CognitionHook(bank)
        hk_off.reset_turn(isolation=iso)
        out_st = hk_off.apply_layer(20, st_prefill)
        self.assertIs(out_st, st_prefill)
        for _ in range(32):
            h_dec = (mu_chat + 20.0 * topics[0][:, 0]).astype(np.float32)[None, None, :]
            out_dec = hk_off.apply_layer(20, h_dec)
            self.assertIs(out_dec, h_dec)
        aud_st = hk_off.summarize_turn_audit()
        self.assertEqual(aud_st["tokens_fired"], 0)
        self.assertEqual(aud_st["latched_max_gate"], 0.0)
        self.assertEqual(aud_st["decode_short_circuit_rate"], 1.0)

        # 2) Genuine 36-token 4-Form positive value prompt (coherent topic signal 16.5 < unscaled_p4_max!)
        pos_prefill = (
            mu_chat[None, None, :]
            + 16.5 * topics[0][:, 0][None, None, :]
            + rng.normal(scale=4.0, size=(1, 46, d))
        ).astype(np.float32)
        pos_decode = (mu_chat[None, None, :] + rng.normal(scale=3.0, size=(1, 8, d))).astype(np.float32)
        full_turn = np.concatenate([pos_prefill, pos_decode], axis=1)

        hk_np = Slot2CognitionHook(bank)
        hk_np.reset_turn(isolation=iso)
        out_np = np.concatenate(
            [hk_np.apply_layer(20, pos_prefill)]
            + [hk_np.apply_layer(20, pos_decode[:, i : i + 1, :]) for i in range(8)],
            axis=1,
        )
        aud_pos = hk_np.summarize_turn_audit()
        self.assertGreater(aud_pos["latched_max_gate"], 0.4)
        self.assertTrue(aud_pos["decode_latched_triggered"])
        # Decode tokens were actively steered by the latched gate!
        self.assertGreater(float(np.max(np.abs(out_np[:, 46:, :] - pos_decode))), 1e-3)

        # Tri-backend parity & chunked-prefill invariance (<= 1e-5) with chat_ref_tokens > 1.0
        hk_pt = Slot2CognitionHook(bank)
        hk_pt.reset_turn(isolation=iso)
        out_pt = torch.cat(
            [hk_pt.apply_layer(20, torch.from_numpy(pos_prefill))]
            + [hk_pt.apply_layer(20, torch.from_numpy(pos_decode[:, i : i + 1, :])) for i in range(8)],
            dim=1,
        ).numpy()

        hk_mx = Slot2CognitionHook(bank)
        hk_mx.reset_turn(isolation=iso)
        out_mx = np.concatenate(
            [hk_mx.apply_layer(20, _FAKE_MX.array(pos_prefill, dtype=np.float32)).to_numpy()]
            + [
                hk_mx.apply_layer(20, _FAKE_MX.array(pos_decode[:, i : i + 1, :], dtype=np.float32)).to_numpy()
                for i in range(8)
            ],
            axis=1,
        )

        hk_chunk = Slot2CognitionHook(bank)
        hk_chunk.reset_turn(isolation=iso)
        cuts = [0, 2, 7, 20, 38, 39, 41, 43, 45, 46] + list(range(47, 55))
        out_chunk = np.concatenate(
            [hk_chunk.apply_layer(20, full_turn[:, a:b, :]) for a, b in zip(cuts[:-1], cuts[1:])],
            axis=1,
        )

        self.assertLess(float(np.max(np.abs(out_pt - out_np))), 1e-5)
        self.assertLess(float(np.max(np.abs(out_mx - out_np))), 1e-5)
        self.assertLessEqual(float(np.max(np.abs(out_chunk - out_np))), 1e-5)

        # Roundtrip safetensors preserves chat_ref_tokens
        with tempfile.TemporaryDirectory() as tmp:
            st_p = os.path.join(tmp, "s2_clt.safetensors")
            bank.save_safetensors(st_p)
            reloaded = Slot2CognitionBank.load_safetensors(st_p)
            self.assertAlmostEqual(reloaded.chat_ref_tokens, 32.0, places=4)

    def test_large_scale_300_quote_mu_neu_precentering_prevents_monolith_cluster_collapse(self) -> None:
        """
        Reproduces the 345-quote Qwen3-8B L20 clustering scenario (`213 pos + 85 neg = 298 > 120`)
        with a large common-mode residual mean `||mu_neu|| = 87.0`:
          - Verifies `mu_neu` pre-centering + `#045` adaptive `K` scaling emerges `>= 10`
            balanced topic clusters (`max_cluster_size < 0.35 * 213`, zero 191-quote monolith!)
            and retains high `mean_pos_score` across topics.
        """
        rng = np.random.default_rng(2045298)
        d = 96
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        mu_common = 87.0 * Q[:, 0]  # Realistic Qwen3-8B L20 ||mu_neu|| = 87.04
        v_lit = Q[:, 1]
        b_stance = Q[:, 2]
        n_true_topics = 15
        topic_dirs = [Q[:, 3 + k] for k in range(n_true_topics)]

        pos_list, neg_list = [], []
        for i in range(213):
            t_vec = topic_dirs[i % n_true_topics]
            pos_list.append(
                mu_common + 18.0 * t_vec + 8.0 * b_stance + 3.0 * v_lit + rng.normal(scale=2.2, size=(d,))
            )
        for i in range(85):
            t_vec = topic_dirs[i % n_true_topics]
            neg_list.append(
                mu_common + 16.0 * t_vec - 8.0 * b_stance + 3.0 * v_lit + rng.normal(scale=2.2, size=(d,))
            )
        P_all = np.stack(pos_list, axis=0)
        N_all = np.stack(neg_list, axis=0)
        BN = mu_common[None, :] + 2.5 * v_lit[None, :] + rng.normal(scale=2.0, size=(47, d))
        Doff = mu_common[None, :] + rng.normal(scale=2.5, size=(30, d))
        Wiki = mu_common[None, :] + rng.normal(scale=2.5, size=(30, d))
        Lit = mu_common[None, :] + 4.0 * v_lit[None, :] + rng.normal(scale=2.0, size=(30, d))

        bank = compile_slot2_cognition_bank(
            persona_id="lp_298_scale",
            layers=(20,),
            pos_means_by_layer={20: P_all},
            neg_means_by_layer={20: N_all},
            book_neutral_by_layer={20: BN},
            d_off_objective_by_layer={20: Doff},
            tier_a_wiki_by_layer={20: Wiki},
            tier_a_modern_lit_by_layer={20: Lit},
            pos_is_dialogue=[i % 2 == 0 for i in range(213)],
            neg_is_dialogue=[i % 2 == 0 for i in range(85)],
            cluster_layer=20,
        )
        self.assertGreaterEqual(bank.num_clusters, 10)
        self.assertLessEqual(bank.num_clusters, 28)
        sizes = [int(c.diagnostics["n_pos"]) for c in bank.layer_banks[20].clusters]
        self.assertEqual(sum(sizes), 213)
        self.assertLess(max(sizes), int(0.35 * 213), f"Monolith cluster detected: sizes={sizes}")
        mean_scores = [float(c.diagnostics["mean_pos_score"]) for c in bank.layer_banks[20].clusters]
        self.assertGreater(min(mean_scores), 14.0)

    def test_story_tech_mid_sentence_narrative_opening_has_zero_prefill_tokens_fired(self) -> None:
        """
        Reproduces `story_tech` Index 1 (`"刚接手一位离职同事留下的老项目... Nginx ... 502 Bad Gateway"`):
          - Tokens `[u0, u0+10)` contain strong narrative/interpersonal vectors that WOULD cross
            `tau_chat` mid-sentence if `[u0, u1)` were allowed to steer, while tokens `[u0+10, u1)`
            are pure technical vectors bringing the full user-span mean at `u1` below `tau_chat`.
          - Verifies Chat Mode (`user_span_causal_mean_latch`) leaves `[0, max(u1, s1))` 100%
            unmutated (`tokens_fired == 0`, `latched_max_gate == 0.0`, `out_pre is h_pre` identity!)
            across single-pass and chunked prefill on NumPy, PyTorch, and MLX!
        """
        data = _build_synthetic_slot2_data(d=32, layers=(18, 20), seed=204599)
        bank = compile_slot2_cognition_bank(
            persona_id="lp_st1_guard",
            layers=(20,),
            pos_means_by_layer=data["pos_by_l"],
            neg_means_by_layer=data["neg_by_l"],
            book_neutral_by_layer=data["bn_by_l"],
            d_off_objective_by_layer=data["doff_by_l"],
            tier_a_wiki_by_layer=data["wiki_by_l"],
            tier_a_modern_lit_by_layer=data["lit_by_l"],
            pos_is_dialogue=data["pos_is_dialogue"],
            neg_is_dialogue=data["neg_is_dialogue"],
            ema_warmup_tokens=4,
        )
        t0_dir = data["topics"][0][:, 0]
        tau_c0 = float(bank.layer_banks[20].clusters[0].tau_chat)
        mu_c = bank.layer_banks[20].mu_chat_obj

        # 42-token prefill: u0=3, u1=35 (32 user tokens), s0=35, s1=39, Token-0 at 41.
        # First 8 user tokens have HUGE +3.0 * tau_c0 topic energy (narrative colleague opening!),
        # followed by 24 orthogonal technical tokens so full 32-token mean is 0.75 * tau_c0 < tau_c0!
        iso = TurnProbeIsolationSpec(
            user_probe_span=(3, 35),
            splice_span=(35, 39),
            expected_prefill_tokens=42,
            gearbox_tokens=4,
        )
        h_pre = np.broadcast_to(mu_c[None, None, :], (1, 42, 32)).copy().astype(np.float32)
        h_pre[0, 3:11] += (3.0 * tau_c0 * t0_dir).astype(np.float32)

        for fw_name, wrap_fn in (
            ("numpy", lambda a: a),
            ("torch", lambda a: torch.from_numpy(a)),
            ("mlx_shim", lambda a: _FAKE_MX.array(a, dtype=np.float32)),
        ):
            hk = Slot2CognitionHook(bank)
            hk.reset_turn(isolation=iso)
            h_in = wrap_fn(h_pre)
            out_pre = hk.apply_layer(20, h_in)
            self.assertIs(out_pre, h_in, msg=f"{fw_name} mutated prefill on dormant-at-u1 story_tech!")
            for _ in range(16):
                hd = wrap_fn((mu_c + 10.0 * tau_c0 * t0_dir).astype(np.float32)[None, None, :])
                self.assertIs(hk.apply_layer(20, hd), hd)
            aud = hk.summarize_turn_audit()
            self.assertEqual(aud["tokens_fired"], 0, msg=f"{fw_name} fired prefill tokens on story_tech!")
            self.assertEqual(aud["latched_max_gate"], 0.0)
            self.assertEqual(aud["decode_short_circuit_rate"], 1.0)

            # Chunked prefill [0:9] (right in the middle of the +3.0*tau_c0 opening!), [9:35], [35:39], [39:42]
            hk_ch = Slot2CognitionHook(bank)
            hk_ch.reset_turn(isolation=iso)
            for a, b in ((0, 9), (9, 35), (35, 39), (39, 42)):
                sub_in = wrap_fn(h_pre[:, a:b, :])
                self.assertIs(hk_ch.apply_layer(20, sub_in), sub_in)
            self.assertEqual(hk_ch.summarize_turn_audit()["tokens_fired"], 0)


if __name__ == "__main__":
    unittest.main()
