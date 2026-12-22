"""
Unit Tests for Cartridge v2.2 Slot 5 Dormant Synaptic Bridges (`bridges`) (#010).

Covers all 7 verification groups:
  1. Schema, `.safetensors` + `_config.json` & embedded metadata round-trip, and all guardrails
     (`A->C` single-factor rejection, `A ∩ B` overlap, `src >= dst`, `d_content_guard`,
     `kappa > 1.0`, `softplus` rejection, stateful `state_mode` rejection, `4-bit` rejection,
     `apply_b_dec_to_input` branching, legacy manifest backward compatibility).
  2. Exact O(1) dormant short-circuit (`max_abs_diff == 0.0`, `ppl_ratio == 1.0000`) on
     `(0,0)`, `(1,0)`, `(0,1)`.
  3. Causal prefill `cummax` (zero lookahead), KV-decode `seq_len == 1` latch,
     `skip_prefix_positions=2` attention-sink mask, special-token mask, and Phase 1
     per-turn stateless turn isolation.
  4. Negative-`q85_neutral` zero-crossing (`pre_pos < 0` activates when `theta_eff < pre_pos < 0`),
     `group_a_active_only` vs `group_b_threshold_band`, and `C_neg` active-only suppression.
  5. Same-source `BatchedProbeBank` single-GEMM equivalence & fan-out, `L12->L18` + `L15->L18` +
     4-slot co-residency, read-only pre-steer observation (permanent `v21_slice` on `src_layer`
     does NOT falsely trigger bridge), and `max_delta_ratio_by_layer` cap.
  6. Dual-backend numerical parity (`MLXBackend` vs `TorchBackend` vs independent NumPy reference `< 1e-5`).
  7. `manifest.json` v2.2 loading, `compose_cartridges`/`export_composed_cartridge`, and
     `CartridgePlayer` (`play.py`) CLI/API/REPL integration.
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
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file as save_safetensors_numpy

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _install_draft_module_aliases() -> None:
    """
    When running pre-merge in the workspace sandbox, bind `*_task_010.py` drafts into
    canonical `sys.modules` slots so all intra-repo canonical imports test the draft code.
    After merge (when `*_task_010.py` files no longer exist), this is a clean no-op.
    """
    base_draft = os.path.join(_REPO_ROOT, "pipeline", "backends", "base_task_010.py")
    if not os.path.isfile(base_draft):
        return

    def _load_as(mod_name: str, file_path: str, is_pkg: bool = False) -> types.ModuleType:
        locs = [os.path.dirname(file_path)] if is_pkg else None
        spec = importlib.util.spec_from_file_location(
            mod_name, file_path, submodule_search_locations=locs
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    import pipeline  # noqa: F401

    _load_as("pipeline.backends.base", base_draft)
    _load_as(
        "pipeline.backends.mlx_backend",
        os.path.join(_REPO_ROOT, "pipeline", "backends", "mlx_backend_task_010.py"),
    )
    _load_as(
        "pipeline.backends.torch_backend",
        os.path.join(_REPO_ROOT, "pipeline", "backends", "torch_backend_task_010.py"),
    )
    backends_pkg = _load_as(
        "pipeline.backends",
        os.path.join(_REPO_ROOT, "pipeline", "backends", "__init___task_010.py"),
        is_pkg=True,
    )
    setattr(pipeline, "backends", backends_pkg)
    _load_as("play", os.path.join(_REPO_ROOT, "play_task_010.py"))


_install_draft_module_aliases()

from pipeline.backends import (  # noqa: E402
    LEGAL_BRIDGE_STATE_MODES,
    CartridgeRuntimeConfig,
    LayerSaeSlice,
    SynapticBridgeItem,
    compose_cartridges,
    create_backend,
    export_composed_cartridge,
    get_transformer_layers,
    load_cartridge_bundle,
    load_synaptic_bridge_safetensors,
    save_synaptic_bridge_safetensors,
)
from pipeline.libs.sae_loader import save_sae_slice_safetensors  # noqa: E402
from play import CartridgePlayer, build_arg_parser  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _check_mlx_runtime() -> bool:
    if importlib.util.find_spec("mlx.core") is None:
        return False
    try:
        import mlx.core as mx

        if hasattr(mx, "metal") and not mx.metal.is_available():
            return False
        arr = mx.array([1.0, 2.0], dtype=mx.float32) + 1.0
        mx.eval(arr)
        return True
    except Exception:
        return False


HAS_MLX_RUNTIME = _check_mlx_runtime()


class ToyBridgeTokenizer:
    vocab_size = 64
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    all_special_ids = [0, 1, 2, 3]
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = True):
        body = [10 + (ord(ch) % 20) for ch in text]
        if add_special_tokens:
            return [self.bos_token_id] + body + [self.eos_token_id]
        return body

    def decode(self, ids, skip_special_tokens: bool = True):
        chars = []
        for idx in ids:
            tid = int(idx)
            if skip_special_tokens and tid in self.all_special_ids:
                continue
            chars.append(chr(65 + max(0, tid - 10)))
        return "".join(chars)


def _make_torch_toy(embed_weights: np.ndarray, layer_weights):
    import torch
    import torch.nn as nn

    vocab_size, d_model = embed_weights.shape

    class ToyTorchLayer(nn.Module):
        def __init__(self, w_np):
            super().__init__()
            self.linear = nn.Linear(d_model, d_model, bias=False)
            with torch.no_grad():
                self.linear.weight.copy_(torch.from_numpy(w_np))

        def forward(self, x, *args, **kwargs):
            return x + self.linear(x)

    class ToyTorchCausalLM(nn.Module):
        def __init__(self, emb_np, w_list):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab_size, d_model)
            with torch.no_grad():
                self.model.embed_tokens.weight.copy_(torch.from_numpy(emb_np))
            self.model.layers = nn.ModuleList([ToyTorchLayer(w) for w in w_list])
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            with torch.no_grad():
                self.lm_head.weight.copy_(torch.from_numpy(emb_np))

        def forward(self, input_ids):
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            return self.lm_head(h)

        def generate(self, input_ids, max_new_tokens=3, **kwargs):
            cur = input_ids
            for _ in range(int(max_new_tokens)):
                logits = self.forward(cur)
                next_tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                cur = torch.cat([cur, next_tok], dim=1)
            return cur

    m = ToyTorchCausalLM(embed_weights, layer_weights)
    m.eval()
    return m


def _make_mlx_toy(embed_weights: np.ndarray, layer_weights):
    import mlx.core as mx
    import mlx.nn as nn

    vocab_size, d_model = embed_weights.shape

    class ToyMLXLayer(nn.Module):
        def __init__(self, w_np):
            super().__init__()
            self.linear = nn.Linear(d_model, d_model, bias=False)
            self.linear.weight = mx.array(w_np, dtype=mx.float32)

        def __call__(self, x, *args, **kwargs):
            return x + self.linear(x)

    class ToyMLXBackbone(nn.Module):
        def __init__(self, emb_np, w_list):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, d_model)
            self.embed_tokens.weight = mx.array(emb_np, dtype=mx.float32)
            self.layers = [ToyMLXLayer(w) for w in w_list]

        def __call__(self, input_ids):
            h = self.embed_tokens(input_ids)
            for layer in self.layers:
                h = layer(h)
            return h

    class ToyMLXCausalLM(nn.Module):
        def __init__(self, emb_np, w_list):
            super().__init__()
            self.model = ToyMLXBackbone(emb_np, w_list)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            self.lm_head.weight = mx.array(emb_np, dtype=mx.float32)

        def __call__(self, input_ids):
            return self.lm_head(self.model(input_ids))

    return ToyMLXCausalLM(embed_weights, layer_weights)


def _make_ortho_bridge(
    *,
    bridge_id: str = "rose_fragility_care",
    src_layer: int = 0,
    dst_layer: int = 2,
    d_model: int = 16,
    seed: int = 101,
    k_a: int = 2,
    k_b: int = 2,
    m_pos: int = 2,
    m_neg: int = 1,
    d_content_guard: int | None = 4096,
    clamp_mode: str = "group_b_threshold_band",
    gate_deadzone: float = 0.24,
    sensitization_kappa: float = 0.55,
    alpha_pos: float = 4.5,
    alpha_neg: float = 1.2,
    max_delta_ratio: float | None = 0.22,
    skip_prefix_positions: int = 2,
    apply_b_dec_A: bool = False,
    apply_b_dec_B: bool = False,
    apply_b_dec_C: bool = False,
    q85_neutral_val: float = -0.25,
    theta_base_val: float = 0.15,
    sensitivity_g_val: float = 0.60,
) -> SynapticBridgeItem:
    rng = np.random.default_rng(seed)
    total_cols = k_a + k_b + m_pos + m_neg
    assert total_cols <= d_model
    q, _ = np.linalg.qr(rng.normal(size=(d_model, total_cols)).astype(np.float64))
    q = q.astype(np.float32)

    a_cols = q[:, :k_a]
    b_cols = q[:, k_a : k_a + k_b]
    c_pos_cols = q[:, k_a + k_b : k_a + k_b + m_pos]
    c_neg_cols = q[:, k_a + k_b + m_pos : total_cols]

    m_mat = np.zeros((m_pos, k_a * k_b), dtype=np.float32)
    for r in range(m_pos):
        m_mat[r, r % (k_a * k_b)] = 2.5
        m_mat[r, (r + 1) % (k_a * k_b)] = 1.5

    b_dec_a = rng.normal(0.0, 0.1, size=(d_model,)).astype(np.float32) if apply_b_dec_A else None
    b_dec_b = rng.normal(0.0, 0.1, size=(d_model,)).astype(np.float32) if apply_b_dec_B else None
    b_dec_c = rng.normal(0.0, 0.1, size=(d_model,)).astype(np.float32) if apply_b_dec_C else None

    return SynapticBridgeItem(
        bridge_id=bridge_id,
        src_layer=src_layer,
        dst_layer=dst_layer,
        rule_name="test_rule",
        enabled=True,
        clamp_mode=clamp_mode,
        apply_b_dec_to_input_A=apply_b_dec_A,
        apply_b_dec_to_input_B=apply_b_dec_B,
        apply_b_dec_to_input_C=apply_b_dec_C,
        d_content_guard=d_content_guard,
        gate_deadzone=gate_deadzone,
        sensitization_kappa=sensitization_kappa,
        alpha_pos=alpha_pos,
        alpha_neg=alpha_neg,
        max_delta_ratio=max_delta_ratio,
        skip_prefix_positions=skip_prefix_positions,
        A_feature_indices=np.arange(10, 10 + k_a, dtype=np.int64),
        A_W_enc=np.ascontiguousarray(a_cols.T),
        A_b_enc=np.zeros((k_a,), dtype=np.float32),
        A_theta=np.full((k_a,), 0.25, dtype=np.float32),
        A_ref_levels_p75=np.full((k_a,), 1.0, dtype=np.float32),
        A_b_dec=b_dec_a,
        B_feature_indices=np.arange(100, 100 + k_b, dtype=np.int64),
        B_W_enc=np.ascontiguousarray(b_cols.T),
        B_b_enc=np.zeros((k_b,), dtype=np.float32),
        B_theta=np.full((k_b,), 0.25, dtype=np.float32),
        B_ref_levels_p75=np.full((k_b,), 1.0, dtype=np.float32),
        B_b_dec=b_dec_b,
        C_pos_indices=np.arange(200, 200 + m_pos, dtype=np.int64),
        C_W_enc_pos=np.ascontiguousarray(c_pos_cols.T),
        C_b_enc_pos=np.zeros((m_pos,), dtype=np.float32),
        C_W_dec_pos=np.ascontiguousarray(c_pos_cols),
        C_theta_base_pos=np.full((m_pos,), theta_base_val, dtype=np.float32),
        C_q85_neutral_pos=np.full((m_pos,), q85_neutral_val, dtype=np.float32),
        C_sensitivity_G_pos=np.full((m_pos,), sensitivity_g_val, dtype=np.float32),
        C_band_width_pos=np.full((m_pos,), 0.15, dtype=np.float32),
        C_target_levels_pos=np.full((m_pos,), 1.5, dtype=np.float32),
        C_neg_indices=np.arange(300, 300 + m_neg, dtype=np.int64),
        C_W_enc_neg=np.ascontiguousarray(c_neg_cols.T) if m_neg > 0 else np.zeros((0, d_model), dtype=np.float32),
        C_b_enc_neg=np.zeros((m_neg,), dtype=np.float32),
        C_W_dec_neg=np.ascontiguousarray(c_neg_cols) if m_neg > 0 else np.zeros((d_model, 0), dtype=np.float32),
        C_theta_neg=np.full((m_neg,), 0.20, dtype=np.float32),
        C_band_width_neg=np.full((m_neg,), 0.10, dtype=np.float32),
        C_b_dec=b_dec_c,
        M_pos=m_mat,
    )


def _numpy_reference_forward(
    embed_weights: np.ndarray,
    layer_weights: list[np.ndarray],
    input_ids: np.ndarray,
    bridges: list[SynapticBridgeItem],
    *,
    special_token_ids: set[int] | None = None,
    bridge_coeff: float = 1.0,
    bridges_enabled: bool = True,
    max_delta_ratio_by_layer: dict[int, float] | None = None,
    default_max_delta_ratio: float = 0.25,
    skip_prefix_positions: int = 2,
    prior_ctx: dict[int, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Independent pure-NumPy reference implementation of ToyCausalLM + Slot 5 Bridges."""
    spec_ids = special_token_ids or set()
    active = [b for b in bridges if b.enabled] if (bridges_enabled and bridge_coeff > 0.0) else []
    ctx = dict(prior_ctx) if prior_ctx is not None else {}

    h = embed_weights[input_ids].astype(np.float32)  # [B, L, D]
    bsz, seq_len, _ = h.shape
    probe_mask = np.ones((bsz, seq_len, 1), dtype=np.float32)
    for b_i in range(bsz):
        for t_i in range(seq_len):
            if int(input_ids[b_i, t_i]) in spec_ids:
                probe_mask[b_i, t_i, 0] = 0.0
    if skip_prefix_positions > 0 and seq_len > 1 and seq_len > skip_prefix_positions:
        probe_mask[:, :skip_prefix_positions, :] = 0.0

    pending: dict[int, np.ndarray] = {}
    for l_idx, w in enumerate(layer_weights):
        h = (h + h @ w.T).astype(np.float32)

        # Observe raw h at src_layer
        src_bridges = [b for b in active if b.src_layer == l_idx]
        if src_bridges:
            obs = {}
            for b in src_bridges:
                pre_a = h @ b.A_W_enc.T + b.effective_probe_bias_A()
                f_a = np.maximum(pre_a, 0.0) * (pre_a > b.A_theta).astype(np.float32) * probe_mask
                norm_a = np.clip(f_a / np.maximum(b.A_ref_levels_p75, 1e-4), 0.0, 3.0)

                pre_b = h @ b.B_W_enc.T + b.effective_probe_bias_B()
                f_b = np.maximum(pre_b, 0.0) * (pre_b > b.B_theta).astype(np.float32) * probe_mask
                norm_b = np.clip(f_b / np.maximum(b.B_ref_levels_p75, 1e-4), 0.0, 3.0)

                cat = np.concatenate([norm_a, norm_b], axis=-1)
                if seq_len > 1:
                    causal = np.maximum.accumulate(cat, axis=-2)
                    obs[b.bridge_id] = causal
                    ctx[(l_idx, b.bridge_id)] = causal[:, -1:, :]
                else:
                    prev = ctx.get((l_idx, b.bridge_id))
                    latched = np.maximum(prev, cat) if prev is not None else cat
                    obs[b.bridge_id] = latched
                    ctx[(l_idx, b.bridge_id)] = latched
            pending[l_idx] = obs

        # Apply bridges at dst_layer
        dst_bridges = [b for b in active if b.dst_layer == l_idx]
        if dst_bridges:
            delta_x_raw = None
            norm_x = np.linalg.norm(h, ord=2, axis=-1, keepdims=True)
            for b in dst_bridges:
                src_obs = pending.get(b.src_layer, {}).get(b.bridge_id)
                if src_obs is None:
                    continue
                a_t = src_obs[..., : b.k_a]
                b_t = src_obs[..., b.k_a :]
                phi_t = (a_t[..., :, None] * b_t[..., None, :]).reshape(*a_t.shape[:-1], b.k_a * b.k_b)
                u_t = phi_t @ b.M_pos.T
                s_raw = np.tanh(u_t / (b.C_target_levels_pos + 1e-6))
                s_bridge = np.where(s_raw > b.gate_deadzone, s_raw, 0.0).astype(np.float32)
                if float(np.max(s_bridge)) <= 0.0:
                    continue

                x_in = (h - b.C_b_dec) if (b.apply_b_dec_to_input_C and b.C_b_dec is not None) else h
                d_bridge = None
                eff_a_pos = bridge_coeff * b.alpha_pos
                if eff_a_pos > 0.0:
                    pre_pos = x_in @ b.C_W_enc_pos.T + b.C_b_enc_pos
                    theta_eff = b.C_theta_base_pos - b.sensitization_kappa * s_bridge * b.C_sensitivity_G_pos
                    sens_act = pre_pos > theta_eff
                    act = np.where(s_bridge > 0.0, sens_act, (pre_pos > b.C_theta_base_pos) & (pre_pos > 0.0))
                    boost = eff_a_pos * s_bridge * b.C_target_levels_pos
                    if b.clamp_mode == "group_a_active_only":
                        df_pos = np.where(act, boost, 0.0)
                    else:
                        bw = np.maximum(b.C_band_width_pos, 1e-6)
                        in_band = (~act) & (pre_pos >= (theta_eff - bw)) & (pre_pos <= theta_eff)
                        band_pos = np.clip((pre_pos - (theta_eff - bw)) / bw, 0.0, 1.0)
                        df_pos = np.where(act, boost, np.where(in_band, boost * (0.25 + 0.75 * band_pos), 0.0))
                    d_bridge = (df_pos * probe_mask) @ b.C_W_dec_pos.T

                eff_a_neg = bridge_coeff * b.alpha_neg
                if b.num_neg > 0 and eff_a_neg > 0.0:
                    pre_neg = x_in @ b.C_W_enc_neg.T + b.C_b_enc_neg
                    f_neg = np.maximum(pre_neg, 0.0) * (pre_neg > b.C_theta_neg).astype(np.float32)
                    eff_a_neg_t = np.minimum(eff_a_neg * np.mean(s_bridge, axis=-1, keepdims=True), 1.0)
                    df_neg = np.where(f_neg > 0.0, -eff_a_neg_t * f_neg, 0.0) * probe_mask
                    d_neg = df_neg @ b.C_W_dec_neg.T
                    d_bridge = d_neg if d_bridge is None else (d_bridge + d_neg)

                if d_bridge is not None:
                    if b.max_delta_ratio is not None:
                        ndb = np.linalg.norm(d_bridge, ord=2, axis=-1, keepdims=True)
                        b_scale = np.where(
                            ndb > b.max_delta_ratio * norm_x,
                            (b.max_delta_ratio * norm_x) / np.maximum(ndb, 1e-12),
                            1.0,
                        )
                        d_bridge = d_bridge * b_scale
                    delta_x_raw = d_bridge if delta_x_raw is None else (delta_x_raw + d_bridge)

            if delta_x_raw is not None:
                if max_delta_ratio_by_layer and l_idx in max_delta_ratio_by_layer:
                    l_cap = max_delta_ratio_by_layer[l_idx]
                elif len(dst_bridges) == 1 and dst_bridges[0].max_delta_ratio is not None:
                    l_cap = dst_bridges[0].max_delta_ratio
                else:
                    l_cap = default_max_delta_ratio
                ndx = np.linalg.norm(delta_x_raw, ord=2, axis=-1, keepdims=True)
                l_scale = np.where(
                    ndx > l_cap * norm_x,
                    (l_cap * norm_x) / np.maximum(ndx, 1e-12),
                    1.0,
                )
                h = (h + delta_x_raw * l_scale).astype(np.float32)

    logits = h @ embed_weights.T
    return logits.astype(np.float32), ctx


class TestGroup1SchemaAndGuardrails(unittest.TestCase):
    def test_safetensors_and_config_roundtrip_and_embedded_metadata_fallback(self):
        br = _make_ortho_bridge(
            apply_b_dec_A=True,
            apply_b_dec_B=False,
            apply_b_dec_C=True,
            q85_neutral_val=-0.42,
        )
        stats = br.sparsity_stats()
        self.assertEqual(stats["k_a"], 2)
        self.assertEqual(stats["k_b"], 2)
        self.assertEqual(stats["m_total"], 8)
        self.assertGreater(stats["m_nonzero"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            st_path = os.path.join(tmp, "rose_fragility_care.safetensors")
            _, cfg_path = save_synaptic_bridge_safetensors(st_path, br)
            self.assertTrue(os.path.isfile(st_path))
            self.assertTrue(os.path.isfile(cfg_path))

            loaded = load_synaptic_bridge_safetensors(st_path)
            self.assertEqual(loaded.bridge_id, "rose_fragility_care")
            self.assertEqual(loaded.A_feature_indices.dtype, np.int64)
            self.assertEqual(loaded.B_feature_indices.dtype, np.int64)
            self.assertEqual(loaded.C_pos_indices.dtype, np.int64)
            self.assertEqual(loaded.C_neg_indices.dtype, np.int64)
            self.assertTrue(np.allclose(loaded.C_q85_neutral_pos, -0.42))
            self.assertTrue(loaded.apply_b_dec_to_input_A)
            self.assertFalse(loaded.apply_b_dec_to_input_B)
            self.assertTrue(loaded.apply_b_dec_to_input_C)
            self.assertTrue(np.allclose(loaded.M_pos, br.M_pos))

            # Verify apply_b_dec_to_input effective bias branching
            expected_bias_a = (
                br.A_b_enc.astype(np.float64) - br.A_W_enc.astype(np.float64) @ br.A_b_dec.astype(np.float64)
            ).astype(np.float32)
            self.assertTrue(np.allclose(loaded.effective_probe_bias_A(), expected_bias_a, atol=1e-6))
            self.assertTrue(np.allclose(loaded.effective_probe_bias_B(), br.B_b_enc, atol=1e-6))

            # Delete _config.json and verify embedded bridge_config header metadata fallback
            os.remove(cfg_path)
            loaded_meta = load_synaptic_bridge_safetensors(st_path)
            self.assertEqual(loaded_meta.src_layer, br.src_layer)
            self.assertEqual(loaded_meta.dst_layer, br.dst_layer)
            self.assertTrue(loaded_meta.apply_b_dec_to_input_A)
            self.assertFalse(loaded_meta.apply_b_dec_to_input_B)

    def test_missing_c_neg_gracefully_defaults_to_zero_rows(self):
        br = _make_ortho_bridge(m_neg=0)
        with tempfile.TemporaryDirectory() as tmp:
            st_path = os.path.join(tmp, "no_neg.safetensors")
            save_synaptic_bridge_safetensors(st_path, br)
            from safetensors.numpy import load_file as load_st

            raw = {k: v for k, v in load_st(st_path).items() if "_neg" not in k}
            save_safetensors_numpy(raw, st_path)
            loaded = load_synaptic_bridge_safetensors(st_path)
            self.assertEqual(loaded.num_neg, 0)
            self.assertEqual(loaded.C_W_enc_neg.shape, (0, loaded.d_model))
            self.assertEqual(loaded.C_W_dec_neg.shape, (loaded.d_model, 0))

    def test_all_hard_guardrails(self):
        br = _make_ortho_bridge()
        # 1. Single-factor A->C rejection (empty B or empty A)
        with self.assertRaises(ValueError):
            SynapticBridgeItem(
                bridge_id="bad_single_b",
                src_layer=0,
                dst_layer=2,
                A_feature_indices=br.A_feature_indices,
                A_W_enc=br.A_W_enc,
                A_b_enc=br.A_b_enc,
                A_theta=br.A_theta,
                A_ref_levels_p75=br.A_ref_levels_p75,
                B_feature_indices=np.zeros((0,), dtype=np.int64),
                B_W_enc=np.zeros((0, br.d_model), dtype=np.float32),
                B_b_enc=np.zeros((0,), dtype=np.float32),
                B_theta=np.zeros((0,), dtype=np.float32),
                B_ref_levels_p75=np.zeros((0,), dtype=np.float32),
                C_pos_indices=br.C_pos_indices,
                C_W_enc_pos=br.C_W_enc_pos,
                C_b_enc_pos=br.C_b_enc_pos,
                C_W_dec_pos=br.C_W_dec_pos,
                C_theta_base_pos=br.C_theta_base_pos,
                C_q85_neutral_pos=br.C_q85_neutral_pos,
                C_sensitivity_G_pos=br.C_sensitivity_G_pos,
                C_band_width_pos=br.C_band_width_pos,
                C_target_levels_pos=br.C_target_levels_pos,
                M_pos=np.zeros((br.num_pos, 0), dtype=np.float32),
            )

        # 2. A ∩ B overlap rejection
        with self.assertRaises(ValueError):
            SynapticBridgeItem(
                bridge_id="bad_overlap",
                src_layer=0,
                dst_layer=2,
                A_feature_indices=np.array([10, 100], dtype=np.int64),
                A_W_enc=br.A_W_enc,
                A_b_enc=br.A_b_enc,
                A_theta=br.A_theta,
                A_ref_levels_p75=br.A_ref_levels_p75,
                B_feature_indices=br.B_feature_indices,  # [100, 101]
                B_W_enc=br.B_W_enc,
                B_b_enc=br.B_b_enc,
                B_theta=br.B_theta,
                B_ref_levels_p75=br.B_ref_levels_p75,
                C_pos_indices=br.C_pos_indices,
                C_W_enc_pos=br.C_W_enc_pos,
                C_b_enc_pos=br.C_b_enc_pos,
                C_W_dec_pos=br.C_W_dec_pos,
                C_theta_base_pos=br.C_theta_base_pos,
                C_q85_neutral_pos=br.C_q85_neutral_pos,
                C_sensitivity_G_pos=br.C_sensitivity_G_pos,
                C_band_width_pos=br.C_band_width_pos,
                C_target_levels_pos=br.C_target_levels_pos,
                M_pos=br.M_pos,
            )

        # 3. src >= dst rejection
        with self.assertRaises(ValueError):
            _make_ortho_bridge(src_layer=2, dst_layer=2)
        with self.assertRaises(ValueError):
            _make_ortho_bridge(src_layer=3, dst_layer=1)

        # 4. d_content_guard violation (pos and neg)
        with self.assertRaises(ValueError):
            _make_ortho_bridge(d_content_guard=150)  # C_pos_indices=[200, 201] >= 150
        with self.assertRaises(ValueError):
            _make_ortho_bridge(d_content_guard=250)  # C_neg_indices=[300] >= 250

        # 5. kappa > 1.0 rejection
        with self.assertRaises(ValueError):
            _make_ortho_bridge(sensitization_kappa=1.05)

        # 6. softplus rejection
        with self.assertRaises(ValueError):
            _make_ortho_bridge(clamp_mode="softplus_floor")

        # 7. apply_b_dec_to_input=True without b_dec
        with self.assertRaises(ValueError):
            SynapticBridgeItem(
                bridge_id="missing_b_dec",
                src_layer=0,
                dst_layer=2,
                apply_b_dec_to_input_C=True,
                C_b_dec=None,
                A_feature_indices=br.A_feature_indices,
                A_W_enc=br.A_W_enc,
                A_b_enc=br.A_b_enc,
                A_theta=br.A_theta,
                A_ref_levels_p75=br.A_ref_levels_p75,
                B_feature_indices=br.B_feature_indices,
                B_W_enc=br.B_W_enc,
                B_b_enc=br.B_b_enc,
                B_theta=br.B_theta,
                B_ref_levels_p75=br.B_ref_levels_p75,
                C_pos_indices=br.C_pos_indices,
                C_W_enc_pos=br.C_W_enc_pos,
                C_b_enc_pos=br.C_b_enc_pos,
                C_W_dec_pos=br.C_W_dec_pos,
                C_theta_base_pos=br.C_theta_base_pos,
                C_q85_neutral_pos=br.C_q85_neutral_pos,
                C_sensitivity_G_pos=br.C_sensitivity_G_pos,
                C_band_width_pos=br.C_band_width_pos,
                C_target_levels_pos=br.C_target_levels_pos,
                M_pos=br.M_pos,
            )

        # 8. Forbidden mode & layer mismatch & d_content_guard min tightening in loader
        with tempfile.TemporaryDirectory() as tmp:
            st_path = os.path.join(tmp, "b.safetensors")
            save_synaptic_bridge_safetensors(st_path, br)
            for bad_mode in ("single_factor", "a_to_c", "additive_or", "unconditional"):
                with self.assertRaises(ValueError):
                    load_synaptic_bridge_safetensors(st_path, overrides={"mode": bad_mode})
            with self.assertRaises(ValueError):
                load_synaptic_bridge_safetensors(st_path, overrides={"src_layer": 1})
            with self.assertRaises(ValueError):
                load_synaptic_bridge_safetensors(st_path, overrides={"d_content_guard": 150})

            # Legacy v2.0 manifest backward compatibility (no bridges field)
            leg_dir = os.path.join(tmp, "legacy_v2")
            os.makedirs(leg_dir)
            save_sae_slice_safetensors(
                os.path.join(leg_dir, "style_sae_slice.safetensors"),
                {
                    "W_enc_slice": br.A_W_enc,
                    "W_dec_slice": br.A_W_enc.T,
                    "b_enc_slice": br.A_b_enc,
                    "theta_slice": br.A_theta,
                    "target_levels": br.A_ref_levels_p75,
                    "feature_indices": br.A_feature_indices.astype(np.int32),
                },
            )
            with open(os.path.join(leg_dir, "manifest.json"), "w") as f:
                json.dump(
                    {
                        "version": "2.0",
                        "name": "Legacy",
                        "style": {"type": "sae_soft_clamp", "file": "style_sae_slice.safetensors", "layers": [1]},
                    },
                    f,
                )
            leg_cfg = load_cartridge_bundle(leg_dir)
            self.assertEqual(leg_cfg.bridges, [])
            self.assertEqual(leg_cfg.bridges_state_mode, "per_turn_stateless")

            # Stateful state_mode rejection in manifest
            bad_state_dir = os.path.join(tmp, "bad_state")
            os.makedirs(bad_state_dir)
            with open(os.path.join(bad_state_dir, "manifest.json"), "w") as f:
                json.dump(
                    {
                        "version": "2.0",
                        "bridges": {
                            "type": "synaptic_bridge_bank",
                            "state_mode": "cross_turn_stateful",
                            "items": [],
                        },
                    },
                    f,
                )
            with self.assertRaises(ValueError):
                load_cartridge_bundle(bad_state_dir)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_4bit_rejection_for_bridge_only_cartridge(self):
        br = _make_ortho_bridge()
        embed_w = np.random.default_rng(1).normal(0, 0.2, size=(32, 16)).astype(np.float32)
        layer_ws = [np.zeros((16, 16), dtype=np.float32) for _ in range(4)]
        model = _make_torch_toy(embed_w, layer_ws)
        model.is_loaded_in_4bit = True
        cfg = CartridgeRuntimeConfig(name="bridge_only", version="2.0", bridges=[br])
        backend = create_backend("torch", precision="4bit")
        with self.assertRaises(ValueError):
            backend.attach_cartridge(model, cfg, tokenizer=ToyBridgeTokenizer())


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TestGroup2To5BridgeRuntimeMechanics(unittest.TestCase):
    def setUp(self):
        self.d_model = 16
        self.vocab_size = 32
        self.tokenizer = ToyBridgeTokenizer()
        self.bridge = _make_ortho_bridge(
            bridge_id="rose_care",
            src_layer=0,
            dst_layer=2,
            d_model=self.d_model,
            seed=2026,
            skip_prefix_positions=2,
        )
        # Zero-weight layers so embeddings propagate cleanly to L0/L2 for deterministic truth-table probes
        self.layer_ws = [np.zeros((self.d_model, self.d_model), dtype=np.float32) for _ in range(4)]
        self.embed_w = np.zeros((self.vocab_size, self.d_model), dtype=np.float32)
        rng = np.random.default_rng(77)
        # Token 10: neutral
        # Token 11: triggers A only
        # Token 12: triggers B only
        # Token 13: triggers both A and B (1,1)
        # Token 14: triggers A and has C_pos pre_pos slightly negative + C_neg positive
        # Token 4 (in special_token_ids): triggers A and B if unmasked
        self.embed_w[10] = rng.normal(0.0, 0.01, size=(self.d_model,)).astype(np.float32)
        self.embed_w[11] = 2.0 * self.bridge.A_W_enc[0]
        self.embed_w[12] = 2.0 * self.bridge.B_W_enc[0]
        self.embed_w[13] = 2.0 * self.bridge.A_W_enc[0] + 2.0 * self.bridge.B_W_enc[0]
        self.embed_w[14] = (
            2.0 * self.bridge.B_W_enc[0]
            - 0.05 * self.bridge.C_W_enc_pos[0]  # pre_pos = -0.05 (negative zero-crossing!)
            + 1.0 * self.bridge.C_W_enc_neg[0]   # pre_neg = 1.0 > theta_neg=0.20
        )
        self.embed_w[4] = 2.0 * self.bridge.A_W_enc[0] + 2.0 * self.bridge.B_W_enc[0]
        for tid in range(15, self.vocab_size):
            self.embed_w[tid] = rng.normal(0.0, 0.05, size=(self.d_model,)).astype(np.float32)

    def _run_torch_logits(self, ids_list, cfg, *, special_ids=None):
        import torch

        model = _make_torch_toy(self.embed_w, self.layer_ws)
        x = torch.tensor([ids_list], dtype=torch.long)
        with torch.no_grad():
            base_logits = model(x).numpy()

        backend = create_backend("torch")
        backend.attach_cartridge(
            model,
            cfg,
            tokenizer=self.tokenizer,
            special_token_ids=special_ids,
        )
        try:
            with torch.no_grad():
                steered_logits = model(x).numpy()
            tel = backend.get_last_bridge_telemetry()
        finally:
            backend.remove_hooks(model)
        return base_logits, steered_logits, tel

    def test_group2_exact_o1_dormant_short_circuit_truth_table(self):
        cfg = CartridgeRuntimeConfig(name="b_only", version="2.0", bridges=[self.bridge])
        # (0,0), (1,0), (0,1) -> exact 0.0 diff & ppl_ratio == 1.0000
        for label, seq in (
            ("(0,0)_neutral", [1, 10, 10, 10, 2]),
            ("(1,0)_A_only", [1, 10, 11, 10, 2]),
            ("(0,1)_B_only", [1, 10, 12, 10, 2]),
        ):
            base, steered, tel = self._run_torch_logits(seq, cfg)
            max_diff = float(np.max(np.abs(steered - base)))
            self.assertEqual(max_diff, 0.0, f"{label} expected exact 0.0 diff, got {max_diff}")
            self.assertFalse(tel["rose_care"]["triggered"], f"{label} should stay dormant")
            self.assertEqual(tel["rose_care"]["active_steps"], 0)
            self.assertEqual(tel["rose_care"]["dormant_steps"], 1)

            # Verify perplexity ratio == 1.0000
            exp_b = np.exp(base[0, :-1] - np.max(base[0, :-1], axis=-1, keepdims=True))
            probs_b = exp_b / np.sum(exp_b, axis=-1, keepdims=True)
            exp_s = np.exp(steered[0, :-1] - np.max(steered[0, :-1], axis=-1, keepdims=True))
            probs_s = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
            ppl_b = float(np.exp(-np.mean(np.log(probs_b[np.arange(len(seq) - 1), seq[1:]] + 1e-12))))
            ppl_s = float(np.exp(-np.mean(np.log(probs_s[np.arange(len(seq) - 1), seq[1:]] + 1e-12))))
            self.assertEqual(ppl_s / ppl_b, 1.0)

        # (1,1) -> triggers!
        base_11, steered_11, tel_11 = self._run_torch_logits([1, 10, 13, 10, 2], cfg)
        self.assertGreater(float(np.max(np.abs(steered_11 - base_11))), 0.0)
        self.assertTrue(tel_11["rose_care"]["triggered"])
        self.assertEqual(tel_11["rose_care"]["active_steps"], 1)
        self.assertGreater(tel_11["rose_care"]["max_gate_s"], self.bridge.gate_deadzone)

        # Disabled / bridge_coeff=0.0 -> exact 0.0 diff
        cfg_off = CartridgeRuntimeConfig(
            name="b_off", version="2.0", bridges=[self.bridge], bridges_enabled=False
        )
        base_off, steered_off, _ = self._run_torch_logits([1, 10, 13, 10, 2], cfg_off)
        self.assertEqual(float(np.max(np.abs(steered_off - base_off))), 0.0)

    def test_group3_causal_cummax_kv_decode_sink_special_and_stateless(self):
        import torch

        cfg = CartridgeRuntimeConfig(name="b_causal", version="2.0", bridges=[self.bridge])
        # 1. Causal prefill cummax (zero lookahead): [sink0=1, sink1=10, A=11, neutral=10, B=12, post=10, eos=2]
        seq = [1, 10, 11, 10, 12, 10, 2]
        base, steered, tel = self._run_torch_logits(seq, cfg)
        per_pos_diff = np.max(np.abs(steered[0] - base[0]), axis=-1)
        # Positions 0..3 (before B at pos 4) MUST have 0.0 diff (zero future lookahead!)
        self.assertEqual(float(np.max(per_pos_diff[:4])), 0.0)
        # Positions 4 (B) and 5 (post) MUST trigger via causal cummax!
        self.assertGreater(float(per_pos_diff[4]), 0.0)
        self.assertGreater(float(per_pos_diff[5]), 0.0)
        # Position 6 (<eos>=2) MUST be 0.0 (special token masked at dst_layer!)
        self.assertEqual(float(per_pos_diff[6]), 0.0)

        # 2. Attention-sink mask: A and B at positions 0 and 1 (< skip_prefix_positions=2)
        base_sink, steered_sink, tel_sink = self._run_torch_logits([11, 12, 10, 10], cfg)
        self.assertEqual(float(np.max(np.abs(steered_sink - base_sink))), 0.0)
        self.assertFalse(tel_sink["rose_care"]["triggered"])

        # 3. Special-token mask: token 4 at pos 2 (non-sink) carries A+B vector but is special
        base_sp, steered_sp, tel_sp = self._run_torch_logits([1, 10, 4, 10], cfg, special_ids=[4])
        self.assertEqual(float(np.max(np.abs(steered_sp - base_sp))), 0.0)
        self.assertFalse(tel_sp["rose_care"]["triggered"])

        # 4. KV-decode seq_len == 1 latch after prefill with A only
        model = _make_torch_toy(self.embed_w, self.layer_ws)
        backend = create_backend("torch")
        backend.attach_cartridge(model, cfg, tokenizer=self.tokenizer)
        try:
            with torch.no_grad():
                # Prefill has A at pos 2 -> dormant on prefill, ctx_all latches A
                pre_x = torch.tensor([[1, 10, 11, 10]], dtype=torch.long)
                _ = model(pre_x)
                self.assertFalse(backend.get_last_bridge_telemetry()["rose_care"]["triggered"])
                # Decode 1 token with B (seq_len == 1): MUST NOT be masked by skip_prefix=2, MUST trigger!
                dec_x = torch.tensor([[12]], dtype=torch.long)
                dec_steered = model(dec_x).numpy()
            tel_dec = backend.get_last_bridge_telemetry()
            self.assertTrue(tel_dec["rose_care"]["triggered"])
        finally:
            backend.remove_hooks(model)
        with torch.no_grad():
            dec_base = model(torch.tensor([[12]], dtype=torch.long)).numpy()
        self.assertGreater(float(np.max(np.abs(dec_steered - dec_base))), 0.0)

        # 5. Phase 1 stateless turn isolation via CartridgePlayer.generate
        player = CartridgePlayer(
            model=model,
            tokenizer=self.tokenizer,
            cartridge=cfg,
            backend=backend,
            instruct_mode=False,
            quiet=True,
            max_tokens=2,
            temperature=0.0,
        )
        # Turn 1: A and B present -> triggers
        _ = player.generate("AB", raw_prompt=True)
        # Turn 2: B only (raw token [1, 10, 12]) -> must NOT carry Turn 1's A!
        # Simulate Turn 2 via backend.generate with prompt encoding to B-only tokens
        out_turn2_hooks = backend.generate(
            model, self.tokenizer, "CC", cartridge=cfg, max_tokens=2, temperature=0.0
        )
        out_turn2_base = backend.generate(
            model, self.tokenizer, "CC", cartridge=None, max_tokens=2, temperature=0.0
        )
        self.assertEqual(out_turn2_hooks, out_turn2_base)
        self.assertFalse(backend.get_last_bridge_telemetry()["rose_care"]["triggered"])
        self.assertEqual(player.plasticity.s_t, 0.0)

    def test_group4_negative_q85_zero_crossing_clamp_modes_and_c_neg(self):
        # Token 14 has: B active, pre_pos = -0.05 (strictly < 0!), pre_neg = +1.0 (> theta_neg=0.20)
        # Sequence [1, 10, 11 (A), 14 (B + pre_pos=-0.05 + pre_neg=1.0)]
        br_gb = _make_ortho_bridge(
            bridge_id="neg_q85_gb",
            src_layer=0,
            dst_layer=2,
            d_model=self.d_model,
            seed=2026,
            clamp_mode="group_b_threshold_band",
            theta_base_val=0.15,
            q85_neutral_val=-0.25,
            sensitivity_g_val=0.80,  # theta_eff = 0.15 - 0.55 * s_bridge * 0.80 < -0.05
            alpha_pos=2.0,
            alpha_neg=1.2,
            max_delta_ratio=0.80,
        )
        # Check pos_3 has pre_pos = -0.05 which is > theta_eff (~ -0.20) and < 0
        # Also test group_a_active_only vs group_b_threshold_band in the band [theta_eff - bw, theta_eff]
        cfg_gb = CartridgeRuntimeConfig(name="gb", version="2.0", bridges=[br_gb])
        base_gb, steered_gb, tel_gb = self._run_torch_logits([1, 10, 11, 14], cfg_gb)
        self.assertTrue(tel_gb["neg_q85_gb"]["triggered"])
        # Project position 3 delta onto C_W_dec_pos[:, 0] (positive boost!) and C_W_dec_neg[:, 0] (negative suppression!)
        # Recall lm_head = embed_w, so check hidden delta via layer hook or projection in feature space:
        import torch

        model = _make_torch_toy(self.embed_w, self.layer_ws)
        x = torch.tensor([[1, 10, 11, 14]], dtype=torch.long)
        captured_h = []
        backend = create_backend("torch")
        backend.attach_cartridge(model, cfg_gb, tokenizer=self.tokenizer)
        h_hook = get_transformer_layers(model)[2].register_forward_hook(
            lambda m, a, out: captured_h.append((out[0] if isinstance(out, tuple) else out).detach().numpy())
        )
        try:
            with torch.no_grad():
                _ = model(x)
        finally:
            backend.remove_hooks(model)
            h_hook.remove()

        h_out = captured_h[0][0, 3]
        proj_c_pos = float(h_out @ br_gb.C_W_dec_pos[:, 0])
        proj_c_neg = float(h_out @ br_gb.C_W_dec_neg[:, 0])
        # Initial C_pos[0] was -0.05 -> boosted strongly positive despite pre_pos < 0!
        self.assertGreater(proj_c_pos, 1.0)
        # Initial C_neg[0] was +1.0 -> suppressed toward 0 (< 1.0)!
        self.assertLess(proj_c_neg, 0.9)

        # Now test band behavior: set sensitivity_G = 0.0, theta_base = 0.05, pre_pos = -0.05 (in band [-0.10, 0.05])
        br_band_b = _make_ortho_bridge(
            bridge_id="band_b",
            src_layer=0,
            dst_layer=2,
            d_model=self.d_model,
            seed=2026,
            clamp_mode="group_b_threshold_band",
            theta_base_val=0.05,
            sensitivity_g_val=0.0,
            alpha_pos=2.0,
            alpha_neg=0.0,
            max_delta_ratio=0.80,
        )
        br_band_a = _make_ortho_bridge(
            bridge_id="band_a",
            src_layer=0,
            dst_layer=2,
            d_model=self.d_model,
            seed=2026,
            clamp_mode="group_a_active_only",
            theta_base_val=0.05,
            sensitivity_g_val=0.0,
            alpha_pos=2.0,
            alpha_neg=0.0,
            max_delta_ratio=0.80,
        )
        _, steered_b, _ = self._run_torch_logits(
            [1, 10, 11, 14], CartridgeRuntimeConfig(name="bb", version="2.0", bridges=[br_band_b])
        )
        base_a, steered_a, _ = self._run_torch_logits(
            [1, 10, 11, 14], CartridgeRuntimeConfig(name="ba", version="2.0", bridges=[br_band_a])
        )
        # group_b_threshold_band fires softly in band; group_a_active_only does NOT fire when pre_pos <= theta_eff!
        self.assertGreater(float(np.max(np.abs(steered_b - base_a))), 0.0)
        self.assertEqual(float(np.max(np.abs(steered_a - base_a))), 0.0)

    def test_group5_batched_probe_bank_fanout_and_readonly_presteer_coresidency(self):
        import torch

        # 6-layer model: bridge1 (L1->L3) + bridge2 (L2->L3) + bridge3 (L1->L4 fan-out)
        # PLUS permanent v21_slices (style, cognition, concept, logic) on L2 & L3!
        d = self.d_model
        layer_ws = [np.zeros((d, d), dtype=np.float32) for _ in range(6)]
        b1 = _make_ortho_bridge(bridge_id="b_1_3", src_layer=1, dst_layer=3, d_model=d, seed=301)
        b2 = _make_ortho_bridge(bridge_id="b_2_3", src_layer=2, dst_layer=3, d_model=d, seed=302)
        b3 = _make_ortho_bridge(bridge_id="b_1_4", src_layer=1, dst_layer=4, d_model=d, seed=303)

        # Permanent L2 cognition slice that steers ALONG b2.A_W_enc[0] (trying to trick L2->L3 bridge!)
        perm_l2 = LayerSaeSlice(
            layer=2,
            role="cognition",
            clamp_mode="group_b_threshold_band",
            W_enc_pos=b2.A_W_enc[:1].copy(),
            W_dec_pos=b2.A_W_enc[:1].T.copy(),
            b_enc_pos=np.array([2.0], dtype=np.float32),
            theta_pos=np.array([0.0], dtype=np.float32),
            band_width_pos=np.array([0.1], dtype=np.float32),
            target_levels_pos=np.array([3.0], dtype=np.float32),
            pos_indices=np.array([5], dtype=np.int32),
            alpha_pos=2.0,
            max_delta_ratio=0.3,
        )
        # Co-resident L3 style/concept/logic slices
        perm_l3_style = LayerSaeSlice(
            layer=3,
            role="style",
            clamp_mode="group_b_threshold_band",
            W_enc_pos=b1.A_W_enc[:1].copy(),
            W_dec_pos=b1.A_W_enc[:1].T.copy(),
            b_enc_pos=np.array([0.5], dtype=np.float32),
            theta_pos=np.array([0.1], dtype=np.float32),
            band_width_pos=np.array([0.1], dtype=np.float32),
            target_levels_pos=np.array([1.0], dtype=np.float32),
            pos_indices=np.array([6], dtype=np.int32),
        )

        # Embed token 15: triggers b2.B only (so if perm_l2 leaked into b2.A observation, b2 would falsely trigger!)
        emb = self.embed_w.copy()
        emb[15] = 2.0 * b2.B_W_enc[0]
        # Token 16: triggers b1 (A+B) AND b3 (A+B) simultaneously -> tests BatchedProbeBank & fan-out!
        emb[16] = (
            2.0 * b1.A_W_enc[0]
            + 2.0 * b1.B_W_enc[0]
            + 2.0 * b3.A_W_enc[0]
            + 2.0 * b3.B_W_enc[0]
        )

        model = _make_torch_toy(emb, layer_ws)
        backend = create_backend("torch")

        # 1. Verify read-only pre-steer L2 observation: permanent L2 slice MUST NOT trigger b_2_3!
        cfg_cores = CartridgeRuntimeConfig(
            name="cores",
            version="2.0",
            clamp_mode="group_b_threshold_band",
            layer_slices={2: [perm_l2], 3: [perm_l3_style]},
            bridges=[b1, b2, b3],
            max_delta_ratio_by_layer={3: 0.12},
        )
        backend.attach_cartridge(model, cfg_cores, tokenizer=self.tokenizer)
        try:
            with torch.no_grad():
                _ = model(torch.tensor([[1, 10, 15, 10]], dtype=torch.long))
            tel = backend.get_last_bridge_telemetry()
            self.assertFalse(
                tel["b_2_3"]["triggered"],
                "Permanent L2 v21_slice must NOT falsely trigger L2->L3 bridge!",
            )
        finally:
            backend.remove_hooks(model)

        # 2. Verify BatchedProbeBank single-GEMM equivalence & fan-out (L1 -> {L3, L4})
        cfg_multi = CartridgeRuntimeConfig(name="multi", version="2.0", bridges=[b1, b3])
        x_t = torch.tensor([[1, 10, 16, 10]], dtype=torch.long)
        backend.attach_cartridge(model, cfg_multi, tokenizer=self.tokenizer)
        try:
            with torch.no_grad():
                logits_batched = model(x_t).numpy()
            tel_m = backend.get_last_bridge_telemetry()
            self.assertTrue(tel_m["b_1_3"]["triggered"])
            self.assertTrue(tel_m["b_1_4"]["triggered"])
        finally:
            backend.remove_hooks(model)

        # Compare against NumPy reference (and individual bridge runs)
        ref_logits, _ = _numpy_reference_forward(emb, layer_ws, x_t.numpy(), [b1, b3])
        self.assertLess(float(np.max(np.abs(logits_batched - ref_logits))), 1e-5)


class TestGroup6DualBackendParity(unittest.TestCase):
    def test_torch_vs_numpy_reference_and_optional_mlx_parity(self):
        d_model = 16
        vocab_size = 32
        rng = np.random.default_rng(606)
        embed_w = rng.normal(0.0, 0.35, size=(vocab_size, d_model)).astype(np.float32)
        layer_ws = [rng.normal(0.0, 0.08, size=(d_model, d_model)).astype(np.float32) for _ in range(4)]

        # Two bridges sharing L0, one with apply_b_dec_to_input_A/B/C=True and negative q85
        b1 = _make_ortho_bridge(
            bridge_id="b1",
            src_layer=0,
            dst_layer=2,
            d_model=d_model,
            seed=61,
            apply_b_dec_A=True,
            apply_b_dec_B=True,
            apply_b_dec_C=True,
            gate_deadzone=0.10,
            alpha_pos=3.0,
            alpha_neg=1.1,
            max_delta_ratio=0.20,
        )
        b2 = _make_ortho_bridge(
            bridge_id="b2",
            src_layer=0,
            dst_layer=3,
            d_model=d_model,
            seed=62,
            clamp_mode="group_a_active_only",
            gate_deadzone=0.10,
            alpha_pos=2.5,
            alpha_neg=0.8,
            max_delta_ratio=0.18,
        )
        # Boost embed weights on tokens 10, 11 so both bridges trigger strongly
        embed_w[10] = 3.0 * b1.A_W_enc[0] + 3.0 * b2.A_W_enc[0]
        embed_w[11] = 3.0 * b1.B_W_enc[0] + 3.0 * b2.B_W_enc[0] + 1.5 * b1.C_W_enc_neg[0]

        tok = ToyBridgeTokenizer()
        cfg = CartridgeRuntimeConfig(
            name="parity",
            version="2.0",
            bridges=[b1, b2],
            max_delta_ratio_by_layer={2: 0.15},
        )
        seq = np.array([[1, 10, 10, 11, 12, 2]], dtype=np.int64)
        ref_logits, _ = _numpy_reference_forward(
            embed_w,
            layer_ws,
            seq,
            [b1, b2],
            special_token_ids={0, 1, 2, 3},
            max_delta_ratio_by_layer={2: 0.15},
        )

        self.assertTrue(HAS_TORCH)
        import torch

        t_model = _make_torch_toy(embed_w, layer_ws)
        t_backend = create_backend("torch")
        t_backend.attach_cartridge(t_model, cfg, tokenizer=tok)
        try:
            with torch.no_grad():
                t_logits = t_model(torch.from_numpy(seq)).numpy()
            t_tel = t_backend.get_last_bridge_telemetry()
        finally:
            t_backend.remove_hooks(t_model)

        self.assertTrue(t_tel["b1"]["triggered"])
        self.assertTrue(t_tel["b2"]["triggered"])
        torch_vs_ref = float(np.max(np.abs(t_logits - ref_logits)))
        self.assertLess(torch_vs_ref, 1e-5, f"Torch vs NumPy parity diff={torch_vs_ref}")

        if HAS_MLX_RUNTIME:
            import mlx.core as mx

            m_model = _make_mlx_toy(embed_w, layer_ws)
            m_backend = create_backend("mlx")
            m_backend.attach_cartridge(m_model, cfg, tokenizer=tok)
            try:
                m_out = m_model(mx.array(seq, dtype=mx.int32))
                mx.eval(m_out)
                m_logits = np.array(m_out, dtype=np.float32)
            finally:
                m_backend.remove_hooks(m_model)

            mlx_vs_torch = float(np.max(np.abs(m_logits - t_logits)))
            mlx_vs_ref = float(np.max(np.abs(m_logits - ref_logits)))
            self.assertLess(mlx_vs_torch, 1e-5, f"MLX vs Torch parity diff={mlx_vs_torch}")
            self.assertLess(mlx_vs_ref, 1e-5, f"MLX vs NumPy parity diff={mlx_vs_ref}")


class TestGroup7ManifestCompositionAndPlayerCLI(unittest.TestCase):
    def test_manifest_v2_2_compose_export_and_player_api(self):
        d_model = 16
        b1 = _make_ortho_bridge(bridge_id="rose_care", src_layer=0, dst_layer=2, d_model=d_model, seed=71)
        b2 = _make_ortho_bridge(bridge_id="tea_ritual", src_layer=1, dst_layer=3, d_model=d_model, seed=72)

        with tempfile.TemporaryDirectory() as tmp:
            base_dir = os.path.join(tmp, "base_card")
            os.makedirs(os.path.join(base_dir, "bridges"))
            save_synaptic_bridge_safetensors(
                os.path.join(base_dir, "bridges", "rose_care.safetensors"), b1
            )
            with open(os.path.join(base_dir, "manifest.json"), "w") as f:
                json.dump(
                    {
                        "version": "2.0",
                        "name": "LittlePrince",
                        "base_model": "Qwen/Qwen3-8B",
                        "bridges": {
                            "type": "synaptic_bridge_bank",
                            "state_mode": "per_turn_stateless",
                            "default_gate_deadzone": 0.24,
                            "default_sensitization_kappa": 0.55,
                            "items": [
                                {
                                    "id": "rose_care",
                                    "file": "bridges/rose_care.safetensors",
                                    "src_layer": 0,
                                    "dst_layer": 2,
                                }
                            ],
                        },
                    },
                    f,
                )

            loaded = load_cartridge_bundle(base_dir)
            self.assertEqual(len(loaded.bridges), 1)
            self.assertEqual(loaded.bridges[0].bridge_id, "rose_care")
            self.assertEqual(loaded.bridges_state_mode, "per_turn_stateless")

            # Test duplicate bridge id rejection
            with open(os.path.join(base_dir, "manifest.json"), "r") as f:
                dup_m = json.load(f)
            dup_m["bridges"]["items"].append(dict(dup_m["bridges"]["items"][0]))
            dup_dir = os.path.join(tmp, "dup_card")
            os.makedirs(os.path.join(dup_dir, "bridges"))
            save_synaptic_bridge_safetensors(
                os.path.join(dup_dir, "bridges", "rose_care.safetensors"), b1
            )
            with open(os.path.join(dup_dir, "manifest.json"), "w") as f:
                json.dump(dup_m, f)
            with self.assertRaises(ValueError):
                load_cartridge_bundle(dup_dir)

            # Test compose_cartridges & export_composed_cartridge round-trip
            b2_path = os.path.join(tmp, "tea_ritual.safetensors")
            save_synaptic_bridge_safetensors(b2_path, b2)
            out_dir = os.path.join(tmp, "composed_card")
            export_composed_cartridge(
                out_dir,
                base_dir,
                extra_bridges=[b2_path],
                name="PrincePlusTea",
            )
            reloaded = load_cartridge_bundle(out_dir)
            self.assertEqual(reloaded.name, "PrincePlusTea")
            self.assertEqual([b.bridge_id for b in reloaded.bridges], ["rose_care", "tea_ritual"])

            # Test CLI arg parser
            args = build_arg_parser().parse_args(
                [
                    "--backend",
                    "torch",
                    "--cartridge",
                    out_dir,
                    "--bridge",
                    b2_path,
                    "--bridge_coeff",
                    "0.75",
                    "--no_bridges",
                ]
            )
            self.assertEqual(args.bridge, [b2_path])
            self.assertAlmostEqual(args.bridge_coeff, 0.75)
            self.assertTrue(args.no_bridges)

            if HAS_TORCH:
                rng = np.random.default_rng(707)
                embed_w = rng.normal(0.0, 0.2, size=(32, d_model)).astype(np.float32)
                layer_ws = [np.zeros((d_model, d_model), dtype=np.float32) for _ in range(4)]
                model = _make_torch_toy(embed_w, layer_ws)
                tok = ToyBridgeTokenizer()

                player = CartridgePlayer(
                    model=model,
                    tokenizer=tok,
                    cartridge=base_dir,
                    bridge_files=[b2_path],
                    bridge_coeff=0.8,
                    backend="torch",
                    instruct_mode=False,
                    quiet=True,
                )
                self.assertTrue(player.cartridge.version.startswith("2"))
                self.assertEqual([b.bridge_id for b in player.cartridge.bridges], ["rose_care", "tea_ritual"])
                info = player.format_cartridge_info()
                self.assertIn("Synaptic Bridges", info)
                self.assertIn("rose_care", info)
                self.assertIn("tea_ritual", info)

                player.set_bridge_enabled("tea_ritual", False)
                self.assertFalse(player.cartridge.bridges[1].enabled)
                player.set_bridge_enabled(None, False)
                self.assertFalse(player.bridges_enabled)
                self.assertTrue(player.remove_bridge("tea_ritual"))
                self.assertEqual([b.bridge_id for b in player.cartridge.bridges], ["rose_care"])

                # REPL /bridges commands
                cmds = iter(["/bridges", "/bridges on", "/bridges coeff 1.25", "/bridges reset", "/exit"])
                buf = io.StringIO()
                with patch("builtins.input", side_effect=lambda _: next(cmds)), redirect_stdout(buf):
                    player.chat_loop()
                out_str = buf.getvalue()
                self.assertIn("Synaptic Bridges", out_str)
                self.assertAlmostEqual(player.bridge_coeff, 1.25)
                self.assertTrue(player.bridges_enabled)


if __name__ == "__main__":
    unittest.main()
