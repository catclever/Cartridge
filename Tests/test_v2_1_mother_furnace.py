"""
Comprehensive Unit Tests for Cartridge v2.1 (Scheme A) Mother-Furnace Protocol:
  1. Companion `_config.json` / `.safetensors` metadata auto-detection (`apply_b_dec_to_input`,
     `d_content`, `theta_solidified`, `activation="jumprelu"`), and `PP-MSAE B_delta` guard.
  2. Strict rejection of `softplus` / `softplus_floor` on `v2.1` & `cognition`/`logic` slices,
     plus exact zero delta below `theta - band_width` under `group_b_threshold_band` and `group_a_active_only`.
  3. Bidirectional (`pos` boost + active-only `neg` suppression) & multi-layer independent gain envelopes
     (`cognition` + `thought` + `style`) with exact MLX vs PyTorch numerical parity (`< 1e-5`).
  4. Multi-layer Invoker `manifest.json` loading, `skip_prefix_positions=2` on prefill vs `seq_len==1` decode,
     4-bit precision prohibition, HF cache discovery, `enable_thinking=False` template fallback,
     and `compute_perplexity_gate`.
"""

import importlib.util
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file as save_safetensors_numpy

from pipeline.backends import (
    CartridgeRuntimeConfig,
    create_backend,
    load_cartridge_bundle,
    resolve_model_path,
)
from pipeline.backends.base import (
    FORBIDDEN_SOFTPLUS_MODES,
    LEGAL_V2_1_CLAMP_MODES,
    LayerSaeSlice,
    validate_clamp_mode,
    validate_v2_1_precision,
)
from pipeline.evaluate import compute_perplexity_gate
from pipeline.libs.sae_loader import (
    PretrainedSAE,
    _discover_companion_sae_config,
    load_pretrained_sae,
    load_sae_slice_safetensors,
    save_sae_slice_safetensors,
)
from play import CartridgePlayer, find_model_from_cache

HAS_MLX = importlib.util.find_spec("mlx.core") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


class ToyV21Tokenizer:
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    all_special_ids = [0, 1, 2, 3]
    chat_template = "dummy"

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

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ):
        suffix = f"|think={enable_thinking}|gen={add_generation_prompt}"
        return "\n".join(f"{m['role']}:{m['content']}" for m in messages) + suffix


class ToyLegacyTokenizer(ToyV21Tokenizer):
    """Tokenizer whose `apply_chat_template` raises TypeError on `enable_thinking`."""

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ):
        return "\n".join(f"{m['role']}:{m['content']}" for m in messages) + f"|gen={add_generation_prompt}"


class TestCompanionConfigAndBDeltaGuard(unittest.TestCase):
    def test_companion_config_b_dec_branching_and_pp_msae_metadata(self):
        rng = np.random.default_rng(2101)
        d_model, d_sae, d_content = 12, 32, 16
        W_enc = rng.normal(0.0, 0.25, size=(d_sae, d_model)).astype(np.float32)
        W_dec = rng.normal(0.0, 0.30, size=(d_model, d_sae)).astype(np.float32)
        col_scales = np.linspace(0.5, 1.8, d_sae, dtype=np.float32)
        W_dec = W_dec * col_scales[None, :]
        b_enc = rng.normal(0.1, 0.2, size=(d_sae,)).astype(np.float32)
        b_dec = rng.normal(1.5, 0.4, size=(d_model,)).astype(np.float32)
        theta = rng.uniform(0.05, 0.25, size=(d_sae,)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            sae_path = os.path.join(tmpdir, "winner_pp_msae_L18.safetensors")
            cfg_path = os.path.join(tmpdir, "winner_pp_msae_L18_config.json")
            save_safetensors_numpy(
                {
                    "W_enc": W_enc,
                    "W_dec": W_dec,
                    "b_enc": b_enc,
                    "b_dec": b_dec,
                    "theta": theta,
                },
                sae_path,
            )
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "d_model": d_model,
                        "d_sae": d_sae,
                        "d_content": d_content,
                        "d_coarse": 8,
                        "level": "L18_ortho",
                        "apply_b_dec_to_input": False,
                        "layer": 18,
                        "activation": "jumprelu",
                        "top_k": 50,
                        "theta_solidified": True,
                    },
                    f,
                )

            comp = _discover_companion_sae_config(sae_path)
            self.assertEqual(comp["d_content"], d_content)
            self.assertFalse(comp["apply_b_dec_to_input"])

            # 1. Auto-detect apply_b_dec_to_input=False + jumprelu despite top_k=50
            sae_false = load_pretrained_sae(sae_path)
            self.assertFalse(sae_false.apply_b_dec_to_input)
            self.assertEqual(sae_false.sae_type, "jumprelu")
            self.assertEqual(sae_false.d_content, d_content)
            self.assertEqual(sae_false.d_coarse, 8)
            self.assertEqual(sae_false.level, "L18_ortho")
            self.assertTrue(sae_false.theta_solidified)

            x = rng.normal(0.0, 1.0, size=(6, d_model)).astype(np.float32)
            f_false, pre_false = sae_false.encode(x, return_pre_acts=True)
            expected_pre_false = x @ W_enc.T + b_enc
            self.assertLess(float(np.max(np.abs(pre_false - expected_pre_false))), 1e-5)

            # Slice MUST NOT fold -W_enc @ b_dec when apply_b_dec_to_input == False
            bw = sae_false.calibrate_band_widths(pre_false, [1, 3, 5], band_sigma=1.0, min_bw=0.05)
            sliced_false = sae_false.slice_subdictionary(
                feature_indices=[1, 3, 5],
                target_levels=[1.5, 2.0, 2.5],
                band_width_slice=bw,
            )
            self.assertIn("band_width_slice", sliced_false)
            z_rt = x @ sliced_false["W_enc_slice"].T + sliced_false["b_enc_slice"]
            f_rt = np.maximum(z_rt, 0.0) * (z_rt > sliced_false["theta_slice"])
            self.assertLess(
                float(np.max(np.abs(f_rt @ sliced_false["W_dec_slice"].T - f_false[:, [1, 3, 5]] @ W_dec[:, [1, 3, 5]].T))),
                1e-5,
            )

            # 2. Explicit apply_b_dec_to_input=True overrides companion config
            sae_true = PretrainedSAE.from_pretrained(sae_path, apply_b_dec_to_input=True)
            self.assertTrue(sae_true.apply_b_dec_to_input)
            _, pre_true = sae_true.encode(x, return_pre_acts=True)
            expected_pre_true = (x - b_dec) @ W_enc.T + b_enc
            self.assertLess(float(np.max(np.abs(pre_true - expected_pre_true))), 1e-5)

            # 3. PP-MSAE B_delta guard: cognition/logic/worldview MUST NOT slice >= d_content
            for forbidden_role in ("cognition", "logic", "worldview"):
                with self.assertRaises(ValueError):
                    sae_false.slice_bidirectional_subdictionary(
                        pos_indices=[2, d_content],
                        target_levels_pos=[1.0, 1.0],
                        neg_indices=[3],
                        role=forbidden_role,
                    )
                with self.assertRaises(ValueError):
                    sae_false.slice_bidirectional_subdictionary(
                        pos_indices=[2, 4],
                        target_levels_pos=[1.0, 1.0],
                        neg_indices=[d_content + 2],
                        role=forbidden_role,
                    )

            # Valid B_content indices (< d_content) succeed for cognition, and style may use B_delta
            ok_cog = sae_false.slice_bidirectional_subdictionary(
                pos_indices=[1, 4],
                target_levels_pos=[1.5, 2.0],
                neg_indices=[6, 9],
                band_width_pos=[0.1, 0.2],
                band_width_neg=[0.1, 0.15],
                role="cognition",
            )
            self.assertEqual(ok_cog["pos_indices"].dtype, np.int32)
            self.assertEqual(ok_cog["neg_indices"].dtype, np.int32)
            ok_style = sae_false.slice_bidirectional_subdictionary(
                pos_indices=[d_content + 1, d_content + 5],
                target_levels_pos=[1.2, 1.4],
                role="style",
            )
            self.assertEqual(ok_style["W_enc_pos"].shape, (2, d_model))

            # 4. Safetensors metadata fallback for apply_b_dec_to_input="false" and int64 preservation
            st_meta_path = os.path.join(tmpdir, "meta_only.safetensors")
            save_safetensors_numpy(
                {
                    "W_enc": W_enc,
                    "W_dec": W_dec,
                    "b_enc": b_enc,
                    "b_dec": b_dec,
                    "theta": theta,
                },
                st_meta_path,
                metadata={"apply_b_dec_to_input": "false", "d_content": str(d_content)},
            )
            sae_meta = load_pretrained_sae(st_meta_path)
            self.assertFalse(sae_meta.apply_b_dec_to_input)
            self.assertEqual(sae_meta.d_content, d_content)

            bidir_file = os.path.join(tmpdir, "cog_bidir.safetensors")
            ok_cog["pos_indices"] = ok_cog["pos_indices"].astype(np.int64)
            ok_cog["sensitivity_G"] = np.array([0.05, 0.08], dtype=np.float32)
            save_sae_slice_safetensors(bidir_file, ok_cog)
            reloaded = load_sae_slice_safetensors(bidir_file)
            self.assertEqual(reloaded["pos_indices"].dtype, np.int64)
            self.assertEqual(reloaded["neg_indices"].dtype, np.int32)
            self.assertEqual(reloaded["sensitivity_G"].dtype, np.float32)

    def test_resolve_sae_file_hf_hub_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            hub_dir = os.path.join(tmpdir, "hub")
            snap_dir = os.path.join(hub_dir, "models--Qwen--SAE-Test", "snapshots", "rev123")
            os.makedirs(snap_dir)
            sae_file = os.path.join(snap_dir, "layer_15.safetensors")
            save_safetensors_numpy(
                {
                    "W_enc": np.eye(4, dtype=np.float32),
                    "W_dec": np.eye(4, dtype=np.float32),
                },
                sae_file,
                metadata={"apply_b_dec_to_input": "false"},
            )
            with patch.dict(os.environ, {"HF_HUB_CACHE": hub_dir}, clear=False):
                sae = load_pretrained_sae("Qwen/SAE-Test", layer=15)
                self.assertFalse(sae.apply_b_dec_to_input)
                self.assertEqual(sae.d_model, 4)


class TestSoftplusRejectionAndV21Kernel(unittest.TestCase):
    def setUp(self):
        self.d_model = 16
        self.vocab_size = 32
        self.tokenizer = ToyV21Tokenizer()
        rng = np.random.default_rng(4201)
        self.embed_weights = rng.normal(0.0, 0.5, size=(self.vocab_size, self.d_model)).astype(
            np.float32
        )
        self.layer_weights = [
            rng.normal(0.0, 0.1, size=(self.d_model, self.d_model)).astype(np.float32)
            for _ in range(4)
        ]

    def _build_torch_toy(self):
        import torch
        import torch.nn as nn

        d_model = self.d_model
        vocab_size = self.vocab_size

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

        m = ToyTorchCausalLM(self.embed_weights, self.layer_weights)
        m.eval()
        return m

    def _build_mlx_toy(self):
        import mlx.core as mx
        import mlx.nn as nn

        d_model = self.d_model
        vocab_size = self.vocab_size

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

        return ToyMLXCausalLM(self.embed_weights, self.layer_weights)

    def test_softplus_forbidden_and_4bit_guard(self):
        for bad_mode in FORBIDDEN_SOFTPLUS_MODES:
            with self.assertRaises(ValueError):
                validate_clamp_mode(bad_mode, allow_legacy_v2_0=False)
            with self.assertRaises(ValueError):
                validate_clamp_mode(bad_mode, allow_legacy_v2_0=True)
            with self.assertRaises(ValueError):
                LayerSaeSlice.from_slice_tensors(
                    {
                        "W_enc_slice": np.eye(2, self.d_model, dtype=np.float32),
                        "W_dec_slice": np.eye(self.d_model, 2, dtype=np.float32),
                        "b_enc_slice": np.zeros(2, dtype=np.float32),
                        "theta_slice": np.ones(2, dtype=np.float32),
                        "target_levels": np.ones(2, dtype=np.float32),
                        "feature_indices": np.array([0, 1], dtype=np.int32),
                    },
                    layer=1,
                    role="cognition",
                    clamp_mode=bad_mode,
                )

        for ok_mode in LEGAL_V2_1_CLAMP_MODES:
            self.assertEqual(validate_clamp_mode(ok_mode), ok_mode)

        for bad_prec in ("4bit", "4-bit", "int4", "nf4", "fp4", "Qwen/Qwen3-8B-4bit"):
            with self.assertRaises(ValueError):
                validate_v2_1_precision(bad_prec)
        validate_v2_1_precision("8bit")
        validate_v2_1_precision("bf16")
        validate_v2_1_precision("Qwen/Qwen3-8B")

    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_zero_below_band_bidirectional_envelopes_prefix_and_4bit_torch(self):
        import torch

        model = self._build_torch_toy()
        backend = create_backend("torch")

        def run_layer_out(tok_ids):
            with torch.no_grad():
                t = torch.tensor([tok_ids], dtype=torch.long)
                h = model.model.embed_tokens(t)
                for lyr in model.model.layers:
                    h = lyr(h)
                return h.cpu().numpy()

        # Sequence length 5: pos 0,1 are attention sinks (< skip_prefix_positions=2); pos 2,3 are content; pos 4 is EOS (2)
        seq_ids = [10, 11, 12, 13, 2]
        h_base = run_layer_out(seq_ids)

        # 1. Exact ZERO delta when pre < theta - band_width (theta=50.0, bw=0.5, pre ~ 0)
        q_mat, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(self.d_model, 4)).astype(np.float64))
        W_dec_pos = q_mat[:, :2].astype(np.float32)
        W_enc_pos = np.ascontiguousarray(W_dec_pos.T)
        W_dec_neg = q_mat[:, 2:4].astype(np.float32)
        W_enc_neg = np.ascontiguousarray(W_dec_neg.T)

        for mode in LEGAL_V2_1_CLAMP_MODES:
            sl_far_below = LayerSaeSlice(
                layer=1,
                role="cognition",
                clamp_mode=mode,
                W_enc_pos=W_enc_pos,
                W_dec_pos=W_dec_pos,
                b_enc_pos=np.zeros(2, dtype=np.float32),
                theta_pos=np.array([50.0, 50.0], dtype=np.float32),
                band_width_pos=np.array([0.5, 0.5], dtype=np.float32),
                target_levels_pos=np.array([3.0, 3.0], dtype=np.float32),
                pos_indices=np.array([0, 1], dtype=np.int32),
                W_enc_neg=W_enc_neg,
                W_dec_neg=W_dec_neg,
                b_enc_neg=np.zeros(2, dtype=np.float32),
                theta_neg=np.array([50.0, 50.0], dtype=np.float32),
                band_width_neg=np.array([0.5, 0.5], dtype=np.float32),
                neg_indices=np.array([2, 3], dtype=np.int32),
            )
            cfg_zero = CartridgeRuntimeConfig(
                name="zero_leak_test",
                version="2.1",
                clamp_mode=mode,
                layer_slices={1: [sl_far_below]},
                concept_mode="none",
            )
            try:
                backend.attach_cartridge(model, cfg_zero, tokenizer=self.tokenizer)
                h_zero = run_layer_out(seq_ids)
                self.assertEqual(
                    float(np.max(np.abs(h_zero - h_base))),
                    0.0,
                    f"Mode {mode} must produce EXACT zero delta when pre < theta - band_width",
                )
            finally:
                backend.remove_hooks(model)

        # 2. Skip prefix positions=2 on prefill (seq_len=5) vs single-token decode (seq_len=1)
        sl_active = LayerSaeSlice(
            layer=1,
            role="cognition",
            clamp_mode="group_b_threshold_band",
            W_enc_pos=W_enc_pos,
            W_dec_pos=W_dec_pos,
            b_enc_pos=np.array([5.0, 5.0], dtype=np.float32),
            theta_pos=np.array([0.1, 0.1], dtype=np.float32),
            band_width_pos=np.array([0.2, 0.2], dtype=np.float32),
            target_levels_pos=np.array([2.0, 2.0], dtype=np.float32),
            pos_indices=np.array([0, 1], dtype=np.int32),
            W_enc_neg=W_enc_neg,
            W_dec_neg=W_dec_neg,
            b_enc_neg=np.array([4.0, 4.0], dtype=np.float32),
            theta_neg=np.array([0.1, 0.1], dtype=np.float32),
            band_width_neg=np.array([0.2, 0.2], dtype=np.float32),
            neg_indices=np.array([2, 3], dtype=np.int32),
            alpha_pos=1.0,
            alpha_neg=0.8,
        )
        cfg_bidir = CartridgeRuntimeConfig(
            name="bidir_test",
            version="2.1",
            clamp_mode="group_b_threshold_band",
            layer_slices={1: [sl_active]},
            skip_prefix_positions=2,
            concept_mode="none",
        )
        try:
            backend.attach_cartridge(model, cfg_bidir, tokenizer=self.tokenizer)
            h_prefill = run_layer_out(seq_ids)
            delta_prefill = h_prefill - h_base
            # Pos 0, 1 (attention sinks) and Pos 4 (EOS) must have exact 0.0 delta
            self.assertEqual(float(np.max(np.abs(delta_prefill[:, [0, 1, 4], :]))), 0.0)
            # Pos 2, 3 (non-special content beyond sink) must be actively steered
            self.assertGreater(float(np.linalg.norm(delta_prefill[0, 2, :])), 1e-2)
            self.assertGreater(float(np.linalg.norm(delta_prefill[0, 3, :])), 1e-2)

            # Single-token decode (seq_len=1) on non-special token [12] MUST be steered (not masked by skip_prefix=2)
            h_dec_base_single = None
            h_dec_steered = run_layer_out([12])
        finally:
            backend.remove_hooks(model)
        h_dec_base_single = run_layer_out([12])
        self.assertGreater(float(np.linalg.norm(h_dec_steered - h_dec_base_single)), 1e-2)

        # 3. 4-bit precision guard via CartridgePlayer & TorchBackend
        with self.assertRaises(ValueError):
            CartridgePlayer(
                model_path="Qwen/Qwen3-8B",
                cartridge=cfg_bidir,
                backend="torch",
                precision="4bit",
                model=model,
                tokenizer=self.tokenizer,
                quiet=True,
            )
        model.is_loaded_in_4bit = True
        try:
            with self.assertRaises(ValueError):
                backend.attach_cartridge(model, cfg_bidir, tokenizer=self.tokenizer)
        finally:
            model.is_loaded_in_4bit = False
            backend.remove_hooks(model)

    @unittest.skipUnless(HAS_TORCH and HAS_MLX, "Both PyTorch and MLX required for parity test")
    def test_multilayer_envelopes_and_mlx_torch_parity(self):
        import mlx.core as mx
        import torch

        torch_model = self._build_torch_toy()
        mlx_model = self._build_mlx_toy()
        pt_backend = create_backend("torch")
        mx_backend = create_backend("mlx")

        rng = np.random.default_rng(999)
        q1, _ = np.linalg.qr(rng.normal(size=(self.d_model, 4)).astype(np.float64))
        q2, _ = np.linalg.qr(rng.normal(size=(self.d_model, 2)).astype(np.float64))

        # L1: cognition bidirectional (pos + neg) independent of style_coeff!
        sl_cog = LayerSaeSlice(
            layer=1,
            role="cognition",
            clamp_mode="group_b_threshold_band",
            W_enc_pos=np.ascontiguousarray(q1[:, :2].T, dtype=np.float32),
            W_dec_pos=np.ascontiguousarray(q1[:, :2], dtype=np.float32),
            b_enc_pos=np.array([1.0, 0.25], dtype=np.float32),
            theta_pos=np.array([0.2, 0.3], dtype=np.float32),
            band_width_pos=np.array([0.3, 0.3], dtype=np.float32),
            target_levels_pos=np.array([2.5, 2.0], dtype=np.float32),
            pos_indices=np.array([0, 1], dtype=np.int32),
            sensitivity_G_pos=np.array([0.1, 0.1], dtype=np.float32),
            W_enc_neg=np.ascontiguousarray(q1[:, 2:4].T, dtype=np.float32),
            W_dec_neg=np.ascontiguousarray(q1[:, 2:4], dtype=np.float32),
            b_enc_neg=np.array([2.0, 2.0], dtype=np.float32),
            theta_neg=np.array([0.1, 0.1], dtype=np.float32),
            band_width_neg=np.array([0.4, 0.4], dtype=np.float32),
            neg_indices=np.array([2, 3], dtype=np.int32),
        )
        # L3: style envelope
        sl_style = LayerSaeSlice(
            layer=3,
            role="style",
            clamp_mode="group_a_active_only",
            W_enc_pos=np.ascontiguousarray(q2.T, dtype=np.float32),
            W_dec_pos=np.ascontiguousarray(q2, dtype=np.float32),
            b_enc_pos=np.array([1.5, 1.5], dtype=np.float32),
            theta_pos=np.array([0.2, 0.2], dtype=np.float32),
            band_width_pos=np.array([0.1, 0.1], dtype=np.float32),
            target_levels_pos=np.array([1.8, 1.8], dtype=np.float32),
            pos_indices=np.array([4, 5], dtype=np.int32),
        )

        cfg = CartridgeRuntimeConfig(
            name="v2_1_parity",
            version="2.1",
            clamp_mode="group_b_threshold_band",
            style_type="sae_soft_clamp",
            style_layers=[3],
            style_coeff=1.0,
            layer_slices={1: [sl_cog], 3: [sl_style]},
            alpha_pos_by_layer={1: 0.75, 3: 1.4},
            alpha_neg_by_layer={1: 1.35},
            max_delta_ratio_by_layer={1: 0.20, 3: 0.12},
            skip_prefix_positions=2,
            warmth_state_s=0.5,
            concept_mode="none",
        )

        test_ids = [1, 10, 14, 17, 19, 2]
        try:
            pt_backend.attach_cartridge(torch_model, cfg, tokenizer=self.tokenizer, style_coeff=0.0)
            mx_backend.attach_cartridge(mlx_model, cfg, tokenizer=self.tokenizer, style_coeff=0.0)

            with torch.no_grad():
                out_pt = torch_model(torch.tensor([test_ids], dtype=torch.long)).cpu().numpy()
            out_mx_arr = mlx_model(mx.array([test_ids], dtype=mx.int32))
            mx.eval(out_mx_arr)
            out_mx = np.array(out_mx_arr, dtype=np.float32)

            self.assertLess(
                float(np.max(np.abs(out_pt - out_mx))),
                1e-5,
                "MLXBackend and TorchBackend v2.1 outputs diverged!",
            )
        finally:
            pt_backend.remove_hooks(torch_model)
            mx_backend.remove_hooks(mlx_model)

        # Now test with style_coeff=1.5 (style at L3 engages, cognition at L1 remains independent)
        try:
            pt_backend.attach_cartridge(torch_model, cfg, tokenizer=self.tokenizer, style_coeff=1.5)
            mx_backend.attach_cartridge(mlx_model, cfg, tokenizer=self.tokenizer, style_coeff=1.5)

            with torch.no_grad():
                out_pt2 = torch_model(torch.tensor([test_ids], dtype=torch.long)).cpu().numpy()
            out_mx_arr2 = mlx_model(mx.array([test_ids], dtype=mx.int32))
            mx.eval(out_mx_arr2)
            out_mx2 = np.array(out_mx_arr2, dtype=np.float32)

            self.assertLess(float(np.max(np.abs(out_pt2 - out_mx2))), 1e-5)
            self.assertGreater(float(np.max(np.abs(out_pt2 - out_pt))), 1e-3)
        finally:
            pt_backend.remove_hooks(torch_model)
            mx_backend.remove_hooks(mlx_model)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_multilayer_manifest_loader_player_and_perplexity_gate(self):
        rng = np.random.default_rng(555)
        q1, _ = np.linalg.qr(rng.normal(size=(self.d_model, 3)).astype(np.float64))
        q2, _ = np.linalg.qr(rng.normal(size=(self.d_model, 2)).astype(np.float64))

        with tempfile.TemporaryDirectory() as tmpdir:
            cart_dir = os.path.join(tmpdir, "xiao_hong_v21")
            os.makedirs(cart_dir)

            # Invoker single-polarity L18 thought + L24 style
            save_sae_slice_safetensors(
                os.path.join(cart_dir, "thought_L18_sae_slice.safetensors"),
                {
                    "W_enc_slice": np.ascontiguousarray(q1[:, :2].T, dtype=np.float32),
                    "W_dec_slice": np.ascontiguousarray(q1[:, :2], dtype=np.float32),
                    "b_enc_slice": np.array([0.4, 0.4], dtype=np.float32),
                    "theta_slice": np.array([0.1, 0.1], dtype=np.float32),
                    "band_width_slice": np.array([0.2, 0.2], dtype=np.float32),
                    "target_levels": np.array([1.5, 1.5], dtype=np.float32),
                    "feature_indices": np.array([10, 20], dtype=np.int32),
                },
            )
            save_sae_slice_safetensors(
                os.path.join(cart_dir, "style_L24_sae_slice.safetensors"),
                {
                    "W_enc_slice": np.ascontiguousarray(q2.T, dtype=np.float32),
                    "W_dec_slice": np.ascontiguousarray(q2, dtype=np.float32),
                    "b_enc_slice": np.array([0.5, 0.5], dtype=np.float32),
                    "theta_slice": np.array([0.1, 0.1], dtype=np.float32),
                    "target_levels": np.array([2.0, 2.0], dtype=np.float32),
                    "feature_indices": np.array([4097, 4099], dtype=np.int32),
                },
            )
            # Cognition L15 bidirectional slice
            save_sae_slice_safetensors(
                os.path.join(cart_dir, "cognition_L15_sae_slice.safetensors"),
                {
                    "W_enc_pos": np.ascontiguousarray(q1[:, :1].T, dtype=np.float32),
                    "W_dec_pos": np.ascontiguousarray(q1[:, :1], dtype=np.float32),
                    "b_enc_pos": np.array([0.3], dtype=np.float32),
                    "theta_pos": np.array([0.1], dtype=np.float32),
                    "band_width_pos": np.array([0.15], dtype=np.float32),
                    "target_levels_pos": np.array([1.2], dtype=np.float32),
                    "pos_indices": np.array([5], dtype=np.int32),
                    "W_enc_neg": np.ascontiguousarray(q1[:, 2:3].T, dtype=np.float32),
                    "W_dec_neg": np.ascontiguousarray(q1[:, 2:3], dtype=np.float32),
                    "b_enc_neg": np.array([0.6], dtype=np.float32),
                    "theta_neg": np.array([0.1], dtype=np.float32),
                    "band_width_neg": np.array([0.2], dtype=np.float32),
                    "neg_indices": np.array([8], dtype=np.int32),
                },
            )

            # Bad manifest with softplus on cognition MUST fail
            bad_manifest = {
                "version": "2.0",
                "name": "BadSoftplusCog",
                "base_model": "Qwen/Qwen3-8B",
                "style": {
                    "type": "sae_soft_clamp",
                    "files": {"1": "thought_L18_sae_slice.safetensors", "3": "style_L24_sae_slice.safetensors"},
                    "clamp_mode": "group_b_threshold_band",
                },
                "cognition": {
                    "files": {"0": "cognition_L15_sae_slice.safetensors"},
                    "clamp_mode": "softplus_floor",
                },
            }
            with open(os.path.join(cart_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(bad_manifest, f)
            with self.assertRaises(ValueError):
                load_cartridge_bundle(cart_dir)

            # Valid Invoker v2.1 manifest (mapped to toy layers 0, 1, 3)
            good_manifest = {
                "version": "2.0",
                "name": "XiaoHong_v21",
                "base_model": "Qwen/Qwen3-8B",
                "style": {
                    "type": "sae_soft_clamp",
                    "files": {"1": "thought_L18_sae_slice.safetensors", "3": "style_L24_sae_slice.safetensors"},
                    "layer_roles": {"1": "thought", "3": "style"},
                    "clamp_mode": "group_b_threshold_band",
                    "apply_b_dec_to_input": False,
                    "default_alpha": 1.0,
                    "max_delta_ratio": 0.25,
                    "alpha_pos_by_layer": {"1": 0.8, "3": 1.2},
                    "max_delta_ratio_by_layer": {"3": 0.15},
                },
                "cognition": {
                    "files": {"0": "cognition_L15_sae_slice.safetensors"},
                    "clamp_mode": "group_b_threshold_band",
                    "alpha_pos_by_layer": {"0": 0.9},
                    "alpha_neg_by_layer": {"0": 0.7},
                },
                "concept": {"mode": "disabled"},
            }
            with open(os.path.join(cart_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(good_manifest, f)

            cfg = load_cartridge_bundle(cart_dir)
            self.assertEqual(cfg.clamp_mode, "group_b_threshold_band")
            self.assertEqual(cfg.concept_mode, "none")
            self.assertEqual(set(cfg.layer_slices.keys()), {0, 1, 3})
            self.assertEqual(cfg.layer_slices[0][0].role, "cognition")
            self.assertEqual(cfg.layer_slices[1][0].role, "thought")
            self.assertEqual(cfg.layer_slices[3][0].role, "style")
            # Default band_width_slice applied on style_L24 where omitted
            self.assertTrue(np.allclose(cfg.layer_slices[3][0].band_width_pos, 0.05))
            self.assertIsNotNone(cfg.W_enc_slice)

            # Player info, effective cartridge preservation, and enable_thinking=False fallback
            model = self._build_torch_toy()
            player = CartridgePlayer(
                model_path="Qwen/Qwen3-8B",
                cartridge=cfg,
                backend="torch",
                model=model,
                tokenizer=ToyV21Tokenizer(),
                quiet=True,
            )
            info_str = player.format_cartridge_info()
            self.assertIn("L0(cognition:", info_str)
            self.assertIn("L1(thought:", info_str)
            self.assertIn("L3(style:", info_str)
            eff = player._build_effective_cartridge("hello")
            self.assertEqual(set(eff.layer_slices.keys()), {0, 1, 3})
            rendered = player._format_instruct_messages([{"role": "user", "content": "hi"}])
            self.assertIn("think=False", rendered)

            player_legacy_tok = CartridgePlayer(
                model_path="Qwen/Qwen3-8B",
                cartridge=cfg,
                backend="torch",
                model=model,
                tokenizer=ToyLegacyTokenizer(),
                quiet=True,
            )
            rendered_legacy = player_legacy_tok._format_instruct_messages(
                [{"role": "user", "content": "hi"}]
            )
            self.assertIn("gen=True", rendered_legacy)

            # Perplexity Gate on Torch
            ppl_res = compute_perplexity_gate(
                backend=player.backend,
                model=model,
                tokenizer=self.tokenizer,
                texts=["hello world test", "another sample line"],
                cartridge=cfg,
                max_ppl_ratio=5.0,
            )
            self.assertGreater(ppl_res["valid_tokens"], 0)
            self.assertGreater(ppl_res["clean_ppl"], 0.0)
            self.assertGreater(ppl_res["steered_ppl"], 0.0)
            self.assertAlmostEqual(
                ppl_res["ppl_ratio"],
                ppl_res["steered_ppl"] / ppl_res["clean_ppl"],
                places=6,
            )
            self.assertIn("passed_gate", ppl_res)

    def test_xdg_cache_discovery(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            snap = os.path.join(tmpdir, "models--Qwen--Qwen3-8B", "snapshots", "abc123")
            os.makedirs(snap)
            with open(os.path.join(snap, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model_type": "qwen3"}, f)

            found = find_model_from_cache("Qwen/Qwen3-8B", search_roots=[tmpdir], quiet=True)
            self.assertEqual(found, snap)

            with patch.dict(os.environ, {"HF_HUB_CACHE": tmpdir}, clear=False):
                resolved = resolve_model_path("Qwen/Qwen3-8B", auto_download=False)
                self.assertEqual(resolved, snap)


if __name__ == "__main__":
    unittest.main()
