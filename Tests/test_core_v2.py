"""
Comprehensive Unit Tests for LSA-Cartridge v2 Core Infrastructure:
  1. Credential hygiene (`pipeline/config.yaml` scrubbed) & `config_loader` + `LLMClient` secret resolution.
  2. Off-the-shelf `PretrainedSAE` loader (`.pt` Qwen-Scope TopK, `.safetensors` & `.npz` transposed Gemma-Scope JumpReLU)
     and exact offline `slice_subdictionary` (`-W_enc_slice @ b_dec` centering fold + unit-L2 `W_dec_slice`).
  3. Symmetric `MLXBackend` & `TorchBackend` runtime hooks (`v1` RepE + `v2` Residual-Preserving SAE Soft Clamping,
     floor behavior when `f >= target_levels`, exact zero modification on special control tokens, `max_delta_ratio`
     per-token norm cap, `lexical_match_only` concept gating, first-pass `logic_prompt` prefix replacement,
     multimodal `Qwen3.5` layer/embed resolution, `extract_layer_activations`, and MLX class-level hook restoration).
"""

import importlib.util
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml
from safetensors.numpy import save_file as save_safetensors_numpy

from pipeline.backends import (
    CartridgeRuntimeConfig,
    create_backend,
    get_embed_tokens,
    get_transformer_layers,
    load_cartridge_bundle,
    resolve_backend_name,
    set_embed_tokens,
)
from pipeline.libs.config_loader import (
    is_placeholder_secret,
    load_dotenv_if_present,
    load_pipeline_config,
)
from pipeline.libs.llm_client import EmbeddingClient, LLMClient
from pipeline.libs.sae_loader import (
    PretrainedSAE,
    load_sae_slice_safetensors,
    save_sae_slice_safetensors,
)

HAS_MLX = importlib.util.find_spec("mlx.core") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIG_YAML_PATH = os.path.join(REPO_ROOT, "pipeline", "config.yaml")


class ToyTokenizer:
    """Deterministic lightweight tokenizer with explicit special control token IDs."""

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    im_end_token_id = 4
    all_special_ids = [0, 1, 2, 3, 4]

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


class TestCredentialHygieneAndConfigLoader(unittest.TestCase):
    def test_repo_config_yaml_has_no_hardcoded_api_key(self):
        self.assertTrue(os.path.isfile(CONFIG_YAML_PATH), f"Missing {CONFIG_YAML_PATH}")
        with open(CONFIG_YAML_PATH, "r", encoding="utf-8") as f:
            raw_cfg = yaml.safe_load(f)

        llm_key = raw_cfg.get("llm", {}).get("api_key", "")
        emb_key = raw_cfg.get("embedding", {}).get("api_key", "")
        self.assertEqual(llm_key, "", "pipeline/config.yaml llm.api_key must be empty string")
        self.assertTrue(
            is_placeholder_secret(emb_key),
            "pipeline/config.yaml embedding.api_key must be empty or placeholder",
        )

    def test_resolve_from_environment_and_placeholder_syntax(self):
        env_overrides = {
            "CARTRIDGE_LLM_API_KEY": "env_llm_test_token_123",
            "CARTRIDGE_EMBEDDING_API_KEY": "env_emb_test_token_456",
            "CUSTOM_ALT_KEY": "alt_key_789",
        }
        with patch.dict(os.environ, env_overrides, clear=False):
            cfg = load_pipeline_config(CONFIG_YAML_PATH, dotenv_path=None)
            self.assertEqual(cfg["llm"]["api_key"], "env_llm_test_token_123")
            self.assertEqual(cfg["embedding"]["api_key"], "env_emb_test_token_456")

            llm_empty = LLMClient({"format": "anthropic", "api_key": ""}, dotenv_path=None)
            self.assertEqual(llm_empty.api_key, "env_llm_test_token_123")

            llm_placeholder = LLMClient(
                {"format": "openai", "api_key": "YOUR_API_KEY_HERE"}, dotenv_path=None
            )
            self.assertEqual(llm_placeholder.api_key, "env_llm_test_token_123")

            llm_dollar = LLMClient(
                {"format": "openai", "api_key": "${CUSTOM_ALT_KEY}"}, dotenv_path=None
            )
            self.assertEqual(llm_dollar.api_key, "alt_key_789")

            emb_client = EmbeddingClient(
                {"format": "openai", "api_key": "YOUR_API_KEY_HERE"}, dotenv_path=None
            )
            self.assertEqual(emb_client.api_key, "env_emb_test_token_456")

    def test_resolve_from_temp_dotenv_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dotenv_file = os.path.join(tmpdir, ".env")
            with open(dotenv_file, "w", encoding="utf-8") as f:
                f.write("# Comment line\n")
                f.write('export CARTRIDGE_LLM_API_KEY="dotenv_llm_alpha"\n')
                f.write("CARTRIDGE_EMBEDDING_API_KEY=dotenv_emb_beta # trailing comment\n")

            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("CARTRIDGE_LLM_API_KEY", "CARTRIDGE_EMBEDDING_API_KEY")
            }
            with patch.dict(os.environ, clean_env, clear=True):
                parsed = load_dotenv_if_present(dotenv_file)
                self.assertEqual(parsed["CARTRIDGE_LLM_API_KEY"], "dotenv_llm_alpha")
                self.assertEqual(parsed["CARTRIDGE_EMBEDDING_API_KEY"], "dotenv_emb_beta")

            with patch.dict(os.environ, clean_env, clear=True):
                cfg = load_pipeline_config(CONFIG_YAML_PATH, dotenv_path=dotenv_file)
                self.assertEqual(cfg["llm"]["api_key"], "dotenv_llm_alpha")
                self.assertEqual(cfg["embedding"]["api_key"], "dotenv_emb_beta")

            with patch.dict(os.environ, clean_env, clear=True):
                client = LLMClient({"format": "anthropic", "api_key": ""}, dotenv_path=dotenv_file)
                self.assertEqual(client.api_key, "dotenv_llm_alpha")


class TestPretrainedSAEAndSlicer(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "PyTorch required to write synthetic .pt SAE checkpoint")
    def test_qwen_scope_pt_topk_and_cross_framework_encode(self):
        import torch

        rng = np.random.default_rng(101)
        d_model, d_sae = 16, 48
        W_enc = rng.normal(0.0, 0.2, size=(d_sae, d_model)).astype(np.float32)
        W_dec = rng.normal(0.0, 0.3, size=(d_model, d_sae)).astype(np.float32)
        # Deliberately scale columns to non-unit norms (0.4 .. 2.3)
        col_scales = np.linspace(0.4, 2.3, d_sae, dtype=np.float32)
        W_dec = W_dec * col_scales[None, :]
        b_enc = rng.normal(0.0, 0.1, size=(d_sae,)).astype(np.float32)
        b_dec = rng.normal(0.0, 0.5, size=(d_model,)).astype(np.float32)  # b_dec != 0

        with tempfile.TemporaryDirectory() as tmpdir:
            pt_path = os.path.join(tmpdir, "Qwen-SAE-Res-W48-L0_6_layer12.sae.pt")
            torch.save(
                {
                    "W_enc": torch.from_numpy(W_enc),
                    "W_dec": torch.from_numpy(W_dec),
                    "b_enc": torch.from_numpy(b_enc),
                    "b_dec": torch.from_numpy(b_dec),
                },
                pt_path,
            )

            sae = PretrainedSAE.from_pretrained(pt_path)
            self.assertEqual(sae.sae_type, "topk")
            self.assertEqual(sae.top_k, 6)
            self.assertEqual(sae.W_enc.shape, (d_sae, d_model))
            self.assertEqual(sae.W_dec.shape, (d_model, d_sae))

            x_np = rng.normal(0.0, 1.0, size=(9, d_model)).astype(np.float32)
            f_np = sae.encode(x_np, batch_size=4)
            self.assertEqual(f_np.shape, (9, d_sae))
            self.assertTrue(np.all(f_np >= 0.0))
            self.assertTrue(np.all(np.sum(f_np > 0.0, axis=-1) <= 6))

            f_pt = sae.encode(torch.from_numpy(x_np), batch_size=4)
            self.assertLess(np.max(np.abs(f_pt.numpy() - f_np)), 1e-5)

            if HAS_MLX:
                import mlx.core as mx

                f_mx = sae.encode(mx.array(x_np), batch_size=4)
                self.assertLess(np.max(np.abs(np.array(f_mx) - f_np)), 1e-5)

            # Verify slice_subdictionary centering fold (-W_enc_slice @ b_dec) + unit W_dec_slice
            idx = [1, 5, 12, 19, 27, 33, 44]
            target_levels = np.full(len(idx), 2.0, dtype=np.float32)
            emp_theta = np.full(len(idx), 0.05, dtype=np.float32)
            slice_dict = sae.slice_subdictionary(
                feature_indices=idx,
                target_levels=target_levels,
                empirical_thresholds=emp_theta,
                scale_stats_by_dec_norm=True,
            )

            # Check unit-L2 columns on W_dec_slice
            dec_norms = np.linalg.norm(slice_dict["W_dec_slice"], axis=0)
            self.assertLess(np.max(np.abs(dec_norms - 1.0)), 1e-6)

            # Exact equivalence between un-sliced centered projection & folded slice projection
            raw_pre = (x_np - b_dec) @ W_enc[idx, :].T + b_enc[idx]
            raw_f_sub = np.maximum(raw_pre, 0.0) * (raw_pre > emp_theta)
            expected_recon_sub = raw_f_sub @ W_dec[:, idx].T

            z_slice = x_np @ slice_dict["W_enc_slice"].T + slice_dict["b_enc_slice"]
            f_slice = np.maximum(z_slice, 0.0) * (z_slice > slice_dict["theta_slice"])
            actual_recon_sub = f_slice @ slice_dict["W_dec_slice"].T

            max_err = float(np.max(np.abs(actual_recon_sub - expected_recon_sub)))
            self.assertLess(max_err, 1e-5)

    def test_transposed_gemma_scope_safetensors_and_npz_jumprelu_slice(self):
        rng = np.random.default_rng(202)
        d_model, d_sae = 12, 40
        # Transposed Gemma-Scope orientation: W_enc [d_model, d_sae], W_dec [d_sae, d_model]
        W_enc_T_fmt = rng.normal(0.0, 0.25, size=(d_model, d_sae)).astype(np.float32)
        W_dec_T_fmt = rng.normal(0.0, 0.35, size=(d_sae, d_model)).astype(np.float32)
        # Non-unit decoder norms + non-zero b_dec
        row_scales = np.linspace(0.6, 1.9, d_sae, dtype=np.float32)
        W_dec_T_fmt = W_dec_T_fmt * row_scales[:, None]
        b_enc = rng.normal(0.2, 0.1, size=(d_sae,)).astype(np.float32)
        b_dec = rng.normal(-0.3, 0.4, size=(d_model,)).astype(np.float32)
        threshold = rng.uniform(0.05, 0.25, size=(d_sae,)).astype(np.float32)

        tensors = {
            "W_enc": W_enc_T_fmt,
            "W_dec": W_dec_T_fmt,
            "b_enc": b_enc,
            "b_dec": b_dec,
            "threshold": threshold,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            st_path = os.path.join(tmpdir, "gemma_scope_sae.safetensors")
            npz_path = os.path.join(tmpdir, "params.npz")
            save_safetensors_numpy(tensors, st_path)
            np.savez(npz_path, **tensors)

            for path in (st_path, npz_path):
                sae = PretrainedSAE.from_pretrained(path)
                self.assertEqual(sae.sae_type, "jumprelu")
                self.assertEqual(sae.W_enc.shape, (d_sae, d_model))
                self.assertEqual(sae.W_dec.shape, (d_model, d_sae))

                x_np = rng.normal(0.0, 1.2, size=(15, d_model)).astype(np.float32)
                f_full = sae.encode(x_np)

                idx = [0, 4, 11, 22, 35, 39]
                target_levels = np.full(len(idx), 1.5, dtype=np.float32)
                sliced = sae.slice_subdictionary(idx, target_levels=target_levels)

                slice_file = os.path.join(tmpdir, "style_sae_slice.safetensors")
                save_sae_slice_safetensors(slice_file, sliced)
                reloaded = load_sae_slice_safetensors(slice_file)

                # Verify unit norm decoder columns
                norms = np.linalg.norm(reloaded["W_dec_slice"], axis=0)
                self.assertLess(np.max(np.abs(norms - 1.0)), 1e-6)
                self.assertEqual(reloaded["feature_indices"].dtype, np.int32)

                # Verify exact reconstruction equivalence on the M-feature subspace (< 1e-5)
                expected_delta = f_full[:, idx] @ sae.W_dec[:, idx].T
                z_rt = x_np @ reloaded["W_enc_slice"].T + reloaded["b_enc_slice"]
                f_rt = np.maximum(z_rt, 0.0) * (z_rt > reloaded["theta_slice"])
                actual_delta = f_rt @ reloaded["W_dec_slice"].T

                max_abs_err = float(np.max(np.abs(actual_delta - expected_delta)))
                self.assertLess(max_abs_err, 1e-5)


class TestDualBackendsAndCartridgeRuntime(unittest.TestCase):
    def setUp(self):
        self.d_model = 16
        self.vocab_size = 32
        self.tokenizer = ToyTokenizer()
        rng = np.random.default_rng(303)
        self.embed_weights = rng.normal(0.0, 0.5, size=(self.vocab_size, self.d_model)).astype(
            np.float32
        )
        self.layer0_weights = rng.normal(0.0, 0.15, size=(self.d_model, self.d_model)).astype(
            np.float32
        )
        self.layer1_weights = rng.normal(0.0, 0.15, size=(self.d_model, self.d_model)).astype(
            np.float32
        )

        # Build an orthonormal 3-feature SAE slice on d_model=16
        q_mat, _ = np.linalg.qr(rng.normal(size=(self.d_model, 3)).astype(np.float64))
        self.W_dec_slice = q_mat.astype(np.float32)               # [16, 3], unit columns
        self.W_enc_slice = np.ascontiguousarray(self.W_dec_slice.T)  # [3, 16]
        self.b_enc_slice = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self.theta_slice = np.array([0.05, 0.05, 0.05], dtype=np.float32)

        self.vec_rose = rng.normal(0.0, 0.4, size=(self.d_model,)).astype(np.float32)
        self.vec_fox = rng.normal(0.0, 0.4, size=(self.d_model,)).astype(np.float32)
        self.logic_prompt = rng.normal(0.0, 0.3, size=(3, self.d_model)).astype(np.float32)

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

    def _run_v2_soft_clamp_suite(self, backend_name: str, model, forward_fn):
        backend = create_backend(backend_name)
        # Sequence: [BOS=1, content=12, content=15, IM_END=4, PAD=0]
        seq_ids = [1, 12, 15, 4, 0]
        special_positions = [0, 3, 4]
        content_positions = [1, 2]

        h_base = forward_fn(seq_ids)  # [1, 5, d_model]

        # 1. Floor behavior: when f >= target_levels (f ~ 10.0 >> target_levels = 0.5), delta_x -> 0
        high_b_enc = np.array([10.0, 10.0, 10.0], dtype=np.float32)
        low_targets = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        cfg_floor = CartridgeRuntimeConfig(
            name="floor_test",
            version="2.0",
            style_type="sae_soft_clamp",
            style_layers=[1],
            style_coeff=1.0,
            W_enc_slice=self.W_enc_slice,
            W_dec_slice=self.W_dec_slice,
            b_enc_slice=high_b_enc,
            theta_slice=self.theta_slice,
            target_levels=low_targets,
            beta=4.0,
            max_delta_ratio=0.25,
            concept_mode="none",
        )
        try:
            backend.attach_cartridge(model, cfg_floor, tokenizer=self.tokenizer)
            h_floor = forward_fn(seq_ids)
            self.assertLess(
                float(np.max(np.abs(h_floor - h_base))),
                1e-5,
                f"[{backend_name}] Soft clamp must approach 0 when f >= target_levels",
            )
        finally:
            backend.remove_hooks(model)

        # 2. Special token masking (exact 0 on special control tokens) & active steering on content tokens
        high_targets = np.array([4.0, 4.0, 4.0], dtype=np.float32)
        cfg_active = CartridgeRuntimeConfig(
            name="mask_and_cap_test",
            version="2.0",
            style_type="sae_soft_clamp",
            style_layers=[1],
            style_coeff=1.0,
            W_enc_slice=self.W_enc_slice,
            W_dec_slice=self.W_dec_slice,
            b_enc_slice=self.b_enc_slice,
            theta_slice=self.theta_slice,
            target_levels=high_targets,
            beta=4.0,
            max_delta_ratio=0.25,
            concept_mode="none",
        )
        try:
            backend.attach_cartridge(model, cfg_active, tokenizer=self.tokenizer)
            h_active = forward_fn(seq_ids)
            delta_active = h_active - h_base

            # Special control tokens MUST have exact zero modification
            spec_max_abs = float(np.max(np.abs(delta_active[:, special_positions, :])))
            self.assertEqual(
                spec_max_abs,
                0.0,
                f"[{backend_name}] Special control token positions must receive exact 0 delta",
            )
            # Content tokens MUST be actively steered
            for pos in content_positions:
                self.assertGreater(float(np.linalg.norm(delta_active[0, pos, :])), 1e-3)
        finally:
            backend.remove_hooks(model)

        # 3. Norm safety cap under extreme alpha = 100.0
        try:
            backend.attach_cartridge(
                model, cfg_active, tokenizer=self.tokenizer, style_coeff=100.0
            )
            h_capped = forward_fn(seq_ids)
            delta_capped = h_capped - h_base

            norm_dx = np.linalg.norm(delta_capped, axis=-1)
            norm_x = np.linalg.norm(h_base, axis=-1)
            self.assertTrue(
                np.all(norm_dx <= 0.25 * norm_x + 1e-4),
                f"[{backend_name}] Per-token ||delta_x||_2 exceeded max_delta_ratio * ||x||_2",
            )
            # Special tokens remain exact 0 even at alpha=100.0
            self.assertEqual(float(np.max(np.abs(delta_capped[:, special_positions, :]))), 0.0)
            # Content tokens saturate right near 0.25 * ||x||_2
            self.assertTrue(
                np.allclose(
                    norm_dx[0, content_positions],
                    0.25 * norm_x[0, content_positions],
                    atol=1e-3,
                )
            )
        finally:
            backend.remove_hooks(model)

        # 4. Concept lexical_match_only gating (zero cross-topic leakage vs matched averaging)
        cfg_concept = CartridgeRuntimeConfig(
            name="lexical_concept_test",
            version="2.0",
            style_type="none",
            concept_mode="lexical_match_only",
            concept_layers=[1],
            concept_coeff=0.6,
            keyword_patches={"玫瑰": self.vec_rose, "狐狸": self.vec_fox},
        )
        try:
            # Unrelated prompt -> exact zero delta
            backend.attach_cartridge(
                model,
                cfg_concept,
                tokenizer=self.tokenizer,
                prompt_text="今天下午讨论季度服务器预算",
            )
            h_unmatched = forward_fn(seq_ids)
            self.assertEqual(float(np.max(np.abs(h_unmatched - h_base))), 0.0)
        finally:
            backend.remove_hooks(model)

        try:
            # Both terms matched -> averaged vector applied on content positions, 0 on special tokens
            backend.attach_cartridge(
                model,
                cfg_concept,
                tokenizer=self.tokenizer,
                prompt_text="玫瑰与狐狸在夕阳下交谈",
            )
            h_matched = forward_fn(seq_ids)
            delta_matched = h_matched - h_base
            expected_vec = 0.6 * 0.5 * (self.vec_rose + self.vec_fox)
            self.assertEqual(float(np.max(np.abs(delta_matched[:, special_positions, :]))), 0.0)
            self.assertLess(
                float(np.max(np.abs(delta_matched[0, 1, :] - expected_vec))),
                1e-5,
            )
        finally:
            backend.remove_hooks(model)

        # 5. Logic Soft Prompt first-pass prefix injection + decode-step non-interference
        cfg_logic = CartridgeRuntimeConfig(
            name="logic_prefix_test",
            version="2.0",
            style_type="none",
            concept_mode="none",
            logic_prompt=self.logic_prompt,
            logic_coeff=1.5,
        )
        prefixed_seq = backend.prepare_token_ids_with_logic(seq_ids, cfg_logic, self.tokenizer)
        self.assertEqual(len(prefixed_seq), 3 + len(seq_ids))
        try:
            backend.attach_cartridge(model, cfg_logic, tokenizer=self.tokenizer)
            h_prefill = forward_fn(prefixed_seq)
            # Second call simulates subsequent decode step -> _is_first_pass is False so not overwritten
            h_decode = forward_fn([12, 15, 16])
        finally:
            backend.remove_hooks(model)

        h_unhooked_decode = forward_fn([12, 15, 16])
        self.assertLess(float(np.max(np.abs(h_decode - h_unhooked_decode))), 1e-6)
        h_raw_prefixed = forward_fn(prefixed_seq)
        self.assertGreater(float(np.max(np.abs(h_prefill[:, :3, :] - h_raw_prefixed[:, :3, :]))), 1e-2)

    @unittest.skipUnless(HAS_MLX, "MLX not installed")
    def test_mlx_backend_hooks_and_class_level_restoration(self):
        import mlx.core as mx

        model = self._build_mlx_toy_model()

        def forward_mlx(token_ids):
            arr = mx.array([token_ids], dtype=mx.int32)
            out = model(arr)
            mx.eval(out)
            return np.array(out, dtype=np.float32)

        LayerType = type(model.model.layers[0])
        EmbedType = type(model.model.embed_tokens)
        orig_layer_call = LayerType.__call__
        orig_embed_call = EmbedType.__call__

        backend = create_backend("mlx")
        h_before = forward_mlx([1, 12, 15, 2])

        cfg_v2 = CartridgeRuntimeConfig(
            name="v2_sae_mlx",
            version="2.0",
            style_type="sae_soft_clamp",
            style_layers=[0],
            style_coeff=1.0,
            W_enc_slice=self.W_enc_slice,
            W_dec_slice=self.W_dec_slice,
            b_enc_slice=self.b_enc_slice,
            theta_slice=self.theta_slice,
            target_levels=np.array([3.0, 3.0, 3.0], dtype=np.float32),
            beta=4.0,
            max_delta_ratio=0.25,
            concept_mode="lexical_match_only",
            concept_layers=[1],
            concept_coeff=0.4,
            keyword_patches={"玫瑰": self.vec_rose},
        )
        backend.attach_cartridge(model, cfg_v2, tokenizer=self.tokenizer, prompt_text="一朵玫瑰")
        try:
            # Verify strictly class-level patching (NEVER instance-level __dict__['__call__'])
            self.assertIsNot(LayerType.__call__, orig_layer_call)
            self.assertIsNot(EmbedType.__call__, orig_embed_call)
            self.assertNotIn("__call__", model.model.layers[0].__dict__)
            self.assertNotIn("__call__", model.model.layers[1].__dict__)
            self.assertNotIn("__call__", model.model.embed_tokens.__dict__)

            h_steered_v2 = forward_mlx([1, 12, 15, 2])
            self.assertGreater(float(np.max(np.abs(h_steered_v2 - h_before))), 1e-2)
        finally:
            backend.remove_hooks(model)

        # Verify exact restoration of LayerType.__call__ and EmbedType.__call__
        self.assertIs(LayerType.__call__, orig_layer_call)
        self.assertIs(EmbedType.__call__, orig_embed_call)
        self.assertFalse(hasattr(LayerType, "_original_call"))
        self.assertFalse(hasattr(EmbedType, "_original_call"))
        h_after = forward_mlx([1, 12, 15, 2])
        self.assertEqual(float(np.max(np.abs(h_after - h_before))), 0.0)

        # Run full v2 Soft Clamp + special token mask + norm cap + lexical concept + logic suite
        self._run_v2_soft_clamp_suite("mlx", model, forward_mlx)

        # Verify extract_layer_activations (sequence non-special + last pooling)
        seq_acts = backend.extract_layer_activations(
            model, self.tokenizer, ["AB", "CDE"], target_layer=1, exclude_special_tokens=True
        )
        self.assertEqual(len(seq_acts), 2)
        self.assertEqual(seq_acts[0].hidden_states.shape, (2, self.d_model))
        self.assertEqual(seq_acts[1].hidden_states.shape, (3, self.d_model))
        self.assertTrue(all(tid not in self.tokenizer.all_special_ids for tid in seq_acts[0].token_ids))

        pooled = backend.extract_layer_activations(
            model, self.tokenizer, ["AB", "CDE"], target_layer=1, pooling="last"
        )
        self.assertEqual(pooled.shape, (2, self.d_model))
        self.assertLess(float(np.max(np.abs(pooled[0] - seq_acts[0].hidden_states[-1]))), 1e-6)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_torch_backend_hooks_and_parity_with_mlx(self):
        import torch

        model = self._build_torch_toy_model()

        def forward_torch(token_ids):
            with torch.no_grad():
                t = torch.tensor([token_ids], dtype=torch.long)
                return model(t).cpu().numpy()

        self._run_v2_soft_clamp_suite("torch", model, forward_torch)

        backend = create_backend("torch")
        seq_acts = backend.extract_layer_activations(
            model, self.tokenizer, ["AB", "CDE"], target_layer=1, exclude_special_tokens=True
        )
        self.assertEqual(seq_acts[0].hidden_states.shape, (2, self.d_model))
        self.assertEqual(seq_acts[1].hidden_states.shape, (3, self.d_model))

        # Cross-backend numerical parity check when MLX is also present
        if HAS_MLX:
            import mlx.core as mx

            mlx_model = self._build_mlx_toy_model()
            mlx_backend = create_backend("mlx")

            cfg_shared = CartridgeRuntimeConfig(
                name="cross_backend_parity",
                version="2.0",
                style_type="sae_soft_clamp",
                style_layers=[1],
                style_coeff=1.2,
                W_enc_slice=self.W_enc_slice,
                W_dec_slice=self.W_dec_slice,
                b_enc_slice=self.b_enc_slice,
                theta_slice=self.theta_slice,
                target_levels=np.array([3.0, 3.0, 3.0], dtype=np.float32),
                beta=4.0,
                max_delta_ratio=0.25,
                concept_mode="lexical_match_only",
                concept_layers=[0],
                concept_coeff=0.5,
                keyword_patches={"玫瑰": self.vec_rose},
                logic_prompt=self.logic_prompt,
                logic_coeff=1.0,
            )
            test_ids = [0, 0, 0, 1, 14, 17, 4, 2]
            try:
                backend.attach_cartridge(
                    model, cfg_shared, tokenizer=self.tokenizer, prompt_text="一朵玫瑰"
                )
                mlx_backend.attach_cartridge(
                    mlx_model, cfg_shared, tokenizer=self.tokenizer, prompt_text="一朵玫瑰"
                )
                out_pt = forward_torch(test_ids)
                out_mx_arr = mlx_model(mx.array([test_ids], dtype=mx.int32))
                mx.eval(out_mx_arr)
                out_mx = np.array(out_mx_arr, dtype=np.float32)
                self.assertLess(
                    float(np.max(np.abs(out_pt - out_mx))),
                    1e-5,
                    "MLXBackend and TorchBackend forward outputs diverged on identical weights & cartridge!",
                )
            finally:
                backend.remove_hooks(model)
                mlx_backend.remove_hooks(mlx_model)

    def test_multimodal_qwen3_5_backbone_resolvers_and_manifest_loaders(self):
        # Verify both MLX Qwen3.5 (model.language_model.model.layers)
        # and HF Qwen3_5ForConditionalGeneration (model.model.language_model.layers) layouts
        class DummyEmbed:
            pass

        class DummyTextInner:
            def __init__(self):
                self.embed_tokens = DummyEmbed()
                self.layers = ["L0", "L1", "L2"]

        # Layout A: model.language_model.model.{layers, embed_tokens} (MLX Qwen3.5)
        class DummyMLXQwen35Wrapper:
            def __init__(self):
                self.language_model = type("LM", (), {"model": DummyTextInner()})()

        m_mlx = DummyMLXQwen35Wrapper()
        self.assertEqual(get_transformer_layers(m_mlx), ["L0", "L1", "L2"])
        self.assertIsInstance(get_embed_tokens(m_mlx), DummyEmbed)
        replacement = DummyEmbed()
        set_embed_tokens(m_mlx, replacement)
        self.assertIs(get_embed_tokens(m_mlx), replacement)

        # Layout B: model.model.language_model.{layers, embed_tokens} (HF Qwen3_5ForConditionalGeneration)
        class DummyHFQwen35Wrapper:
            def __init__(self):
                self.model = type("Inner", (), {"language_model": DummyTextInner()})()

        m_hf = DummyHFQwen35Wrapper()
        self.assertEqual(get_transformer_layers(m_hf), ["L0", "L1", "L2"])
        replacement2 = DummyEmbed()
        set_embed_tokens(m_hf, replacement2)
        self.assertIs(get_embed_tokens(m_hf), replacement2)

        # Verify resolve_backend_name accepts valid names
        self.assertIn(resolve_backend_name("auto"), ("mlx", "torch"))
        self.assertEqual(resolve_backend_name("mlx"), "mlx")
        self.assertEqual(resolve_backend_name("torch"), "torch")

        # Verify load_cartridge_bundle rejects v1 / .pt manifests and loads v2.x cleanly
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Missing version -> ValueError
            v1_missing_ver = os.path.join(tmpdir, "cart_v1_missing_ver")
            os.makedirs(v1_missing_ver)
            with open(os.path.join(v1_missing_ver, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "name": "LittlePrinceV1",
                        "base_model": "Qwen2.5-7B",
                        "layers": {"style": [15], "concept": [10]},
                    },
                    f,
                )
            with self.assertRaises(ValueError):
                load_cartridge_bundle(v1_missing_ver)

            # 2. Explicit version "1.0" -> ValueError
            v1_explicit_ver = os.path.join(tmpdir, "cart_v1_explicit_ver")
            os.makedirs(v1_explicit_ver)
            with open(os.path.join(v1_explicit_ver, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"version": "1.0", "name": "LegacyV1"}, f)
            with self.assertRaises(ValueError):
                load_cartridge_bundle(v1_explicit_ver)

            # 3. style.type == "repe_vector" -> ValueError
            v1_repe_dir = os.path.join(tmpdir, "cart_repe")
            os.makedirs(v1_repe_dir)
            with open(os.path.join(v1_repe_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "2.0",
                        "name": "BadRepe",
                        "style": {"type": "repe_vector", "layers": [15]},
                    },
                    f,
                )
            with self.assertRaises(ValueError):
                load_cartridge_bundle(v1_repe_dir)

            # 4. concept.mode == "global_vector" -> ValueError
            v1_global_dir = os.path.join(tmpdir, "cart_global_vec")
            os.makedirs(v1_global_dir)
            with open(os.path.join(v1_global_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "2.0",
                        "name": "BadGlobalConcept",
                        "style": {"type": "none"},
                        "concept": {"mode": "global_vector", "layers": [10]},
                    },
                    f,
                )
            with self.assertRaises(ValueError):
                load_cartridge_bundle(v1_global_dir)

            # 5. Legacy .pt weights -> ValueError
            v1_pt_dir = os.path.join(tmpdir, "cart_pt")
            os.makedirs(v1_pt_dir)
            with open(os.path.join(v1_pt_dir, "keyword_patch.pt"), "wb") as f:
                f.write(b"dummy")
            with open(os.path.join(v1_pt_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "2.0",
                        "name": "BadPtConcept",
                        "style": {"type": "none"},
                        "concept": {"mode": "lexical_match_only", "file": "keyword_patch.pt"},
                    },
                    f,
                )
            with self.assertRaises(ValueError):
                load_cartridge_bundle(v1_pt_dir)

            v2_dir = os.path.join(tmpdir, "cart_v2")
            os.makedirs(v2_dir)
            save_sae_slice_safetensors(
                os.path.join(v2_dir, "style_sae_slice.safetensors"),
                {
                    "W_enc_slice": self.W_enc_slice,
                    "W_dec_slice": self.W_dec_slice,
                    "b_enc_slice": self.b_enc_slice,
                    "theta_slice": self.theta_slice,
                    "target_levels": np.array([2.0, 2.5, 3.0], dtype=np.float32),
                    "feature_indices": np.array([3, 9, 14], dtype=np.int32),
                },
            )
            save_safetensors_numpy(
                {"玫瑰": self.vec_rose, "狐狸": self.vec_fox},
                os.path.join(v2_dir, "keyword_patch.safetensors"),
            )
            save_safetensors_numpy(
                {"logic_prompt": self.logic_prompt},
                os.path.join(v2_dir, "logic_prompt.safetensors"),
            )
            with open(os.path.join(v2_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "2.0",
                        "name": "LittlePrinceV2",
                        "base_model": "Qwen3.5-27B",
                        "style": {
                            "type": "sae_soft_clamp",
                            "layer": 42,
                            "file": "style_sae_slice.safetensors",
                            "default_alpha": 1.0,
                            "beta": 4.0,
                            "max_delta_ratio": 0.25,
                        },
                        "concept": {
                            "mode": "lexical_match_only",
                            "layers": [8],
                            "file": "keyword_patch.safetensors",
                            "default_coeff": 0.5,
                        },
                        "logic": {
                            "type": "prefix_soft_tokens",
                            "file": "logic_prompt.safetensors",
                            "default_coeff": 1.0,
                        },
                    },
                    f,
                )

            c2 = load_cartridge_bundle(v2_dir)
            self.assertEqual(c2.version, "2.0")
            self.assertEqual(c2.style_type, "sae_soft_clamp")
            self.assertEqual(c2.style_layers, [42])
            self.assertEqual(c2.concept_mode, "lexical_match_only")
            self.assertEqual(c2.concept_layers, [8])
            self.assertEqual(set(c2.keyword_patches.keys()), {"玫瑰", "狐狸"})
            self.assertEqual(c2.W_enc_slice.shape, (3, self.d_model))
            self.assertEqual(c2.W_dec_slice.shape, (self.d_model, 3))

            # 6. Version "2.2" manifest loads cleanly
            v22_dir = os.path.join(tmpdir, "cart_v22")
            os.makedirs(v22_dir)
            save_safetensors_numpy(
                {"logic_prompt": self.logic_prompt},
                os.path.join(v22_dir, "logic_prompt.safetensors"),
            )
            with open(os.path.join(v22_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "2.2",
                        "name": "LittlePrinceV2_2",
                        "base_model": "Qwen/Qwen3-8B",
                        "style": {"type": "none"},
                        "concept": {"mode": "disabled"},
                        "logic": {"file": "logic_prompt.safetensors", "default_coeff": 1.0},
                    },
                    f,
                )
            c22 = load_cartridge_bundle(v22_dir)
            self.assertEqual(c22.version, "2.2")
            self.assertIsNotNone(c22.logic_prompt)

            # 7. Real on-disk v2.1/v2.2 soul cartridges (if present in repo) continue loading cleanly
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            for rel_cart in (
                os.path.join("cartridges", "Qwen3-8B_小王子_v2_1_soul"),
                os.path.join("cartridges", "Qwen3-8B_小王子_v2_2_soul"),
            ):
                disk_cart = os.path.join(repo_root, rel_cart)
                if os.path.isfile(os.path.join(disk_cart, "manifest.json")):
                    loaded_disk = load_cartridge_bundle(disk_cart)
                    self.assertTrue(loaded_disk.version.startswith("2"))


if __name__ == "__main__":
    unittest.main()
