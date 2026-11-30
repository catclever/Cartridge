"""
Unit Tests for Alidade Console BIOS Prose Clutch Integration (#009).

Covers:
  1. `AlidadeDialSlice` / `AlidadeConsoleSlice` / `AlidadeRuntimeConfig` validation
     (disjoint dial indices, `d_content_guard`, `softplus` rejection, `4-bit` rejection,
     `apply_b_dec_to_input` branching, `opening_anti_shell_dir` normalization).
  2. Lossless `.safetensors` + `_config.json` & embedded metadata round-trip serialization,
     plus `manifest.json["alidade"]` & `export_composed_cartridge` compatibility.
  3. Latest-turn isolation (`probe_alidade_gate` ignores 1,200+ token prior technical turns)
     and O(1) non-chat `WMT21` short-circuit (`gate_g == 0.0` with 0 forward passes).
  4. `TorchBackend` vs independent NumPy reference `< 1e-5` parity:
     - `gate_g > 0` with `clutch_p_soft` prepended once on prefill + `clutch_console_scale = 0.0` bypass
     - `gate_g == 0` bit-identical passthrough (`0` virtual tokens, `0` residual delta)
     - Console fallback (`enable_clutch=False`) across prefill last-token + cosine-tapered decode steps
     - Coexistence of 4-slot `LayerSaeSlice` + Slot 5 `SynapticBridgeItem` + `AlidadeRuntimeConfig`
  5. `CartridgePlayer` API, CLI parser (`--alidade`, `--no_alidade`, `--alidade_no_clutch`,
     `--alidade_console_scale`), and `/alidade` REPL integration.
  6. Conditional `MLXBackend` Metal tests (`< 1e-5` parity with NumPy/Torch when Metal is available).
"""

import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipeline.backends import (  # noqa: E402
    ALIDADE_FORMAT_ID,
    AlidadeConsoleSlice,
    AlidadeDialSlice,
    AlidadeRuntimeConfig,
    CartridgeRuntimeConfig,
    LayerSaeSlice,
    SynapticBridgeItem,
    compute_alidade_console_delta_np,
    create_backend,
    export_composed_cartridge,
    load_alidade_furnace_safetensors,
    load_cartridge_bundle,
    save_alidade_furnace_safetensors,
)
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


class ToyChatTokenizer:
    """Minimal ChatML tokenizer supporting `<|im_start|>`, `<|im_end|>`, `user`, `assistant`."""

    vocab_size = 128
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    im_start_id = 4
    im_end_id = 5
    user_token_id = 6
    assistant_token_id = 7
    system_token_id = 8
    all_special_ids = [0, 1, 2, 3, 4, 5]
    added_tokens_encoder = {
        "<|im_start|>": 4,
        "<|im_end|>": 5,
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
    }
    chat_template = "chatml"

    def convert_tokens_to_ids(self, tok: str):
        mapping = {
            "<|im_start|>": self.im_start_id,
            "<|im_end|>": self.im_end_id,
            "<pad>": self.pad_token_id,
            "<bos>": self.bos_token_id,
            "<eos>": self.eos_token_id,
            "<unk>": self.unk_token_id,
            "user": self.user_token_id,
            "assistant": self.assistant_token_id,
            "system": self.system_token_id,
        }
        return mapping.get(tok, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = True):
        if text == "user":
            return [self.user_token_id]
        if text == "assistant":
            return [self.assistant_token_id]
        if text == "system":
            return [self.system_token_id]

        tokens = []
        i = 0
        while i < len(text):
            if text.startswith("<|im_start|>user", i):
                tokens.extend([self.im_start_id, self.user_token_id])
                i += len("<|im_start|>user")
            elif text.startswith("<|im_start|>assistant", i):
                tokens.extend([self.im_start_id, self.assistant_token_id])
                i += len("<|im_start|>assistant")
            elif text.startswith("<|im_start|>system", i):
                tokens.extend([self.im_start_id, self.system_token_id])
                i += len("<|im_start|>system")
            elif text.startswith("<|im_start|>", i):
                tokens.append(self.im_start_id)
                i += len("<|im_start|>")
            elif text.startswith("<|im_end|>", i):
                tokens.append(self.im_end_id)
                i += len("<|im_end|>")
            else:
                ch = text[i]
                if ch == "P":  # Prose token -> high dim 0
                    tokens.append(20)
                elif ch == "T":  # Tech token -> high dim 1
                    tokens.append(21)
                elif ch == "N":  # Neutral token
                    tokens.append(22)
                else:
                    tokens.append(30 + (ord(ch) % 40))
                i += 1
        if add_special_tokens and not any(t in (self.im_start_id, self.bos_token_id) for t in tokens):
            tokens = [self.bos_token_id] + tokens
        return tokens

    def decode(self, ids, skip_special_tokens: bool = True):
        out = []
        for idx in ids:
            tid = int(idx)
            if skip_special_tokens and tid in self.all_special_ids:
                continue
            if tid == 20:
                out.append("P")
            elif tid == 21:
                out.append("T")
            elif tid == 22:
                out.append("N")
            elif tid == self.user_token_id:
                out.append("user")
            elif tid == self.assistant_token_id:
                out.append("assistant")
            else:
                out.append("x")
        return "".join(out)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        s = "".join(parts)
        return self.encode(s, add_special_tokens=False) if tokenize else s


def _build_toy_weights(d_model: int = 16, num_layers: int = 3, vocab_size: int = 128, seed: int = 42):
    rng = np.random.default_rng(seed)
    emb = rng.normal(0.0, 0.05, size=(vocab_size, d_model)).astype(np.float32)
    # Orthogonal signal directions for prose (token 20 -> dim 0) and tech (token 21 -> dim 1)
    emb[20] = 0.0
    emb[20, 0] = 2.0
    emb[21] = 0.0
    emb[21, 1] = 2.0
    emb[22] = 0.0
    emb[22, 2] = 1.0
    layer_weights = [
        (0.05 * rng.normal(size=(d_model, d_model))).astype(np.float32)
        for _ in range(num_layers)
    ]
    return emb, layer_weights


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
            self.forward_calls = 0
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab_size, d_model)
            with torch.no_grad():
                self.model.embed_tokens.weight.copy_(torch.from_numpy(emb_np))
            self.model.layers = nn.ModuleList([ToyTorchLayer(w) for w in w_list])
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            with torch.no_grad():
                self.lm_head.weight.copy_(torch.from_numpy(emb_np))

        def forward(self, input_ids):
            self.forward_calls += 1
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
            self.forward_calls = 0
            self.model = ToyMLXBackbone(emb_np, w_list)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            self.lm_head.weight = mx.array(emb_np, dtype=mx.float32)

        def __call__(self, input_ids):
            self.forward_calls += 1
            return self.lm_head(self.model(input_ids))

    return ToyMLXCausalLM(embed_weights, layer_weights)


def _make_synthetic_alidade(
    *,
    d_model: int = 16,
    dial_layer: int = 0,
    console_layers=(1, 2),
    clamp_mode: str = "group_b_threshold_band",
    apply_b_dec_dial: bool = False,
    apply_b_dec_console: bool = False,
    d_content_guard: int | None = 4096,
    allow_pos_b_delta: bool = False,
    with_p_clutch: bool = True,
    k_soft: int = 4,
    opening_dir_gain: float = 0.25,
    opening_window_steps: int = 4,
    steady_register_floor: float = 0.2,
    alpha_pos: float = 0.5,
    alpha_neg: float = 1.3,
    seed: int = 77,
) -> AlidadeRuntimeConfig:
    rng = np.random.default_rng(seed)

    # Dial: dim 0 -> prose intent, dim 1 -> tech intent
    w_enc_prose = np.zeros((2, d_model), dtype=np.float32)
    w_enc_prose[0, 0] = 1.0
    w_enc_prose[1, 3] = 1.0
    w_enc_tech = np.zeros((2, d_model), dtype=np.float32)
    w_enc_tech[0, 1] = 1.0
    w_enc_tech[1, 4] = 1.0

    b_dec_dial = rng.normal(0.0, 0.05, size=(d_model,)).astype(np.float32) if apply_b_dec_dial else None
    slice_prose = AlidadeDialSlice(
        layer=dial_layer,
        factor_name="A",
        feature_indices=np.array([10, 11], dtype=np.int64),
        W_enc=w_enc_prose,
        b_enc=np.zeros((2,), dtype=np.float32),
        theta=np.array([0.2, 0.2], dtype=np.float32),
        ref_levels_p75=np.array([1.0, 1.0], dtype=np.float32),
        apply_b_dec_to_input=apply_b_dec_dial,
        b_dec=b_dec_dial,
    )
    slice_tech = AlidadeDialSlice(
        layer=dial_layer,
        factor_name="B",
        feature_indices=np.array([20, 21], dtype=np.int64),
        W_enc=w_enc_tech,
        b_enc=np.zeros((2,), dtype=np.float32),
        theta=np.array([0.2, 0.2], dtype=np.float32),
        ref_levels_p75=np.array([1.0, 1.0], dtype=np.float32),
        apply_b_dec_to_input=apply_b_dec_dial,
        b_dec=b_dec_dial,
    )

    console_slices = {}
    for idx, l_idx in enumerate(console_layers):
        q, _ = np.linalg.qr(rng.normal(size=(d_model, 5)).astype(np.float64))
        q = q.astype(np.float32)
        b_dec_c = (
            rng.normal(0.0, 0.05, size=(d_model,)).astype(np.float32)
            if apply_b_dec_console
            else None
        )
        console_slices[l_idx] = AlidadeConsoleSlice(
            layer=l_idx,
            pos_indices=np.array([100 + idx, 101 + idx], dtype=np.int64),
            W_enc_pos=np.ascontiguousarray(q[:, :2].T),
            b_enc_pos=np.zeros((2,), dtype=np.float32),
            W_dec_pos=np.ascontiguousarray(q[:, :2]),
            theta_pos=np.array([0.25, 0.25], dtype=np.float32),
            band_width_pos=np.array([0.15, 0.15], dtype=np.float32),
            target_levels_pos=np.array([1.2, 1.0], dtype=np.float32),
            q85_neutral_pos=np.array([-0.30, -0.25], dtype=np.float32),
            sensitivity_G_pos=np.array([0.55, 0.50], dtype=np.float32),
            neg_indices=np.array([200 + idx, 201 + idx], dtype=np.int64),
            W_enc_neg=np.ascontiguousarray(q[:, 2:4].T),
            b_enc_neg=np.zeros((2,), dtype=np.float32),
            W_dec_neg=np.ascontiguousarray(q[:, 2:4]),
            theta_neg=np.array([0.10, 0.10], dtype=np.float32),
            band_width_neg=np.array([0.10, 0.10], dtype=np.float32),
            opening_anti_shell_dir=q[:, 4] * 3.0,  # verifies auto unit-normalization
            opening_dir_scale=1.0 if idx == len(console_layers) - 1 else 0.5,
            apply_b_dec_to_input=apply_b_dec_console,
            b_dec=b_dec_c,
            d_content_guard=d_content_guard,
            allow_pos_b_delta=allow_pos_b_delta,
        )

    p_clutch = None
    if with_p_clutch:
        p_raw = rng.normal(0.0, 1.0, size=(k_soft, d_model)).astype(np.float32)
        p_raw /= np.linalg.norm(p_raw, axis=-1, keepdims=True)
        p_clutch = (p_raw * 0.8).astype(np.float32)

    return AlidadeRuntimeConfig(
        alidade_id="test_alidade_v1",
        model_repo="Qwen/Qwen3-8B",
        dial_layer=dial_layer,
        slice_prose_intent=slice_prose,
        slice_tech_intent=slice_tech,
        w_prose=np.array([2.5, 1.0], dtype=np.float32),
        w_tech=np.array([3.0, 1.0], dtype=np.float32),
        bias=-0.2,
        temperature=1.0,
        gate_deadzone=0.25,
        latest_turn_window_tokens=16,
        skip_prefix_positions=2,
        console_slices=console_slices,
        opening_window_steps=opening_window_steps,
        sensitization_kappa=0.30,
        alpha_pos=alpha_pos,
        alpha_neg=alpha_neg,
        opening_dir_gain=opening_dir_gain,
        steady_register_floor=steady_register_floor,
        max_delta_ratio=0.22,
        clamp_mode=clamp_mode,
        p_clutch=p_clutch,
        clutch_r0=0.8,
        clutch_manifold_band_ratio=0.25,
    )


class TestAlidadeValidationAndSerialization(unittest.TestCase):
    def test_validation_guardrails(self):
        cfg = _make_synthetic_alidade()
        # 1. Opening dir unit-normalized
        for cs in cfg.console_slices.values():
            self.assertAlmostEqual(float(np.linalg.norm(cs.opening_anti_shell_dir)), 1.0, places=5)

        # 2. Disjointness of dial prose/tech indices
        bad_tech = AlidadeDialSlice(
            layer=0,
            factor_name="B",
            feature_indices=np.array([10, 99], dtype=np.int64),  # overlaps 10
            W_enc=cfg.slice_tech_intent.W_enc,
            b_enc=cfg.slice_tech_intent.b_enc,
            theta=cfg.slice_tech_intent.theta,
            ref_levels_p75=cfg.slice_tech_intent.ref_levels_p75,
        )
        with self.assertRaisesRegex(ValueError, "disjoint"):
            AlidadeRuntimeConfig(
                dial_layer=0,
                slice_prose_intent=cfg.slice_prose_intent,
                slice_tech_intent=bad_tech,
                w_prose=cfg.w_prose,
                w_tech=cfg.w_tech,
                bias=0.0,
                console_slices=cfg.console_slices,
            )

        # 3. softplus strictly forbidden
        with self.assertRaisesRegex(ValueError, "softplus"):
            _make_synthetic_alidade(clamp_mode="softplus")
        with self.assertRaisesRegex(ValueError, "softplus"):
            _make_synthetic_alidade(clamp_mode="softplus_floor")

        # 4. d_content_guard rejects B_delta writes
        cs0 = cfg.console_slices[1]
        with self.assertRaisesRegex(ValueError, "d_content_guard"):
            AlidadeConsoleSlice(
                layer=1,
                pos_indices=np.array([4096, 10], dtype=np.int64),
                W_enc_pos=cs0.W_enc_pos,
                b_enc_pos=cs0.b_enc_pos,
                W_dec_pos=cs0.W_dec_pos,
                theta_pos=cs0.theta_pos,
                band_width_pos=cs0.band_width_pos,
                target_levels_pos=cs0.target_levels_pos,
                q85_neutral_pos=cs0.q85_neutral_pos,
                sensitivity_G_pos=cs0.sensitivity_G_pos,
                neg_indices=cs0.neg_indices,
                W_enc_neg=cs0.W_enc_neg,
                b_enc_neg=cs0.b_enc_neg,
                W_dec_neg=cs0.W_dec_neg,
                theta_neg=cs0.theta_neg,
                band_width_neg=cs0.band_width_neg,
                opening_anti_shell_dir=cs0.opening_anti_shell_dir,
                d_content_guard=4096,
                allow_pos_b_delta=False,
            )

        # allow_pos_b_delta=True allows pos_indices >= 4096, while neg_indices >= 4096 still rejected
        cs_allow_pos = AlidadeConsoleSlice(
            layer=1,
            pos_indices=np.array([4096, 10], dtype=np.int64),
            W_enc_pos=cs0.W_enc_pos,
            b_enc_pos=cs0.b_enc_pos,
            W_dec_pos=cs0.W_dec_pos,
            theta_pos=cs0.theta_pos,
            band_width_pos=cs0.band_width_pos,
            target_levels_pos=cs0.target_levels_pos,
            q85_neutral_pos=cs0.q85_neutral_pos,
            sensitivity_G_pos=cs0.sensitivity_G_pos,
            neg_indices=cs0.neg_indices,
            W_enc_neg=cs0.W_enc_neg,
            b_enc_neg=cs0.b_enc_neg,
            W_dec_neg=cs0.W_dec_neg,
            theta_neg=cs0.theta_neg,
            band_width_neg=cs0.band_width_neg,
            opening_anti_shell_dir=cs0.opening_anti_shell_dir,
            d_content_guard=4096,
            allow_pos_b_delta=True,
        )
        self.assertEqual(cs_allow_pos.pos_indices[0], 4096)

        with self.assertRaisesRegex(ValueError, "d_content_guard"):
            AlidadeConsoleSlice(
                layer=1,
                pos_indices=cs0.pos_indices,
                W_enc_pos=cs0.W_enc_pos,
                b_enc_pos=cs0.b_enc_pos,
                W_dec_pos=cs0.W_dec_pos,
                theta_pos=cs0.theta_pos,
                band_width_pos=cs0.band_width_pos,
                target_levels_pos=cs0.target_levels_pos,
                q85_neutral_pos=cs0.q85_neutral_pos,
                sensitivity_G_pos=cs0.sensitivity_G_pos,
                neg_indices=np.array([4096, 200], dtype=np.int64),
                W_enc_neg=cs0.W_enc_neg,
                b_enc_neg=cs0.b_enc_neg,
                W_dec_neg=cs0.W_dec_neg,
                theta_neg=cs0.theta_neg,
                band_width_neg=cs0.band_width_neg,
                opening_anti_shell_dir=cs0.opening_anti_shell_dir,
                d_content_guard=4096,
                allow_pos_b_delta=True,
            )

        # 5. apply_b_dec_to_input branching
        x = np.ones((2, 16), dtype=np.float32) * 0.4
        b_dec = np.full((16,), 0.3, dtype=np.float32)
        sl_false = AlidadeDialSlice(
            layer=0,
            factor_name="A",
            feature_indices=np.array([1, 2], dtype=np.int64),
            W_enc=np.eye(2, 16, dtype=np.float32),
            b_enc=np.zeros((2,), dtype=np.float32),
            theta=np.array([0.05, 0.05], dtype=np.float32),
            ref_levels_p75=np.array([1.0, 1.0], dtype=np.float32),
            apply_b_dec_to_input=False,
            b_dec=b_dec,
        )
        sl_true = AlidadeDialSlice(
            layer=0,
            factor_name="A",
            feature_indices=np.array([1, 2], dtype=np.int64),
            W_enc=np.eye(2, 16, dtype=np.float32),
            b_enc=np.zeros((2,), dtype=np.float32),
            theta=np.array([0.05, 0.05], dtype=np.float32),
            ref_levels_p75=np.array([1.0, 1.0], dtype=np.float32),
            apply_b_dec_to_input=True,
            b_dec=b_dec,
        )
        np.testing.assert_allclose(sl_false.encode_normalized(x), 0.4, atol=1e-6)
        np.testing.assert_allclose(sl_true.encode_normalized(x), 0.1, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "b_dec is None"):
            AlidadeDialSlice(
                layer=0,
                factor_name="A",
                feature_indices=np.array([1, 2], dtype=np.int64),
                W_enc=np.eye(2, 16, dtype=np.float32),
                b_enc=np.zeros((2,), dtype=np.float32),
                theta=np.array([0.05, 0.05], dtype=np.float32),
                ref_levels_p75=np.array([1.0, 1.0], dtype=np.float32),
                apply_b_dec_to_input=True,
                b_dec=None,
            )

    def test_safetensors_and_manifest_round_trip(self):
        cfg = _make_synthetic_alidade(apply_b_dec_dial=True, apply_b_dec_console=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            st_path = os.path.join(tmpdir, "qwen3_8b_alidade_v1.safetensors")
            out_st, out_cfg = save_alidade_furnace_safetensors(st_path, cfg)
            self.assertTrue(os.path.isfile(out_st))
            self.assertTrue(os.path.isfile(out_cfg))
            with open(out_cfg, "r", encoding="utf-8") as f:
                meta_json = json.load(f)
            self.assertEqual(meta_json["format"], ALIDADE_FORMAT_ID)

            # File load + dir auto-discovery load
            loaded_file = load_alidade_furnace_safetensors(out_st)
            loaded_dir = load_alidade_furnace_safetensors(tmpdir)
            for loaded in (loaded_file, loaded_dir):
                self.assertEqual(loaded.alidade_id, cfg.alidade_id)
                self.assertEqual(loaded.dial_layer, cfg.dial_layer)
                self.assertEqual(loaded.clamp_mode, cfg.clamp_mode)
                self.assertAlmostEqual(loaded.bias, cfg.bias, places=6)
                self.assertAlmostEqual(loaded.gate_deadzone, cfg.gate_deadzone, places=6)
                np.testing.assert_array_equal(
                    loaded.slice_prose_intent.feature_indices,
                    cfg.slice_prose_intent.feature_indices,
                )
                np.testing.assert_allclose(loaded.w_prose, cfg.w_prose, atol=1e-6)
                np.testing.assert_allclose(loaded.p_clutch, cfg.p_clutch, atol=1e-6)
                self.assertEqual(sorted(loaded.console_slices.keys()), sorted(cfg.console_slices.keys()))
                for l_idx, cs in cfg.console_slices.items():
                    lcs = loaded.console_slices[l_idx]
                    np.testing.assert_allclose(lcs.q85_neutral_pos, cs.q85_neutral_pos, atol=1e-6)
                    np.testing.assert_allclose(lcs.sensitivity_G_pos, cs.sensitivity_G_pos, atol=1e-6)
                    np.testing.assert_allclose(lcs.b_dec, cs.b_dec, atol=1e-6)

            # Embedded safetensors metadata fallback when _config.json is removed
            os.remove(out_cfg)
            loaded_meta_only = load_alidade_furnace_safetensors(out_st)
            np.testing.assert_allclose(loaded_meta_only.w_tech, cfg.w_tech, atol=1e-6)

            # manifest.json backward compatibility: without alidade vs with alidade
            base_dir = os.path.join(tmpdir, "base_cart")
            os.makedirs(base_dir, exist_ok=True)
            with open(os.path.join(base_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"version": "2.0", "name": "Legacy", "base_model": "Qwen/Qwen3-8B"}, f)
            loaded_legacy = load_cartridge_bundle(base_dir)
            self.assertIsNone(loaded_legacy.alidade)

            composed_dir = os.path.join(tmpdir, "composed_with_alidade")
            base_with_a = CartridgeRuntimeConfig(
                name="WithAlidade",
                version="2.0",
                base_model="Qwen/Qwen3-8B",
                clamp_mode="group_b_threshold_band",
                alidade=cfg,
                alidade_enabled=True,
                alidade_enable_clutch=True,
                alidade_clutch_console_scale=0.15,
            )
            export_composed_cartridge(composed_dir, base_with_a)
            with open(os.path.join(composed_dir, "manifest.json"), "r", encoding="utf-8") as f:
                comp_manifest = json.load(f)
            self.assertIn("alidade", comp_manifest)
            reloaded = load_cartridge_bundle(composed_dir)
            self.assertIsNotNone(reloaded.alidade)
            self.assertAlmostEqual(reloaded.alidade_clutch_console_scale, 0.15, places=6)


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TestAlidadeTorchRuntimeAndParity(unittest.TestCase):
    def test_4bit_rejection(self):
        emb, layers = _build_toy_weights()
        model = _make_torch_toy(emb, layers)
        tok = ToyChatTokenizer()
        cfg = _make_synthetic_alidade()

        backend_4bit = create_backend("torch", precision="4bit", device_map="cpu")
        rt = CartridgeRuntimeConfig(alidade=cfg, alidade_enabled=True)
        with self.assertRaisesRegex(ValueError, "4-bit"):
            backend_4bit.attach_cartridge(model, rt, tokenizer=tok)

        with self.assertRaisesRegex(ValueError, "4-bit"):
            CartridgePlayer(
                model=model,
                tokenizer=tok,
                backend="torch",
                precision="4bit",
                alidade_path=cfg,
                quiet=True,
            )

    def test_latest_turn_isolation_and_non_chat_o1_short_circuit(self):
        emb, layers = _build_toy_weights()
        model = _make_torch_toy(emb, layers)
        tok = ToyChatTokenizer()
        cfg = _make_synthetic_alidade()
        rt = CartridgeRuntimeConfig(
            alidade=cfg,
            alidade_enabled=True,
            alidade_enable_clutch=True,
            alidade_clutch_console_scale=0.0,
            alidade_require_chat_turn=True,
        )
        backend = create_backend("torch", precision="fp32", device_map="cpu")

        # 1. O(1) short-circuit on non-chat WMT21-style raw text -> ZERO forward calls!
        raw_wmt = tok.encode("PPPPPPPPPP", add_special_tokens=True)
        calls_before = model.forward_calls
        gate_wmt, tel_wmt = backend.probe_alidade_gate(model, tok, raw_wmt, rt)
        self.assertEqual(model.forward_calls, calls_before)
        self.assertEqual(gate_wmt, 0.0)
        self.assertTrue(tel_wmt["short_circuited"])
        self.assertFalse(tel_wmt["chat_turn_detected"])

        # 2. Multi-turn isolation: 1,300+ tech tokens in earlier turn, short prose in latest turn
        msgs = [
            {"role": "user", "content": "T" * 1300},
            {"role": "assistant", "content": "T" * 200},
            {"role": "user", "content": "PPPP"},
        ]
        chat_prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        chat_ids = tok.encode(chat_prompt, add_special_tokens=False)
        self.assertGreater(len(chat_ids), 1500)

        gate_prose, tel_prose = backend.probe_alidade_gate(model, tok, chat_ids, rt)
        self.assertGreater(gate_prose, 0.5)
        self.assertTrue(tel_prose["chat_turn_detected"])
        self.assertFalse(tel_prose["short_circuited"])

        # Flip latest user turn to tech -> gate drops below deadzone (0.0)
        msgs_tech = [
            {"role": "user", "content": "P" * 300},
            {"role": "assistant", "content": "P" * 100},
            {"role": "user", "content": "TTTT"},
        ]
        tech_prompt = tok.apply_chat_template(msgs_tech, tokenize=False, add_generation_prompt=True)
        tech_ids = tok.encode(tech_prompt, add_special_tokens=False)
        gate_tech, _ = backend.probe_alidade_gate(model, tok, tech_ids, rt)
        self.assertEqual(gate_tech, 0.0)

    def test_torch_vs_numpy_parity_clutch_passthrough_and_console(self):
        import torch

        emb, layer_weights = _build_toy_weights(d_model=16, num_layers=3)
        model = _make_torch_toy(emb, layer_weights)
        tok = ToyChatTokenizer()
        cfg = _make_synthetic_alidade(
            dial_layer=0,
            console_layers=(1, 2),
            apply_b_dec_console=True,
            with_p_clutch=True,
            k_soft=4,
            opening_dir_gain=0.30,
            opening_window_steps=3,
            steady_register_floor=0.25,
        )
        backend = create_backend("torch", precision="fp32", device_map="cpu")

        prose_prompt = tok.apply_chat_template(
            [{"role": "user", "content": "PPPPPP"}], tokenize=False, add_generation_prompt=True
        )
        prose_ids = tok.encode(prose_prompt, add_special_tokens=False)

        # Case A: gate_g > 0 with L0 clutch_p_soft + console bypass (clutch_console_scale=0.0)
        rt_clutch = CartridgeRuntimeConfig(
            alidade=cfg,
            alidade_enabled=True,
            alidade_enable_clutch=True,
            alidade_clutch_console_scale=0.0,
            alidade_require_chat_turn=True,
        )
        gate_g, _ = backend.probe_alidade_gate(model, tok, prose_ids, rt_clutch)
        self.assertGreater(gate_g, 0.5)

        try:
            backend.attach_cartridge(
                model, rt_clutch, tokenizer=tok, preprobed_alidade_gate=gate_g
            )
            full_ids = backend.prepare_token_ids_with_prefixes(
                prose_ids, rt_clutch, tokenizer=tok, alidade_gate_g=gate_g
            )
            self.assertEqual(len(full_ids), cfg.p_clutch.shape[0] + len(prose_ids))
            with torch.no_grad():
                logits_pt = model(torch.tensor([full_ids], dtype=torch.long)).numpy()
        finally:
            backend.remove_hooks(model)

        tel_a = backend.get_last_alidade_telemetry()
        self.assertTrue(tel_a["clutch_attached"])
        self.assertFalse(tel_a["console_active"])
        self.assertEqual(tel_a["console_steps"], 0)

        # NumPy reference with p_clutch prepended & zero console delta
        h_np = emb[full_ids].astype(np.float32)[None, :, :]
        h_np[:, : cfg.p_clutch.shape[0], :] = cfg.p_clutch[None, :, :]
        for w in layer_weights:
            h_np = (h_np + h_np @ w.T).astype(np.float32)
        logits_np = h_np @ emb.T
        np.testing.assert_allclose(logits_pt, logits_np, atol=1e-5, rtol=1e-5)

        # Case B: gate_g == 0 bit-identical passthrough (tech prompt -> 0 virtual tokens, 0 delta)
        tech_prompt = tok.apply_chat_template(
            [{"role": "user", "content": "TTTTTT"}], tokenize=False, add_generation_prompt=True
        )
        tech_ids = tok.encode(tech_prompt, add_special_tokens=False)
        gate_zero, _ = backend.probe_alidade_gate(model, tok, tech_ids, rt_clutch)
        self.assertEqual(gate_zero, 0.0)

        with torch.no_grad():
            logits_base = model(torch.tensor([tech_ids], dtype=torch.long)).numpy()
        try:
            backend.attach_cartridge(
                model, rt_clutch, tokenizer=tok, preprobed_alidade_gate=gate_zero
            )
            ids_zero = backend.prepare_token_ids_with_prefixes(
                tech_ids, rt_clutch, tokenizer=tok, alidade_gate_g=gate_zero
            )
            self.assertEqual(ids_zero, tech_ids)
            with torch.no_grad():
                logits_passthru = model(torch.tensor([ids_zero], dtype=torch.long)).numpy()
        finally:
            backend.remove_hooks(model)
        self.assertEqual(float(np.max(np.abs(logits_passthru - logits_base))), 0.0)

        # Case C: Console fallback (enable_clutch=False) across prefill + decode steps
        rt_console = CartridgeRuntimeConfig(
            alidade=cfg,
            alidade_enabled=True,
            alidade_enable_clutch=False,
            alidade_require_chat_turn=True,
        )
        try:
            backend.attach_cartridge(
                model, rt_console, tokenizer=tok, preprobed_alidade_gate=gate_g
            )
            # Prefill (step=0, last token only)
            with torch.no_grad():
                logits_prefill = model(torch.tensor([prose_ids], dtype=torch.long)).numpy()
            # Decode steps 1, 2, 3 (tests cosine taper + steady floor)
            decode_logits = []
            for tok_id in (20, 22, 20):
                with torch.no_grad():
                    decode_logits.append(
                        model(torch.tensor([[tok_id]], dtype=torch.long)).numpy()
                    )
            # Decode on special token (<|im_end|>) -> console delta must be masked to 0
            with torch.no_grad():
                logits_spec_decode = model(
                    torch.tensor([[tok.im_end_id]], dtype=torch.long)
                ).numpy()
        finally:
            backend.remove_hooks(model)

        tel_c = backend.get_last_alidade_telemetry()
        self.assertFalse(tel_c["clutch_attached"])
        self.assertTrue(tel_c["console_active"])
        self.assertEqual(tel_c["console_steps"], 5)  # prefill + 4 decode passes

        # NumPy reference for prefill + decode steps
        h_ref = emb[prose_ids].astype(np.float32)[None, :, :]
        for l_idx, w in enumerate(layer_weights):
            h_ref = (h_ref + h_ref @ w.T).astype(np.float32)
            if l_idx in cfg.console_slices:
                dc = compute_alidade_console_delta_np(
                    h_ref[:, -1:, :], cfg.console_slices[l_idx], cfg, gate_g, step=0
                )
                h_ref[:, -1:, :] = h_ref[:, -1:, :] + dc
        np.testing.assert_allclose(logits_prefill, h_ref @ emb.T, atol=1e-5, rtol=1e-5)

        for step_idx, tok_id in enumerate((20, 22, 20), start=1):
            h_dec = emb[[tok_id]].astype(np.float32)[None, :, :]
            for l_idx, w in enumerate(layer_weights):
                h_dec = (h_dec + h_dec @ w.T).astype(np.float32)
                if l_idx in cfg.console_slices:
                    dc = compute_alidade_console_delta_np(
                        h_dec, cfg.console_slices[l_idx], cfg, gate_g, step=step_idx
                    )
                    h_dec = h_dec + dc
            np.testing.assert_allclose(decode_logits[step_idx - 1], h_dec @ emb.T, atol=1e-5, rtol=1e-5)

        # Special token decode -> zero delta -> identical to unsteered single-token pass
        with torch.no_grad():
            logits_spec_base = model(torch.tensor([[tok.im_end_id]], dtype=torch.long)).numpy()
        np.testing.assert_allclose(logits_spec_decode, logits_spec_base, atol=1e-6)

    def test_coexistence_4slot_plus_bridge_plus_alidade(self):
        import torch

        emb, layer_weights = _build_toy_weights(d_model=16, num_layers=3)
        model = _make_torch_toy(emb, layer_weights)
        tok = ToyChatTokenizer()
        cfg = _make_synthetic_alidade(dial_layer=0, console_layers=(1, 2), k_soft=3)

        rng = np.random.default_rng(99)
        q, _ = np.linalg.qr(rng.normal(size=(16, 6)).astype(np.float64))
        q = q.astype(np.float32)

        style_slice = LayerSaeSlice(
            layer=2,
            role="style",
            clamp_mode="group_b_threshold_band",
            W_enc_pos=np.ascontiguousarray(q[:, :2].T),
            W_dec_pos=np.ascontiguousarray(q[:, :2]),
            b_enc_pos=np.zeros((2,), dtype=np.float32),
            theta_pos=np.array([0.05, 0.05], dtype=np.float32),
            band_width_pos=np.array([0.1, 0.1], dtype=np.float32),
            target_levels_pos=np.array([1.0, 1.0], dtype=np.float32),
            pos_indices=np.array([0, 1], dtype=np.int32),
            alpha_pos=0.5,
        )
        bridge = SynapticBridgeItem(
            bridge_id="b_test",
            src_layer=0,
            dst_layer=2,
            A_feature_indices=np.array([1], dtype=np.int64),
            A_W_enc=np.ascontiguousarray(q[:, 2:3].T),
            A_b_enc=np.zeros((1,), dtype=np.float32),
            A_theta=np.array([0.1], dtype=np.float32),
            A_ref_levels_p75=np.array([1.0], dtype=np.float32),
            B_feature_indices=np.array([2], dtype=np.int64),
            B_W_enc=np.ascontiguousarray(q[:, 3:4].T),
            B_b_enc=np.zeros((1,), dtype=np.float32),
            B_theta=np.array([0.1], dtype=np.float32),
            B_ref_levels_p75=np.array([1.0], dtype=np.float32),
            C_pos_indices=np.array([3], dtype=np.int64),
            C_W_enc_pos=np.ascontiguousarray(q[:, 4:5].T),
            C_b_enc_pos=np.zeros((1,), dtype=np.float32),
            C_W_dec_pos=np.ascontiguousarray(q[:, 4:5]),
            C_theta_base_pos=np.array([0.1], dtype=np.float32),
            C_q85_neutral_pos=np.array([-0.2], dtype=np.float32),
            C_sensitivity_G_pos=np.array([0.3], dtype=np.float32),
            C_band_width_pos=np.array([0.1], dtype=np.float32),
            C_target_levels_pos=np.array([1.0], dtype=np.float32),
            M_pos=np.array([[2.0]], dtype=np.float32),
        )
        logic_prompt = rng.normal(0.0, 0.2, size=(2, 16)).astype(np.float32)

        rt = CartridgeRuntimeConfig(
            name="Coexist",
            version="2.0",
            clamp_mode="group_b_threshold_band",
            layer_slices={2: [style_slice]},
            logic_prompt=logic_prompt,
            logic_coeff=1.0,
            bridges=[bridge],
            bridges_enabled=True,
            alidade=cfg,
            alidade_enabled=True,
            alidade_enable_clutch=True,
            alidade_clutch_console_scale=0.5,
        )

        backend = create_backend("torch", precision="fp32", device_map="cpu")
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": "PPPPPP"}], tokenize=False, add_generation_prompt=True
        )
        raw_ids = tok.encode(prompt, add_special_tokens=False)
        gate_g, _ = backend.probe_alidade_gate(model, tok, raw_ids, rt)
        self.assertGreater(gate_g, 0.5)

        try:
            backend.attach_cartridge(model, rt, tokenizer=tok, preprobed_alidade_gate=gate_g)
            full_ids = backend.prepare_token_ids_with_prefixes(
                raw_ids, rt, tokenizer=tok, alidade_gate_g=gate_g
            )
            # 3 clutch + 2 logic = 5 virtual prefix tokens before real prompt
            self.assertEqual(len(full_ids), 3 + 2 + len(raw_ids))
            with torch.no_grad():
                logits = model(torch.tensor([full_ids], dtype=torch.long)).numpy()
            self.assertTrue(np.all(np.isfinite(logits)))

            # Verify both clutch & logic prefix tokens AND 2 real sink tokens are zeroed in clamp_mask
            mask_np = backend._active_state.current_clamp_mask.numpy()
            np.testing.assert_array_equal(mask_np[0, : 5 + 2, 0], np.zeros((7,), dtype=np.float32))
            self.assertEqual(float(mask_np[0, 5 + 2, 0]), 1.0)
        finally:
            backend.remove_hooks(model)

        tel = backend.get_last_alidade_telemetry()
        self.assertTrue(tel["clutch_attached"])
        self.assertTrue(tel["console_active"])
        self.assertAlmostEqual(tel["console_scale"], 0.5, places=6)

    def test_long_multiturn_prefill_preserves_historical_kv_and_bridge_probe(self):
        import torch

        d_model = 16
        emb, layer_weights = _build_toy_weights(d_model=d_model, num_layers=3, seed=123)
        # Dedicate orthogonal dims 5 & 6 for bridge factors A & B, dim 7 for C_pos & style
        rng = np.random.default_rng(123)
        q, _ = np.linalg.qr(rng.normal(size=(d_model, 4)).astype(np.float64))
        q = q.astype(np.float32)
        # Ensure token 23 triggers factor A and token 24 triggers factor B
        emb[23] = q[:, 0] * 3.0
        emb[24] = q[:, 1] * 3.0
        # Ensure layer 0 residual keeps A and B strongly visible (layer_weights[0] already small)

        model = _make_torch_toy(emb, layer_weights)
        tok = ToyChatTokenizer()
        cfg = _make_synthetic_alidade(
            d_model=d_model,
            dial_layer=0,
            console_layers=(1, 2),
            with_p_clutch=True,
            k_soft=4,
        )

        style_slice = LayerSaeSlice(
            layer=1,
            role="style",
            clamp_mode="group_b_threshold_band",
            W_enc_pos=np.ascontiguousarray(q[:, 2:3].T),
            W_dec_pos=np.ascontiguousarray(q[:, 2:3]),
            b_enc_pos=np.zeros((1,), dtype=np.float32),
            theta_pos=np.array([-5.0], dtype=np.float32),  # always active when mask == 1.0
            band_width_pos=np.array([0.1], dtype=np.float32),
            target_levels_pos=np.array([1.2], dtype=np.float32),
            pos_indices=np.array([0], dtype=np.int32),
            alpha_pos=0.6,
        )
        bridge = SynapticBridgeItem(
            bridge_id="b_hist",
            src_layer=0,
            dst_layer=1,
            A_feature_indices=np.array([10], dtype=np.int64),
            A_W_enc=np.ascontiguousarray(q[:, 0:1].T),
            A_b_enc=np.zeros((1,), dtype=np.float32),
            A_theta=np.array([0.2], dtype=np.float32),
            A_ref_levels_p75=np.array([1.0], dtype=np.float32),
            B_feature_indices=np.array([20], dtype=np.int64),
            B_W_enc=np.ascontiguousarray(q[:, 1:2].T),
            B_b_enc=np.zeros((1,), dtype=np.float32),
            B_theta=np.array([0.2], dtype=np.float32),
            B_ref_levels_p75=np.array([1.0], dtype=np.float32),
            C_pos_indices=np.array([30], dtype=np.int64),
            C_W_enc_pos=np.ascontiguousarray(q[:, 3:4].T),
            C_b_enc_pos=np.zeros((1,), dtype=np.float32),
            C_W_dec_pos=np.ascontiguousarray(q[:, 3:4]),
            C_theta_base_pos=np.array([0.2], dtype=np.float32),
            C_q85_neutral_pos=np.array([-0.25], dtype=np.float32),
            C_sensitivity_G_pos=np.array([0.4], dtype=np.float32),
            C_band_width_pos=np.array([0.1], dtype=np.float32),
            C_target_levels_pos=np.array([1.2], dtype=np.float32),
            M_pos=np.array([[2.5]], dtype=np.float32),
            gate_deadzone=0.20,
            alpha_pos=0.8,
        )

        rt = CartridgeRuntimeConfig(
            name="LongPrefillTest",
            version="2.0",
            clamp_mode="group_b_threshold_band",
            clamp_prefill_mode="non_special",
            layer_slices={1: [style_slice]},
            bridges=[bridge],
            bridges_enabled=True,
            alidade=cfg,
            alidade_enabled=True,
            alidade_enable_clutch=True,
            alidade_clutch_console_scale=0.0,
            skip_prefix_positions=2,
        )

        # Build 160 real tokens (> 128): historical bridge triggers (23, 24) in prefix, trailing prose token 20
        real_ids = [tok.im_start_id, tok.user_token_id] + [22] * 8 + [23, 24] + [22] * 147 + [20]
        self.assertEqual(len(real_ids), 160)
        gate_g = 0.85

        backend = create_backend("torch", precision="fp32", device_map="cpu")
        try:
            backend.attach_cartridge(model, rt, tokenizer=tok, preprobed_alidade_gate=gate_g)
            full_ids = backend.prepare_token_ids_with_prefixes(
                real_ids, rt, tokenizer=tok, alidade_gate_g=gate_g
            )
            self.assertEqual(len(full_ids), 4 + 160)

            with torch.no_grad():
                logits_prefill_pt = model(torch.tensor([full_ids], dtype=torch.long)).numpy()

            # 1. Verify current_clamp_mask[:-1] == 0.0 and current_clamp_mask[-1] == 1.0
            clamp_mask = backend._active_state.current_clamp_mask.numpy()
            np.testing.assert_array_equal(clamp_mask[0, :-1, 0], np.zeros((163,), dtype=np.float32))
            self.assertEqual(float(clamp_mask[0, -1, 0]), 1.0)
            self.assertTrue(backend._active_state.alidade_long_prefill_decode_only)

            # 2. Verify current_bridge_probe_mask still probes historical [K_clutch + skip_prefix : -1]
            b_mask = backend._active_state.current_bridge_probe_mask.numpy()
            np.testing.assert_array_equal(b_mask[0, : 4 + 2, 0], np.zeros((6,), dtype=np.float32))
            np.testing.assert_array_equal(b_mask[0, 6:-1, 0], np.ones((157,), dtype=np.float32))
            b_tel = backend.get_last_bridge_telemetry()
            self.assertTrue(b_tel["b_hist"]["triggered"])

            # 3. Trailing chunked prefill (seq_len=10 <= 128) keeps historical tokens unsteered
            with torch.no_grad():
                _ = model(torch.tensor([[22] * 9 + [20]], dtype=torch.long))
            chunk_mask = backend._active_state.current_clamp_mask.numpy()
            np.testing.assert_array_equal(chunk_mask[0, :-1, 0], np.zeros((9,), dtype=np.float32))
            self.assertEqual(float(chunk_mask[0, -1, 0]), 1.0)

            # 4. Decode step (seq_len == 1) steers normally
            with torch.no_grad():
                logits_dec_pt = model(torch.tensor([[20]], dtype=torch.long)).numpy()
            dec_mask = backend._active_state.current_clamp_mask.numpy()
            self.assertEqual(float(dec_mask[0, 0, 0]), 1.0)
        finally:
            backend.remove_hooks(model)

        # 5. Short sequence (<= 128 real tokens) preserves historical non-special non-sink steering
        short_ids = [tok.im_start_id, tok.user_token_id] + [22] * 61 + [20]
        self.assertEqual(len(short_ids), 64)
        try:
            backend.attach_cartridge(model, rt, tokenizer=tok, preprobed_alidade_gate=gate_g)
            full_short = backend.prepare_token_ids_with_prefixes(
                short_ids, rt, tokenizer=tok, alidade_gate_g=gate_g
            )
            with torch.no_grad():
                _ = model(torch.tensor([full_short], dtype=torch.long))
            short_mask = backend._active_state.current_clamp_mask.numpy()
            np.testing.assert_array_equal(short_mask[0, :6, 0], np.zeros((6,), dtype=np.float32))
            np.testing.assert_array_equal(short_mask[0, 6:, 0], np.ones((62,), dtype=np.float32))
            self.assertFalse(backend._active_state.alidade_long_prefill_decode_only)
        finally:
            backend.remove_hooks(model)

        # 6. NumPy reference parity for long prefill (bridge-only on historical tokens, style+bridge on last)
        # Re-run clean single-prefill + 1 decode step to verify < 1e-5 parity against NumPy
        rt_style_only = CartridgeRuntimeConfig(
            name="LongPrefillStyleRef",
            version="2.0",
            clamp_mode="group_b_threshold_band",
            clamp_prefill_mode="non_special",
            layer_slices={1: [style_slice]},
            alidade=cfg,
            alidade_enabled=True,
            alidade_enable_clutch=True,
            alidade_clutch_console_scale=0.0,
            skip_prefix_positions=2,
        )
        try:
            backend.attach_cartridge(model, rt_style_only, tokenizer=tok, preprobed_alidade_gate=gate_g)
            full_ids = backend.prepare_token_ids_with_prefixes(
                real_ids, rt_style_only, tokenizer=tok, alidade_gate_g=gate_g
            )
            with torch.no_grad():
                out_prefill_pt = model(torch.tensor([full_ids], dtype=torch.long)).numpy()
                out_dec_pt = model(torch.tensor([[20]], dtype=torch.long)).numpy()
        finally:
            backend.remove_hooks(model)

        # NumPy reference for prefill (last token steered at L1, historical tokens exact unsteered)
        h_ref = emb[full_ids].astype(np.float32)[None, :, :]
        h_ref[:, : cfg.p_clutch.shape[0], :] = cfg.p_clutch[None, :, :]
        for l_idx, w in enumerate(layer_weights):
            h_ref = (h_ref + h_ref @ w.T).astype(np.float32)
            if l_idx == 1:
                x_last = h_ref[:, -1:, :]
                pre = x_last @ style_slice.W_enc_pos.T + style_slice.b_enc_pos
                boost = style_slice.alpha_pos * style_slice.target_levels_pos
                dx = (np.where(pre > style_slice.theta_pos, boost, 0.0) @ style_slice.W_dec_pos.T)
                norm_x = np.linalg.norm(x_last, ord=2, axis=-1, keepdims=True)
                norm_dx = np.linalg.norm(dx, ord=2, axis=-1, keepdims=True)
                scale = np.where(
                    norm_dx > rt_style_only.max_delta_ratio * norm_x,
                    (rt_style_only.max_delta_ratio * norm_x) / np.maximum(norm_dx, 1e-12),
                    1.0,
                )
                h_ref[:, -1:, :] = x_last + dx * scale
        np.testing.assert_allclose(out_prefill_pt, h_ref @ emb.T, atol=1e-5, rtol=1e-5)

        # NumPy reference for decode token 20
        h_dec_ref = emb[[20]].astype(np.float32)[None, :, :]
        for l_idx, w in enumerate(layer_weights):
            h_dec_ref = (h_dec_ref + h_dec_ref @ w.T).astype(np.float32)
            if l_idx == 1:
                pre = h_dec_ref @ style_slice.W_enc_pos.T + style_slice.b_enc_pos
                boost = style_slice.alpha_pos * style_slice.target_levels_pos
                dx = np.where(pre > style_slice.theta_pos, boost, 0.0) @ style_slice.W_dec_pos.T
                norm_x = np.linalg.norm(h_dec_ref, ord=2, axis=-1, keepdims=True)
                norm_dx = np.linalg.norm(dx, ord=2, axis=-1, keepdims=True)
                scale = np.where(
                    norm_dx > rt_style_only.max_delta_ratio * norm_x,
                    (rt_style_only.max_delta_ratio * norm_x) / np.maximum(norm_dx, 1e-12),
                    1.0,
                )
                h_dec_ref = h_dec_ref + dx * scale
        np.testing.assert_allclose(out_dec_pt, h_dec_ref @ emb.T, atol=1e-5, rtol=1e-5)

        # Optional MLX parity check when Metal GPU is available
        if HAS_MLX_RUNTIME:
            import mlx.core as mx

            mlx_model = _make_mlx_toy(emb, layer_weights)
            mlx_be = create_backend("mlx", precision="8bit")
            try:
                mlx_be.attach_cartridge(
                    mlx_model, rt_style_only, tokenizer=tok, preprobed_alidade_gate=gate_g
                )
                out_mlx = mlx_model(mx.array([full_ids], dtype=mx.int32))
                mx.eval(out_mlx)
                np.testing.assert_allclose(
                    np.array(out_mlx, dtype=np.float32), out_prefill_pt, atol=1e-5
                )
            finally:
                mlx_be.remove_hooks(mlx_model)


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TestAlidadePlayCLIAndREPL(unittest.TestCase):
    def test_player_standalone_and_cli_flags(self):
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--alidade",
                "/tmp/alidade.safetensors",
                "--alidade_no_clutch",
                "--alidade_console_scale",
                "0.25",
            ]
        )
        self.assertEqual(args.alidade, "/tmp/alidade.safetensors")
        self.assertTrue(args.alidade_no_clutch)
        self.assertAlmostEqual(args.alidade_console_scale, 0.25, places=6)
        self.assertFalse(args.no_alidade)

        emb, layers = _build_toy_weights(d_model=16, num_layers=3)
        model = _make_torch_toy(emb, layers)
        tok = ToyChatTokenizer()
        cfg = _make_synthetic_alidade()

        with tempfile.TemporaryDirectory() as tmpdir:
            st_path, _ = save_alidade_furnace_safetensors(
                os.path.join(tmpdir, "qwen3_8b_alidade_v1.safetensors"), cfg
            )
            player = CartridgePlayer(
                model=model,
                tokenizer=tok,
                backend="torch",
                precision="fp32",
                instruct_mode="true",
                alidade_path=st_path,
                max_tokens=3,
                temperature=0.0,
                quiet=True,
            )
            self.assertIsNone(player.cartridge)
            self.assertIn("Alidade BIOS Standalone", player.format_cartridge_info())

            # Prose instruct prompt triggers Alidade even without a Cartridge
            _ = player.generate("PPPPPP")
            tel_p = player.get_last_alidade_telemetry()
            self.assertTrue(tel_p["enabled"])
            self.assertGreater(tel_p["gate_g"], 0.5)
            self.assertTrue(tel_p["clutch_attached"])

            # Non-chat raw prompt short-circuits cleanly
            _ = player.generate("PPPPPP", raw_prompt=True)
            tel_raw = player.get_last_alidade_telemetry()
            self.assertEqual(tel_raw["gate_g"], 0.0)
            self.assertTrue(tel_raw["short_circuited"])

            # Toggle API
            player.set_alidade_clutch(False, console_scale=0.4)
            self.assertFalse(player.alidade_enable_clutch)
            self.assertAlmostEqual(player.alidade_console_scale, 0.4, places=6)
            player.set_alidade_enabled(False)
            _ = player.generate("PPPPPP")
            self.assertFalse(player.get_last_alidade_telemetry()["enabled"])

            # REPL /alidade command smoke test
            player.set_alidade_enabled(True)
            buf = io.StringIO()
            with patch("builtins.input", side_effect=["/alidade stats", "/alidade off", "/exit"]):
                with redirect_stdout(buf):
                    player.chat_loop()
            out_txt = buf.getvalue()
            self.assertIn("Alidade BIOS", out_txt)
            self.assertIn("Alidade BIOS set to OFF", out_txt)

            player.unmount_alidade()
            self.assertIn("No Cartridge currently loaded", player.format_cartridge_info())


@unittest.skipUnless(HAS_MLX_RUNTIME and HAS_TORCH, "MLX Metal + PyTorch required")
class TestAlidadeMLXParity(unittest.TestCase):
    def test_mlx_vs_torch_vs_numpy_parity(self):
        import mlx.core as mx
        import torch

        emb, layer_weights = _build_toy_weights(d_model=16, num_layers=3)
        mlx_model = _make_mlx_toy(emb, layer_weights)
        pt_model = _make_torch_toy(emb, layer_weights)
        tok = ToyChatTokenizer()
        cfg = _make_synthetic_alidade(
            dial_layer=0,
            console_layers=(1, 2),
            apply_b_dec_console=True,
            opening_dir_gain=0.25,
        )

        mlx_be = create_backend("mlx", precision="8bit")
        pt_be = create_backend("torch", precision="fp32", device_map="cpu")

        rt_console = CartridgeRuntimeConfig(
            alidade=cfg,
            alidade_enabled=True,
            alidade_enable_clutch=False,
            alidade_require_chat_turn=True,
        )
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": "PPPPPP"}], tokenize=False, add_generation_prompt=True
        )
        ids = tok.encode(prompt, add_special_tokens=False)

        g_mlx, _ = mlx_be.probe_alidade_gate(mlx_model, tok, ids, rt_console)
        g_pt, _ = pt_be.probe_alidade_gate(pt_model, tok, ids, rt_console)
        self.assertAlmostEqual(g_mlx, g_pt, places=5)

        try:
            mlx_be.attach_cartridge(
                mlx_model, rt_console, tokenizer=tok, preprobed_alidade_gate=g_mlx
            )
            pt_be.attach_cartridge(
                pt_model, rt_console, tokenizer=tok, preprobed_alidade_gate=g_pt
            )
            out_mlx = mlx_model(mx.array([ids], dtype=mx.int32))
            mx.eval(out_mlx)
            with torch.no_grad():
                out_pt = pt_model(torch.tensor([ids], dtype=torch.long)).numpy()
            np.testing.assert_allclose(np.array(out_mlx, dtype=np.float32), out_pt, atol=1e-5)
        finally:
            mlx_be.remove_hooks(mlx_model)
            pt_be.remove_hooks(pt_model)


if __name__ == "__main__":
    unittest.main()
