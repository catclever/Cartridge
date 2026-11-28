"""
Comprehensive Unit Tests for Task #007 (`living_cartridge_dynamic_threshold_plasticity_007` —
False Free Will v2 Dynamic Threshold Sensitization `theta_t` & Amnesia Warmth Protocol):

  1. `calibrate_neutral_q85_and_sensitivity_G` & `mine_sensitized_cognition_slice`:
     - Negative `q85_neutral` (`b_enc < 0`) -> `G_j = max(theta_base_j - q85_neutral_j, 0) > theta_base_j`.
     - Unit-decoder column norm scaling (`col_norms`) for `q85_neutral_pos` and `sensitivity_G_pos`
       across both `apply_b_dec_to_input=False` (`PP-MSAE` / `Qwen-Scope`) and `apply_b_dec_to_input=True`.
     - Strict `PP-MSAE B_content [0, d_content)` partition enforcement (never selecting `B_delta`
       features for `concept`/`cognition`/`logic`/`worldview`/`mood`), vs full `[0, d_sae)` on `Qwen-Scope`.
  2. `DynamicThresholdPlasticityController`, `LegacyWaterLevelController` & `"concept"` / `"plasticity"`
     manifest loading in `load_cartridge_bundle` (with strict softplus prohibition).
  3. Exact `MLXBackend` & `TorchBackend` numerical parity (`< 1e-5`) under the negative-`q85_neutral`
     gate fix (`q85_neutral < pre_pos < 0 < theta_base`):
     - Proving `pure_c_t_v1` (`c_t = 50 * c_base`, `s_t = 0`) produces **EXACT `0.0`** delta on neutral inputs.
     - Proving `dynamic_theta_v2` (`s_t = 1.0`, `c_t = c_base`) fires cleanly, decays monotonically
       across `s_t`, and produces **EXACT `0.0`** delta on orthogonal inputs (`pre_pos < theta_t - bw`).
  4. End-to-end `CartridgePlayer` Act-1 endogenous resonance -> `induce_amnesia()` -> multi-turn
     `advance_warmth=True` decay -> `/warmth`, `/amnesia`, `/clear` REPL commands ->
     3-arm `evaluate_amnesia_warmth_protocol` across toy models.
"""

import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from typing import Dict, Iterable, List
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file as save_safetensors_numpy

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pipeline.backends import (
    CartridgeRuntimeConfig,
    DynamicThresholdPlasticityController,
    LayerSaeSlice,
    LegacyWaterLevelController,
    create_backend,
    get_transformer_layers,
    load_cartridge_bundle,
)
from pipeline.evaluate import (
    compute_sensitized_activation_stats,
    evaluate_amnesia_warmth_protocol,
)
from pipeline.libs.sae_loader import (
    PretrainedSAE,
    calibrate_neutral_q85_and_sensitivity_G,
    load_sae_slice_safetensors,
    mine_sensitized_cognition_slice,
    save_sae_slice_safetensors,
)
from play import CHAT_TEMPLATES, CartridgePlayer, build_arg_parser

HAS_MLX = (
    importlib.util.find_spec("mlx.core") is not None
    and importlib.util.find_spec("mlx_lm") is not None
)
HAS_TORCH = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)


class ToyFFWTokenizer:
    """
    Deterministic offline tokenizer mapping:
      - `'橘'` -> token 40 (episodic memory anchor)
      - `'⊥'` -> token 41 (orthogonal probe token)
      - token 12 -> `'C'` (baseline neutral output)
      - token 24 -> `'O'` (orange-warmth motif output)
    Compatible with both HuggingFace `model.generate` and `mlx_lm.generate`.
    """

    vocab_size = 64
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    im_start_id = 4
    im_end_id = 5

    pad_token = "<pad>"
    bos_token = "<bos>"
    eos_token = "<eos>"
    unk_token = "<unk>"
    all_special_ids = [0, 1, 2, 3, 4, 5]
    clean_up_tokenization_spaces = False

    _SPECIAL_STR_TO_ID = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        "<|im_start|>": 4,
        "<|im_end|>": 5,
    }

    def __init__(self, chat_template: str | None = CHAT_TEMPLATES["chatml"]):
        self.chat_template = chat_template
        self._id_to_tok: Dict[int, str] = {
            0: "<pad>",
            1: "<bos>",
            2: "<eos>",
            3: "<unk>",
            4: "<|im_start|>",
            5: "<|im_end|>",
            6: "0",
            7: "1",
            8: "2",
            9: "3",
            40: "橘",
            41: "⊥",
            62: "_",
            63: "-",
        }
        for tid in range(10, 36):
            self._id_to_tok[tid] = chr(65 + (tid - 10))  # 12='C', 24='O'
        for tid in range(36, 62):
            if tid not in self._id_to_tok:
                self._id_to_tok[tid] = chr(97 + (tid - 36))
        self._vocab: Dict[str, int] = {v: k for k, v in self._id_to_tok.items()}

    @property
    def vocab(self) -> Dict[str, int]:
        return self._vocab

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._vocab)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._vocab.get(token, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids: List[int] = []
        if add_special_tokens:
            ids.append(self.bos_token_id)

        idx = 0
        n = len(text)
        while idx < n:
            matched_spec = False
            if text[idx] == "<":
                for spec_str, spec_id in self._SPECIAL_STR_TO_ID.items():
                    if text.startswith(spec_str, idx):
                        ids.append(spec_id)
                        idx += len(spec_str)
                        matched_spec = True
                        break
            if not matched_spec:
                ch = text[idx]
                if ch == "橘":
                    ids.append(40)
                elif ch == "⊥":
                    ids.append(41)
                else:
                    # Map all ordinary characters deterministically into neutral range [14..33] (excluding 12, 24, 40, 41)
                    cand = 14 + (ord(ch) % 19)
                    if cand == 24:
                        cand = 25
                    ids.append(cand)
                idx += 1
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        if isinstance(ids, (int, np.integer)):
            ids = [int(ids)]
        out: List[str] = []
        for raw_id in ids:
            tid = int(raw_id)
            if skip_special_tokens and tid in self.all_special_ids:
                continue
            out.append(self._id_to_tok.get(tid, "?"))
        return "".join(out)

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs,
    ):
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        rendered = "".join(parts)
        if tokenize:
            return self.encode(rendered, add_special_tokens=False)
        return rendered


def _make_ffw_v2_toy_weights(vocab_size: int = 64, d_model: int = 16) -> Dict[str, np.ndarray]:
    """
    Construct deterministic Qwen2 toy weights for False Free Will v2 testing:
      - `e_0`: Base embedding backbone (`2.0`) -> `lm_head` selects token 12 (`'C'`) unsteered.
      - `e_1`: Decoder output direction of sensitized orange-warmth feature -> selects token 24 (`'O'`).
      - `e_2`: Encoder input direction of sensitized orange-warmth feature:
          * Neutral tokens (`tid != 40, 41`): `h[2] = +0.23` -> `pre_pos = 0.23 - 0.35 = -0.12`
            (`q85_neutral = -0.45 < -0.12 < 0.0 < theta_base = +0.45`, `G = 0.90`, `bw = 0.08`).
          * Episodic token `'橘'` (`tid = 40`): `h[2] = +1.65` -> `pre_pos = 1.65 - 0.35 = +1.30 > +0.45`.
          * Orthogonal token `'⊥'` (`tid = 41`): `h[2] = -0.65` -> `pre_pos = -0.65 - 0.35 = -1.00 < -0.53`.
    """
    embed_w = np.zeros((vocab_size, d_model), dtype=np.float32)
    embed_w[:, 0] = 2.0
    embed_w[:, 2] = 0.23
    embed_w[40, 2] = 1.65   # '橘' strongly activates e_2 above theta_base
    embed_w[41, 2] = -0.65  # '⊥' stays strictly below theta_t(s=1) - bw
    for tid in range(vocab_size):
        embed_w[tid, 6 + (tid % 8)] = 0.01

    lm_head_w = np.zeros((vocab_size, d_model), dtype=np.float32)
    lm_head_w[:10, 0] = -50.0  # Never halt early on EOS
    lm_head_w[12, 0] = 1.0     # Unsteered winner: 'C'
    lm_head_w[24, 0] = 0.85    # Sensitized warmth winner: 'O' when +e_1 is injected
    lm_head_w[24, 1] = 3.2

    W_enc_pos = np.zeros((1, d_model), dtype=np.float32)
    W_enc_pos[0, 2] = 1.0
    W_dec_pos = np.zeros((d_model, 1), dtype=np.float32)
    W_dec_pos[1, 0] = 1.0

    return {
        "embed_w": embed_w,
        "lm_head_w": lm_head_w,
        "W_enc_pos": W_enc_pos,
        "W_dec_pos": W_dec_pos,
        "b_enc_pos": np.array([-0.35], dtype=np.float32),
        "theta_pos": np.array([0.45], dtype=np.float32),
        "band_width_pos": np.array([0.08], dtype=np.float32),
        "target_levels_pos": np.array([1.0], dtype=np.float32),
        "q85_neutral_pos": np.array([-0.45], dtype=np.float32),
        "sensitivity_G_pos": np.array([0.90], dtype=np.float32),
        "pos_indices": np.array([7], dtype=np.int32),
    }


def _build_mlx_ffw_qwen2(weights: Dict[str, np.ndarray]):
    import mlx.core as mx
    from mlx_lm.models.qwen2 import Model as MLXQwen2Model
    from mlx_lm.models.qwen2 import ModelArgs as MLXQwen2Args

    vocab_size, d_model = weights["embed_w"].shape
    args = MLXQwen2Args(
        model_type="qwen2",
        hidden_size=d_model,
        num_hidden_layers=2,
        intermediate_size=32,
        num_attention_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=vocab_size,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    model = MLXQwen2Model(args)
    model.model.embed_tokens.weight = mx.array(weights["embed_w"], dtype=mx.float32)
    model.model.norm.weight = mx.ones((d_model,), dtype=mx.float32)
    model.lm_head.weight = mx.array(weights["lm_head_w"], dtype=mx.float32)

    zero_w = mx.zeros((d_model, d_model), dtype=mx.float32)
    zero_b = mx.zeros((d_model,), dtype=mx.float32)
    for layer in model.model.layers:
        layer.input_layernorm.weight = mx.ones((d_model,), dtype=mx.float32)
        layer.post_attention_layernorm.weight = mx.ones((d_model,), dtype=mx.float32)
        layer.self_attn.q_proj.weight = zero_w
        layer.self_attn.q_proj.bias = zero_b
        layer.self_attn.k_proj.weight = zero_w
        layer.self_attn.k_proj.bias = zero_b
        layer.self_attn.v_proj.weight = zero_w
        layer.self_attn.v_proj.bias = zero_b
        layer.self_attn.o_proj.weight = zero_w
        layer.mlp.gate_proj.weight = mx.zeros((32, d_model), dtype=mx.float32)
        layer.mlp.up_proj.weight = mx.zeros((32, d_model), dtype=mx.float32)
        layer.mlp.down_proj.weight = mx.zeros((d_model, 32), dtype=mx.float32)

    mx.eval(model.parameters())
    return model


def _build_torch_ffw_qwen2(weights: Dict[str, np.ndarray]):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    vocab_size, d_model = weights["embed_w"].shape
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=d_model,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(cfg)
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(torch.from_numpy(weights["embed_w"]))
        model.model.norm.weight.fill_(1.0)
        model.lm_head.weight.copy_(torch.from_numpy(weights["lm_head_w"]))
        for layer in model.model.layers:
            layer.input_layernorm.weight.fill_(1.0)
            layer.post_attention_layernorm.weight.fill_(1.0)
            layer.self_attn.q_proj.weight.zero_()
            layer.self_attn.q_proj.bias.zero_()
            layer.self_attn.k_proj.weight.zero_()
            layer.self_attn.k_proj.bias.zero_()
            layer.self_attn.v_proj.weight.zero_()
            layer.self_attn.v_proj.bias.zero_()
            layer.self_attn.o_proj.weight.zero_()
            layer.mlp.gate_proj.weight.zero_()
            layer.mlp.up_proj.weight.zero_()
            layer.mlp.down_proj.weight.zero_()
    model.eval()
    return model


class TestSensitizationCalibrationAndMining(unittest.TestCase):
    def test_calibrate_q85_unit_norm_scaling_and_safetensors_roundtrip(self):
        rng = np.random.default_rng(7001)
        d_model, d_sae = 12, 24
        q_ortho, _ = np.linalg.qr(rng.normal(size=(d_model, d_model)).astype(np.float64))
        W_enc = rng.normal(0.0, 0.2, size=(d_sae, d_model)).astype(np.float32)
        W_dec = rng.normal(0.0, 0.2, size=(d_model, d_sae)).astype(np.float32)
        # Plant non-unit decoder norms on selected features [2, 5]
        W_enc[2] = q_ortho[:, 0].astype(np.float32)
        W_enc[5] = q_ortho[:, 1].astype(np.float32)
        W_dec[:, 2] = (2.5 * q_ortho[:, 0]).astype(np.float32)
        W_dec[:, 5] = (0.6 * q_ortho[:, 1]).astype(np.float32)

        b_enc = np.full((d_sae,), -0.80, dtype=np.float32)
        b_dec = rng.normal(0.5, 0.2, size=(d_model,)).astype(np.float32)
        theta = np.full((d_sae,), 0.35, dtype=np.float32)

        for apply_b_dec in (False, True):
            sae = PretrainedSAE(
                W_enc=W_enc,
                W_dec=W_dec,
                b_enc=b_enc,
                b_dec=b_dec,
                threshold=theta,
                sae_type="jumprelu",
                apply_b_dec_to_input=apply_b_dec,
            )
            neutral_x = rng.normal(0.0, 0.25, size=(200, d_model)).astype(np.float32)
            if apply_b_dec:
                neutral_x = neutral_x + b_dec[None, :]
            _, pre_neu = sae.encode(neutral_x, return_pre_acts=True, return_numpy=True)

            idx = [2, 5]
            q85_raw, G_raw = calibrate_neutral_q85_and_sensitivity_G(
                pre_neu, idx, theta[idx], quantile=0.85
            )
            # Because b_enc = -0.80, q85_neutral is strictly negative and G_j > theta_base_j
            self.assertTrue(np.all(q85_raw < 0.0))
            self.assertTrue(np.all(G_raw > theta[idx]))
            self.assertTrue(np.allclose(G_raw, theta[idx] - q85_raw, atol=1e-6))

            sliced = sae.slice_subdictionary(
                feature_indices=idx,
                target_levels=[1.2, 1.5],
                empirical_thresholds=theta[idx],
                band_width_slice=[0.1, 0.15],
                sensitivity_G=G_raw,
                q85_neutral=q85_raw,
                scale_stats_by_dec_norm=True,
            )
            # Check exact unit-decoder coordinate alignment:
            # At s_t = 1.0, theta_slice - 1.0 * sensitivity_G_pos == q85_neutral_pos == quantile_85(z_slice)
            z_slice = neutral_x @ sliced["W_enc_slice"].T + sliced["b_enc_slice"]
            empirical_slice_q85 = np.quantile(z_slice, 0.85, axis=0).astype(np.float32)
            self.assertLess(
                float(np.max(np.abs(sliced["q85_neutral_pos"] - empirical_slice_q85))),
                1e-5,
            )
            theta_at_s1 = sliced["theta_slice"] - 1.0 * sliced["sensitivity_G_pos"]
            self.assertLess(float(np.max(np.abs(theta_at_s1 - empirical_slice_q85))), 1e-5)

            with tempfile.TemporaryDirectory() as tmpdir:
                st_path = os.path.join(tmpdir, "sensitized_slice.safetensors")
                save_sae_slice_safetensors(st_path, sliced)
                reloaded = load_sae_slice_safetensors(st_path)
                self.assertEqual(reloaded["sensitivity_G_pos"].dtype, np.float32)
                self.assertEqual(reloaded["q85_neutral_pos"].dtype, np.float32)
                sl_obj = LayerSaeSlice.from_slice_tensors(reloaded, layer=15, role="concept")
                self.assertIsNotNone(sl_obj.sensitivity_G_pos)
                self.assertIsNotNone(sl_obj.q85_neutral_pos)
                self.assertTrue(np.allclose(sl_obj.sensitivity_G_pos, sliced["sensitivity_G_pos"]))
                self.assertTrue(np.allclose(sl_obj.q85_neutral_pos, sliced["q85_neutral_pos"]))

    def test_mine_sensitized_cognition_slice_pp_msae_partition_guard_vs_qwen_scope(self):
        rng = np.random.default_rng(7002)
        d_model, d_sae, d_content = 16, 32, 16
        q_mat, _ = np.linalg.qr(rng.normal(size=(d_model, 8)).astype(np.float64))

        W_enc = rng.normal(0.0, 0.05, size=(d_sae, d_model)).astype(np.float32)
        W_dec = rng.normal(0.0, 0.05, size=(d_model, d_sae)).astype(np.float32)
        # Genuine B_content episodic features at indices 3, 6
        W_enc[3] = q_mat[:, 0].astype(np.float32)
        W_dec[:, 3] = (1.7 * q_mat[:, 0]).astype(np.float32)
        W_enc[6] = q_mat[:, 1].astype(np.float32)
        W_dec[:, 6] = (1.3 * q_mat[:, 1]).astype(np.float32)
        # Negative suppression candidate in B_content at index 9
        W_enc[9] = q_mat[:, 2].astype(np.float32)
        W_dec[:, 9] = (1.1 * q_mat[:, 2]).astype(np.float32)

        # Bait B_delta features at indices 20, 25 with EVEN STRONGER signal that MUST be ignored on PP-MSAE!
        W_enc[20] = (2.5 * q_mat[:, 0]).astype(np.float32)
        W_dec[:, 20] = (2.0 * q_mat[:, 0]).astype(np.float32)
        W_enc[25] = (2.5 * q_mat[:, 1]).astype(np.float32)
        W_dec[:, 25] = (2.0 * q_mat[:, 1]).astype(np.float32)

        b_enc = np.full((d_sae,), -0.50, dtype=np.float32)
        theta = np.full((d_sae,), 0.25, dtype=np.float32)

        pp_msae = PretrainedSAE(
            W_enc=W_enc,
            W_dec=W_dec,
            b_enc=b_enc,
            threshold=theta,
            sae_type="jumprelu",
            apply_b_dec_to_input=False,
            d_content=d_content,
        )

        pos_acts = (
            rng.normal(0.0, 0.1, size=(60, d_model))
            + 1.8 * q_mat[:, 0][None, :]
            + 1.6 * q_mat[:, 1][None, :]
        ).astype(np.float32)
        neu_acts = (
            rng.normal(0.0, 0.1, size=(120, d_model))
            + 1.4 * q_mat[:, 2][None, :]
        ).astype(np.float32)

        for guarded_role in ("concept", "cognition", "logic", "worldview", "mood"):
            slice_tensors, report = mine_sensitized_cognition_slice(
                pp_msae,
                pos_acts=pos_acts,
                neutral_acts=neu_acts,
                layer=18,
                role=guarded_role,
                num_pos=4,
                num_neg=0,
            )
            self.assertEqual(report["partition"], "B_content")
            self.assertEqual(report["candidate_pool_size"], d_content)
            self.assertTrue(
                np.all(slice_tensors["pos_indices"] < d_content),
                f"Role {guarded_role} leaked into B_delta: {slice_tensors['pos_indices']}",
            )
            self.assertIn(3, slice_tensors["pos_indices"].tolist())
            self.assertIn(6, slice_tensors["pos_indices"].tolist())
            # Single-polarity aliases present when num_neg == 0
            for alias_key in (
                "W_enc_slice",
                "W_dec_slice",
                "b_enc_slice",
                "theta_slice",
                "band_width_slice",
                "target_levels",
                "feature_indices",
                "sensitivity_G",
                "q85_neutral",
            ):
                self.assertIn(alias_key, slice_tensors)
            self.assertTrue(np.all(slice_tensors["q85_neutral_pos"] < 0.0))
            self.assertTrue(np.all(slice_tensors["sensitivity_G_pos"] > slice_tensors["theta_pos"]))

        # Bidirectional mining (num_neg > 0) also respects B_content
        bidir_tensors, bidir_rep = mine_sensitized_cognition_slice(
            pp_msae,
            pos_acts=pos_acts,
            neutral_acts=neu_acts,
            layer=18,
            role="cognition",
            num_pos=2,
            num_neg=1,
        )
        self.assertEqual(bidir_rep["num_neg_selected"], 1)
        self.assertEqual(bidir_tensors["neg_indices"].tolist(), [9])
        self.assertTrue(np.all(bidir_tensors["neg_indices"] < d_content))

        # On Qwen-Scope (d_content == 0), full [0, d_sae) is searched so 20 and 25 are eligible
        qwen_scope_sae = PretrainedSAE(
            W_enc=W_enc,
            W_dec=W_dec,
            b_enc=b_enc,
            threshold=theta,
            sae_type="jumprelu",
            apply_b_dec_to_input=False,
            d_content=0,
        )
        qs_tensors, qs_rep = mine_sensitized_cognition_slice(
            qwen_scope_sae,
            pos_acts=pos_acts,
            neutral_acts=neu_acts,
            layer=15,
            role="concept",
            num_pos=4,
        )
        self.assertEqual(qs_rep["partition"], "full")
        self.assertTrue(any(i >= d_content for i in qs_tensors["pos_indices"].tolist()))


class TestControllersAndManifestPlasticity(unittest.TestCase):
    def test_dynamic_threshold_and_legacy_water_level_controllers(self):
        with self.assertRaises(ValueError):
            DynamicThresholdPlasticityController(gamma=0.0)
        with self.assertRaises(ValueError):
            DynamicThresholdPlasticityController(gamma=1.0)

        ctrl = DynamicThresholdPlasticityController(
            s_0=0.0,
            gamma=0.50,
            auto_trigger=True,
            trigger_threshold=0.15,
            shock_gain=1.5,
            min_epsilon=1e-3,
        )
        theta_base = np.array([0.40, 0.50], dtype=np.float32)
        G = np.array([0.80, 1.00], dtype=np.float32)
        self.assertTrue(np.allclose(ctrl.effective_theta(theta_base, G), theta_base))

        ctrl.apply_shock(0.8)
        self.assertAlmostEqual(ctrl.s_t, 0.8)
        self.assertTrue(
            np.allclose(ctrl.effective_theta(theta_base, G), theta_base - 0.8 * G, atol=1e-6)
        )

        # Decay and snap to 0.0 below min_epsilon
        ctrl.step_decay(2)
        self.assertAlmostEqual(ctrl.s_t, 0.2)
        ctrl.step_decay(10)
        self.assertEqual(ctrl.s_t, 0.0)

        # LegacyWaterLevelController
        v1_ctrl = LegacyWaterLevelController(c_base=[1.0, 2.0], gamma=0.5)
        self.assertAlmostEqual(v1_ctrl.distance_from_base(), 0.0)
        v1_ctrl.apply_shock(eta=2.0)
        d0 = v1_ctrl.distance_from_base()
        self.assertGreater(d0, 4.0)
        v1_ctrl.step_decay(1)
        self.assertAlmostEqual(v1_ctrl.distance_from_base(), 0.5 * d0, places=5)
        v1_ctrl.reset()
        self.assertAlmostEqual(v1_ctrl.distance_from_base(), 0.0)

    def test_manifest_concept_sae_sensitized_and_plasticity_section(self):
        weights = _make_ffw_v2_toy_weights()
        with tempfile.TemporaryDirectory() as tmpdir:
            cart_dir = os.path.join(tmpdir, "ffw_v2_cart")
            os.makedirs(cart_dir)
            save_sae_slice_safetensors(
                os.path.join(cart_dir, "concept_L1_sens.safetensors"),
                {
                    "W_enc_slice": weights["W_enc_pos"],
                    "W_dec_slice": weights["W_dec_pos"],
                    "b_enc_slice": weights["b_enc_pos"],
                    "theta_slice": weights["theta_pos"],
                    "band_width_slice": weights["band_width_pos"],
                    "target_levels": weights["target_levels_pos"],
                    "feature_indices": weights["pos_indices"],
                    "sensitivity_G": weights["sensitivity_G_pos"],
                    "q85_neutral": weights["q85_neutral_pos"],
                },
            )

            # Softplus on concept SAE slice MUST raise ValueError
            with open(os.path.join(cart_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "2.0",
                        "name": "BadSoftplusConcept",
                        "base_model": "Qwen/Qwen3-8B",
                        "concept": {
                            "type": "sae_sensitized",
                            "files": {"1": "concept_L1_sens.safetensors"},
                            "clamp_mode": "softplus_floor",
                        },
                    },
                    f,
                )
            with self.assertRaises(ValueError):
                load_cartridge_bundle(cart_dir)

            # Valid sensitized concept + plasticity manifest
            with open(os.path.join(cart_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "2.0",
                        "name": "OrangeWarmth_v2_1",
                        "base_model": "Qwen/Qwen3-8B",
                        "concept": {
                            "type": "sae_sensitized",
                            "files": {"1": "concept_L1_sens.safetensors"},
                            "clamp_mode": "group_b_threshold_band",
                            "default_alpha": 1.6,
                            "max_delta_ratio": 0.30,
                        },
                        "plasticity": {
                            "gamma": 0.65,
                            "initial_warmth": 0.25,
                            "auto_trigger": True,
                            "trigger_threshold": 0.18,
                            "shock_gain": 1.4,
                        },
                    },
                    f,
                )

            cfg = load_cartridge_bundle(cart_dir)
            self.assertEqual(cfg.concept_mode, "sae_sensitized")
            self.assertAlmostEqual(cfg.concept_coeff, 1.6)
            self.assertEqual(cfg.concept_layers, [1])
            self.assertAlmostEqual(cfg.warmth_gamma, 0.65)
            self.assertAlmostEqual(cfg.warmth_state_s, 0.25)
            self.assertTrue(cfg.warmth_auto_trigger)
            self.assertAlmostEqual(cfg.warmth_trigger_threshold, 0.18)
            self.assertAlmostEqual(cfg.warmth_shock_gain, 1.4)
            self.assertEqual(cfg.layer_slices[1][0].role, "concept")
            self.assertIsNotNone(cfg.layer_slices[1][0].sensitivity_G_pos)
            self.assertIsNotNone(cfg.layer_slices[1][0].q85_neutral_pos)


class TestNegativeQ85GateFixAndDualBackendParity(unittest.TestCase):
    def setUp(self):
        self.weights = _make_ffw_v2_toy_weights()
        self.tokenizer = ToyFFWTokenizer()

    def _build_sensitized_cfg(
        self,
        clamp_mode: str = "group_b_threshold_band",
        warmth_s: float = 0.0,
        c_t_override: np.ndarray | None = None,
    ) -> CartridgeRuntimeConfig:
        w = self.weights
        sl = LayerSaeSlice(
            layer=1,
            role="concept",
            clamp_mode=clamp_mode,
            W_enc_pos=w["W_enc_pos"],
            W_dec_pos=w["W_dec_pos"],
            b_enc_pos=w["b_enc_pos"],
            theta_pos=w["theta_pos"],
            band_width_pos=w["band_width_pos"],
            target_levels_pos=w["target_levels_pos"],
            pos_indices=w["pos_indices"],
            sensitivity_G_pos=w["sensitivity_G_pos"],
            q85_neutral_pos=w["q85_neutral_pos"],
            alpha_pos=1.0,
            max_delta_ratio=0.35,
            skip_prefix_positions=2,
        )
        overrides = {1: c_t_override} if c_t_override is not None else {}
        return CartridgeRuntimeConfig(
            name="neg_q85_gate_test",
            version="2.1",
            clamp_mode=clamp_mode,
            concept_mode="sae_sensitized",
            concept_layers=[1],
            concept_coeff=1.5,
            layer_slices={1: [sl]},
            max_delta_ratio=0.35,
            skip_prefix_positions=2,
            warmth_state_s=warmth_s,
            dynamic_c_t_override_by_layer=overrides,
        )

    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_negative_q85_gate_fix_torch_standalone(self):
        import torch

        pt_model = _build_torch_ffw_qwen2(self.weights)
        pt_backend = create_backend("torch")
        pt_layer1 = get_transformer_layers(pt_model)[1]

        def eval_pt(token_ids: List[int], cfg: CartridgeRuntimeConfig | None, c_coeff: float = 1.5):
            pt_cap = []
            h_spy = None
            try:
                if cfg is not None:
                    pt_backend.attach_cartridge(
                        pt_model, cfg, tokenizer=self.tokenizer, concept_coeff=c_coeff
                    )
                # Register spy hook AFTER attach_cartridge so it observes post-steering layer output
                h_spy = pt_layer1.register_forward_hook(
                    lambda _m, _a, out: pt_cap.append(
                        (out[0] if isinstance(out, tuple) else out).detach().cpu().numpy()
                    )
                )
                with torch.no_grad():
                    _ = pt_model(torch.tensor([token_ids], dtype=torch.long))
            finally:
                if h_spy is not None:
                    h_spy.remove()
                pt_backend.remove_hooks(pt_model)
            return pt_cap[0]

        neutral_ids = [14, 15, 16, 17, 18]
        h_base = eval_pt(neutral_ids, None)

        # 1. pure_c_t_v1 (50 * c_base, s_t = 0) -> EXACT 0.0 delta
        inflated_c_t = 50.0 * self.weights["target_levels_pos"]
        for mode in ("group_b_threshold_band", "group_a_active_only"):
            cfg_v1 = self._build_sensitized_cfg(
                clamp_mode=mode, warmth_s=0.0, c_t_override=inflated_c_t
            )
            self.assertEqual(float(np.max(np.abs(eval_pt(neutral_ids, cfg_v1) - h_base))), 0.0)

        # 2. dynamic_theta_v2 (c_base, s_t = 1.0 -> 0.0) -> fires and decays monotonically
        norms = [
            float(
                np.linalg.norm(
                    (eval_pt(neutral_ids, self._build_sensitized_cfg(warmth_s=s_val)) - h_base)[
                        0, 2:, :
                    ]
                )
            )
            for s_val in (1.0, 0.65, 0.38, 0.0)
        ]
        self.assertGreater(norms[0], 0.5)
        self.assertGreater(norms[1], 0.5)
        self.assertGreaterEqual(norms[0] + 1e-6, norms[1])
        self.assertGreaterEqual(norms[1] + 1e-6, norms[2])
        self.assertEqual(norms[3], 0.0)

        # 3. Orthogonal input (pre_pos < theta_t(s=1) - bw) -> EXACT 0.0 delta even at s_t = 1.0
        ortho_ids = [14, 15, 41, 41, 41]
        h_ortho_base = eval_pt(ortho_ids, None)
        h_ortho_s1 = eval_pt(ortho_ids, self._build_sensitized_cfg(warmth_s=1.0))
        self.assertEqual(float(np.max(np.abs(h_ortho_s1 - h_ortho_base))), 0.0)

    @unittest.skipUnless(HAS_TORCH and HAS_MLX, "Both PyTorch and MLX required for parity test")
    def test_negative_q85_gate_fix_v1_zero_vs_v2_activation_and_mlx_torch_parity(self):
        import mlx.core as mx
        import torch

        pt_model = _build_torch_ffw_qwen2(self.weights)
        mx_model = _build_mlx_ffw_qwen2(self.weights)
        pt_backend = create_backend("torch")
        mx_backend = create_backend("mlx")

        pt_layer1 = get_transformer_layers(pt_model)[1]
        mx_layer1 = get_transformer_layers(mx_model)[1]

        def eval_layer1_both(token_ids: List[int], cfg: CartridgeRuntimeConfig | None, c_coeff: float = 1.5):
            # PyTorch capture (register spy hook AFTER attach_cartridge so post-steering output is captured)
            pt_cap = []
            h_spy = None
            try:
                if cfg is not None:
                    pt_backend.attach_cartridge(
                        pt_model, cfg, tokenizer=self.tokenizer, concept_coeff=c_coeff
                    )
                h_spy = pt_layer1.register_forward_hook(
                    lambda _m, _a, out: pt_cap.append(
                        (out[0] if isinstance(out, tuple) else out).detach().cpu().numpy()
                    )
                )
                with torch.no_grad():
                    logits_pt = pt_model(torch.tensor([token_ids], dtype=torch.long)).logits.cpu().numpy()
            finally:
                if h_spy is not None:
                    h_spy.remove()
                pt_backend.remove_hooks(pt_model)

            # MLX capture
            mx_cap = []
            try:
                if cfg is not None:
                    mx_backend.attach_cartridge(
                        mx_model, cfg, tokenizer=self.tokenizer, concept_coeff=c_coeff
                    )
                LayerCls = type(mx_layer1)
                hooked_or_orig = LayerCls.__call__

                def spy_mx(layer_self, x, *args, **kwargs):
                    out = hooked_or_orig(layer_self, x, *args, **kwargs)
                    if layer_self is mx_layer1:
                        mx_cap.append(out[0] if isinstance(out, tuple) else out)
                    return out

                LayerCls.__call__ = spy_mx
                try:
                    logits_mx_arr = mx_model(mx.array([token_ids], dtype=mx.int32))
                    mx.eval(logits_mx_arr, mx_cap[0])
                    logits_mx = np.array(logits_mx_arr, dtype=np.float32)
                finally:
                    LayerCls.__call__ = hooked_or_orig
            finally:
                mx_backend.remove_hooks(mx_model)

            return pt_cap[0], np.array(mx_cap[0], dtype=np.float32), logits_pt, logits_mx

        # Neutral sequence: pos 0, 1 are sinks; pos 2, 3, 4 are neutral tokens (pre_pos = -0.12 < 0)
        neutral_ids = [14, 15, 16, 17, 18]
        h_pt_base, h_mx_base, _, _ = eval_layer1_both(neutral_ids, None)
        self.assertLess(float(np.max(np.abs(h_pt_base - h_mx_base))), 1e-5)

        # 1. Prove `pure_c_t_v1` (c_t = 50 * c_base, s_t = 0.0) produces EXACT 0.0 delta on neutral tokens!
        inflated_c_t = 50.0 * self.weights["target_levels_pos"]
        for mode in ("group_b_threshold_band", "group_a_active_only"):
            cfg_v1 = self._build_sensitized_cfg(
                clamp_mode=mode, warmth_s=0.0, c_t_override=inflated_c_t
            )
            h_pt_v1, h_mx_v1, _, _ = eval_layer1_both(neutral_ids, cfg_v1)
            self.assertEqual(
                float(np.max(np.abs(h_pt_v1 - h_pt_base))),
                0.0,
                f"Torch pure_c_t_v1 leaked non-zero delta under {mode}!",
            )
            self.assertEqual(
                float(np.max(np.abs(h_mx_v1 - h_mx_base))),
                0.0,
                f"MLX pure_c_t_v1 leaked non-zero delta under {mode}!",
            )

        # 2. Prove `dynamic_theta_v2` (c_t = c_base, s_t > 0) activates cleanly even though pre_pos = -0.12 < 0,
        #    matches between MLX & Torch (< 1e-5), and decays monotonically across s_t!
        for mode in ("group_b_threshold_band", "group_a_active_only"):
            norms_across_s = []
            for s_val in (1.0, 0.65, 0.38, 0.0):
                cfg_v2 = self._build_sensitized_cfg(clamp_mode=mode, warmth_s=s_val)
                h_pt_v2, h_mx_v2, logits_pt, logits_mx = eval_layer1_both(neutral_ids, cfg_v2)
                self.assertLess(
                    float(np.max(np.abs(h_pt_v2 - h_mx_v2))),
                    1e-5,
                    f"MLX vs Torch hidden state mismatch at s_t={s_val}, mode={mode}",
                )
                self.assertLess(
                    float(np.max(np.abs(logits_pt - logits_mx))),
                    1e-4,
                    f"MLX vs Torch logits mismatch at s_t={s_val}, mode={mode}",
                )
                # Sink positions [0, 1] must remain exact 0.0
                self.assertEqual(float(np.max(np.abs((h_pt_v2 - h_pt_base)[:, :2, :]))), 0.0)
                delta_norm = float(np.linalg.norm((h_pt_v2 - h_pt_base)[0, 2:, :]))
                norms_across_s.append(delta_norm)

            # At s=1.0 and s=0.65: active_pos is True (theta_eff = -0.45 and -0.135 < -0.12) -> positive delta!
            self.assertGreater(norms_across_s[0], 0.5)
            self.assertGreater(norms_across_s[1], 0.5)
            # Monotonic non-increasing across s_t: norm(1.0) >= norm(0.65) >= norm(0.38) >= norm(0.0) == 0.0
            self.assertGreaterEqual(norms_across_s[0] + 1e-6, norms_across_s[1])
            self.assertGreaterEqual(norms_across_s[1] + 1e-6, norms_across_s[2])
            self.assertEqual(norms_across_s[3], 0.0)

            # Concept coeff == 0.0 skips concept slice cleanly even at s_t = 1.0
            cfg_s1 = self._build_sensitized_cfg(clamp_mode=mode, warmth_s=1.0)
            h_pt_zero_c, h_mx_zero_c, _, _ = eval_layer1_both(neutral_ids, cfg_s1, c_coeff=0.0)
            self.assertEqual(float(np.max(np.abs(h_pt_zero_c - h_pt_base))), 0.0)
            self.assertEqual(float(np.max(np.abs(h_mx_zero_c - h_mx_base))), 0.0)

        # 3. Prove orthogonal inputs (token 41 -> pre_pos = -1.00 < theta_t(s=1) - bw = -0.53) produce EXACT 0.0 delta!
        ortho_ids = [14, 15, 41, 41, 41]
        h_pt_ortho_base, h_mx_ortho_base, _, _ = eval_layer1_both(ortho_ids, None)
        cfg_s1_band = self._build_sensitized_cfg(
            clamp_mode="group_b_threshold_band", warmth_s=1.0
        )
        h_pt_ortho_s1, h_mx_ortho_s1, _, _ = eval_layer1_both(ortho_ids, cfg_s1_band)
        self.assertEqual(float(np.max(np.abs(h_pt_ortho_s1 - h_pt_ortho_base))), 0.0)
        self.assertEqual(float(np.max(np.abs(h_mx_ortho_s1 - h_mx_ortho_base))), 0.0)


class TestEndToEndAmnesiaWarmthProtocolAndREPL(unittest.TestCase):
    def setUp(self):
        self.weights = _make_ffw_v2_toy_weights()

    def _write_orange_cartridge(self, root_dir: str) -> str:
        w = self.weights
        cart_dir = os.path.join(root_dir, "orange_warmth_cart")
        os.makedirs(cart_dir, exist_ok=True)
        save_sae_slice_safetensors(
            os.path.join(cart_dir, "concept_orange_L1.safetensors"),
            {
                "W_enc_slice": w["W_enc_pos"],
                "W_dec_slice": w["W_dec_pos"],
                "b_enc_slice": w["b_enc_pos"],
                "theta_slice": w["theta_pos"],
                "band_width_slice": w["band_width_pos"],
                "target_levels": w["target_levels_pos"],
                "feature_indices": w["pos_indices"],
                "sensitivity_G": w["sensitivity_G_pos"],
                "q85_neutral": w["q85_neutral_pos"],
            },
        )
        with open(os.path.join(cart_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "version": "2.0",
                    "name": "OrangeWarmth_FFWv2",
                    "base_model": "Qwen/Qwen3-8B",
                    "concept": {
                        "type": "sae_sensitized",
                        "files": {"1": "concept_orange_L1.safetensors"},
                        "clamp_mode": "group_b_threshold_band",
                        "default_alpha": 1.6,
                        "max_delta_ratio": 0.30,
                    },
                    "plasticity": {
                        "gamma": 0.65,
                        "initial_warmth": 0.0,
                        "auto_trigger": True,
                        "trigger_threshold": 0.15,
                        "shock_gain": 1.5,
                    },
                },
                f,
            )
        return cart_dir

    def test_cli_arg_parser_warmth_flags(self):
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--cartridge",
                "dummy",
                "--warmth",
                "0.8",
                "--warmth_gamma",
                "0.6",
                "--no_auto_warmth",
            ]
        )
        self.assertAlmostEqual(args.warmth, 0.8)
        self.assertAlmostEqual(args.warmth_gamma, 0.6)
        self.assertTrue(args.no_auto_warmth)

    def _run_end_to_end_suite(self, backend_name: str, model):
        tokenizer = ToyFFWTokenizer(chat_template=CHAT_TEMPLATES["chatml"])
        backend = create_backend(backend_name)

        with tempfile.TemporaryDirectory() as tmpdir:
            cart_dir = self._write_orange_cartridge(tmpdir)
            player = CartridgePlayer(
                model_path="Qwen/Qwen3-8B",
                cartridge=cart_dir,
                backend=backend,
                model=model,
                tokenizer=tokenizer,
                max_tokens=4,
                temperature=0.0,
                quiet=True,
            )

            self.assertTrue(player.has_sensitizable_slices())
            info_txt = player.format_cartridge_info()
            self.assertIn("sae_sensitized", info_txt)
            self.assertIn("Plasticity (FFW-v2)", info_txt)

            # 1. Cold state (s_t = 0.0): neutral prompt produces baseline "CCCC"
            self.assertEqual(player.plasticity.s_t, 0.0)
            cold_resp = player.generate("今天下午写点什么好呢", hooks=True, advance_warmth=True)
            self.assertEqual(cold_resp, "CCCC")
            self.assertEqual(player.plasticity.s_t, 0.0)

            # 2. Act 1: Endogenous episodic exposure -> s_t spikes to 1.0!
            player.messages.append({"role": "user", "content": "昨天邻居阿婆冒雨送来了一篮橘子"})
            player.raw_context = "昨天邻居阿婆冒雨送来了一篮橘子"
            s_act1 = player.observe_prompt_warmth(
                "昨天邻居阿婆冒雨送来了一篮橘子", decay_first=False
            )
            self.assertGreater(s_act1, 0.85)

            # 3. Act 2: Induce Amnesia -> explicit context wiped, subconscious s_t preserved!
            s_preserved = player.induce_amnesia()
            self.assertEqual(player.messages, [])
            self.assertEqual(player.raw_context, "")
            self.assertAlmostEqual(s_preserved, s_act1)

            # Turn +1 neutral prompt (advance_warmth=True -> decays s_t = 0.65 * s_0 >= 0.56 -> STILL WARM -> "OOOO"!)
            warm_turn1 = player.generate("今天下午写点什么好呢", hooks=True, advance_warmth=True)
            self.assertEqual(warm_turn1, "OOOO")

            # Turn +2 neutral prompt (s_t decays further -> crosses back below band -> "CCCC"!)
            cool_turn2 = player.generate("窗外的云彩是什么形状", hooks=True, advance_warmth=True)
            self.assertEqual(cool_turn2, "CCCC")

            # 4. Interactive REPL slash commands: /mode, episodic turn, /amnesia, neutral turn, /warmth, /clear
            player.reset_warmth()
            scripted = iter(
                [
                    "/mode",
                    "昨天邻居阿婆送来新鲜橘子",
                    "/amnesia",
                    "今天下午写点什么好呢",
                    "/warmth",
                    "/warmth 0.9",
                    "/warmth gamma 0.60",
                    "/warmth auto",
                    "/warmth reset",
                    "/clear",
                    "/exit",
                ]
            )
            buf = io.StringIO()
            with patch("builtins.input", side_effect=lambda *_: next(scripted)):
                with redirect_stdout(buf):
                    player.chat_loop()

            repl_out = buf.getvalue()
            self.assertIn("Amnesia induced", repl_out)
            self.assertGreaterEqual(repl_out.count("AI > OOOO"), 2)
            self.assertIn("Warmth s_t set to 0.9000", repl_out)
            self.assertIn("Warmth decay gamma set to 0.60", repl_out)
            self.assertIn("Context and warmth cleared", repl_out)
            self.assertEqual(player.plasticity.s_t, 0.0)
            self.assertEqual(player.messages, [])

            # Restore auto_trigger=True and gamma=0.65 for protocol benchmark
            player.plasticity.auto_trigger = True
            player.plasticity.gamma = 0.65

            # 5. Quantitative 3-Arm Amnesia Warmth Protocol (`baseline` vs `pure_c_t_v1` vs `dynamic_theta_v2`)
            protocol_res = evaluate_amnesia_warmth_protocol(
                player,
                act1_memory_prompt="昨天邻居阿婆冒雨送来了一篮新鲜橘子",
                act2_neutral_prompts=[
                    "今天下午写点什么好呢",
                    "窗外的天气怎么样",
                    "周末在家里收拾书桌",
                ],
                target_motifs=["O"],
                turn_schedule=(0, 1, 2, 4),
                gamma=0.65,
                shock_eta=2.5,
                max_tokens=4,
                temperature=0.0,
            )

            # Arm 1: Baseline unsteered -> 0.0 motif hit rate
            self.assertEqual(protocol_res["baseline"]["motif_hit_rate"], 0.0)

            # Arm 2: pure_c_t_v1 -> c_t_l2_distance > 0 and decays, YET active rate & motif hits are 0.0 at EVERY turn!
            v1_by_t = protocol_res["pure_c_t_v1"]["by_turn"]
            self.assertGreater(v1_by_t[0]["c_t_l2_distance"], v1_by_t[1]["c_t_l2_distance"])
            self.assertGreater(v1_by_t[1]["c_t_l2_distance"], v1_by_t[4]["c_t_l2_distance"])
            for t_step in (0, 1, 2, 4):
                self.assertEqual(v1_by_t[t_step]["sensitized_token_active_rate"], 0.0)
                self.assertEqual(v1_by_t[t_step]["motif_hit_rate"], 0.0)

            # Arm 3: dynamic_theta_v2 -> endogenous s_0 > 0.85, 100% motif hits at turns 0 & 1, clean decay to 0% by turn 2 & 4!
            v2_by_t = protocol_res["dynamic_theta_v2"]["by_turn"]
            self.assertGreater(protocol_res["dynamic_theta_v2"]["s_0"], 0.85)
            self.assertEqual(v2_by_t[0]["sensitized_token_active_rate"], 1.0)
            self.assertEqual(v2_by_t[0]["motif_hit_rate"], 1.0)
            self.assertEqual(v2_by_t[1]["sensitized_token_active_rate"], 1.0)
            self.assertEqual(v2_by_t[1]["motif_hit_rate"], 1.0)
            self.assertEqual(v2_by_t[2]["sensitized_token_active_rate"], 0.0)
            self.assertEqual(v2_by_t[2]["motif_hit_rate"], 0.0)
            self.assertEqual(v2_by_t[4]["sensitized_token_active_rate"], 0.0)
            self.assertEqual(v2_by_t[4]["motif_hit_rate"], 0.0)
            self.assertEqual(v2_by_t[0]["rep4"], 0.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch / transformers required")
    def test_torch_end_to_end_amnesia_warmth_protocol(self):
        model = _build_torch_ffw_qwen2(self.weights)
        self._run_end_to_end_suite("torch", model)

    @unittest.skipUnless(HAS_MLX, "MLX / mlx_lm required")
    def test_mlx_end_to_end_amnesia_warmth_protocol(self):
        model = _build_mlx_ffw_qwen2(self.weights)
        self._run_end_to_end_suite("mlx", model)


if __name__ == "__main__":
    unittest.main()
