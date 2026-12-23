"""
Unit Tests for Cartridge v2.1 Book-Level 4-Slot Soul Cartridge & Cross-Card Mixer (#008).

Covers:
  1. Shared-layer 4-slot co-residency (`thought` + `cognition` + `logic` on L1, `cognition` +
     `concept` on L0, `style` on L3) without section `alpha`/`max_delta_ratio` clobbering,
     per-slice norm-cap isolation before summation, and `< 1e-5` MLX vs PyTorch parity.
  2. `logic_coeff` gating (`0.0` vs `1.5`) on `role="logic"` SAE slices.
  3. `compose_cartridges` & `export_composed_cartridge` hot-swapping `Style` from an Invoker
     author card while preserving `Cognition + Concept + Logic` & `warmth_auto_trigger=False`,
     `base_model` compatibility checks, `CartridgePlayer(..., style_card=...)`, `swap_slot`,
     CLI flags, and `format_cartridge_info()` `Logic Steering` output.
  4. `soul_assembler` utilities: `find_entity_contaminated_features`, `mine_pp_msae_style_slice`
     (`B_delta` enforcement), `mine_bidirectional_slot_slice` (`B_content` enforcement + optional
     `sensitivity_G`), and end-to-end `assemble_v2_1_soul_cartridge`.
"""

import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest

import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _install_draft_module_aliases() -> None:
    """
    When running pre-merge in the workspace sandbox, bind `*_task_008.py` drafts into
    canonical `sys.modules` slots so all intra-repo canonical imports test the draft code.
    After merge (when `*_task_008.py` files no longer exist), this is a clean no-op.
    """
    base_draft = os.path.join(_REPO_ROOT, "pipeline", "backends", "base_task_008.py")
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
        os.path.join(_REPO_ROOT, "pipeline", "backends", "mlx_backend_task_008.py"),
    )
    _load_as(
        "pipeline.backends.torch_backend",
        os.path.join(_REPO_ROOT, "pipeline", "backends", "torch_backend_task_008.py"),
    )
    backends_pkg = _load_as(
        "pipeline.backends",
        os.path.join(_REPO_ROOT, "pipeline", "backends", "__init___task_008.py"),
        is_pkg=True,
    )
    setattr(pipeline, "backends", backends_pkg)
    soul_mod = _load_as(
        "pipeline.soul_assembler",
        os.path.join(_REPO_ROOT, "pipeline", "soul_assembler_task_008.py"),
    )
    setattr(pipeline, "soul_assembler", soul_mod)
    _load_as("play", os.path.join(_REPO_ROOT, "play_task_008.py"))


_install_draft_module_aliases()

from pipeline.backends import (  # noqa: E402
    CartridgeRuntimeConfig,
    LayerActivationItem,
    LayerSaeSlice,
    compose_cartridges,
    create_backend,
    export_composed_cartridge,
    load_cartridge_bundle,
)
from pipeline.libs.sae_loader import PretrainedSAE, save_sae_slice_safetensors  # noqa: E402
from pipeline.soul_assembler import (  # noqa: E402
    assemble_v2_1_soul_cartridge,
    find_entity_contaminated_features,
    mine_bidirectional_slot_slice,
    mine_pp_msae_style_slice,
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


class ToyTokenizer:
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    all_special_ids = [0, 1, 2, 3]
    chat_template = "dummy"

    def __init__(self, id_to_text=None):
        self._id_to_text = id_to_text or {}

    def encode(self, text: str, add_special_tokens: bool = True):
        body = [10 + (ord(ch) % 20) for ch in text]
        if add_special_tokens:
            return [self.bos_token_id] + body + [self.eos_token_id]
        return body

    def decode(self, ids, skip_special_tokens: bool = True):
        if len(ids) == 1 and int(ids[0]) in self._id_to_text:
            return self._id_to_text[int(ids[0])]
        chars = []
        for idx in ids:
            tid = int(idx)
            if skip_special_tokens and tid in self.all_special_ids:
                continue
            if tid in self._id_to_text:
                chars.append(self._id_to_text[tid])
            else:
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


def _ortho_slice_tensors(
    rng: np.random.Generator,
    d_model: int,
    n_pos: int,
    n_neg: int = 0,
    *,
    b_pos: float = 1.5,
    b_neg: float = 1.5,
    target: float = 2.0,
    idx_offset: int = 0,
    single_polarity: bool = False,
):
    q, _ = np.linalg.qr(rng.normal(size=(d_model, max(n_pos + n_neg, 1))).astype(np.float64))
    w_dec_pos = np.ascontiguousarray(q[:, :n_pos], dtype=np.float32)
    w_enc_pos = np.ascontiguousarray(w_dec_pos.T, dtype=np.float32)
    if single_polarity and n_neg == 0:
        return {
            "W_enc_slice": w_enc_pos,
            "W_dec_slice": w_dec_pos,
            "b_enc_slice": np.full((n_pos,), b_pos, dtype=np.float32),
            "theta_slice": np.full((n_pos,), 0.1, dtype=np.float32),
            "band_width_slice": np.full((n_pos,), 0.2, dtype=np.float32),
            "target_levels": np.full((n_pos,), target, dtype=np.float32),
            "feature_indices": np.arange(idx_offset, idx_offset + n_pos, dtype=np.int32),
        }
    out = {
        "W_enc_pos": w_enc_pos,
        "W_dec_pos": w_dec_pos,
        "b_enc_pos": np.full((n_pos,), b_pos, dtype=np.float32),
        "theta_pos": np.full((n_pos,), 0.1, dtype=np.float32),
        "band_width_pos": np.full((n_pos,), 0.2, dtype=np.float32),
        "target_levels_pos": np.full((n_pos,), target, dtype=np.float32),
        "pos_indices": np.arange(idx_offset, idx_offset + n_pos, dtype=np.int32),
    }
    if n_neg > 0:
        w_dec_neg = np.ascontiguousarray(q[:, n_pos : n_pos + n_neg], dtype=np.float32)
        w_enc_neg = np.ascontiguousarray(w_dec_neg.T, dtype=np.float32)
        out.update(
            {
                "W_enc_neg": w_enc_neg,
                "W_dec_neg": w_dec_neg,
                "b_enc_neg": np.full((n_neg,), b_neg, dtype=np.float32),
                "theta_neg": np.full((n_neg,), 0.1, dtype=np.float32),
                "band_width_neg": np.full((n_neg,), 0.2, dtype=np.float32),
                "neg_indices": np.arange(
                    idx_offset + n_pos, idx_offset + n_pos + n_neg, dtype=np.int32
                ),
            }
        )
    return out


class TestFourSlotCoResidencyAndParity(unittest.TestCase):
    def setUp(self):
        self.d_model = 16
        self.vocab_size = 32
        self.tokenizer = ToyTokenizer()
        rng = np.random.default_rng(8001)
        self.embed_weights = rng.normal(0.0, 0.5, size=(self.vocab_size, self.d_model)).astype(
            np.float32
        )
        self.layer_weights = [
            rng.normal(0.0, 0.08, size=(self.d_model, self.d_model)).astype(np.float32)
            for _ in range(4)
        ]

    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_shared_layer_no_clobbering_and_per_slice_norm_cap(self):
        import torch

        rng = np.random.default_rng(8002)
        with tempfile.TemporaryDirectory() as tmpdir:
            # Shared L1 hosts thought + cognition + logic; L0 hosts cognition + concept; L3 hosts style
            save_sae_slice_safetensors(
                os.path.join(tmpdir, "thought_L1.safetensors"),
                _ortho_slice_tensors(rng, self.d_model, 2, single_polarity=True, idx_offset=4096),
            )
            save_sae_slice_safetensors(
                os.path.join(tmpdir, "style_L3.safetensors"),
                _ortho_slice_tensors(rng, self.d_model, 2, single_polarity=True, idx_offset=4100),
            )
            save_sae_slice_safetensors(
                os.path.join(tmpdir, "cog_L0.safetensors"),
                _ortho_slice_tensors(rng, self.d_model, 2, 1, idx_offset=10),
            )
            save_sae_slice_safetensors(
                os.path.join(tmpdir, "cog_L1.safetensors"),
                _ortho_slice_tensors(rng, self.d_model, 2, 1, idx_offset=20),
            )
            save_sae_slice_safetensors(
                os.path.join(tmpdir, "concept_L0.safetensors"),
                _ortho_slice_tensors(rng, self.d_model, 2, 0, idx_offset=30),
            )
            save_sae_slice_safetensors(
                os.path.join(tmpdir, "logic_L1.safetensors"),
                _ortho_slice_tensors(rng, self.d_model, 2, 1, idx_offset=40),
            )

            manifest = {
                "version": "2.0",
                "name": "FourSlotSharedL1",
                "base_model": "Qwen/Qwen3-8B",
                "plasticity": {"gamma": 0.70, "initial_warmth": 0.0, "auto_trigger": False},
                "style": {
                    "type": "sae_soft_clamp",
                    "files": {"1": "thought_L1.safetensors", "3": "style_L3.safetensors"},
                    "layer_roles": {"1": "thought", "3": "style"},
                    "clamp_mode": "group_b_threshold_band",
                    "default_alpha": 1.0,
                    "alpha_pos_by_layer": {"1": 0.65, "3": 0.85},
                    "max_delta_ratio_by_layer": {"1": 0.11, "3": 0.14},
                },
                "cognition": {
                    "files": {"0": "cog_L0.safetensors", "1": "cog_L1.safetensors"},
                    "clamp_mode": "group_b_threshold_band",
                    "alpha_pos_by_layer": {"0": 2.1, "1": 2.4},
                    "alpha_neg_by_layer": {"0": 1.2, "1": 1.5},
                    "max_delta_ratio_by_layer": {"0": 0.12, "1": 0.15},
                },
                "concept": {
                    "type": "sae_slice",
                    "mode": "sae_slice",
                    "files": {"0": "concept_L0.safetensors"},
                    "clamp_mode": "group_b_threshold_band",
                    "default_coeff": 1.0,
                    "alpha_pos_by_layer": {"0": 1.3},
                    "max_delta_ratio_by_layer": {"0": 0.09},
                },
                "logic": {
                    "files": {"1": "logic_L1.safetensors"},
                    "clamp_mode": "group_b_threshold_band",
                    "default_coeff": 1.0,
                    "alpha_pos_by_layer": {"1": 1.7},
                    "alpha_neg_by_layer": {"1": 0.9},
                    "max_delta_ratio_by_layer": {"1": 0.08},
                },
            }
            with open(os.path.join(tmpdir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f)

            cfg = load_cartridge_bundle(tmpdir)
            self.assertFalse(cfg.warmth_auto_trigger)
            self.assertEqual(cfg.warmth_state_s, 0.0)
            # Top-level config maps must NOT be polluted by section maps
            self.assertEqual(cfg.alpha_pos_by_layer, {})
            self.assertEqual(cfg.alpha_neg_by_layer, {})
            self.assertEqual(cfg.max_delta_ratio_by_layer, {})

            # Verify L1 has 3 independent slices without cross-slot clobbering
            l1_by_role = {sl.role: sl for sl in cfg.layer_slices[1]}
            self.assertEqual(set(l1_by_role.keys()), {"thought", "cognition", "logic"})
            self.assertAlmostEqual(l1_by_role["thought"].alpha_pos, 0.65, places=6)
            self.assertAlmostEqual(l1_by_role["thought"].max_delta_ratio, 0.11, places=6)
            self.assertAlmostEqual(l1_by_role["cognition"].alpha_pos, 2.4, places=6)
            self.assertAlmostEqual(l1_by_role["cognition"].alpha_neg, 1.5, places=6)
            self.assertAlmostEqual(l1_by_role["cognition"].max_delta_ratio, 0.15, places=6)
            self.assertAlmostEqual(l1_by_role["logic"].alpha_pos, 1.7, places=6)
            self.assertAlmostEqual(l1_by_role["logic"].alpha_neg, 0.9, places=6)
            self.assertAlmostEqual(l1_by_role["logic"].max_delta_ratio, 0.08, places=6)

            # Verify L0 cognition & concept isolation
            l0_by_role = {sl.role: sl for sl in cfg.layer_slices[0]}
            self.assertAlmostEqual(l0_by_role["cognition"].alpha_pos, 2.1, places=6)
            self.assertAlmostEqual(l0_by_role["cognition"].max_delta_ratio, 0.12, places=6)
            self.assertAlmostEqual(l0_by_role["concept"].alpha_pos, 1.3, places=6)
            self.assertAlmostEqual(l0_by_role["concept"].max_delta_ratio, 0.09, places=6)

            # Verify per-slice norm cap prevents a massive style slice from drowning a cognition slice on L1
            q_mat, _ = np.linalg.qr(rng.normal(size=(self.d_model, 2)).astype(np.float64))
            d_huge = LayerSaeSlice(
                layer=1,
                role="style",
                clamp_mode="group_b_threshold_band",
                W_enc_pos=np.ascontiguousarray(q_mat[:, :1].T, dtype=np.float32),
                W_dec_pos=np.ascontiguousarray(q_mat[:, :1], dtype=np.float32),
                b_enc_pos=np.array([5.0], dtype=np.float32),
                theta_pos=np.array([0.1], dtype=np.float32),
                band_width_pos=np.array([0.2], dtype=np.float32),
                target_levels_pos=np.array([1000.0], dtype=np.float32),
                pos_indices=np.array([4096], dtype=np.int32),
                alpha_pos=1.0,
                max_delta_ratio=0.05,
            )
            d_cog = LayerSaeSlice(
                layer=1,
                role="cognition",
                clamp_mode="group_b_threshold_band",
                W_enc_pos=np.ascontiguousarray(q_mat[:, 1:2].T, dtype=np.float32),
                W_dec_pos=np.ascontiguousarray(q_mat[:, 1:2], dtype=np.float32),
                b_enc_pos=np.array([5.0], dtype=np.float32),
                theta_pos=np.array([0.1], dtype=np.float32),
                band_width_pos=np.array([0.2], dtype=np.float32),
                target_levels_pos=np.array([0.5], dtype=np.float32),
                pos_indices=np.array([1], dtype=np.int32),
                alpha_pos=1.0,
                max_delta_ratio=0.10,
            )
            cfg_cap = CartridgeRuntimeConfig(
                name="cap_isolation",
                version="2.1",
                clamp_mode="group_b_threshold_band",
                layer_slices={1: [d_huge, d_cog]},
                max_delta_ratio=0.15,
                concept_mode="none",
            )
            model = _make_torch_toy(self.embed_weights, self.layer_weights)
            pt_backend = create_backend("torch")
            seq = torch.tensor([[1, 12, 13, 14, 2]], dtype=torch.long)
            with torch.no_grad():
                h_in = model.model.embed_tokens(seq)
                h_l0 = model.model.layers[0](h_in)
                h_l1_base = model.model.layers[1](h_l0)

            try:
                pt_backend.attach_cartridge(model, cfg_cap, tokenizer=self.tokenizer)
                with torch.no_grad():
                    _ = model.model.embed_tokens(seq)
                    h0_st = model.model.layers[0](h_in)
                    h1_st = model.model.layers[1](h0_st)
                delta = (h1_st - h_l1_base)[0, 2].numpy()
                # Component along huge style direction must be capped at 0.05 * ||h_l1_base||
                x_norm = float(np.linalg.norm(h_l1_base[0, 2].numpy()))
                huge_proj = abs(float(np.dot(delta, q_mat[:, 0])))
                cog_proj = abs(float(np.dot(delta, q_mat[:, 1])))
                self.assertLessEqual(huge_proj, 0.05 * x_norm + 1e-5)
                self.assertGreater(cog_proj, 0.04 * x_norm)
            finally:
                pt_backend.remove_hooks(model)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_logic_coeff_gating_and_optional_mlx_parity(self):
        import torch

        rng = np.random.default_rng(8003)
        t_thought = _ortho_slice_tensors(rng, self.d_model, 2, single_polarity=True, idx_offset=4096)
        t_cog = _ortho_slice_tensors(rng, self.d_model, 2, 1, idx_offset=5)
        t_logic = _ortho_slice_tensors(rng, self.d_model, 2, 1, idx_offset=15)
        t_concept = _ortho_slice_tensors(rng, self.d_model, 2, 0, idx_offset=25)
        t_style = _ortho_slice_tensors(rng, self.d_model, 2, single_polarity=True, idx_offset=4110)

        cfg = CartridgeRuntimeConfig(
            name="parity_4slot",
            version="2.1",
            clamp_mode="group_b_threshold_band",
            style_type="sae_soft_clamp",
            style_layers=[1, 3],
            concept_mode="sae_slice",
            concept_layers=[0],
            layer_slices={
                0: [
                    LayerSaeSlice.from_slice_tensors(
                        t_cog, layer=0, role="cognition", alpha_pos=1.6, alpha_neg=0.8, max_delta_ratio=0.12
                    ),
                    LayerSaeSlice.from_slice_tensors(
                        t_concept, layer=0, role="concept", alpha_pos=1.1, max_delta_ratio=0.10
                    ),
                ],
                1: [
                    LayerSaeSlice.from_slice_tensors(
                        t_thought, layer=1, role="thought", alpha_pos=0.8, max_delta_ratio=0.12
                    ),
                    LayerSaeSlice.from_slice_tensors(
                        t_cog, layer=1, role="cognition", alpha_pos=1.8, alpha_neg=1.1, max_delta_ratio=0.14
                    ),
                    LayerSaeSlice.from_slice_tensors(
                        t_logic, layer=1, role="logic", alpha_pos=1.4, alpha_neg=0.7, max_delta_ratio=0.10
                    ),
                ],
                3: [
                    LayerSaeSlice.from_slice_tensors(
                        t_style, layer=3, role="style", alpha_pos=0.9, max_delta_ratio=0.12
                    ),
                ],
            },
            skip_prefix_positions=2,
            warmth_state_s=0.0,
            warmth_auto_trigger=False,
        )

        torch_model = _make_torch_toy(self.embed_weights, self.layer_weights)
        pt_backend = create_backend("torch")
        test_ids = [1, 10, 14, 17, 19, 2]

        # Check logic_coeff=0.0 skips logic slice vs logic_coeff=1.5 scales logic slice
        try:
            pt_backend.attach_cartridge(torch_model, cfg, tokenizer=self.tokenizer, logic_coeff=0.0)
            with torch.no_grad():
                out_l0 = torch_model(torch.tensor([test_ids], dtype=torch.long)).cpu().numpy()
        finally:
            pt_backend.remove_hooks(torch_model)

        try:
            pt_backend.attach_cartridge(torch_model, cfg, tokenizer=self.tokenizer, logic_coeff=1.5)
            with torch.no_grad():
                out_l15 = torch_model(torch.tensor([test_ids], dtype=torch.long)).cpu().numpy()
        finally:
            pt_backend.remove_hooks(torch_model)

        self.assertGreater(float(np.max(np.abs(out_l15 - out_l0))), 1e-3)

        if HAS_MLX_RUNTIME:
            import mlx.core as mx

            mlx_model = _make_mlx_toy(self.embed_weights, self.layer_weights)
            mx_backend = create_backend("mlx")
            try:
                mx_backend.attach_cartridge(
                    mlx_model, cfg, tokenizer=self.tokenizer, logic_coeff=1.5
                )
                out_mx_arr = mlx_model(mx.array([test_ids], dtype=mx.int32))
                mx.eval(out_mx_arr)
                out_mx = np.array(out_mx_arr, dtype=np.float32)
                self.assertLess(float(np.max(np.abs(out_l15 - out_mx))), 1e-5)
            finally:
                mx_backend.remove_hooks(mlx_model)


class TestCrossCardMixerAndPlayer(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_compose_export_and_player_swap_slot(self):
        rng = np.random.default_rng(8010)
        d_model = 16
        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = os.path.join(tmpdir, "base_soul")
            donor_style_dir = os.path.join(tmpdir, "invoker_author_style")
            composed_dir = os.path.join(tmpdir, "mixed_soul")
            os.makedirs(base_dir)
            os.makedirs(donor_style_dir)

            # Base cartridge has Style + Cognition + Concept + Logic
            save_sae_slice_safetensors(
                os.path.join(base_dir, "style_L3.safetensors"),
                _ortho_slice_tensors(rng, d_model, 2, single_polarity=True, idx_offset=4096),
            )
            cog_t = _ortho_slice_tensors(rng, d_model, 2, 1, idx_offset=10)
            save_sae_slice_safetensors(os.path.join(base_dir, "cognition_L1.safetensors"), cog_t)
            con_t = _ortho_slice_tensors(rng, d_model, 2, 0, idx_offset=20)
            con_t["sensitivity_G_pos"] = np.array([0.1, 0.2], dtype=np.float32)
            con_t["q85_neutral_pos"] = np.array([-0.1, -0.2], dtype=np.float32)
            save_sae_slice_safetensors(os.path.join(base_dir, "concept_L0.safetensors"), con_t)
            log_t = _ortho_slice_tensors(rng, d_model, 2, 1, idx_offset=30)
            save_sae_slice_safetensors(os.path.join(base_dir, "logic_L1.safetensors"), log_t)

            with open(os.path.join(base_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "2.0",
                        "name": "BaseSoul",
                        "base_model": "Qwen/Qwen3-8B",
                        "plasticity": {"gamma": 0.70, "initial_warmth": 0.0, "auto_trigger": False},
                        "style": {
                            "type": "sae_soft_clamp",
                            "files": {"3": "style_L3.safetensors"},
                            "clamp_mode": "group_b_threshold_band",
                            "default_alpha": 1.0,
                            "alpha_pos_by_layer": {"3": 0.5},
                            "max_delta_ratio_by_layer": {"3": 0.12},
                        },
                        "cognition": {
                            "files": {"1": "cognition_L1.safetensors"},
                            "clamp_mode": "group_b_threshold_band",
                            "alpha_pos_by_layer": {"1": 2.2},
                            "alpha_neg_by_layer": {"1": 1.0},
                            "max_delta_ratio_by_layer": {"1": 0.14},
                        },
                        "concept": {
                            "type": "sae_slice",
                            "mode": "sae_sensitized",
                            "files": {"0": "concept_L0.safetensors"},
                            "clamp_mode": "group_b_threshold_band",
                            "default_coeff": 1.0,
                            "alpha_pos_by_layer": {"0": 1.2},
                            "max_delta_ratio_by_layer": {"0": 0.10},
                        },
                        "logic": {
                            "files": {"1": "logic_L1.safetensors"},
                            "clamp_mode": "group_b_threshold_band",
                            "default_coeff": 1.0,
                            "alpha_pos_by_layer": {"1": 1.4},
                            "alpha_neg_by_layer": {"1": 0.9},
                            "max_delta_ratio_by_layer": {"1": 0.10},
                        },
                    },
                    f,
                )

            # Invoker author donor card (uses stem "Qwen3-8B" and L1 thought + L3 style)
            donor_thought = _ortho_slice_tensors(rng, d_model, 3, single_polarity=True, idx_offset=4150)
            donor_style = _ortho_slice_tensors(rng, d_model, 2, single_polarity=True, idx_offset=4200)
            save_sae_slice_safetensors(
                os.path.join(donor_style_dir, "thought_L1_sae_slice.safetensors"), donor_thought
            )
            save_sae_slice_safetensors(
                os.path.join(donor_style_dir, "style_L3_sae_slice.safetensors"), donor_style
            )
            with open(os.path.join(donor_style_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "2.0",
                        "name": "ShenFu_Invoker",
                        "base_model": "Qwen3-8B",
                        "style": {
                            "type": "sae_soft_clamp",
                            "files": {
                                "1": "thought_L1_sae_slice.safetensors",
                                "3": "style_L3_sae_slice.safetensors",
                            },
                            "layer_roles": {"1": "thought", "3": "style"},
                            "clamp_mode": "group_b_threshold_band",
                            "default_alpha": 1.25,
                            "alpha_pos_by_layer": {"1": 0.77, "3": 0.95},
                            "max_delta_ratio_by_layer": {"1": 0.13, "3": 0.15},
                        },
                    },
                    f,
                )

            # Compose and export
            exported = export_composed_cartridge(
                composed_dir,
                base_dir,
                style_from=donor_style_dir,
                name="MixedSoul_ShenFu",
            )
            self.assertEqual(exported, composed_dir)
            reloaded = load_cartridge_bundle(composed_dir)
            self.assertEqual(reloaded.name, "MixedSoul_ShenFu")
            self.assertFalse(reloaded.warmth_auto_trigger)
            self.assertEqual(reloaded.warmth_state_s, 0.0)
            self.assertEqual(reloaded.style_coeff, 1.25)

            # Verify Style/Thought came from donor while Cognition + Concept + Logic remained intact
            l1_roles = {sl.role: sl for sl in reloaded.layer_slices[1]}
            self.assertEqual(set(l1_roles.keys()), {"thought", "cognition", "logic"})
            self.assertTrue(np.array_equal(l1_roles["thought"].pos_indices, donor_thought["feature_indices"]))
            self.assertAlmostEqual(l1_roles["thought"].alpha_pos, 0.77, places=6)
            self.assertFalse(l1_roles["thought"].apply_b_dec_to_input)
            self.assertTrue(np.array_equal(l1_roles["cognition"].pos_indices, cog_t["pos_indices"]))
            self.assertTrue(np.allclose(l1_roles["cognition"].W_enc_pos, cog_t["W_enc_pos"]))
            self.assertTrue(np.array_equal(l1_roles["logic"].pos_indices, log_t["pos_indices"]))
            self.assertTrue(np.allclose(reloaded.layer_slices[0][0].W_enc_pos, con_t["W_enc_pos"]))

            # Logic soft prompt + logic SAE slices coexistence across export/reload
            lp_donor = CartridgeRuntimeConfig(
                name="LogicWithSoftPrompt",
                base_model="Qwen/Qwen3-8B",
                layer_slices={1: [reloaded.layer_slices[1][2]]},
                logic_prompt=rng.normal(0.0, 0.1, size=(3, d_model)).astype(np.float32),
                logic_coeff=1.2,
            )
            lp_dir = os.path.join(tmpdir, "mixed_with_logic_prompt")
            export_composed_cartridge(
                lp_dir,
                composed_dir,
                logic_from=lp_donor,
                max_delta_ratio_by_layer={1: 0.22},
            )
            reloaded_lp = load_cartridge_bundle(lp_dir)
            self.assertIsNotNone(reloaded_lp.logic_prompt)
            self.assertEqual(reloaded_lp.logic_prompt.shape, (3, d_model))
            self.assertAlmostEqual(reloaded_lp.logic_coeff, 1.2, places=6)
            self.assertAlmostEqual(reloaded_lp.max_delta_ratio_by_layer[1], 0.22, places=6)
            self.assertTrue(any(sl.role == "logic" for sl in reloaded_lp.layer_slices[1]))

            # Incompatible base_model must raise ValueError
            bad_donor = CartridgeRuntimeConfig(
                name="LlamaCard",
                base_model="meta-llama/Llama-3-8B",
                layer_slices={},
            )
            with self.assertRaises(ValueError):
                compose_cartridges(base_dir, style_from=bad_donor)

            # Test CartridgePlayer(..., style_card=...), swap_slot, arg parser, and format_cartridge_info
            emb = rng.normal(0.0, 0.4, size=(32, d_model)).astype(np.float32)
            lw = [rng.normal(0.0, 0.05, size=(d_model, d_model)).astype(np.float32) for _ in range(4)]
            model = _make_torch_toy(emb, lw)

            with self.assertRaises(ValueError):
                CartridgePlayer(
                    model_path="Qwen/Qwen3-8B",
                    cartridge=base_dir,
                    style_card=donor_style_dir,
                    backend="torch",
                    precision="4bit",
                    model=model,
                    tokenizer=ToyTokenizer(),
                    quiet=True,
                )

            player = CartridgePlayer(
                model_path="Qwen/Qwen3-8B",
                cartridge=base_dir,
                style_card=donor_style_dir,
                backend="torch",
                model=model,
                tokenizer=ToyTokenizer(),
                quiet=True,
            )
            info = player.format_cartridge_info()
            self.assertIn("Logic Steering", info)
            self.assertIn("L1(thought:", info)
            self.assertIn("L3(style:", info)
            self.assertFalse(player.plasticity.auto_trigger)

            # Hot-swap back to base_dir's style via swap_slot; invalid slot raises ValueError
            with self.assertRaises(ValueError):
                player.swap_slot("invalid_slot", base_dir)
            swapped = player.swap_slot("style", base_dir)
            self.assertNotIn("thought", {sl.role for sl in swapped.layer_slices.get(1, [])})
            self.assertEqual(swapped.layer_slices[3][0].alpha_pos, 0.5)

            # CLI arg parser check
            args = build_arg_parser().parse_args(
                [
                    "--cartridge",
                    base_dir,
                    "--style_card",
                    donor_style_dir,
                    "--cognition_card",
                    base_dir,
                    "--concept_card",
                    base_dir,
                    "--logic_card",
                    base_dir,
                ]
            )
            self.assertEqual(args.style_card, donor_style_dir)
            self.assertEqual(args.logic_card, base_dir)


class TestSoulAssemblerV21(unittest.TestCase):
    def test_partition_guards_entity_blacklist_and_assembly(self):
        rng = np.random.default_rng(8020)
        d_model = 12
        d_content = 16
        d_sae = 32

        # Identity-like encoder/decoder in first 12 dims of B_content and first 12 dims of B_delta
        W_enc = np.zeros((d_sae, d_model), dtype=np.float32)
        W_dec = np.zeros((d_model, d_sae), dtype=np.float32)
        # B_content [0:16]
        W_enc[:d_model, :] = np.eye(d_model, dtype=np.float32)
        W_dec[:, :d_model] = np.eye(d_model, dtype=np.float32)
        W_enc[12:16, :4] = 0.5 * np.eye(4, dtype=np.float32)
        W_dec[:4, 12:16] = 0.5 * np.eye(4, dtype=np.float32)
        # B_delta [16:32]
        W_enc[16 : 16 + d_model, :] = np.eye(d_model, dtype=np.float32)
        W_dec[:, 16 : 16 + d_model] = np.eye(d_model, dtype=np.float32)
        W_enc[28:32, :4] = 0.5 * np.eye(4, dtype=np.float32)
        W_dec[:4, 28:32] = 0.5 * np.eye(4, dtype=np.float32)

        sae = PretrainedSAE(
            W_enc=W_enc,
            W_dec=W_dec,
            b_enc=np.zeros(d_sae, dtype=np.float32),
            b_dec=np.zeros(d_model, dtype=np.float32),
            threshold=np.full(d_sae, 0.1, dtype=np.float32),
            sae_type="jumprelu",
            apply_b_dec_to_input=False,
            d_content=d_content,
        )

        # Feature 2 (B_content) and Feature 18 (B_delta) fire heavily on entity token "xiangzi" (id=50)
        tok = ToyTokenizer(id_to_text={50: "xiangzi", 51: "rain", 52: "street", 53: "night"})
        seq_h = np.zeros((8, d_model), dtype=np.float32)
        seq_h[0:2, :] = 0.2  # skip_prefix=2 (must be ignored!)
        seq_h[2:6, 2] = 4.0  # tokens 50 -> triggers feat 2 (B_content) and 18 (B_delta)
        seq_h[6:8, 3] = 3.0  # tokens 51, 52 -> triggers feat 3 and 19
        items = [LayerActivationItem(hidden_states=seq_h, token_ids=[51, 52, 50, 50, 50, 50, 51, 52])]

        contaminated_delta = find_entity_contaminated_features(
            sae,
            items,
            tok,
            ["xiangzi"],
            skip_prefix=2,
            top_k_tokens=8,
            max_entity_hit_ratio=0.30,
            partition_range=(d_content, d_sae),
        )
        self.assertIn(18, contaminated_delta)
        self.assertNotIn(19, contaminated_delta)
        self.assertNotIn(2, contaminated_delta)  # outside partition_range

        contaminated_content = find_entity_contaminated_features(
            sae,
            items,
            tok,
            ["xiangzi"],
            skip_prefix=2,
            top_k_tokens=8,
            max_entity_hit_ratio=0.30,
            partition_range=(0, d_content),
        )
        self.assertIn(2, contaminated_content)

        # Construct pos/neg/neutral activations where dim 2 and 3 are high in pos, dim 4 is high in neg
        pos_acts = rng.normal(0.0, 0.05, size=(40, d_model)).astype(np.float32)
        pos_acts[:, 2] += 5.0
        pos_acts[:, 3] += 3.0
        pos_acts[:, 5] += 2.5

        neg_acts = rng.normal(0.0, 0.05, size=(40, d_model)).astype(np.float32)
        neg_acts[:, 4] += 4.0
        neg_acts[:, 6] += 3.0

        neu_acts = rng.normal(0.0, 0.05, size=(40, d_model)).astype(np.float32)

        # Style slice MUST stay in B_delta [d_content, d_sae) and exclude contaminated feature 18
        # (Disable real-SAE outlier spike guard on this synthetic theta=0.1 fixture where pos=+3.0.)
        style_tensors, style_rep = mine_pp_msae_style_slice(
            sae,
            pos_acts,
            neg_acts,
            num_features=3,
            forbidden_indices=contaminated_delta,
            max_target_theta_ratio=0.0,
        )
        self.assertEqual(style_rep["partition"], "B_delta")
        self.assertTrue(np.all(style_tensors["feature_indices"] >= d_content))
        self.assertNotIn(18, style_tensors["feature_indices"].tolist())
        self.assertIn(19, style_tensors["feature_indices"].tolist())

        # Bidirectional cognition / concept / logic slices MUST stay in B_content [0, d_content)
        cog_tensors, cog_rep = mine_bidirectional_slot_slice(
            sae,
            pos_acts,
            neg_acts,
            layer=1,
            role="cognition",
            num_pos=3,
            num_neg=2,
            forbidden_indices=contaminated_content,
        )
        self.assertEqual(cog_rep["partition"], "B_content")
        self.assertTrue(np.all(cog_tensors["pos_indices"] < d_content))
        self.assertTrue(np.all(cog_tensors["neg_indices"] < d_content))
        self.assertNotIn(2, cog_tensors["pos_indices"].tolist())
        self.assertNotIn("sensitivity_G_pos", cog_tensors)

        con_tensors, con_rep = mine_bidirectional_slot_slice(
            sae,
            pos_acts,
            neg_acts,
            neutral_acts=neu_acts,
            layer=0,
            role="concept",
            num_pos=2,
            num_neg=0,
            include_sensitivity_G=True,
            forbidden_indices=contaminated_content,
        )
        self.assertTrue(con_rep["has_sensitivity_G"])
        self.assertIn("sensitivity_G_pos", con_tensors)
        self.assertIn("q85_neutral_pos", con_tensors)

        log_tensors, _ = mine_bidirectional_slot_slice(
            sae,
            pos_acts,
            neg_acts,
            layer=1,
            role="logic",
            num_pos=2,
            num_neg=2,
            forbidden_indices=contaminated_content,
        )

        # End-to-end 4-slot assembly
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = os.path.join(tmpdir, "luotuo_xiangzi_soul")
            assemble_v2_1_soul_cartridge(
                out_dir,
                name="LuotuoXiangzi_Soul",
                base_model="Qwen/Qwen3-8B",
                style_slices={1: style_tensors, 3: style_tensors},
                style_layer_roles={1: "thought", 3: "style"},
                cognition_slices={1: cog_tensors},
                concept_slices={0: con_tensors},
                logic_slices={1: log_tensors},
            )
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "assembly_report.json")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "thought_L1_sae_slice.safetensors")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "style_L3_sae_slice.safetensors")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "cognition_L1_sae_slice.safetensors")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "concept_L0_sae_slice.safetensors")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "logic_L1_sae_slice.safetensors")))

            cfg = load_cartridge_bundle(out_dir)
            self.assertFalse(cfg.warmth_auto_trigger)
            self.assertEqual(cfg.warmth_state_s, 0.0)
            self.assertEqual(cfg.style_coeff, 1.0)
            self.assertEqual(cfg.concept_coeff, 1.0)
            self.assertEqual(cfg.logic_coeff, 1.0)
            self.assertEqual(cfg.concept_mode, "sae_sensitized")
            l1_roles = {sl.role: sl for sl in cfg.layer_slices[1]}
            self.assertEqual(set(l1_roles.keys()), {"thought", "cognition", "logic"})
            self.assertAlmostEqual(l1_roles["thought"].alpha_pos, 0.65, places=6)
            self.assertAlmostEqual(l1_roles["cognition"].alpha_pos, 2.2, places=6)
            self.assertAlmostEqual(l1_roles["cognition"].alpha_neg, 1.0, places=6)
            self.assertAlmostEqual(l1_roles["logic"].alpha_pos, 1.4, places=6)
            self.assertAlmostEqual(l1_roles["logic"].alpha_neg, 0.9, places=6)
            self.assertFalse(l1_roles["cognition"].apply_b_dec_to_input)


if __name__ == "__main__":
    unittest.main()
