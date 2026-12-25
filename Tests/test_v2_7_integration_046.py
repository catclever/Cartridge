"""
End-to-End Cartridge v2.7 Integration Tests (Task 046 drafts).

Validates:
  1. `cohab_decoupling`: `BookActivatorSlot2Bank` x `ValueForest` Mode A (`shared_layers=[20, 22]`,
     native `L18/20/22` alphas `{18:0.14, 20:0.16, 22:0.16}` untouched, zero static amputation,
     legacy `Slot2CognitionBank` regression preserved).
  2. `bundle_io`: Cartridge v2.7 save/load roundtrip, upstream `book_activator_stage2_steer_bank_v1`
     compatibility, legacy v2.6 roundtrip, and `pruning_audit` routing summary.
  3. `TorchBackend` + `MLXBackend` (real Metal/MLX if available): polymorphic `BookActivatorSlot2Hook`,
     `spliced_delta == 0.0`, dormant short-circuit, raw-mode (`isolation=None`) safety,
     1D `active_delta` orthogonalization, and joint norm ceiling.
  4. `forge.py` `--slot2_source book_activator` end-to-end (zero LLM, zero `BookSoulLedger` required)
     and `--base_card` incremental Slot 2 swap onto a v2.6 Slot 3 card.
  5. `CartridgePlayer` smoke & `pipeline/config.yaml` v2.7 keys cleanly loadable.
"""

from __future__ import annotations

import copy
import importlib.abc
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _install_task_046_aliases() -> None:
    """Route target module imports to their `_task_046.py` draft files in-process."""
    if os.environ.get("CARTRIDGE_TEST_USE_MERGED") == "1":
        return

    mapping = {
        "pipeline.runtime.cohab_decoupling": os.path.join(
            REPO_ROOT, "pipeline", "runtime", "cohab_decoupling_task_046.py"
        ),
        "pipeline.runtime.bundle_io": os.path.join(
            REPO_ROOT, "pipeline", "runtime", "bundle_io_task_046.py"
        ),
        "pipeline.miners.soul_assembler": os.path.join(
            REPO_ROOT, "pipeline", "miners", "soul_assembler_task_046.py"
        ),
        "pipeline.backends.mlx_backend": os.path.join(
            REPO_ROOT, "pipeline", "backends", "mlx_backend_task_046.py"
        ),
        "pipeline.backends.torch_backend": os.path.join(
            REPO_ROOT, "pipeline", "backends", "torch_backend_task_046.py"
        ),
        "pipeline.forge": os.path.join(REPO_ROOT, "pipeline", "forge_task_046.py"),
        "pipeline.runtime.player": os.path.join(
            REPO_ROOT, "pipeline", "runtime", "player_task_046.py"
        ),
    }

    existing_drafts = {k: v for k, v in mapping.items() if os.path.isfile(v)}
    if not existing_drafts:
        return

    # Remove any previously cached non-draft versions
    for mod_name in list(existing_drafts.keys()):
        if mod_name in sys.modules:
            mod_file = getattr(sys.modules[mod_name], "__file__", "") or ""
            if "_task_046" not in mod_file:
                del sys.modules[mod_name]

    class _DraftFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: Any, target: Any = None):
            draft_path = existing_drafts.get(fullname)
            if draft_path is None:
                return None
            return importlib.util.spec_from_file_location(fullname, draft_path)

    sys.meta_path.insert(0, _DraftFinder())


_install_task_046_aliases()

from pipeline.backends.mlx_backend import MLXBackend
from pipeline.backends.torch_backend import TorchBackend
from pipeline.forge import build_arg_parser, forge_cartridge
from pipeline.runtime.backend_abc import CartridgeBackend
from pipeline.runtime.book_activator import (
    CARTRIDGE_BOOK_ACTIVATOR_FORMAT_ID,
    UPSTREAM_BOOK_ACTIVATOR_FORMAT_ID,
    BookActivatorLayerParam,
    BookActivatorSlot2Bank,
    BookActivatorSlot2Hook,
)
from pipeline.runtime.bundle_io import (
    CartridgeRuntimeConfig,
    compose_cartridges,
    load_cartridge_bundle,
    write_cartridge_bundle_files,
)
from pipeline.runtime.cohab_decoupling import apply_cohab_mode_to_banks
from pipeline.runtime.gearbox import TurnProbeIsolationSpec
from pipeline.runtime.player import CartridgePlayer
from pipeline.runtime.slot2_cognition import (
    Slot2CognitionBank,
    Slot2LayerBank,
    Slot2LayerClusterParam,
)
from pipeline.runtime.slot3_attitude import (
    LeadAntiCapitulationSpec,
    MultiLayerValueTreeBank,
    MultiLayerValueTreeCluster,
    ResidualSteerSlice,
)


def _unit_np(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / max(n, 1e-12)).astype(np.float32)


def _make_ba_bank(
    d_model: int = 32,
    layers: Sequence[int] = (18, 20, 22),
    *,
    format_id: str = CARTRIDGE_BOOK_ACTIVATOR_FORMAT_ID,
    tau_chat: float = 0.25,
    sat_chat: float = 1.25,
    signal_dir_by_layer: Optional[Dict[int, np.ndarray]] = None,
    u_steer_dir_by_layer: Optional[Dict[int, np.ndarray]] = None,
    alpha_by_layer: Optional[Dict[int, float]] = None,
) -> BookActivatorSlot2Bank:
    rng = np.random.default_rng(46)
    lps: Dict[int, BookActivatorLayerParam] = {}
    d_c = 8
    k_sel = 2
    for l_i in layers:
        if signal_dir_by_layer is not None and l_i in signal_dir_by_layer:
            q0 = _unit_np(signal_dir_by_layer[l_i]).astype(np.float64)
            mat = rng.standard_normal((d_model, d_c))
            mat[:, 0] = q0
            w_ccs, _ = np.linalg.qr(mat)
        else:
            w_ccs, _ = np.linalg.qr(rng.standard_normal((d_model, d_c)))
        a_units = np.zeros((d_c, k_sel), dtype=np.float32)
        a_units[0, 0] = 1.0
        a_units[1, 1] = 1.0
        u_gate = np.zeros((d_c, 2), dtype=np.float32)
        u_gate[0, 0] = 1.0
        u_gate[1, 1] = 1.0

        u_steer = np.zeros((k_sel, d_model), dtype=np.float32)
        if u_steer_dir_by_layer is not None and l_i in u_steer_dir_by_layer:
            u_steer[0] = _unit_np(u_steer_dir_by_layer[l_i])
            u_steer[1] = _unit_np(u_steer_dir_by_layer[l_i])
        else:
            u_steer[0] = _unit_np(w_ccs[:, 0])
            u_steer[1] = _unit_np(w_ccs[:, 1])

        lps[int(l_i)] = BookActivatorLayerParam(
            layer=int(l_i),
            rms=2.0,
            mu_bg=np.zeros((d_model,), dtype=np.float32),
            V_lit=np.zeros((d_model, 0), dtype=np.float32),
            W_ccs=w_ccs.astype(np.float32),
            A_units=a_units,
            U_steer=u_steer,
            U_gate_basis=u_gate,
            mu_chat_obj=np.zeros((d_c,), dtype=np.float32),
            mu_raw_obj=np.zeros((d_c,), dtype=np.float32),
            tau_chat=float(tau_chat),
            sat_chat=float(sat_chat),
            tau_raw=float(tau_chat),
            sat_raw=float(sat_chat),
            selected_unit_ids=(1, 3),
            diagnostics={"gate_subspace_rank": 2},
        )
    return BookActivatorSlot2Bank(
        book_id="test_book_v27",
        layer_params=lps,
        alpha_by_layer=alpha_by_layer or {18: 0.14, 20: 0.16, 22: 0.16},
        format_id=format_id,
        pruning_audit={
            "filter_mode": "s2a_auto_cog_filtered",
            "k_total": 4,
            "rule3_kept": [0, 1, 3],
            "rule3_pruned": {"dead": [], "local": [2], "duplicate": []},
            "selected_unit_ids": [1, 3],
            "plot_or_local_facets": [{"unit_id": 0, "routing_reason": "plot_or_low_cog_score"}],
        },
    )


def _make_legacy_s2_bank(
    d_model: int = 32,
    layers: Sequence[int] = (15, 20, 22),
    alphas: Optional[Dict[int, float]] = None,
) -> Slot2CognitionBank:
    rng = np.random.default_rng(146)
    lbs: Dict[int, Slot2LayerBank] = {}
    for l_i in layers:
        u = _unit_np(rng.standard_normal(d_model))
        v_neg = _unit_np(rng.standard_normal(d_model))
        b_dir = _unit_np(rng.standard_normal(d_model))
        lbs[int(l_i)] = Slot2LayerBank(
            layer=int(l_i),
            mu_neu=np.zeros((d_model,), dtype=np.float32),
            rms=2.0,
            V_lit=np.zeros((d_model, 0), dtype=np.float32),
            b_dir=b_dir,
            clusters=[
                Slot2LayerClusterParam(
                    cluster_id=0,
                    P_T=np.eye(d_model, 2, dtype=np.float32),
                    u_stance=u,
                    v_neg=v_neg,
                    tau=0.5,
                    sat=1.5,
                    target_shift=1.0,
                    neg_deadzone=0.2,
                    tau_chat=0.5,
                    sat_chat=1.5,
                )
            ],
        )
    return Slot2CognitionBank(
        persona_id="legacy_v26",
        layer_banks=lbs,
        alpha_by_layer=alphas or {15: 0.14, 20: 0.16, 22: 0.16},
    )


def _make_s3_bank(
    d_model: int = 32,
    probe_layers: Sequence[int] = (20,),
    steer_layers: Sequence[int] = (20, 22, 24),
    steer_dir: Optional[np.ndarray] = None,
    with_lead_anti: bool = True,
) -> MultiLayerValueTreeBank:
    rng = np.random.default_rng(246)
    p_ls = tuple(sorted(int(l) for l in probe_layers))
    s_ls = tuple(sorted(int(l) for l in steer_layers))
    u_vec = _unit_np(steer_dir if steer_dir is not None else rng.standard_normal(d_model))
    p_vec = _unit_np(rng.standard_normal(d_model))
    res_slices = {
        l_i: ResidualSteerSlice(
            layer=l_i,
            V_steer=u_vec[None, :],
            target_shifts=np.array([1.0], dtype=np.float32),
            neutral_mean_dst=np.zeros((d_model,), dtype=np.float32),
            alpha_res=0.16,
            max_delta_ratio=0.14,
        )
        for l_i in s_ls
    }
    cl = MultiLayerValueTreeCluster(
        cluster_id=0,
        name="resolve",
        prototypes_by_layer={l_i: p_vec[None, :] for l_i in p_ls},
        deadzones_src=np.array([0.5], dtype=np.float32),
        scales_src=np.array([1.0], dtype=np.float32),
        residual_slices_by_layer=res_slices,
    )
    lead_spec = None
    if with_lead_anti:
        lead_spec = LeadAntiCapitulationSpec(
            layers=tuple(s_ls),
            V_anti_by_layer={l_i: u_vec[None, :] for l_i in s_ls},
            mu_pos_lead_by_layer={l_i: np.zeros((d_model,), dtype=np.float32) for l_i in s_ls},
            margin_by_layer={l_i: np.array([0.2], dtype=np.float32) for l_i in s_ls},
            gamma_lead=1.35,
            lead_window_tokens=12,
            lead_decay_tokens=4,
            include_prefill_last_token=True,
            max_delta_ratio_by_layer={l_i: 0.12 for l_i in s_ls},
        )
    return MultiLayerValueTreeBank(
        persona_id="test_s3",
        probe_layers=p_ls,
        steer_layers=s_ls,
        d_model=d_model,
        clusters=[cl],
        bg_mean_probe_by_layer={l_i: np.zeros((d_model,), dtype=np.float32) for l_i in p_ls},
        U_bank_probe_by_layer={l_i: np.zeros((0, 0), dtype=np.float32) for l_i in p_ls},
        deadzones_bank_src=np.array([0.5], dtype=np.float32),
        scales_bank_src=np.array([1.0], dtype=np.float32),
        proto_cluster_map=np.array([0], dtype=np.int32),
        alpha_res_by_layer={l_i: 0.16 for l_i in s_ls},
        max_delta_ratio_by_layer={l_i: 0.14 for l_i in s_ls},
        shell_basis_probe_by_layer={l_i: np.zeros((d_model, 0), dtype=np.float32) for l_i in p_ls},
        probe_space="full_d",
        lead_anti_spec=lead_spec,
    )


class _DummyTokenizer:
    def __init__(self) -> None:
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.bos_token_id = None
        self.chat_template = "chatml"

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [10 + (ord(ch) % 200) for ch in str(text)] or [11, 12]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(int(i)) for i in ids)

    def apply_chat_template(
        self,
        messages: Sequence[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        out = ""
        for m in messages:
            out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
        return out


class _TinyTorchLayer(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _TinyTorchModel(nn.Module):
    def __init__(self, num_layers: int = 25, d_model: int = 32, hidden_bias: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(512, d_model)
        self.layers = nn.ModuleList([_TinyTorchLayer(d_model) for _ in range(num_layers)])
        self.hidden_bias = hidden_bias
        self.config = type(
            "Cfg",
            (),
            {"hidden_size": d_model, "num_hidden_layers": num_layers, "model_type": "qwen3"},
        )()

    def forward(self, input_ids: torch.Tensor, hidden_override: Optional[torch.Tensor] = None) -> Dict[int, torch.Tensor]:
        _ = self.embed_tokens(input_ids)
        if hidden_override is not None:
            h = hidden_override.clone()
        else:
            h = torch.zeros((input_ids.shape[0], input_ids.shape[1], self.config.hidden_size), dtype=torch.float32)
            if self.hidden_bias is not None:
                h = h + self.hidden_bias
        outs: Dict[int, torch.Tensor] = {}
        for i, layer in enumerate(self.layers):
            h = layer(h)
            outs[i] = h
        return outs


class _MockForgeBackend(CartridgeBackend):
    """Lightweight deterministic backend for testing `forge.py --slot2_source book_activator`."""

    name = "mock"
    precision = "bf16"

    def __init__(self, d_model: int = 32, seed: int = 99) -> None:
        self.d_model = d_model
        self.rng = np.random.default_rng(seed)
        self.proj = self.rng.standard_normal((256, d_model)).astype(np.float32) * 0.25

    def load_model_and_tokenizer(self, model_path: str, auto_download: bool = False):
        return _TinyTorchModel(num_layers=25, d_model=self.d_model), _DummyTokenizer()

    def _hidden_for_ids(self, ids: Sequence[int], layers: Sequence[int]) -> Dict[int, np.ndarray]:
        t = max(2, len(ids))
        arr = np.zeros((t, self.d_model), dtype=np.float32)
        for i, tid in enumerate(ids):
            arr[i] = self.proj[int(tid) % 256]
        # Inject modest chapter-wide variance so CCS / bipolar atoms stay well-conditioned
        return {int(l): arr.copy() for l in layers}

    def extract_multilayer_from_ids(self, model: Any, win_ids: Sequence[int], layers: Sequence[int]):
        return self._hidden_for_ids(win_ids, layers)

    def extract_layer_activations(
        self,
        model: Any,
        tokenizer: Any,
        texts: Sequence[str],
        target_layer: int,
        exclude_special_tokens: bool = True,
        pooling: str = "none",
    ):
        from pipeline.runtime.slices import LayerActivationItem

        items = []
        for txt in texts:
            ids = tokenizer.encode(txt)
            h = self._hidden_for_ids(ids, [target_layer])[target_layer]
            if pooling == "mean":
                h = np.mean(h, axis=0, keepdims=True)
            items.append(LayerActivationItem(hidden_states=h, token_ids=ids))
        return items

    def attach_cartridge(self, *args, **kwargs):
        pass

    def remove_hooks(self, model: Optional[Any] = None):
        pass

    def generate(self, *args, **kwargs) -> str:
        return "mock reply"

    def compute_ppl(self, *args, **kwargs) -> float:
        return 10.0


class TestV27Integration046(unittest.TestCase):
    def test_01_cohab_decoupling_preserves_book_activator_doses(self) -> None:
        ba = _make_ba_bank(d_model=32, layers=(18, 20, 22))
        s3 = _make_s3_bank(d_model=32, probe_layers=(20,), steer_layers=(20, 22, 24))
        orig_u_steer = {l: ba.layer_params[l].U_steer.copy() for l in ba.layers}
        orig_a_units = {l: ba.layer_params[l].A_units.copy() for l in ba.layers}

        s2_out, s3_out, contract = apply_cohab_mode_to_banks(ba, s3, cohab_mode="mode_a")
        self.assertIsInstance(s2_out, BookActivatorSlot2Bank)
        self.assertEqual(contract["shared_layers"], [20, 22])
        self.assertEqual(contract["ortho_strategy"], "dynamic_active_delta")
        self.assertTrue(contract["parallel_clean_readout"])
        self.assertEqual(contract["dynamic_ortho_mode"], "active_delta")
        self.assertAlmostEqual(contract["slot3_res_scale"], 0.75)
        self.assertFalse(contract["ortho_diag"]["static_amputation"])
        self.assertFalse(contract["ortho_diag"]["natural_low_dose_recalibrated"])
        # Native L18/20/22 doses MUST NOT be overwritten
        self.assertEqual(s2_out.alpha_by_layer, {18: 0.14, 20: 0.16, 22: 0.16})
        # Zero compile-time amputation
        for l in ba.layers:
            np.testing.assert_array_equal(s2_out.layer_params[l].U_steer, orig_u_steer[l])
            np.testing.assert_array_equal(s2_out.layer_params[l].A_units, orig_a_units[l])
        # Slot 3 scaled by 0.75
        self.assertAlmostEqual(s3_out.alpha_res_by_layer[20], 0.16 * 0.75, places=6)

        # static_union must be rejected for BookActivatorSlot2Bank
        with self.assertRaises(TypeError):
            apply_cohab_mode_to_banks(ba, s3, cohab_mode="mode_a", ortho_strategy="static_union")

        # Backward compat: legacy Slot2CognitionBank still regresses {15:0.14,20:0.16,22:0.16} -> {15:0.10,20:0.12,22:0.12}
        leg = _make_legacy_s2_bank(d_model=32)
        leg_out, _, leg_contract = apply_cohab_mode_to_banks(leg, s3, cohab_mode="mode_a")
        self.assertEqual(leg_out.alpha_by_layer, {15: 0.10, 20: 0.12, 22: 0.12})
        self.assertTrue(leg_contract["ortho_diag"]["natural_low_dose_recalibrated"])

    def test_02_bundle_io_v27_roundtrip_upstream_and_legacy_v26(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # A. Canonical v2.7 roundtrip (BookActivator + Slot 3)
            ba = _make_ba_bank(d_model=32)
            s3 = _make_s3_bank(d_model=32)
            s2_c, s3_c, cc = apply_cohab_mode_to_banks(ba, s3, cohab_mode="mode_a")

            cfg = CartridgeRuntimeConfig(
                name="BookV27",
                version="2.6",  # should auto-upgrade to 2.7
                base_model="Qwen/Qwen3-8B",
                slot2_cognition_bank=s2_c,
                slot3_attitude_bank=s3_c,
                cohab_contract=cc,
            )
            d27 = os.path.join(tmp, "card_v27")
            manifest, _ = write_cartridge_bundle_files(d27, cfg, verify_reload=True)
            self.assertEqual(manifest["version"], "2.7")
            cog = manifest["cognition"]
            self.assertEqual(cog["type"], "book_activator_slot2")
            self.assertEqual(cog["format"], CARTRIDGE_BOOK_ACTIVATOR_FORMAT_ID)
            self.assertEqual(cog["weights_path"], "cognition/slot2_book_activator.safetensors")
            self.assertEqual(cog["config_path"], "cognition/slot2_book_activator_config.json")
            self.assertEqual(cog["layers"], [18, 20, 22])
            self.assertEqual(cog["source_kind"], "book_activator_zero_summary")
            self.assertTrue(cog["forbid_pre_user_soft_tokens"])
            self.assertFalse(cog["apply_b_dec_to_input"])
            self.assertEqual(cog["softplus_floor"], 0.0)
            self.assertIn("pruning_audit", cog)
            self.assertEqual(cog["pruning_audit"]["selected_unit_ids"], [1, 3])
            self.assertEqual(cog["pruning_audit"]["num_plot_or_local_facets"], 1)

            reloaded = load_cartridge_bundle(d27)
            self.assertEqual(reloaded.version, "2.7")
            self.assertIsInstance(reloaded.slot2_cognition_bank, BookActivatorSlot2Bank)
            self.assertEqual(reloaded.slot2_cognition_bank.alpha_by_layer, {18: 0.14, 20: 0.16, 22: 0.16})

            # B. Upstream invoker format compatibility
            d_up = os.path.join(tmp, "card_upstream")
            os.makedirs(os.path.join(d_up, "cognition"), exist_ok=True)
            ba_up = _make_ba_bank(d_model=32, format_id=UPSTREAM_BOOK_ACTIVATOR_FORMAT_ID)
            ba_up.save_safetensors(
                os.path.join(d_up, "cognition", "slot2_book_activator.safetensors"),
                format_id=UPSTREAM_BOOK_ACTIVATOR_FORMAT_ID,
            )
            with open(os.path.join(d_up, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "2.7",
                        "name": "UpstreamBA",
                        "base_model": "Qwen/Qwen3-8B",
                        "cognition": {
                            "format": UPSTREAM_BOOK_ACTIVATOR_FORMAT_ID,
                            "weights_path": "cognition/slot2_book_activator.safetensors",
                            "layers": [18, 20, 22],
                        },
                    },
                    f,
                )
            re_up = load_cartridge_bundle(d_up)
            self.assertIsInstance(re_up.slot2_cognition_bank, BookActivatorSlot2Bank)
            self.assertEqual(re_up.slot2_cognition_bank.format_id, UPSTREAM_BOOK_ACTIVATOR_FORMAT_ID)

            # C. Legacy v2.6 roundtrip remains untouched
            d26 = os.path.join(tmp, "card_v26")
            leg = _make_legacy_s2_bank(d_model=32)
            cfg26 = CartridgeRuntimeConfig(
                name="LegacyV26",
                version="2.6",
                base_model="Qwen/Qwen3-8B",
                slot2_cognition_bank=leg,
            )
            m26, _ = write_cartridge_bundle_files(d26, cfg26, verify_reload=True)
            self.assertEqual(m26["version"], "2.6")
            self.assertEqual(m26["cognition"]["type"], "slot2_multitopic_cognition")
            self.assertEqual(m26["cognition"]["weights_path"], "cognition/slot2_cognition.safetensors")
            re26 = load_cartridge_bundle(d26)
            self.assertIsInstance(re26.slot2_cognition_bank, Slot2CognitionBank)

    def test_03_torch_backend_book_activator_laws(self) -> None:
        d_model = 32
        sig_dir = np.zeros((d_model,), dtype=np.float32)
        sig_dir[0] = 1.0
        # Non-orthogonal BookActivator & ValueForest steer directions to verify runtime 1D ortho < 1e-6
        s2_steer = _unit_np(np.array([0.8, 0.6] + [0.0] * (d_model - 2), dtype=np.float32))
        s3_steer = _unit_np(np.array([0.9, 0.4358899] + [0.0] * (d_model - 2), dtype=np.float32))

        ba = _make_ba_bank(
            d_model=d_model,
            layers=(18, 20, 22),
            tau_chat=0.2,
            sat_chat=1.0,
            signal_dir_by_layer={l: sig_dir for l in (18, 20, 22)},
            u_steer_dir_by_layer={l: s2_steer for l in (18, 20, 22)},
        )
        s3 = _make_s3_bank(
            d_model=d_model,
            probe_layers=(20,),
            steer_layers=(20, 22, 24),
            steer_dir=s3_steer,
        )
        s2_c, s3_c, cc = apply_cohab_mode_to_banks(ba, s3, cohab_mode="mode_a")

        model = _TinyTorchModel(num_layers=25, d_model=d_model)
        tok = _DummyTokenizer()
        backend = TorchBackend(precision="bf16")

        # --- Case 1: Active turn with BookActivator only ---
        cfg_on = CartridgeRuntimeConfig(
            name="TestOn",
            version="2.7",
            slot2_cognition_bank=s2_c,
            cohab_contract={"cohab_mode": "mode_a", "parallel_clean_readout": True, "dynamic_ortho_mode": "active_delta"},
        )
        # Sequence length 12: sinks [0,2), user [2,8), splice [8,10), post-splice [10,12) with Token-0 at 11
        iso = TurnProbeIsolationSpec(
            expected_prefill_tokens=12,
            user_probe_span=(2, 8),
            splice_span=(8, 10),
        )
        backend.attach_cartridge(model, cfg_on, tok, turn_probe_isolation=iso)
        self.assertIsInstance(backend._active_state.slot2_hook, BookActivatorSlot2Hook)
        inp = torch.full((1, 12), 50, dtype=torch.long)
        h_active = torch.zeros((1, 12, d_model), dtype=torch.float32)
        h_active[:, 2:8, 0] = 3.0  # strong user-span BookActivator trigger
        h_active[:, 8:, 1] = 2.0
        outs = model(inp, hidden_override=h_active)

        # sinks [0,2), user [2,8), and spliced_span [8,10) MUST all stay exact 0.0 delta!
        for l_i in (18, 20, 22):
            diff_pre = (outs[l_i][0, :10] - h_active[0, :10]).abs().max().item()
            self.assertEqual(diff_pre, 0.0, f"L{l_i} modified pre-user/spliced tokens!")
            # Token-0 (pos 11) must be modified
            diff_t0 = (outs[l_i][0, 11] - h_active[0, 11]).abs().max().item()
            self.assertGreater(diff_t0, 0.0, f"L{l_i} failed to steer Token-0!")

        # --- Case 2: Dormant turn (story_tech, below tau_chat) -> exact 0.0 delta ---
        backend.reset_turn(isolation=iso, token_ids=inp[0].tolist())
        h_dorm = torch.zeros((1, 12, d_model), dtype=torch.float32)
        h_dorm[:, :, 5] = 0.01  # below tau_chat
        outs_dorm = model(inp, hidden_override=h_dorm)
        for l_i in (18, 20, 22):
            diff = (outs_dorm[l_i] - h_dorm).abs().max().item()
            self.assertEqual(diff, 0.0, f"L{l_i} fired on dormant story_tech turn!")

        # --- Case 3: Raw mode (isolation=None / WMT21) -> exact 0.0 delta ---
        backend.reset_turn(isolation=None, token_ids=inp[0].tolist())
        outs_raw = model(inp, hidden_override=h_dorm)
        for l_i in (18, 20, 22):
            diff_r = (outs_raw[l_i] - h_dorm).abs().max().item()
            self.assertEqual(diff_r, 0.0, f"L{l_i} fired in raw mode (isolation=None)!")
        backend.remove_hooks(model)

        # --- Case 4: 2-way cohab (BookActivator + ValueForest) on shared L20/22 ---
        cfg_2way = CartridgeRuntimeConfig(
            name="Test2Way",
            version="2.7",
            slot2_cognition_bank=s2_c,
            slot3_attitude_bank=s3_c,
            cohab_contract=cc,
        )
        backend.attach_cartridge(model, cfg_2way, tok, turn_probe_isolation=iso)
        self.assertIsInstance(backend._active_state.slot2_hook, BookActivatorSlot2Hook)
        outs_2w = model(inp, hidden_override=h_active)
        tel_2w = backend.get_last_cohab_telemetry()
        for l_i in (18, 20, 22):
            diff_spliced = (outs_2w[l_i][0, 8:10] - h_active[0, 8:10]).abs().max().item()
            self.assertEqual(diff_spliced, 0.0, f"2-way L{l_i} leaked into splice_span!")
            if l_i in (20, 22):
                h_in_l = outs_2w[l_i - 1][0, 11]
                h_nrm = h_in_l.norm().item() + 1e-6
                d_nrm = (outs_2w[l_i][0, 11] - h_in_l).norm().item()
                self.assertLessEqual(d_nrm / h_nrm, 0.28 + 1e-4, f"2-way L{l_i} exceeded early joint cap!")
                self.assertLessEqual(
                    tel_2w["joint_delta"]["per_layer"][str(l_i)]["max_effective_ratio"],
                    0.28 + 1e-4,
                )
        self.assertTrue(tel_2w["enabled"])
        self.assertEqual(tel_2w["shared_layers"], [20, 22])
        self.assertEqual(tel_2w["dynamic_ortho_mode"], "active_delta")
        self.assertTrue(tel_2w["parallel_clean_readout"])
        backend.remove_hooks(model)

    def test_04_mlx_backend_book_activator(self) -> None:
        try:
            import mlx.core as mx
            import mlx.nn as mnn
        except Exception as exc:
            self.skipTest(f"MLX unavailable in sandbox: {exc}")

        d_model = 32
        sig_dir = np.zeros((d_model,), dtype=np.float32)
        sig_dir[0] = 1.0
        s2_steer = _unit_np(np.array([0.8, 0.6] + [0.0] * (d_model - 2), dtype=np.float32))

        ba = _make_ba_bank(
            d_model=d_model,
            layers=(18, 20, 22),
            tau_chat=0.2,
            sat_chat=1.0,
            signal_dir_by_layer={l: sig_dir for l in (18, 20, 22)},
            u_steer_dir_by_layer={l: s2_steer for l in (18, 20, 22)},
        )

        class _TinyMLXLayer(mnn.Module):
            def __call__(self, x):
                return x

        class _TinyMLXModel(mnn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = mnn.Embedding(512, d_model)
                self.layers = [_TinyMLXLayer() for _ in range(25)]
                self.args = type("Args", (), {"hidden_size": d_model, "num_hidden_layers": 25})()

            def __call__(self, input_ids, h_init):
                _ = self.embed_tokens(input_ids)
                h = h_init
                outs = {}
                for i, lyr in enumerate(self.layers):
                    h = lyr(h)
                    outs[i] = h
                return outs

        m = _TinyMLXModel()
        tok = _DummyTokenizer()
        backend = MLXBackend(precision="bf16")
        cfg = CartridgeRuntimeConfig(
            name="MLXTest",
            version="2.7",
            slot2_cognition_bank=ba,
            cohab_contract={"cohab_mode": "mode_a", "parallel_clean_readout": True, "dynamic_ortho_mode": "active_delta"},
        )
        iso = TurnProbeIsolationSpec(
            expected_prefill_tokens=12,
            user_probe_span=(2, 8),
            splice_span=(8, 10),
        )
        try:
            backend.attach_cartridge(m, cfg, tok, turn_probe_isolation=iso)
            self.assertIsInstance(backend._active_state.slot2_hook, BookActivatorSlot2Hook)
            inp = mx.array([[50] * 12], dtype=mx.int32)
            h_np = np.zeros((1, 12, d_model), dtype=np.float32)
            h_np[:, 2:8, 0] = 3.0
            h_np[:, 8:, 1] = 2.0
            h_mx = mx.array(h_np, dtype=mx.float32)
            outs = m(inp, h_mx)
            mx.eval(outs[18], outs[20], outs[22])
            for l_i in (18, 20, 22):
                out_np = np.asarray(outs[l_i])
                self.assertEqual(float(np.max(np.abs(out_np[0, :10] - h_np[0, :10]))), 0.0)
                self.assertGreater(float(np.max(np.abs(out_np[0, 11] - h_np[0, 11]))), 0.0)

            tel = backend.get_last_cohab_telemetry()
            self.assertTrue(tel["enabled"])
            self.assertTrue(tel["slot2"]["enabled"])

            # Dormant turn
            backend.reset_turn(isolation=iso, token_ids=[50] * 12)
            h_d_np = np.zeros((1, 12, d_model), dtype=np.float32)
            h_d_np[:, :, 5] = 0.01
            outs_d = m(inp, mx.array(h_d_np, dtype=mx.float32))
            mx.eval(outs_d[18], outs_d[20], outs_d[22])
            for l_i in (18, 20, 22):
                self.assertEqual(float(np.max(np.abs(np.asarray(outs_d[l_i]) - h_d_np))), 0.0)
        finally:
            backend.remove_hooks(m)

    def test_05_forge_book_activator_and_base_card_swap(self) -> None:
        # Arg parser checks
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--book", "dummy.txt",
                "--output_dir", "/tmp/out",
                "--slot2_source", "book_activator",
                "--book_activator_k", "16",
                "--book_activator_cog_keep_ratio", "0.6",
                "--book_activator_window_tokens", "512",
                "--book_activator_min_left_tokens", "128",
                "--book_activator_alpha_by_layer", "18:0.14,20:0.16,22:0.16",
            ]
        )
        self.assertEqual(args.slot2_source, "book_activator")
        self.assertEqual(args.book_activator_k, 16)
        self.assertAlmostEqual(args.book_activator_cog_keep_ratio, 0.6)
        self.assertEqual(args.book_activator_window_tokens, 512)
        self.assertEqual(args.book_activator_min_left_tokens, 128)
        self.assertEqual(args.book_activator_alpha_by_layer, "18:0.14,20:0.16,22:0.16")

        book_text = (
            "第一章 初入山谷\n"
            "他独自沿着青石小径往北走去，林间风声冷冽，远处钟声低沉回荡。凡事若只看眼前得失，便难免落入躁急。\n"
            "夜雨敲打着破旧木窗，他在灯下反复思量旧友的来信，觉得世人大多把虚名当作安身之所。\n\n"
            "第二章 渡口长谈\n"
            "渡船靠岸时雾气未散，船夫说起当年洪水冲毁石桥的事，神色平静。命运从不会因为哀怨而改变走向。\n"
            "他收起行囊站在桥头，明白真正值得守住的并非赞誉，而是临危不乱时的那一份清醒。\n\n"
            "第三章 北境来客\n"
            "驿站里炉火微弱，来客谈及朝堂争斗与流言蜚语，言语之间满是算计。他只是静静倒了一碗热茶。\n"
            "若连自己的判断都要交由旁人裁定，那么无论走到何处，都不过是在替别人活这一遭。\n"
        )
        cfg_yaml = os.path.join(REPO_ROOT, "pipeline", "config.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            book_path = os.path.join(tmp, "synth_book.txt")
            with open(book_path, "w", encoding="utf-8") as f:
                f.write(book_text)

            out_dir = os.path.join(tmp, "forged_v27")
            mock_be = _MockForgeBackend(d_model=32)
            res = forge_cartridge(
                book=book_path,
                name="SynthBookV27",
                output_dir=out_dir,
                slots="cognition",
                language="zh",
                backend=mock_be,
                model_path="Qwen/Qwen3-8B",
                precision="bf16",
                slot2_source="book_activator",
                book_activator_k=6,
                book_activator_cog_keep_ratio=0.6,
                book_activator_window_tokens=256,
                book_activator_min_left_tokens=64,
                book_activator_alpha_by_layer="18:0.14,20:0.16,22:0.16",
                config_path=cfg_yaml,
                work_dir=os.path.join(tmp, "work"),
                skip_gate=True,
            )
            self.assertEqual(res["status"], "forged")
            self.assertEqual(res["manifest_version"], "2.7")
            self.assertTrue(res["slot2_compiled"])
            self.assertTrue(
                os.path.isfile(os.path.join(tmp, "work", "slot2_book_activator_report.json"))
            )
            loaded = load_cartridge_bundle(out_dir)
            self.assertEqual(loaded.version, "2.7")
            self.assertIsInstance(loaded.slot2_cognition_bank, BookActivatorSlot2Bank)
            self.assertEqual(loaded.slot2_cognition_bank.layers, (18, 20, 22))
            self.assertEqual(loaded.slot2_cognition_bank.alpha_by_layer, {18: 0.14, 20: 0.16, 22: 0.16})

            # Now test --base_card incremental Slot 2 swap onto a v2.6 Slot 3 card
            base_v26_dir = os.path.join(tmp, "base_v26")
            base_s3 = _make_s3_bank(d_model=32, probe_layers=(20,), steer_layers=(20, 22, 24))
            base_cfg = CartridgeRuntimeConfig(
                name="BaseV26S3",
                version="2.6",
                base_model="Qwen/Qwen3-8B",
                slot3_attitude_bank=base_s3,
            )
            write_cartridge_bundle_files(base_v26_dir, base_cfg, verify_reload=True)

            swapped_dir = os.path.join(tmp, "swapped_v27")
            res2 = forge_cartridge(
                book=book_path,
                name="SwappedV27",
                output_dir=swapped_dir,
                slots="cognition",
                language="zh",
                backend=mock_be,
                model_path="Qwen/Qwen3-8B",
                precision="bf16",
                slot2_source="book_activator",
                book_activator_k=6,
                book_activator_cog_keep_ratio=0.6,
                book_activator_window_tokens=256,
                book_activator_min_left_tokens=64,
                base_card=base_v26_dir,
                config_path=cfg_yaml,
                work_dir=os.path.join(tmp, "work_swap"),
                skip_gate=True,
            )
            self.assertEqual(res2["manifest_version"], "2.7")
            self.assertEqual(res2["cohab_contract"]["shared_layers"], [20, 22])
            self.assertEqual(res2["cohab_contract"]["ortho_strategy"], "dynamic_active_delta")
            re_swap = load_cartridge_bundle(swapped_dir)
            self.assertIsInstance(re_swap.slot2_cognition_bank, BookActivatorSlot2Bank)
            self.assertIsNotNone(re_swap.slot3_attitude_bank)
            self.assertEqual(re_swap.slot2_cognition_bank.alpha_by_layer, {18: 0.14, 20: 0.16, 22: 0.16})

    def test_06_player_v27_config_and_smoke(self) -> None:
        cfg_yaml = os.path.join(REPO_ROOT, "pipeline", "config.yaml")
        with open(cfg_yaml, "r", encoding="utf-8") as f:
            y = yaml.safe_load(f)
        self.assertEqual(y["forge"]["slot2_cognition"]["default_source"], "book_ledger")
        self.assertEqual(y["forge"]["slot2_cognition"]["layers_book_activator"], [18, 20, 22])

        model = _TinyTorchModel(num_layers=25, d_model=32)
        tok = _DummyTokenizer()
        backend = TorchBackend(precision="bf16")
        player = CartridgePlayer(
            model=model,
            tokenizer=tok,
            backend=backend,
            config_path=cfg_yaml,
            auto_chassis_gearbox=False,
            quiet=True,
        )
        cohab_tel = player.get_last_cohab_telemetry()
        self.assertFalse(cohab_tel["enabled"])
        self.assertIsNone(player._build_effective_cartridge("hello"))


if __name__ == "__main__":
    unittest.main()
