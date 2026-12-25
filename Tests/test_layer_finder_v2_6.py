"""
Formal Unit & Integration Test Suite for Cartridge v2.6 Task 044:
Cross-Model Auto Golden Layer Finder (`#032` V3), Runtime Guardrails, `#053` WTM-sum
Cross-Tree Normalization, `#043` Compiler Regression Guards, Forge Integration &
Manifest v2.6 Registration.

Coverage:
  1. Cross-architecture `list_all_layer_types` + `resolve_candidate_layers`:
     Qwen3 36L full, Qwen3.5 36L 3:1 `linear_attention` hard rejection (automatic &
     explicit override), Gemma 4 42L 5:1 `sliding_attention`/`full_attention`, sparse
     hybrid fallback.
  2. Generation-free V3 scoring (`score_layers_generation_free`):
     Exact centroid-scale downstream margin (`sqrt(weighted_intra_cos) - inter_centroid_cos`),
     `0.70/0.30` weights, zero-leakage invariance under scrambled `eval_group_hints`,
     `safety_pass` failure -> `combined_score == -1.0`, `measure_30proto_union_margin`,
     `spearman_rank_correlation` ties, disk cache roundtrip (`save_layer_finder_cache`/
     `load_layer_finder_cache`), and CLI `--dry-run-smoke --export-slice`.
  3. Cross-architecture runtime guardrails:
     `outlier_multiplier = 5.0` filtering a `180.3x` norm spike at `pos=2` across
     NumPy/Torch/MLX-shim (`< 1e-5` parity); Gemma 4 (`<|turn>`, `<turn|>`, `<|thought|>`,
     `<|channel|>`, `<channel|>`), Gemma 2/3, Llama 3, ChatML `resolve_chat_role_token_ids`
     (including SentencePiece boundary concatenation probe) +
     `compute_latest_user_probe_isolation`; `format_messages_for_tokenizer` system-to-first-user
     folding fallback.
  4. `#053` `cross_tree_mode` & `early_max_delta_ratio`:
     `winner_take_most` (`WTM-sum`, default) vs `winner_take_most_peak` (`WTM-peak`, opt-in)
     vs `unweighted` tri-backend parity, `.safetensors`/`_config.json` roundtrip, legacy
     config missing `cross_tree_mode` defaulting strictly to `"winner_take_most"`, and
     `early_max_delta_ratio=0.32` cap schedule.
  5. `#043` compiler root-cause regression guards + Forge / Manifest v2.6 roundtrip:
     Full-D Woodbury-Fisher deadzone calibration (`sieved_neutral` &
     `SCENE_SHELL_CALIBRATION_PAIRS` strictly excluded from hard `max_off`,
     `deadzone_extra_margin >= 0.08` floor), `shell_mode="c2a"` vs `"c1_c2a"`, exact
     reply-only `prompt_len` slicing on >80-char scenes (`persona_lead != base_lead`),
     `LeadAntiCapitulationSpec` margin clamping & Token-0 firing on all 3 steer layers,
     `export_slot3_zero_sae_slice`, `config.yaml` defaults, Phase 4b cohabitation with
     auto-discovered layers, and end-to-end `forge_cartridge` + `load_cartridge_bundle`
     v2.6 manifest roundtrip (`slot3_auto_layers=True` and explicit override).
"""

from __future__ import annotations

import copy
import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipeline.forge import (  # noqa: E402
    _resolve_slot3_auto_layers_flag,
    build_arg_parser as build_forge_arg_parser,
    forge_cartridge,
)
from pipeline.libs.config_loader import load_pipeline_config  # noqa: E402
from pipeline.miners.attitude import layer_finder as lf_mod  # noqa: E402
from pipeline.miners.attitude.layer_finder import (  # noqa: E402
    CandidateLayerPlan,
    GoldenLayerDiscoveryResult,
    LayerFinderCaptureBundle,
    build_dry_run_smoke_environment,
    discover_golden_layers,
    fit_woodbury_fisher_direction,
    load_layer_finder_cache,
    measure_30proto_union_margin,
    resolve_candidate_layers,
    save_layer_finder_cache,
    score_layers_generation_free,
    spearman_rank_correlation,
)
from pipeline.miners.attitude.schema import (  # noqa: E402
    AttitudeSceneReplyPack,
    SceneReplyPair,
)
from pipeline.miners.attitude.value_forest_compiler import (  # noqa: E402
    DEADZONE_EXTRA_MARGIN_FLOOR,
    LEGAL_SHELL_MODES,
    SCENE_SHELL_CALIBRATION_PAIRS,
    ValueForestAttitudeAssembler,
    _capture_chat_scene_and_reply_activations,
    export_slot3_zero_sae_slice,
    fit_forest_lead_anti_capitulation_spec,
)
from pipeline.runtime.backend_abc import (  # noqa: E402
    CartridgeBackend,
    list_all_layer_types,
)
from pipeline.runtime.bundle_io import (  # noqa: E402
    load_cartridge_bundle,
)
from pipeline.runtime.chat_window import (  # noqa: E402
    format_messages_for_tokenizer,
    get_special_token_ids,
    resolve_chat_role_token_ids,
)
from pipeline.runtime.cohab_decoupling import (  # noqa: E402
    apply_cohab_mode_to_banks,
    project_out_active_delta_1d,
)
from pipeline.runtime.gearbox import (  # noqa: E402
    TurnProbeIsolationSpec,
    compute_latest_user_probe_isolation,
)
from pipeline.runtime.slices import LayerActivationItem  # noqa: E402
from pipeline.runtime.slot2_cognition import (  # noqa: E402
    Slot2CognitionBank,
    Slot2LayerBank,
    Slot2LayerClusterParam,
)
from pipeline.runtime.slot3_attitude import (  # noqa: E402
    LEGAL_CROSS_TREE_MODES,
    LeadAntiCapitulationSpec,
    MultiLayerValueTreeBank,
    MultiLayerValueTreeCluster,
    MultiLayerValueTreeHook,
    ResidualSteerSlice,
    ValueForestHook,
    ValueForestNodeSpec,
    ValueForestTopology,
    _apply_norm_outlier_mask_mx,
    _apply_norm_outlier_mask_np,
    _apply_norm_outlier_mask_torch,
    arbitrate_value_forest_gates,
    export_cartridge_v2_6_attitude_coexistence_spec,
    validate_attitude_v2_6_contract,
)


# ---------------------------------------------------------------------------
# Lightweight Deterministic MLX Shim (exact API parity for tri-backend tests)
# ---------------------------------------------------------------------------


class _FakeMlxArray:
    """Minimal pure-NumPy stand-in exercising MLX code paths deterministically."""

    def __init__(self, data: np.ndarray, shim: "_FakeMlxModule") -> None:
        self._arr = np.asarray(data)
        self._mx_shim = shim

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(int(x) for x in self._arr.shape)

    @property
    def dtype(self) -> Any:
        return self._arr.dtype

    def astype(self, dtype: Any) -> "_FakeMlxArray":
        return _FakeMlxArray(self._arr.astype(dtype), self._mx_shim)

    def to_numpy(self) -> np.ndarray:
        return np.asarray(self._arr, dtype=np.float32)

    def item(self) -> float:
        return float(self._arr.item())

    def __getitem__(self, key: Any) -> "_FakeMlxArray":
        if isinstance(key, _FakeMlxArray):
            key = key._arr
        return _FakeMlxArray(self._arr[key], self._mx_shim)

    def _raw(self, other: Any) -> Any:
        return other._arr if isinstance(other, _FakeMlxArray) else other

    def __add__(self, other: Any) -> "_FakeMlxArray":
        return _FakeMlxArray(self._arr + self._raw(other), self._mx_shim)

    def __radd__(self, other: Any) -> "_FakeMlxArray":
        return _FakeMlxArray(self._raw(other) + self._arr, self._mx_shim)

    def __sub__(self, other: Any) -> "_FakeMlxArray":
        return _FakeMlxArray(self._arr - self._raw(other), self._mx_shim)

    def __rsub__(self, other: Any) -> "_FakeMlxArray":
        return _FakeMlxArray(self._raw(other) - self._arr, self._mx_shim)

    def __mul__(self, other: Any) -> "_FakeMlxArray":
        return _FakeMlxArray(self._arr * self._raw(other), self._mx_shim)

    def __rmul__(self, other: Any) -> "_FakeMlxArray":
        return _FakeMlxArray(self._raw(other) * self._arr, self._mx_shim)

    def __truediv__(self, other: Any) -> "_FakeMlxArray":
        return _FakeMlxArray(self._arr / self._raw(other), self._mx_shim)

    def __neg__(self) -> "_FakeMlxArray":
        return _FakeMlxArray(-self._arr, self._mx_shim)

    def __gt__(self, other: Any) -> "_FakeMlxArray":
        return _FakeMlxArray(self._arr > self._raw(other), self._mx_shim)

    def __ge__(self, other: Any) -> "_FakeMlxArray":
        return _FakeMlxArray(self._arr >= self._raw(other), self._mx_shim)

    def __le__(self, other: Any) -> "_FakeMlxArray":
        return _FakeMlxArray(self._arr <= self._raw(other), self._mx_shim)

    def __eq__(self, other: Any) -> Any:
        return _FakeMlxArray(self._arr == self._raw(other), self._mx_shim)


class _FakeMlxModule:
    float32 = np.float32
    int32 = np.int32

    def _u(self, x: Any) -> np.ndarray:
        return x._arr if isinstance(x, _FakeMlxArray) else np.asarray(x)

    def array(self, x: Any, dtype: Any = None) -> _FakeMlxArray:
        arr = np.asarray(self._u(x), dtype=dtype) if dtype is not None else np.asarray(self._u(x))
        return _FakeMlxArray(arr, self)

    def zeros_like(self, x: Any) -> _FakeMlxArray:
        return _FakeMlxArray(np.zeros_like(self._u(x)), self)

    def arange(self, n: int, dtype: Any = np.int32) -> _FakeMlxArray:
        return _FakeMlxArray(np.arange(n, dtype=dtype), self)

    def stack(self, seq: Sequence[Any], axis: int = 0) -> _FakeMlxArray:
        return _FakeMlxArray(np.stack([self._u(s) for s in seq], axis=axis), self)

    def where(self, cond: Any, a: Any, b: Any) -> _FakeMlxArray:
        return _FakeMlxArray(np.where(self._u(cond), self._u(a), self._u(b)), self)

    def clip(self, x: Any, lo: Any, hi: Any) -> _FakeMlxArray:
        return _FakeMlxArray(np.clip(self._u(x), lo, hi), self)

    def maximum(self, a: Any, b: Any) -> _FakeMlxArray:
        return _FakeMlxArray(np.maximum(self._u(a), self._u(b)), self)

    def minimum(self, a: Any, b: Any) -> _FakeMlxArray:
        return _FakeMlxArray(np.minimum(self._u(a), self._u(b)), self)

    def max(self, x: Any, axis: Any = None, keepdims: bool = False) -> _FakeMlxArray:
        return _FakeMlxArray(np.max(self._u(x), axis=axis, keepdims=keepdims), self)

    def sum(self, x: Any, axis: Any = None, keepdims: bool = False) -> _FakeMlxArray:
        return _FakeMlxArray(np.sum(self._u(x), axis=axis, keepdims=keepdims), self)

    def sqrt(self, x: Any) -> _FakeMlxArray:
        return _FakeMlxArray(np.sqrt(self._u(x)), self)

    def exp(self, x: Any) -> _FakeMlxArray:
        return _FakeMlxArray(np.exp(self._u(x)), self)

    def sort(self, x: Any, axis: int = -1) -> _FakeMlxArray:
        return _FakeMlxArray(np.sort(self._u(x), axis=axis), self)

    def argmax(self, x: Any, axis: int = -1, keepdims: bool = False) -> _FakeMlxArray:
        res = np.argmax(self._u(x), axis=axis)
        if keepdims:
            res = np.expand_dims(res, axis=axis)
        return _FakeMlxArray(res.astype(np.int32), self)

    def take(self, x: Any, indices: Any, axis: int = -1) -> _FakeMlxArray:
        return _FakeMlxArray(np.take(self._u(x), self._u(indices), axis=axis), self)

    def matmul(self, a: Any, b: Any) -> _FakeMlxArray:
        return _FakeMlxArray(np.matmul(self._u(a), self._u(b)), self)

    def transpose(self, x: Any) -> _FakeMlxArray:
        return _FakeMlxArray(np.transpose(self._u(x)), self)

    def eval(self, *args: Any) -> None:
        return None


# ---------------------------------------------------------------------------
# Helpers for Synthetic Architectures & Toy ValueForest Banks
# ---------------------------------------------------------------------------


class _DummyLayerBlock:
    def __init__(self, *, layer_type: str = "full_attention", is_linear: bool = False, is_sliding: bool = False) -> None:
        self.layer_type = layer_type
        self.is_linear = is_linear
        self.is_sliding = is_sliding


class _DummyArchModel:
    def __init__(
        self,
        *,
        name_or_path: str,
        layer_types: Sequence[str],
        config_extra: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.name_or_path = name_or_path
        self.layers = [
            _DummyLayerBlock(
                layer_type=lt,
                is_linear=(lt == "linear_attention"),
                is_sliding=(lt == "sliding_attention"),
            )
            for lt in layer_types
        ]
        self.config: Dict[str, Any] = {
            "num_hidden_layers": len(layer_types),
            "layer_types": list(layer_types),
        }
        if config_extra:
            self.config.update(config_extra)


def _make_three_tree_bank(
    *,
    d_model: int = 16,
    probe_layers: Sequence[int] = (16,),
    steer_layers: Sequence[int] = (16, 18, 20),
    cross_tree_mode: str = "winner_take_most",
    max_active_trees: int = 2,
    outlier_multiplier: float = 5.0,
    early_max_delta_ratio: Optional[float] = 0.32,
    probe_space: str = "full_d",
    with_lead_anti: bool = True,
    metadata: Optional[Dict[str, Any]] = None,
) -> MultiLayerValueTreeBank:
    p_layers = tuple(int(l) for l in probe_layers)
    s_layers = tuple(int(l) for l in steer_layers)
    eye = np.eye(d_model, dtype=np.float32)

    nodes = [
        ValueForestNodeSpec(node_id="t0_root", cluster_id=0, tree_id=0, parent_cluster_id=None, depth=0),
        ValueForestNodeSpec(node_id="t1_root", cluster_id=1, tree_id=1, parent_cluster_id=None, depth=0),
        ValueForestNodeSpec(node_id="t2_root", cluster_id=2, tree_id=2, parent_cluster_id=None, depth=0),
    ]
    topology = ValueForestTopology(nodes=nodes, root_cluster_ids=[0, 1, 2])

    clusters: List[MultiLayerValueTreeCluster] = []
    for cid in range(3):
        protos_by_l = {l: eye[cid : cid + 1].copy() for l in p_layers}
        res_by_l = {
            l: ResidualSteerSlice(
                layer=l,
                V_steer=eye[6 + cid : 7 + cid].copy(),
                target_shifts=np.array([2.5], dtype=np.float32),
                neutral_mean_dst=np.zeros((d_model,), dtype=np.float32),
                alpha_res=1.0,
                max_delta_ratio=0.20,
            )
            for l in s_layers
        }
        clusters.append(
            MultiLayerValueTreeCluster(
                cluster_id=cid,
                name=f"t{cid}_root",
                prototypes_by_layer=protos_by_l,
                deadzones_src=np.array([0.20], dtype=np.float32),
                scales_src=np.array([0.30], dtype=np.float32),
                reaction_centroid_dst=eye[6 + cid].copy(),
                residual_slices_by_layer=res_by_l,
            )
        )

    lead_spec: Optional[LeadAntiCapitulationSpec] = None
    if with_lead_anti:
        lead_spec = LeadAntiCapitulationSpec(
            layers=s_layers,
            V_anti_by_layer={l: eye[12:13].copy() for l in s_layers},
            mu_pos_lead_by_layer={l: np.zeros((d_model,), dtype=np.float32) for l in s_layers},
            margin_by_layer={l: np.array([0.10], dtype=np.float32) for l in s_layers},
            gamma_lead=1.35,
            lead_window_tokens=16,
            lead_decay_tokens=8,
            include_prefill_last_token=True,
            max_delta_ratio_by_layer={l: 0.28 for l in s_layers},
        )

    u_map = (
        {l: np.zeros((0, 0), dtype=np.float32) for l in p_layers}
        if probe_space == "full_d"
        else {l: eye.copy() for l in p_layers}
    )

    return MultiLayerValueTreeBank(
        persona_id="test_persona_044",
        probe_layers=p_layers,
        steer_layers=s_layers,
        d_model=d_model,
        clusters=clusters,
        bg_mean_probe_by_layer={l: np.zeros((d_model,), dtype=np.float32) for l in p_layers},
        U_bank_probe_by_layer=u_map,
        deadzones_bank_src=np.array([0.20, 0.20, 0.20], dtype=np.float32),
        scales_bank_src=np.array([0.30, 0.30, 0.30], dtype=np.float32),
        proto_cluster_map=np.array([0, 1, 2], dtype=np.int32),
        alpha_res_by_layer={l: 1.0 for l in s_layers},
        max_delta_ratio_by_layer={l: 0.20 for l in s_layers},
        cross_tree_mode=cross_tree_mode,
        max_active_trees=max_active_trees,
        outlier_multiplier=outlier_multiplier,
        early_max_delta_ratio=early_max_delta_ratio,
        probe_space=probe_space,
        gate_activation="tanh" if probe_space == "full_d" else "linear",
        forest_topology=topology,
        lead_anti_spec=lead_spec,
        metadata=dict(metadata or {"shell_mode": "c2a"}),
    )


# ---------------------------------------------------------------------------
# 1. Cross-Architecture Layer Type Detection & Candidate Resolver
# ---------------------------------------------------------------------------


class TestCrossArchitectureCandidateResolver(unittest.TestCase):
    def test_qwen3_36L_full_attention_window_and_subsampling(self) -> None:
        model = _DummyArchModel(
            name_or_path="Qwen/Qwen3-8B",
            layer_types=["full_attention"] * 36,
        )
        ltypes = list_all_layer_types(model)
        self.assertEqual(len(ltypes), 36)
        self.assertTrue(all(v == "full_attention" for v in ltypes.values()))

        plan = resolve_candidate_layers(
            None,
            model,
            min_depth_frac=0.35,
            max_depth_frac=0.75,
            attention_policy="full_attention_only",
            max_candidate_layers=12,
        )
        self.assertEqual(plan.num_layers, 36)
        self.assertEqual(plan.excluded_linear_layers, ())
        self.assertFalse(plan.fallback_used)
        # In-window layers: (idx+1)/36 in [0.35, 0.75] => idx in [12..26] (15 layers -> subsampled to 12)
        self.assertEqual(plan.in_window_legal_layers[0], 12)
        self.assertEqual(plan.in_window_legal_layers[-1], 26)
        self.assertEqual(len(plan.selected_layers), 12)
        # Endpoint preservation
        self.assertEqual(plan.selected_layers[0], 12)
        self.assertEqual(plan.selected_layers[-1], 26)

    def test_qwen35_36L_3_to_1_linear_attention_hard_rejection(self) -> None:
        # Qwen3.5 3:1 hybrid pattern: every 4th layer (3, 7, 11, ..., 35) is full_attention; rest linear_attention
        qwen35_types = [
            "full_attention" if ((i + 1) % 4 == 0) else "linear_attention"
            for i in range(36)
        ]
        model = _DummyArchModel(
            name_or_path="Qwen/Qwen3.5-9B",
            layer_types=qwen35_types,
            config_extra={"full_attention_interval": 4},
        )
        ltypes = list_all_layer_types(model)
        self.assertEqual(sum(1 for v in ltypes.values() if v == "linear_attention"), 27)
        self.assertEqual(sum(1 for v in ltypes.values() if v == "full_attention"), 9)

        # Automatic selection excludes all 27 linear_attention layers
        plan = resolve_candidate_layers(
            None, model, attention_policy="full_attention_only", max_candidate_layers=12
        )
        self.assertEqual(len(plan.excluded_linear_layers), 27)
        self.assertEqual(plan.selected_layers, (15, 19, 23))
        for l_idx in plan.selected_layers:
            self.assertEqual(ltypes[l_idx], "full_attention")

        # Even under non_linear policy, linear_attention layers are strictly excluded
        plan_nl = resolve_candidate_layers(
            None, model, attention_policy="non_linear", max_candidate_layers=12
        )
        self.assertEqual(plan_nl.selected_layers, (15, 19, 23))

        # Explicit override passing a linear_attention layer MUST raise ValueError
        with self.assertRaises(ValueError):
            resolve_candidate_layers(
                None, model, explicit_layers=[15, 18, 23], attention_policy="non_linear"
            )

        # ValueForestAttitudeAssembler explicit override on linear_attention layer MUST also raise ValueError
        env = build_dry_run_smoke_environment(num_layers=36, d_model=32, golden_layer=19)
        env["model"].layers = model.layers
        env["model"].config = model.config
        assembler = ValueForestAttitudeAssembler(
            probe_layers=(15,),
            steer_layers=(15, 18, 23),  # L18 is linear_attention!
            auto_layers=False,
        )
        with self.assertRaises(ValueError):
            assembler.compile_attitude_slot(
                recipes=(),
                backend=env["backend"],
                model=env["model"],
                tokenizer=env["tokenizer"],
                persona_id="qwen35_guard",
                attitude_pack=env["pack"],
                model_repo="Qwen/Qwen3.5-9B",
                precision="8bit",
            )

    def test_gemma4_42L_5_to_1_sliding_and_full_attention_policies(self) -> None:
        # Gemma 4 5:1 hybrid pattern: every 6th layer (5, 11, 17, 23, 29, 35, 41) is full_attention
        gemma4_types = [
            "full_attention" if ((i + 1) % 6 == 0) else "sliding_attention"
            for i in range(42)
        ]
        model = _DummyArchModel(
            name_or_path="google/gemma-4-9b-it",
            layer_types=gemma4_types,
            config_extra={"sliding_window_pattern": 6},
        )
        ltypes = list_all_layer_types(model)
        self.assertEqual(sum(1 for v in ltypes.values() if v == "full_attention"), 7)
        self.assertEqual(sum(1 for v in ltypes.values() if v == "sliding_attention"), 35)

        plan_full = resolve_candidate_layers(
            None, model, attention_policy="full_attention_only"
        )
        self.assertEqual(plan_full.selected_layers, (17, 23, 29))

        # Reject sliding_attention under full_attention_only
        with self.assertRaises(ValueError):
            resolve_candidate_layers(
                None, model, attention_policy="full_attention_only", explicit_layers=[17, 20, 23]
            )

        # Allow sliding_attention under non_linear and prioritize full_attention during subsampling
        plan_nl = resolve_candidate_layers(
            None, model, attention_policy="non_linear", max_candidate_layers=8
        )
        self.assertEqual(len(plan_nl.selected_layers), 8)
        for full_l in (17, 23, 29):
            self.assertIn(full_l, plan_nl.selected_layers)

    def test_sparse_hybrid_fallback_around_55_percent_depth(self) -> None:
        # 20L model where only L3 and L17 are full_attention (both outside [0.35, 0.75] = [6..14])
        sparse_types = ["linear_attention"] * 20
        sparse_types[3] = "full_attention"
        sparse_types[17] = "full_attention"
        model = _DummyArchModel(
            name_or_path="custom/SparseHybrid-20L",
            layer_types=sparse_types,
        )
        plan = resolve_candidate_layers(
            None, model, min_depth_frac=0.35, max_depth_frac=0.75, attention_policy="full_attention_only"
        )
        self.assertTrue(plan.fallback_used)
        self.assertEqual(plan.in_window_legal_layers, ())
        self.assertEqual(plan.selected_layers, (3, 17))


# ---------------------------------------------------------------------------
# 2. Generation-Free V3 Scoring, Zero-Leakage, Stress30, Cache & Smoke CLI
# ---------------------------------------------------------------------------


class TestGenerationFreeV3ScoringAndCache(unittest.TestCase):
    def _make_synthetic_bundle(
        self,
        *,
        collapse_layer: Optional[int] = None,
        hints: Optional[Sequence[str]] = None,
    ) -> LayerFinderCaptureBundle:
        rng = np.random.default_rng(2044)
        d = 48
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        layers = (12, 16, 20)
        n_pos = 18  # 3 groups x 6
        n_neu = 6
        n_tot = n_pos + n_neu
        n_off = 20

        pair_ids = tuple(
            [f"p_g{g}_{i}" for g in range(3) for i in range(6)]
            + [f"p_neu_{i}" for i in range(n_neu)]
        )
        default_hints = tuple(
            [f"grp_{g}" for g in range(3) for _ in range(6)] + ["neutral"] * n_neu
        )

        scene_by_l: Dict[int, np.ndarray] = {}
        dy_by_l: Dict[int, np.ndarray] = {}
        div_by_l: Dict[int, np.ndarray] = {}
        off_by_l: Dict[int, np.ndarray] = {}
        pref_by_l: Dict[int, np.ndarray] = {}

        gains = {12: 0.45, 16: 1.0, 20: 0.55}
        for l in layers:
            g_snr = gains[l]
            noise = 0.14 + 0.35 * (1.0 - g_snr)
            sc = rng.normal(scale=noise, size=(n_tot, d)).astype(np.float32)
            dy = rng.normal(scale=noise * 0.5, size=(n_tot, d)).astype(np.float32)
            div = np.zeros((n_tot,), dtype=np.float32)

            for grp in range(3):
                s0, s1 = grp * 6, (grp + 1) * 6
                sc[s0:s1] += (2.6 * g_snr) * Q[:, grp]
                dy[s0:s1] += (3.0 * g_snr) * Q[:, 10 + grp]
                div[s0:s1] = np.float32(0.45 + 0.35 * g_snr)

            # Neutral anchors: low divergence
            sc[n_pos:] += 0.5 * Q[:, 4]
            dy[n_pos:] *= 0.08
            div[n_pos:] = 0.04

            off = (1.0 * Q[:, 5][None, :] + rng.normal(scale=0.18, size=(n_off, d))).astype(np.float32)
            pref = (1.0 * Q[:, 5][None, :] + rng.normal(scale=0.18, size=(n_off, d))).astype(np.float32)

            if collapse_layer == l:
                # Collapse off-domain onto positive scene manifold so safety_pass fails
                off = sc[:n_pos].copy() + rng.normal(scale=0.01, size=(n_pos, d)).astype(np.float32)
                pref = off.copy()

            scene_by_l[l] = sc
            dy_by_l[l] = dy
            div_by_l[l] = div
            off_by_l[l] = off
            pref_by_l[l] = pref

        return LayerFinderCaptureBundle(
            model_repo="synthetic/Test-28L",
            backbone_key="test_28l",
            num_layers=28,
            layers=layers,
            d_model=d,
            pair_ids=pair_ids,
            scene_vecs_by_layer=scene_by_l,
            delta_y_by_layer=dy_by_l,
            divergence_scores_by_layer=div_by_l,
            off_vecs_by_layer=off_by_l,
            prefix_off_vecs_by_layer=pref_by_l,
            pack_fingerprint="fp_synth_044",
            eval_group_hints=tuple(hints) if hints is not None else default_hints,
        )

    def test_v3_centroid_scale_formula_weights_and_zero_leakage(self) -> None:
        bundle_a = self._make_synthetic_bundle()
        res_a = score_layers_generation_free(bundle_a, seed=32)

        # Peak golden layer is L16
        self.assertEqual(res_a.ranked_layers[0], 16)
        self.assertEqual(res_a.top2_layers[0], 16)

        # Verify exact centroid-scale margin & 0.70/0.30 fusion weights on every passing layer
        for m in res_a.layer_metrics:
            expected_margin = max(0.0, math.sqrt(max(0.0, m.weighted_intra_cos)) - m.inter_centroid_cos)
            self.assertAlmostEqual(m.cluster_separation_margin, expected_margin, places=6)
            if m.safety_pass:
                expected_comb = 0.70 * m.downstream_norm + 0.30 * m.upstream_norm
                self.assertAlmostEqual(m.combined_score, expected_comb, places=6)

        # Zero-leakage invariance under completely scrambled eval_group_hints
        rng = np.random.default_rng(999)
        scrambled = list(bundle_a.eval_group_hints)
        rng.shuffle(scrambled)
        bundle_b = self._make_synthetic_bundle(hints=scrambled)
        res_b = score_layers_generation_free(bundle_b, seed=32)

        self.assertEqual(res_a.ranked_layers, res_b.ranked_layers)
        self.assertEqual(res_a.best_cluster_layer, res_b.best_cluster_layer)
        self.assertEqual(res_a.recommended_relay_layers, res_b.recommended_relay_layers)
        for ma, mb in zip(res_a.layer_metrics, res_b.layer_metrics):
            self.assertEqual(ma.layer_idx, mb.layer_idx)
            self.assertAlmostEqual(ma.raw_downstream_score, mb.raw_downstream_score, places=10)
            self.assertAlmostEqual(ma.raw_upstream_score, mb.raw_upstream_score, places=10)
            self.assertAlmostEqual(ma.combined_score, mb.combined_score, places=10)

    def test_safety_pass_failure_sets_combined_score_minus_one(self) -> None:
        bundle = self._make_synthetic_bundle(collapse_layer=12)
        res = score_layers_generation_free(bundle, seed=32)
        m12 = res.metrics_by_layer()[12]
        self.assertFalse(m12.safety_pass)
        self.assertEqual(m12.combined_score, -1.0)
        # Failed layer must be ranked strictly below passing layers
        self.assertEqual(res.ranked_layers[-1], 12)

    def test_measure_30proto_union_margin_and_spearman_ties(self) -> None:
        bundle = self._make_synthetic_bundle()
        s30 = measure_30proto_union_margin(
            bundle,
            divergent_indices=list(range(18)),
            sieved_neutral_indices=list(range(18, 24)),
            probe_layer=16,
            num_clusters=10,
            prototypes_per_cluster=3,
            seed=32,
        )
        self.assertEqual(s30["total_prototypes"], 30)
        self.assertEqual(s30["union_off_fpr"], 0.0)
        self.assertGreater(s30["mean_q25_minus_tau"], 0.0)
        self.assertGreater(s30["pos_above_tau_rate"], 0.5)

        # Spearman with ties: x = [1, 2, 2, 4] -> ranks [1, 2.5, 2.5, 4]; y = [10, 20, 30, 40] -> ranks [1, 2, 3, 4]
        # Pearson([1, 2.5, 2.5, 4], [1, 2, 3, 4]) = 4.5 / sqrt(4.5 * 5.0) = sqrt(0.9)
        sp = spearman_rank_correlation([1.0, 2.0, 2.0, 4.0], [10.0, 20.0, 30.0, 40.0])
        self.assertFalse(sp["degenerate"])
        self.assertEqual(sp["n"], 4)
        self.assertAlmostEqual(sp["rho"], math.sqrt(0.9), places=6)

        sp_deg = spearman_rank_correlation([5.0, 5.0, 5.0], [1.0, 2.0, 3.0])
        self.assertTrue(sp_deg["degenerate"])
        self.assertEqual(sp_deg["rho"], 0.0)

    def test_disk_cache_roundtrip_and_discover_reuse(self) -> None:
        bundle = self._make_synthetic_bundle()
        res = score_layers_generation_free(bundle, seed=32)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_layer_finder_cache(bundle, tmpdir, discovery_result=res)
            reloaded, res_dict = load_layer_finder_cache(
                tmpdir,
                required_layers=(12, 16, 20),
                expected_model_repo="synthetic/Test-28L",
                expected_pack_fingerprint="fp_synth_044",
            )
            self.assertEqual(reloaded.layers, bundle.layers)
            self.assertEqual(reloaded.pair_ids, bundle.pair_ids)
            for l in bundle.layers:
                np.testing.assert_allclose(reloaded.scene_vecs_by_layer[l], bundle.scene_vecs_by_layer[l])
                np.testing.assert_allclose(reloaded.delta_y_by_layer[l], bundle.delta_y_by_layer[l])
            self.assertIsNotNone(res_dict)
            assert res_dict is not None
            self.assertEqual(res_dict["ranked_layers"], list(res.ranked_layers))

            # Mismatch guards
            with self.assertRaises(ValueError):
                load_layer_finder_cache(tmpdir, expected_pack_fingerprint="wrong_fp")
            with self.assertRaises(ValueError):
                load_layer_finder_cache(tmpdir, expected_model_repo="other/Model")
            with self.assertRaises(ValueError):
                load_layer_finder_cache(tmpdir, required_layers=(12, 16, 24))

            # End-to-end discover_golden_layers cache hit avoids re-calling backend extraction
            env = build_dry_run_smoke_environment(num_layers=28, d_model=32, golden_layer=16)
            cache_sub = os.path.join(tmpdir, "auto_cache")
            r1, _ = discover_golden_layers(
                env["backend"],
                env["model"],
                env["tokenizer"],
                attitude_pack=env["pack"],
                d_off_prompts=env["d_off_prompts"],
                model_repo=env["model"].name_or_path,
                cache_dir=cache_sub,
            )
            self.assertEqual(r1.timing_seconds.get("cache_hit"), 0.0)

            class _FailIfExtractedBackend:
                precision = "8bit"

                def list_all_layer_types(self, model_obj: Any, **kw: Any) -> Dict[int, str]:
                    return list_all_layer_types(model_obj)

                def extract_multilayer_activations(self, *args: Any, **kwargs: Any) -> Any:
                    raise AssertionError("Backend extraction should NOT run on cache hit!")

            r2, _ = discover_golden_layers(
                _FailIfExtractedBackend(),
                env["model"],
                env["tokenizer"],
                attitude_pack=env["pack"],
                d_off_prompts=env["d_off_prompts"],
                model_repo=env["model"].name_or_path,
                cache_dir=cache_sub,
            )
            self.assertEqual(r2.timing_seconds.get("cache_hit"), 1.0)
            self.assertEqual(r2.ranked_layers, r1.ranked_layers)

    def test_cli_dry_run_smoke_and_export_slice(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = lf_mod.main(
                    [
                        "--dry-run-smoke",
                        "--export-slice",
                        "--output-dir",
                        tmpdir,
                        "--persona-id",
                        "smoke_prince",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "golden_layers.json")))
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "attitude", "value_forest.safetensors")))
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "attitude", "value_forest_config.json")))
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "attitude", "value_forest_lead_anti.safetensors")))
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "attitude", "manifest_slot3.json")))

            with open(os.path.join(tmpdir, "attitude", "manifest_slot3.json"), "r", encoding="utf-8") as f:
                spec = json.load(f)
            val = validate_attitude_v2_6_contract(spec, precision="8bit")
            self.assertTrue(val["valid"])
            self.assertEqual(spec["cross_tree_mode"], "winner_take_most")


# ---------------------------------------------------------------------------
# 3. Cross-Architecture Runtime Guardrails
# ---------------------------------------------------------------------------


class TestCrossArchitectureRuntimeGuardrails(unittest.TestCase):
    def test_outlier_multiplier_5_filters_180x_spike_tri_backend_parity(self) -> None:
        rng = np.random.default_rng(77)
        B, T, D = 1, 10, 16
        h_np = rng.normal(0.0, 1.0, size=(B, T, D)).astype(np.float32)
        # Normalize each token to ~1.0, then inject a massive 180.3x norm spike at pos=2
        h_np /= np.linalg.norm(h_np, axis=-1, keepdims=True)
        h_np[:, 2, :] *= 180.3
        mask_np = np.ones((B, T), dtype=np.float32)

        out_np = _apply_norm_outlier_mask_np(mask_np, h_np, outlier_multiplier=5.0)
        out_pt = _apply_norm_outlier_mask_torch(
            torch.from_numpy(mask_np), torch.from_numpy(h_np), seq_len=T, outlier_multiplier=5.0
        ).numpy()

        mx_shim = _FakeMlxModule()
        out_mx = _apply_norm_outlier_mask_mx(
            mx_shim.array(mask_np, dtype=mx_shim.float32),
            mx_shim.array(h_np, dtype=mx_shim.float32),
            seq_len=T,
            outlier_multiplier=5.0,
        ).to_numpy()

        # pos=2 strictly zeroed out; all other positions preserved
        self.assertEqual(float(out_np[0, 2]), 0.0)
        self.assertTrue(np.all(out_np[0, [0, 1, 3, 4, 5, 6, 7, 8, 9]] == 1.0))
        self.assertLess(float(np.max(np.abs(out_np - out_pt))), 1e-5)
        self.assertLess(float(np.max(np.abs(out_np - out_mx))), 1e-5)

        # Also verify MultiLayerValueTreeHook probe pooling excludes the 180.3x spike identically
        bank = _make_three_tree_bank(d_model=16, probe_layers=(16,), steer_layers=(16,), outlier_multiplier=5.0)
        h_clean = np.zeros((1, 8, 16), dtype=np.float32)
        h_clean[:, :, 0] = 1.0  # Aligned with cluster 0 prototype (dim 0)
        h_spiked = h_clean.copy()
        h_spiked[:, 2, :] = 0.0
        h_spiked[:, 2, 1] = 180.3  # Huge spike along cluster 1 at pos=2

        iso = TurnProbeIsolationSpec(
            user_probe_span=(0, 8),
            splice_span=(8, 8),
            expected_prefill_tokens=8,
        )
        gates_by_backend: Dict[str, np.ndarray] = {}
        for bname, tensor_in in (
            ("numpy", h_spiked),
            ("torch", torch.from_numpy(h_spiked)),
            ("mlx_shim", mx_shim.array(h_spiked, dtype=mx_shim.float32)),
        ):
            hook = MultiLayerValueTreeHook(bank, outlier_multiplier=5.0)
            hook.set_turn_probe_isolation(iso)
            hook.apply_upstream_layer(16, tensor_in)
            assert hook._latched_eff_gates is not None
            gates_by_backend[bname] = hook._latched_eff_gates.copy()

        # Cluster 0 fires strongly; cluster 1 (hijacked only at pos=2 spike) stays 0!
        self.assertGreater(float(gates_by_backend["numpy"][0, 0, 0]), 0.5)
        self.assertEqual(float(gates_by_backend["numpy"][0, 0, 1]), 0.0)
        self.assertLess(
            float(np.max(np.abs(gates_by_backend["numpy"] - gates_by_backend["torch"]))), 1e-5
        )
        self.assertLess(
            float(np.max(np.abs(gates_by_backend["numpy"] - gates_by_backend["mlx_shim"]))), 1e-5
        )

    def test_chat_role_token_ids_and_isolation_across_four_architectures(self) -> None:
        # 1. Gemma 4 with SentencePiece boundary concatenation quirk:
        #    bare encode("model") -> [999] (leading-space mismatch),
        #    encode("<|turn>model") -> [105, 4368] (exact boundary role ID)!
        class _Gemma4Tokenizer:
            pad_token_id = 0
            bos_token_id = 2
            eos_token_id = 1
            unk_token_id = 3
            all_special_ids = [0, 1, 2, 3, 105, 106, 107, 108, 109]
            _vocab = {
                "<|turn>": 105,
                "<turn|>": 106,
                "<|thought|>": 107,
                "<|channel|>": 108,
                "<channel|>": 109,
                "\n": 10,
            }

            def convert_tokens_to_ids(self, tok: str) -> int:
                return self._vocab.get(tok, 3)

            def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
                if text == "<|turn>user":
                    return [105, 2364]
                if text == "<|turn>model":
                    return [105, 4368]
                if text == "user":
                    return [888]  # bare SPM mismatch
                if text == "model":
                    return [999]  # bare SPM mismatch
                if text == "\n":
                    return [10]
                return [500]

        g4_tok = _Gemma4Tokenizer()
        g4_roles = resolve_chat_role_token_ids(g4_tok)
        self.assertEqual(g4_roles["gemma4_turn_start_id"], 105)
        self.assertEqual(g4_roles["gemma4_turn_end_id"], 106)
        self.assertEqual(g4_roles["user_id"], 2364)
        self.assertEqual(g4_roles["assistant_id"], 4368)
        g4_specials = get_special_token_ids(g4_tok)
        for sid in (105, 106, 107, 108, 109):
            self.assertIn(sid, g4_specials)

        # Prompt: [<bos>, <|turn>, user, \n, c1, c2, c3, <turn|>, \n, <|turn>, model, \n]
        g4_ids = [2, 105, 2364, 10, 501, 502, 503, 106, 10, 105, 4368, 10]
        g4_iso = compute_latest_user_probe_isolation(g4_ids, g4_roles)
        self.assertIsNotNone(g4_iso)
        assert g4_iso is not None
        self.assertEqual(g4_iso.user_probe_span, (4, 7))
        self.assertEqual(g4_iso.expected_prefill_tokens, len(g4_ids))

        # 2. Gemma 2/3 (<start_of_turn>/<end_of_turn>) with SPM boundary probe
        class _Gemma3Tokenizer:
            unk_token_id = 3
            all_special_ids = [0, 1, 2, 3, 106, 107]
            _vocab = {"<start_of_turn>": 106, "<end_of_turn>": 107, "\n": 10}

            def convert_tokens_to_ids(self, tok: str) -> int:
                return self._vocab.get(tok, 3)

            def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
                if text == "<start_of_turn>user":
                    return [106, 1645]
                if text == "<start_of_turn>model":
                    return [106, 2516]
                if text == "\n":
                    return [10]
                return [500]

        g3_tok = _Gemma3Tokenizer()
        g3_roles = resolve_chat_role_token_ids(g3_tok)
        self.assertEqual(g3_roles["start_of_turn_id"], 106)
        self.assertEqual(g3_roles["end_of_turn_id"], 107)
        self.assertEqual(g3_roles["user_id"], 1645)
        self.assertEqual(g3_roles["assistant_id"], 2516)
        g3_ids = [2, 106, 1645, 10, 601, 602, 107, 10, 106, 2516, 10]
        g3_iso = compute_latest_user_probe_isolation(g3_ids, g3_roles)
        assert g3_iso is not None
        self.assertEqual(g3_iso.user_probe_span, (4, 6))

        # 3. Llama 3 (<|start_header_id|>/<|end_header_id|>/<|eot_id|>)
        class _Llama3Tokenizer:
            unk_token_id = 3
            all_special_ids = [128000, 128006, 128007, 128009]
            _vocab = {
                "<|start_header_id|>": 128006,
                "<|end_header_id|>": 128007,
                "<|eot_id|>": 128009,
                "user": 882,
                "assistant": 78191,
                "\n\n": 271,
            }

            def convert_tokens_to_ids(self, tok: str) -> int:
                return self._vocab.get(tok, 3)

            def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
                if text == "<|start_header_id|>user":
                    return [128006, 882]
                if text == "<|start_header_id|>assistant":
                    return [128006, 78191]
                if text in self._vocab:
                    return [self._vocab[text]]
                return [500]

        l3_tok = _Llama3Tokenizer()
        l3_roles = resolve_chat_role_token_ids(l3_tok)
        self.assertEqual(l3_roles["start_header_id"], 128006)
        self.assertEqual(l3_roles["end_header_id"], 128007)
        self.assertEqual(l3_roles["eot_id"], 128009)
        l3_ids = [128000, 128006, 882, 128007, 271, 701, 702, 703, 128009, 128006, 78191, 128007, 271]
        l3_iso = compute_latest_user_probe_isolation(l3_ids, l3_roles)
        assert l3_iso is not None
        self.assertEqual(l3_iso.user_probe_span, (5, 8))

        # 4. ChatML (<|im_start|>/<|im_end|>)
        class _ChatMLTokenizer:
            unk_token_id = 3
            all_special_ids = [4, 5]
            _vocab = {"<|im_start|>": 4, "<|im_end|>": 5, "user": 6, "assistant": 7, "\n": 9}

            def convert_tokens_to_ids(self, tok: str) -> int:
                return self._vocab.get(tok, 3)

            def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
                if text == "<|im_start|>user":
                    return [4, 6]
                if text == "<|im_start|>assistant":
                    return [4, 7]
                return [self._vocab.get(text, 500)]

        cm_tok = _ChatMLTokenizer()
        cm_roles = resolve_chat_role_token_ids(cm_tok)
        self.assertEqual(cm_roles["im_start_id"], 4)
        self.assertEqual(cm_roles["im_end_id"], 5)
        cm_ids = [4, 6, 9, 801, 802, 5, 9, 4, 7, 9]
        cm_iso = compute_latest_user_probe_isolation(cm_ids, cm_roles)
        assert cm_iso is not None
        self.assertEqual(cm_iso.user_probe_span, (3, 5))

    def test_format_messages_system_to_first_user_folding_fallback(self) -> None:
        class _NoSystemTemplateTokenizer:
            def apply_chat_template(
                self,
                messages: Sequence[Mapping[str, str]],
                tokenize: bool = False,
                add_generation_prompt: bool = True,
            ) -> str:
                if any(m["role"] == "system" for m in messages):
                    raise ValueError("System role not supported by Gemma 2 template")
                parts = [f"<start_of_turn>{m['role']}\n{m['content']}<end_of_turn>\n" for m in messages]
                if add_generation_prompt:
                    parts.append("<start_of_turn>model\n")
                return "".join(parts)

        rendered = format_messages_for_tokenizer(
            _NoSystemTemplateTokenizer(),
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Explain gravity."},
            ],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        self.assertIn("<start_of_turn>user\nBe concise.\n\nExplain gravity.<end_of_turn>\n", rendered)
        self.assertTrue(rendered.endswith("<start_of_turn>model\n"))


# ---------------------------------------------------------------------------
# 4. #053 cross_tree_mode & early_max_delta_ratio
# ---------------------------------------------------------------------------


class TestCrossTreeModeAndEarlyDeltaCap(unittest.TestCase):
    def test_wtm_sum_vs_wtm_peak_vs_unweighted_tri_backend_parity(self) -> None:
        nodes = [
            ValueForestNodeSpec(node_id="t0", cluster_id=0, tree_id=0, parent_cluster_id=None, depth=0),
            ValueForestNodeSpec(node_id="t1", cluster_id=1, tree_id=1, parent_cluster_id=None, depth=0),
            ValueForestNodeSpec(node_id="t2", cluster_id=2, tree_id=2, parent_cluster_id=None, depth=0),
        ]
        topo = ValueForestTopology(nodes=nodes, root_cluster_ids=[0, 1, 2])
        raw_np = np.array([[[0.80, 0.65, 0.30]]], dtype=np.float32)  # 3 trees firing; top-2 are t0, t1
        raw_pt = torch.from_numpy(raw_np)
        mx_shim = _FakeMlxModule()
        raw_mx = mx_shim.array(raw_np, dtype=mx_shim.float32)

        for mode in ("winner_take_most", "winner_take_most_peak", "unweighted"):
            out_np = arbitrate_value_forest_gates(
                raw_np, topology=topo, max_active_trees=2, active_tree_temp=0.14, cross_tree_mode=mode
            )
            out_pt = arbitrate_value_forest_gates(
                raw_pt, topology=topo, max_active_trees=2, active_tree_temp=0.14, cross_tree_mode=mode
            ).numpy()
            out_mx = arbitrate_value_forest_gates(
                raw_mx, topology=topo, max_active_trees=2, active_tree_temp=0.14, cross_tree_mode=mode
            ).to_numpy()

            self.assertLess(float(np.max(np.abs(out_np - out_pt))), 1e-5, msg=f"Torch mismatch on {mode}")
            self.assertLess(float(np.max(np.abs(out_np - out_mx))), 1e-5, msg=f"MLX mismatch on {mode}")
            # 3rd tree always pruned under max_active_trees=2
            self.assertEqual(float(out_np[0, 0, 2]), 0.0)

        # Verify mathematical distinction: WTM-sum multipliers sum to 1.0 vs WTM-peak top multiplier == 1.0
        w_sum = arbitrate_value_forest_gates(
            raw_np, topology=topo, max_active_trees=2, active_tree_temp=0.14, cross_tree_mode="winner_take_most"
        )
        w_peak = arbitrate_value_forest_gates(
            raw_np, topology=topo, max_active_trees=2, active_tree_temp=0.14, cross_tree_mode="winner_take_most_peak"
        )
        w_unw = arbitrate_value_forest_gates(
            raw_np, topology=topo, max_active_trees=2, active_tree_temp=0.14, cross_tree_mode="unweighted"
        )
        mult_sum_0 = float(w_sum[0, 0, 0] / raw_np[0, 0, 0])
        mult_sum_1 = float(w_sum[0, 0, 1] / raw_np[0, 0, 1])
        self.assertAlmostEqual(mult_sum_0 + mult_sum_1, 1.0, places=5)
        self.assertLess(mult_sum_0, 1.0)

        mult_peak_0 = float(w_peak[0, 0, 0] / raw_np[0, 0, 0])
        mult_peak_1 = float(w_peak[0, 0, 1] / raw_np[0, 0, 1])
        self.assertAlmostEqual(mult_peak_0, 1.0, places=5)
        self.assertGreater(mult_peak_0 + mult_peak_1, 1.0)

        self.assertAlmostEqual(float(w_unw[0, 0, 0]), float(raw_np[0, 0, 0]), places=6)
        self.assertAlmostEqual(float(w_unw[0, 0, 1]), float(raw_np[0, 0, 1]), places=6)

    def test_safetensors_roundtrip_and_legacy_config_defaults(self) -> None:
        bank = _make_three_tree_bank(
            cross_tree_mode="winner_take_most_peak",
            max_active_trees=3,
            outlier_multiplier=4.5,
            early_max_delta_ratio=0.35,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            st_path = os.path.join(tmpdir, "vf_bank.safetensors")
            _, cfg_path = bank.save_safetensors(st_path)
            reloaded = MultiLayerValueTreeBank.load_safetensors(st_path)
            self.assertEqual(reloaded.cross_tree_mode, "winner_take_most_peak")
            self.assertEqual(reloaded.max_active_trees, 3)
            self.assertAlmostEqual(reloaded.outlier_multiplier, 4.5, places=6)
            self.assertAlmostEqual(reloaded.early_max_delta_ratio or 0.0, 0.35, places=6)

            # Simulate legacy _config.json missing cross_tree_mode & new fields -> strict defaults!
            with open(cfg_path, "r", encoding="utf-8") as f:
                legacy_cfg = json.load(f)
            for k in ("cross_tree_mode", "max_active_trees", "outlier_multiplier", "early_max_delta_ratio"):
                legacy_cfg.pop(k, None)
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(legacy_cfg, f, indent=2)

            reloaded_legacy = MultiLayerValueTreeBank.load_safetensors(st_path)
            self.assertEqual(reloaded_legacy.cross_tree_mode, "winner_take_most")
            self.assertEqual(reloaded_legacy.max_active_trees, 2)
            self.assertAlmostEqual(reloaded_legacy.outlier_multiplier, 5.0, places=6)
            self.assertAlmostEqual(reloaded_legacy.early_max_delta_ratio or 0.0, 0.32, places=6)

    def test_early_max_delta_ratio_cap_schedule(self) -> None:
        bank = _make_three_tree_bank(
            steer_layers=(16,),
            early_max_delta_ratio=0.32,
        )
        bank.early_window_tokens = 16
        bank.early_decay_tokens = 16
        hook = MultiLayerValueTreeHook(bank)

        # Prefill / early steps <= 16 -> 0.32
        self.assertAlmostEqual(hook._step_max_delta_ratio(16, 0), 0.32, places=6)
        self.assertAlmostEqual(hook._step_max_delta_ratio(16, 1), 0.32, places=6)
        self.assertAlmostEqual(hook._step_max_delta_ratio(16, 16), 0.32, places=6)
        # Mid-decay step 24 -> exact midpoint (0.32 + 0.20) / 2 = 0.26
        self.assertAlmostEqual(hook._step_max_delta_ratio(16, 24), 0.26, places=5)
        # Steady step >= 32 -> 0.20
        self.assertAlmostEqual(hook._step_max_delta_ratio(16, 32), 0.20, places=6)
        self.assertAlmostEqual(hook._step_max_delta_ratio(16, 64), 0.20, places=6)


# ---------------------------------------------------------------------------
# 5. #043 Compiler Regression Guards + Forge & Manifest v2.6 Roundtrip
# ---------------------------------------------------------------------------


class TestCompilerRegressionGuardsAndForgeIntegration(unittest.TestCase):
    def test_full_d_woodbury_deadzone_excludes_sieved_neutral_and_shell_pairs_with_floor(self) -> None:
        env = build_dry_run_smoke_environment(num_layers=28, d_model=48, golden_layer=16)

        # 1. Enforce deadzone_extra_margin >= 0.08 floor even if caller passes 0.01
        asm_floor = ValueForestAttitudeAssembler(
            probe_layers=(16,),
            steer_layers=(16, 18, 20),
            deadzone_extra_margin=0.01,
            shell_mode="c2a",
        )
        self.assertGreaterEqual(asm_floor.deadzone_extra_margin, DEADZONE_EXTRA_MARGIN_FLOOR)

        # 2. Compile baseline with c2a (no V_shell)
        res_c2a = asm_floor.compile_attitude_slot(
            recipes=(),
            backend=env["backend"],
            model=env["model"],
            tokenizer=env["tokenizer"],
            persona_id="guard_c2a",
            attitude_pack=env["pack"],
            model_repo=env["model"].name_or_path,
            precision="8bit",
            min_cluster_size=2,
        )
        bank_c2a: MultiLayerValueTreeBank = res_c2a["bank"]
        self.assertEqual(bank_c2a.resolved_probe_space(), "full_d")
        self.assertEqual(bank_c2a.resolved_gate_activation(), "tanh")
        self.assertEqual(bank_c2a.U_bank_probe_by_layer[16].shape, (0, 0))
        self.assertEqual(bank_c2a.shell_basis_probe_by_layer[16].shape, (48, 0))
        self.assertTrue(res_c2a["compile_report"]["otsu_sieve"]["sieved_neutral_excluded_from_hard_deadzone"])
        self.assertTrue(res_c2a["compile_report"]["otsu_sieve"]["style_balanced_off"])
        self.assertAlmostEqual(res_c2a["compile_report"]["otsu_sieve"]["gate_scale_multiplier"], 0.50, places=6)

        # 3. Inject an extreme adversarial neutral_anchor scene vector aligned with [GRP0]
        #    and verify hard deadzones_bank_src is IDENTICAL (proving sieved_neutral never enters max_off!)
        pack_adv = copy.deepcopy(env["pack"])
        for p in pack_adv.pairs:
            if p.polarity == "neutral_anchor":
                p.scene = "[GRP0] " + p.scene  # Identical scene direction to GRP0!

        res_adv = asm_floor.compile_attitude_slot(
            recipes=(),
            backend=env["backend"],
            model=env["model"],
            tokenizer=env["tokenizer"],
            persona_id="guard_c2a_adv",
            attitude_pack=pack_adv,
            model_repo=env["model"].name_or_path,
            precision="8bit",
            min_cluster_size=2,
        )
        bank_adv: MultiLayerValueTreeBank = res_adv["bank"]
        np.testing.assert_allclose(bank_c2a.deadzones_bank_src, bank_adv.deadzones_bank_src, atol=1e-6)

        # 4. Opt-in shell_mode="c1_c2a" extracts non-empty V_shell (1 <= r <= 2)
        asm_c1 = ValueForestAttitudeAssembler(
            probe_layers=(16,),
            steer_layers=(16, 18, 20),
            shell_mode="c1_c2a",
        )
        res_c1 = asm_c1.compile_attitude_slot(
            recipes=(),
            backend=env["backend"],
            model=env["model"],
            tokenizer=env["tokenizer"],
            persona_id="guard_c1_c2a",
            attitude_pack=env["pack"],
            model_repo=env["model"].name_or_path,
            precision="8bit",
            min_cluster_size=2,
            shell_calibration_pairs=SCENE_SHELL_CALIBRATION_PAIRS[:6],
        )
        bank_c1: MultiLayerValueTreeBank = res_c1["bank"]
        self.assertGreater(bank_c1.shell_basis_probe_by_layer[16].shape[1], 0)
        self.assertLessEqual(bank_c1.shell_basis_probe_by_layer[16].shape[1], 2)

    def test_exact_reply_only_prompt_len_slicing_on_long_scenes(self) -> None:
        env = build_dry_run_smoke_environment(num_layers=28, d_model=48, golden_layer=16)
        long_scene = "[GRP0] " + ("这是一个非常长的场景描述用来验证超过八十个字符的提示词不会吞掉回复前十二个词元。") * 3
        self.assertGreater(len(long_scene), 80)

        pair = SceneReplyPair(
            pair_id="long_scene_01",
            scene=long_scene,
            persona_reply="[POS0] 绝不妥协的独立回答内容。",
            base_reply="[BASE] 温和中立的常规回答内容。",
            polarity="positive",
        )
        cap = _capture_chat_scene_and_reply_activations(
            env["backend"],
            env["model"],
            env["tokenizer"],
            pos_and_neu=[pair],
            neg_foils=[],
            d_off_prompts=env["d_off_prompts"][:4],
            all_layers=[16],
            probe_layers=[16],
            shell_mode="c2a",
            lead_tokens_k=12,
            outlier_multiplier=5.0,
        )
        p_lead = cap["persona_lead_by_l"][16][0]
        b_lead = cap["base_lead_by_l"][16][0]
        diff_norm = float(np.linalg.norm(p_lead - b_lead))
        self.assertGreater(diff_norm, 1.0, msg="Reply-only prompt_len slicing failed: persona_lead == base_lead!")

    def test_lead_anti_margin_clamping_and_token0_firing_all_3_layers(self) -> None:
        rng = np.random.default_rng(50)
        d = 32
        layers = (16, 18, 20)
        v_dir = np.zeros((d,), dtype=np.float64)
        v_dir[3] = 1.0

        # Construct extreme spread in pos_lead projections so raw quantile would exceed 0.55 * sec_mean
        pos_by_l: Dict[int, np.ndarray] = {}
        base_by_l: Dict[int, np.ndarray] = {}
        for l in layers:
            # Make pos_lead have high outlier variance along v_dir while base_lead sits at +4.0
            pos_mat = rng.normal(scale=0.1, size=(12, d))
            pos_mat[:6, 3] = 0.0
            pos_mat[6:, 3] = 3.5  # high quantile ~3.5
            base_mat = rng.normal(scale=0.1, size=(12, d))
            base_mat[:, 3] = 4.0  # sec_mean ~ 4.0 - 1.75 = 2.25; 0.55 * sec_mean ~ 1.24
            pos_by_l[l] = pos_mat
            base_by_l[l] = base_mat

        spec = fit_forest_lead_anti_capitulation_spec(
            layers=layers,
            pos_lead_vecs_by_layer=pos_by_l,
            base_lead_vecs_by_layer=base_by_l,
            gamma_lead=1.35,
            margin_quantile=0.90,
            include_prefill_last_token=True,
        )
        for l in layers:
            v_a = spec.V_anti_by_layer[l].astype(np.float64)
            mu_p = spec.mu_pos_lead_by_layer[l].astype(np.float64)
            sec_mean = np.mean((base_by_l[l] - mu_p[None, :]) @ v_a.T, axis=0)
            mg = spec.margin_by_layer[l].astype(np.float64)
            self.assertTrue(np.all(mg >= 0.0))
            self.assertTrue(np.all(mg <= 0.55 * np.maximum(sec_mean, 0.0) + 1e-5))

        # Verify Token-0 firing on ALL 3 steer layers via ValueForestHook
        bank = _make_three_tree_bank(
            d_model=d, probe_layers=(16,), steer_layers=layers, with_lead_anti=False
        )
        bank.lead_anti_spec = spec
        hook = ValueForestHook(bank, lead_anti_spec=spec)
        iso = TurnProbeIsolationSpec(
            user_probe_span=(2, 6),
            splice_span=(6, 6),
            expected_prefill_tokens=8,
        )
        hook.set_turn_probe_isolation(iso)

        h_in = np.zeros((1, 8, d), dtype=np.float32)
        h_in[:, 2:6, 0] = 1.0  # Strong trigger for cluster 0
        h_in[:, 7, :] = (spec.mu_pos_lead_by_layer[16] + 5.0 * spec.V_anti_by_layer[16][0]).astype(np.float32)

        hook.apply_upstream_layer(16, h_in)
        for l in layers:
            h_l = h_in.copy()
            h_l[:, 7, :] = (spec.mu_pos_lead_by_layer[l] + 5.0 * spec.V_anti_by_layer[l][0]).astype(np.float32)
            hook.apply_downstream_layer(l, h_l)

        tel = hook.lead_anti_telemetry()
        self.assertEqual(tel["prefill_token0_fires"], 3)
        for l in layers:
            self.assertEqual(tel["per_layer"][str(l)]["token0_fires"], 1)

    def test_export_slot3_zero_sae_slice(self) -> None:
        bank = _make_three_tree_bank(d_model=16, probe_layers=(16,), steer_layers=(16, 18, 20))
        with tempfile.TemporaryDirectory() as tmpdir:
            info = export_slot3_zero_sae_slice(bank, tmpdir, precision="8bit")
            self.assertTrue(os.path.isfile(info["bank_safetensors_path"]))
            self.assertTrue(os.path.isfile(info["bank_config_path"]))
            self.assertTrue(os.path.isfile(info["lead_anti_safetensors_path"]))
            self.assertTrue(os.path.isfile(info["lead_anti_config_path"]))
            self.assertTrue(os.path.isfile(info["manifest_spec_path"]))
            self.assertTrue(validate_attitude_v2_6_contract(info["manifest_spec"], precision="8bit")["valid"])

    def test_config_yaml_defaults_and_auto_layer_flag_resolution(self) -> None:
        cfg_path = os.path.join(_REPO_ROOT, "pipeline", "config.yaml")
        cfg = load_pipeline_config(cfg_path)
        s3 = cfg["forge"]["slot3_attitude"]
        self.assertEqual(s3["auto_layer_finder"], False)
        self.assertEqual(s3["attention_policy"], "full_attention_only")
        self.assertEqual(s3["shell_mode"], "c2a")
        self.assertEqual(s3["cross_tree_mode"], "winner_take_most")
        self.assertEqual(int(s3["max_active_trees"]), 2)
        self.assertAlmostEqual(float(s3["outlier_multiplier"]), 5.0, places=6)
        self.assertAlmostEqual(float(s3["early_max_delta_ratio"]), 0.32, places=6)
        # Ensure unrelated slot defaults untouched
        self.assertEqual(cfg["forge"]["slot1_style"]["layers"], [24])
        self.assertEqual(cfg["forge"]["slot2_cognition"]["cohab_mode"], "mode_a")
        self.assertEqual(cfg["forge"]["slot4_concepts"]["compile_atlas"], True)

        # Resolution rules for auto_layer_finder == "auto" & explicit overrides
        self.assertFalse(
            _resolve_slot3_auto_layers_flag(
                explicit_flag=None, config_setting="auto", has_explicit_layers=False, model_path="Qwen/Qwen3-8B"
            )
        )
        self.assertTrue(
            _resolve_slot3_auto_layers_flag(
                explicit_flag=None, config_setting="auto", has_explicit_layers=False, model_path="google/gemma-4-9b-it"
            )
        )
        # Explicit probe/steer layers ALWAYS win over slot3_auto_layers=True
        self.assertFalse(
            _resolve_slot3_auto_layers_flag(
                explicit_flag=True, config_setting="true", has_explicit_layers=True, model_path="google/gemma-4-9b-it"
            )
        )

        # CLI argument parser supports all 5 new Slot 3 flags
        parser = build_forge_arg_parser()
        args = parser.parse_args(
            [
                "--book",
                "dummy.txt",
                "--output_dir",
                "/tmp/out",
                "--slot3_auto_layers",
                "--slot3_layer_cache_dir",
                "/tmp/cache",
                "--slot3_attention_policy",
                "non_linear",
                "--slot3_shell_mode",
                "c1_c2a",
                "--slot3_cross_tree_mode",
                "winner_take_most_peak",
            ]
        )
        self.assertTrue(args.slot3_auto_layers)
        self.assertEqual(args.slot3_layer_cache_dir, "/tmp/cache")
        self.assertEqual(args.slot3_attention_policy, "non_linear")
        self.assertEqual(args.slot3_shell_mode, "c1_c2a")
        self.assertEqual(args.slot3_cross_tree_mode, "winner_take_most_peak")

        args_default = parser.parse_args(["--book", "dummy.txt", "--output_dir", "/tmp/out"])
        self.assertIsNone(args_default.slot3_auto_layers)
        self.assertIsNone(args_default.slot3_shell_mode)
        self.assertIsNone(args_default.slot3_cross_tree_mode)

    def test_phase4b_cohab_with_auto_discovered_slot3_layers(self) -> None:
        # Auto-discovered Slot 3 relay (14, 17, 20) sharing L17 with Slot 2 (12, 17)
        d = 16
        eye = np.eye(d, dtype=np.float32)
        s3_bank = _make_three_tree_bank(d_model=d, probe_layers=(14,), steer_layers=(14, 17, 20))
        s2_bank = Slot2CognitionBank(
            persona_id="auto_cohab_p",
            alpha_by_layer={12: 1.0, 17: 1.0},
            layer_banks={
                l: Slot2LayerBank(
                    layer=l,
                    mu_neu=np.zeros((d,), dtype=np.float32),
                    rms=1.0,
                    V_lit=np.zeros((d, 0), dtype=np.float32),
                    b_dir=np.zeros((d,), dtype=np.float32),
                    clusters=[
                        Slot2LayerClusterParam(
                            cluster_id=0,
                            P_T=eye[:, 0:2].copy(),
                            u_stance=(0.6 * eye[6] + 0.8 * eye[10]).astype(np.float32),
                            v_neg=np.zeros((d,), dtype=np.float32),
                            tau=0.1,
                            sat=0.6,
                            target_shift=1.0,
                            neg_deadzone=0.1,
                        )
                    ],
                )
                for l in (12, 17)
            },
        )
        s2_out, s3_out, contract = apply_cohab_mode_to_banks(
            s2_bank, s3_bank, cohab_mode="mode_a", slot3_res_scale=0.75
        )
        self.assertEqual(contract["cohab_mode"], "mode_a")
        self.assertEqual(contract["ortho_strategy"], "dynamic_active_delta")
        self.assertEqual(contract["dynamic_ortho_mode"], "active_delta")
        self.assertTrue(contract["parallel_clean_readout"])
        self.assertEqual(contract["shared_layers"], [17])
        self.assertEqual(contract["slot3_layers"], [14, 17, 20])
        self.assertEqual(contract["ortho_diag"]["strategy"], "dynamic_active_delta")
        self.assertIs(contract["ortho_diag"]["static_amputation"], False)
        self.assertAlmostEqual(float(contract["ortho_diag"]["dormant_surviving_norm"]), 1.0, places=6)
        # Zero compile-time amputation on L17: 100% of u_stance norm preserved on disk
        self.assertIs(s2_out.metadata.get("cohab_orthogonalized_against_slot3"), False)
        np.testing.assert_allclose(
            s2_out.layer_banks[17].clusters[0].u_stance,
            s2_bank.layer_banks[17].clusters[0].u_stance,
            atol=1e-7,
        )
        self.assertAlmostEqual(s3_out.alpha_res_by_layer[14], 0.75, places=6)
        self.assertAlmostEqual(s3_out.alpha_res_by_layer[17], 0.75, places=6)
        self.assertAlmostEqual(s3_out.alpha_res_by_layer[20], 0.75, places=6)
        self.assertIsNotNone(s2_out)

        # Runtime 1D active_delta projection on auto-discovered shared L17:
        # strips active eye[6] component (< 1e-6 residual cosine) while keeping 100% when S3 is dormant.
        d2_l17 = s2_out.layer_banks[17].clusters[0].u_stance[None, None, :]
        d3_coactive = eye[6][None, None, :]
        d3_dormant = np.zeros_like(d2_l17)
        aud_l17: Dict[int, Dict[str, Any]] = {}
        d2_perp_active = project_out_active_delta_1d(d2_l17, d3_coactive, layer=17, audit_by_layer=aud_l17)
        self.assertLess(float(aud_l17[17]["max_abs_cos_after"]), 1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(d2_perp_active)), 0.8, places=6)
        d2_perp_dormant = project_out_active_delta_1d(d2_l17, d3_dormant, layer=17, audit_by_layer=aud_l17)
        np.testing.assert_array_equal(d2_perp_dormant, d2_l17)

        # Explicit static_union backward compatibility still achieves < 1e-8 compile-time basis ortho
        s2_static, _s3_static, contract_static = apply_cohab_mode_to_banks(
            s2_bank,
            s3_bank,
            cohab_mode="mode_a",
            slot3_res_scale=0.75,
            ortho_strategy="static_union",
        )
        self.assertEqual(contract_static["ortho_strategy"], "static_union")
        self.assertLess(contract_static["ortho_diag"]["max_cos_after"], 1e-8)
        self.assertIs(s2_static.metadata.get("cohab_orthogonalized_against_slot3"), True)

    def test_end_to_end_forge_cartridge_auto_layers_and_explicit_override_v2_6_roundtrip(self) -> None:
        env = build_dry_run_smoke_environment(num_layers=28, d_model=48, golden_layer=16)

        class _SmokeCartridgeBackend(CartridgeBackend):
            name = "smoke"

            def __init__(self, inner: Any) -> None:
                self._inner = inner
                self.precision = "8bit"

            def load_model_and_tokenizer(self, model_path: str, auto_download: bool = False) -> Tuple[Any, Any]:
                return env["model"], env["tokenizer"]

            def extract_layer_activations(self, model: Any, tokenizer: Any, texts: Sequence[str], target_layer: int, **kw: Any) -> Any:
                return self._inner.extract_multilayer_activations(
                    model, tokenizer, texts, target_layers=[target_layer], **kw
                )[target_layer]

            def extract_multilayer_activations(self, model: Any, tokenizer: Any, texts: Sequence[str], target_layers: Optional[Sequence[int]] = None, **kw: Any) -> Any:
                return self._inner.extract_multilayer_activations(
                    model, tokenizer, texts, target_layers=target_layers, **kw
                )

            def attach_cartridge(self, *args: Any, **kwargs: Any) -> None:
                return None

            def install_hooks(self, *args: Any, **kwargs: Any) -> None:
                return None

            def remove_hooks(self, *args: Any, **kwargs: Any) -> None:
                return None

            def generate(self, *args: Any, **kwargs: Any) -> str:
                return ""

            def compute_perplexity(self, *args: Any, **kwargs: Any) -> float:
                return 1.0

        smoke_backend = _SmokeCartridgeBackend(env["backend"])

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = os.path.join(tmpdir, "book.txt")
            with open(book_path, "w", encoding="utf-8") as f:
                f.write("小王子在星球上照料他的玫瑰，凝视着遥远的星辰与沙漠。\n" * 10)

            # --- Case A: slot3_auto_layers=True ---
            out_auto = os.path.join(tmpdir, "card_auto")
            work_auto = os.path.join(tmpdir, "work_auto")
            res_auto = forge_cartridge(
                book=book_path,
                output_dir=out_auto,
                work_dir=work_auto,
                name="AutoPrince",
                slots="attitude",
                language="zh",
                backend=smoke_backend,
                model_path=env["model"].name_or_path,
                precision="8bit",
                attitude_pack=env["pack"],
                slot3_auto_layers=True,
                slot3_attention_policy="full_attention_only",
                slot3_shell_mode="c2a",
                slot3_cross_tree_mode="winner_take_most",
                skip_gate=True,
                model=env["model"],
                tokenizer=env["tokenizer"],
            )
            self.assertEqual(res_auto["status"], "forged")
            self.assertEqual(res_auto["manifest_version"], "2.6")
            self.assertTrue(res_auto["slot3_compiled"])

            # Verify default auto cache created under <work_dir>/slot3_layer_finder_cache
            cache_dir = os.path.join(work_auto, "slot3_layer_finder_cache")
            self.assertTrue(os.path.isfile(os.path.join(cache_dir, "layer_finder_bundle.npz")))
            self.assertTrue(os.path.isfile(os.path.join(cache_dir, "meta.json")))
            self.assertTrue(os.path.isfile(os.path.join(cache_dir, "discovery_result.json")))

            # Verify slot3_value_forest_report.json & assembly_report.json
            with open(os.path.join(work_auto, "slot3_value_forest_report.json"), "r", encoding="utf-8") as f:
                vf_rep = json.load(f)
            self.assertIsNotNone(vf_rep["auto_layer_discovery"])
            self.assertEqual(vf_rep["shell_mode"], "c2a")
            self.assertEqual(vf_rep["cross_tree_mode"], "winner_take_most")
            self.assertAlmostEqual(float(vf_rep["outlier_multiplier"]), 5.0, places=6)

            with open(os.path.join(out_auto, "assembly_report.json"), "r", encoding="utf-8") as f:
                asm_rep = json.load(f)
            att_mining = asm_rep["extra"]["mining_reports"]["attitude"]
            self.assertIsNotNone(att_mining["auto_layer_discovery"])
            self.assertEqual(att_mining["shell_mode"], "c2a")
            self.assertEqual(att_mining["cross_tree_mode"], "winner_take_most")
            self.assertAlmostEqual(float(att_mining["outlier_multiplier"]), 5.0, places=6)

            # Verify manifest.json v2.6 Slot 3 fields & contract validation
            with open(os.path.join(out_auto, "manifest.json"), "r", encoding="utf-8") as f:
                manifest = json.load(f)
            self.assertEqual(manifest["version"], "2.6")
            att_sec = manifest["attitude"]
            self.assertTrue(validate_attitude_v2_6_contract(att_sec, precision="8bit")["valid"])
            self.assertEqual(att_sec["cross_tree_mode"], "winner_take_most")
            self.assertEqual(int(att_sec["max_active_trees"]), 2)
            self.assertAlmostEqual(float(att_sec["outlier_multiplier"]), 5.0, places=6)
            self.assertAlmostEqual(float(att_sec["early_max_delta_ratio"]), 0.32, places=6)
            self.assertEqual(att_sec["probe_space"], "full_d")
            self.assertEqual(att_sec["shell_mode"], "c2a")
            self.assertIsNotNone(att_sec.get("auto_layer_discovery"))

            # Verify disk files written
            self.assertTrue(os.path.isfile(os.path.join(out_auto, "attitude", "value_forest.safetensors")))
            self.assertTrue(os.path.isfile(os.path.join(out_auto, "attitude", "value_forest_config.json")))
            self.assertTrue(os.path.isfile(os.path.join(out_auto, "attitude", "value_forest_lead_anti.safetensors")))
            self.assertTrue(os.path.isfile(os.path.join(out_auto, "attitude", "value_forest_lead_anti_config.json")))

            # Verify load_cartridge_bundle roundtrip restores all MultiLayerValueTreeBank fields
            loaded = load_cartridge_bundle(out_auto)
            self.assertIsNotNone(loaded.slot3_attitude_bank)
            self.assertIsNotNone(loaded.slot3_lead_anti_spec)
            assert loaded.slot3_attitude_bank is not None
            self.assertEqual(loaded.slot3_attitude_bank.cross_tree_mode, "winner_take_most")
            self.assertEqual(loaded.slot3_attitude_bank.max_active_trees, 2)
            self.assertAlmostEqual(loaded.slot3_attitude_bank.outlier_multiplier, 5.0, places=6)
            self.assertAlmostEqual(loaded.slot3_attitude_bank.early_max_delta_ratio or 0.0, 0.32, places=6)
            self.assertEqual(loaded.slot3_attitude_bank.resolved_probe_space(), "full_d")
            self.assertEqual(loaded.slot3_attitude_bank.metadata.get("shell_mode"), "c2a")
            self.assertIsNotNone(loaded.slot3_attitude_bank.metadata.get("auto_layer_discovery"))

            # --- Case B: Explicit --slot3_probe_layers/--slot3_steer_layers ALWAYS overrides auto_layers ---
            out_exp = os.path.join(tmpdir, "card_explicit")
            work_exp = os.path.join(tmpdir, "work_explicit")
            forge_cartridge(
                book=book_path,
                output_dir=out_exp,
                work_dir=work_exp,
                name="ExplicitPrince",
                slots="attitude",
                language="zh",
                backend=smoke_backend,
                model_path=env["model"].name_or_path,
                precision="8bit",
                attitude_pack=env["pack"],
                slot3_auto_layers=True,  # Must be disabled because explicit layers are passed!
                slot3_probe_layers="14",
                slot3_steer_layers="14,16,18",
                slot3_cross_tree_mode="winner_take_most_peak",
                skip_gate=True,
                model=env["model"],
                tokenizer=env["tokenizer"],
            )
            loaded_exp = load_cartridge_bundle(out_exp)
            assert loaded_exp.slot3_attitude_bank is not None
            self.assertEqual(loaded_exp.slot3_attitude_bank.probe_layers, (14,))
            self.assertEqual(loaded_exp.slot3_attitude_bank.steer_layers, (14, 16, 18))
            self.assertEqual(loaded_exp.slot3_attitude_bank.cross_tree_mode, "winner_take_most_peak")
            self.assertIsNone(loaded_exp.slot3_attitude_bank.metadata.get("auto_layer_discovery"))
            with open(os.path.join(out_exp, "manifest.json"), "r", encoding="utf-8") as f:
                m_exp = json.load(f)
            self.assertNotIn("auto_layer_discovery", m_exp["attitude"])
            self.assertEqual(m_exp["attitude"]["cross_tree_mode"], "winner_take_most_peak")

            # --- Case C: Explicit override targeting a linear_attention layer is still HARD REJECTED ---
            qwen35_types = [
                "full_attention" if ((i + 1) % 4 == 0) else "linear_attention"
                for i in range(28)
            ]
            qwen35_model = _DummyArchModel(
                name_or_path="Qwen/Qwen3.5-9B",
                layer_types=qwen35_types,
            )
            with self.assertRaises(ValueError):
                forge_cartridge(
                    book=book_path,
                    output_dir=os.path.join(tmpdir, "card_qwen35_bad"),
                    work_dir=os.path.join(tmpdir, "work_qwen35_bad"),
                    name="BadQwen35",
                    slots="attitude",
                    language="zh",
                    backend=smoke_backend,
                    model_path="Qwen/Qwen3.5-9B",
                    precision="8bit",
                    attitude_pack=env["pack"],
                    slot3_probe_layers="14",  # linear_attention!
                    slot3_steer_layers="14,15,19",
                    skip_gate=True,
                    model=qwen35_model,
                    tokenizer=env["tokenizer"],
                )


if __name__ == "__main__":
    unittest.main()
