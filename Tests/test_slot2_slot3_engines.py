"""
Comprehensive Unit Tests for Phase 1 Cartridge Task 033:
  1. Slot 2 Zero-Synthetic Multi-Topic Engine (`slot2_cognition_task_033.py`)
  2. Slot 3 Zero-SAE ValueForest + `#050 v2` LeadAntiCapitulationSpec (`slot3_attitude_task_033.py`)
  3. `#044/#050 v2` Slot 2 × Slot 3 Decoupled Cohabitation (`cohab_decoupling_task_033.py`)
  4. End-to-End Toy Compilers (`cognition_multitopic_task_033.py` & `value_forest_compiler_task_033.py`)

Runs cleanly in sandbox with zero downloads, zero RuntimeWarnings, and verifies `< 1e-4`
numerical parity across NumPy, PyTorch, and MLX (using real `mlx.core` when Metal/CPU MLX
is available, plus an exact MLX-API NumPy shim to exercise 100% of MLX code paths even in
headless macOS sandboxes without Metal).
"""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipeline.miners.attitude.base import AttitudeDataSlotSpec  # noqa: E402
from pipeline.miners.attitude.schema import (  # noqa: E402
    AttitudeSceneReplyPack,
    SceneReplyPair,
    save_attitude_pack,
)
from pipeline.miners.attitude.value_forest_compiler import (  # noqa: E402
    SCENE_SHELL_CALIBRATION_PAIRS,
    ValueForestAttitudeAssembler,
    build_value_forest_partition,
    calibrate_union_bound_deadzones,
    estimate_scene_shell_basis,
    fit_forest_lead_anti_capitulation_spec,
    is_neutral_anchor_pair,
    load_attitude_compilation_inputs,
    mine_residual_steer_slice,
    orthogonalize_forest_bank,
    sieve_divergent_reactions,
)
from pipeline.miners.book_soul_ledger import BookSoulLedger, BookSoulLedgerEntry  # noqa: E402
from pipeline.miners.cognition_multitopic import (  # noqa: E402
    extract_multilayer_sequences,
    mine_slot2_multitopic_bank,
)
from pipeline.runtime.cohab_decoupling import (  # noqa: E402
    apply_cohab_mode_to_banks,
    compose_decoupled_multi_slot_hooks,
    extract_slot3_layer_basis,
    orthogonalize_slot2_bank_against_slot3,
    scale_value_tree_bank_doses,
    summarize_dynamic_ortho_audit,
    summarize_joint_delta_audit,
)
from pipeline.runtime.gearbox import TurnProbeIsolationSpec  # noqa: E402
from pipeline.runtime.slices import LayerActivationItem  # noqa: E402
from pipeline.runtime.slot2_cognition import (  # noqa: E402
    CARTRIDGE_SLOT2_COGNITION_FORMAT_ID,
    DEFAULT_MODE_A_LAYERS,
    DEFAULT_MODE_B_LAYERS,
    Slot2CognitionBank,
    Slot2CognitionHook,
    Slot2LayerBank,
    Slot2LayerClusterParam,
    _mlx_available,
    agglomerative_average_linkage_cosine,
    build_causal_ema_weight_matrix,
    compile_slot2_cognition_bank,
    compute_global_axis_b,
    compute_topic_score_np,
    fit_literary_shell_basis,
    orthonormalize_columns,
    project_out_orthonormal,
    simulate_causal_ema_sequence_np,
    unit_vector_f64,
)
from pipeline.runtime.slot3_attitude import (  # noqa: E402
    CARTRIDGE_MULTILAYER_VALUE_TREE_FORMAT_ID,
    LeadAntiCapitulationSpec,
    MultiLayerValueTreeBank,
    MultiLayerValueTreeCluster,
    MultiLayerValueTreeHook,
    ResidualSteerSlice,
    ValueForestHook,
    ValueForestNodeSpec,
    ValueForestTopology,
    arbitrate_value_forest_gates,
    export_cartridge_v2_6_attitude_coexistence_spec,
    validate_attitude_v2_6_contract,
)

HAS_REAL_MLX = _mlx_available()


# ---------------------------------------------------------------------------
# Lightweight MLX-API NumPy Shim (exercises MLX branches even without Metal)
# ---------------------------------------------------------------------------


class _FakeMLXArray:
    """Minimal MLX array API wrapper backed by NumPy to test `_apply_mlx` in headless sandbox."""

    def __init__(self, data: np.ndarray, shim: "_FakeMLXModule") -> None:
        self._data = np.asarray(data)
        self._mx_shim = shim

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(self._data.shape)

    @property
    def dtype(self) -> Any:
        return self._data.dtype

    def astype(self, dtype: Any) -> "_FakeMLXArray":
        return _FakeMLXArray(self._data.astype(dtype), self._mx_shim)

    def item(self) -> Any:
        return self._data.item()

    def to_numpy(self) -> np.ndarray:
        return self._data.copy()

    def __getitem__(self, key: Any) -> "_FakeMLXArray":
        return _FakeMLXArray(self._data[key], self._mx_shim)

    def _unwrap(self, other: Any) -> Any:
        return other._data if isinstance(other, _FakeMLXArray) else other

    def __add__(self, other: Any) -> "_FakeMLXArray":
        return _FakeMLXArray(self._data + self._unwrap(other), self._mx_shim)

    def __radd__(self, other: Any) -> "_FakeMLXArray":
        return _FakeMLXArray(self._unwrap(other) + self._data, self._mx_shim)

    def __sub__(self, other: Any) -> "_FakeMLXArray":
        return _FakeMLXArray(self._data - self._unwrap(other), self._mx_shim)

    def __rsub__(self, other: Any) -> "_FakeMLXArray":
        return _FakeMLXArray(self._unwrap(other) - self._data, self._mx_shim)

    def __mul__(self, other: Any) -> "_FakeMLXArray":
        return _FakeMLXArray(self._data * self._unwrap(other), self._mx_shim)

    def __rmul__(self, other: Any) -> "_FakeMLXArray":
        return _FakeMLXArray(self._unwrap(other) * self._data, self._mx_shim)

    def __truediv__(self, other: Any) -> "_FakeMLXArray":
        return _FakeMLXArray(self._data / self._unwrap(other), self._mx_shim)

    def __neg__(self) -> "_FakeMLXArray":
        return _FakeMLXArray(-self._data, self._mx_shim)

    def __gt__(self, other: Any) -> "_FakeMLXArray":
        return _FakeMLXArray(self._data > self._unwrap(other), self._mx_shim)

    def __ge__(self, other: Any) -> "_FakeMLXArray":
        return _FakeMLXArray(self._data >= self._unwrap(other), self._mx_shim)

    def __lt__(self, other: Any) -> "_FakeMLXArray":
        return _FakeMLXArray(self._data < self._unwrap(other), self._mx_shim)

    def __le__(self, other: Any) -> "_FakeMLXArray":
        return _FakeMLXArray(self._data <= self._unwrap(other), self._mx_shim)

    def __and__(self, other: Any) -> "_FakeMLXArray":
        return _FakeMLXArray(self._data & self._unwrap(other), self._mx_shim)

    def __or__(self, other: Any) -> "_FakeMLXArray":
        return _FakeMLXArray(self._data | self._unwrap(other), self._mx_shim)

    def __eq__(self, other: Any) -> "_FakeMLXArray":  # type: ignore[override]
        return _FakeMLXArray(self._data == self._unwrap(other), self._mx_shim)

    def __invert__(self) -> "_FakeMLXArray":
        return _FakeMLXArray(~self._data, self._mx_shim)


class _FakeMLXModule:
    float32 = np.float32
    int32 = np.int32

    def _u(self, x: Any) -> Any:
        return x._data if isinstance(x, _FakeMLXArray) else x

    def array(self, x: Any, dtype: Any = None) -> _FakeMLXArray:
        return _FakeMLXArray(np.asarray(self._u(x), dtype=dtype), self)

    def zeros_like(self, x: _FakeMLXArray) -> _FakeMLXArray:
        return _FakeMLXArray(np.zeros_like(x._data), self)

    def arange(self, n: int, dtype: Any = np.int32) -> _FakeMLXArray:
        return _FakeMLXArray(np.arange(n, dtype=dtype), self)

    def matmul(self, a: Any, b: Any) -> _FakeMLXArray:
        return _FakeMLXArray(np.matmul(self._u(a), self._u(b)), self)

    def transpose(self, a: Any) -> _FakeMLXArray:
        return _FakeMLXArray(np.transpose(self._u(a)), self)

    def reshape(self, a: Any, shape: Tuple[int, ...]) -> _FakeMLXArray:
        return _FakeMLXArray(np.reshape(self._u(a), shape), self)

    def sum(self, a: Any, axis: Any = None, keepdims: bool = False) -> _FakeMLXArray:
        return _FakeMLXArray(np.sum(self._u(a), axis=axis, keepdims=keepdims), self)

    def sqrt(self, a: Any) -> _FakeMLXArray:
        return _FakeMLXArray(np.sqrt(self._u(a)), self)

    def exp(self, a: Any) -> _FakeMLXArray:
        return _FakeMLXArray(np.exp(self._u(a)), self)

    def abs(self, a: Any) -> _FakeMLXArray:
        return _FakeMLXArray(np.abs(self._u(a)), self)

    def maximum(self, a: Any, b: Any) -> _FakeMLXArray:
        return _FakeMLXArray(np.maximum(self._u(a), self._u(b)), self)

    def minimum(self, a: Any, b: Any) -> _FakeMLXArray:
        return _FakeMLXArray(np.minimum(self._u(a), self._u(b)), self)

    def clip(self, a: Any, lo: Any, hi: Any) -> _FakeMLXArray:
        return _FakeMLXArray(np.clip(self._u(a), self._u(lo), self._u(hi)), self)

    def max(self, a: Any, axis: Any = None, keepdims: bool = False) -> _FakeMLXArray:
        return _FakeMLXArray(np.max(self._u(a), axis=axis, keepdims=keepdims), self)

    def min(self, a: Any, axis: Any = None, keepdims: bool = False) -> _FakeMLXArray:
        return _FakeMLXArray(np.min(self._u(a), axis=axis, keepdims=keepdims), self)

    def argmax(self, a: Any, axis: int = -1, keepdims: bool = False) -> _FakeMLXArray:
        return _FakeMLXArray(np.argmax(self._u(a), axis=axis, keepdims=keepdims), self)

    def where(self, cond: Any, a: Any, b: Any) -> _FakeMLXArray:
        return _FakeMLXArray(np.where(self._u(cond), self._u(a), self._u(b)), self)

    def stack(self, seq: Sequence[Any], axis: int = 0) -> _FakeMLXArray:
        return _FakeMLXArray(np.stack([self._u(x) for x in seq], axis=axis), self)

    def broadcast_to(self, a: Any, shape: Tuple[int, ...]) -> _FakeMLXArray:
        return _FakeMLXArray(np.broadcast_to(self._u(a), shape).copy(), self)

    def eval(self, *args: Any) -> None:
        return None


_FAKE_MX = _FakeMLXModule()


def _make_mlx_input(arr_np: np.ndarray) -> Any:
    if HAS_REAL_MLX:
        import mlx.core as mx

        return mx.array(arr_np, dtype=mx.float32)
    return _FAKE_MX.array(arr_np, dtype=np.float32)


def _mlx_output_to_np(x: Any) -> np.ndarray:
    if isinstance(x, _FakeMLXArray):
        return x.to_numpy().astype(np.float32)
    import mlx.core as mx

    mx.eval(x)
    return np.asarray(x, dtype=np.float32)


# ---------------------------------------------------------------------------
# Deterministic Synthetic Builders & Toy Dual-Backend Mock
# ---------------------------------------------------------------------------


def _build_synthetic_slot2_data(d: int = 48, layers: Sequence[int] = (15, 20, 22), seed: int = 123):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    v_lit_true = Q[:, :2]       # literary shell subspace
    b_true = Q[:, 2]            # global stance axis
    topics = [Q[:, 3:5], Q[:, 5:7], Q[:, 7:9]]  # 3 orthogonal topic subspaces
    n_pos_per_topic = 8
    n_neg_per_topic = 4
    n_pos = len(topics) * n_pos_per_topic
    n_neg = len(topics) * n_neg_per_topic

    pos_by_l, neg_by_l, bn_by_l, doff_by_l, wiki_by_l, lit_by_l = {}, {}, {}, {}, {}, {}
    off_seqs_by_l = {}

    for l in layers:
        mu_neu = rng.normal(scale=0.1, size=(d,))
        # Literary shell sits in v_lit_true
        bn = mu_neu + rng.normal(scale=0.05, size=(12, d)) + (rng.normal(loc=2.5, scale=0.2, size=(12, 2)) @ v_lit_true.T)
        lit = mu_neu + rng.normal(scale=0.05, size=(12, d)) + (rng.normal(loc=2.5, scale=0.4, size=(12, 2)) @ v_lit_true.T)
        # Objective off pools have NO topic energy and opposite literary shell
        doff = mu_neu + rng.normal(scale=0.05, size=(16, d)) - (rng.normal(loc=1.5, scale=0.15, size=(16, 2)) @ v_lit_true.T)
        wiki = mu_neu + rng.normal(scale=0.05, size=(12, d)) - (rng.normal(loc=1.5, scale=0.15, size=(12, 2)) @ v_lit_true.T)

        pos_list, neg_list = [], []
        for t_idx, T_mat in enumerate(topics):
            u_local = unit_vector_f64(0.8 * b_true + 0.4 * Q[:, 10 + t_idx])
            for _ in range(n_pos_per_topic):
                tc = rng.uniform(3.0, 4.5, size=(2,))
                vec = mu_neu + (tc @ T_mat.T) + 2.2 * u_local + (rng.normal(loc=2.0, scale=0.2, size=(2,)) @ v_lit_true.T) + rng.normal(scale=0.05, size=(d,))
                pos_list.append(vec)
            for _ in range(n_neg_per_topic):
                tc = rng.uniform(2.5, 3.8, size=(2,))
                vec = mu_neu + (tc @ T_mat.T) - 2.0 * u_local + (rng.normal(loc=2.0, scale=0.2, size=(2,)) @ v_lit_true.T) + rng.normal(scale=0.05, size=(d,))
                neg_list.append(vec)

        pos_by_l[l] = np.stack(pos_list, axis=0)
        neg_by_l[l] = np.stack(neg_list, axis=0)
        bn_by_l[l] = bn
        doff_by_l[l] = doff
        wiki_by_l[l] = wiki
        lit_by_l[l] = lit
        off_seqs_by_l[l] = [
            mu_neu + rng.normal(scale=0.05, size=(10, d)) for _ in range(6)
        ]

    return {
        "d": d,
        "Q": Q,
        "v_lit_true": v_lit_true,
        "b_true": b_true,
        "topics": topics,
        "pos_by_l": pos_by_l,
        "neg_by_l": neg_by_l,
        "bn_by_l": bn_by_l,
        "doff_by_l": doff_by_l,
        "wiki_by_l": wiki_by_l,
        "lit_by_l": lit_by_l,
        "off_seqs_by_l": off_seqs_by_l,
        "pos_is_dialogue": [i % 2 == 0 for i in range(n_pos)],
        "neg_is_dialogue": [i % 2 == 0 for i in range(n_neg)],
    }


def _build_synthetic_slot3_bank(
    d: int = 48,
    probe_layers: Tuple[int, ...] = (20, 22),
    steer_layers: Tuple[int, ...] = (20, 22, 24),
    seed: int = 321,
) -> MultiLayerValueTreeBank:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    d_proj = 12

    # 3-node ValueForest: root c0 (tree 0), child c1 (tree 0), root c2 (tree 1)
    topo = ValueForestTopology(
        nodes=[
            ValueForestNodeSpec(node_id="t0_root", cluster_id=0, tree_id=0, parent_cluster_id=None, depth=0, pair_ids=["p0", "p1"]),
            ValueForestNodeSpec(node_id="t0_child", cluster_id=1, tree_id=0, parent_cluster_id=0, depth=1, pair_ids=["p2", "p3"]),
            ValueForestNodeSpec(node_id="t1_root", cluster_id=2, tree_id=1, parent_cluster_id=None, depth=0, pair_ids=["p4", "p5"]),
        ],
        root_cluster_ids=[0, 2],
    )

    bg_by_l = {l: np.zeros((d,), dtype=np.float32) for l in probe_layers}
    U_by_l = {l: Q[:, :d_proj].astype(np.float32) for l in probe_layers}
    shell_by_l = {l: Q[:, d_proj : d_proj + 2].astype(np.float32) for l in probe_layers}

    clusters: List[MultiLayerValueTreeCluster] = []
    for cid in range(3):
        proto = np.zeros((1, d_proj), dtype=np.float32)
        proto[0, cid] = 1.0
        res_slices: Dict[int, ResidualSteerSlice] = {}
        for l in steer_layers:
            base_idx = 20 + cid * 3
            V_s = Q[:, base_idx : base_idx + 2].T.astype(np.float32)
            V_sup = Q[:, base_idx + 2 : base_idx + 3].T.astype(np.float32)
            res_slices[l] = ResidualSteerSlice(
                layer=l,
                V_steer=V_s,
                target_shifts=np.array([2.5, 1.5], dtype=np.float32),
                neutral_mean_dst=np.zeros((d,), dtype=np.float32),
                alpha_res=0.8,
                max_delta_ratio=0.22,
                V_suppress=V_sup,
                pos_mean_dst=np.zeros((d,), dtype=np.float32),
                pos_safe_radius=np.array([0.2], dtype=np.float32),
                beta_suppress=0.5,
            )
        clusters.append(
            MultiLayerValueTreeCluster(
                cluster_id=cid,
                name=f"c{cid}",
                prototypes_by_layer={l: proto.copy() for l in probe_layers},
                deadzones_src=np.array([0.20], dtype=np.float32),
                scales_src=np.array([0.50], dtype=np.float32),
                reaction_centroid_dst=Q[:, 20 + cid * 3].astype(np.float32),
                residual_slices_by_layer=res_slices,
                pair_ids=[f"p{cid * 2}", f"p{cid * 2 + 1}"],
            )
        )

    lead_spec = LeadAntiCapitulationSpec(
        layers=steer_layers,
        V_anti_by_layer={l: Q[:, 35:37].T.astype(np.float32) for l in steer_layers},
        mu_pos_lead_by_layer={l: np.zeros((d,), dtype=np.float32) for l in steer_layers},
        margin_by_layer={l: np.array([0.1, 0.1], dtype=np.float32) for l in steer_layers},
        gamma_lead=1.35,
        lead_window_tokens=16,
        lead_decay_tokens=8,
        include_prefill_last_token=True,
        max_delta_ratio_by_layer={l: 0.28 for l in steer_layers},
    )

    return MultiLayerValueTreeBank(
        persona_id="toy_prince",
        probe_layers=probe_layers,
        steer_layers=steer_layers,
        d_model=d,
        clusters=clusters,
        bg_mean_probe_by_layer=bg_by_l,
        U_bank_probe_by_layer=U_by_l,
        shell_basis_probe_by_layer=shell_by_l,
        deadzones_bank_src=np.array([0.20, 0.20, 0.20], dtype=np.float32),
        scales_bank_src=np.array([0.50, 0.50, 0.50], dtype=np.float32),
        proto_cluster_map=np.array([0, 1, 2], dtype=np.int32),
        alpha_res_by_layer={l: 0.8 for l in steer_layers},
        max_delta_ratio_by_layer={l: 0.22 for l in steer_layers},
        forest_topology=topo,
        lead_anti_spec=lead_spec,
    )


class _ToyMockTokenizer:
    all_special_ids = [0, 1, 2]
    chat_template = "chatml"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + "<|im_start|>assistant\n"

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        return [10 + (ord(ch) % 200) for ch in str(text)[:24]] or [10, 11, 12]


class _ToyCompilerBackend:
    """Deterministic toy backend emitting structured hidden-state manifolds for end-to-end compiler tests."""

    def __init__(self, d: int = 48, precision: str = "8bit") -> None:
        self.d = d
        self.precision = precision
        self.generate_calls = 0
        rng = np.random.default_rng(777)
        self.Q, _ = np.linalg.qr(rng.normal(size=(d, d)))

    def _embed_text(self, text: str, layer: int) -> np.ndarray:
        s = str(text)
        rng = np.random.default_rng(abs(hash((s, layer))) % (2**31 - 1))
        seq_len = 8
        base = rng.normal(scale=0.05, size=(seq_len, self.d))
        # Assign clear geometric signatures by keyword tags
        if "[TOPIC_A]" in s or "玫瑰" in s:
            base += 3.0 * self.Q[:, 3] + 2.0 * self.Q[:, 0]
        elif "[TOPIC_B]" in s or "数字" in s:
            base += 3.0 * self.Q[:, 5] + 2.0 * self.Q[:, 0]
        elif "[TOPIC_C]" in s or "国王" in s:
            base += 3.0 * self.Q[:, 7] + 2.0 * self.Q[:, 0]
        if "[POS]" in s or "用心" in s:
            base += 2.8 * self.Q[:, 2]
        elif "[NEG]" in s or "占有" in s:
            base -= 2.5 * self.Q[:, 2] + 1.8 * self.Q[:, 12]
        elif "[BASE]" in s:
            base += 0.3 * self.Q[:, 15]
        elif "[NEU]" in s:
            base += 1.5 * self.Q[:, 0]
        else:
            # Objective D_off / wiki
            base -= 1.5 * self.Q[:, 0]
        return base.astype(np.float32)

    def extract_layer_activations(
        self,
        model: Any,
        tokenizer: Any,
        texts: Sequence[str],
        target_layer: int,
        exclude_special_tokens: bool = True,
        pooling: str = "none",
    ) -> List[LayerActivationItem]:
        items: List[LayerActivationItem] = []
        for t in texts:
            hs = self._embed_text(t, int(target_layer))
            items.append(LayerActivationItem(hidden_states=hs, token_ids=list(range(hs.shape[0]))))
        return items

    def generate(self, model: Any, tokenizer: Any, prompt: str, **kwargs: Any) -> str:
        self.generate_calls += 1
        return "[BASE] 这是一个客观平实的日常回答。"


# ---------------------------------------------------------------------------
# 1. Slot 2 Zero-Synthetic Multi-Topic Engine Tests
# ---------------------------------------------------------------------------


class TestSlot2CognitionEngine(unittest.TestCase):
    def test_math_primitives_and_causal_ema_matrix_identity(self) -> None:
        rng = np.random.default_rng(11)
        A = rng.normal(size=(16, 4))
        Q = orthonormalize_columns(A)
        self.assertEqual(Q.shape, (16, 4))
        np.testing.assert_allclose(Q.T @ Q, np.eye(4), atol=1e-12)

        X = rng.normal(size=(10, 16))
        X_orth = project_out_orthonormal(X, Q)
        self.assertLess(float(np.max(np.abs(X_orth @ Q))), 1e-12)

        # Causal EMA matrix vs sequential recurrence (both with and without prev_state)
        seq = rng.normal(size=(12, 8))
        for has_prev in (False, True):
            prev = rng.normal(size=(8,)) if has_prev else None
            ref = simulate_causal_ema_sequence_np(seq, ema_rho=0.25, prev_state=prev)
            W, w_prev = build_causal_ema_weight_matrix(12, 0.25, has_prev=has_prev)
            fast = W @ seq.astype(np.float32) + (w_prev * prev.astype(np.float32)[None, :] if has_prev else 0.0)
            np.testing.assert_allclose(fast, ref, atol=1e-5)

        # Deterministic average-linkage clustering on 3 orthogonal blocks
        U = np.zeros((9, 9), dtype=np.float64)
        for g in range(3):
            for k in range(3):
                U[g * 3 + k, g] = 1.0
        clusters = agglomerative_average_linkage_cosine(U, merge_cosine=0.5)
        self.assertEqual(clusters, [[0, 1, 2], [3, 4, 5], [6, 7, 8]])

    def test_vlit_stripping_and_tier_a_modern_lit_excluded_from_tau(self) -> None:
        data = _build_synthetic_slot2_data(d=48, layers=(15, 20, 22))
        bank_a = compile_slot2_cognition_bank(
            persona_id="lp",
            layers=(15, 20, 22),
            pos_means_by_layer=data["pos_by_l"],
            neg_means_by_layer=data["neg_by_l"],
            book_neutral_by_layer=data["bn_by_l"],
            d_off_objective_by_layer=data["doff_by_l"],
            tier_a_wiki_by_layer=data["wiki_by_l"],
            tier_a_modern_lit_by_layer=data["lit_by_l"],
            off_token_seqs_by_layer=data["off_seqs_by_l"],
            pos_is_dialogue=data["pos_is_dialogue"],
            neg_is_dialogue=data["neg_is_dialogue"],
            lit_shell_rank=2,
            min_clusters=3,
            max_clusters=5,
            min_cluster_size=3,
            bipolar_shrinkage=6.0,
        )
        # Verify V_lit orthogonality on u_stance, b_dir, and P_T
        for l in bank_a.layers:
            lb = bank_a.layer_banks[l]
            self.assertEqual(lb.V_lit.shape, (48, 2))
            self.assertLess(float(np.max(np.abs(lb.b_dir @ lb.V_lit))), 1e-5)
            for c in lb.clusters:
                self.assertLess(float(np.max(np.abs(c.u_stance @ lb.V_lit))), 1e-5)
                self.assertLess(float(np.max(np.abs(c.P_T.T @ lb.V_lit))), 1e-5)
                self.assertTrue(c.diagnostics["tier_a_modern_lit_excluded_from_tau"])

        # HARD REDLINE TEST: Keep V_lit rank=0 so V_lit is identical, and inject huge topic energy
        # into tier_a_modern_lit -> tau MUST remain 100% bit-identical!
        lit_poisoned = {
            l: arr + 50.0 * data["topics"][0][:, 0][None, :]
            for l, arr in data["lit_by_l"].items()
        }
        bank_clean_r0 = compile_slot2_cognition_bank(
            persona_id="lp",
            layers=(20,),
            pos_means_by_layer=data["pos_by_l"],
            neg_means_by_layer=data["neg_by_l"],
            book_neutral_by_layer=data["bn_by_l"],
            d_off_objective_by_layer=data["doff_by_l"],
            tier_a_wiki_by_layer=data["wiki_by_l"],
            tier_a_modern_lit_by_layer=data["lit_by_l"],
            pos_is_dialogue=data["pos_is_dialogue"],
            neg_is_dialogue=data["neg_is_dialogue"],
            lit_shell_rank=0,
            min_clusters=3,
            max_clusters=5,
        )
        bank_poison_r0 = compile_slot2_cognition_bank(
            persona_id="lp",
            layers=(20,),
            pos_means_by_layer=data["pos_by_l"],
            neg_means_by_layer=data["neg_by_l"],
            book_neutral_by_layer=data["bn_by_l"],
            d_off_objective_by_layer=data["doff_by_l"],
            tier_a_wiki_by_layer=data["wiki_by_l"],
            tier_a_modern_lit_by_layer=lit_poisoned,
            pos_is_dialogue=data["pos_is_dialogue"],
            neg_is_dialogue=data["neg_is_dialogue"],
            lit_shell_rank=0,
            min_clusters=3,
            max_clusters=5,
        )
        taus_clean = [c.tau for c in bank_clean_r0.layer_banks[20].clusters]
        taus_poison = [c.tau for c in bank_poison_r0.layer_banks[20].clusters]
        np.testing.assert_allclose(taus_clean, taus_poison, atol=1e-12)

    def test_bipolar_shrinkage_and_zero_softplus_and_safetensors_roundtrip(self) -> None:
        data = _build_synthetic_slot2_data(d=48, layers=(15, 20))
        bank_shrunk = compile_slot2_cognition_bank(
            persona_id="lp_shrunk",
            layers=(15, 20),
            pos_means_by_layer=data["pos_by_l"],
            neg_means_by_layer=data["neg_by_l"],
            book_neutral_by_layer=data["bn_by_l"],
            d_off_objective_by_layer=data["doff_by_l"],
            tier_a_wiki_by_layer=data["wiki_by_l"],
            tier_a_modern_lit_by_layer=data["lit_by_l"],
            pos_is_dialogue=data["pos_is_dialogue"],
            neg_is_dialogue=data["neg_is_dialogue"],
            bipolar_shrinkage=6.0,
        )
        bank_unshrunk = compile_slot2_cognition_bank(
            persona_id="lp_unshrunk",
            layers=(15, 20),
            pos_means_by_layer=data["pos_by_l"],
            neg_means_by_layer=data["neg_by_l"],
            book_neutral_by_layer=data["bn_by_l"],
            d_off_objective_by_layer=data["doff_by_l"],
            tier_a_wiki_by_layer=data["wiki_by_l"],
            tier_a_modern_lit_by_layer=data["lit_by_l"],
            pos_is_dialogue=data["pos_is_dialogue"],
            neg_is_dialogue=data["neg_is_dialogue"],
            bipolar_shrinkage=0.0,
        )
        # Shrunk u_stance should align closer to global b_dir than unshrunk u_stance
        lb_s = bank_shrunk.layer_banks[20]
        lb_u = bank_unshrunk.layer_banks[20]
        cos_s = np.mean([abs(float(np.dot(c.u_stance, lb_s.b_dir))) for c in lb_s.clusters])
        cos_u = np.mean([abs(float(np.dot(c.u_stance, lb_u.b_dir))) for c in lb_u.clusters])
        self.assertGreater(cos_s, cos_u)

        # Verify softplus & b_dec guardrails
        with self.assertRaises(ValueError):
            Slot2CognitionBank(
                persona_id="bad",
                layer_banks=bank_shrunk.layer_banks,
                alpha_by_layer=bank_shrunk.alpha_by_layer,
                softplus_floor=0.01,
            )
        with self.assertRaises(ValueError):
            Slot2CognitionBank(
                persona_id="bad",
                layer_banks=bank_shrunk.layer_banks,
                alpha_by_layer=bank_shrunk.alpha_by_layer,
                apply_b_dec_to_input=True,
            )

        # Lossless safetensors round-trip + exact upstream key verification
        with tempfile.TemporaryDirectory() as tmp:
            st_path, cfg_path = bank_shrunk.save_safetensors(os.path.join(tmp, "slot2.safetensors"))
            with safe_open(st_path, framework="numpy") as f:
                keys = set(f.keys())
            self.assertIn("L15.mu_neu", keys)
            self.assertIn("L15.b_dir", keys)
            self.assertIn("L15.V_lit", keys)
            self.assertIn("L15.c0.P_T", keys)
            self.assertIn("L15.c0.u_stance", keys)
            self.assertIn("L15.c0.v_neg", keys)

            reloaded = Slot2CognitionBank.load_safetensors(st_path)
            self.assertEqual(reloaded.format_id, CARTRIDGE_SLOT2_COGNITION_FORMAT_ID)
            self.assertEqual(reloaded.router_mode, "rel_energy_decoupled")
            self.assertAlmostEqual(reloaded.router_ema_rho, 0.04, places=6)
            for l in bank_shrunk.layers:
                np.testing.assert_allclose(reloaded.layer_banks[l].mu_neu, bank_shrunk.layer_banks[l].mu_neu, atol=0.0)
                np.testing.assert_allclose(reloaded.layer_banks[l].V_lit, bank_shrunk.layer_banks[l].V_lit, atol=0.0)
                for c1, c2 in zip(bank_shrunk.layer_banks[l].clusters, reloaded.layer_banks[l].clusters):
                    np.testing.assert_allclose(c2.P_T, c1.P_T, atol=0.0)
                    np.testing.assert_allclose(c2.u_stance, c1.u_stance, atol=0.0)
                    self.assertAlmostEqual(c2.tau, c1.tau, places=6)

            # Tampered softplus_floor > 0 in config MUST be rejected on load
            with open(cfg_path, "r", encoding="utf-8") as f:
                tampered = json.load(f)
            tampered["softplus_floor"] = 0.05
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(tampered, f)
            with self.assertRaises(ValueError):
                Slot2CognitionBank.load_safetensors(st_path)

    def test_hook_dormant_short_circuit_chunk_invariance_splice_mask_and_tri_backend_parity(self) -> None:
        data = _build_synthetic_slot2_data(d=48, layers=(15, 20))
        bank = compile_slot2_cognition_bank(
            persona_id="lp",
            layers=(15, 20),
            pos_means_by_layer=data["pos_by_l"],
            neg_means_by_layer=data["neg_by_l"],
            book_neutral_by_layer=data["bn_by_l"],
            d_off_objective_by_layer=data["doff_by_l"],
            tier_a_wiki_by_layer=data["wiki_by_l"],
            tier_a_modern_lit_by_layer=data["lit_by_l"],
            pos_is_dialogue=data["pos_is_dialogue"],
            neg_is_dialogue=data["neg_is_dialogue"],
            ema_warmup_tokens=4,
            router_mode="rel_energy_decoupled",
            router_ema_rho=0.04,
            beta_neg=0.1,
        )

        # 1) O(1) Dormant short-circuit on pure objective input
        hook_sc = Slot2CognitionHook(bank)
        h_off = data["doff_by_l"][20][:10].astype(np.float32)[None, :, :]
        out_off = hook_sc.apply_layer(20, h_off)
        self.assertIs(out_off, h_off)  # Exact identity object returned untouched!
        aud_sc = hook_sc.summarize_turn_audit()
        self.assertEqual(aud_sc["total_short_circuits"], 1)

        # 2) Build active prompt with Attention Sinks [0,1], user [2..9), splice_span [9..12), assistant [12..16)
        rng = np.random.default_rng(99)
        N = 16
        iso = TurnProbeIsolationSpec(user_probe_span=(2, 9), splice_span=(9, 12), expected_prefill_tokens=N)
        raw_tids = [1, 2] + [100 + i for i in range(7)] + [150, 151, 152, 153]  # 13 raw tokens + 3 splice = 16
        # Inject strong topic-0 signal on tokens 0..15 so early warmup chunk (0..3) short-circuits
        # while STILL advancing _router_ema!
        T0 = data["topics"][0][:, 0]
        T1 = data["topics"][1][:, 0]
        h_seq = np.zeros((1, N, 48), dtype=np.float32)
        for pos in range(N):
            sig = (8.0 * T0 + 3.0 * T1) if pos < 6 else (8.0 * T1 + 1.0 * T0)
            h_seq[0, pos] = (bank.layer_banks[20].mu_neu + sig + rng.normal(scale=0.1, size=(48,))).astype(np.float32)

        # Single-pass prefill
        hook_full = Slot2CognitionHook(bank, special_token_ids={1, 2})
        hook_full.reset_turn(isolation=iso, token_ids=raw_tids)
        out_full = hook_full.apply_layer(20, h_seq)

        # Verify [0, max(u1, s1)) = [0, 12) (Attention Sinks [0,2), user [2,9), splice [9,12)) has exact 0.0 delta!
        self.assertEqual(float(np.max(np.abs(out_full[0, :2] - h_seq[0, :2]))), 0.0)
        self.assertEqual(float(np.max(np.abs(out_full[0, 2:9] - h_seq[0, 2:9]))), 0.0)
        self.assertEqual(float(np.max(np.abs(out_full[0, 9:12] - h_seq[0, 9:12]))), 0.0)
        # Verify post-user-span assistant tokens [12, 16) actually steered via latched user-span gate!
        self.assertGreater(float(np.max(np.abs(out_full[0, 12:16] - h_seq[0, 12:16]))), 1e-3)

        # Chunked prefill: split into [0..3) (entirely inside warmup -> short-circuits!), [3..10), [10..15), [15..16)
        hook_chunk = Slot2CognitionHook(bank, special_token_ids={1, 2})
        hook_chunk.reset_turn(isolation=iso, token_ids=raw_tids)
        chunks = [h_seq[:, 0:3, :], h_seq[:, 3:10, :], h_seq[:, 10:15, :], h_seq[:, 15:16, :]]
        out_chunks = [hook_chunk.apply_layer(20, c) for c in chunks]
        # Confirm first warmup chunk indeed short-circuited!
        self.assertIs(out_chunks[0], chunks[0])
        out_cat = np.concatenate(out_chunks, axis=1)
        max_chunk_diff = float(np.max(np.abs(out_cat - out_full)))
        self.assertLessEqual(max_chunk_diff, 1e-5)

        # 3) Tri-backend parity: NumPy vs PyTorch vs MLX (< 1e-4)
        hook_pt = Slot2CognitionHook(bank, special_token_ids={1, 2})
        hook_pt.reset_turn(isolation=iso, token_ids=raw_tids)
        out_pt = hook_pt.apply_layer(20, torch.from_numpy(h_seq)).numpy()
        self.assertLess(float(np.max(np.abs(out_pt - out_full))), 1e-4)

        hook_mx = Slot2CognitionHook(bank, special_token_ids={1, 2})
        hook_mx.reset_turn(isolation=iso, token_ids=raw_tids)
        out_mx = _mlx_output_to_np(hook_mx.apply_layer(20, _make_mlx_input(h_seq)))
        self.assertLess(float(np.max(np.abs(out_mx - out_full))), 1e-4)


# ---------------------------------------------------------------------------
# 2. Slot 3 Zero-SAE ValueForest + #050 v2 LeadAntiCapitulationSpec Tests
# ---------------------------------------------------------------------------


class TestSlot3ValueForestEngine(unittest.TestCase):
    def test_otsu_sieve_and_hard_deadzone_iron_law(self) -> None:
        rng = np.random.default_rng(55)
        d = 32
        fmt_dir = unit_vector_f64(rng.normal(size=(d,)))
        val_dir = unit_vector_f64(project_out_orthonormal(rng.normal(size=(d,)), fmt_dir[:, None]))

        recs = []
        # 6 low-divergence neutral pairs sharing strong coherent format_axis_dst
        for i in range(6):
            hb = rng.normal(scale=0.1, size=(d,))
            hp = hb + 0.5 * fmt_dir + rng.normal(scale=0.02, size=(d,))
            recs.append({"pair_id": f"lp_v2_neu_{i:02d}", "h_persona_dst": hp, "h_base_dst": hb, "is_neutral_anchor": True})
        # 10 high-divergence value pairs
        for i in range(10):
            hb = rng.normal(scale=0.1, size=(d,))
            hp = hb + 4.5 * val_dir + 0.5 * fmt_dir + rng.normal(scale=0.05, size=(d,))
            recs.append({"pair_id": f"lp_v2_pos_{i:02d}", "h_persona_dst": hp, "h_base_dst": hb, "is_neutral_anchor": False})

        res = sieve_divergent_reactions(recs)
        self.assertEqual(len(res["divergent_pair_ids"]), 10)
        self.assertEqual(len(res["sieved_neutral_pair_ids"]), 6)
        self.assertIsNotNone(res["format_axis_dst"])
        self.assertGreaterEqual(res["format_axis_coherence"], 0.90)
        self.assertGreater(abs(float(np.dot(res["format_axis_dst"], fmt_dir))), 0.95)

    def test_v2_neutral_anchor_recognition_and_flat_dict_blind_base_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pairs = [
                SceneReplyPair(pair_id="lp_v2_pos_001", scene="场景一", persona_reply="正答一", polarity="positive"),
                SceneReplyPair(pair_id="lp_v2_neu_001", scene="场景二", persona_reply="中性答", polarity="neutral_anchor"),
                SceneReplyPair(pair_id="r1_neu_002", scene="场景三", persona_reply="中性答二", polarity="positive"),
                SceneReplyPair(pair_id="lp_v2_neg_001", scene="场景四", persona_reply="反面答", polarity="negative"),
            ]
            pack = AttitudeSceneReplyPack(pack_id="lp_v2", language="zh", pairs=pairs)
            save_attitude_pack(pack, tmp)
            inv_dir = os.path.join(tmp, "invoker_inputs")
            os.makedirs(inv_dir, exist_ok=True)
            # Flat dict blind_base_replies.json (Cartridge v2 format)
            flat_cache = {
                "lp_v2_pos_001": "平实基座一",
                "lp_v2_neu_001": "平实基座二",
                "r1_neu_002": "平实基座三",
                "lp_v2_neg_001": "平实基座四",
            }
            with open(os.path.join(inv_dir, "blind_base_replies.json"), "w", encoding="utf-8") as f:
                json.dump(flat_cache, f, ensure_ascii=False)

            loaded = load_attitude_compilation_inputs(attitude_pack=tmp, lang="zh")
            self.assertEqual(loaded["counts"]["neutral_anchor"], 2)
            self.assertEqual(loaded["counts"]["positive_only"], 1)
            self.assertEqual(loaded["counts"]["negative_foils"], 1)
            self.assertEqual(loaded["counts"]["with_base_reply"], 4)
            self.assertEqual(loaded["hydrated_from_blind_cache"], 4)
            self.assertTrue(is_neutral_anchor_pair(pairs[1]))
            self.assertTrue(is_neutral_anchor_pair(pairs[2]))

            # Also verify legacy list-cache format {"pairs": [...], "blind_base_replies": [...]}
            list_cache_path = os.path.join(tmp, "legacy_blind.json")
            with open(list_cache_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "pairs": [{"pair_id": "lp_v2_pos_001"}, {"pair_id": "lp_v2_neu_001"}],
                        "blind_base_replies": ["旧基座一", "旧基座二"],
                    },
                    f,
                    ensure_ascii=False,
                )
            loaded2 = load_attitude_compilation_inputs(
                attitude_pack=pack, blind_base_replies_path=list_cache_path, lang="zh"
            )
            self.assertEqual(loaded2["hydrated_from_blind_cache"], 2)

    def test_forest_partition_ancestor_ortho_and_arbitration_tri_backend_parity(self) -> None:
        bank = _build_synthetic_slot3_bank(d=48, probe_layers=(20, 22), steer_layers=(20, 22, 24))
        assert bank.forest_topology is not None

        # Inject deliberate ancestor-child collinearity then verify orthogonalize_forest_bank cleans it (< 1e-6)
        root_v = bank.clusters[0].residual_slices_by_layer[20].V_steer[0]
        child_sl = bank.clusters[1].residual_slices_by_layer[20]
        mixed_v0 = unit_vector_f64(0.6 * root_v + 0.8 * child_sl.V_steer[0]).astype(np.float32)
        mixed_v1 = unit_vector_f64(project_out_orthonormal(child_sl.V_steer[1], mixed_v0[:, None])).astype(np.float32)
        bank.clusters[1].residual_slices_by_layer[20] = ResidualSteerSlice(
            layer=20,
            V_steer=np.stack([mixed_v0, mixed_v1], axis=0),
            target_shifts=child_sl.target_shifts,
            neutral_mean_dst=child_sl.neutral_mean_dst,
        )
        bank_orth, diag = orthogonalize_forest_bank(bank, bank.forest_topology)
        self.assertGreater(diag["max_ancestor_cos_before"], 0.5)
        self.assertLess(diag["max_ancestor_cos_after"], 1e-6)

        ascii_tree = bank_orth.forest_topology.render_value_forest_ascii()
        self.assertIn("ValueForest", ascii_tree)
        self.assertIn("c0", ascii_tree)

        # Arbitration parity across NumPy, PyTorch, MLX (< 1e-5) with override & cascade
        topo_ov = ValueForestTopology(
            nodes=[
                ValueForestNodeSpec(node_id="r0", cluster_id=0, tree_id=0, parent_cluster_id=None, depth=0),
                ValueForestNodeSpec(node_id="ch0", cluster_id=1, tree_id=0, parent_cluster_id=0, depth=1),
                ValueForestNodeSpec(node_id="ov0", cluster_id=2, tree_id=0, parent_cluster_id=0, depth=1, is_override=True),
                ValueForestNodeSpec(node_id="r1", cluster_id=3, tree_id=1, parent_cluster_id=None, depth=0),
                ValueForestNodeSpec(node_id="r2", cluster_id=4, tree_id=2, parent_cluster_id=None, depth=0),
            ],
            root_cluster_ids=[0, 3, 4],
            override_cluster_ids=[2],
        )
        raw_np = np.array(
            [
                [[0.60, 0.70, 0.10, 0.50, 0.20], [0.10, 0.80, 0.85, 0.40, 0.30]],
            ],
            dtype=np.float32,
        )
        g_np = arbitrate_value_forest_gates(raw_np, topology=topo_ov, max_active_trees=2)
        g_pt = arbitrate_value_forest_gates(torch.from_numpy(raw_np), topology=topo_ov, max_active_trees=2).numpy()
        g_mx = _mlx_output_to_np(
            arbitrate_value_forest_gates(_make_mlx_input(raw_np), topology=topo_ov, max_active_trees=2)
        )
        self.assertLess(float(np.max(np.abs(g_pt - g_np))), 1e-5)
        self.assertLess(float(np.max(np.abs(g_mx - g_np))), 1e-5)
        # Token 1: parent r0=0.10 < cascade_floor -> regular child ch0 gated to 0, override ov0 fires!
        self.assertEqual(float(g_np[0, 1, 1]), 0.0)
        self.assertGreater(float(g_np[0, 1, 2]), 0.5)
        # Tree 2 (r2=0.20/0.30) is 3rd tree -> dropped when max_active_trees=2
        self.assertEqual(float(g_np[0, 0, 4]), 0.0)

    def test_turn_probe_isolation_chunked_prefill_token0_and_lead_anti_roundtrip(self) -> None:
        bank = _build_synthetic_slot3_bank(d=48, probe_layers=(20, 22), steer_layers=(20, 22, 24))
        assert bank.lead_anti_spec is not None

        # Round-trip MultiLayerValueTreeBank & LeadAntiCapitulationSpec safetensors
        with tempfile.TemporaryDirectory() as tmp:
            st_vt, _ = bank.save_safetensors(os.path.join(tmp, "value_forest.safetensors"))
            st_la, _ = bank.lead_anti_spec.save_safetensors(os.path.join(tmp, "lead_anti.safetensors"))
            with safe_open(st_vt, framework="numpy") as f:
                vt_keys = set(f.keys())
            for req_k in (
                "deadzones_bank_src",
                "scales_bank_src",
                "proto_cluster_map",
                "bg_mean_probe_l20",
                "U_bank_probe_l20",
                "shell_basis_probe_l20",
                "c0_prototypes_probe_l20",
                "c0_res_l20_V_steer",
                "c0_res_l20_V_suppress",
            ):
                self.assertIn(req_k, vt_keys)
            with safe_open(st_la, framework="numpy") as f:
                la_keys = set(f.keys())
            self.assertIn("l20_V_anti", la_keys)
            self.assertIn("l20_mu_pos_lead", la_keys)
            self.assertIn("l20_margin", la_keys)

            reloaded = MultiLayerValueTreeBank.load_safetensors(st_vt, lead_anti_path=st_la)
            self.assertIsNotNone(reloaded.lead_anti_spec)
            np.testing.assert_allclose(reloaded.deadzones_bank_src, bank.deadzones_bank_src, atol=0.0)
            np.testing.assert_allclose(
                reloaded.lead_anti_spec.V_anti_by_layer[20],
                bank.lead_anti_spec.V_anti_by_layer[20],
                atol=0.0,
            )

        # Build prefill sequence [0..14): sinks [0..2), user [2..8), splice [8..11), assistant [11..14)
        N = 14
        iso = TurnProbeIsolationSpec(user_probe_span=(2, 8), splice_span=(8, 11), expected_prefill_tokens=N)
        u0_dir = bank.U_bank_probe_by_layer[20][:, 0]
        v_anti_dir = bank.lead_anti_spec.V_anti_by_layer[20][0]
        h_prefill = np.zeros((1, N, 48), dtype=np.float32)
        for pos in range(N):
            # Strong cluster-0 signal in user_probe_span & anti-capitulation projection on Token-0 (N-1)
            h_prefill[0, pos] = (3.0 * u0_dir + 2.5 * v_anti_dir).astype(np.float32)
        h_dec1 = (1.0 * u0_dir + 2.5 * v_anti_dir).astype(np.float32)[None, None, :]

        # Single-pass prefill + 1 decode step
        hook_full = ValueForestHook(bank)
        hook_full.set_turn_probe_isolation(iso, steer_prefill_mask_mode="exclude_spliced")
        mods_full = hook_full.make_layer_modifiers()
        out_full_20 = mods_full[20](h_prefill)
        self.assertEqual(hook_full.current_decode_step, 0)
        # Verify splice_span [8..11) and Attention Sinks [0..2) have EXACT 0.0 delta!
        self.assertEqual(float(np.max(np.abs(out_full_20[0, :2] - h_prefill[0, :2]))), 0.0)
        self.assertEqual(float(np.max(np.abs(out_full_20[0, 8:11] - h_prefill[0, 8:11]))), 0.0)
        # Verify Token-0 lead anti-capitulation fired on prefill
        self.assertGreater(hook_full.lead_anti_telemetry()["prefill_token0_fires"], 0)
        # Decode step 1
        out_full_dec1 = mods_full[20](h_dec1)
        self.assertEqual(hook_full.current_decode_step, 1)

        # Chunked prefill ending in a 1-token final chunk [13..14) -> _decode_step MUST remain 0!
        hook_ch = ValueForestHook(bank)
        hook_ch.set_turn_probe_isolation(iso, steer_prefill_mask_mode="exclude_spliced")
        mods_ch = hook_ch.make_layer_modifiers()
        c_outs = []
        for s_i, e_i in ((0, 5), (5, 10), (10, 13), (13, 14)):
            c_outs.append(mods_ch[20](h_prefill[:, s_i:e_i, :]))
            self.assertEqual(hook_ch.current_decode_step, 0)
        out_ch_20 = np.concatenate(c_outs, axis=1)
        self.assertLessEqual(float(np.max(np.abs(out_ch_20 - out_full_20))), 1e-5)

        out_ch_dec1 = mods_ch[20](h_dec1)
        self.assertEqual(hook_ch.current_decode_step, 1)
        self.assertLessEqual(float(np.max(np.abs(out_ch_dec1 - out_full_dec1))), 1e-5)

        # WMT21 / un-isolated run -> prefill_lead_token_mask MUST return None!
        hook_wmt = ValueForestHook(bank)
        self.assertIsNone(hook_wmt.prefill_lead_token_mask(seq_len=14))

        # Tri-backend parity (NumPy vs PyTorch vs MLX < 1e-4)
        hook_pt = ValueForestHook(bank)
        hook_pt.set_turn_probe_isolation(iso)
        out_pt_20 = hook_pt.make_layer_modifiers()[20](torch.from_numpy(h_prefill)).numpy()
        self.assertLess(float(np.max(np.abs(out_pt_20 - out_full_20))), 1e-4)

        hook_mx = ValueForestHook(bank)
        hook_mx.set_turn_probe_isolation(iso)
        out_mx_20 = _mlx_output_to_np(hook_mx.make_layer_modifiers()[20](_make_mlx_input(h_prefill)))
        self.assertLess(float(np.max(np.abs(out_mx_20 - out_full_20))), 1e-4)

    def test_lead_anti_safety_guard_and_v2_6_contract_validator(self) -> None:
        rng = np.random.default_rng(7)
        d = 24
        P = rng.normal(loc=1.0, scale=0.2, size=(10, d))
        B = rng.normal(loc=-1.0, scale=0.2, size=(10, d))
        # shell_rank == 0 MUST trigger #050 v2 safety guard (margin_quantile >= 0.65 & gamma_lead <= 0.90)
        spec_guarded = fit_forest_lead_anti_capitulation_spec(
            layers=(20, 22),
            pos_lead_vecs_by_layer={20: P, 22: P},
            base_lead_vecs_by_layer={20: B, 22: B},
            shell_rank_by_layer={20: 0, 22: 0},
            gamma_lead=1.35,
            margin_quantile=0.50,
        )
        self.assertTrue(spec_guarded.metadata["safety_guard_applied"])
        self.assertLessEqual(spec_guarded.gamma_lead, 0.90)
        self.assertGreaterEqual(spec_guarded.metadata["margin_quantile"], 0.65)

        # Manifest v2.6 export & strict validation redlines
        bank = _build_synthetic_slot3_bank(d=48)
        spec = export_cartridge_v2_6_attitude_coexistence_spec(bank)
        self.assertTrue(validate_attitude_v2_6_contract(spec, precision="8bit")["valid"])

        with self.assertRaises(ValueError):
            validate_attitude_v2_6_contract(spec, precision="4bit")

        bad_sf = copy.deepcopy(spec)
        bad_sf["coexistence_contract"]["softplus_floor"] = 0.02
        with self.assertRaises(ValueError):
            validate_attitude_v2_6_contract(bad_sf)

        bad_pre = copy.deepcopy(spec)
        bad_pre["coexistence_contract"]["forbid_pre_user_soft_tokens"] = False
        with self.assertRaises(ValueError):
            validate_attitude_v2_6_contract(bad_pre)

        bad_mask = copy.deepcopy(spec)
        bad_mask["coexistence_contract"]["steer_prefill_mask_mode"] = "all_tokens"
        with self.assertRaises(ValueError):
            validate_attitude_v2_6_contract(bad_mask)

        bad_bdec = copy.deepcopy(spec)
        bad_bdec["coexistence_contract"]["apply_b_dec_to_input"] = True
        with self.assertRaises(ValueError):
            validate_attitude_v2_6_contract(bad_bdec)


# ---------------------------------------------------------------------------
# 3. Cohab Decoupling (Mode A & Mode B) Tests
# ---------------------------------------------------------------------------


class TestCohabDecoupling(unittest.TestCase):
    def test_mode_a_ortho_dose_scale_and_composed_hooks_tri_backend_parity(self) -> None:
        data = _build_synthetic_slot2_data(d=48, layers=(15, 20, 22))
        s2_bank = compile_slot2_cognition_bank(
            persona_id="lp_s2",
            layers=(15, 20, 22),
            pos_means_by_layer=data["pos_by_l"],
            neg_means_by_layer=data["neg_by_l"],
            book_neutral_by_layer=data["bn_by_l"],
            d_off_objective_by_layer=data["doff_by_l"],
            tier_a_wiki_by_layer=data["wiki_by_l"],
            tier_a_modern_lit_by_layer=data["lit_by_l"],
            pos_is_dialogue=data["pos_is_dialogue"],
            neg_is_dialogue=data["neg_is_dialogue"],
        )
        s3_bank = _build_synthetic_slot3_bank(d=48, probe_layers=(20, 22), steer_layers=(20, 22, 24))

        # Capture originals to prove non-mutation
        orig_u20 = s2_bank.layer_banks[20].clusters[0].u_stance.copy()
        orig_pt20 = s2_bank.layer_banks[20].clusters[0].P_T.copy()
        orig_tau20 = s2_bank.layer_banks[20].clusters[0].tau
        orig_a20 = s3_bank.alpha_res_by_layer[20]

        s2_co, s3_co, contract = apply_cohab_mode_to_banks(
            s2_bank, s3_bank, cohab_mode="mode_a", slot3_res_scale=0.75,
            joint_max_delta_ratio=0.18, early_joint_max_delta_ratio=0.28,
        )
        # Originals untouched
        np.testing.assert_allclose(s2_bank.layer_banks[20].clusters[0].u_stance, orig_u20, atol=0.0)
        self.assertEqual(s3_bank.alpha_res_by_layer[20], orig_a20)
        # Mode A (#048 default: dynamic_active_delta) preserves 100% of Slot 2 u_stance on disk!
        self.assertEqual(contract["shared_layers"], [20, 22])
        self.assertEqual(contract["ortho_strategy"], "dynamic_active_delta")
        self.assertIs(contract["parallel_clean_readout"], True)
        self.assertEqual(contract["dynamic_ortho_mode"], "active_delta")
        self.assertIs(contract["ortho_diag"]["static_amputation"], False)
        np.testing.assert_allclose(s2_co.layer_banks[20].clusters[0].u_stance, orig_u20, atol=0.0)
        # P_T, tau, router_mode, router_ema_rho strictly preserved!
        np.testing.assert_allclose(s2_co.layer_banks[20].clusters[0].P_T, orig_pt20, atol=0.0)
        self.assertEqual(s2_co.layer_banks[20].clusters[0].tau, orig_tau20)
        self.assertEqual(s2_co.router_mode, "rel_energy_decoupled")
        self.assertAlmostEqual(s2_co.router_ema_rho, 0.04, places=6)
        # Slot 3 dose scaled by 0.75
        self.assertAlmostEqual(s3_co.alpha_res_by_layer[20], orig_a20 * 0.75, places=6)

        # Explicit opt-in ortho_strategy="static_union" still achieves < 1e-8 static basis orthogonality
        s2_static, _, contract_static = apply_cohab_mode_to_banks(
            s2_bank,
            s3_bank,
            cohab_mode="mode_a",
            ortho_strategy="static_union",
            slot3_res_scale=0.75,
        )
        self.assertEqual(contract_static["ortho_strategy"], "static_union")
        self.assertLess(contract_static["ortho_diag"]["max_cos_after"], 1e-8)
        self.assertLess(contract_static["ortho_diag"]["max_cos_after_f32"], 1e-6)
        for l in (20, 22):
            B3 = extract_slot3_layer_basis(s3_bank, l)
            for c in s2_static.layer_banks[l].clusters:
                self.assertLess(float(np.max(np.abs(c.u_stance.astype(np.float64) @ B3))), 1e-6)

        # Composed hook order check: slot3 before style MUST raise ValueError
        with self.assertRaises(ValueError):
            compose_decoupled_multi_slot_hooks(order=("slot2", "slot3", "style"))

        # Test composed hooks: non-Token-0 cap <= 0.18, Token-0 cap <= 0.28, spliced_delta == 0.0,
        # and MLX / Torch / NumPy parity < 1e-4!
        N = 12
        iso = TurnProbeIsolationSpec(user_probe_span=(2, 7), splice_span=(7, 9), expected_prefill_tokens=N)
        rng = np.random.default_rng(404)
        h_in = rng.normal(scale=1.0, size=(1, N, 48)).astype(np.float32)
        h_in[:, :, :] += 2.0  # ensure non-trivial norm

        # Synthetic heavy slot modifiers on L20 that leave splice_span [7, 9) untouched
        splice_mask = np.ones((1, N, 1), dtype=np.float32)
        splice_mask[:, 7:9, :] = 0.0
        v_s2 = np.zeros((48,), dtype=np.float32)
        v_s2[0] = 3.5
        v_s3 = np.zeros((48,), dtype=np.float32)
        v_s3[1] = 3.5

        def _make_shift_mod(vec_np: np.ndarray):
            def _m(h: Any) -> Any:
                if type(h).__module__.startswith("torch"):
                    return h + torch.from_numpy(splice_mask * vec_np).to(device=h.device, dtype=h.dtype)
                if hasattr(h, "_mx_shim") or type(h).__module__.startswith("mlx."):
                    mx = h._mx_shim if hasattr(h, "_mx_shim") else __import__("mlx.core", fromlist=["*"])
                    return h + mx.array(splice_mask * vec_np, dtype=h.dtype)
                return h + (splice_mask * vec_np).astype(h.dtype)
            return _m

        token0_mask = np.zeros((N,), dtype=bool)
        token0_mask[N - 1] = True

        def _run_composed(h_val: Any):
            j_aud: Dict[int, Dict[str, Any]] = {}
            d_aud: Dict[int, Dict[str, Any]] = {}
            mods = compose_decoupled_multi_slot_hooks(
                slot2_mods={20: _make_shift_mod(v_s2)},
                style_mods={20: _make_shift_mod(0.2 * v_s2)},
                slot3_mods={20: _make_shift_mod(v_s3)},
                order=("slot2", "style", "slot3"),
                shared_layers=(20,),
                joint_max_delta_ratio=0.18,
                early_joint_max_delta_ratio=0.28,
                step_provider=lambda: 0,
                early_token_mask_provider=lambda seq_len, layer=None: token0_mask,
                joint_audit_by_layer=j_aud,
                dynamic_ortho_mode="slot2_orth_to_slot3",
                dynamic_ortho_audit_by_layer=d_aud,
            )
            return mods[20](h_val), j_aud, d_aud

        out_np, j_aud_np, d_aud_np = _run_composed(h_in)
        out_pt_t, _, _ = _run_composed(torch.from_numpy(h_in))
        out_pt = out_pt_t.numpy()
        out_mx_a, _, _ = _run_composed(_make_mlx_input(h_in))
        out_mx = _mlx_output_to_np(out_mx_a)

        # Tri-backend parity < 1e-4
        self.assertLess(float(np.max(np.abs(out_pt - out_np))), 1e-4)
        self.assertLess(float(np.max(np.abs(out_mx - out_np))), 1e-4)

        # Exact zero delta on splice_span [7, 9)
        self.assertEqual(float(np.max(np.abs(out_np[0, 7:9] - h_in[0, 7:9]))), 0.0)
        # Non-Token-0 positions capped <= 0.18 + 1e-5; Token-0 (N-1) relaxed up to <= 0.28 + 1e-5
        h_norms = np.linalg.norm(h_in[0], axis=-1) + 1e-6
        d_norms = np.linalg.norm(out_np[0] - h_in[0], axis=-1)
        ratios = d_norms / h_norms
        self.assertLessEqual(float(np.max(ratios[: N - 1])), 0.18 + 1e-5)
        self.assertGreater(float(ratios[N - 1]), 0.20)
        self.assertLessEqual(float(ratios[N - 1]), 0.28 + 1e-5)

        j_sum = summarize_joint_delta_audit(j_aud_np)
        d_sum = summarize_dynamic_ortho_audit(d_aud_np)
        self.assertEqual(j_sum["total_calls"], 1)
        self.assertEqual(d_sum["total_calls"], 1)

    def test_mode_b_hard_sep_zero_shared_layers_hot_plug(self) -> None:
        data = _build_synthetic_slot2_data(d=48, layers=(15, 18))
        s2_b = compile_slot2_cognition_bank(
            persona_id="lp_s2_b",
            layers=(15, 18),
            pos_means_by_layer=data["pos_by_l"],
            neg_means_by_layer=data["neg_by_l"],
            book_neutral_by_layer=data["bn_by_l"],
            d_off_objective_by_layer=data["doff_by_l"],
            tier_a_wiki_by_layer=data["wiki_by_l"],
            tier_a_modern_lit_by_layer=data["lit_by_l"],
            pos_is_dialogue=data["pos_is_dialogue"],
            neg_is_dialogue=data["neg_is_dialogue"],
            cluster_layer=18,
        )
        s3_b = _build_synthetic_slot3_bank(d=48, probe_layers=(20, 22), steer_layers=(20, 22, 24))
        s2_out, s3_out, contract = apply_cohab_mode_to_banks(s2_b, s3_b, cohab_mode="mode_b")
        self.assertEqual(contract["cohab_mode"], "mode_b")
        self.assertEqual(contract["shared_layers"], [])
        self.assertEqual(s2_out.layers, (15, 18))

        # Mode B MUST reject overlapping layers
        s3_overlap = _build_synthetic_slot3_bank(d=48, probe_layers=(18, 20), steer_layers=(18, 20))
        with self.assertRaises(ValueError):
            apply_cohab_mode_to_banks(s2_b, s3_overlap, cohab_mode="mode_b")


# ---------------------------------------------------------------------------
# 4. End-to-End Toy Compilers (Slot 2 & Slot 3) + AttitudeDataSlotSpec
# ---------------------------------------------------------------------------


class TestEndToEndToyCompilers(unittest.TestCase):
    def test_mine_slot2_multitopic_bank_from_book_ledger_and_jsonl(self) -> None:
        entries: List[BookSoulLedgerEntry] = []
        tags = ("[TOPIC_A]", "[TOPIC_B]", "[TOPIC_C]")
        for i in range(18):
            t = tags[i % 3]
            entries.append(
                BookSoulLedgerEntry(
                    entry_id=f"lp_v2_pos_{i:03d}",
                    raw_quote=f"{t} [POS] 只有用心灵才能看清玫瑰的珍贵第{i}句。",
                    polarity="positive",
                    evidence_form="dialogue" if i % 2 == 0 else "narrator_commentary",
                    voice_source="little_prince",
                    quote_verified=True,
                    line_range=(i + 1, i + 1),
                    char_span=(i * 30, i * 30 + 20),
                )
            )
        for i in range(9):
            t = tags[i % 3]
            entries.append(
                BookSoulLedgerEntry(
                    entry_id=f"lp_v2_neg_{i:03d}",
                    raw_quote=f"{t} [NEG] 大人们只关心占有与数字账目第{i}句。",
                    polarity="negative",
                    evidence_form="dialogue",
                    voice_source="businessman",
                    quote_verified=True,
                    line_range=(100 + i, 100 + i),
                    char_span=(3000 + i * 30, 3000 + i * 30 + 20),
                )
            )
        for i in range(6):
            entries.append(
                BookSoulLedgerEntry(
                    entry_id=f"lp_v2_neu_{i:03d}",
                    raw_quote=f"[NEU] 沙漠傍晚的风轻轻吹过沙丘第{i}句。",
                    polarity="neutral_anchor",
                    evidence_form="neutral_daily",
                    voice_source="narrator",
                    quote_verified=True,
                    line_range=(200 + i, 200 + i),
                    char_span=(6000 + i * 30, 6000 + i * 30 + 20),
                )
            )

        ledger = BookSoulLedger(ledger_id="toy_lp_ledger", book_title="小王子", entries=entries)
        backend = _ToyCompilerBackend(d=48, precision="8bit")
        tok = _ToyMockTokenizer()

        # Mode A default layers (15, 20, 22)
        bank_a, rep_a = mine_slot2_multitopic_bank(
            backend, None, tok,
            persona_id="toy_lp",
            book_ledger=ledger,
            cohab_mode="mode_a",
            precision="8bit",
            n_wiki=6,
            n_modern_lit=6,
        )
        self.assertEqual(bank_a.layers, DEFAULT_MODE_A_LAYERS)
        self.assertEqual(bank_a.router_mode, "rel_energy_decoupled")
        self.assertAlmostEqual(bank_a.router_ema_rho, 0.04, places=6)
        self.assertTrue(rep_a["eval_disjoint_verified"])
        self.assertTrue(rep_a["tier_a_modern_lit_excluded_from_tau"])

        # Mode B default layers (15, 18) from quotes_jsonl
        with tempfile.TemporaryDirectory() as tmp:
            q_path = os.path.join(tmp, "quotes.jsonl")
            with open(q_path, "w", encoding="utf-8") as f:
                for q in ledger.project_slot2_quotes(profile="all", require_verified=True):
                    f.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")
            bank_b, _ = mine_slot2_multitopic_bank(
                backend, None, tok,
                persona_id="toy_lp_b",
                quotes_jsonl=q_path,
                cohab_mode="mode_b",
                precision="bf16",
                n_wiki=6,
                n_modern_lit=6,
            )
            self.assertEqual(bank_b.layers, DEFAULT_MODE_B_LAYERS)
            self.assertEqual(bank_b.beta_neg, 0.0)

        # 4-bit precision MUST be rejected
        with self.assertRaises(ValueError):
            mine_slot2_multitopic_bank(
                backend, None, tok,
                persona_id="bad_4bit",
                book_ledger=ledger,
                precision="4bit",
            )

    def test_value_forest_attitude_assembler_end_to_end_and_slot_spec(self) -> None:
        # Backward-compat & active v2.6 check for AttitudeDataSlotSpec
        spec_default = AttitudeDataSlotSpec()
        self.assertEqual(spec_default.status, "reserved")
        spec_active = AttitudeDataSlotSpec.active_v2_6()
        self.assertEqual(spec_active.status, "active")
        self.assertEqual(spec_active.carrier_mode, "residual_low_rank")

        pairs: List[SceneReplyPair] = []
        blind_map: Dict[str, str] = {}
        tags = ("[TOPIC_A]", "[TOPIC_B]", "[TOPIC_C]")
        for i in range(15):
            t = tags[i % 3]
            pid = f"lp_v2_pos_{i:03d}"
            pairs.append(
                SceneReplyPair(
                    pair_id=pid,
                    scene=f"{t} 有人问起生活中的珍贵之物第{i}幕",
                    persona_reply=f"{t} [POS] 用心去守护那朵玫瑰第{i}句",
                    polarity="positive",
                    evidence_form="dialogue",
                )
            )
            blind_map[pid] = f"[BASE] 理性衡量性价比第{i}句"
        for i in range(4):
            pid = f"lp_v2_neu_{i:03d}"
            pairs.append(
                SceneReplyPair(
                    pair_id=pid,
                    scene=f"[NEU] 平静的午后散步第{i}幕",
                    persona_reply=f"[NEU] [BASE] 晚风很平静第{i}句",
                    polarity="neutral_anchor",
                    evidence_form="neutral_daily",
                )
            )
            blind_map[pid] = f"[BASE] 晚风很平静第{i}句"
        for i in range(6):
            pid = f"lp_v2_neg_{i:03d}"
            pairs.append(
                SceneReplyPair(
                    pair_id=pid,
                    scene=f"[TOPIC_B] 有人炫耀账本数字第{i}幕",
                    persona_reply=f"[TOPIC_B] [NEG] 我占有五亿颗星星第{i}句",
                    polarity="negative",
                    evidence_form="dialogue",
                )
            )
            blind_map[pid] = f"[BASE] 客观记录资产第{i}句"

        pack = AttitudeSceneReplyPack(pack_id="toy_lp_att_v2", language="zh", pairs=pairs)
        backend = _ToyCompilerBackend(d=48, precision="8bit")
        tok = _ToyMockTokenizer()

        with tempfile.TemporaryDirectory() as tmp:
            save_attitude_pack(pack, tmp)
            inv_dir = os.path.join(tmp, "invoker_inputs")
            os.makedirs(inv_dir, exist_ok=True)
            with open(os.path.join(inv_dir, "blind_base_replies.json"), "w", encoding="utf-8") as f:
                json.dump(blind_map, f, ensure_ascii=False)

            assembler = ValueForestAttitudeAssembler(
                probe_layers=(20, 22),
                steer_layers=(20, 22, 24),
                probe_dim=12,
            )
            res = assembler.compile_attitude_slot(
                recipes=(),
                backend=backend,
                model=None,
                tokenizer=tok,
                sae_by_layer=None,
                persona_id="toy_lp",
                attitude_pack=tmp,
                precision="8bit",
                shell_calibration_pairs=SCENE_SHELL_CALIBRATION_PAIRS[:4],
                min_cluster_size=2,
            )

            # ZERO redundant blind base reply generations when flat-dict cache covered all pairs!
            self.assertEqual(backend.generate_calls, 0)
            self.assertEqual(res["compile_report"]["hydrated_from_blind_cache"], len(pairs))
            self.assertTrue(res["compile_report"]["otsu_sieve"]["sieved_neutral_excluded_from_hard_deadzone"])
            self.assertLess(res["compile_report"]["ancestor_ortho"]["max_ancestor_cos_after"], 1e-6)
            self.assertIsNotNone(res["lead_anti_spec"])
            self.assertTrue(validate_attitude_v2_6_contract(res["manifest_spec"], precision="8bit")["valid"])

            # 4-bit precision MUST be rejected
            with self.assertRaises(ValueError):
                assembler.compile_attitude_slot(
                    recipes=(),
                    backend=backend,
                    model=None,
                    tokenizer=tok,
                    attitude_pack=tmp,
                    precision="4bit",
                )

    def test_torch_nn_module_single_pass_multilayer_capture(self) -> None:
        class _ToyBlock(torch.nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.proj = torch.nn.Linear(d, d, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + 0.1 * self.proj(x)

        class _ToyCausalLM(torch.nn.Module):
            def __init__(self, vocab: int = 256, d: int = 16, n_layers: int = 4) -> None:
                super().__init__()
                self.embed_tokens = torch.nn.Embedding(vocab, d)
                self.layers = torch.nn.ModuleList([_ToyBlock(d) for _ in range(n_layers)])

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                h = self.embed_tokens(input_ids)
                for layer in self.layers:
                    h = layer(h)
                return h

        torch.manual_seed(0)
        model = _ToyCausalLM(vocab=256, d=16, n_layers=4)
        tok = _ToyMockTokenizer()
        seqs_by_l = extract_multilayer_sequences(
            backend=None, model=model, tokenizer=tok,
            texts=["测试文本一", "测试文本二"],
            layers=(1, 3),
        )
        self.assertEqual(sorted(seqs_by_l.keys()), [1, 3])
        self.assertEqual(len(seqs_by_l[1]), 2)
        self.assertEqual(seqs_by_l[1][0].shape[1], 16)
        self.assertEqual(seqs_by_l[3][1].shape[1], 16)


if __name__ == "__main__":
    unittest.main()
