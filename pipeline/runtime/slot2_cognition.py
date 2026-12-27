"""
Zero-Synthetic Multi-Topic Self-Gated Residual Slot 2 (`Cognition`) Engine
(`pipeline/runtime/slot2_cognition.py`).

Implements the `#043 / #046 / #048 / #055` Zero-Synthetic Multi-Topic Slot 2 compiler & dual-backend
(`NumPy` / `MLX` / `PyTorch`) runtime hook, 100% lossless wire-format compatible with
upstream `invoker/orrery/slot2_cognition.py`:
  - Format ID: `cartridge_v2_7_slot2_multitopic_cognition_v1`
  - Pure `float64` mathematical primitives (zero SciPy): two-pass Modified Gram-Schmidt,
    average-linkage cosine clustering, exact lower-triangular causal EMA & causal `uniform_mean` matrices.
  - Strict `#043` literary shell stripping (`V_lit`) where `tier_a_modern_lit` is ONLY used
    to estimate `V_lit` and NEVER enters `mu_raw_obj`, `mu_chat_obj`, `tau`, or `tau_chat`.
  - Strict `#046` decoupled routing (`router_mode="rel_energy_decoupled"`,
    `router_ema_rho=0.04`) + Empirical Bayes bipolar shrinkage (`bipolar_shrinkage=6.0`).
  - Strict `#055` Dual-Center Zeroing (`mu_raw_obj` for raw `WMT21` vs `mu_chat_obj` for chat)
    + **Chat User-Span Causal Mean Latch** (`chat_gate_mode="user_span_causal_mean_latch"`):
    accumulates strictly inside `user_probe_span = [u0, u1)`, latches at `u1`, NEVER lets
    `<|im_end|>`, `splice_span`, `<|im_start|>assistant\\n` Token-0, or Assistant decode tokens
    enter the gate/router accumulator (0% decode EMA drift), and provides instant `O(1)`
    zero-matmul dormant decode short-circuiting.
  - Zero `y_base` synthesis, zero global `softplus_floor`, zero `b_dec` subtraction when
    `apply_b_dec_to_input == False`.
  - Exact chunked-prefill invariance (`max_diff <= 1e-5`) across both Raw Mode and Chat Mode.
"""

from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file as save_safetensors_numpy

from pipeline.runtime.gearbox import TurnProbeIsolationSpec

CARTRIDGE_SLOT2_COGNITION_FORMAT_ID: str = "cartridge_v2_7_slot2_multitopic_cognition_v1"

LEGAL_PARTITION_MODES: Tuple[str, ...] = ("multicluster", "global_single")
LEGAL_GATE_MODES: Tuple[str, ...] = ("causal_ema", "token_local")
LEGAL_SCORE_MODES: Tuple[str, ...] = ("rel_energy", "raw_energy")
LEGAL_ROUTER_MODES: Tuple[str, ...] = ("legacy_gate", "rel_energy_decoupled")
LEGAL_CHAT_GATE_MODES: Tuple[str, ...] = ("user_span_causal_mean_latch", "legacy_continuous_ema")

DEFAULT_MODE_A_LAYERS: Tuple[int, ...] = (15, 20, 22)
DEFAULT_MODE_B_LAYERS: Tuple[int, ...] = (15, 18)
DEFAULT_CLUSTER_LAYER: int = 18

_FORBIDDEN_SOFTPLUS_MODES = frozenset(
    {"softplus", "softplus_floor", "deprecated_softplus", "baseline_deprecated_softplus"}
)


# ---------------------------------------------------------------------------
# Backend Detection Helpers (Zero Eager Framework Imports)
# ---------------------------------------------------------------------------


def _is_mlx_array(x: Any) -> bool:
    return type(x).__module__.startswith("mlx.")


def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch")


def _mlx_available() -> bool:
    """Return True iff `mlx.core` can evaluate arrays (with CPU fallback if Metal is absent)."""
    try:
        import mlx.core as mx
    except Exception:
        return False
    try:
        arr = mx.array([1.0, 2.0], dtype=mx.float32) + 1.0
        mx.eval(arr)
        return True
    except Exception:
        try:
            mx.set_default_device(mx.cpu)
            arr = mx.array([1.0, 2.0], dtype=mx.float32) + 1.0
            mx.eval(arr)
            return True
        except Exception:
            return False


def _validate_no_softplus_or_bdec_config(cfg: Mapping[str, Any], *, owner: str = "Slot2CognitionBank") -> None:
    sf = cfg.get("softplus_floor", 0.0)
    if sf is not None and float(sf) > 0.0:
        raise ValueError(
            f"{owner} strictly forbids softplus_floor > 0 (got softplus_floor={sf})."
        )
    cm = str(cfg.get("clamp_mode") or "").strip().lower()
    if cm in _FORBIDDEN_SOFTPLUS_MODES:
        raise ValueError(
            f"{owner} strictly forbids deprecated softplus clamp_mode='{cm}'."
        )
    if bool(cfg.get("apply_b_dec_to_input", False)):
        raise ValueError(
            f"{owner} requires apply_b_dec_to_input=False for zero-SAE residual steering."
        )


# ---------------------------------------------------------------------------
# Pure float64 Mathematical Primitives (Zero SciPy)
# ---------------------------------------------------------------------------


def unit_vector_f64(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return L2-normalized 1D float64 unit vector (or zero vector if norm <= eps)."""
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    nrm = float(np.linalg.norm(arr))
    if not math.isfinite(nrm) or nrm <= eps:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr / nrm).astype(np.float64, copy=False)


def orthonormalize_columns(
    cols: Union[np.ndarray, Sequence[np.ndarray]],
    eps: float = 1e-10,
) -> np.ndarray:
    """
    Two-pass Modified Gram-Schmidt orthonormalization in `float64`.

    Accepts either a 2D array `[d, r]` or a sequence of 1D/2D column blocks.
    Returns `[d, r_eff]` float64 with orthonormal columns (`Q.T @ Q == I`).
    """
    if isinstance(cols, np.ndarray):
        if cols.ndim == 1:
            mat = cols.astype(np.float64, copy=False)[:, None]
        elif cols.ndim == 2:
            mat = cols.astype(np.float64, copy=False)
        else:
            raise ValueError(f"orthonormalize_columns expects 1D or 2D array, got shape {cols.shape}.")
    else:
        blocks: List[np.ndarray] = []
        d_ref: Optional[int] = None
        for item in cols:
            if item is None:
                continue
            a = np.asarray(item, dtype=np.float64)
            if a.size == 0:
                if a.ndim == 2 and a.shape[0] > 0:
                    d_ref = a.shape[0] if d_ref is None else d_ref
                continue
            if a.ndim == 1:
                a = a[:, None]
            elif a.ndim != 2:
                raise ValueError(f"Column block must be 1D or 2D, got shape {a.shape}.")
            if d_ref is None:
                d_ref = int(a.shape[0])
            elif int(a.shape[0]) != d_ref:
                raise ValueError(f"Column dimension mismatch: {a.shape[0]} != {d_ref}.")
            blocks.append(a)
        if not blocks:
            return np.zeros((d_ref or 0, 0), dtype=np.float64)
        mat = np.concatenate(blocks, axis=1)

    d, r = int(mat.shape[0]), int(mat.shape[1])
    if d == 0 or r == 0:
        return np.zeros((d, 0), dtype=np.float64)

    basis: List[np.ndarray] = []
    for j in range(r):
        v = mat[:, j].copy()
        if not np.all(np.isfinite(v)):
            continue
        # Two-pass Modified Gram-Schmidt for high numerical stability
        for _ in range(2):
            for q in basis:
                v = v - float(np.dot(q, v)) * q
        nrm = float(np.linalg.norm(v))
        if nrm > eps:
            basis.append(v / nrm)

    if not basis:
        return np.zeros((d, 0), dtype=np.float64)
    return np.stack(basis, axis=1).astype(np.float64, copy=False)


def project_out_orthonormal(X: np.ndarray, V: Optional[np.ndarray]) -> np.ndarray:
    """Project vectors `X [..., d]` strictly orthogonal to orthonormal columns `V [d, r]` in `float64`."""
    x64 = np.asarray(X, dtype=np.float64)
    if V is None:
        return x64.copy()
    v64 = np.asarray(V, dtype=np.float64)
    if v64.ndim == 1:
        v64 = v64[:, None]
    if v64.size == 0 or v64.shape[1] == 0:
        return x64.copy()
    return x64 - (x64 @ v64) @ v64.T


def compute_topic_score_np(
    x_c: np.ndarray,
    P_T: np.ndarray,
    score_mode: str = "raw_energy",
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Compute topic subspace energy score in `float64`:
      - `raw_energy`: `||x_c @ P_T||_2`
      - `rel_energy`: `||x_c @ P_T||_2 / (||x_c||_2 + eps)`
    """
    mode = str(score_mode or "raw_energy").strip().lower()
    if mode not in LEGAL_SCORE_MODES:
        raise ValueError(f"Unsupported score_mode '{score_mode}'. Expected one of {LEGAL_SCORE_MODES}.")
    x64 = np.asarray(x_c, dtype=np.float64)
    p64 = np.asarray(P_T, dtype=np.float64)
    if p64.ndim == 1:
        p64 = p64[:, None]
    if p64.size == 0 or p64.shape[1] == 0:
        return np.zeros(x64.shape[:-1], dtype=np.float64)
    proj = x64 @ p64
    raw = np.linalg.norm(proj, axis=-1)
    if mode == "raw_energy":
        return raw
    denom = np.linalg.norm(x64, axis=-1) + float(eps)
    return raw / denom


def simulate_causal_ema_sequence_np(
    seq: np.ndarray,
    ema_rho: float = 0.25,
    prev_state: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Exact causal EMA over sequence axis (`[M, d]` or `[B, M, d]`):
      - If `prev_state is None`: `q[0] = seq[0]`, `q[t] = (1 - rho) * q[t-1] + rho * seq[t]`.
      - If `prev_state is not None`: `q[t] = (1 - rho) * q[t-1] + rho * seq[t]` with `q[-1] = prev_state`.
    """
    rho = float(ema_rho)
    if not (0.0 < rho <= 1.0):
        raise ValueError(f"ema_rho must be in (0, 1], got {ema_rho}.")
    arr = np.asarray(seq, dtype=np.float64)
    squeeze_batch = False
    if arr.ndim == 2:
        arr = arr[None, :, :]
        squeeze_batch = True
    elif arr.ndim != 3:
        raise ValueError(f"simulate_causal_ema_sequence_np expects 2D or 3D array, got {arr.shape}.")

    bsz, seq_len, d = arr.shape
    out = np.empty_like(arr, dtype=np.float64)
    if seq_len == 0:
        return out[0] if squeeze_batch else out

    decay = 1.0 - rho
    if prev_state is None:
        state = arr[:, 0, :].copy()
        out[:, 0, :] = state
        start_t = 1
    else:
        ps = np.asarray(prev_state, dtype=np.float64)
        if ps.ndim == 1:
            ps = np.broadcast_to(ps[None, :], (bsz, d)).copy()
        elif ps.shape != (bsz, d):
            raise ValueError(f"prev_state shape {ps.shape} incompatible with ({bsz}, {d}).")
        state = ps.copy()
        start_t = 0

    for t in range(start_t, seq_len):
        state = decay * state + rho * arr[:, t, :]
        out[:, t, :] = state

    return out[0] if squeeze_batch else out


def build_causal_ema_weight_matrix(
    seq_len: int,
    ema_rho: float,
    has_prev: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct exact lower-triangular causal EMA weight matrix `W [M, M]` and previous-state
    decay vector `w_prev [M, 1]` in `float32` so `q = W @ x + w_prev * prev` matches
    `simulate_causal_ema_sequence_np` identically across chunks.
    """
    m = int(seq_len)
    if m < 0:
        raise ValueError(f"seq_len must be >= 0, got {seq_len}.")
    rho = float(ema_rho)
    if not (0.0 < rho <= 1.0):
        raise ValueError(f"ema_rho must be in (0, 1], got {ema_rho}.")
    if m == 0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0, 1), dtype=np.float32)

    decay = 1.0 - rho
    idx = np.arange(m, dtype=np.int64)
    diff = idx[:, None] - idx[None, :]  # [M, M]
    mask = diff >= 0
    safe_diff = np.where(mask, diff, 0)
    # Compute in float64 then cast to float32 for precision
    powers = np.power(decay, safe_diff.astype(np.float64))
    W = np.where(mask, rho * powers, 0.0)
    if has_prev:
        w_prev = np.power(decay, (idx + 1).astype(np.float64))[:, None]
    else:
        W[:, 0] = np.power(decay, idx.astype(np.float64))
        w_prev = np.zeros((m, 1), dtype=np.float64)
    return W.astype(np.float32), w_prev.astype(np.float32)


def agglomerative_average_linkage_cosine(
    unit_vecs: np.ndarray,
    merge_cosine: float,
) -> List[List[int]]:
    """
    Deterministic pure-NumPy average-linkage (UPGMA) cosine agglomerative clustering
    on row-normalized `unit_vecs [N, d]`.

    Merges the pair `(a, b)` (`a < b`) with highest pairwise average cosine similarity
    until `best_sim < merge_cosine`. Returns clusters sorted by `(-size, min_idx)`.
    """
    vecs = np.asarray(unit_vecs, dtype=np.float64)
    if vecs.ndim != 2:
        raise ValueError(f"unit_vecs must be 2D [N, d], got shape {vecs.shape}.")
    n = int(vecs.shape[0])
    if n == 0:
        return []
    if n == 1:
        return [[0]]

    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    safe_vecs = np.where(norms > 1e-12, vecs / np.maximum(norms, 1e-12), 0.0)
    sim_mat = safe_vecs @ safe_vecs.T  # [N, N]
    np.fill_diagonal(sim_mat, -np.inf)

    clusters: Dict[int, List[int]] = {i: [i] for i in range(n)}
    active_ids: List[int] = list(range(n))
    thresh = float(merge_cosine)

    # Maintain symmetric active similarity matrix keyed by current cluster IDs
    while len(active_ids) > 1:
        sub = sim_mat[np.ix_(active_ids, active_ids)]
        # Strictly upper triangle for deterministic (a < b) tie-breaking
        k_act = len(active_ids)
        tri_r, tri_c = np.triu_indices(k_act, k=1)
        pair_sims = sub[tri_r, tri_c]
        best_flat = int(np.argmax(pair_sims))
        best_sim = float(pair_sims[best_flat])
        if not math.isfinite(best_sim) or best_sim < thresh:
            break

        ia = active_ids[int(tri_r[best_flat])]
        ib = active_ids[int(tri_c[best_flat])]
        if ia > ib:
            ia, ib = ib, ia

        size_a = len(clusters[ia])
        size_b = len(clusters[ib])
        total = size_a + size_b

        # UPGMA update for every other active cluster c
        for ic in active_ids:
            if ic == ia or ic == ib:
                continue
            new_sim = (size_a * sim_mat[ia, ic] + size_b * sim_mat[ib, ic]) / total
            sim_mat[ia, ic] = new_sim
            sim_mat[ic, ia] = new_sim

        clusters[ia].extend(clusters[ib])
        clusters[ia].sort()
        del clusters[ib]
        active_ids.remove(ib)

    result = [sorted(members) for members in clusters.values()]
    result.sort(key=lambda m: (-len(m), m[0]))
    return result


# ---------------------------------------------------------------------------
# Dataclasses & Wire-Format Serialization
# ---------------------------------------------------------------------------


@dataclass
class TopicClusterSpec:
    """Single topic cluster metadata within a `TopicClusterPartition`."""

    cluster_id: int
    name: str
    pos_indices: List[int] = field(default_factory=list)
    neg_indices: List[int] = field(default_factory=list)
    pos_pair_ids: List[str] = field(default_factory=list)
    neg_pair_ids: List[str] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster_id": int(self.cluster_id),
            "name": str(self.name),
            "pos_indices": [int(i) for i in self.pos_indices],
            "neg_indices": [int(i) for i in self.neg_indices],
            "pos_pair_ids": [str(x) for x in self.pos_pair_ids],
            "neg_pair_ids": [str(x) for x in self.neg_pair_ids],
            "diagnostics": dict(self.diagnostics),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TopicClusterSpec":
        return cls(
            cluster_id=int(data["cluster_id"]),
            name=str(data.get("name", f"topic_{int(data['cluster_id'])}")),
            pos_indices=[int(i) for i in data.get("pos_indices", [])],
            neg_indices=[int(i) for i in data.get("neg_indices", [])],
            pos_pair_ids=[str(x) for x in data.get("pos_pair_ids", [])],
            neg_pair_ids=[str(x) for x in data.get("neg_pair_ids", [])],
            diagnostics=dict(data.get("diagnostics") or {}),
        )


@dataclass
class TopicClusterPartition:
    """Unsupervised multi-topic partition of verbatim positive & negative book quotes."""

    partition_mode: str = "multicluster"
    cluster_layer: int = DEFAULT_CLUSTER_LAYER
    merge_cosine: float = 0.35
    center_strength: float = 0.5
    clusters: List[TopicClusterSpec] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.partition_mode = str(self.partition_mode or "multicluster").strip().lower()
        if self.partition_mode not in LEGAL_PARTITION_MODES:
            raise ValueError(
                f"Unsupported partition_mode '{self.partition_mode}'. Expected one of {LEGAL_PARTITION_MODES}."
            )
        self.cluster_layer = int(self.cluster_layer)
        self.merge_cosine = float(self.merge_cosine)
        self.center_strength = float(self.center_strength)
        self.clusters = [
            c if isinstance(c, TopicClusterSpec) else TopicClusterSpec.from_dict(c)
            for c in (self.clusters or [])
        ]
        self.diagnostics = dict(self.diagnostics or {})

    @property
    def num_clusters(self) -> int:
        return len(self.clusters)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "partition_mode": self.partition_mode,
            "cluster_layer": int(self.cluster_layer),
            "merge_cosine": float(self.merge_cosine),
            "center_strength": float(self.center_strength),
            "clusters": [c.to_dict() for c in self.clusters],
            "diagnostics": dict(self.diagnostics),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TopicClusterPartition":
        return cls(
            partition_mode=str(data.get("partition_mode", "multicluster")),
            cluster_layer=int(data.get("cluster_layer", DEFAULT_CLUSTER_LAYER)),
            merge_cosine=float(data.get("merge_cosine", 0.35)),
            center_strength=float(data.get("center_strength", 0.5)),
            clusters=[TopicClusterSpec.from_dict(c) for c in (data.get("clusters") or [])],
            diagnostics=dict(data.get("diagnostics") or {}),
        )


@dataclass
class Slot2LayerClusterParam:
    """Per-layer, per-topic-cluster subspace detector and bipolar stance parameters (`#043/#046/#055`)."""

    cluster_id: int
    P_T: np.ndarray        # [d_model, r_k] float32
    u_stance: np.ndarray   # [d_model] float32
    v_neg: np.ndarray      # [d_model] float32
    tau: float
    sat: float
    target_shift: float
    neg_deadzone: float
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    tau_chat: Optional[float] = None
    sat_chat: Optional[float] = None

    def __post_init__(self) -> None:
        self.cluster_id = int(self.cluster_id)
        self.u_stance = np.ascontiguousarray(self.u_stance, dtype=np.float32).reshape(-1)
        d = int(self.u_stance.shape[0])
        if d <= 0:
            raise ValueError(f"Slot2LayerClusterParam(c={self.cluster_id}).u_stance must be non-empty.")
        self.v_neg = np.ascontiguousarray(self.v_neg, dtype=np.float32).reshape(-1)
        if self.v_neg.shape != (d,):
            raise ValueError(f"v_neg shape {self.v_neg.shape} != ({d},).")
        pt = np.ascontiguousarray(self.P_T, dtype=np.float32)
        if pt.ndim == 1:
            pt = pt.reshape(d, -1)
        if pt.ndim != 2 or pt.shape[0] != d:
            raise ValueError(f"P_T shape {pt.shape} incompatible with d_model={d}.")
        self.P_T = pt
        self.tau = float(self.tau)
        self.sat = float(self.sat)
        if self.sat <= self.tau:
            self.sat = self.tau + 1e-3
        raw_span = max(self.sat - self.tau, 1e-3)
        self.tau_chat = float(self.tau) if self.tau_chat is None else float(self.tau_chat)
        self.sat_chat = (self.tau_chat + raw_span) if self.sat_chat is None else float(self.sat_chat)
        if self.sat_chat <= self.tau_chat:
            self.sat_chat = self.tau_chat + 1e-3
        self.target_shift = float(self.target_shift)
        self.neg_deadzone = float(self.neg_deadzone)
        self.diagnostics = dict(self.diagnostics or {})

    @property
    def d_model(self) -> int:
        return int(self.u_stance.shape[0])

    @property
    def topic_rank(self) -> int:
        return int(self.P_T.shape[1])


@dataclass
class Slot2LayerBank:
    """All Slot 2 multi-topic parameters at a single transformer layer (`#043/#046/#055`)."""

    layer: int
    mu_neu: np.ndarray      # [d_model] float32
    rms: float
    V_lit: np.ndarray       # [d_model, r_lit] float32
    b_dir: np.ndarray       # [d_model] float32
    clusters: List[Slot2LayerClusterParam]
    mu_raw_obj: Optional[np.ndarray] = None   # [d_model] float32 (raw objective baseline center)
    mu_chat_obj: Optional[np.ndarray] = None  # [d_model] float32 (chat user-span baseline center)

    def __post_init__(self) -> None:
        self.layer = int(self.layer)
        self.mu_neu = np.ascontiguousarray(self.mu_neu, dtype=np.float32).reshape(-1)
        d = int(self.mu_neu.shape[0])
        if d <= 0:
            raise ValueError(f"Slot2LayerBank(L{self.layer}).mu_neu must be non-empty.")
        if self.mu_raw_obj is None:
            self.mu_raw_obj = self.mu_neu.copy()
        else:
            self.mu_raw_obj = np.ascontiguousarray(self.mu_raw_obj, dtype=np.float32).reshape(-1)
            if self.mu_raw_obj.shape != (d,):
                raise ValueError(
                    f"Slot2LayerBank(L{self.layer}).mu_raw_obj shape {self.mu_raw_obj.shape} != ({d},)."
                )
        if self.mu_chat_obj is None:
            self.mu_chat_obj = self.mu_raw_obj.copy()
        else:
            self.mu_chat_obj = np.ascontiguousarray(self.mu_chat_obj, dtype=np.float32).reshape(-1)
            if self.mu_chat_obj.shape != (d,):
                raise ValueError(
                    f"Slot2LayerBank(L{self.layer}).mu_chat_obj shape {self.mu_chat_obj.shape} != ({d},)."
                )
        self.rms = float(self.rms)
        if not (math.isfinite(self.rms) and self.rms > 0.0):
            raise ValueError(f"Slot2LayerBank(L{self.layer}).rms must be finite and > 0, got {self.rms}.")
        self.b_dir = np.ascontiguousarray(self.b_dir, dtype=np.float32).reshape(-1)
        if self.b_dir.shape != (d,):
            raise ValueError(f"Slot2LayerBank(L{self.layer}).b_dir shape {self.b_dir.shape} != ({d},).")
        vlit = np.ascontiguousarray(self.V_lit, dtype=np.float32)
        if vlit.size == 0:
            vlit = np.zeros((d, 0), dtype=np.float32)
        elif vlit.ndim == 1:
            vlit = vlit.reshape(d, 1)
        if vlit.ndim != 2 or vlit.shape[0] != d:
            raise ValueError(f"Slot2LayerBank(L{self.layer}).V_lit shape {vlit.shape} incompatible with d={d}.")
        self.V_lit = vlit
        if not self.clusters:
            raise ValueError(f"Slot2LayerBank(L{self.layer}).clusters must be non-empty.")
        for c in self.clusters:
            if c.d_model != d:
                raise ValueError(
                    f"Slot2LayerBank(L{self.layer}) cluster {c.cluster_id} d_model={c.d_model} != {d}."
                )

    @property
    def d_model(self) -> int:
        return int(self.mu_neu.shape[0])

    @property
    def lit_rank(self) -> int:
        return int(self.V_lit.shape[1])


@dataclass
class Slot2CognitionBank:
    """
    Complete multi-layer `#043/#046/#048/#055` Zero-Synthetic Multi-Topic Slot 2 Cognition Bank.

    Locked defaults:
      - `score_mode="raw_energy"`
      - `gate_mode="causal_ema"`, `ema_rho=0.25`, `ema_warmup_tokens=4`
      - `chat_gate_mode="user_span_causal_mean_latch"` (`#055` dual-center + user-span latch)
      - `router_mode="rel_energy_decoupled"`, `router_ema_rho=0.04`
      - `top_k=2`, `beta_neg=0.0`, `max_delta_ratio=0.18`, `deficit_regulated=True`
      - Zero `softplus_floor` (`0.0`), `apply_b_dec_to_input=False`.
    """

    persona_id: str
    layer_banks: Dict[int, Slot2LayerBank]
    alpha_by_layer: Dict[int, float]
    model_repo: str = "Qwen/Qwen3-8B"
    format_id: str = CARTRIDGE_SLOT2_COGNITION_FORMAT_ID
    partition_mode: str = "multicluster"
    cluster_layer: int = DEFAULT_CLUSTER_LAYER
    score_mode: str = "raw_energy"
    gate_mode: str = "causal_ema"
    chat_gate_mode: str = "user_span_causal_mean_latch"
    chat_ref_tokens: float = 1.0
    ema_rho: float = 0.25
    ema_warmup_tokens: int = 4
    router_mode: str = "rel_energy_decoupled"
    router_ema_rho: float = 0.04
    top_k: int = 2
    beta_neg: float = 0.0
    max_delta_ratio: float = 0.18
    deficit_regulated: bool = True
    skip_prefix_positions: int = 2
    apply_b_dec_to_input: bool = False
    softplus_floor: float = 0.0
    partition: Optional[TopicClusterPartition] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.persona_id = str(self.persona_id or "").strip()
        if not self.persona_id:
            raise ValueError("Slot2CognitionBank.persona_id must be non-empty.")
        self.format_id = str(self.format_id or CARTRIDGE_SLOT2_COGNITION_FORMAT_ID).strip()
        if self.format_id != CARTRIDGE_SLOT2_COGNITION_FORMAT_ID:
            raise ValueError(
                f"Unsupported Slot2CognitionBank format_id '{self.format_id}'. "
                f"Expected '{CARTRIDGE_SLOT2_COGNITION_FORMAT_ID}'."
            )
        self.partition_mode = str(self.partition_mode or "multicluster").strip().lower()
        if self.partition_mode not in LEGAL_PARTITION_MODES:
            raise ValueError(f"Unsupported partition_mode '{self.partition_mode}'.")
        self.score_mode = str(self.score_mode or "raw_energy").strip().lower()
        if self.score_mode not in LEGAL_SCORE_MODES:
            raise ValueError(f"Unsupported score_mode '{self.score_mode}'.")
        self.gate_mode = str(self.gate_mode or "causal_ema").strip().lower()
        if self.gate_mode not in LEGAL_GATE_MODES:
            raise ValueError(f"Unsupported gate_mode '{self.gate_mode}'.")
        self.chat_gate_mode = str(self.chat_gate_mode or "user_span_causal_mean_latch").strip().lower()
        if self.chat_gate_mode not in LEGAL_CHAT_GATE_MODES:
            raise ValueError(
                f"Unsupported chat_gate_mode '{self.chat_gate_mode}'. Expected one of {LEGAL_CHAT_GATE_MODES}."
            )
        self.router_mode = str(self.router_mode or "rel_energy_decoupled").strip().lower()
        if self.router_mode not in LEGAL_ROUTER_MODES:
            raise ValueError(f"Unsupported router_mode '{self.router_mode}'.")

        self.ema_rho = float(self.ema_rho)
        self.router_ema_rho = float(self.router_ema_rho)
        if not (0.0 < self.ema_rho <= 1.0):
            raise ValueError(f"ema_rho must be in (0, 1], got {self.ema_rho}.")
        if not (0.0 < self.router_ema_rho <= 1.0):
            raise ValueError(f"router_ema_rho must be in (0, 1], got {self.router_ema_rho}.")
        self.chat_ref_tokens = float(self.chat_ref_tokens)
        if not (math.isfinite(self.chat_ref_tokens) and self.chat_ref_tokens >= 1.0):
            raise ValueError(f"chat_ref_tokens must be finite and >= 1.0, got {self.chat_ref_tokens}.")
        self.ema_warmup_tokens = max(0, int(self.ema_warmup_tokens))
        self.top_k = max(1, int(self.top_k))
        self.beta_neg = float(self.beta_neg)
        self.max_delta_ratio = float(self.max_delta_ratio)
        if not (math.isfinite(self.max_delta_ratio) and self.max_delta_ratio > 0.0):
            raise ValueError(f"max_delta_ratio must be > 0, got {self.max_delta_ratio}.")
        self.deficit_regulated = bool(self.deficit_regulated)
        self.skip_prefix_positions = max(0, int(self.skip_prefix_positions))
        self.cluster_layer = int(self.cluster_layer)

        self.softplus_floor = float(self.softplus_floor)
        if self.softplus_floor > 0.0:
            raise ValueError(
                f"Slot2CognitionBank strictly forbids softplus_floor > 0 (got {self.softplus_floor})."
            )
        self.apply_b_dec_to_input = bool(self.apply_b_dec_to_input)
        if self.apply_b_dec_to_input:
            raise ValueError("Slot2CognitionBank requires apply_b_dec_to_input=False.")

        if not self.layer_banks:
            raise ValueError("Slot2CognitionBank.layer_banks must be non-empty.")
        norm_banks: Dict[int, Slot2LayerBank] = {}
        ref_d: Optional[int] = None
        ref_k: Optional[int] = None
        for k, lb in self.layer_banks.items():
            l_int = int(k)
            if lb.layer != l_int:
                raise ValueError(f"Layer bank key {l_int} mismatches lb.layer={lb.layer}.")
            if ref_d is None:
                ref_d = lb.d_model
                ref_k = len(lb.clusters)
            else:
                if lb.d_model != ref_d:
                    raise ValueError(f"Layer L{l_int} d_model={lb.d_model} != {ref_d}.")
                if len(lb.clusters) != ref_k:
                    raise ValueError(f"Layer L{l_int} num_clusters={len(lb.clusters)} != {ref_k}.")
            norm_banks[l_int] = lb
        self.layer_banks = dict(sorted(norm_banks.items()))

        norm_alpha: Dict[int, float] = {}
        for l_int in self.layer_banks:
            if l_int in self.alpha_by_layer:
                norm_alpha[l_int] = float(self.alpha_by_layer[l_int])
            elif str(l_int) in self.alpha_by_layer:  # type: ignore[operator]
                norm_alpha[l_int] = float(self.alpha_by_layer[str(l_int)])  # type: ignore[index]
            else:
                norm_alpha[l_int] = 0.12
        self.alpha_by_layer = norm_alpha
        self.metadata = dict(self.metadata or {})

    @property
    def layers(self) -> Tuple[int, ...]:
        return tuple(sorted(self.layer_banks.keys()))

    @property
    def d_model(self) -> int:
        first = next(iter(self.layer_banks.values()))
        return first.d_model

    @property
    def num_clusters(self) -> int:
        first = next(iter(self.layer_banks.values()))
        return len(first.clusters)

    def to_config_dict(self) -> Dict[str, Any]:
        layers_cfg: Dict[str, Any] = {}
        for l_int, lb in self.layer_banks.items():
            layers_cfg[str(l_int)] = {
                "layer": int(l_int),
                "rms": float(lb.rms),
                "lit_rank": int(lb.lit_rank),
                "clusters": [
                    {
                        "cluster_id": int(c.cluster_id),
                        "topic_rank": int(c.topic_rank),
                        "tau": float(c.tau),
                        "sat": float(c.sat),
                        "tau_chat": float(c.tau_chat if c.tau_chat is not None else c.tau),
                        "sat_chat": float(c.sat_chat if c.sat_chat is not None else c.sat),
                        "target_shift": float(c.target_shift),
                        "neg_deadzone": float(c.neg_deadzone),
                        "diagnostics": dict(c.diagnostics),
                    }
                    for c in lb.clusters
                ],
            }
        return {
            "format": CARTRIDGE_SLOT2_COGNITION_FORMAT_ID,
            "persona_id": self.persona_id,
            "model_repo": self.model_repo,
            "d_model": int(self.d_model),
            "num_clusters": int(self.num_clusters),
            "layers": [int(l) for l in self.layers],
            "cluster_layer": int(self.cluster_layer),
            "partition_mode": self.partition_mode,
            "alpha_by_layer": {str(l): float(a) for l, a in self.alpha_by_layer.items()},
            "score_mode": self.score_mode,
            "gate_mode": self.gate_mode,
            "chat_gate_mode": self.chat_gate_mode,
            "chat_ref_tokens": float(self.chat_ref_tokens),
            "dual_center_zeroing": True,
            "ema_rho": float(self.ema_rho),
            "ema_warmup_tokens": int(self.ema_warmup_tokens),
            "router_mode": self.router_mode,
            "router_ema_rho": float(self.router_ema_rho),
            "top_k": int(self.top_k),
            "beta_neg": float(self.beta_neg),
            "max_delta_ratio": float(self.max_delta_ratio),
            "deficit_regulated": bool(self.deficit_regulated),
            "skip_prefix_positions": int(self.skip_prefix_positions),
            "apply_b_dec_to_input": False,
            "softplus_floor": 0.0,
            "layer_banks": layers_cfg,
            "partition": self.partition.to_dict() if self.partition is not None else None,
            "metadata": dict(self.metadata),
        }

    def save_safetensors(self, path: str) -> Tuple[str, str]:
        """
        Save weights to `<path>` (`.safetensors`) with exact upstream tensor keys:
          `L{l}.mu_neu`, `L{l}.mu_raw_obj`, `L{l}.mu_chat_obj`, `L{l}.b_dir`, `L{l}.V_lit` (if rank>0),
          `L{l}.c{i}.P_T` (if rank>0), `L{l}.c{i}.u_stance`, `L{l}.c{i}.v_neg`
        plus sibling `<stem>_config.json` and safetensors header metadata fallback.
        """
        st_path = str(path)
        if not st_path.lower().endswith(".safetensors"):
            st_path = st_path + ".safetensors"
        parent = os.path.dirname(os.path.abspath(st_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        stem = st_path[: -len(".safetensors")]
        cfg_path = f"{stem}_config.json"

        tensors: Dict[str, np.ndarray] = {}
        for l_int, lb in self.layer_banks.items():
            tensors[f"L{l_int}.mu_neu"] = np.ascontiguousarray(lb.mu_neu, dtype=np.float32)
            tensors[f"L{l_int}.mu_raw_obj"] = np.ascontiguousarray(
                lb.mu_raw_obj if lb.mu_raw_obj is not None else lb.mu_neu, dtype=np.float32
            )
            tensors[f"L{l_int}.mu_chat_obj"] = np.ascontiguousarray(
                lb.mu_chat_obj if lb.mu_chat_obj is not None else lb.mu_raw_obj, dtype=np.float32
            )
            tensors[f"L{l_int}.b_dir"] = np.ascontiguousarray(lb.b_dir, dtype=np.float32)
            if lb.V_lit.shape[1] > 0:
                tensors[f"L{l_int}.V_lit"] = np.ascontiguousarray(lb.V_lit, dtype=np.float32)
            for c_idx, c in enumerate(lb.clusters):
                if c.P_T.shape[1] > 0:
                    tensors[f"L{l_int}.c{c_idx}.P_T"] = np.ascontiguousarray(c.P_T, dtype=np.float32)
                tensors[f"L{l_int}.c{c_idx}.u_stance"] = np.ascontiguousarray(c.u_stance, dtype=np.float32)
                tensors[f"L{l_int}.c{c_idx}.v_neg"] = np.ascontiguousarray(c.v_neg, dtype=np.float32)

        cfg = self.to_config_dict()
        cfg_json = json.dumps(cfg, ensure_ascii=False)
        save_safetensors_numpy(
            tensors,
            st_path,
            metadata={
                "format": CARTRIDGE_SLOT2_COGNITION_FORMAT_ID,
                "slot2_cognition_config": cfg_json,
            },
        )
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        return st_path, cfg_path

    @classmethod
    def load_safetensors(cls, path: str) -> "Slot2CognitionBank":
        """Load and strictly validate a `Slot2CognitionBank` from `.safetensors` + `_config.json`."""
        st_path = str(path)
        if not os.path.isfile(st_path):
            raise FileNotFoundError(f"Slot2CognitionBank safetensors file not found: {st_path}")

        stem = st_path[: -len(".safetensors")] if st_path.lower().endswith(".safetensors") else st_path
        cfg_path = f"{stem}_config.json"

        tensors: Dict[str, np.ndarray] = {}
        header_meta: Dict[str, str] = {}
        with safe_open(st_path, framework="numpy") as f:
            header_meta = dict(f.metadata() or {})
            for key in f.keys():
                tensors[key] = np.ascontiguousarray(f.get_tensor(key), dtype=np.float32)

        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        elif "slot2_cognition_config" in header_meta:
            cfg = json.loads(header_meta["slot2_cognition_config"])
        else:
            raise FileNotFoundError(
                f"Missing Slot2CognitionBank config JSON at '{cfg_path}' and no embedded metadata."
            )

        fmt = str(cfg.get("format") or "").strip()
        if fmt != CARTRIDGE_SLOT2_COGNITION_FORMAT_ID:
            raise ValueError(
                f"Invalid Slot2CognitionBank format '{fmt}'. "
                f"Expected '{CARTRIDGE_SLOT2_COGNITION_FORMAT_ID}'."
            )
        _validate_no_softplus_or_bdec_config(cfg, owner="Slot2CognitionBank")

        raw_cgm = str(cfg.get("chat_gate_mode", "user_span_causal_mean_latch")).strip().lower()
        if raw_cgm not in LEGAL_CHAT_GATE_MODES:
            raise ValueError(
                f"Unsupported Slot2CognitionBank chat_gate_mode '{raw_cgm}'. "
                f"Expected one of {LEGAL_CHAT_GATE_MODES}."
            )

        d_model = int(cfg["d_model"])
        layer_banks: Dict[int, Slot2LayerBank] = {}
        raw_lbs = cfg.get("layer_banks") or {}
        for l_raw in cfg.get("layers") or sorted(int(k) for k in raw_lbs.keys()):
            l_int = int(l_raw)
            l_cfg = raw_lbs[str(l_int)]
            mu_neu = tensors[f"L{l_int}.mu_neu"]
            mu_raw_key = f"L{l_int}.mu_raw_obj"
            mu_raw_obj = tensors[mu_raw_key] if mu_raw_key in tensors else mu_neu.copy()
            mu_chat_key = f"L{l_int}.mu_chat_obj"
            mu_chat_obj = tensors[mu_chat_key] if mu_chat_key in tensors else mu_raw_obj.copy()
            b_dir = tensors[f"L{l_int}.b_dir"]
            v_lit_key = f"L{l_int}.V_lit"
            V_lit = tensors[v_lit_key] if v_lit_key in tensors else np.zeros((d_model, 0), dtype=np.float32)

            clusters: List[Slot2LayerClusterParam] = []
            for c_idx, c_cfg in enumerate(l_cfg["clusters"]):
                pt_key = f"L{l_int}.c{c_idx}.P_T"
                P_T = tensors[pt_key] if pt_key in tensors else np.zeros((d_model, 0), dtype=np.float32)
                u_stance = tensors[f"L{l_int}.c{c_idx}.u_stance"]
                v_neg = tensors[f"L{l_int}.c{c_idx}.v_neg"]
                tau_v = float(c_cfg["tau"])
                sat_v = float(c_cfg["sat"])
                tau_c = float(c_cfg["tau_chat"]) if c_cfg.get("tau_chat") is not None else tau_v
                sat_c = float(c_cfg["sat_chat"]) if c_cfg.get("sat_chat") is not None else sat_v
                clusters.append(
                    Slot2LayerClusterParam(
                        cluster_id=int(c_cfg["cluster_id"]),
                        P_T=P_T,
                        u_stance=u_stance,
                        v_neg=v_neg,
                        tau=tau_v,
                        sat=sat_v,
                        tau_chat=tau_c,
                        sat_chat=sat_c,
                        target_shift=float(c_cfg["target_shift"]),
                        neg_deadzone=float(c_cfg["neg_deadzone"]),
                        diagnostics=dict(c_cfg.get("diagnostics") or {}),
                    )
                )
            layer_banks[l_int] = Slot2LayerBank(
                layer=l_int,
                mu_neu=mu_neu,
                rms=float(l_cfg["rms"]),
                V_lit=V_lit,
                b_dir=b_dir,
                clusters=clusters,
                mu_raw_obj=mu_raw_obj,
                mu_chat_obj=mu_chat_obj,
            )

        alpha_by_layer = {int(k): float(v) for k, v in (cfg.get("alpha_by_layer") or {}).items()}
        part_raw = cfg.get("partition")
        partition = TopicClusterPartition.from_dict(part_raw) if isinstance(part_raw, Mapping) else None

        return cls(
            persona_id=str(cfg["persona_id"]),
            layer_banks=layer_banks,
            alpha_by_layer=alpha_by_layer,
            model_repo=str(cfg.get("model_repo", "Qwen/Qwen3-8B")),
            format_id=fmt,
            partition_mode=str(cfg.get("partition_mode", "multicluster")),
            cluster_layer=int(cfg.get("cluster_layer", DEFAULT_CLUSTER_LAYER)),
            score_mode=str(cfg.get("score_mode", "raw_energy")),
            gate_mode=str(cfg.get("gate_mode", "causal_ema")),
            chat_gate_mode=raw_cgm,
            chat_ref_tokens=float(cfg.get("chat_ref_tokens", 1.0)),
            ema_rho=float(cfg.get("ema_rho", 0.25)),
            ema_warmup_tokens=int(cfg.get("ema_warmup_tokens", 4)),
            router_mode=str(cfg.get("router_mode", "rel_energy_decoupled")),
            router_ema_rho=float(cfg.get("router_ema_rho", 0.04)),
            top_k=int(cfg.get("top_k", 2)),
            beta_neg=float(cfg.get("beta_neg", 0.0)),
            max_delta_ratio=float(cfg.get("max_delta_ratio", 0.18)),
            deficit_regulated=bool(cfg.get("deficit_regulated", True)),
            skip_prefix_positions=int(cfg.get("skip_prefix_positions", 2)),
            apply_b_dec_to_input=False,
            softplus_floor=0.0,
            partition=partition,
            metadata=dict(cfg.get("metadata") or {}),
        )


# ---------------------------------------------------------------------------
# Compiler Functions (float64 precision, stored float32)
# ---------------------------------------------------------------------------


def _as_2d_f64(arr: Optional[np.ndarray], d_model: Optional[int] = None) -> np.ndarray:
    if arr is None:
        return np.zeros((0, d_model or 0), dtype=np.float64)
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        d = int(a.shape[-1]) if a.ndim >= 2 and a.shape[-1] > 0 else (d_model or 0)
        return np.zeros((0, d), dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2:
        raise ValueError(f"Expected 2D activation matrix [N, d], got shape {a.shape}.")
    return a


def fit_literary_shell_basis(
    book_neutral: np.ndarray,
    tier_a_modern_lit: np.ndarray,
    d_off_objective: np.ndarray,
    tier_a_wiki: np.ndarray,
    lit_shell_rank: int = 2,
) -> np.ndarray:
    """
    Estimate the `V_lit [d, r_lit]` literary prose shell basis (`0 <= lit_shell_rank <= 4`):
      - Rank 1: mean contrast `(book_neutral ∪ tier_a_modern_lit) - (d_off_objective ∪ tier_a_wiki)`
      - Rank 2..r_lit: top residual SVD right singular vectors of centered `tier_a_modern_lit`
        strictly orthogonal to prior columns.
    """
    r_req = int(lit_shell_rank)
    if r_req < 0 or r_req > 4:
        raise ValueError(f"lit_shell_rank must be in [0, 4], got {lit_shell_rank}.")

    bn = _as_2d_f64(book_neutral)
    d = int(bn.shape[1]) if bn.shape[1] > 0 else 0
    ml = _as_2d_f64(tier_a_modern_lit, d_model=d or None)
    d = d or int(ml.shape[1])
    doff = _as_2d_f64(d_off_objective, d_model=d or None)
    d = d or int(doff.shape[1])
    wiki = _as_2d_f64(tier_a_wiki, d_model=d or None)
    d = d or int(wiki.shape[1])

    if r_req == 0 or d == 0:
        return np.zeros((d, 0), dtype=np.float64)

    lit_blocks = [x for x in (bn, ml) if x.shape[0] > 0]
    obj_blocks = [x for x in (doff, wiki) if x.shape[0] > 0]
    cols: List[np.ndarray] = []

    if lit_blocks and obj_blocks:
        lit_all = np.concatenate(lit_blocks, axis=0)
        obj_all = np.concatenate(obj_blocks, axis=0)
        v1 = unit_vector_f64(np.mean(lit_all, axis=0) - np.mean(obj_all, axis=0))
        if np.linalg.norm(v1) > 1e-8:
            cols.append(v1)

    need_more = r_req - len(cols)
    if need_more > 0:
        svd_src = ml if ml.shape[0] >= 2 else (np.concatenate(lit_blocks, axis=0) if lit_blocks else np.zeros((0, d)))
        if svd_src.shape[0] >= 2:
            centered = svd_src - np.mean(svd_src, axis=0, keepdims=True)
            if cols:
                q_prev = orthonormalize_columns(cols)
                centered = project_out_orthonormal(centered, q_prev)
            _, svals, vt = np.linalg.svd(centered, full_matrices=False)
            for j in range(min(need_more, vt.shape[0])):
                if svals[j] > 1e-8:
                    cols.append(vt[j])

    if not cols:
        return np.zeros((d, 0), dtype=np.float64)
    Q = orthonormalize_columns(cols)
    return Q[:, :r_req]


def compute_global_axis_b(
    P: np.ndarray,
    N: np.ndarray,
    pos_is_dialogue: Sequence[bool],
    neg_is_dialogue: Sequence[bool],
    V_lit: Optional[np.ndarray],
) -> np.ndarray:
    """
    Compute dialogue-preferred same-register global polarity axis `b_dir [d]` strictly
    orthogonal to `V_lit`.
    """
    P64 = _as_2d_f64(P)
    d = int(P64.shape[1])
    N64 = _as_2d_f64(N, d_model=d)
    P_c = project_out_orthonormal(P64, V_lit)
    N_c = project_out_orthonormal(N64, V_lit) if N64.shape[0] > 0 else np.zeros((0, d), dtype=np.float64)

    if P_c.shape[0] == 0:
        return np.zeros((d,), dtype=np.float64)
    if N_c.shape[0] == 0:
        return unit_vector_f64(project_out_orthonormal(np.mean(P_c, axis=0), V_lit))

    p_dlg_mask = np.asarray([bool(x) for x in pos_is_dialogue], dtype=bool)
    n_dlg_mask = np.asarray([bool(x) for x in neg_is_dialogue], dtype=bool)
    if p_dlg_mask.shape[0] != P_c.shape[0]:
        p_dlg_mask = np.zeros((P_c.shape[0],), dtype=bool)
    if n_dlg_mask.shape[0] != N_c.shape[0]:
        n_dlg_mask = np.zeros((N_c.shape[0],), dtype=bool)

    has_dlg = bool(np.any(p_dlg_mask) and np.any(n_dlg_mask))
    has_nar = bool(np.any(~p_dlg_mask) and np.any(~n_dlg_mask))

    if has_dlg and has_nar:
        diff_dlg = np.mean(P_c[p_dlg_mask], axis=0) - np.mean(N_c[n_dlg_mask], axis=0)
        diff_nar = np.mean(P_c[~p_dlg_mask], axis=0) - np.mean(N_c[~n_dlg_mask], axis=0)
        w_dlg = float(min(int(np.sum(p_dlg_mask)), int(np.sum(n_dlg_mask))))
        w_nar = 0.5 * float(min(int(np.sum(~p_dlg_mask)), int(np.sum(~n_dlg_mask))))
        raw = (w_dlg * diff_dlg + w_nar * diff_nar) / max(w_dlg + w_nar, 1e-8)
    elif has_dlg:
        raw = np.mean(P_c[p_dlg_mask], axis=0) - np.mean(N_c[n_dlg_mask], axis=0)
    elif has_nar:
        raw = np.mean(P_c[~p_dlg_mask], axis=0) - np.mean(N_c[~n_dlg_mask], axis=0)
    else:
        raw = np.mean(P_c, axis=0) - np.mean(N_c, axis=0)

    return unit_vector_f64(project_out_orthonormal(raw, V_lit))


# [BUG FIX #045/#055 - `mu_neu` Pre-Centering & Adaptive `K` Anti-Mega-Blob Partitioning]
# (1) Problem Fixed: On real `Qwen/Qwen3-8B` (`||mu_neu|| ≈ 87.0` at L20), passing un-centered quote means
#     into `partition_value_quotes_multitopic` with `center_strength=0.5` left `+0.5 * mu_neu` (`||·|| ≈ 43.5`)
#     in every quote vector, inflating all pairwise cosines above `0.75` and collapsing `191 / 213` quotes
#     into a single `K=3` monolith (`191 + 19 + 3`). One rank-4 `P_T` over 191 multi-topic quotes discarded
#     ~73% of topic variance (`mean_pos_score` dropped from `38.9` to `19.7`), and `max_clusters=10` lacked
#     the `#045` `n_all > 120` adaptive ceiling `max(10, min(28, round(n_all / 12)))`.
# (2) Method / Logic Used: Subtract `mu_neu` (when provided) from `P` and `N` prior to `[V_lit, b_dir]`
#     stripping and `center_strength` soft-centering; when `n_all = n_pos + n_neg > 120` and default
#     `max_clusters == 10`, scale `[eff_min_k, eff_max_k]` to `[min(10, round(n_all/30)), min(28, round(n_all/12))]`
#     with `eff_min_size ∈ [3, 5]` and smooth anti-mega-blob scoring (`>35%` cluster dominance penalized).
# (3) Caveats: For `n_all <= 120` or explicit non-default `max_clusters != 10`, the exact legacy bounds and
#     lexicographic score `(in_range, orph_pen, mid_pen, cand_t)` are preserved for 100% unit-test parity.


def partition_value_quotes_multitopic(
    P: np.ndarray,
    N: np.ndarray,
    *,
    V_lit: Optional[np.ndarray],
    b_dir: Optional[np.ndarray],
    mu_neu: Optional[np.ndarray] = None,
    pos_pair_ids: Optional[Sequence[str]] = None,
    neg_pair_ids: Optional[Sequence[str]] = None,
    partition_mode: str = "multicluster",
    cluster_layer: int = DEFAULT_CLUSTER_LAYER,
    center_strength: float = 0.5,
    min_clusters: int = 3,
    max_clusters: int = 10,
    min_cluster_size: int = 3,
    merge_cosine: Optional[float] = None,
) -> TopicClusterPartition:
    """
    Partition positive & negative verbatim book quotes into topic clusters by:
      1. Centering around `mu_neu` (if provided) and stripping `[V_lit, b_dir]`,
      2. Soft-centering by `center_strength` (default `0.5`),
      3. Running deterministic `agglomerative_average_linkage_cosine` with automatic
         threshold sweep into `[min_clusters, max_clusters]` (with `#045` adaptive `K`
         scaling when `n_pos + n_neg > 120`) and orphan attachment,
      4. Assigning each negative quote to its highest-cosine topic cluster centroid.
    """
    mode = str(partition_mode or "multicluster").strip().lower()
    if mode not in LEGAL_PARTITION_MODES:
        raise ValueError(f"Unsupported partition_mode '{partition_mode}'.")

    P64 = _as_2d_f64(P)
    n_pos, d = int(P64.shape[0]), int(P64.shape[1])
    N64 = _as_2d_f64(N, d_model=d)
    n_neg = int(N64.shape[0])
    n_all = n_pos + n_neg

    if mu_neu is not None:
        mu64 = np.asarray(mu_neu, dtype=np.float64).reshape(1, d)
        P64 = P64 - mu64
        if n_neg > 0:
            N64 = N64 - mu64

    p_ids = list(pos_pair_ids) if pos_pair_ids is not None else [f"pos_{i}" for i in range(n_pos)]
    n_ids = list(neg_pair_ids) if neg_pair_ids is not None else [f"neg_{i}" for i in range(n_neg)]

    if mode == "global_single" or n_pos < max(2, int(min_cluster_size)):
        cl = TopicClusterSpec(
            cluster_id=0,
            name="global_single",
            pos_indices=list(range(n_pos)),
            neg_indices=list(range(n_neg)),
            pos_pair_ids=p_ids,
            neg_pair_ids=n_ids,
            diagnostics={"n_pos": n_pos, "n_neg": n_neg},
        )
        return TopicClusterPartition(
            partition_mode=mode,
            cluster_layer=cluster_layer,
            merge_cosine=float(merge_cosine if merge_cosine is not None else 0.0),
            center_strength=float(center_strength),
            clusters=[cl],
            diagnostics={"n_pos": n_pos, "n_neg": n_neg, "orphans_attached": 0},
        )

    Q_strip = orthonormalize_columns([V_lit, b_dir])
    P_clean = project_out_orthonormal(P64, Q_strip)
    N_clean = project_out_orthonormal(N64, Q_strip) if n_neg > 0 else np.zeros((0, d), dtype=np.float64)

    mu_p = np.mean(P_clean, axis=0, keepdims=True)
    cs = float(center_strength)
    P_sc = P_clean - cs * mu_p
    p_norms = np.linalg.norm(P_sc, axis=1, keepdims=True)
    P_unit = np.where(p_norms > 1e-12, P_sc / np.maximum(p_norms, 1e-12), 0.0)

    adaptive_large_scale = (n_all > 120) and (int(max_clusters) == 10)
    if adaptive_large_scale:
        eff_max_k = max(10, min(28, int(round(n_all / 12.0))))
        eff_min_k = max(int(min_clusters), min(10, int(round(n_all / 30.0))))
        eff_max_k = max(eff_min_k, eff_max_k)
        scaled_min_sz = max(int(min_cluster_size), min(5, int(round(n_pos / 50.0))))
        eff_min_size = max(1, min(scaled_min_sz, max(1, n_pos // max(1, eff_min_k))))
    else:
        eff_min_k = max(1, int(min_clusters))
        eff_max_k = max(eff_min_k, int(max_clusters))
        eff_min_size = max(1, min(int(min_cluster_size), max(1, n_pos // max(1, eff_min_k))))

    if merge_cosine is not None:
        chosen_thresh = float(merge_cosine)
        raw_groups = agglomerative_average_linkage_cosine(P_unit, chosen_thresh)
    elif adaptive_large_scale:
        target_mid = 0.5 * (eff_min_k + eff_max_k)
        best_large: Optional[Tuple[int, float, float, List[List[int]]]] = None
        for cand_t in np.linspace(0.85, 0.05, 81):
            groups = agglomerative_average_linkage_cosine(P_unit, float(cand_t))
            valid = [g for g in groups if len(g) >= eff_min_size]
            n_val = len(valid)
            n_orph = sum(len(g) for g in groups if len(g) < eff_min_size)
            in_range = 1 if (eff_min_k <= n_val <= eff_max_k) else 0
            max_grp_frac = float(max((len(g) for g in valid), default=n_pos)) / max(1, n_pos)
            balance_score = (
                -abs(float(n_val) - target_mid) / max(1.0, target_mid)
                - 1.5 * (float(n_orph) / max(1, n_pos))
                - 3.0 * max(0.0, max_grp_frac - 0.35)
            )
            cand_large = (in_range, round(balance_score, 6), float(cand_t))
            if best_large is None or cand_large > best_large[:3]:
                best_large = (in_range, round(balance_score, 6), float(cand_t), groups)
        assert best_large is not None
        chosen_thresh = best_large[2]
        raw_groups = best_large[3]
    else:
        target_mid = 0.5 * (eff_min_k + eff_max_k)
        best_choice: Optional[Tuple[int, float, float, float, List[List[int]]]] = None
        for cand_t in np.linspace(0.75, 0.05, 71):
            groups = agglomerative_average_linkage_cosine(P_unit, float(cand_t))
            valid = [g for g in groups if len(g) >= eff_min_size]
            n_val = len(valid)
            n_orph = sum(len(g) for g in groups if len(g) < eff_min_size)
            in_range = 1 if (eff_min_k <= n_val <= eff_max_k) else 0
            orph_pen = -float(n_orph) / max(1, n_pos)
            mid_pen = -abs(float(n_val) - target_mid)
            cand_score = (in_range, orph_pen, mid_pen, float(cand_t))
            if best_choice is None or cand_score > best_choice[:4]:
                best_choice = (in_range, orph_pen, mid_pen, float(cand_t), groups)
        assert best_choice is not None
        chosen_thresh = best_choice[3]
        raw_groups = best_choice[4]

    valid_groups = [list(g) for g in raw_groups if len(g) >= eff_min_size]
    orphan_indices = [idx for g in raw_groups if len(g) < eff_min_size for idx in g]

    if not valid_groups:
        valid_groups = [list(range(n_pos))]
        orphan_indices = []

    if len(valid_groups) > eff_max_k:
        valid_groups.sort(key=lambda g: (-len(g), g[0]))
        overflow = valid_groups[eff_max_k:]
        valid_groups = valid_groups[:eff_max_k]
        for g in overflow:
            orphan_indices.extend(g)

    def _centroids(groups: List[List[int]]) -> np.ndarray:
        cents = []
        for g in groups:
            cents.append(unit_vector_f64(np.mean(P_unit[g], axis=0)))
        return np.stack(cents, axis=0)

    orphans_attached = len(orphan_indices)
    if orphan_indices:
        cents = _centroids(valid_groups)
        for oi in sorted(orphan_indices):
            sims = cents @ P_unit[oi]
            best_c = int(np.argmax(sims))
            valid_groups[best_c].append(oi)
        for g in valid_groups:
            g.sort()

    valid_groups.sort(key=lambda g: (-len(g), g[0]))
    final_cents = _centroids(valid_groups)

    neg_by_cluster: List[List[int]] = [[] for _ in valid_groups]
    if n_neg > 0:
        N_sc = N_clean - cs * mu_p
        n_norms = np.linalg.norm(N_sc, axis=1, keepdims=True)
        N_unit = np.where(n_norms > 1e-12, N_sc / np.maximum(n_norms, 1e-12), 0.0)
        sim_neg = N_unit @ final_cents.T
        for ni in range(n_neg):
            best_c = int(np.argmax(sim_neg[ni]))
            neg_by_cluster[best_c].append(ni)

    specs: List[TopicClusterSpec] = []
    for cid, p_grp in enumerate(valid_groups):
        n_grp = neg_by_cluster[cid]
        specs.append(
            TopicClusterSpec(
                cluster_id=cid,
                name=f"topic_{cid}",
                pos_indices=p_grp,
                neg_indices=n_grp,
                pos_pair_ids=[p_ids[i] for i in p_grp],
                neg_pair_ids=[n_ids[i] for i in n_grp],
                diagnostics={"n_pos": len(p_grp), "n_neg": len(n_grp)},
            )
        )

    return TopicClusterPartition(
        partition_mode=mode,
        cluster_layer=cluster_layer,
        merge_cosine=chosen_thresh,
        center_strength=cs,
        clusters=specs,
        diagnostics={
            "n_pos": n_pos,
            "n_neg": n_neg,
            "num_clusters": len(specs),
            "orphans_attached": orphans_attached,
        },
    )


# [BUG FIX / UPGRADE #055 - Dual-Center Zeroing (`mu_raw_obj` vs `mu_chat_obj`) & Chat Deadzone Calibration]
# (1) Problem Fixed: Chat-templated prompts (`<|im_start|>user\n...`) carry a massive systematic residual
#     offset `Δ_chat` relative to raw book/wiki text, AND the trailing `<|im_end|>\n<|im_start|>assistant\n`
#     Assistant Token-0 produces extreme topic-projection spikes (`835.76` at L20, `1008.33` at L22 on Qwen3-8B).
#     Using a single raw center `mu_neu` either false-fired on `story_tech` chat prompts (if chat seqs were omitted
#     from `tau`) or blew `tau` up to `~1000` (if full chat seqs including Assistant Token-0 were fed into `tau`).
# (2) Method / Logic Used:
#     - Calibrate two domain-specific objective zero-centers per layer: `mu_raw_obj` (from `D_off ∪ Wiki`) for
#       un-isolated raw text (`WMT21`) paired with raw EMA deadzone `(tau, sat)`, and `mu_chat_obj` (from clean
#       `[u0:u1)` user-span objective chat activations) paired with causal `uniform_mean` prefix deadzone
#       `(tau_chat, sat_chat)`.
#     - Enforce the `#043` hard redline: `tier_a_modern_lit` is strictly excluded from `mu_raw_obj`, `mu_chat_obj`,
#       `tau`, and `tau_chat`.
# (3) Caveats for Subsequent Development:
#     - Always slice chat calibration token sequences strictly to `user_probe_span = [u0:u1)` (excluding
#       `<|im_end|>` and `<|im_start|>assistant\n`) so `mu_chat_obj` and `tau_chat` align 1:1 with runtime Chat Mode.


def compile_slot2_cognition_bank(
    *,
    persona_id: str,
    layers: Sequence[int],
    pos_means_by_layer: Mapping[int, np.ndarray],
    neg_means_by_layer: Mapping[int, np.ndarray],
    book_neutral_by_layer: Mapping[int, np.ndarray],
    d_off_objective_by_layer: Mapping[int, np.ndarray],
    tier_a_wiki_by_layer: Mapping[int, np.ndarray],
    tier_a_modern_lit_by_layer: Mapping[int, np.ndarray],
    pos_is_dialogue: Sequence[bool],
    neg_is_dialogue: Sequence[bool],
    pos_pair_ids: Optional[Sequence[str]] = None,
    neg_pair_ids: Optional[Sequence[str]] = None,
    extra_off_means_by_layer: Optional[Mapping[int, np.ndarray]] = None,
    off_token_seqs_by_layer: Optional[Mapping[int, Sequence[np.ndarray]]] = None,
    chat_off_means_by_layer: Optional[Mapping[int, np.ndarray]] = None,
    chat_off_token_seqs_by_layer: Optional[Mapping[int, Sequence[np.ndarray]]] = None,
    chat_gate_mode: str = "user_span_causal_mean_latch",
    chat_seqs_already_user_sliced: bool = True,
    chat_ref_tokens: Optional[float] = None,
    neutral_rms_by_layer: Optional[Mapping[int, float]] = None,
    cluster_layer: Optional[int] = None,
    partition: Optional[TopicClusterPartition] = None,
    partition_mode: str = "multicluster",
    lit_shell_rank: int = 2,
    topic_rank: int = 4,
    alpha_by_layer: Optional[Mapping[int, float]] = None,
    score_mode: str = "raw_energy",
    gate_mode: str = "causal_ema",
    ema_rho: float = 0.25,
    ema_warmup_tokens: int = 4,
    router_mode: str = "rel_energy_decoupled",
    router_ema_rho: float = 0.04,
    top_k: int = 2,
    beta_neg: float = 0.0,
    max_delta_ratio: float = 0.18,
    deficit_regulated: bool = True,
    bipolar_shrinkage: float = 6.0,
    deadzone_margin: Optional[float] = None,
    min_clusters: int = 3,
    max_clusters: int = 10,
    min_cluster_size: int = 3,
    merge_cosine: Optional[float] = None,
    center_strength: float = 0.5,
    skip_prefix_positions: int = 2,
    model_repo: str = "Qwen/Qwen3-8B",
    metadata: Optional[Dict[str, Any]] = None,
) -> Slot2CognitionBank:
    """
    Compile a multi-layer `#043/#046/#048/#055` Zero-Synthetic Multi-Topic Slot 2 Cognition Bank
    entirely in `float64` precision (stored as `float32`).

    HARD REDLINE:
      `tier_a_modern_lit_by_layer` is ONLY used inside `fit_literary_shell_basis` to
      estimate `V_lit` and MUST NEVER enter `mu_raw_obj`, `mu_chat_obj`, `tau`, or `tau_chat`!
    """
    layer_list = sorted({int(l) for l in layers})
    if not layer_list:
        raise ValueError("compile_slot2_cognition_bank requires at least one layer.")
    if float(bipolar_shrinkage) < 0.0:
        raise ValueError(f"bipolar_shrinkage must be >= 0.0, got {bipolar_shrinkage}.")
    s_mode = str(score_mode or "raw_energy").strip().lower()
    g_mode = str(gate_mode or "causal_ema").strip().lower()
    cg_mode = str(chat_gate_mode or "user_span_causal_mean_latch").strip().lower()
    r_mode = str(router_mode or "rel_energy_decoupled").strip().lower()
    if s_mode not in LEGAL_SCORE_MODES:
        raise ValueError(f"Unsupported score_mode '{score_mode}'.")
    if g_mode not in LEGAL_GATE_MODES:
        raise ValueError(f"Unsupported gate_mode '{gate_mode}'.")
    if cg_mode not in LEGAL_CHAT_GATE_MODES:
        raise ValueError(f"Unsupported chat_gate_mode '{chat_gate_mode}'. Expected one of {LEGAL_CHAT_GATE_MODES}.")
    if r_mode not in LEGAL_ROUTER_MODES:
        raise ValueError(f"Unsupported router_mode '{router_mode}'.")

    if cluster_layer is None:
        eff_cl_layer = DEFAULT_CLUSTER_LAYER if DEFAULT_CLUSTER_LAYER in pos_means_by_layer else layer_list[len(layer_list) // 2]
    else:
        eff_cl_layer = int(cluster_layer)

    all_fit_layers = sorted(set(layer_list) | {eff_cl_layer})
    v_lit_by_layer: Dict[int, np.ndarray] = {}
    b_dir_by_layer: Dict[int, np.ndarray] = {}
    for l_int in all_fit_layers:
        V_l = fit_literary_shell_basis(
            book_neutral_by_layer[l_int],
            tier_a_modern_lit_by_layer.get(l_int, np.zeros((0, 0), dtype=np.float64)),
            d_off_objective_by_layer[l_int],
            tier_a_wiki_by_layer.get(l_int, np.zeros((0, 0), dtype=np.float64)),
            lit_shell_rank=lit_shell_rank,
        )
        v_lit_by_layer[l_int] = V_l
        b_dir_by_layer[l_int] = compute_global_axis_b(
            pos_means_by_layer[l_int],
            neg_means_by_layer.get(l_int, np.zeros((0, 0), dtype=np.float64)),
            pos_is_dialogue,
            neg_is_dialogue,
            V_l,
        )

    if partition is None:
        d_cl = int(_as_2d_f64(pos_means_by_layer[eff_cl_layer]).shape[1])
        bn_cl = _as_2d_f64(book_neutral_by_layer.get(eff_cl_layer), d_model=d_cl)
        doff_cl = _as_2d_f64(d_off_objective_by_layer.get(eff_cl_layer), d_model=d_cl)
        neu_ref_cl = bn_cl if bn_cl.shape[0] > 0 else doff_cl
        mu_neu_cl = np.mean(neu_ref_cl, axis=0) if neu_ref_cl.shape[0] > 0 else None
        partition = partition_value_quotes_multitopic(
            pos_means_by_layer[eff_cl_layer],
            neg_means_by_layer.get(eff_cl_layer, np.zeros((0, 0), dtype=np.float64)),
            V_lit=v_lit_by_layer[eff_cl_layer],
            b_dir=b_dir_by_layer[eff_cl_layer],
            mu_neu=mu_neu_cl,
            pos_pair_ids=pos_pair_ids,
            neg_pair_ids=neg_pair_ids,
            partition_mode=partition_mode,
            cluster_layer=eff_cl_layer,
            center_strength=center_strength,
            min_clusters=min_clusters,
            max_clusters=max_clusters,
            min_cluster_size=min_cluster_size,
            merge_cosine=merge_cosine,
        )

    K = partition.num_clusters
    if deadzone_margin is not None:
        eff_margin = float(deadzone_margin)
    elif s_mode == "raw_energy":
        eff_margin = 0.5 if K <= 10 else min(2.2, round(0.5 + 0.15 * (K - 10), 4))
    else:
        eff_margin = 0.05

    p_dlg_flags = [bool(x) for x in pos_is_dialogue]
    n_dlg_flags = [bool(x) for x in neg_is_dialogue]
    shrink_k = float(bipolar_shrinkage)
    skip_k = max(0, int(skip_prefix_positions))
    warmup_k = max(0, int(ema_warmup_tokens))
    has_explicit_chat_pools = (chat_off_means_by_layer is not None) or (chat_off_token_seqs_by_layer is not None)

    # [BUG FIX #055 - CLT Variance-Stabilized Prefix Scaling (`chat_ref_tokens`)]
    # (1) Problem Fixed: Unscaled 4-token short prefixes (`q_prefixes[3]`, `c=4`) in `chat_prefixes_concat`
    #     have `sqrt(L_ref / 4) ≈ 2.65x` higher random background projection `||P_T^T q_c||` than full
    #     user-span means (`L_ref ≈ 28` tokens at `u1`), inflating `tau_chat` (`23.5-27.3` on Qwen3-8B)
    #     above full 25-50 token 4-Form user-span means (`slot2_latched_gate == 0.0` during decode).
    # (2) Method / Logic Used: Derive `eff_chat_ref` from the median length of `chat_off_token_seqs_by_layer`
    #     (clamped to `[4.0, 32.0]`, defaulting to `1.0` when absent) and apply the exact CLT variance-
    #     stabilizing factor `alpha_clt(c) = min(1.0, sqrt(c / eff_chat_ref))` (`score_mode == "raw_energy"`)
    #     symmetrically to compile-time `chat_means_c` / `chat_prefixes` and runtime `q_gate` (`chunk_C_np`).
    # (3) Caveats: Strictly restricted to `score_mode == "raw_energy"` (`"rel_energy"` cosine ratios are
    #     already scale-invariant); legacy banks without `chat_ref_tokens` default to `1.0` (exact identity).
    if chat_ref_tokens is not None:
        eff_chat_ref = max(1.0, float(chat_ref_tokens))
    elif chat_off_token_seqs_by_layer is not None:
        all_chat_lens: List[int] = []
        for l_int in layer_list:
            for raw_cseq in chat_off_token_seqs_by_layer.get(l_int, ()):
                cseq_arr = np.asarray(raw_cseq)
                seq_n = int(cseq_arr.shape[0]) if cseq_arr.ndim >= 2 else (1 if cseq_arr.size > 0 else 0)
                if not chat_seqs_already_user_sliced:
                    seq_n = max(0, seq_n - skip_k)
                if seq_n > 0:
                    all_chat_lens.append(seq_n)
        eff_chat_ref = float(np.clip(np.median(all_chat_lens), 4.0, 32.0)) if all_chat_lens else 1.0
    else:
        eff_chat_ref = 1.0

    layer_banks: Dict[int, Slot2LayerBank] = {}
    for l_int in layer_list:
        P_all = _as_2d_f64(pos_means_by_layer[l_int])
        d = int(P_all.shape[1])
        N_all = _as_2d_f64(neg_means_by_layer.get(l_int), d_model=d)
        BN = _as_2d_f64(book_neutral_by_layer[l_int], d_model=d)
        D_off = _as_2d_f64(d_off_objective_by_layer[l_int], d_model=d)
        Wiki = _as_2d_f64(tier_a_wiki_by_layer.get(l_int), d_model=d)
        Extra_off = _as_2d_f64(
            extra_off_means_by_layer.get(l_int) if extra_off_means_by_layer is not None else None,
            d_model=d,
        )
        Chat_off_m = _as_2d_f64(
            chat_off_means_by_layer.get(l_int) if chat_off_means_by_layer is not None else None,
            d_model=d,
        )

        # Anchor mu_neu & rms (book neutral anchor)
        neu_ref = BN if BN.shape[0] > 0 else D_off
        mu_neu = np.mean(neu_ref, axis=0)
        if neutral_rms_by_layer is not None and l_int in neutral_rms_by_layer:
            rms_l = max(float(neutral_rms_by_layer[l_int]), 1e-4)
        else:
            diffs_neu = neu_ref - mu_neu[None, :]
            rms_l = max(float(np.sqrt(np.mean(np.sum(diffs_neu * diffs_neu, axis=-1)))), 1e-4)

        V_lit = v_lit_by_layer[l_int]
        b_dir = b_dir_by_layer[l_int]

        # 1. Dual-Center Zeroing (#055): mu_raw_obj (pure raw objective) vs mu_chat_obj (chat user-span objective)
        # HARD REDLINE: tier_a_modern_lit NEVER enters mu_raw_obj, mu_chat_obj, tau, or tau_chat!
        pure_raw_blocks = [x for x in (D_off, Wiki) if x.shape[0] > 0]
        if pure_raw_blocks:
            mu_raw_obj = np.mean(np.concatenate(pure_raw_blocks, axis=0), axis=0)
        elif Extra_off.shape[0] > 0:
            mu_raw_obj = np.mean(Extra_off, axis=0)
        else:
            raise ValueError(f"Layer L{l_int}: at least one objective off-domain pool is required for tau.")

        chat_valid_seqs: List[np.ndarray] = []
        if chat_off_token_seqs_by_layer is not None and l_int in chat_off_token_seqs_by_layer:
            for raw_cseq in chat_off_token_seqs_by_layer[l_int]:
                cseq64 = _as_2d_f64(raw_cseq, d_model=d)
                if not chat_seqs_already_user_sliced:
                    if cseq64.shape[0] <= skip_k:
                        continue
                    cseq64 = cseq64[skip_k:]
                if cseq64.shape[0] > 0:
                    chat_valid_seqs.append(cseq64)

        chat_center_parts: List[np.ndarray] = []
        if chat_valid_seqs:
            chat_center_parts.append(np.concatenate(chat_valid_seqs, axis=0))
        if Chat_off_m.shape[0] > 0:
            chat_center_parts.append(Chat_off_m)
        elif Extra_off.shape[0] > 0:
            chat_center_parts.append(Extra_off)

        if chat_center_parts:
            mu_chat_obj = np.mean(np.concatenate(chat_center_parts, axis=0), axis=0)
        else:
            mu_chat_obj = mu_raw_obj.copy()

        # 2. Raw Deadzone calibration blocks (centered strictly by mu_raw_obj)
        raw_off_blocks = list(pure_raw_blocks)
        if (not has_explicit_chat_pools) and Extra_off.shape[0] > 0:
            raw_off_blocks.append(Extra_off)
        if not raw_off_blocks and Extra_off.shape[0] > 0:
            raw_off_blocks.append(Extra_off)
        raw_off_means = np.concatenate(raw_off_blocks, axis=0)
        raw_off_means_c = project_out_orthonormal(raw_off_means - mu_raw_obj[None, :], V_lit)

        off_ema_post_warmup: List[np.ndarray] = []
        if off_token_seqs_by_layer is not None and l_int in off_token_seqs_by_layer:
            for raw_seq in off_token_seqs_by_layer[l_int]:
                seq64 = _as_2d_f64(raw_seq, d_model=d)
                if seq64.shape[0] <= skip_k:
                    continue
                valid_seq = seq64[skip_k:]
                seq_c = project_out_orthonormal(valid_seq - mu_raw_obj[None, :], V_lit)
                if g_mode == "causal_ema":
                    q_seq = simulate_causal_ema_sequence_np(seq_c, ema_rho=ema_rho)
                    local_warm = max(0, warmup_k - skip_k)
                    if q_seq.shape[0] > local_warm:
                        off_ema_post_warmup.append(q_seq[local_warm:])
                else:
                    off_ema_post_warmup.append(seq_c)

        off_tok_concat = (
            np.concatenate(off_ema_post_warmup, axis=0)
            if off_ema_post_warmup
            else np.zeros((0, d), dtype=np.float64)
        )

        # 3. Chat Deadzone calibration blocks (centered strictly by mu_chat_obj; CLT-stabilized causal uniform_mean)
        chat_mean_blocks: List[np.ndarray] = []
        if Chat_off_m.shape[0] > 0:
            chat_mean_blocks.append(Chat_off_m)
        elif Extra_off.shape[0] > 0:
            chat_mean_blocks.append(Extra_off)
        chat_means_c_raw = (
            project_out_orthonormal(np.concatenate(chat_mean_blocks, axis=0) - mu_chat_obj[None, :], V_lit)
            if chat_mean_blocks
            else np.zeros((0, d), dtype=np.float64)
        )
        if (
            s_mode == "raw_energy"
            and eff_chat_ref > 1.0
            and chat_means_c_raw.shape[0] > 0
            and len(chat_valid_seqs) == chat_means_c_raw.shape[0]
        ):
            mean_lens = np.array([max(1, int(s.shape[0])) for s in chat_valid_seqs], dtype=np.float64)
            mean_clt = np.minimum(1.0, np.sqrt(mean_lens / eff_chat_ref))[:, None]
            chat_means_c = chat_means_c_raw * mean_clt
        else:
            chat_means_c = chat_means_c_raw

        chat_prefix_blocks: List[np.ndarray] = []
        for c_seq in chat_valid_seqs:
            c_seq_c = project_out_orthonormal(c_seq - mu_chat_obj[None, :], V_lit)
            L_u = int(c_seq_c.shape[0])
            if L_u <= 0:
                continue
            counts_u = np.arange(1, L_u + 1, dtype=np.float64)[:, None]
            q_prefixes = np.cumsum(c_seq_c, axis=0) / counts_u
            if s_mode == "raw_energy" and eff_chat_ref > 1.0:
                clt_u = np.minimum(1.0, np.sqrt(counts_u / eff_chat_ref))
                q_prefixes = q_prefixes * clt_u
            if warmup_k > 0:
                if L_u >= warmup_k:
                    chat_prefix_blocks.append(q_prefixes[warmup_k - 1 :])
                else:
                    chat_prefix_blocks.append(q_prefixes[-1:])
            else:
                chat_prefix_blocks.append(q_prefixes)

        chat_prefixes_concat = (
            np.concatenate(chat_prefix_blocks, axis=0)
            if chat_prefix_blocks
            else np.zeros((0, d), dtype=np.float64)
        )
        has_chat_cal = (chat_means_c.shape[0] > 0) or (chat_prefixes_concat.shape[0] > 0)

        cl_params: List[Slot2LayerClusterParam] = []
        for cl in partition.clusters:
            p_idx = cl.pos_indices
            n_idx = cl.neg_indices
            P_k = P_all[p_idx]
            N_k = N_all[n_idx] if len(n_idx) > 0 else np.zeros((0, d), dtype=np.float64)

            P_k_c = project_out_orthonormal(P_k - mu_neu[None, :], V_lit)
            N_k_c = (
                project_out_orthonormal(N_k - mu_neu[None, :], V_lit)
                if N_k.shape[0] > 0
                else np.zeros((0, d), dtype=np.float64)
            )

            # Fit topic subspace P_T [d, r_k] via SVD of P_k_c (orthonormal & orthogonal to V_lit)
            r_k = max(1, min(int(topic_rank), P_k_c.shape[0], d))
            _, svals_k, vt_k = np.linalg.svd(P_k_c, full_matrices=False)
            pt_cols = [vt_k[j] for j in range(min(r_k, vt_k.shape[0])) if svals_k[j] > 1e-8]
            if not pt_cols:
                pt_cols = [unit_vector_f64(np.mean(P_k_c, axis=0))]
            pt_cols_orth = [project_out_orthonormal(col, V_lit) for col in pt_cols]
            P_T = orthonormalize_columns(pt_cols_orth)

            # Calibrate Raw deadzone (tau_k, sat_k) strictly on mu_raw_obj-centered raw objective pools
            off_mean_scores = compute_topic_score_np(raw_off_means_c, P_T, score_mode=s_mode)
            max_off = float(np.max(off_mean_scores)) if off_mean_scores.size > 0 else 0.0
            max_off_tok = 0.0
            if off_tok_concat.shape[0] > 0:
                off_tok_scores = compute_topic_score_np(off_tok_concat, P_T, score_mode=s_mode)
                max_off_tok = float(np.max(off_tok_scores))
                max_off = max(max_off, max_off_tok)

            if s_mode == "raw_energy":
                tau_k = max_off + eff_margin
                sat_k = tau_k + max(0.35 * tau_k, 1.5)
            else:
                tau_k = min(0.95, max_off + eff_margin)
                sat_k = min(1.0, tau_k + max(0.15, 0.35 * (1.0 - tau_k)))
                if sat_k <= tau_k:
                    sat_k = tau_k + 0.05

            # Calibrate Chat deadzone (tau_chat_k, sat_chat_k) strictly on mu_chat_obj-centered chat user-span pools
            max_off_chat = max_off
            max_off_chat_means = 0.0
            max_off_chat_prefix = 0.0
            if has_chat_cal:
                max_off_chat = 0.0
                if chat_means_c.shape[0] > 0:
                    cm_scores = compute_topic_score_np(chat_means_c, P_T, score_mode=s_mode)
                    max_off_chat_means = float(np.max(cm_scores))
                    max_off_chat = max(max_off_chat, max_off_chat_means)
                if chat_prefixes_concat.shape[0] > 0:
                    cp_scores = compute_topic_score_np(chat_prefixes_concat, P_T, score_mode=s_mode)
                    max_off_chat_prefix = float(np.max(cp_scores))
                    max_off_chat = max(max_off_chat, max_off_chat_prefix)

                if s_mode == "raw_energy":
                    tau_chat_k = max_off_chat + eff_margin
                    sat_chat_k = tau_chat_k + max(0.35 * tau_chat_k, 1.5)
                else:
                    tau_chat_k = min(0.95, max_off_chat + eff_margin)
                    sat_chat_k = min(1.0, tau_chat_k + max(0.15, 0.35 * (1.0 - tau_chat_k)))
                    if sat_chat_k <= tau_chat_k:
                        sat_chat_k = tau_chat_k + 0.05
            else:
                tau_chat_k = tau_k
                sat_chat_k = sat_k

            # #046 Fix 3: Empirical Bayes bipolar shrinkage toward global b_dir
            n_p_dlg = sum(1 for idx in p_idx if idx < len(p_dlg_flags) and p_dlg_flags[idx])
            n_pos_eff = float(n_p_dlg) + 0.5 * float(len(p_idx) - n_p_dlg)
            n_n_dlg = sum(1 for idx in n_idx if idx < len(n_dlg_flags) and n_dlg_flags[idx])
            n_neg_eff = float(n_n_dlg) + 0.5 * float(len(n_idx) - n_n_dlg)
            if n_pos_eff > 0.0 and n_neg_eff > 0.0:
                n_bip = (2.0 * n_pos_eff * n_neg_eff) / (n_pos_eff + n_neg_eff)
            else:
                n_bip = 0.0

            neg_pole_c = np.mean(N_k_c, axis=0) if N_k_c.shape[0] > 0 else np.zeros((d,), dtype=np.float64)
            local_diff = np.mean(P_k_c, axis=0) - neg_pole_c
            u_local = unit_vector_f64(project_out_orthonormal(local_diff, V_lit))

            if shrink_k <= 0.0:
                w_local = 1.0 if (n_bip > 0.0 and np.linalg.norm(u_local) > 1e-8) else 0.0
            else:
                w_local = n_bip / (n_bip + shrink_k) if (n_bip > 0.0 and np.linalg.norm(u_local) > 1e-8) else 0.0

            if w_local > 0.0:
                u_blend = w_local * u_local + (1.0 - w_local) * b_dir
            else:
                u_blend = b_dir.copy()
            u_k = unit_vector_f64(project_out_orthonormal(u_blend, V_lit))
            if np.linalg.norm(u_k) <= 1e-8:
                u_k = unit_vector_f64(project_out_orthonormal(u_local, V_lit))

            # Target shift computed AFTER shrinkage using updated u_k
            neg_pole_raw = np.mean(N_k, axis=0) if N_k.shape[0] > 0 else mu_neu
            mean_shift = float(np.mean((P_k - neg_pole_raw[None, :]) @ u_k))
            target_shift = max(mean_shift, 0.35 * rms_l)

            # Foil suppression vector v_neg strictly orthogonal to [V_lit, u_k]
            if N_k.shape[0] > 0:
                q_vu = orthonormalize_columns([V_lit, u_k])
                neg_res = project_out_orthonormal(np.mean(N_k - mu_neu[None, :], axis=0), q_vu)
                v_neg = unit_vector_f64(neg_res)
            else:
                v_neg = np.zeros((d,), dtype=np.float64)

            if np.linalg.norm(v_neg) > 1e-8:
                max_pos_v = float(np.max(P_k @ v_neg))
                max_off_v = float(np.max(raw_off_means @ v_neg))
                neg_deadzone = max(max_pos_v, max_off_v) + 0.1
            else:
                neg_deadzone = 1e6

            pos_scores = compute_topic_score_np(P_k_c, P_T, score_mode=s_mode)
            cl_params.append(
                Slot2LayerClusterParam(
                    cluster_id=cl.cluster_id,
                    P_T=P_T.astype(np.float32),
                    u_stance=u_k.astype(np.float32),
                    v_neg=v_neg.astype(np.float32),
                    tau=tau_k,
                    sat=sat_k,
                    tau_chat=tau_chat_k,
                    sat_chat=sat_chat_k,
                    target_shift=target_shift,
                    neg_deadzone=neg_deadzone,
                    diagnostics={
                        "n_pos": len(p_idx),
                        "n_neg": len(n_idx),
                        "n_pos_eff": round(n_pos_eff, 4),
                        "n_neg_eff": round(n_neg_eff, 4),
                        "n_bip": round(n_bip, 4),
                        "w_local": round(w_local, 4),
                        "bipolar_shrinkage": shrink_k,
                        "max_off": round(max_off, 6),
                        "max_off_tok": round(max_off_tok, 6),
                        "max_off_chat": round(max_off_chat, 6),
                        "max_off_chat_means": round(max_off_chat_means, 6),
                        "max_off_chat_prefix": round(max_off_chat_prefix, 6),
                        "chat_ref_tokens": round(eff_chat_ref, 4),
                        "tau_chat": round(tau_chat_k, 6),
                        "deadzone_margin": round(eff_margin, 6),
                        "mean_pos_score": round(float(np.mean(pos_scores)), 6),
                        "tier_a_modern_lit_excluded_from_tau": True,
                        "dual_center_zeroing": True,
                    },
                )
            )

        layer_banks[l_int] = Slot2LayerBank(
            layer=l_int,
            mu_neu=mu_neu.astype(np.float32),
            rms=rms_l,
            V_lit=V_lit.astype(np.float32),
            b_dir=b_dir.astype(np.float32),
            clusters=cl_params,
            mu_raw_obj=mu_raw_obj.astype(np.float32),
            mu_chat_obj=mu_chat_obj.astype(np.float32),
        )

    eff_alpha: Dict[int, float] = {}
    for l_int in layer_list:
        if alpha_by_layer is not None and l_int in alpha_by_layer:
            eff_alpha[l_int] = float(alpha_by_layer[l_int])
        else:
            eff_alpha[l_int] = 0.12

    bank_meta = dict(metadata or {})
    bank_meta.setdefault("bipolar_shrinkage", shrink_k)
    bank_meta.setdefault("lit_shell_rank", int(lit_shell_rank))
    bank_meta.setdefault("topic_rank", int(topic_rank))
    bank_meta.setdefault("tier_a_modern_lit_excluded_from_tau", True)
    bank_meta.setdefault("dual_center_zeroing", True)
    bank_meta.setdefault("chat_gate_mode", cg_mode)
    bank_meta.setdefault("chat_ref_tokens", eff_chat_ref)
    bank_meta.setdefault("zero_synthetic", True)

    return Slot2CognitionBank(
        persona_id=persona_id,
        layer_banks=layer_banks,
        alpha_by_layer=eff_alpha,
        model_repo=model_repo,
        partition_mode=partition.partition_mode,
        cluster_layer=partition.cluster_layer,
        score_mode=s_mode,
        gate_mode=g_mode,
        chat_gate_mode=cg_mode,
        chat_ref_tokens=eff_chat_ref,
        ema_rho=ema_rho,
        ema_warmup_tokens=warmup_k,
        router_mode=r_mode,
        router_ema_rho=router_ema_rho,
        top_k=top_k,
        beta_neg=beta_neg,
        max_delta_ratio=max_delta_ratio,
        deficit_regulated=deficit_regulated,
        skip_prefix_positions=skip_k,
        apply_b_dec_to_input=False,
        softplus_floor=0.0,
        partition=partition,
        metadata=bank_meta,
    )


# ---------------------------------------------------------------------------
# Dual-Backend (NumPy / MLX / PyTorch) Runtime Hook
# ---------------------------------------------------------------------------


@dataclass
class _PackedSlot2Layer:
    layer: int
    K: int
    r_max: int
    mu_neu: np.ndarray        # [d] float32
    mu_raw_obj: np.ndarray    # [d] float32
    mu_chat_obj: np.ndarray   # [d] float32
    V_lit: np.ndarray         # [d, r_lit] float32
    P_T_all: np.ndarray       # [d, K * r_max] float32 (zero-padded per cluster)
    U: np.ndarray             # [K, d] float32
    V_neg: np.ndarray         # [K, d] float32
    taus: np.ndarray          # [K] float32
    spans: np.ndarray         # [K] float32
    taus_chat: np.ndarray     # [K] float32
    spans_chat: np.ndarray    # [K] float32
    target_shifts: np.ndarray # [K] float32
    neg_deadzones: np.ndarray # [K] float32
    alpha: float


def _pack_layer_bank(lb: Slot2LayerBank, alpha: float) -> _PackedSlot2Layer:
    d = lb.d_model
    K = len(lb.clusters)
    r_max = max((c.topic_rank for c in lb.clusters), default=0)
    if r_max > 0:
        P_pad = np.zeros((d, K, r_max), dtype=np.float32)
        for i, c in enumerate(lb.clusters):
            if c.topic_rank > 0:
                P_pad[:, i, : c.topic_rank] = c.P_T
        P_T_all = np.ascontiguousarray(P_pad.reshape(d, K * r_max), dtype=np.float32)
    else:
        P_T_all = np.zeros((d, 0), dtype=np.float32)

    U = np.ascontiguousarray(np.stack([c.u_stance for c in lb.clusters], axis=0), dtype=np.float32)
    V_neg = np.ascontiguousarray(np.stack([c.v_neg for c in lb.clusters], axis=0), dtype=np.float32)
    taus = np.ascontiguousarray([c.tau for c in lb.clusters], dtype=np.float32)
    spans = np.ascontiguousarray([max(c.sat - c.tau, 1e-6) for c in lb.clusters], dtype=np.float32)
    taus_chat = np.ascontiguousarray(
        [c.tau_chat if c.tau_chat is not None else c.tau for c in lb.clusters], dtype=np.float32
    )
    spans_chat = np.ascontiguousarray(
        [
            max(
                (c.sat_chat if c.sat_chat is not None else c.sat)
                - (c.tau_chat if c.tau_chat is not None else c.tau),
                1e-6,
            )
            for c in lb.clusters
        ],
        dtype=np.float32,
    )
    target_shifts = np.ascontiguousarray([c.target_shift for c in lb.clusters], dtype=np.float32)
    neg_deadzones = np.ascontiguousarray([c.neg_deadzone for c in lb.clusters], dtype=np.float32)

    mu_raw = lb.mu_raw_obj if lb.mu_raw_obj is not None else lb.mu_neu
    mu_chat = lb.mu_chat_obj if lb.mu_chat_obj is not None else mu_raw

    return _PackedSlot2Layer(
        layer=lb.layer,
        K=K,
        r_max=r_max,
        mu_neu=np.ascontiguousarray(lb.mu_neu, dtype=np.float32),
        mu_raw_obj=np.ascontiguousarray(mu_raw, dtype=np.float32),
        mu_chat_obj=np.ascontiguousarray(mu_chat, dtype=np.float32),
        V_lit=np.ascontiguousarray(lb.V_lit, dtype=np.float32),
        P_T_all=P_T_all,
        U=U,
        V_neg=V_neg,
        taus=taus,
        spans=spans,
        taus_chat=taus_chat,
        spans_chat=spans_chat,
        target_shifts=target_shifts,
        neg_deadzones=neg_deadzones,
        alpha=float(alpha),
    )


def _coerce_isolation(
    isolation: Optional[Union[TurnProbeIsolationSpec, Mapping[str, Any]]],
) -> Optional[TurnProbeIsolationSpec]:
    if isolation is None:
        return None
    if isinstance(isolation, TurnProbeIsolationSpec):
        return isolation
    if isinstance(isolation, Mapping):
        return TurnProbeIsolationSpec.from_dict(isolation)
    return isolation


def _align_token_ids_with_isolation(
    token_ids: Optional[Sequence[int]],
    isolation: Optional[Union[TurnProbeIsolationSpec, Mapping[str, Any]]],
) -> Optional[List[int]]:
    if token_ids is None:
        return None
    ids = [int(t) for t in token_ids]
    iso = _coerce_isolation(isolation)
    if iso is None:
        return ids
    s0, s1 = iso.splice_span
    splice_len = s1 - s0
    if splice_len > 0 and len(ids) == iso.expected_prefill_tokens - splice_len:
        # Insert sentinel -1 tokens across [s0, s1) so indices align 1:1 with global prefill positions
        return ids[:s0] + ([-1] * splice_len) + ids[s0:]
    return ids


# [BUG FIX / UPGRADE #055 - Chat User-Span Causal Mean Latch & Zero Decode EMA Drift]
# (1) Problem Fixed: Under continuous `causal_ema` (`rho=0.25`) across prefill and decode, both the
#     `<|im_end|>\n<|im_start|>assistant\n` boundary tokens and Assistant decode tokens updated the
#     Slot 2 gate/router EMA state. As soon as an Assistant answer discussed technical metaphors or
#     overlapping vocabulary during generation, decode EMA drifted above `tau` and false-fired mid-reply.
# (2) Method / Logic Used:
#     - When `isolation is not None` and `bank.chat_gate_mode == "user_span_causal_mean_latch"` (`_is_chat_turn`),
#       center activations by `mu_chat_obj`, accumulate causal `uniform_mean` STRICTLY over eligible tokens
#       inside `user_probe_span = [u0, u1)` via lower-triangular mask matrix `L_mat`, and freeze/latch both
#       `q_gate` and `q_router` permanently at `u1` (scored against `(taus_chat, spans_chat)`).
#     - Once `pos_start >= u1` and `_chat_latched_ready[layer]` has `_chat_latched_max_gate[layer] <= 0.0`,
#       immediately `return h` in `O(1)` with ZERO matmuls and ZERO dtype casts across all decode steps.
#     - When `isolation is None` (raw `WMT21` PPL evaluation) or `chat_gate_mode == "legacy_continuous_ema"`,
#       run the `mu_raw_obj`-centered continuous `causal_ema` + slow `router_ema` path.
# (3) Caveats for Subsequent Development:
#     - Always commit `_chat_latched_max_gate` from `gates_raw[:, -1, :]` BEFORE `steer_mask` so chunk boundaries
#       landing inside `splice_span` still latch the true user-span gate identically to full prefill.


class Slot2CognitionHook:
    """
    Chunk-invariant, dual-backend (`NumPy` / `MLX` / `PyTorch`) Slot 2 multi-topic residual hook.

    Guarantees:
      1. `< 1e-5` numerical parity across MLX, PyTorch, and NumPy.
      2. Exact chunked-prefill invariance (`max_diff <= 1e-5`) in both Chat Mode (causal `uniform_mean`
         latched at `user_probe_end`) and Raw Mode (advancing slow `_router_ema` BEFORE short-circuit).
      3. `spliced_delta == 0.0` on Attention Sinks `[0, skip_prefix_positions)`, `splice_span`,
         and `special_token_ids`.
      4. `O(1)` zero-matmul dormant short-circuit on post-user-span / decode calls when latched gate `<= 0`.
    """

    def __init__(
        self,
        bank: Slot2CognitionBank,
        *,
        special_token_ids: Optional[Iterable[int]] = None,
        stateless: bool = False,
        alpha_scale: float = 1.0,
    ) -> None:
        if not isinstance(bank, Slot2CognitionBank):
            raise TypeError(f"Expected Slot2CognitionBank, got {type(bank).__name__}.")
        self.bank = bank
        self.special_token_ids: Set[int] = {int(t) for t in (special_token_ids or ())}
        self.stateless: bool = bool(stateless)
        self.alpha_scale: float = float(alpha_scale)

        self._packed: Dict[int, _PackedSlot2Layer] = {
            l_int: _pack_layer_bank(lb, bank.alpha_by_layer[l_int] * self.alpha_scale)
            for l_int, lb in bank.layer_banks.items()
        }
        self._torch_cache: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self._mlx_cache: Dict[int, Dict[str, Any]] = {}

        self._isolation: Optional[TurnProbeIsolationSpec] = None
        self._is_chat_turn: bool = False
        self._aligned_token_ids: Optional[List[int]] = None
        self._seen_tokens_by_layer: Dict[int, int] = {}
        self._gate_ema_by_layer: Dict[int, Any] = {}
        self._router_ema_by_layer: Dict[int, Any] = {}
        self._chat_sum_by_layer: Dict[int, Any] = {}
        self._chat_count_by_layer: Dict[int, float] = {}
        self._chat_latched_ready: Dict[int, bool] = {}
        self._chat_latched_max_gate: Dict[int, float] = {}
        self._turn_coact_scale: float = 1.0
        self._audit_by_layer: Dict[int, Dict[str, Any]] = {}
        self.reset_turn()

    def _refresh_chat_turn_flag(self) -> None:
        self._is_chat_turn = (self._isolation is not None) and (
            self.bank.chat_gate_mode == "user_span_causal_mean_latch"
        )

    def reset_turn(
        self,
        isolation: Optional[Union[TurnProbeIsolationSpec, Mapping[str, Any]]] = None,
        token_ids: Optional[Sequence[int]] = None,
    ) -> None:
        """Reset all per-turn causal EMA / chat user-span latch states, token counters, and telemetry."""
        iso_obj = _coerce_isolation(isolation)
        self._isolation = iso_obj
        self._refresh_chat_turn_flag()
        self._aligned_token_ids = _align_token_ids_with_isolation(token_ids, iso_obj)
        self._seen_tokens_by_layer = {l: 0 for l in self.bank.layers}
        self._gate_ema_by_layer = {}
        self._router_ema_by_layer = {}
        self._chat_sum_by_layer = {}
        self._chat_count_by_layer = {l: 0.0 for l in self.bank.layers}
        self._chat_latched_ready = {l: False for l in self.bank.layers}
        self._chat_latched_max_gate = {l: 0.0 for l in self.bank.layers}
        self._turn_coact_scale = 1.0
        self._audit_by_layer = {
            l: {
                "calls": 0,
                "tokens_seen": 0,
                "tokens_fired": 0,
                "short_circuits": 0,
                "decode_calls": 0,
                "decode_short_circuits": 0,
                "chat_gate_latched": False,
                "decode_latched_triggered": False,
                "latched_max_gate": 0.0,
                "max_gate": 0.0,
                "max_delta_ratio": 0.0,
            }
            for l in self.bank.layers
        }

    def set_turn_coact_scale(self, scale: float) -> None:
        """Set turn-local co-activation backoff multiplier (finite >= 0.0); reset to 1.0 on reset_turn."""
        s = float(scale)
        if not (math.isfinite(s) and s >= 0.0):
            raise ValueError(
                f"Slot2CognitionHook turn_coact_scale must be finite and >= 0.0, got {scale!r}."
            )
        self._turn_coact_scale = s

    def set_turn_isolation(
        self,
        iso: Optional[Union[TurnProbeIsolationSpec, Mapping[str, Any]]] = None,
        token_ids: Optional[Sequence[int]] = None,
    ) -> None:
        """Update turn isolation & optional token_ids without erasing in-flight state unless needed."""
        iso_obj = _coerce_isolation(iso)
        self._isolation = iso_obj
        self._refresh_chat_turn_flag()
        if token_ids is not None:
            self._aligned_token_ids = _align_token_ids_with_isolation(token_ids, iso_obj)

    def _build_masks_np(self, pos_start: int, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(active_mask [M] float32, warmup_mask [M] float32)` for Raw / legacy EMA mode."""
        positions = np.arange(pos_start, pos_start + seq_len, dtype=np.int64)
        active = positions >= int(self.bank.skip_prefix_positions)

        if self._isolation is not None:
            s0, s1 = self._isolation.splice_span
            if s1 > s0:
                in_splice = (positions >= s0) & (positions < s1)
                active = active & (~in_splice)

        if self._aligned_token_ids is not None and self.special_token_ids:
            tids = self._aligned_token_ids
            n_t = len(tids)
            for m_i in range(seq_len):
                g_pos = pos_start + m_i
                if 0 <= g_pos < n_t and tids[g_pos] in self.special_token_ids:
                    active[m_i] = False

        if self.bank.gate_mode == "causal_ema" and self.bank.ema_warmup_tokens > 0:
            warmup = positions >= int(self.bank.ema_warmup_tokens)
        else:
            warmup = np.ones((seq_len,), dtype=bool)

        return active.astype(np.float32), warmup.astype(np.float32)

    # [BUG FIX #055 - Strict Post-User-Span Chat Steering Mask (`positions >= max(u1, s1)`)]
    # (1) Problem Fixed: Setting `steer_mask_np = active` in Chat Mode (`user_span_causal_mean_latch`)
    #     mutated hidden states inside the user's own prompt `[0, u1)` mid-sentence before `u1` was
    #     reached — corrupting user-prompt KV cache on `story_tech` Index 1 (`tokens_fired=26` on the
    #     colleague-handoff opening before `"Nginx"` / `"502 Bad Gateway"` appeared, despite `latched_max_gate=0.0`)
    #     and injecting un-orthogonalized prefill drift inside `[u0, u1)` where Slot 3 never steers.
    # (2) Method / Logic Used: Keep `user_elig_np` strictly on `active & [u0, u1)` for causal user-span
    #     mean accumulation, while restricting `steer_mask_np` strictly to `active & (positions >= steer_post_start)`
    #     where `steer_post_start = max(u1, s1)` (when `s1 > s0`, else `u1`), so Chat Mode steers ONLY
    #     post-user-span positions (`Token-0` and Assistant decode tokens) and leaves `[0, steer_post_start)`
    #     at exact `0.0` delta.
    # (3) Caveats: `_commit_chat_latch` MUST always read `gates_raw[:, -1, :]` BEFORE applying `gate_mask`
    #     so prefill chunks ending at `u1` or inside `[u1, steer_post_start)` commit the true user-span gate.
    def _build_chat_masks_np(
        self,
        pos_start: int,
        seq_len: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return `(positions [M] int64, steer_mask_np [M] float32, user_elig_np [M] float32)`
        for Chat Mode (`user_span_causal_mean_latch`).

        - `user_elig_np` is `1.0` strictly on eligible tokens inside `user_probe_span = [u0, u1)`
          and `0.0` everywhere else (`<|im_end|>`, `splice_span`, `Token-0`, and decode tokens
          NEVER enter the accumulator).
        - `steer_mask_np` is `1.0` strictly on eligible post-user-span tokens
          `positions >= max(u1, s1)` (when `s1 > s0`, else `u1`), keeping `[0, max(u1, s1))`
          (sinks, user prompt `[u0, u1)`, and `splice_span [s0, s1)`) at exact `0.0` delta!
        """
        iso = self._isolation
        assert iso is not None
        u0, u1 = iso.user_probe_span
        s0, s1 = iso.splice_span

        positions = np.arange(pos_start, pos_start + seq_len, dtype=np.int64)
        active = positions >= int(self.bank.skip_prefix_positions)
        if s1 > s0:
            in_splice = (positions >= s0) & (positions < s1)
            active = active & (~in_splice)

        if self._aligned_token_ids is not None and self.special_token_ids:
            tids = self._aligned_token_ids
            n_t = len(tids)
            for m_i in range(seq_len):
                g_pos = pos_start + m_i
                if 0 <= g_pos < n_t and tids[g_pos] in self.special_token_ids:
                    active[m_i] = False

        in_user = (positions >= int(u0)) & (positions < int(u1))
        user_elig_np = (active & in_user).astype(np.float32)

        steer_post_start = max(int(u1), int(s1)) if int(s1) > int(s0) else int(u1)
        steer_mask_np = (active & (positions >= steer_post_start)).astype(np.float32)
        return positions, steer_mask_np, user_elig_np

    def _default_audit_entry(self) -> Dict[str, Any]:
        return {
            "calls": 0,
            "tokens_seen": 0,
            "tokens_fired": 0,
            "short_circuits": 0,
            "decode_calls": 0,
            "decode_short_circuits": 0,
            "chat_gate_latched": False,
            "decode_latched_triggered": False,
            "latched_max_gate": 0.0,
            "max_gate": 0.0,
            "max_delta_ratio": 0.0,
        }

    def _commit_chat_latch(self, layer: int, latched_max_gate: float) -> None:
        g_val = float(latched_max_gate)
        self._chat_latched_ready[layer] = True
        self._chat_latched_max_gate[layer] = g_val
        rec = self._audit_by_layer.setdefault(layer, self._default_audit_entry())
        rec["chat_gate_latched"] = True
        rec["latched_max_gate"] = g_val
        rec["decode_latched_triggered"] = bool(g_val > 0.0)

    def _record_audit(
        self,
        layer: int,
        seq_len: int,
        max_gate: float,
        tokens_fired: int,
        short_circuited: bool,
        max_delta_ratio: float = 0.0,
        *,
        is_decode: bool = False,
    ) -> None:
        rec = self._audit_by_layer.setdefault(layer, self._default_audit_entry())
        rec["calls"] += 1
        rec["tokens_seen"] += int(seq_len)
        rec["tokens_fired"] += int(tokens_fired)
        if short_circuited:
            rec["short_circuits"] += 1
        if is_decode:
            rec["decode_calls"] += 1
            if short_circuited:
                rec["decode_short_circuits"] += 1
        rec["max_gate"] = max(float(rec["max_gate"]), float(max_gate))
        rec["max_delta_ratio"] = max(float(rec["max_delta_ratio"]), float(max_delta_ratio))

    def _get_torch_layer_tensors(self, layer: int, device: Any) -> Dict[str, Any]:
        import torch

        dev_key = (layer, str(device))
        cached = self._torch_cache.get(dev_key)
        if cached is not None:
            return cached
        p = self._packed[layer]
        d = {
            "mu_neu": torch.from_numpy(p.mu_neu).to(device=device, dtype=torch.float32),
            "mu_raw_obj": torch.from_numpy(p.mu_raw_obj).to(device=device, dtype=torch.float32),
            "mu_chat_obj": torch.from_numpy(p.mu_chat_obj).to(device=device, dtype=torch.float32),
            "V_lit": torch.from_numpy(p.V_lit).to(device=device, dtype=torch.float32),
            "P_T_all": torch.from_numpy(p.P_T_all).to(device=device, dtype=torch.float32),
            "U": torch.from_numpy(p.U).to(device=device, dtype=torch.float32),
            "V_neg": torch.from_numpy(p.V_neg).to(device=device, dtype=torch.float32),
            "taus": torch.from_numpy(p.taus).to(device=device, dtype=torch.float32),
            "spans": torch.from_numpy(p.spans).to(device=device, dtype=torch.float32),
            "taus_chat": torch.from_numpy(p.taus_chat).to(device=device, dtype=torch.float32),
            "spans_chat": torch.from_numpy(p.spans_chat).to(device=device, dtype=torch.float32),
            "target_shifts": torch.from_numpy(p.target_shifts).to(device=device, dtype=torch.float32),
            "neg_deadzones": torch.from_numpy(p.neg_deadzones).to(device=device, dtype=torch.float32),
        }
        self._torch_cache[dev_key] = d
        return d

    def _get_mlx_layer_tensors(self, layer: int, mx: Any) -> Dict[str, Any]:
        cached = self._mlx_cache.get(layer)
        if cached is not None:
            return cached
        p = self._packed[layer]
        d = {
            "mu_neu": mx.array(p.mu_neu, dtype=mx.float32),
            "mu_raw_obj": mx.array(p.mu_raw_obj, dtype=mx.float32),
            "mu_chat_obj": mx.array(p.mu_chat_obj, dtype=mx.float32),
            "V_lit": mx.array(p.V_lit, dtype=mx.float32),
            "P_T_all": mx.array(p.P_T_all, dtype=mx.float32),
            "U": mx.array(p.U, dtype=mx.float32),
            "V_neg": mx.array(p.V_neg, dtype=mx.float32),
            "taus": mx.array(p.taus, dtype=mx.float32),
            "spans": mx.array(p.spans, dtype=mx.float32),
            "taus_chat": mx.array(p.taus_chat, dtype=mx.float32),
            "spans_chat": mx.array(p.spans_chat, dtype=mx.float32),
            "target_shifts": mx.array(p.target_shifts, dtype=mx.float32),
            "neg_deadzones": mx.array(p.neg_deadzones, dtype=mx.float32),
        }
        self._mlx_cache[layer] = d
        return d

    # ---- NumPy execution path ----
    def _apply_numpy(self, layer: int, h: np.ndarray) -> np.ndarray:
        p = self._packed[layer]
        if h.ndim not in (2, 3):
            raise ValueError(f"Slot2CognitionHook expects 2D or 3D hidden state, got shape {h.shape}.")
        M = int(h.shape[-2])
        if M == 0:
            return h

        pos_start = 0 if self.stateless else self._seen_tokens_by_layer.get(layer, 0)
        if not self.stateless:
            self._seen_tokens_by_layer[layer] = pos_start + M

        is_decode_call = (
            (not self.stateless)
            and (self._isolation is not None)
            and (pos_start >= int(self._isolation.expected_prefill_tokens))
        )

        # Branch 2 fast path: Instant O(1) Post-User-Span Dormant Short-Circuit (zero matmuls / casts!)
        if self._is_chat_turn:
            assert self._isolation is not None
            _u0, u1 = self._isolation.user_probe_span
            if (
                (not self.stateless)
                and pos_start >= u1
                and self._chat_latched_ready.get(layer, False)
                and self._chat_latched_max_gate.get(layer, 0.0) <= 0.0
            ):
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h

        orig_dtype = h.dtype
        squeeze_b = h.ndim == 2
        h_orig_3d = h[None, :, :] if squeeze_b else h
        h_f32 = np.asarray(h_orig_3d, dtype=np.float32)
        B, _, D = h_f32.shape

        if self._is_chat_turn:
            assert self._isolation is not None
            _u0, u1 = self._isolation.user_probe_span
            positions, steer_mask_np, user_elig_np = self._build_chat_masks_np(pos_start, M)
            prev_sum = None if self.stateless else self._chat_sum_by_layer.get(layer)
            prev_cnt = 0.0 if self.stateless else float(self._chat_count_by_layer.get(layer, 0.0))

            h_stance_rel: Optional[np.ndarray] = None
            if np.any(user_elig_np > 0.0):
                h_stance_rel = h_f32 - p.mu_chat_obj
                if p.V_lit.shape[1] > 0:
                    x_c = h_stance_rel - (h_stance_rel @ p.V_lit) @ p.V_lit.T
                else:
                    x_c = h_stance_rel
                idx_m = np.arange(M, dtype=np.int64)
                L_np = np.where(idx_m[:, None] >= idx_m[None, :], user_elig_np[None, :], 0.0).astype(np.float32)
                chunk_S = np.matmul(L_np, x_c)
                if prev_sum is not None:
                    chunk_S = chunk_S + prev_sum[:, None, :]
                chunk_C_np = prev_cnt + np.cumsum(user_elig_np, dtype=np.float64)
                if not self.stateless:
                    self._chat_sum_by_layer[layer] = chunk_S[:, -1, :].copy()
                    self._chat_count_by_layer[layer] = float(chunk_C_np[-1])
            else:
                if prev_sum is None or prev_cnt <= 0.0:
                    if (not self.stateless) and (pos_start + M >= u1) and not self._chat_latched_ready.get(layer, False):
                        self._commit_chat_latch(layer, 0.0)
                    self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                    return h
                chunk_S = np.broadcast_to(prev_sum[:, None, :], (B, M, D))
                chunk_C_np = np.full((M,), prev_cnt, dtype=np.float64)

            if p.r_max == 0:
                if (not self.stateless) and (pos_start + M >= u1) and not self._chat_latched_ready.get(layer, False):
                    self._commit_chat_latch(layer, 0.0)
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h

            needs_latch_commit = (
                (not self.stateless) and (pos_start + M >= u1) and not self._chat_latched_ready.get(layer, False)
            )
            if (not needs_latch_commit) and (not np.any(steer_mask_np > 0.0)):
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h

            scale_c_np = np.where(chunk_C_np > 0.0, 1.0 / np.maximum(chunk_C_np, 1.0), 0.0).astype(np.float32)
            q_gate = chunk_S * scale_c_np[None, :, None]
            q_router = q_gate

            proj_g = (q_gate @ p.P_T_all).reshape(B, M, p.K, p.r_max)
            raw_e = np.sqrt(np.maximum(np.sum(proj_g * proj_g, axis=-1), 0.0))
            if self.bank.score_mode == "raw_energy":
                if self.bank.chat_ref_tokens > 1.0:
                    clt_np = np.minimum(
                        1.0,
                        np.sqrt(np.maximum(chunk_C_np, 0.0) / float(self.bank.chat_ref_tokens)),
                    ).astype(np.float32)
                    scores = raw_e * clt_np[None, :, None]
                else:
                    scores = raw_e
            else:
                den = np.sqrt(np.maximum(np.sum(q_gate * q_gate, axis=-1, keepdims=True), 0.0)) + 1e-6
                scores = raw_e / den

            gates_raw = np.clip((scores - p.taus_chat) / p.spans_chat, 0.0, 1.0)

            if (not self.stateless) and (pos_start + M >= u1) and not self._chat_latched_ready.get(layer, False):
                final_cnt = self._chat_count_by_layer.get(layer, 0.0)
                latched_g = float(np.max(gates_raw[:, -1, :])) if final_cnt >= 1.0 else 0.0
                self._commit_chat_latch(layer, latched_g)

            warmup_k = int(self.bank.ema_warmup_tokens)
            if warmup_k > 0:
                warmup_chat_np = ((chunk_C_np >= warmup_k) | ((positions >= u1) & (chunk_C_np >= 1.0))).astype(
                    np.float32
                )
            else:
                warmup_chat_np = (chunk_C_np >= 1.0).astype(np.float32)
            gate_mask = (steer_mask_np * warmup_chat_np)[None, :, None]
            gates = gates_raw * gate_mask

            max_g = float(np.max(gates))
            if max_g <= 0.0:
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h
            if h_stance_rel is None:
                h_stance_rel = h_f32 - p.mu_chat_obj
            mu_for_vneg_shift: Optional[np.ndarray] = p.mu_raw_obj
        else:
            # Branch 1: Raw Mode (WMT21 / isolation=None) or legacy_continuous_ema
            active_m, warmup_m = self._build_masks_np(pos_start, M)
            h_stance_rel = h_f32 - p.mu_raw_obj
            if p.V_lit.shape[1] > 0:
                x_c = h_stance_rel - (h_stance_rel @ p.V_lit) @ p.V_lit.T
            else:
                x_c = h_stance_rel

            if self.bank.gate_mode == "causal_ema":
                prev_g = None if self.stateless else self._gate_ema_by_layer.get(layer)
                W_g, w_prev_g = build_causal_ema_weight_matrix(M, self.bank.ema_rho, has_prev=(prev_g is not None))
                q_gate = np.matmul(W_g, x_c)
                if prev_g is not None:
                    q_gate = q_gate + w_prev_g[None, :, :] * prev_g[:, None, :]
                if not self.stateless:
                    self._gate_ema_by_layer[layer] = q_gate[:, -1, :].copy()
            else:
                q_gate = x_c

            # CRITICAL INVARIANT: Advance slow router EMA BEFORE O(1) dormant short-circuit!
            q_router = None
            if self.bank.router_mode == "rel_energy_decoupled":
                prev_r = None if self.stateless else self._router_ema_by_layer.get(layer)
                W_r, w_prev_r = build_causal_ema_weight_matrix(
                    M, self.bank.router_ema_rho, has_prev=(prev_r is not None)
                )
                q_router = np.matmul(W_r, x_c)
                if prev_r is not None:
                    q_router = q_router + w_prev_r[None, :, :] * prev_r[:, None, :]
                if not self.stateless:
                    self._router_ema_by_layer[layer] = q_router[:, -1, :].copy()

            if p.r_max == 0:
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h

            proj_g = (q_gate @ p.P_T_all).reshape(B, M, p.K, p.r_max)
            raw_e = np.sqrt(np.maximum(np.sum(proj_g * proj_g, axis=-1), 0.0))
            if self.bank.score_mode == "raw_energy":
                scores = raw_e
            else:
                den = np.sqrt(np.maximum(np.sum(q_gate * q_gate, axis=-1, keepdims=True), 0.0)) + 1e-6
                scores = raw_e / den

            gates = np.clip((scores - p.taus) / p.spans, 0.0, 1.0)
            gate_mask = (active_m * warmup_m)[None, :, None]
            gates = gates * gate_mask

            max_g = float(np.max(gates))
            if max_g <= 0.0:
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h
            mu_for_vneg_shift = None

        # Stage-2 routing & weight allocation
        G_t = np.max(gates, axis=-1, keepdims=True)  # [B, M, 1]
        k_eff = min(self.bank.top_k, p.K)

        if self.bank.router_mode == "rel_energy_decoupled":
            assert q_router is not None
            proj_r = (q_router @ p.P_T_all).reshape(B, M, p.K, p.r_max)
            r_raw = np.sqrt(np.maximum(np.sum(proj_r * proj_r, axis=-1), 0.0))
            r_den = np.sqrt(np.maximum(np.sum(q_router * q_router, axis=-1, keepdims=True), 0.0)) + 1e-6
            r_scores = r_raw / r_den
            rem = r_scores.copy()
            topk_mask = np.zeros_like(r_scores, dtype=np.float32)
            for _ in range(k_eff):
                idx = np.argmax(rem, axis=-1, keepdims=True)
                one_hot = np.zeros_like(r_scores, dtype=np.float32)
                np.put_along_axis(one_hot, idx, 1.0, axis=-1)
                topk_mask = np.maximum(topk_mask, one_hot)
                rem = np.where(one_hot > 0.5, -1e9, rem)
            r_sel = r_scores * topk_mask
            r_sq = r_sel * r_sel
            r_sq_sum = np.sum(r_sq, axis=-1, keepdims=True)
            weights = np.where(r_sq_sum > 1e-12, G_t * (r_sq / np.maximum(r_sq_sum, 1e-12)), 0.0)
        else:
            rem = gates.copy()
            topk_mask = np.zeros_like(gates, dtype=np.float32)
            for _ in range(k_eff):
                idx = np.argmax(rem, axis=-1, keepdims=True)
                one_hot = np.zeros_like(gates, dtype=np.float32)
                np.put_along_axis(one_hot, idx, 1.0, axis=-1)
                topk_mask = np.maximum(topk_mask, one_hot)
                rem = np.where(one_hot > 0.5, -1e9, rem)
            g_sel = gates * topk_mask
            g_sum = np.sum(g_sel, axis=-1, keepdims=True)
            weights = np.where(g_sum > 1e-12, G_t * (g_sel / np.maximum(g_sum, 1e-12)), 0.0)

        eff_coact = float(self._turn_coact_scale)
        if eff_coact <= 0.0:
            self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
            return h

        # Deficit-regulated push + optional foil suppression
        assert h_stance_rel is not None
        proj_u = h_stance_rel @ p.U.T
        if self.bank.deficit_regulated:
            deficit = np.clip(p.target_shifts - proj_u, 0.0, p.target_shifts)
        else:
            deficit = np.broadcast_to(p.target_shifts, proj_u.shape)
        delta = ((p.alpha * eff_coact) * weights * deficit) @ p.U

        if self.bank.beta_neg > 0.0:
            h_vneg = (h_stance_rel + mu_for_vneg_shift) if mu_for_vneg_shift is not None else h_f32
            neg_excess = np.maximum(h_vneg @ p.V_neg.T - p.neg_deadzones, 0.0)
            delta = delta - ((self.bank.beta_neg * eff_coact) * weights * neg_excess) @ p.V_neg

        delta = delta * gate_mask

        # Per-token L2 norm cap
        h_norm = np.sqrt(np.maximum(np.sum(h_f32 * h_f32, axis=-1, keepdims=True), 0.0)) + 1e-6
        d_norm_raw = np.sqrt(np.maximum(np.sum(delta * delta, axis=-1, keepdims=True), 0.0))
        max_d = self.bank.max_delta_ratio * h_norm
        scale = np.minimum(1.0, max_d / (d_norm_raw + 1e-12))
        delta = delta * scale

        actual_ratio = float(np.max((np.sqrt(np.maximum(np.sum(delta * delta, axis=-1), 0.0))) / h_norm[..., 0]))
        tokens_fired = int(np.sum(G_t > 0.0))
        self._record_audit(layer, M, max_g, tokens_fired, False, actual_ratio, is_decode=is_decode_call)

        out = np.where(d_norm_raw > 0.0, (h_f32 + delta).astype(orig_dtype, copy=False), h_orig_3d)
        return out[0] if squeeze_b else out

    # ---- PyTorch execution path ----
    def _apply_torch(self, layer: int, h: Any) -> Any:
        import torch

        p = self._packed[layer]
        if h.ndim not in (2, 3):
            raise ValueError(f"Slot2CognitionHook expects 2D or 3D hidden state, got shape {tuple(h.shape)}.")
        M = int(h.shape[-2])
        if M == 0:
            return h

        pos_start = 0 if self.stateless else self._seen_tokens_by_layer.get(layer, 0)
        if not self.stateless:
            self._seen_tokens_by_layer[layer] = pos_start + M

        is_decode_call = (
            (not self.stateless)
            and (self._isolation is not None)
            and (pos_start >= int(self._isolation.expected_prefill_tokens))
        )

        # Branch 2 fast path: Instant O(1) Post-User-Span Dormant Short-Circuit (zero matmuls / casts!)
        if self._is_chat_turn:
            assert self._isolation is not None
            _u0, u1 = self._isolation.user_probe_span
            if (
                (not self.stateless)
                and pos_start >= u1
                and self._chat_latched_ready.get(layer, False)
                and self._chat_latched_max_gate.get(layer, 0.0) <= 0.0
            ):
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h

        orig_dtype = h.dtype
        squeeze_b = h.ndim == 2
        h_orig_3d = h.unsqueeze(0) if squeeze_b else h
        h_f32 = h_orig_3d.to(dtype=torch.float32)
        B, _, D = h_f32.shape
        td = self._get_torch_layer_tensors(layer, h_f32.device)

        if self._is_chat_turn:
            assert self._isolation is not None
            _u0, u1 = self._isolation.user_probe_span
            positions, steer_mask_np, user_elig_np = self._build_chat_masks_np(pos_start, M)
            prev_sum = None if self.stateless else self._chat_sum_by_layer.get(layer)
            prev_cnt = 0.0 if self.stateless else float(self._chat_count_by_layer.get(layer, 0.0))

            h_stance_rel: Optional[Any] = None
            if np.any(user_elig_np > 0.0):
                h_stance_rel = h_f32 - td["mu_chat_obj"]
                if p.V_lit.shape[1] > 0:
                    x_c = h_stance_rel - torch.matmul(
                        torch.matmul(h_stance_rel, td["V_lit"]), td["V_lit"].transpose(0, 1)
                    )
                else:
                    x_c = h_stance_rel
                idx_m = np.arange(M, dtype=np.int64)
                L_np = np.where(idx_m[:, None] >= idx_m[None, :], user_elig_np[None, :], 0.0).astype(np.float32)
                L_t = torch.from_numpy(L_np).to(device=h_f32.device, dtype=torch.float32)
                chunk_S = torch.matmul(L_t, x_c)
                if prev_sum is not None:
                    chunk_S = chunk_S + prev_sum.to(device=h_f32.device, dtype=torch.float32).unsqueeze(1)
                chunk_C_np = prev_cnt + np.cumsum(user_elig_np, dtype=np.float64)
                if not self.stateless:
                    self._chat_sum_by_layer[layer] = chunk_S[:, -1, :].detach().clone()
                    self._chat_count_by_layer[layer] = float(chunk_C_np[-1])
            else:
                if prev_sum is None or prev_cnt <= 0.0:
                    if (not self.stateless) and (pos_start + M >= u1) and not self._chat_latched_ready.get(layer, False):
                        self._commit_chat_latch(layer, 0.0)
                    self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                    return h
                chunk_S = prev_sum.to(device=h_f32.device, dtype=torch.float32).unsqueeze(1).expand(B, M, D)
                chunk_C_np = np.full((M,), prev_cnt, dtype=np.float64)

            if p.r_max == 0:
                if (not self.stateless) and (pos_start + M >= u1) and not self._chat_latched_ready.get(layer, False):
                    self._commit_chat_latch(layer, 0.0)
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h

            needs_latch_commit = (
                (not self.stateless) and (pos_start + M >= u1) and not self._chat_latched_ready.get(layer, False)
            )
            if (not needs_latch_commit) and (not np.any(steer_mask_np > 0.0)):
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h

            scale_c_np = np.where(chunk_C_np > 0.0, 1.0 / np.maximum(chunk_C_np, 1.0), 0.0).astype(np.float32)
            scale_c_t = torch.from_numpy(scale_c_np).to(device=h_f32.device, dtype=torch.float32)[None, :, None]
            q_gate = chunk_S * scale_c_t
            q_router = q_gate

            proj_g = torch.matmul(q_gate, td["P_T_all"]).reshape(B, M, p.K, p.r_max)
            raw_e = torch.sqrt(torch.clamp(torch.sum(proj_g * proj_g, dim=-1), min=0.0))
            if self.bank.score_mode == "raw_energy":
                if self.bank.chat_ref_tokens > 1.0:
                    clt_np = np.minimum(
                        1.0,
                        np.sqrt(np.maximum(chunk_C_np, 0.0) / float(self.bank.chat_ref_tokens)),
                    ).astype(np.float32)
                    clt_t = torch.from_numpy(clt_np).to(device=h_f32.device, dtype=torch.float32)[None, :, None]
                    scores = raw_e * clt_t
                else:
                    scores = raw_e
            else:
                den = torch.sqrt(torch.clamp(torch.sum(q_gate * q_gate, dim=-1, keepdim=True), min=0.0)) + 1e-6
                scores = raw_e / den

            gates_raw = torch.clamp((scores - td["taus_chat"]) / td["spans_chat"], min=0.0, max=1.0)

            if (not self.stateless) and (pos_start + M >= u1) and not self._chat_latched_ready.get(layer, False):
                final_cnt = self._chat_count_by_layer.get(layer, 0.0)
                latched_g = float(gates_raw[:, -1, :].max().item()) if final_cnt >= 1.0 else 0.0
                self._commit_chat_latch(layer, latched_g)

            warmup_k = int(self.bank.ema_warmup_tokens)
            if warmup_k > 0:
                warmup_chat_np = ((chunk_C_np >= warmup_k) | ((positions >= u1) & (chunk_C_np >= 1.0))).astype(
                    np.float32
                )
            else:
                warmup_chat_np = (chunk_C_np >= 1.0).astype(np.float32)
            gate_mask = torch.from_numpy(steer_mask_np * warmup_chat_np).to(
                device=h_f32.device, dtype=torch.float32
            )[None, :, None]
            gates = gates_raw * gate_mask

            max_g = float(gates.max().item())
            if max_g <= 0.0:
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h
            if h_stance_rel is None:
                h_stance_rel = h_f32 - td["mu_chat_obj"]
            mu_for_vneg_shift: Optional[Any] = td["mu_raw_obj"]
        else:
            # Branch 1: Raw Mode (WMT21 / isolation=None) or legacy_continuous_ema
            active_m_np, warmup_m_np = self._build_masks_np(pos_start, M)
            gate_mask = torch.from_numpy(active_m_np * warmup_m_np).to(
                device=h_f32.device, dtype=torch.float32
            )[None, :, None]

            h_stance_rel = h_f32 - td["mu_raw_obj"]
            if p.V_lit.shape[1] > 0:
                x_c = h_stance_rel - torch.matmul(
                    torch.matmul(h_stance_rel, td["V_lit"]), td["V_lit"].transpose(0, 1)
                )
            else:
                x_c = h_stance_rel

            if self.bank.gate_mode == "causal_ema":
                prev_g = None if self.stateless else self._gate_ema_by_layer.get(layer)
                W_g_np, w_prev_g_np = build_causal_ema_weight_matrix(
                    M, self.bank.ema_rho, has_prev=(prev_g is not None)
                )
                W_g = torch.from_numpy(W_g_np).to(device=h_f32.device, dtype=torch.float32)
                q_gate = torch.matmul(W_g, x_c)
                if prev_g is not None:
                    w_prev_g = torch.from_numpy(w_prev_g_np).to(device=h_f32.device, dtype=torch.float32)
                    q_gate = q_gate + w_prev_g.unsqueeze(0) * prev_g.to(device=h_f32.device).unsqueeze(1)
                if not self.stateless:
                    self._gate_ema_by_layer[layer] = q_gate[:, -1, :].detach().clone()
            else:
                q_gate = x_c

            # CRITICAL INVARIANT: Advance slow router EMA BEFORE O(1) dormant short-circuit!
            q_router = None
            if self.bank.router_mode == "rel_energy_decoupled":
                prev_r = None if self.stateless else self._router_ema_by_layer.get(layer)
                W_r_np, w_prev_r_np = build_causal_ema_weight_matrix(
                    M, self.bank.router_ema_rho, has_prev=(prev_r is not None)
                )
                W_r = torch.from_numpy(W_r_np).to(device=h_f32.device, dtype=torch.float32)
                q_router = torch.matmul(W_r, x_c)
                if prev_r is not None:
                    w_prev_r = torch.from_numpy(w_prev_r_np).to(device=h_f32.device, dtype=torch.float32)
                    q_router = q_router + w_prev_r.unsqueeze(0) * prev_r.to(device=h_f32.device).unsqueeze(1)
                if not self.stateless:
                    self._router_ema_by_layer[layer] = q_router[:, -1, :].detach().clone()

            if p.r_max == 0:
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h

            proj_g = torch.matmul(q_gate, td["P_T_all"]).reshape(B, M, p.K, p.r_max)
            raw_e = torch.sqrt(torch.clamp(torch.sum(proj_g * proj_g, dim=-1), min=0.0))
            if self.bank.score_mode == "raw_energy":
                scores = raw_e
            else:
                den = torch.sqrt(torch.clamp(torch.sum(q_gate * q_gate, dim=-1, keepdim=True), min=0.0)) + 1e-6
                scores = raw_e / den

            gates = torch.clamp((scores - td["taus"]) / td["spans"], min=0.0, max=1.0) * gate_mask
            max_g = float(gates.max().item())
            if max_g <= 0.0:
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h
            mu_for_vneg_shift = None

        G_t = torch.max(gates, dim=-1, keepdim=True).values
        k_eff = min(self.bank.top_k, p.K)

        if self.bank.router_mode == "rel_energy_decoupled":
            assert q_router is not None
            proj_r = torch.matmul(q_router, td["P_T_all"]).reshape(B, M, p.K, p.r_max)
            r_raw = torch.sqrt(torch.clamp(torch.sum(proj_r * proj_r, dim=-1), min=0.0))
            r_den = torch.sqrt(torch.clamp(torch.sum(q_router * q_router, dim=-1, keepdim=True), min=0.0)) + 1e-6
            r_scores = r_raw / r_den
            rem = r_scores.clone()
            topk_mask = torch.zeros_like(r_scores)
            for _ in range(k_eff):
                idx = torch.argmax(rem, dim=-1, keepdim=True)
                one_hot = torch.zeros_like(r_scores).scatter_(-1, idx, 1.0)
                topk_mask = torch.maximum(topk_mask, one_hot)
                rem = torch.where(one_hot > 0.5, torch.full_like(rem, -1e9), rem)
            r_sel = r_scores * topk_mask
            r_sq = r_sel * r_sel
            r_sq_sum = torch.sum(r_sq, dim=-1, keepdim=True)
            weights = torch.where(
                r_sq_sum > 1e-12, G_t * (r_sq / torch.clamp(r_sq_sum, min=1e-12)), torch.zeros_like(r_sq)
            )
        else:
            rem = gates.clone()
            topk_mask = torch.zeros_like(gates)
            for _ in range(k_eff):
                idx = torch.argmax(rem, dim=-1, keepdim=True)
                one_hot = torch.zeros_like(gates).scatter_(-1, idx, 1.0)
                topk_mask = torch.maximum(topk_mask, one_hot)
                rem = torch.where(one_hot > 0.5, torch.full_like(rem, -1e9), rem)
            g_sel = gates * topk_mask
            g_sum = torch.sum(g_sel, dim=-1, keepdim=True)
            weights = torch.where(
                g_sum > 1e-12, G_t * (g_sel / torch.clamp(g_sum, min=1e-12)), torch.zeros_like(g_sel)
            )

        eff_coact = float(self._turn_coact_scale)
        if eff_coact <= 0.0:
            self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
            return h

        assert h_stance_rel is not None
        proj_u = torch.matmul(h_stance_rel, td["U"].transpose(0, 1))
        if self.bank.deficit_regulated:
            deficit = torch.clamp(td["target_shifts"] - proj_u, min=0.0)
            deficit = torch.minimum(deficit, td["target_shifts"])
        else:
            deficit = td["target_shifts"].expand_as(proj_u)
        delta = torch.matmul((p.alpha * eff_coact) * weights * deficit, td["U"])

        if self.bank.beta_neg > 0.0:
            h_vneg = (h_stance_rel + mu_for_vneg_shift) if mu_for_vneg_shift is not None else h_f32
            neg_excess = torch.clamp(torch.matmul(h_vneg, td["V_neg"].transpose(0, 1)) - td["neg_deadzones"], min=0.0)
            delta = delta - torch.matmul((self.bank.beta_neg * eff_coact) * weights * neg_excess, td["V_neg"])

        delta = delta * gate_mask

        h_norm = torch.sqrt(torch.clamp(torch.sum(h_f32 * h_f32, dim=-1, keepdim=True), min=0.0)) + 1e-6
        d_norm_raw = torch.sqrt(torch.clamp(torch.sum(delta * delta, dim=-1, keepdim=True), min=0.0))
        max_d = self.bank.max_delta_ratio * h_norm
        scale = torch.clamp(max_d / (d_norm_raw + 1e-12), max=1.0)
        delta = delta * scale

        actual_ratio = float(
            (torch.sqrt(torch.clamp(torch.sum(delta * delta, dim=-1), min=0.0)) / h_norm[..., 0]).max().item()
        )
        tokens_fired = int((G_t > 0.0).sum().item())
        self._record_audit(layer, M, max_g, tokens_fired, False, actual_ratio, is_decode=is_decode_call)

        out = torch.where(d_norm_raw > 0.0, (h_f32 + delta).to(dtype=orig_dtype), h_orig_3d)
        return out.squeeze(0) if squeeze_b else out

    # ---- MLX execution path ----
    def _apply_mlx(self, layer: int, h: Any, mx_mod: Optional[Any] = None) -> Any:
        if mx_mod is None:
            import mlx.core as mx
        else:
            mx = mx_mod

        p = self._packed[layer]
        if len(h.shape) not in (2, 3):
            raise ValueError(f"Slot2CognitionHook expects 2D or 3D hidden state, got shape {h.shape}.")
        M = int(h.shape[-2])
        if M == 0:
            return h

        pos_start = 0 if self.stateless else self._seen_tokens_by_layer.get(layer, 0)
        if not self.stateless:
            self._seen_tokens_by_layer[layer] = pos_start + M

        is_decode_call = (
            (not self.stateless)
            and (self._isolation is not None)
            and (pos_start >= int(self._isolation.expected_prefill_tokens))
        )

        # Branch 2 fast path: Instant O(1) Post-User-Span Dormant Short-Circuit (zero matmuls / casts!)
        if self._is_chat_turn:
            assert self._isolation is not None
            _u0, u1 = self._isolation.user_probe_span
            if (
                (not self.stateless)
                and pos_start >= u1
                and self._chat_latched_ready.get(layer, False)
                and self._chat_latched_max_gate.get(layer, 0.0) <= 0.0
            ):
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h

        orig_dtype = h.dtype
        squeeze_b = len(h.shape) == 2
        h_orig_3d = h[None, :, :] if squeeze_b else h
        h_f32 = h_orig_3d.astype(mx.float32)
        B, _, D = int(h_f32.shape[0]), int(h_f32.shape[1]), int(h_f32.shape[2])
        md = self._get_mlx_layer_tensors(layer, mx)

        if self._is_chat_turn:
            assert self._isolation is not None
            _u0, u1 = self._isolation.user_probe_span
            positions, steer_mask_np, user_elig_np = self._build_chat_masks_np(pos_start, M)
            prev_sum = None if self.stateless else self._chat_sum_by_layer.get(layer)
            prev_cnt = 0.0 if self.stateless else float(self._chat_count_by_layer.get(layer, 0.0))

            h_stance_rel: Optional[Any] = None
            if np.any(user_elig_np > 0.0):
                h_stance_rel = h_f32 - md["mu_chat_obj"]
                if p.V_lit.shape[1] > 0:
                    x_c = h_stance_rel - mx.matmul(
                        mx.matmul(h_stance_rel, md["V_lit"]), mx.transpose(md["V_lit"])
                    )
                else:
                    x_c = h_stance_rel
                idx_m = np.arange(M, dtype=np.int64)
                L_np = np.where(idx_m[:, None] >= idx_m[None, :], user_elig_np[None, :], 0.0).astype(np.float32)
                L_m = mx.array(L_np, dtype=mx.float32)
                chunk_S = mx.matmul(L_m, x_c)
                if prev_sum is not None:
                    chunk_S = chunk_S + prev_sum[:, None, :]
                chunk_C_np = prev_cnt + np.cumsum(user_elig_np, dtype=np.float64)
                if not self.stateless:
                    last_s = chunk_S[:, -1, :]
                    mx.eval(last_s)
                    self._chat_sum_by_layer[layer] = last_s
                    self._chat_count_by_layer[layer] = float(chunk_C_np[-1])
            else:
                if prev_sum is None or prev_cnt <= 0.0:
                    if (not self.stateless) and (pos_start + M >= u1) and not self._chat_latched_ready.get(layer, False):
                        self._commit_chat_latch(layer, 0.0)
                    self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                    return h
                chunk_S = mx.broadcast_to(prev_sum[:, None, :], (B, M, D))
                chunk_C_np = np.full((M,), prev_cnt, dtype=np.float64)

            if p.r_max == 0:
                if (not self.stateless) and (pos_start + M >= u1) and not self._chat_latched_ready.get(layer, False):
                    self._commit_chat_latch(layer, 0.0)
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h

            needs_latch_commit = (
                (not self.stateless) and (pos_start + M >= u1) and not self._chat_latched_ready.get(layer, False)
            )
            if (not needs_latch_commit) and (not np.any(steer_mask_np > 0.0)):
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h

            scale_c_np = np.where(chunk_C_np > 0.0, 1.0 / np.maximum(chunk_C_np, 1.0), 0.0).astype(np.float32)
            scale_c_m = mx.array(scale_c_np, dtype=mx.float32)[None, :, None]
            q_gate = chunk_S * scale_c_m
            q_router = q_gate

            proj_g = mx.reshape(mx.matmul(q_gate, md["P_T_all"]), (B, M, p.K, p.r_max))
            raw_e = mx.sqrt(mx.maximum(mx.sum(proj_g * proj_g, axis=-1), 0.0))
            if self.bank.score_mode == "raw_energy":
                if self.bank.chat_ref_tokens > 1.0:
                    clt_np = np.minimum(
                        1.0,
                        np.sqrt(np.maximum(chunk_C_np, 0.0) / float(self.bank.chat_ref_tokens)),
                    ).astype(np.float32)
                    clt_m = mx.array(clt_np, dtype=mx.float32)[None, :, None]
                    scores = raw_e * clt_m
                else:
                    scores = raw_e
            else:
                den = mx.sqrt(mx.maximum(mx.sum(q_gate * q_gate, axis=-1, keepdims=True), 0.0)) + 1e-6
                scores = raw_e / den

            gates_raw = mx.clip((scores - md["taus_chat"]) / md["spans_chat"], 0.0, 1.0)

            if (not self.stateless) and (pos_start + M >= u1) and not self._chat_latched_ready.get(layer, False):
                final_cnt = self._chat_count_by_layer.get(layer, 0.0)
                if final_cnt >= 1.0:
                    lg_arr = mx.max(gates_raw[:, -1, :])
                    mx.eval(lg_arr)
                    latched_g = float(lg_arr.item())
                else:
                    latched_g = 0.0
                self._commit_chat_latch(layer, latched_g)

            warmup_k = int(self.bank.ema_warmup_tokens)
            if warmup_k > 0:
                warmup_chat_np = ((chunk_C_np >= warmup_k) | ((positions >= u1) & (chunk_C_np >= 1.0))).astype(
                    np.float32
                )
            else:
                warmup_chat_np = (chunk_C_np >= 1.0).astype(np.float32)
            gate_mask = mx.array(steer_mask_np * warmup_chat_np, dtype=mx.float32)[None, :, None]
            gates = gates_raw * gate_mask

            max_g_arr = mx.max(gates)
            mx.eval(max_g_arr)
            max_g = float(max_g_arr.item())
            if max_g <= 0.0:
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h
            if h_stance_rel is None:
                h_stance_rel = h_f32 - md["mu_chat_obj"]
            mu_for_vneg_shift: Optional[Any] = md["mu_raw_obj"]
        else:
            # Branch 1: Raw Mode (WMT21 / isolation=None) or legacy_continuous_ema
            active_m_np, warmup_m_np = self._build_masks_np(pos_start, M)
            gate_mask = mx.array(active_m_np * warmup_m_np, dtype=mx.float32)[None, :, None]

            h_stance_rel = h_f32 - md["mu_raw_obj"]
            if p.V_lit.shape[1] > 0:
                x_c = h_stance_rel - mx.matmul(
                    mx.matmul(h_stance_rel, md["V_lit"]), mx.transpose(md["V_lit"])
                )
            else:
                x_c = h_stance_rel

            if self.bank.gate_mode == "causal_ema":
                prev_g = None if self.stateless else self._gate_ema_by_layer.get(layer)
                W_g_np, w_prev_g_np = build_causal_ema_weight_matrix(
                    M, self.bank.ema_rho, has_prev=(prev_g is not None)
                )
                W_g = mx.array(W_g_np, dtype=mx.float32)
                q_gate = mx.matmul(W_g, x_c)
                if prev_g is not None:
                    w_prev_g = mx.array(w_prev_g_np, dtype=mx.float32)[None, :, :]
                    q_gate = q_gate + w_prev_g * prev_g[:, None, :]
                if not self.stateless:
                    self._gate_ema_by_layer[layer] = q_gate[:, -1, :]
            else:
                q_gate = x_c

            # CRITICAL INVARIANT: Advance slow router EMA BEFORE O(1) dormant short-circuit!
            q_router = None
            if self.bank.router_mode == "rel_energy_decoupled":
                prev_r = None if self.stateless else self._router_ema_by_layer.get(layer)
                W_r_np, w_prev_r_np = build_causal_ema_weight_matrix(
                    M, self.bank.router_ema_rho, has_prev=(prev_r is not None)
                )
                W_r = mx.array(W_r_np, dtype=mx.float32)
                q_router = mx.matmul(W_r, x_c)
                if prev_r is not None:
                    w_prev_r = mx.array(w_prev_r_np, dtype=mx.float32)[None, :, :]
                    q_router = q_router + w_prev_r * prev_r[:, None, :]
                if not self.stateless:
                    self._router_ema_by_layer[layer] = q_router[:, -1, :]

            if p.r_max == 0:
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h

            proj_g = mx.reshape(mx.matmul(q_gate, md["P_T_all"]), (B, M, p.K, p.r_max))
            raw_e = mx.sqrt(mx.maximum(mx.sum(proj_g * proj_g, axis=-1), 0.0))
            if self.bank.score_mode == "raw_energy":
                scores = raw_e
            else:
                den = mx.sqrt(mx.maximum(mx.sum(q_gate * q_gate, axis=-1, keepdims=True), 0.0)) + 1e-6
                scores = raw_e / den

            gates = mx.clip((scores - md["taus"]) / md["spans"], 0.0, 1.0) * gate_mask
            max_g_arr = mx.max(gates)
            mx.eval(max_g_arr)
            max_g = float(max_g_arr.item())
            if max_g <= 0.0:
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h
            mu_for_vneg_shift = None

        G_t = mx.max(gates, axis=-1, keepdims=True)
        k_eff = min(self.bank.top_k, p.K)
        k_arange = mx.arange(p.K, dtype=mx.int32)[None, None, :]

        if self.bank.router_mode == "rel_energy_decoupled":
            assert q_router is not None
            proj_r = mx.reshape(mx.matmul(q_router, md["P_T_all"]), (B, M, p.K, p.r_max))
            r_raw = mx.sqrt(mx.maximum(mx.sum(proj_r * proj_r, axis=-1), 0.0))
            r_den = mx.sqrt(mx.maximum(mx.sum(q_router * q_router, axis=-1, keepdims=True), 0.0)) + 1e-6
            r_scores = r_raw / r_den
            rem = r_scores
            topk_mask = mx.zeros_like(r_scores)
            for _ in range(k_eff):
                idx = mx.argmax(rem, axis=-1, keepdims=True)
                one_hot = (k_arange == idx).astype(mx.float32)
                topk_mask = mx.maximum(topk_mask, one_hot)
                rem = mx.where(one_hot > 0.5, -1e9, rem)
            r_sel = r_scores * topk_mask
            r_sq = r_sel * r_sel
            r_sq_sum = mx.sum(r_sq, axis=-1, keepdims=True)
            weights = mx.where(r_sq_sum > 1e-12, G_t * (r_sq / mx.maximum(r_sq_sum, 1e-12)), 0.0)
        else:
            rem = gates
            topk_mask = mx.zeros_like(gates)
            for _ in range(k_eff):
                idx = mx.argmax(rem, axis=-1, keepdims=True)
                one_hot = (k_arange == idx).astype(mx.float32)
                topk_mask = mx.maximum(topk_mask, one_hot)
                rem = mx.where(one_hot > 0.5, -1e9, rem)
            g_sel = gates * topk_mask
            g_sum = mx.sum(g_sel, axis=-1, keepdims=True)
            weights = mx.where(g_sum > 1e-12, G_t * (g_sel / mx.maximum(g_sum, 1e-12)), 0.0)

        eff_coact = float(self._turn_coact_scale)
        if eff_coact <= 0.0:
            self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
            return h

        assert h_stance_rel is not None
        proj_u = mx.matmul(h_stance_rel, mx.transpose(md["U"]))
        if self.bank.deficit_regulated:
            deficit = mx.minimum(mx.maximum(md["target_shifts"] - proj_u, 0.0), md["target_shifts"])
        else:
            deficit = mx.broadcast_to(md["target_shifts"], proj_u.shape)
        delta = mx.matmul(mx.array(float(p.alpha * eff_coact), dtype=mx.float32) * weights * deficit, md["U"])

        if self.bank.beta_neg > 0.0:
            h_vneg = (h_stance_rel + mu_for_vneg_shift) if mu_for_vneg_shift is not None else h_f32
            neg_excess = mx.maximum(mx.matmul(h_vneg, mx.transpose(md["V_neg"])) - md["neg_deadzones"], 0.0)
            delta = delta - mx.matmul(mx.array(float(self.bank.beta_neg * eff_coact), dtype=mx.float32) * weights * neg_excess, md["V_neg"])

        delta = delta * gate_mask

        h_norm = mx.sqrt(mx.maximum(mx.sum(h_f32 * h_f32, axis=-1, keepdims=True), 0.0)) + 1e-6
        d_norm_raw = mx.sqrt(mx.maximum(mx.sum(delta * delta, axis=-1, keepdims=True), 0.0))
        max_d = self.bank.max_delta_ratio * h_norm
        scale = mx.minimum(1.0, max_d / (d_norm_raw + 1e-12))
        delta = delta * scale

        ratio_arr = mx.max(mx.sqrt(mx.maximum(mx.sum(delta * delta, axis=-1), 0.0)) / h_norm[..., 0])
        fired_arr = mx.sum((G_t > 0.0).astype(mx.int32))
        mx.eval(ratio_arr, fired_arr)
        self._record_audit(
            layer, M, max_g, int(fired_arr.item()), False, float(ratio_arr.item()), is_decode=is_decode_call
        )

        out = mx.where(d_norm_raw > 0.0, (h_f32 + delta).astype(orig_dtype), h_orig_3d)
        return out[0] if squeeze_b else out

    def apply_layer(self, layer: int, h: Any) -> Any:
        """Apply Slot 2 multi-topic residual steering at `layer` across NumPy, PyTorch, or MLX."""
        l_int = int(layer)
        if l_int not in self._packed:
            return h
        if _is_torch_tensor(h):
            return self._apply_torch(l_int, h)
        if _is_mlx_array(h):
            return self._apply_mlx(l_int, h)
        if isinstance(h, np.ndarray):
            return self._apply_numpy(l_int, h)
        if hasattr(h, "_mx_shim"):
            return self._apply_mlx(l_int, h, mx_mod=h._mx_shim)
        return self._apply_numpy(l_int, np.asarray(h))

    def make_modifiers(self) -> Dict[int, Callable[[Any], Any]]:
        """Return `{layer: modifier_fn}` dict compatible with multi-slot hook composition."""
        mods: Dict[int, Callable[[Any], Any]] = {}
        for l_int in self.bank.layers:
            def _make_mod(target_l: int) -> Callable[[Any], Any]:
                def _mod(h: Any) -> Any:
                    return self.apply_layer(target_l, h)
                return _mod
            mods[l_int] = _make_mod(l_int)
        return mods

    def summarize_turn_audit(self) -> Dict[str, Any]:
        """Return structured per-layer and aggregate telemetry summary for the current turn."""
        per_layer = {str(l): copy.deepcopy(d) for l, d in sorted(self._audit_by_layer.items())}
        total_calls = sum(int(d["calls"]) for d in self._audit_by_layer.values())
        total_sc = sum(int(d["short_circuits"]) for d in self._audit_by_layer.values())
        total_dec_calls = sum(int(d.get("decode_calls", 0)) for d in self._audit_by_layer.values())
        total_dec_sc = sum(int(d.get("decode_short_circuits", 0)) for d in self._audit_by_layer.values())
        total_seen = sum(int(d["tokens_seen"]) for d in self._audit_by_layer.values())
        total_fired = sum(int(d["tokens_fired"]) for d in self._audit_by_layer.values())
        max_gate = max((float(d["max_gate"]) for d in self._audit_by_layer.values()), default=0.0)
        max_dr = max((float(d["max_delta_ratio"]) for d in self._audit_by_layer.values()), default=0.0)
        chat_latched = any(bool(d.get("chat_gate_latched", False)) for d in self._audit_by_layer.values())
        dec_latched_trig = any(
            bool(d.get("decode_latched_triggered", False)) for d in self._audit_by_layer.values()
        )
        latched_max_g = max(
            (float(d.get("latched_max_gate", 0.0)) for d in self._audit_by_layer.values()),
            default=0.0,
        )
        return {
            "persona_id": self.bank.persona_id,
            "layers": list(self.bank.layers),
            "score_mode": self.bank.score_mode,
            "gate_mode": self.bank.gate_mode,
            "chat_gate_mode": self.bank.chat_gate_mode,
            "is_chat_turn": bool(self._is_chat_turn),
            "router_mode": self.bank.router_mode,
            "total_calls": total_calls,
            "total_short_circuits": total_sc,
            "short_circuit_rate": (total_sc / total_calls) if total_calls > 0 else 0.0,
            "decode_calls": total_dec_calls,
            "decode_short_circuits": total_dec_sc,
            "decode_short_circuit_rate": (total_dec_sc / total_dec_calls) if total_dec_calls > 0 else 0.0,
            "chat_gate_latched": chat_latched,
            "decode_latched_triggered": dec_latched_trig,
            "latched_max_gate": latched_max_g,
            "tokens_seen": total_seen,
            "tokens_fired": total_fired,
            "max_gate": max_gate,
            "max_delta_ratio": max_dr,
            "turn_coact_scale": float(self._turn_coact_scale),
            "per_layer": per_layer,
        }


__all__ = [
    "CARTRIDGE_SLOT2_COGNITION_FORMAT_ID",
    "DEFAULT_CLUSTER_LAYER",
    "DEFAULT_MODE_A_LAYERS",
    "DEFAULT_MODE_B_LAYERS",
    "LEGAL_CHAT_GATE_MODES",
    "LEGAL_GATE_MODES",
    "LEGAL_PARTITION_MODES",
    "LEGAL_ROUTER_MODES",
    "LEGAL_SCORE_MODES",
    "Slot2CognitionBank",
    "Slot2CognitionHook",
    "Slot2LayerBank",
    "Slot2LayerClusterParam",
    "TopicClusterPartition",
    "TopicClusterSpec",
    "_mlx_available",
    "agglomerative_average_linkage_cosine",
    "build_causal_ema_weight_matrix",
    "compile_slot2_cognition_bank",
    "compute_global_axis_b",
    "compute_topic_score_np",
    "fit_literary_shell_basis",
    "orthonormalize_columns",
    "partition_value_quotes_multitopic",
    "project_out_orthonormal",
    "simulate_causal_ema_sequence_np",
    "unit_vector_f64",
]
