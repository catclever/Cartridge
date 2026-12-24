"""
Slot 3 (`Attitude`) Zero-SAE MultiLayerValueTree + `#049` ValueForest + `#050 v2`
LeadAntiCapitulationSpec (Token-0) & Manifest v2.6 Validator
(`pipeline/runtime/slot3_attitude.py`).

100% lossless `.safetensors` wire-format compatible with upstream `invoker` ValueTree /
ValueForest banks (`cartridge_v2_5_multilayer_value_tree_v1`), implementing:
  - Zero-SAE `ResidualSteerSlice` (`carrier_mode="residual_low_rank"`) with optional
    strictly-orthogonal foil-augmented anti-capitulation tube (`V_suppress`, `max|dot| < 1e-5`).
  - `#049` `ValueForestTopology` & `arbitrate_value_forest_gates` with `< 1e-5` parity
    across `NumPy`, `PyTorch`, and `MLX`.
  - `#050 v2` `LeadAntiCapitulationSpec` Token-0 (`N-1`) + lead-window one-sided
    suppression with exact chunked-prefill invariance (`<= 1e-5`).
  - Cartridge v2.6 `TurnProbeIsolationSpec` (`user_probe_span`, `splice_span`,
    `exclude_spliced` -> `spliced_delta == 0.0`, 1-token final prefill chunk `_decode_step == 0`).
  - Strict Manifest v2.6 contract exporter & validator (rejecting 4-bit precision,
    `softplus_floor > 0`, `apply_b_dec_to_input == True`, pre-user soft tokens, or
    non-`exclude_spliced` prefill steering).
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

from pipeline.libs.hf_resolver import validate_v2_1_precision
from pipeline.runtime.gearbox import TurnProbeIsolationSpec

CARTRIDGE_MULTILAYER_VALUE_TREE_FORMAT_ID: str = "cartridge_v2_5_multilayer_value_tree_v1"
CARTRIDGE_ATTITUDE_V2_6_SCHEMA_VERSION: str = "2.6"
CARTRIDGE_LEAD_ANTI_CAPITULATION_FORMAT_ID: str = "cartridge_v2_7_lead_anti_capitulation_v1"

LEGAL_CARRIER_MODES: Tuple[str, ...] = ("residual_low_rank",)
LEGAL_PROBE_AGGREGATIONS: Tuple[str, ...] = ("uniform_mean", "recency_ramp", "score_lme")
LEGAL_CROSS_TREE_MODES: Tuple[str, ...] = (
    "winner_take_most",
    "winner_take_most_peak",
    "unweighted",
    "hard_top_k",
    "independent",
)
LEGAL_PROBE_SPACES: Tuple[str, ...] = ("auto", "full_d", "subspace")
LEGAL_GATE_ACTIVATIONS: Tuple[str, ...] = ("auto", "tanh", "linear")
_FORBIDDEN_SOFTPLUS_MODES = frozenset(
    {"softplus", "softplus_floor", "deprecated_softplus", "baseline_deprecated_softplus"}
)


def _coerce_isolation_spec(
    isolation: Optional[Union[TurnProbeIsolationSpec, Mapping[str, Any]]],
) -> Optional[TurnProbeIsolationSpec]:
    """Coerce `TurnProbeIsolationSpec`, serialized dict/Mapping, or `None`."""
    if isolation is None:
        return None
    if isinstance(isolation, TurnProbeIsolationSpec):
        return isolation
    if isinstance(isolation, Mapping):
        return TurnProbeIsolationSpec.from_dict(isolation)
    raise TypeError(
        f"isolation must be TurnProbeIsolationSpec, Mapping, or None; got {type(isolation).__name__}."
    )


def _is_mlx_array(x: Any) -> bool:
    return type(x).__module__.startswith("mlx.")


def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch")


def _check_zero_softplus_and_bdec(cfg: Mapping[str, Any], *, owner: str = "MultiLayerValueTreeBank") -> None:
    sf = cfg.get("softplus_floor", 0.0)
    if sf is not None and float(sf) > 0.0:
        raise ValueError(f"{owner} strictly forbids softplus_floor > 0 (got {sf}).")
    cm = str(cfg.get("clamp_mode") or "").strip().lower()
    if cm in _FORBIDDEN_SOFTPLUS_MODES:
        raise ValueError(f"{owner} strictly forbids deprecated softplus clamp_mode='{cm}'.")
    if bool(cfg.get("apply_b_dec_to_input", False)):
        raise ValueError(f"{owner} requires apply_b_dec_to_input=False for zero-SAE residual steering.")


# ---------------------------------------------------------------------------
# Dataclasses: ValueTree, ValueForest & LeadAntiCapitulationSpec
# ---------------------------------------------------------------------------


@dataclass
class AfterglowImpulseSpec:
    """Optional cross-slot Afterglow impulse descriptor."""

    channel: str = "none"
    impulse_gain: float = 0.0
    fire_threshold: float = 0.25

    def __post_init__(self) -> None:
        self.channel = str(self.channel or "none").strip() or "none"
        self.impulse_gain = float(self.impulse_gain)
        self.fire_threshold = float(self.fire_threshold)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "channel": self.channel,
            "impulse_gain": float(self.impulse_gain),
            "fire_threshold": float(self.fire_threshold),
        }

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> "AfterglowImpulseSpec":
        if not isinstance(data, Mapping):
            return cls()
        return cls(
            channel=str(data.get("channel", "none")),
            impulse_gain=float(data.get("impulse_gain", 0.0)),
            fire_threshold=float(data.get("fire_threshold", 0.25)),
        )


@dataclass
class ResidualSteerSlice:
    """
    Zero-SAE low-rank residual steering slice (`V_steer [1<=r<=2, D]`) with optional
    strictly-orthogonal foil-augmented anti-capitulation tube (`V_suppress [1..4, D]`).
    """

    layer: int
    V_steer: np.ndarray              # [r, D] float32, 1 <= r <= 2
    target_shifts: np.ndarray        # [r] float32
    neutral_mean_dst: np.ndarray     # [D] float32
    alpha_res: float = 1.0
    max_delta_ratio: float = 0.20
    V_suppress: Optional[np.ndarray] = None       # [1..4, D] float32, orth to V_steer
    pos_mean_dst: Optional[np.ndarray] = None     # [D] float32
    pos_safe_radius: Optional[np.ndarray] = None  # [r_sup] float32
    beta_suppress: float = 0.0

    def __post_init__(self) -> None:
        self.layer = int(self.layer)
        vs = np.ascontiguousarray(self.V_steer, dtype=np.float32)
        if vs.ndim == 1:
            vs = vs[None, :]
        if vs.ndim != 2 or not (1 <= vs.shape[0] <= 2) or vs.shape[1] <= 0:
            raise ValueError(
                f"ResidualSteerSlice(L{self.layer}).V_steer must have shape [1<=r<=2, D>0], got {vs.shape}."
            )
        self.V_steer = vs
        r, d = int(vs.shape[0]), int(vs.shape[1])

        self.target_shifts = np.ascontiguousarray(self.target_shifts, dtype=np.float32).reshape(-1)
        if self.target_shifts.shape != (r,):
            raise ValueError(
                f"ResidualSteerSlice(L{self.layer}).target_shifts shape {self.target_shifts.shape} != ({r},)."
            )
        self.neutral_mean_dst = np.ascontiguousarray(self.neutral_mean_dst, dtype=np.float32).reshape(-1)
        if self.neutral_mean_dst.shape != (d,):
            raise ValueError(
                f"ResidualSteerSlice(L{self.layer}).neutral_mean_dst shape {self.neutral_mean_dst.shape} != ({d},)."
            )
        self.alpha_res = float(self.alpha_res)
        self.max_delta_ratio = float(self.max_delta_ratio)
        self.beta_suppress = float(self.beta_suppress)

        if self.V_suppress is not None:
            vsup = np.ascontiguousarray(self.V_suppress, dtype=np.float32)
            if vsup.size == 0:
                self.V_suppress = None
                self.pos_mean_dst = None
                self.pos_safe_radius = None
            else:
                if vsup.ndim == 1:
                    vsup = vsup[None, :]
                if vsup.ndim != 2 or not (1 <= vsup.shape[0] <= 4) or vsup.shape[1] != d:
                    raise ValueError(
                        f"ResidualSteerSlice(L{self.layer}).V_suppress must have shape [1..4, {d}], got {vsup.shape}."
                    )
                # Verify strict orthogonality V_suppress ⟂ V_steer (max|dot| < 1e-5)
                dot_mat = np.abs(vsup.astype(np.float64) @ vs.astype(np.float64).T)
                max_dot = float(np.max(dot_mat)) if dot_mat.size > 0 else 0.0
                if max_dot >= 1e-5:
                    raise ValueError(
                        f"ResidualSteerSlice(L{self.layer}) V_suppress must be strictly orthogonal to "
                        f"V_steer (max|dot|={max_dot:.2e} >= 1e-5)."
                    )
                self.V_suppress = vsup
                r_sup = int(vsup.shape[0])
                if self.pos_mean_dst is None:
                    self.pos_mean_dst = self.neutral_mean_dst.copy()
                else:
                    self.pos_mean_dst = np.ascontiguousarray(self.pos_mean_dst, dtype=np.float32).reshape(-1)
                    if self.pos_mean_dst.shape != (d,):
                        raise ValueError(
                            f"ResidualSteerSlice(L{self.layer}).pos_mean_dst shape {self.pos_mean_dst.shape} != ({d},)."
                        )
                if self.pos_safe_radius is None:
                    self.pos_safe_radius = np.zeros((r_sup,), dtype=np.float32)
                else:
                    self.pos_safe_radius = np.ascontiguousarray(self.pos_safe_radius, dtype=np.float32).reshape(-1)
                    if self.pos_safe_radius.shape != (r_sup,):
                        raise ValueError(
                            f"ResidualSteerSlice(L{self.layer}).pos_safe_radius shape "
                            f"{self.pos_safe_radius.shape} != ({r_sup},)."
                        )

    @property
    def d_model(self) -> int:
        return int(self.V_steer.shape[1])

    @property
    def rank(self) -> int:
        return int(self.V_steer.shape[0])

    @property
    def suppress_rank(self) -> int:
        return int(self.V_suppress.shape[0]) if self.V_suppress is not None else 0


@dataclass
class TapAIntentionProbeSpec:
    """Pre-generation `<|im_end|>` / `pre_splice` secular-drift & cluster intention probe."""

    probe_layers: Tuple[int, ...]
    secular_drift_dir_by_layer: Dict[int, np.ndarray]
    drift_deadzone_by_layer: Dict[int, float]
    drift_scale_by_layer: Dict[int, float]
    cluster_protos_by_layer: Dict[int, np.ndarray]      # [C, D] float32
    cluster_deadzones_by_layer: Dict[int, np.ndarray]   # [C] float32
    cluster_scales_by_layer: Dict[int, np.ndarray]      # [C] float32
    tap_a_mode: str = "pre_splice"                      # "im_end" | "pre_splice"
    drift_weight: float = 0.5
    proto_weight: float = 0.5

    def __post_init__(self) -> None:
        self.probe_layers = tuple(sorted({int(l) for l in self.probe_layers}))
        self.tap_a_mode = str(self.tap_a_mode or "pre_splice").strip().lower()
        self.drift_weight = float(self.drift_weight)
        self.proto_weight = float(self.proto_weight)
        self.secular_drift_dir_by_layer = {
            int(k): np.ascontiguousarray(v, dtype=np.float32).reshape(-1)
            for k, v in self.secular_drift_dir_by_layer.items()
        }
        self.drift_deadzone_by_layer = {int(k): float(v) for k, v in self.drift_deadzone_by_layer.items()}
        self.drift_scale_by_layer = {int(k): max(float(v), 1e-6) for k, v in self.drift_scale_by_layer.items()}
        self.cluster_protos_by_layer = {
            int(k): np.ascontiguousarray(v, dtype=np.float32)
            for k, v in self.cluster_protos_by_layer.items()
        }
        self.cluster_deadzones_by_layer = {
            int(k): np.ascontiguousarray(v, dtype=np.float32).reshape(-1)
            for k, v in self.cluster_deadzones_by_layer.items()
        }
        self.cluster_scales_by_layer = {
            int(k): np.maximum(np.ascontiguousarray(v, dtype=np.float32).reshape(-1), 1e-6)
            for k, v in self.cluster_scales_by_layer.items()
        }


@dataclass
class MultiLayerValueTreeCluster:
    """Single attitude/value cluster inside `MultiLayerValueTreeBank` (zero-SAE `residual_low_rank`)."""

    cluster_id: int
    name: str
    prototypes_by_layer: Dict[int, np.ndarray]            # {layer: [P_c, d_proj] float32}
    deadzones_src: np.ndarray                             # [P_c] float32
    scales_src: np.ndarray                                # [P_c] float32
    reaction_centroid_dst: Optional[np.ndarray] = None    # [D] float32
    residual_slices_by_layer: Dict[int, ResidualSteerSlice] = field(default_factory=dict)
    afterglow: AfterglowImpulseSpec = field(default_factory=AfterglowImpulseSpec)
    pair_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.cluster_id = int(self.cluster_id)
        self.name = str(self.name or f"cluster_{self.cluster_id}").strip()
        self.prototypes_by_layer = {
            int(l): np.ascontiguousarray(arr, dtype=np.float32)
            for l, arr in self.prototypes_by_layer.items()
        }
        for l, arr in self.prototypes_by_layer.items():
            if arr.ndim == 1:
                self.prototypes_by_layer[l] = arr[None, :]
        self.deadzones_src = np.ascontiguousarray(self.deadzones_src, dtype=np.float32).reshape(-1)
        self.scales_src = np.maximum(np.ascontiguousarray(self.scales_src, dtype=np.float32).reshape(-1), 1e-6)
        if self.reaction_centroid_dst is not None:
            self.reaction_centroid_dst = np.ascontiguousarray(self.reaction_centroid_dst, dtype=np.float32).reshape(-1)
        self.residual_slices_by_layer = {int(l): sl for l, sl in (self.residual_slices_by_layer or {}).items()}
        if not isinstance(self.afterglow, AfterglowImpulseSpec):
            self.afterglow = AfterglowImpulseSpec.from_dict(self.afterglow)  # type: ignore[arg-type]
        self.pair_ids = [str(x) for x in (self.pair_ids or [])]
        self.metadata = dict(self.metadata or {})

    @property
    def num_prototypes(self) -> int:
        return int(self.deadzones_src.shape[0])


@dataclass
class ValueForestNodeSpec:
    """Single node inside `#049` `ValueForestTopology`."""

    node_id: str
    cluster_id: int
    tree_id: int
    parent_cluster_id: Optional[int] = None
    depth: int = 0
    is_override: bool = False
    label: str = ""
    pair_ids: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.node_id = str(self.node_id or f"node_{self.cluster_id}").strip()
        self.cluster_id = int(self.cluster_id)
        self.tree_id = int(self.tree_id)
        self.parent_cluster_id = int(self.parent_cluster_id) if self.parent_cluster_id is not None else None
        self.depth = int(self.depth)
        self.is_override = bool(self.is_override)
        self.label = str(self.label or self.node_id)
        self.pair_ids = [str(x) for x in (self.pair_ids or [])]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "cluster_id": int(self.cluster_id),
            "tree_id": int(self.tree_id),
            "parent_cluster_id": int(self.parent_cluster_id) if self.parent_cluster_id is not None else None,
            "depth": int(self.depth),
            "is_override": bool(self.is_override),
            "label": self.label,
            "pair_ids": list(self.pair_ids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ValueForestNodeSpec":
        return cls(
            node_id=str(data.get("node_id", f"node_{int(data['cluster_id'])}")),
            cluster_id=int(data["cluster_id"]),
            tree_id=int(data.get("tree_id", 0)),
            parent_cluster_id=data.get("parent_cluster_id"),
            depth=int(data.get("depth", 0)),
            is_override=bool(data.get("is_override", False)),
            label=str(data.get("label", "")),
            pair_ids=[str(x) for x in (data.get("pair_ids") or [])],
        )


@dataclass
class ValueForestTopology:
    """Multi-root hierarchical ValueForest topology with cascade & override semantics (`#049`)."""

    nodes: List[ValueForestNodeSpec]
    root_cluster_ids: List[int] = field(default_factory=list)
    override_cluster_ids: List[int] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.nodes = [
            n if isinstance(n, ValueForestNodeSpec) else ValueForestNodeSpec.from_dict(n)
            for n in (self.nodes or [])
        ]
        if not self.root_cluster_ids:
            self.root_cluster_ids = [n.cluster_id for n in self.nodes if n.parent_cluster_id is None]
        else:
            self.root_cluster_ids = [int(x) for x in self.root_cluster_ids]
        if not self.override_cluster_ids:
            self.override_cluster_ids = [n.cluster_id for n in self.nodes if n.is_override]
        else:
            self.override_cluster_ids = [int(x) for x in self.override_cluster_ids]
        self.metadata = dict(self.metadata or {})

    @property
    def num_trees(self) -> int:
        return len({n.tree_id for n in self.nodes})

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    def cluster_to_node(self) -> Dict[int, ValueForestNodeSpec]:
        return {n.cluster_id: n for n in self.nodes}

    def ancestors_of(self, cluster_id: int) -> List[int]:
        by_cid = self.cluster_to_node()
        anc: List[int] = []
        cur = by_cid.get(int(cluster_id))
        seen: Set[int] = {int(cluster_id)}
        while cur is not None and cur.parent_cluster_id is not None:
            pid = int(cur.parent_cluster_id)
            if pid in seen:
                break
            seen.add(pid)
            anc.append(pid)
            cur = by_cid.get(pid)
        return anc

    def children_of(self, cluster_id: int) -> List[int]:
        return [n.cluster_id for n in self.nodes if n.parent_cluster_id == int(cluster_id)]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": [n.to_dict() for n in self.nodes],
            "root_cluster_ids": [int(x) for x in self.root_cluster_ids],
            "override_cluster_ids": [int(x) for x in self.override_cluster_ids],
            "num_trees": int(self.num_trees),
            "num_nodes": int(self.num_nodes),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ValueForestTopology":
        return cls(
            nodes=[ValueForestNodeSpec.from_dict(n) for n in (data.get("nodes") or [])],
            root_cluster_ids=[int(x) for x in (data.get("root_cluster_ids") or [])],
            override_cluster_ids=[int(x) for x in (data.get("override_cluster_ids") or [])],
            metadata=dict(data.get("metadata") or {}),
        )

    def render_value_forest_ascii(self) -> str:
        """Render a human-readable ASCII tree diagram of the ValueForest."""
        by_cid = self.cluster_to_node()
        children_map: Dict[Optional[int], List[ValueForestNodeSpec]] = {}
        for n in self.nodes:
            children_map.setdefault(n.parent_cluster_id, []).append(n)
        for ch_list in children_map.values():
            ch_list.sort(key=lambda x: (x.tree_id, x.cluster_id))

        lines: List[str] = [f"ValueForest (trees={self.num_trees}, nodes={self.num_nodes})"]

        def _walk(node: ValueForestNodeSpec, prefix: str, is_last: bool) -> None:
            branch = "└── " if is_last else "├── "
            tag = " [OVERRIDE]" if node.is_override else (" [ROOT]" if node.parent_cluster_id is None else "")
            lines.append(
                f"{prefix}{branch}c{node.cluster_id} (tree={node.tree_id}, d={node.depth}, n={len(node.pair_ids)})"
                f" {node.label}{tag}"
            )
            kids = children_map.get(node.cluster_id, [])
            next_prefix = prefix + ("    " if is_last else "│   ")
            for idx, k in enumerate(kids):
                _walk(k, next_prefix, idx == len(kids) - 1)

        roots = children_map.get(None, [])
        if not roots and self.root_cluster_ids:
            roots = [by_cid[r] for r in self.root_cluster_ids if r in by_cid]
        for idx, r in enumerate(roots):
            _walk(r, "", idx == len(roots) - 1)
        return "\n".join(lines)


@dataclass
class LeadAntiCapitulationSpec:
    """
    `#050 v2` Lead-Window & Token-0 One-Sided Anti-Capitulation Spec.

    Applies one-sided suppression strictly along `V_anti` on Token-0 (prefill global
    position `N-1`, only when `TurnProbeIsolationSpec` is active) and lead decode steps
    `1 .. lead_window_tokens + lead_decay_tokens`.
    """

    layers: Tuple[int, ...]
    V_anti_by_layer: Dict[int, np.ndarray]        # {l: [r_l, D] float32}
    mu_pos_lead_by_layer: Dict[int, np.ndarray]   # {l: [D] float32}
    margin_by_layer: Dict[int, np.ndarray]        # {l: [r_l] float32}
    gamma_lead: float = 1.35
    lead_window_tokens: int = 16
    lead_decay_tokens: int = 8
    lead_tokens_k: int = 12
    foil_weight: float = 0.65
    include_prefill_last_token: bool = True
    max_delta_ratio_by_layer: Dict[int, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.layers = tuple(sorted({int(l) for l in self.layers}))
        if not self.layers:
            raise ValueError("LeadAntiCapitulationSpec.layers must be non-empty.")
        self.gamma_lead = float(self.gamma_lead)
        self.lead_window_tokens = max(0, int(self.lead_window_tokens))
        self.lead_decay_tokens = max(0, int(self.lead_decay_tokens))
        self.lead_tokens_k = max(1, int(self.lead_tokens_k))
        self.foil_weight = float(self.foil_weight)
        self.include_prefill_last_token = bool(self.include_prefill_last_token)

        norm_v: Dict[int, np.ndarray] = {}
        norm_mu: Dict[int, np.ndarray] = {}
        norm_m: Dict[int, np.ndarray] = {}
        for l_int in self.layers:
            v = np.ascontiguousarray(self.V_anti_by_layer[l_int], dtype=np.float32)
            if v.ndim == 1:
                v = v[None, :]
            if v.ndim != 2 or v.shape[0] < 1 or v.shape[1] <= 0:
                raise ValueError(f"LeadAntiCapitulationSpec(L{l_int}).V_anti invalid shape {v.shape}.")
            r_l, d = int(v.shape[0]), int(v.shape[1])
            mu = np.ascontiguousarray(self.mu_pos_lead_by_layer[l_int], dtype=np.float32).reshape(-1)
            if mu.shape != (d,):
                raise ValueError(f"LeadAntiCapitulationSpec(L{l_int}).mu_pos_lead shape {mu.shape} != ({d},).")
            mg = np.ascontiguousarray(self.margin_by_layer[l_int], dtype=np.float32).reshape(-1)
            if mg.shape != (r_l,):
                raise ValueError(f"LeadAntiCapitulationSpec(L{l_int}).margin shape {mg.shape} != ({r_l},).")
            norm_v[l_int] = v
            norm_mu[l_int] = mu
            norm_m[l_int] = mg
        self.V_anti_by_layer = norm_v
        self.mu_pos_lead_by_layer = norm_mu
        self.margin_by_layer = norm_m

        norm_cap: Dict[int, float] = {}
        for l_int in self.layers:
            raw_c = self.max_delta_ratio_by_layer.get(l_int)
            if raw_c is None:
                raw_c = self.max_delta_ratio_by_layer.get(str(l_int))  # type: ignore[arg-type]
            norm_cap[l_int] = float(raw_c) if raw_c is not None else 0.28
        self.max_delta_ratio_by_layer = norm_cap
        self.metadata = dict(self.metadata or {})

    def lead_window_weight(self, step: int) -> float:
        """
        Return temporal weight in `[0.0, 1.0]` for decode `step`:
          - `step == 0`: `1.0` iff `include_prefill_last_token` else `0.0`
          - `1 <= step <= lead_window_tokens`: `1.0`
          - `lead_window_tokens < step <= lead_window_tokens + lead_decay_tokens`: cosine decay
          - `step > lead_window_tokens + lead_decay_tokens`: `0.0`
        """
        s = int(step)
        if s <= 0:
            return 1.0 if self.include_prefill_last_token else 0.0
        if s <= self.lead_window_tokens:
            return 1.0
        if self.lead_decay_tokens <= 0:
            return 0.0
        offset = s - self.lead_window_tokens
        if offset > self.lead_decay_tokens:
            return 0.0
        return float(0.5 * (1.0 + math.cos(math.pi * offset / float(self.lead_decay_tokens))))

    def to_config_dict(self) -> Dict[str, Any]:
        return {
            "format": CARTRIDGE_LEAD_ANTI_CAPITULATION_FORMAT_ID,
            "layers": [int(l) for l in self.layers],
            "gamma_lead": float(self.gamma_lead),
            "lead_window_tokens": int(self.lead_window_tokens),
            "lead_decay_tokens": int(self.lead_decay_tokens),
            "lead_tokens_k": int(self.lead_tokens_k),
            "foil_weight": float(self.foil_weight),
            "include_prefill_last_token": bool(self.include_prefill_last_token),
            "max_delta_ratio_by_layer": {str(l): float(v) for l, v in self.max_delta_ratio_by_layer.items()},
            "metadata": dict(self.metadata),
        }

    def save_safetensors(self, path: str) -> Tuple[str, str]:
        """Save exact tensor keys `l{l}_V_anti`, `l{l}_mu_pos_lead`, `l{l}_margin` + header metadata."""
        st_path = str(path)
        if not st_path.lower().endswith(".safetensors"):
            st_path = st_path + ".safetensors"
        parent = os.path.dirname(os.path.abspath(st_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        stem = st_path[: -len(".safetensors")]
        cfg_path = f"{stem}_config.json"

        tensors: Dict[str, np.ndarray] = {}
        for l_int in self.layers:
            tensors[f"l{l_int}_V_anti"] = np.ascontiguousarray(self.V_anti_by_layer[l_int], dtype=np.float32)
            tensors[f"l{l_int}_mu_pos_lead"] = np.ascontiguousarray(self.mu_pos_lead_by_layer[l_int], dtype=np.float32)
            tensors[f"l{l_int}_margin"] = np.ascontiguousarray(self.margin_by_layer[l_int], dtype=np.float32)

        cfg = self.to_config_dict()
        save_safetensors_numpy(
            tensors,
            st_path,
            metadata={
                "format": CARTRIDGE_LEAD_ANTI_CAPITULATION_FORMAT_ID,
                "lead_anti_capitulation_config": json.dumps(cfg, ensure_ascii=False),
            },
        )
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        return st_path, cfg_path

    @classmethod
    def load_safetensors(cls, path: str) -> "LeadAntiCapitulationSpec":
        """Load `LeadAntiCapitulationSpec` from `.safetensors` (header metadata or sibling config JSON)."""
        st_path = str(path)
        if not os.path.isfile(st_path):
            raise FileNotFoundError(f"LeadAntiCapitulationSpec safetensors not found: {st_path}")

        stem = st_path[: -len(".safetensors")] if st_path.lower().endswith(".safetensors") else st_path
        cfg_path = f"{stem}_config.json"

        tensors: Dict[str, np.ndarray] = {}
        header_meta: Dict[str, str] = {}
        with safe_open(st_path, framework="numpy") as f:
            header_meta = dict(f.metadata() or {})
            for key in f.keys():
                tensors[key] = np.ascontiguousarray(f.get_tensor(key), dtype=np.float32)

        if "lead_anti_capitulation_config" in header_meta:
            cfg = json.loads(header_meta["lead_anti_capitulation_config"])
        elif os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        else:
            raise FileNotFoundError(
                f"Missing lead_anti_capitulation_config in header metadata or '{cfg_path}'."
            )

        layers = tuple(int(l) for l in cfg["layers"])
        v_by_l = {l: tensors[f"l{l}_V_anti"] for l in layers}
        mu_by_l = {l: tensors[f"l{l}_mu_pos_lead"] for l in layers}
        m_by_l = {l: tensors[f"l{l}_margin"] for l in layers}
        cap_by_l = {int(k): float(v) for k, v in (cfg.get("max_delta_ratio_by_layer") or {}).items()}
        return cls(
            layers=layers,
            V_anti_by_layer=v_by_l,
            mu_pos_lead_by_layer=mu_by_l,
            margin_by_layer=m_by_l,
            gamma_lead=float(cfg.get("gamma_lead", 1.35)),
            lead_window_tokens=int(cfg.get("lead_window_tokens", 16)),
            lead_decay_tokens=int(cfg.get("lead_decay_tokens", 8)),
            lead_tokens_k=int(cfg.get("lead_tokens_k", 12)),
            foil_weight=float(cfg.get("foil_weight", 0.65)),
            include_prefill_last_token=bool(cfg.get("include_prefill_last_token", True)),
            max_delta_ratio_by_layer=cap_by_l,
            metadata=dict(cfg.get("metadata") or {}),
        )


@dataclass
class MultiLayerValueTreeBank:
    """
    Zero-SAE Slot 3 (`Attitude`) MultiLayerValueTree / `#049` ValueForest bank
    (`cartridge_v2_5_multilayer_value_tree_v1`).
    """

    persona_id: str
    probe_layers: Tuple[int, ...]
    steer_layers: Tuple[int, ...]
    d_model: int
    clusters: List[MultiLayerValueTreeCluster]
    bg_mean_probe_by_layer: Dict[int, np.ndarray]         # {l: [D] float32}
    U_bank_probe_by_layer: Dict[int, np.ndarray]          # {l: [D, d_proj] float32}
    deadzones_bank_src: np.ndarray                        # [P_total] float32
    scales_bank_src: np.ndarray                           # [P_total] float32
    proto_cluster_map: np.ndarray                         # [P_total] int32
    alpha_res_by_layer: Dict[int, float]
    max_delta_ratio_by_layer: Dict[int, float]
    shell_basis_probe_by_layer: Dict[int, np.ndarray] = field(default_factory=dict)
    model_repo: str = "Qwen/Qwen3-8B"
    format_id: str = CARTRIDGE_MULTILAYER_VALUE_TREE_FORMAT_ID
    carrier_mode: str = "residual_low_rank"
    probe_aggregation: str = "uniform_mean"
    skip_prefix_positions: int = 2
    early_window_tokens: int = 16
    early_decay_tokens: int = 16
    early_boost_scale: float = 1.0
    steady_scale: float = 1.0
    cross_tree_mode: str = "winner_take_most"
    max_active_trees: int = 2
    outlier_multiplier: float = 5.0
    early_max_delta_ratio: Optional[float] = 0.32
    probe_space: str = "auto"
    gate_activation: str = "auto"
    tap_a_spec: Optional[TapAIntentionProbeSpec] = None
    forest_topology: Optional[ValueForestTopology] = None
    lead_anti_spec: Optional[LeadAntiCapitulationSpec] = None
    apply_b_dec_to_input: bool = False
    softplus_floor: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.persona_id = str(self.persona_id or "").strip()
        if not self.persona_id:
            raise ValueError("MultiLayerValueTreeBank.persona_id must be non-empty.")
        self.format_id = str(self.format_id or CARTRIDGE_MULTILAYER_VALUE_TREE_FORMAT_ID).strip()
        if self.format_id != CARTRIDGE_MULTILAYER_VALUE_TREE_FORMAT_ID:
            raise ValueError(
                f"Unsupported MultiLayerValueTreeBank format_id '{self.format_id}'. "
                f"Expected '{CARTRIDGE_MULTILAYER_VALUE_TREE_FORMAT_ID}'."
            )
        self.carrier_mode = str(self.carrier_mode or "residual_low_rank").strip().lower()
        if self.carrier_mode not in LEGAL_CARRIER_MODES:
            raise ValueError(
                f"Unsupported carrier_mode '{self.carrier_mode}' for zero-SAE Slot 3. "
                f"Expected one of {LEGAL_CARRIER_MODES}."
            )
        self.probe_aggregation = str(self.probe_aggregation or "uniform_mean").strip().lower()
        if self.probe_aggregation not in LEGAL_PROBE_AGGREGATIONS:
            raise ValueError(
                f"Unsupported probe_aggregation '{self.probe_aggregation}'. "
                f"Expected one of {LEGAL_PROBE_AGGREGATIONS}."
            )
        self.cross_tree_mode = str(self.cross_tree_mode or "winner_take_most").strip().lower()
        if self.cross_tree_mode not in LEGAL_CROSS_TREE_MODES:
            raise ValueError(
                f"Unsupported cross_tree_mode '{self.cross_tree_mode}'. "
                f"Expected one of {LEGAL_CROSS_TREE_MODES}."
            )
        self.max_active_trees = int(self.max_active_trees)
        if self.max_active_trees < 1:
            raise ValueError(
                f"MultiLayerValueTreeBank.max_active_trees must be >= 1, got {self.max_active_trees!r}."
            )
        self.outlier_multiplier = float(self.outlier_multiplier)
        if not math.isfinite(self.outlier_multiplier) or self.outlier_multiplier < 0.0:
            raise ValueError(
                f"MultiLayerValueTreeBank.outlier_multiplier must be finite and >= 0.0, "
                f"got {self.outlier_multiplier!r}."
            )
        if self.early_max_delta_ratio is not None:
            self.early_max_delta_ratio = float(self.early_max_delta_ratio)
            if not math.isfinite(self.early_max_delta_ratio) or not (0.0 < self.early_max_delta_ratio <= 1.0):
                raise ValueError(
                    f"MultiLayerValueTreeBank.early_max_delta_ratio must be None or in (0, 1], "
                    f"got {self.early_max_delta_ratio!r}."
                )
        self.probe_space = str(self.probe_space or "auto").strip().lower()
        if self.probe_space not in LEGAL_PROBE_SPACES:
            raise ValueError(
                f"Unsupported probe_space '{self.probe_space}'. Expected one of {LEGAL_PROBE_SPACES}."
            )
        self.gate_activation = str(self.gate_activation or "auto").strip().lower()
        if self.gate_activation not in LEGAL_GATE_ACTIVATIONS:
            raise ValueError(
                f"Unsupported gate_activation '{self.gate_activation}'. "
                f"Expected one of {LEGAL_GATE_ACTIVATIONS}."
            )
        self.softplus_floor = float(self.softplus_floor)
        if self.softplus_floor > 0.0:
            raise ValueError(
                f"MultiLayerValueTreeBank strictly forbids softplus_floor > 0 (got {self.softplus_floor})."
            )
        self.apply_b_dec_to_input = bool(self.apply_b_dec_to_input)
        if self.apply_b_dec_to_input:
            raise ValueError("MultiLayerValueTreeBank requires apply_b_dec_to_input=False.")

        self.probe_layers = tuple(sorted({int(l) for l in self.probe_layers}))
        self.steer_layers = tuple(sorted({int(l) for l in self.steer_layers}))
        if not self.probe_layers:
            raise ValueError("MultiLayerValueTreeBank.probe_layers must be non-empty.")
        if not self.steer_layers:
            raise ValueError("MultiLayerValueTreeBank.steer_layers must be non-empty.")
        self.d_model = int(self.d_model)
        if self.d_model <= 0:
            raise ValueError(f"d_model must be > 0, got {self.d_model}.")
        if not self.clusters:
            raise ValueError("MultiLayerValueTreeBank.clusters must be non-empty.")

        self.bg_mean_probe_by_layer = {
            int(l): np.ascontiguousarray(v, dtype=np.float32).reshape(self.d_model)
            for l, v in self.bg_mean_probe_by_layer.items()
        }
        raw_u_map = {int(l): v for l, v in (self.U_bank_probe_by_layer or {}).items()}
        norm_u: Dict[int, np.ndarray] = {}
        for l in self.probe_layers:
            raw_u = raw_u_map.get(l)
            if raw_u is None:
                norm_u[l] = np.zeros((0, 0), dtype=np.float32)
            else:
                arr = np.ascontiguousarray(raw_u, dtype=np.float32)
                if arr.size == 0:
                    norm_u[l] = np.zeros((0, 0), dtype=np.float32)
                else:
                    if arr.ndim != 2 or arr.shape[0] != self.d_model:
                        raise ValueError(
                            f"U_bank_probe_by_layer[L{l}] must be empty (0, 0) or shape ({self.d_model}, d_proj), "
                            f"got {arr.shape}."
                        )
                    norm_u[l] = arr
        self.U_bank_probe_by_layer = norm_u

        for l in self.probe_layers:
            if self.is_full_d_probe_layer(l):
                for c in self.clusters:
                    p_arr = c.prototypes_by_layer[l]
                    if p_arr.shape[-1] != self.d_model:
                        raise ValueError(
                            f"Cluster c{c.cluster_id} full_d prototypes at L{l} must have dim {self.d_model}, "
                            f"got {p_arr.shape}."
                        )
            else:
                u_mat = self.U_bank_probe_by_layer[l]
                if u_mat.size == 0:
                    raise ValueError(
                        f"probe_space='subspace' requires non-empty U_bank_probe_by_layer[L{l}]."
                    )
                d_proj = int(u_mat.shape[1])
                for c in self.clusters:
                    p_arr = c.prototypes_by_layer[l]
                    if p_arr.shape[-1] != d_proj:
                        raise ValueError(
                            f"Cluster c{c.cluster_id} subspace prototypes at L{l} must have dim {d_proj}, "
                            f"got {p_arr.shape}."
                        )
        norm_shell: Dict[int, np.ndarray] = {}
        for l in self.probe_layers:
            raw_s = self.shell_basis_probe_by_layer.get(l)
            if raw_s is None:
                norm_shell[l] = np.zeros((self.d_model, 0), dtype=np.float32)
            else:
                arr = np.ascontiguousarray(raw_s, dtype=np.float32)
                if arr.size == 0:
                    norm_shell[l] = np.zeros((self.d_model, 0), dtype=np.float32)
                elif arr.ndim == 1:
                    norm_shell[l] = arr.reshape(self.d_model, 1)
                else:
                    norm_shell[l] = arr
        self.shell_basis_probe_by_layer = norm_shell

        self.deadzones_bank_src = np.ascontiguousarray(self.deadzones_bank_src, dtype=np.float32).reshape(-1)
        self.scales_bank_src = np.maximum(
            np.ascontiguousarray(self.scales_bank_src, dtype=np.float32).reshape(-1), 1e-6
        )
        self.proto_cluster_map = np.ascontiguousarray(self.proto_cluster_map, dtype=np.int32).reshape(-1)

        if self.carrier_mode == "residual_low_rank":
            for c in self.clusters:
                if not c.residual_slices_by_layer:
                    raise ValueError(
                        f"Cluster c{c.cluster_id} ('{c.name}') has empty residual_slices_by_layer "
                        f"under carrier_mode='residual_low_rank'."
                    )

        self.alpha_res_by_layer = {
            int(l): float(self.alpha_res_by_layer.get(l, self.alpha_res_by_layer.get(str(l), 1.0)))  # type: ignore[arg-type]
            for l in self.steer_layers
        }
        self.max_delta_ratio_by_layer = {
            int(l): float(self.max_delta_ratio_by_layer.get(l, self.max_delta_ratio_by_layer.get(str(l), 0.20)))  # type: ignore[arg-type]
            for l in self.steer_layers
        }
        self.skip_prefix_positions = max(0, int(self.skip_prefix_positions))
        self.early_window_tokens = max(0, int(self.early_window_tokens))
        self.early_decay_tokens = max(0, int(self.early_decay_tokens))
        self.early_boost_scale = float(self.early_boost_scale)
        self.steady_scale = float(self.steady_scale)
        self.metadata = dict(self.metadata or {})

    @property
    def num_clusters(self) -> int:
        return len(self.clusters)

    def is_full_d_probe_layer(self, layer: int) -> bool:
        """Return True when `layer` operates in full-D normalized cosine space rather than low-rank `U_bank`."""
        if self.probe_space == "full_d":
            return True
        if self.probe_space == "subspace":
            return False
        l_int = int(layer)
        u_mat = self.U_bank_probe_by_layer.get(l_int)
        if u_mat is None or u_mat.size == 0:
            return True
        proto_dim = int(self.clusters[0].prototypes_by_layer[l_int].shape[-1])
        if proto_dim == self.d_model and (
            u_mat.shape == (0, 0) or u_mat.shape == (self.d_model, self.d_model)
        ):
            return True
        return False

    def resolved_probe_space(self) -> str:
        """Resolve effective probe space (`full_d` or `subspace`) across `probe_layers`."""
        if self.probe_space in ("full_d", "subspace"):
            return self.probe_space
        if all(self.is_full_d_probe_layer(l) for l in self.probe_layers):
            return "full_d"
        return "subspace"

    def resolved_gate_activation(self) -> str:
        """Resolve effective prototype gate activation (`tanh` for full_d, `linear` for legacy subspace)."""
        if self.gate_activation in ("tanh", "linear"):
            return self.gate_activation
        return "tanh" if self.resolved_probe_space() == "full_d" else "linear"

    def to_config_dict(self) -> Dict[str, Any]:
        cl_cfgs: List[Dict[str, Any]] = []
        for c in self.clusters:
            res_cfg: Dict[str, Any] = {}
            for l_int, sl in sorted(c.residual_slices_by_layer.items()):
                res_cfg[str(l_int)] = {
                    "layer": int(l_int),
                    "rank": int(sl.rank),
                    "alpha_res": float(sl.alpha_res),
                    "max_delta_ratio": float(sl.max_delta_ratio),
                    "has_suppress": bool(sl.V_suppress is not None),
                    "suppress_rank": int(sl.suppress_rank),
                    "beta_suppress": float(sl.beta_suppress),
                }
            cl_cfgs.append(
                {
                    "cluster_id": int(c.cluster_id),
                    "name": c.name,
                    "num_prototypes": int(c.num_prototypes),
                    "has_reaction_centroid": bool(c.reaction_centroid_dst is not None),
                    "residual_slices": res_cfg,
                    "afterglow": c.afterglow.to_dict(),
                    "pair_ids": list(c.pair_ids),
                    "metadata": dict(c.metadata),
                }
            )

        tap_a_cfg: Optional[Dict[str, Any]] = None
        if self.tap_a_spec is not None:
            tap_a_cfg = {
                "probe_layers": [int(l) for l in self.tap_a_spec.probe_layers],
                "drift_deadzone_by_layer": {
                    str(l): float(v) for l, v in self.tap_a_spec.drift_deadzone_by_layer.items()
                },
                "drift_scale_by_layer": {
                    str(l): float(v) for l, v in self.tap_a_spec.drift_scale_by_layer.items()
                },
                "tap_a_mode": self.tap_a_spec.tap_a_mode,
                "drift_weight": float(self.tap_a_spec.drift_weight),
                "proto_weight": float(self.tap_a_spec.proto_weight),
            }

        return {
            "format": CARTRIDGE_MULTILAYER_VALUE_TREE_FORMAT_ID,
            "schema_version": CARTRIDGE_ATTITUDE_V2_6_SCHEMA_VERSION,
            "persona_id": self.persona_id,
            "model_repo": self.model_repo,
            "carrier_mode": self.carrier_mode,
            "d_model": int(self.d_model),
            "probe_layers": [int(l) for l in self.probe_layers],
            "steer_layers": [int(l) for l in self.steer_layers],
            "alpha_res_by_layer": {str(l): float(v) for l, v in self.alpha_res_by_layer.items()},
            "max_delta_ratio_by_layer": {str(l): float(v) for l, v in self.max_delta_ratio_by_layer.items()},
            "shell_rank_by_layer": {
                str(l): int(self.shell_basis_probe_by_layer[l].shape[1]) for l in self.probe_layers
            },
            "probe_aggregation": self.probe_aggregation,
            "skip_prefix_positions": int(self.skip_prefix_positions),
            "early_window_tokens": int(self.early_window_tokens),
            "early_decay_tokens": int(self.early_decay_tokens),
            "early_boost_scale": float(self.early_boost_scale),
            "steady_scale": float(self.steady_scale),
            "cross_tree_mode": self.cross_tree_mode,
            "max_active_trees": int(self.max_active_trees),
            "outlier_multiplier": float(self.outlier_multiplier),
            "early_max_delta_ratio": (
                None if self.early_max_delta_ratio is None else float(self.early_max_delta_ratio)
            ),
            "probe_space": self.probe_space,
            "gate_activation": self.gate_activation,
            "apply_b_dec_to_input": False,
            "softplus_floor": 0.0,
            "clusters": cl_cfgs,
            "tap_a": tap_a_cfg,
            "forest_topology": self.forest_topology.to_dict() if self.forest_topology is not None else None,
            "metadata": dict(self.metadata),
        }

    def save_safetensors(self, path: str) -> Tuple[str, str]:
        """
        Save weights with EXACT upstream tensor keys:
          `deadzones_bank_src`, `scales_bank_src`, `proto_cluster_map`,
          `bg_mean_probe_l{l}`, `U_bank_probe_l{l}`, `shell_basis_probe_l{l}`,
          `tap_a_*`, `c{i}_reaction_centroid_dst`, `c{i}_deadzones_src`, `c{i}_scales_src`,
          `c{i}_prototypes_probe_l{l}`, `c{i}_res_l{l}_V_steer`, `c{i}_res_l{l}_target_shifts`,
          `c{i}_res_l{l}_neutral_mean_dst`, `c{i}_res_l{l}_V_suppress`,
          `c{i}_res_l{l}_pos_mean_dst`, `c{i}_res_l{l}_pos_safe_radius`,
        plus `<stem>_config.json` and safetensors header metadata `multilayer_value_tree_config`.
        """
        st_path = str(path)
        if not st_path.lower().endswith(".safetensors"):
            st_path = st_path + ".safetensors"
        parent = os.path.dirname(os.path.abspath(st_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        stem = st_path[: -len(".safetensors")]
        cfg_path = f"{stem}_config.json"

        tensors: Dict[str, np.ndarray] = {
            "deadzones_bank_src": np.ascontiguousarray(self.deadzones_bank_src, dtype=np.float32),
            "scales_bank_src": np.ascontiguousarray(self.scales_bank_src, dtype=np.float32),
            "proto_cluster_map": np.ascontiguousarray(self.proto_cluster_map, dtype=np.int32),
        }

        for l in self.probe_layers:
            tensors[f"bg_mean_probe_l{l}"] = np.ascontiguousarray(self.bg_mean_probe_by_layer[l], dtype=np.float32)
            u_mat = self.U_bank_probe_by_layer.get(l)
            if u_mat is not None and u_mat.size > 0:
                tensors[f"U_bank_probe_l{l}"] = np.ascontiguousarray(u_mat, dtype=np.float32)
            shell = self.shell_basis_probe_by_layer.get(l)
            if shell is not None and shell.shape[1] > 0:
                tensors[f"shell_basis_probe_l{l}"] = np.ascontiguousarray(shell, dtype=np.float32)

        if self.tap_a_spec is not None:
            for l in self.tap_a_spec.probe_layers:
                tensors[f"tap_a_secular_drift_l{l}"] = np.ascontiguousarray(
                    self.tap_a_spec.secular_drift_dir_by_layer[l], dtype=np.float32
                )
                tensors[f"tap_a_cluster_protos_l{l}"] = np.ascontiguousarray(
                    self.tap_a_spec.cluster_protos_by_layer[l], dtype=np.float32
                )
                tensors[f"tap_a_cluster_deadzones_l{l}"] = np.ascontiguousarray(
                    self.tap_a_spec.cluster_deadzones_by_layer[l], dtype=np.float32
                )
                tensors[f"tap_a_cluster_scales_l{l}"] = np.ascontiguousarray(
                    self.tap_a_spec.cluster_scales_by_layer[l], dtype=np.float32
                )

        for i, c in enumerate(self.clusters):
            if c.reaction_centroid_dst is not None:
                tensors[f"c{i}_reaction_centroid_dst"] = np.ascontiguousarray(
                    c.reaction_centroid_dst, dtype=np.float32
                )
            tensors[f"c{i}_deadzones_src"] = np.ascontiguousarray(c.deadzones_src, dtype=np.float32)
            tensors[f"c{i}_scales_src"] = np.ascontiguousarray(c.scales_src, dtype=np.float32)
            for l in self.probe_layers:
                tensors[f"c{i}_prototypes_probe_l{l}"] = np.ascontiguousarray(
                    c.prototypes_by_layer[l], dtype=np.float32
                )
            for l, sl in sorted(c.residual_slices_by_layer.items()):
                tensors[f"c{i}_res_l{l}_V_steer"] = np.ascontiguousarray(sl.V_steer, dtype=np.float32)
                tensors[f"c{i}_res_l{l}_target_shifts"] = np.ascontiguousarray(sl.target_shifts, dtype=np.float32)
                tensors[f"c{i}_res_l{l}_neutral_mean_dst"] = np.ascontiguousarray(
                    sl.neutral_mean_dst, dtype=np.float32
                )
                if sl.V_suppress is not None:
                    tensors[f"c{i}_res_l{l}_V_suppress"] = np.ascontiguousarray(sl.V_suppress, dtype=np.float32)
                    assert sl.pos_mean_dst is not None and sl.pos_safe_radius is not None
                    tensors[f"c{i}_res_l{l}_pos_mean_dst"] = np.ascontiguousarray(sl.pos_mean_dst, dtype=np.float32)
                    tensors[f"c{i}_res_l{l}_pos_safe_radius"] = np.ascontiguousarray(
                        sl.pos_safe_radius, dtype=np.float32
                    )

        cfg = self.to_config_dict()
        cfg_json = json.dumps(cfg, ensure_ascii=False)
        save_safetensors_numpy(
            tensors,
            st_path,
            metadata={
                "format": CARTRIDGE_MULTILAYER_VALUE_TREE_FORMAT_ID,
                "multilayer_value_tree_config": cfg_json,
            },
        )
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        return st_path, cfg_path

    @classmethod
    def load_safetensors(
        cls,
        path: str,
        *,
        lead_anti_path: Optional[str] = None,
    ) -> "MultiLayerValueTreeBank":
        """Load and validate a `MultiLayerValueTreeBank` from `.safetensors` + `_config.json`."""
        st_path = str(path)
        if not os.path.isfile(st_path):
            raise FileNotFoundError(f"MultiLayerValueTreeBank safetensors not found: {st_path}")

        stem = st_path[: -len(".safetensors")] if st_path.lower().endswith(".safetensors") else st_path
        cfg_path = f"{stem}_config.json"

        tensors: Dict[str, np.ndarray] = {}
        header_meta: Dict[str, str] = {}
        with safe_open(st_path, framework="numpy") as f:
            header_meta = dict(f.metadata() or {})
            for key in f.keys():
                tensors[key] = np.ascontiguousarray(f.get_tensor(key))

        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        elif "multilayer_value_tree_config" in header_meta:
            cfg = json.loads(header_meta["multilayer_value_tree_config"])
        else:
            raise FileNotFoundError(
                f"Missing MultiLayerValueTreeBank config JSON at '{cfg_path}' and no embedded metadata."
            )

        fmt = str(cfg.get("format") or "").strip()
        if fmt != CARTRIDGE_MULTILAYER_VALUE_TREE_FORMAT_ID:
            raise ValueError(
                f"Unsupported MultiLayerValueTreeBank format '{fmt}'. "
                f"Expected '{CARTRIDGE_MULTILAYER_VALUE_TREE_FORMAT_ID}'."
            )
        _check_zero_softplus_and_bdec(cfg, owner="MultiLayerValueTreeBank")

        d_model = int(cfg["d_model"])
        probe_layers = tuple(int(l) for l in cfg["probe_layers"])
        steer_layers = tuple(int(l) for l in cfg["steer_layers"])

        bg_by_l = {l: tensors[f"bg_mean_probe_l{l}"].astype(np.float32) for l in probe_layers}
        u_by_l: Dict[int, np.ndarray] = {}
        for l in probe_layers:
            uk = f"U_bank_probe_l{l}"
            u_by_l[l] = (
                tensors[uk].astype(np.float32) if uk in tensors else np.zeros((0, 0), dtype=np.float32)
            )
        shell_by_l: Dict[int, np.ndarray] = {}
        for l in probe_layers:
            sk = f"shell_basis_probe_l{l}"
            shell_by_l[l] = (
                tensors[sk].astype(np.float32) if sk in tensors else np.zeros((d_model, 0), dtype=np.float32)
            )

        tap_a_spec: Optional[TapAIntentionProbeSpec] = None
        tap_a_raw = cfg.get("tap_a")
        if isinstance(tap_a_raw, Mapping):
            ta_layers = tuple(int(l) for l in tap_a_raw["probe_layers"])
            tap_a_spec = TapAIntentionProbeSpec(
                probe_layers=ta_layers,
                secular_drift_dir_by_layer={
                    l: tensors[f"tap_a_secular_drift_l{l}"].astype(np.float32) for l in ta_layers
                },
                drift_deadzone_by_layer={
                    int(k): float(v) for k, v in (tap_a_raw.get("drift_deadzone_by_layer") or {}).items()
                },
                drift_scale_by_layer={
                    int(k): float(v) for k, v in (tap_a_raw.get("drift_scale_by_layer") or {}).items()
                },
                cluster_protos_by_layer={
                    l: tensors[f"tap_a_cluster_protos_l{l}"].astype(np.float32) for l in ta_layers
                },
                cluster_deadzones_by_layer={
                    l: tensors[f"tap_a_cluster_deadzones_l{l}"].astype(np.float32) for l in ta_layers
                },
                cluster_scales_by_layer={
                    l: tensors[f"tap_a_cluster_scales_l{l}"].astype(np.float32) for l in ta_layers
                },
                tap_a_mode=str(tap_a_raw.get("tap_a_mode", "pre_splice")),
                drift_weight=float(tap_a_raw.get("drift_weight", 0.5)),
                proto_weight=float(tap_a_raw.get("proto_weight", 0.5)),
            )

        clusters: List[MultiLayerValueTreeCluster] = []
        for i, c_cfg in enumerate(cfg["clusters"]):
            protos_by_l = {l: tensors[f"c{i}_prototypes_probe_l{l}"].astype(np.float32) for l in probe_layers}
            rc_key = f"c{i}_reaction_centroid_dst"
            rc = tensors[rc_key].astype(np.float32) if rc_key in tensors else None

            res_by_l: Dict[int, ResidualSteerSlice] = {}
            for l_str, r_cfg in (c_cfg.get("residual_slices") or {}).items():
                l_int = int(l_str)
                vsup_key = f"c{i}_res_l{l_int}_V_suppress"
                has_sup = vsup_key in tensors
                res_by_l[l_int] = ResidualSteerSlice(
                    layer=l_int,
                    V_steer=tensors[f"c{i}_res_l{l_int}_V_steer"].astype(np.float32),
                    target_shifts=tensors[f"c{i}_res_l{l_int}_target_shifts"].astype(np.float32),
                    neutral_mean_dst=tensors[f"c{i}_res_l{l_int}_neutral_mean_dst"].astype(np.float32),
                    alpha_res=float(r_cfg.get("alpha_res", 1.0)),
                    max_delta_ratio=float(r_cfg.get("max_delta_ratio", 0.20)),
                    V_suppress=tensors[vsup_key].astype(np.float32) if has_sup else None,
                    pos_mean_dst=tensors[f"c{i}_res_l{l_int}_pos_mean_dst"].astype(np.float32) if has_sup else None,
                    pos_safe_radius=tensors[f"c{i}_res_l{l_int}_pos_safe_radius"].astype(np.float32) if has_sup else None,
                    beta_suppress=float(r_cfg.get("beta_suppress", 0.0)),
                )

            clusters.append(
                MultiLayerValueTreeCluster(
                    cluster_id=int(c_cfg["cluster_id"]),
                    name=str(c_cfg.get("name", f"cluster_{i}")),
                    prototypes_by_layer=protos_by_l,
                    deadzones_src=tensors[f"c{i}_deadzones_src"].astype(np.float32),
                    scales_src=tensors[f"c{i}_scales_src"].astype(np.float32),
                    reaction_centroid_dst=rc,
                    residual_slices_by_layer=res_by_l,
                    afterglow=AfterglowImpulseSpec.from_dict(c_cfg.get("afterglow")),
                    pair_ids=[str(x) for x in (c_cfg.get("pair_ids") or [])],
                    metadata=dict(c_cfg.get("metadata") or {}),
                )
            )

        topo_raw = cfg.get("forest_topology")
        topology = ValueForestTopology.from_dict(topo_raw) if isinstance(topo_raw, Mapping) else None

        lead_spec = LeadAntiCapitulationSpec.load_safetensors(lead_anti_path) if lead_anti_path else None

        raw_emdr = cfg["early_max_delta_ratio"] if "early_max_delta_ratio" in cfg else 0.32
        early_max_delta_ratio = None if raw_emdr is None else float(raw_emdr)

        return cls(
            persona_id=str(cfg["persona_id"]),
            probe_layers=probe_layers,
            steer_layers=steer_layers,
            d_model=d_model,
            clusters=clusters,
            bg_mean_probe_by_layer=bg_by_l,
            U_bank_probe_by_layer=u_by_l,
            deadzones_bank_src=tensors["deadzones_bank_src"].astype(np.float32),
            scales_bank_src=tensors["scales_bank_src"].astype(np.float32),
            proto_cluster_map=tensors["proto_cluster_map"].astype(np.int32),
            alpha_res_by_layer={int(k): float(v) for k, v in (cfg.get("alpha_res_by_layer") or {}).items()},
            max_delta_ratio_by_layer={int(k): float(v) for k, v in (cfg.get("max_delta_ratio_by_layer") or {}).items()},
            shell_basis_probe_by_layer=shell_by_l,
            model_repo=str(cfg.get("model_repo", "Qwen/Qwen3-8B")),
            format_id=fmt,
            carrier_mode=str(cfg.get("carrier_mode", "residual_low_rank")),
            probe_aggregation=str(cfg.get("probe_aggregation", "uniform_mean")),
            skip_prefix_positions=int(cfg.get("skip_prefix_positions", 2)),
            early_window_tokens=int(cfg.get("early_window_tokens", 16)),
            early_decay_tokens=int(cfg.get("early_decay_tokens", 16)),
            early_boost_scale=float(cfg.get("early_boost_scale", 1.0)),
            steady_scale=float(cfg.get("steady_scale", 1.0)),
            cross_tree_mode=str(cfg.get("cross_tree_mode", "winner_take_most")),
            max_active_trees=int(cfg.get("max_active_trees", 2)),
            outlier_multiplier=float(cfg.get("outlier_multiplier", 5.0)),
            early_max_delta_ratio=early_max_delta_ratio,
            probe_space=str(cfg.get("probe_space", "auto")),
            gate_activation=str(cfg.get("gate_activation", "auto")),
            tap_a_spec=tap_a_spec,
            forest_topology=topology,
            lead_anti_spec=lead_spec,
            apply_b_dec_to_input=False,
            softplus_floor=0.0,
            metadata=dict(cfg.get("metadata") or {}),
        )


# ---------------------------------------------------------------------------
# Manifest v2.6 Coexistence Contract Exporter & Validator
# ---------------------------------------------------------------------------


def export_cartridge_v2_6_attitude_coexistence_spec(
    bank: MultiLayerValueTreeBank,
    *,
    rel_safetensors_path: str = "attitude/value_forest.safetensors",
    lead_anti_rel_path: Optional[str] = None,
    preferred_layer_hook_order: str = "style_before_attitude",
) -> Dict[str, Any]:
    """Export canonical Cartridge v2.6 Slot 3 Attitude manifest coexistence specification."""
    if not isinstance(bank, MultiLayerValueTreeBank):
        raise TypeError(f"Expected MultiLayerValueTreeBank, got {type(bank).__name__}.")

    vf_summary: Optional[Dict[str, Any]] = None
    if bank.forest_topology is not None:
        vf_summary = {
            "num_trees": int(bank.forest_topology.num_trees),
            "num_nodes": int(bank.forest_topology.num_nodes),
            "root_cluster_ids": list(bank.forest_topology.root_cluster_ids),
            "override_cluster_ids": list(bank.forest_topology.override_cluster_ids),
            "cross_tree_mode": bank.cross_tree_mode,
            "max_active_trees": int(bank.max_active_trees),
        }

    lead_meta: Optional[Dict[str, Any]] = None
    if bank.lead_anti_spec is not None or lead_anti_rel_path:
        la = bank.lead_anti_spec
        lead_meta = {
            "enabled": True,
            "path": str(lead_anti_rel_path or "attitude/lead_anti_capitulation.safetensors"),
            "layers": list(la.layers) if la is not None else list(bank.steer_layers),
            "gamma_lead": float(la.gamma_lead) if la is not None else 1.35,
            "lead_window_tokens": int(la.lead_window_tokens) if la is not None else 16,
            "lead_decay_tokens": int(la.lead_decay_tokens) if la is not None else 8,
            "include_prefill_last_token": bool(la.include_prefill_last_token) if la is not None else True,
        }

    early_cap_val = None if bank.early_max_delta_ratio is None else float(bank.early_max_delta_ratio)

    return {
        "cartridge_schema_version": CARTRIDGE_ATTITUDE_V2_6_SCHEMA_VERSION,
        "slot": 3,
        "slot_name": "attitude",
        "format": CARTRIDGE_MULTILAYER_VALUE_TREE_FORMAT_ID,
        "carrier_mode": bank.carrier_mode,
        "persona_id": bank.persona_id,
        "model_repo": bank.model_repo,
        "path": str(rel_safetensors_path),
        "probe_layers": [int(l) for l in bank.probe_layers],
        "steer_layers": [int(l) for l in bank.steer_layers],
        "num_clusters": int(bank.num_clusters),
        "preferred_layer_hook_order": str(preferred_layer_hook_order),
        "cross_tree_mode": bank.cross_tree_mode,
        "max_active_trees": int(bank.max_active_trees),
        "outlier_multiplier": float(bank.outlier_multiplier),
        "probe_space": bank.resolved_probe_space(),
        "gate_activation": bank.resolved_gate_activation(),
        "early_max_delta_ratio": early_cap_val,
        "early_window_schedule": {
            "early_window_tokens": int(bank.early_window_tokens),
            "early_decay_tokens": int(bank.early_decay_tokens),
            "early_boost_scale": float(bank.early_boost_scale),
            "steady_scale": float(bank.steady_scale),
            "early_max_delta_ratio": early_cap_val,
        },
        "coexistence_contract": {
            "probe_isolation_mode": "latest_user_span_pre_splice",
            "co_splice_order": ["gearbox_p_prose_optional", "concept_v2_capsules"],
            "steer_prefill_mask_mode": "exclude_spliced",
            "preserve_attention_sinks": [0, 1],
            "skip_prefix_positions": int(bank.skip_prefix_positions),
            "outlier_multiplier": float(bank.outlier_multiplier),
            "forbid_pre_user_soft_tokens": True,
            "zero_sae": True,
            "apply_b_dec_to_input": False,
            "softplus_floor": 0.0,
        },
        "probe_invariance_spec": {
            "probe_aggregation": bank.probe_aggregation,
            "probe_space": bank.resolved_probe_space(),
            "gate_activation": bank.resolved_gate_activation(),
            "outlier_multiplier": float(bank.outlier_multiplier),
            "shell_rank_by_layer": {
                str(l): int(bank.shell_basis_probe_by_layer[l].shape[1]) for l in bank.probe_layers
            },
            "chunked_prefill_invariant": True,
        },
        "value_forest": vf_summary,
        "lead_anti_capitulation": lead_meta,
    }


def validate_attitude_v2_6_contract(
    spec: Mapping[str, Any],
    *,
    precision: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Strictly validate a Cartridge v2.6 Slot 3 Attitude coexistence contract against
    all hard architectural redlines (zero-SAE, zero softplus, `exclude_spliced`,
    `forbid_pre_user_soft_tokens`, `apply_b_dec_to_input=False`, and 4-bit prohibition).
    """
    if not isinstance(spec, Mapping):
        raise TypeError(f"Expected mapping for attitude v2.6 spec, got {type(spec).__name__}.")

    if precision is not None:
        validate_v2_1_precision(str(precision))

    ver = str(spec.get("cartridge_schema_version") or "").strip()
    if ver != CARTRIDGE_ATTITUDE_V2_6_SCHEMA_VERSION:
        raise ValueError(
            f"Attitude v2.6 contract violation: cartridge_schema_version='{ver}' != "
            f"'{CARTRIDGE_ATTITUDE_V2_6_SCHEMA_VERSION}'."
        )
    slot = spec.get("slot")
    if slot != 3 or isinstance(slot, bool):
        raise ValueError(f"Attitude v2.6 contract violation: slot={slot!r} != 3.")
    carrier = str(spec.get("carrier_mode") or "").strip().lower()
    if carrier != "residual_low_rank":
        raise ValueError(
            f"Attitude v2.6 contract violation: carrier_mode='{carrier}' != 'residual_low_rank' (zero-SAE redline)."
        )

    coex = spec.get("coexistence_contract")
    if not isinstance(coex, Mapping):
        raise ValueError("Attitude v2.6 contract violation: missing 'coexistence_contract' mapping.")

    if coex.get("forbid_pre_user_soft_tokens") is not True:
        raise ValueError(
            "Attitude v2.6 contract violation: coexistence_contract.forbid_pre_user_soft_tokens must be True."
        )
    if str(coex.get("steer_prefill_mask_mode") or "").strip() != "exclude_spliced":
        raise ValueError(
            "Attitude v2.6 contract violation: coexistence_contract.steer_prefill_mask_mode "
            f"must be 'exclude_spliced', got {coex.get('steer_prefill_mask_mode')!r}."
        )
    if coex.get("apply_b_dec_to_input", False) is not False:
        raise ValueError(
            "Attitude v2.6 contract violation: coexistence_contract.apply_b_dec_to_input must be False."
        )
    sf_top = spec.get("softplus_floor", 0.0)
    sf_coex = coex.get("softplus_floor", 0.0)
    if (sf_top is not None and float(sf_top) > 0.0) or (sf_coex is not None and float(sf_coex) > 0.0):
        raise ValueError(
            f"Attitude v2.6 contract violation: softplus_floor must be 0.0 (got top={sf_top}, coex={sf_coex})."
        )
    cm = str(spec.get("clamp_mode") or coex.get("clamp_mode") or "").strip().lower()
    if cm in _FORBIDDEN_SOFTPLUS_MODES:
        raise ValueError(f"Attitude v2.6 contract violation: forbidden clamp_mode='{cm}'.")

    if "cross_tree_mode" in spec and spec["cross_tree_mode"] is not None:
        ctm = str(spec["cross_tree_mode"]).strip().lower()
        if ctm not in LEGAL_CROSS_TREE_MODES:
            raise ValueError(
                f"Attitude v2.6 contract violation: unsupported cross_tree_mode='{ctm}'."
            )
    if "outlier_multiplier" in spec and spec["outlier_multiplier"] is not None:
        om = float(spec["outlier_multiplier"])
        if not math.isfinite(om) or om < 0.0:
            raise ValueError(
                f"Attitude v2.6 contract violation: outlier_multiplier must be finite >= 0.0, got {om!r}."
            )
    if "early_max_delta_ratio" in spec and spec["early_max_delta_ratio"] is not None:
        emdr = float(spec["early_max_delta_ratio"])
        if not math.isfinite(emdr) or not (0.0 < emdr <= 1.0):
            raise ValueError(
                f"Attitude v2.6 contract violation: early_max_delta_ratio must be in (0, 1], got {emdr!r}."
            )

    return {"valid": True, "schema_version": ver, "carrier_mode": carrier}


# ---------------------------------------------------------------------------
# #049 ValueForest Gate Arbitration (MLX / Torch / NumPy Exact Parity)
# ---------------------------------------------------------------------------


def _precompute_forest_tables(
    topology: ValueForestTopology,
    num_clusters: int,
) -> Dict[str, Any]:
    by_cid = topology.cluster_to_node()
    tree_ids_unique = sorted({n.tree_id for n in topology.nodes})
    tree_id_to_idx = {tid: idx for idx, tid in enumerate(tree_ids_unique)}
    num_trees = max(1, len(tree_ids_unique))

    # Order nodes by ascending depth for top-down cascade
    ordered_nodes = sorted(topology.nodes, key=lambda n: (n.depth, n.cluster_id))
    tree_of_cluster = [0] * num_clusters
    tree_members: List[List[int]] = [[] for _ in range(num_trees)]
    for cid in range(num_clusters):
        node = by_cid.get(cid)
        t_idx = tree_id_to_idx[node.tree_id] if node is not None else 0
        tree_of_cluster[cid] = t_idx
        tree_members[t_idx].append(cid)

    return {
        "num_clusters": num_clusters,
        "num_trees": num_trees,
        "ordered_nodes": ordered_nodes,
        "tree_of_cluster": tree_of_cluster,
        "tree_members": tree_members,
    }


# [BUG FIX - #053 WTM-sum Default vs WTM-peak Opt-In Cross-Tree Normalization]:
# (1) Problem Fixed: Cartridge previously normalized `"winner_take_most"` by dividing `exp_s`
#     by `peak = max(exp_s)` (which is `WTM-peak`, allowing two co-firing trees to sum > 1.0
#     and over-drive residual deltas), diverging from upstream invoker `#053` where
#     `"winner_take_most"` is `WTM-sum` (`exp_s / sum(exp_s)`) and `"winner_take_most_peak"`
#     is an explicit opt-in mode.
# (2) Resolution Logic: Implement `"winner_take_most"` as `WTM-sum` (`exp_s / max(sum(exp_s), 1e-12)`)
#     and `"winner_take_most_peak"` as explicit `WTM-peak` (`exp_s / max(max(exp_s), 1e-12)`), plus
#     `"unweighted"` / `"hard_top_k"` (`active_mask`) and `"independent"` (skip cross-tree competition)
#     with `< 1e-6` numerical parity across PyTorch, MLX, and NumPy.
# (3) Caveats: Keep `"winner_take_most"` (`WTM-sum`) as the strict default across all banks and
#     hooks; only use `"winner_take_most_peak"` when explicitly opted in via `cross_tree_mode`.
def arbitrate_value_forest_gates(
    raw_cluster_gates: Any,
    *,
    topology: ValueForestTopology,
    max_active_trees: int = 2,
    cascade_floor: float = 0.25,
    override_fire_threshold: float = 0.25,
    override_beta: float = 1.0,
    active_tree_temp: float = 0.14,
    cross_tree_mode: str = "winner_take_most",
    precomputed_tables: Optional[Dict[str, Any]] = None,
) -> Any:
    """
    Hierarchical ValueForest gate arbitration (`#049` / `#053`) with exact `< 1e-6` numerical
    parity across `NumPy`, `PyTorch`, and `MLX`:
      1. Top-down within-tree cascade (`child` requires `parent >= cascade_floor`).
      2. Override preemption (`is_override=True` fires independently at `>= override_fire_threshold`
         and attenuates its parent by `1 - override_beta * raw_child`).
      3. Cross-tree competition (deterministic top-`max_active_trees` via iterative argmax +
         `winner_take_most` (`WTM-sum`, default), `winner_take_most_peak` (`WTM-peak`, opt-in),
         `unweighted` / `hard_top_k`, or `independent`).
    """
    mode = str(cross_tree_mode or "winner_take_most").strip().lower()
    if mode not in LEGAL_CROSS_TREE_MODES:
        raise ValueError(f"Unsupported cross_tree_mode '{cross_tree_mode}'.")

    is_torch = _is_torch_tensor(raw_cluster_gates)
    is_mlx = _is_mlx_array(raw_cluster_gates) or hasattr(raw_cluster_gates, "_mx_shim")

    if is_torch:
        import torch

        g_in = raw_cluster_gates.to(dtype=torch.float32)
        orig_dtype = raw_cluster_gates.dtype
        C = int(g_in.shape[-1])
        tbl = precomputed_tables if precomputed_tables is not None else _precompute_forest_tables(topology, C)
        cols = [g_in[..., i] for i in range(C)]
        eff = [torch.zeros_like(cols[0]) for _ in range(C)]
        for node in tbl["ordered_nodes"]:
            cid = node.cluster_id
            if cid >= C:
                continue
            if node.parent_cluster_id is None:
                eff[cid] = cols[cid]
            else:
                pid = node.parent_cluster_id
                if node.is_override:
                    fired = cols[cid] >= float(override_fire_threshold)
                    eff[cid] = torch.where(fired, cols[cid], torch.zeros_like(cols[cid]))
                    supp = torch.clamp(1.0 - float(override_beta) * eff[cid], min=0.0, max=1.0)
                    eff[pid] = eff[pid] * supp
                else:
                    eff[cid] = torch.where(eff[pid] >= float(cascade_floor), cols[cid], torch.zeros_like(cols[cid]))
        eff_mat = torch.stack(eff, dim=-1)  # [..., C]

        T = int(tbl["num_trees"])
        if mode == "independent" or T <= 1:
            return eff_mat.to(dtype=orig_dtype)

        tree_scores_list = []
        for members in tbl["tree_members"]:
            if not members:
                tree_scores_list.append(torch.zeros_like(cols[0]))
            elif len(members) == 1:
                tree_scores_list.append(eff_mat[..., members[0]])
            else:
                tree_scores_list.append(torch.max(eff_mat[..., members], dim=-1).values)
        tree_scores = torch.stack(tree_scores_list, dim=-1)  # [..., T]

        k_t = max(1, min(int(max_active_trees), T))
        rem = tree_scores.clone()
        active_mask = torch.zeros_like(tree_scores)
        for _ in range(k_t):
            idx = torch.argmax(rem, dim=-1, keepdim=True)
            one_hot = torch.zeros_like(tree_scores).scatter_(-1, idx, 1.0)
            active_mask = torch.maximum(active_mask, one_hot)
            rem = torch.where(one_hot > 0.5, torch.full_like(rem, -1e9), rem)
        active_mask = active_mask * (tree_scores > 0.0).to(dtype=torch.float32)

        if mode in ("winner_take_most", "winner_take_most_peak") and float(active_tree_temp) > 0.0:
            temp = max(float(active_tree_temp), 1e-4)
            masked_s = torch.where(active_mask > 0.5, tree_scores, torch.full_like(tree_scores, -1e9))
            max_s = torch.max(masked_s, dim=-1, keepdim=True).values
            exp_s = torch.where(
                active_mask > 0.5,
                torch.exp(torch.clamp((masked_s - max_s) / temp, min=-40.0, max=0.0)),
                torch.zeros_like(tree_scores),
            )
            if mode == "winner_take_most":
                denom = torch.clamp(torch.sum(exp_s, dim=-1, keepdim=True), min=1e-12)
                tree_mult = torch.where(max_s > -1e8, exp_s / denom, torch.zeros_like(tree_scores))
            else:
                peak = torch.clamp(torch.max(exp_s, dim=-1, keepdim=True).values, min=1e-12)
                tree_mult = torch.where(max_s > -1e8, exp_s / peak, torch.zeros_like(tree_scores))
        else:
            tree_mult = active_mask

        cl_tree_idx = torch.tensor(tbl["tree_of_cluster"], device=g_in.device, dtype=torch.long)
        cl_mult = tree_mult[..., cl_tree_idx]
        return (eff_mat * cl_mult).to(dtype=orig_dtype)

    if is_mlx:
        mx = raw_cluster_gates._mx_shim if hasattr(raw_cluster_gates, "_mx_shim") else __import__("mlx.core", fromlist=["*"])
        g_in = raw_cluster_gates.astype(mx.float32)
        orig_dtype = raw_cluster_gates.dtype
        C = int(g_in.shape[-1])
        tbl = precomputed_tables if precomputed_tables is not None else _precompute_forest_tables(topology, C)
        cols = [g_in[..., i] for i in range(C)]
        zeros_like_col = mx.zeros_like(cols[0])
        eff = [zeros_like_col for _ in range(C)]
        for node in tbl["ordered_nodes"]:
            cid = node.cluster_id
            if cid >= C:
                continue
            if node.parent_cluster_id is None:
                eff[cid] = cols[cid]
            else:
                pid = node.parent_cluster_id
                if node.is_override:
                    fired = cols[cid] >= float(override_fire_threshold)
                    eff[cid] = mx.where(fired, cols[cid], zeros_like_col)
                    supp = mx.clip(1.0 - float(override_beta) * eff[cid], 0.0, 1.0)
                    eff[pid] = eff[pid] * supp
                else:
                    eff[cid] = mx.where(eff[pid] >= float(cascade_floor), cols[cid], zeros_like_col)
        eff_mat = mx.stack(eff, axis=-1)

        T = int(tbl["num_trees"])
        if mode == "independent" or T <= 1:
            return eff_mat.astype(orig_dtype)

        tree_scores_list = []
        for members in tbl["tree_members"]:
            if not members:
                tree_scores_list.append(zeros_like_col)
            elif len(members) == 1:
                tree_scores_list.append(eff[members[0]])
            else:
                cur_m = eff[members[0]]
                for m_cid in members[1:]:
                    cur_m = mx.maximum(cur_m, eff[m_cid])
                tree_scores_list.append(cur_m)
        tree_scores = mx.stack(tree_scores_list, axis=-1)

        k_t = max(1, min(int(max_active_trees), T))
        rem = tree_scores
        active_mask = mx.zeros_like(tree_scores)
        t_arange = mx.arange(T, dtype=mx.int32)
        for _ in range(len(tree_scores.shape) - 1):
            t_arange = t_arange[None, ...]
        for _ in range(k_t):
            idx = mx.argmax(rem, axis=-1, keepdims=True)
            one_hot = (t_arange == idx).astype(mx.float32)
            active_mask = mx.maximum(active_mask, one_hot)
            rem = mx.where(one_hot > 0.5, -1e9, rem)
        active_mask = active_mask * (tree_scores > 0.0).astype(mx.float32)

        if mode in ("winner_take_most", "winner_take_most_peak") and float(active_tree_temp) > 0.0:
            temp = max(float(active_tree_temp), 1e-4)
            masked_s = mx.where(active_mask > 0.5, tree_scores, -1e9)
            max_s = mx.max(masked_s, axis=-1, keepdims=True)
            exp_s = mx.where(
                active_mask > 0.5,
                mx.exp(mx.clip((masked_s - max_s) / temp, -40.0, 0.0)),
                0.0,
            )
            if mode == "winner_take_most":
                denom = mx.maximum(mx.sum(exp_s, axis=-1, keepdims=True), 1e-12)
                tree_mult = mx.where(max_s > -1e8, exp_s / denom, 0.0)
            else:
                peak = mx.maximum(mx.max(exp_s, axis=-1, keepdims=True), 1e-12)
                tree_mult = mx.where(max_s > -1e8, exp_s / peak, 0.0)
        else:
            tree_mult = active_mask

        cl_mult_cols = [tree_mult[..., t_idx] for t_idx in tbl["tree_of_cluster"]]
        cl_mult = mx.stack(cl_mult_cols, axis=-1)
        return (eff_mat * cl_mult).astype(orig_dtype)

    # NumPy path
    g_np = np.asarray(raw_cluster_gates, dtype=np.float32)
    orig_dtype = g_np.dtype
    C = int(g_np.shape[-1])
    tbl = precomputed_tables if precomputed_tables is not None else _precompute_forest_tables(topology, C)
    cols = [g_np[..., i] for i in range(C)]
    eff = [np.zeros_like(cols[0], dtype=np.float32) for _ in range(C)]
    for node in tbl["ordered_nodes"]:
        cid = node.cluster_id
        if cid >= C:
            continue
        if node.parent_cluster_id is None:
            eff[cid] = cols[cid].copy()
        else:
            pid = node.parent_cluster_id
            if node.is_override:
                fired = cols[cid] >= float(override_fire_threshold)
                eff[cid] = np.where(fired, cols[cid], 0.0).astype(np.float32)
                supp = np.clip(1.0 - float(override_beta) * eff[cid], 0.0, 1.0).astype(np.float32)
                eff[pid] = (eff[pid] * supp).astype(np.float32)
            else:
                eff[cid] = np.where(eff[pid] >= float(cascade_floor), cols[cid], 0.0).astype(np.float32)
    eff_mat = np.stack(eff, axis=-1).astype(np.float32)

    T = int(tbl["num_trees"])
    if mode == "independent" or T <= 1:
        return eff_mat.astype(orig_dtype, copy=False)

    tree_scores_list = []
    for members in tbl["tree_members"]:
        if not members:
            tree_scores_list.append(np.zeros_like(cols[0], dtype=np.float32))
        elif len(members) == 1:
            tree_scores_list.append(eff_mat[..., members[0]])
        else:
            tree_scores_list.append(np.max(eff_mat[..., members], axis=-1))
    tree_scores = np.stack(tree_scores_list, axis=-1).astype(np.float32)

    k_t = max(1, min(int(max_active_trees), T))
    rem = tree_scores.copy()
    active_mask = np.zeros_like(tree_scores, dtype=np.float32)
    for _ in range(k_t):
        idx = np.argmax(rem, axis=-1, keepdims=True)
        one_hot = np.zeros_like(tree_scores, dtype=np.float32)
        np.put_along_axis(one_hot, idx, 1.0, axis=-1)
        active_mask = np.maximum(active_mask, one_hot)
        rem = np.where(one_hot > 0.5, -1e9, rem)
    active_mask = active_mask * (tree_scores > 0.0).astype(np.float32)

    if mode in ("winner_take_most", "winner_take_most_peak") and float(active_tree_temp) > 0.0:
        temp = max(float(active_tree_temp), 1e-4)
        masked_s = np.where(active_mask > 0.5, tree_scores, -1e9)
        max_s = np.max(masked_s, axis=-1, keepdims=True)
        exp_s = np.where(
            active_mask > 0.5,
            np.exp(np.clip((masked_s - max_s) / temp, -40.0, 0.0)),
            0.0,
        ).astype(np.float32)
        if mode == "winner_take_most":
            denom = np.maximum(np.sum(exp_s, axis=-1, keepdims=True), 1e-12)
            tree_mult = np.where(max_s > -1e8, exp_s / denom, 0.0).astype(np.float32)
        else:
            peak = np.maximum(np.max(exp_s, axis=-1, keepdims=True), 1e-12)
            tree_mult = np.where(max_s > -1e8, exp_s / peak, 0.0).astype(np.float32)
    else:
        tree_mult = active_mask

    cl_mult = tree_mult[..., tbl["tree_of_cluster"]]
    return (eff_mat * cl_mult).astype(orig_dtype, copy=False)


# ---------------------------------------------------------------------------
# Massive-Activation Runtime Norm-Outlier Guard (NumPy / MLX / Torch Parity)
# ---------------------------------------------------------------------------


# [BUG FIX - Qwen2.5-7B-Instruct Massive-Activation Sink at pos=2 (180.3x Norm Spike)]:
# (1) Problem Fixed: On real `Qwen/Qwen2.5-7B-Instruct` (8-bit MLX), the default
#     `<|im_start|>system\n` header produces a massive activation spike at `pos=2` (`'\n'`,
#     L2 norm `14,374.8` vs median token norm `79.74`, `180.3x`). Capture-time
#     non-sink filtering excluded `pos=2` via `outlier_multiplier=5.0`, whereas runtime
#     `MultiLayerValueTreeHook.apply_upstream_layer` only masked `pos < 2`, allowing `pos=2`
#     to hijack `h_mean` during prefill and collapse live gate firing to `0.00`.
# (2) Resolution Logic: Provide exact `< 1e-5`-parity norm-outlier masks across NumPy,
#     pure MLX (`mx.sort` — ZERO host sync!), and PyTorch (`torch.sort`): for any prefill
#     chunk with `seq_len >= 3` and `outlier_multiplier > 0`, compute per-token L2 norms,
#     exact sequence-axis median (average of the two middle sorted values for even `seq_len`),
#     mask `tok_norms <= outlier_multiplier * max(med_norm, 1e-6)`, and fall back per batch
#     row to the unmasked `mask` if all valid tokens in that row would otherwise be zeroed out.
# (3) Caveats: Keep exact sorted-median math identical across all 3 backends (do NOT use
#     `torch.median` which picks the lower element for even lengths); pass
#     `outlier_multiplier=0.0` only to explicitly disable runtime sink masking.
def _apply_norm_outlier_mask_np(
    mask_bool: np.ndarray,
    h_np: np.ndarray,
    outlier_multiplier: float = 5.0,
) -> np.ndarray:
    arr_h = np.asarray(h_np, dtype=np.float32)
    seq_len = int(arr_h.shape[-2])
    orig_is_bool = np.asarray(mask_bool).dtype == np.bool_
    m_f32 = np.asarray(mask_bool, dtype=np.float32)
    squeezed = False
    if m_f32.ndim == arr_h.ndim - 1:
        m_f32 = m_f32[..., None]
        squeezed = True
    elif m_f32.ndim == 1 and arr_h.ndim == 3:
        m_f32 = np.broadcast_to(m_f32[None, :, None], (arr_h.shape[0], seq_len, 1)).copy()
    if float(outlier_multiplier) <= 0.0 or seq_len < 3:
        out = m_f32[..., 0] if squeezed else m_f32
        return (out > 0.5) if orig_is_bool else out.astype(np.float32, copy=False)
    tok_norms = np.sqrt(np.maximum(np.sum(arr_h * arr_h, axis=-1, keepdims=True), 0.0)).astype(np.float32)
    sorted_norms = np.sort(tok_norms, axis=-2)
    mid = seq_len // 2
    if seq_len % 2 == 1:
        med_norm = sorted_norms[..., mid : mid + 1, :]
    else:
        med_norm = np.float32(0.5) * (
            sorted_norms[..., mid - 1 : mid, :] + sorted_norms[..., mid : mid + 1, :]
        )
    thresh = (
        np.float32(outlier_multiplier) * np.maximum(med_norm, np.float32(1e-6))
    ).astype(np.float32)
    non_outlier = (tok_norms <= thresh).astype(np.float32)
    m_masked = (m_f32 * non_outlier).astype(np.float32)
    row_has_valid = np.sum(m_masked, axis=-2, keepdims=True) > 0.0
    out = np.where(row_has_valid, m_masked, m_f32).astype(np.float32)
    if squeezed:
        out = out[..., 0]
    return (out > 0.5) if orig_is_bool else out


def _apply_norm_outlier_mask_mx(
    mask_f32: Any,
    h_mx: Any,
    seq_len: int,
    outlier_multiplier: float = 5.0,
) -> Any:
    if float(outlier_multiplier) <= 0.0 or int(seq_len) < 3:
        return mask_f32
    mx = (
        h_mx._mx_shim
        if hasattr(h_mx, "_mx_shim")
        else (mask_f32._mx_shim if hasattr(mask_f32, "_mx_shim") else __import__("mlx.core", fromlist=["*"]))
    )
    x_f32 = h_mx.astype(mx.float32)
    m_mx = mask_f32.astype(mx.float32)
    squeezed = len(m_mx.shape) == len(x_f32.shape) - 1
    if squeezed:
        m_mx = m_mx[..., None]
    tok_norms = mx.sqrt(mx.maximum(mx.sum(x_f32 * x_f32, axis=-1, keepdims=True), 0.0))
    sorted_norms = mx.sort(tok_norms, axis=-2)
    mid = int(seq_len) // 2
    if int(seq_len) % 2 == 1:
        med_norm = sorted_norms[..., mid : mid + 1, :]
    else:
        med_norm = 0.5 * (
            sorted_norms[..., mid - 1 : mid, :] + sorted_norms[..., mid : mid + 1, :]
        )
    thresh = float(outlier_multiplier) * mx.maximum(med_norm, 1e-6)
    non_outlier = (tok_norms <= thresh).astype(mx.float32)
    m_masked = m_mx * non_outlier
    row_has_valid = mx.sum(m_masked, axis=-2, keepdims=True) > 0.0
    out = mx.where(row_has_valid, m_masked, m_mx)
    return out[..., 0] if squeezed else out


def _apply_norm_outlier_mask_torch(
    mask_f32: Any,
    h_t: Any,
    seq_len: int,
    outlier_multiplier: float = 5.0,
) -> Any:
    if float(outlier_multiplier) <= 0.0 or int(seq_len) < 3:
        return mask_f32
    import torch

    x_f32 = h_t.to(dtype=torch.float32)
    m_t = mask_f32.to(dtype=torch.float32)
    squeezed = m_t.ndim == x_f32.ndim - 1
    if squeezed:
        m_t = m_t.unsqueeze(-1)
    tok_norms = torch.sqrt(torch.clamp(torch.sum(x_f32 * x_f32, dim=-1, keepdim=True), min=0.0))
    sorted_norms, _ = torch.sort(tok_norms, dim=-2)
    mid = int(seq_len) // 2
    if int(seq_len) % 2 == 1:
        med_norm = sorted_norms[..., mid : mid + 1, :]
    else:
        med_norm = 0.5 * (
            sorted_norms[..., mid - 1 : mid, :] + sorted_norms[..., mid : mid + 1, :]
        )
    thresh = float(outlier_multiplier) * torch.clamp(med_norm, min=1e-6)
    non_outlier = (tok_norms <= thresh).to(dtype=torch.float32)
    m_masked = m_t * non_outlier
    row_has_valid = torch.sum(m_masked, dim=-2, keepdim=True) > 0.0
    out = torch.where(row_has_valid, m_masked, m_t)
    return out.squeeze(-1) if squeezed else out


# ---------------------------------------------------------------------------
# Runtime Hooks: MultiLayerValueTreeHook & ValueForestHook
# ---------------------------------------------------------------------------


def _to_numpy_f32(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return np.asarray(x, dtype=np.float32)
    if _is_torch_tensor(x):
        return x.detach().to(device="cpu", dtype=__import__("torch").float32).numpy()
    if _is_mlx_array(x):
        import mlx.core as mx

        arr = x.astype(mx.float32)
        mx.eval(arr)
        return np.asarray(arr, dtype=np.float32)
    if hasattr(x, "to_numpy"):
        return np.asarray(x.to_numpy(), dtype=np.float32)
    return np.asarray(x, dtype=np.float32)


class MultiLayerValueTreeHook:
    """
    Chunk-invariant, dual-backend (`NumPy` / `MLX` / `PyTorch`) Slot 3 ValueTree hook.

    Guarantees:
      1. `TurnProbeIsolationSpec` chunked-prefill invariance (including 1-token final chunk
         keeping `_decode_step == 0`, advancing `_decode_step = 1, 2, ...` strictly on decode).
      2. Strictly tracks `_steer_seen_by_layer` BEFORE the `O(1)` dormant short-circuit.
      3. `exclude_spliced` masks Attention Sinks `[0, skip_prefix_positions)`, special tokens,
         and `splice_span [s0, s1)` (`spliced_delta == 0.0` exact!).
      4. Same-layer `L_probe == L_steer` read-then-steer handled cleanly in `make_layer_modifiers()`.
    """

    def __init__(
        self,
        bank: MultiLayerValueTreeBank,
        *,
        special_token_ids: Optional[Iterable[int]] = None,
        steer_prefill_mask_mode: str = "exclude_spliced",
        alpha_scale: float = 1.0,
        outlier_multiplier: Optional[float] = None,
    ) -> None:
        if not isinstance(bank, MultiLayerValueTreeBank):
            raise TypeError(f"Expected MultiLayerValueTreeBank, got {type(bank).__name__}.")
        self.bank = bank
        self.special_token_ids: Set[int] = {int(t) for t in (special_token_ids or ())}
        self.steer_prefill_mask_mode: str = str(steer_prefill_mask_mode or "exclude_spliced").strip()
        self.alpha_scale: float = float(alpha_scale)
        raw_om = bank.outlier_multiplier if outlier_multiplier is None else outlier_multiplier
        self.outlier_multiplier: float = float(raw_om)
        if not math.isfinite(self.outlier_multiplier) or self.outlier_multiplier < 0.0:
            raise ValueError(
                f"outlier_multiplier must be finite and >= 0.0, got {self.outlier_multiplier!r}."
            )

        # Pack probe bank prototypes per probe layer: [P_total, D] (full_d) or [P_total, d_proj] (subspace)
        self._probe_protos_by_layer: Dict[int, np.ndarray] = {}
        for l in bank.probe_layers:
            parts = [c.prototypes_by_layer[l] for c in bank.clusters]
            self._probe_protos_by_layer[l] = np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)

        self._torch_steer_cache: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
        self._mlx_steer_cache: Dict[int, List[Dict[str, Any]]] = {}

        self._isolation: Optional[TurnProbeIsolationSpec] = None
        self._prefill_seen_by_layer: Dict[int, int] = {}
        self._steer_seen_by_layer: Dict[int, int] = {}
        self._last_steer_chunk_start: Dict[int, int] = {}
        self._decode_seen_by_layer: Dict[int, int] = {}
        self._decode_step: int = 0

        # Chunk-invariant probe accumulators per probe layer
        self._probe_acc_sum_by_layer: Dict[int, Optional[np.ndarray]] = {}
        self._probe_acc_w_by_layer: Dict[int, Optional[np.ndarray]] = {}
        self._probe_lme_max_by_layer: Dict[int, Optional[np.ndarray]] = {}
        self._probe_lme_exp_by_layer: Dict[int, Optional[np.ndarray]] = {}
        self._latched_prompt_mean_by_layer: Dict[int, np.ndarray] = {}
        self._latched_tap_a_by_layer: Dict[int, np.ndarray] = {}

        # Multi-probe-layer chunk & latched proto-score fusion state
        self._pending_chunk_key: Optional[Tuple[int, int]] = None
        self._pending_proto_scores_by_layer: Dict[int, np.ndarray] = {}
        self._pending_has_probe_by_layer: Dict[int, np.ndarray] = {}
        self._latched_proto_scores_by_layer: Dict[int, np.ndarray] = {}

        # Per-chunk & latched gates: [B, M, C] and [B, 1, C]
        self._current_eff_gates: Optional[np.ndarray] = None
        self._latched_raw_gates: Optional[np.ndarray] = None
        self._latched_eff_gates: Optional[np.ndarray] = None
        self._latched_per_cl_max: Optional[np.ndarray] = None
        self._latched_last_token_max: float = 0.0

        self._audit: Dict[str, Any] = {}
        self.reset_context()

    def reset_context(self) -> None:
        """Reset all per-turn state, probe accumulators, latched gates, and audit telemetry."""
        self._prefill_seen_by_layer = {l: 0 for l in self.bank.probe_layers}
        self._steer_seen_by_layer = {l: 0 for l in self.bank.steer_layers}
        self._last_steer_chunk_start = {}
        self._decode_seen_by_layer = {l: 0 for l in self.bank.probe_layers}
        self._decode_step = 0
        self._probe_acc_sum_by_layer = {l: None for l in self.bank.probe_layers}
        self._probe_acc_w_by_layer = {l: None for l in self.bank.probe_layers}
        self._probe_lme_max_by_layer = {l: None for l in self.bank.probe_layers}
        self._probe_lme_exp_by_layer = {l: None for l in self.bank.probe_layers}
        self._latched_prompt_mean_by_layer = {}
        self._latched_tap_a_by_layer = {}
        self._pending_chunk_key = None
        self._pending_proto_scores_by_layer = {}
        self._pending_has_probe_by_layer = {}
        self._latched_proto_scores_by_layer = {}
        self._current_eff_gates = None
        self._latched_raw_gates = None
        self._latched_eff_gates = None
        self._latched_per_cl_max = None
        self._latched_last_token_max = 0.0
        self._audit = {
            "probe_calls": 0,
            "steer_calls": 0,
            "short_circuits": 0,
            "max_eff_gate": 0.0,
            "max_delta_ratio": 0.0,
            "per_layer": {
                str(l): {"calls": 0, "short_circuits": 0, "max_delta_ratio": 0.0}
                for l in self.bank.steer_layers
            },
        }

    def set_turn_probe_isolation(
        self,
        isolation: Optional[Union[TurnProbeIsolationSpec, Mapping[str, Any]]],
        steer_prefill_mask_mode: str = "exclude_spliced",
    ) -> None:
        """Configure turn probe isolation (accepting spec, dict, or None) and reset counters."""
        self._isolation = _coerce_isolation_spec(isolation)
        self.steer_prefill_mask_mode = str(steer_prefill_mask_mode or "exclude_spliced").strip()
        self.reset_context()

    @property
    def current_decode_step(self) -> int:
        return int(self._decode_step)

    def _arbitrate_gates(self, raw_gates: np.ndarray) -> np.ndarray:
        """Default ValueTree gate pass-through (overridden by `ValueForestHook`)."""
        return raw_gates

    def _early_schedule_scale(self, step: int) -> float:
        s = int(step)
        if s <= self.bank.early_window_tokens:
            return float(self.bank.early_boost_scale)
        if self.bank.early_decay_tokens <= 0:
            return float(self.bank.steady_scale)
        off = s - self.bank.early_window_tokens
        if off >= self.bank.early_decay_tokens:
            return float(self.bank.steady_scale)
        w = 0.5 * (1.0 + math.cos(math.pi * off / float(self.bank.early_decay_tokens)))
        return float(self.bank.steady_scale + w * (self.bank.early_boost_scale - self.bank.steady_scale))

    def _step_max_delta_ratio(self, layer: int, step: int) -> float:
        """
        Return per-step combined L2 delta ratio ceiling for `layer`:
          - When `bank.early_max_delta_ratio` is set and `> base_cap`:
            holds `early_max_delta_ratio` for `step <= early_window_tokens`,
            cosine-decays to `base_cap = bank.max_delta_ratio_by_layer[layer]`
            over `early_decay_tokens`, and returns `base_cap` thereafter.
        """
        base_cap = float(self.bank.max_delta_ratio_by_layer[int(layer)])
        early_cap = self.bank.early_max_delta_ratio
        if early_cap is None or float(early_cap) <= base_cap or self.bank.early_window_tokens <= 0:
            return base_cap
        e_cap = float(early_cap)
        s = max(0, int(step))
        if s <= self.bank.early_window_tokens:
            return e_cap
        if self.bank.early_decay_tokens <= 0:
            return base_cap
        off = s - self.bank.early_window_tokens
        if off >= self.bank.early_decay_tokens:
            return base_cap
        w = 0.5 * (1.0 + math.cos(math.pi * off / float(self.bank.early_decay_tokens)))
        return float(base_cap + w * (e_cap - base_cap))

    # [BUG FIX - #043 Full-D Probe Normalization vs Low-Rank Subspace Re-Normalization]:
    # (1) Problem Fixed: Projecting `x = vec - bg` into a low-rank `d_proj=32` subspace `U`
    #     and re-normalizing `z / ||z||` discarded orthogonal norm energy, inflating off-domain
    #     prototype cosine scores (`max_off` up to `0.89`) and collapsing deadzone headroom.
    # (2) Resolution Logic: When `bank.is_full_d_probe_layer(layer)` is True (`probe_space ==
    #     "full_d"` or `"auto"` with empty `(0,0)` / full `(D,D)` `U_bank`), center `x = vec - bg`,
    #     project out `shell` if present, L2-normalize in FULL `D`-dim space, and dot directly
    #     with unit-norm full-D prototypes `[P_total, D]`. Legacy `subspace` banks (`d_proj < D`)
    #     retain the exact `z = x @ U` path for 100% backward compatibility.
    # (3) Caveats: Full-D banks pair naturally with `gate_activation="tanh"` (auto-resolved when
    #     `gate_activation="auto"`), while legacy subspace banks keep linear clip.
    def _score_projected_probe(self, layer: int, vec: np.ndarray) -> np.ndarray:
        """Compute prototype cosine scores `[..., P_total]` in full-D or legacy subspace probe space."""
        bg = self.bank.bg_mean_probe_by_layer[layer]
        shell = self.bank.shell_basis_probe_by_layer[layer]
        x = vec - bg
        if shell.shape[1] > 0:
            x = x - (x @ shell) @ shell.T
        protos = self._probe_protos_by_layer[layer]  # [P_total, D] or [P_total, d_proj]
        p_norm = np.sqrt(np.maximum(np.sum(protos * protos, axis=-1, keepdims=True), 0.0)) + 1e-8
        p_unit = protos / p_norm
        if self.bank.is_full_d_probe_layer(layer):
            x_norm = np.sqrt(np.maximum(np.sum(x * x, axis=-1, keepdims=True), 0.0)) + 1e-8
            x_unit = x / x_norm
            return (x_unit @ p_unit.T).astype(np.float32)
        U = self.bank.U_bank_probe_by_layer[layer]
        z = x @ U  # [..., d_proj]
        z_norm = np.sqrt(np.maximum(np.sum(z * z, axis=-1, keepdims=True), 0.0)) + 1e-8
        z_unit = z / z_norm
        return (z_unit @ p_unit.T).astype(np.float32)

    def _proto_scores_to_cluster_gates(self, proto_scores: np.ndarray) -> np.ndarray:
        """Apply hard deadzone (`tanh` for full_d/tanh, linear clip for legacy subspace) & max-pool into `[..., C]`."""
        excess = np.maximum(proto_scores - self.bank.deadzones_bank_src, 0.0)
        if self.bank.resolved_gate_activation() == "tanh":
            raw_p = np.where(
                proto_scores > self.bank.deadzones_bank_src,
                np.tanh(excess / self.bank.scales_bank_src),
                0.0,
            ).astype(np.float32)
        else:
            raw_p = np.clip(
                (proto_scores - self.bank.deadzones_bank_src) / self.bank.scales_bank_src,
                0.0,
                1.0,
            ).astype(np.float32)
        C = self.bank.num_clusters
        out_shape = raw_p.shape[:-1] + (C,)
        cl_gates = np.zeros(out_shape, dtype=np.float32)
        cmap = self.bank.proto_cluster_map
        for cid in range(C):
            idxs = np.flatnonzero(cmap == cid)
            if idxs.size > 0:
                cl_gates[..., cid] = np.max(raw_p[..., idxs], axis=-1)
        return cl_gates

    def _compute_tap_a_bonus(self, layer: int, h_tap: np.ndarray) -> Optional[np.ndarray]:
        ta = self.bank.tap_a_spec
        if ta is None or layer not in ta.probe_layers:
            return None
        use_tanh = self.bank.resolved_gate_activation() == "tanh"
        d_dir = ta.secular_drift_dir_by_layer[layer]
        h_n = h_tap / (np.sqrt(np.maximum(np.sum(h_tap * h_tap, axis=-1, keepdims=True), 0.0)) + 1e-8)
        drift_s = np.sum(h_n * d_dir, axis=-1, keepdims=True)
        dz_d = ta.drift_deadzone_by_layer.get(layer, 0.0)
        sc_d = max(ta.drift_scale_by_layer.get(layer, 1.0), 1e-6)
        if use_tanh:
            g_drift = np.where(drift_s > dz_d, np.tanh(np.maximum(drift_s - dz_d, 0.0) / sc_d), 0.0)
        else:
            g_drift = np.clip((drift_s - dz_d) / sc_d, 0.0, 1.0)

        protos = ta.cluster_protos_by_layer[layer]
        p_n = protos / (np.sqrt(np.maximum(np.sum(protos * protos, axis=-1, keepdims=True), 0.0)) + 1e-8)
        p_s = h_n @ p_n.T
        dz_c = ta.cluster_deadzones_by_layer[layer]
        sc_c = np.maximum(ta.cluster_scales_by_layer[layer], 1e-6)
        if use_tanh:
            g_proto = np.where(p_s > dz_c, np.tanh(np.maximum(p_s - dz_c, 0.0) / sc_c), 0.0)
        else:
            g_proto = np.clip((p_s - dz_c) / sc_c, 0.0, 1.0)
        return np.clip(ta.drift_weight * g_drift + ta.proto_weight * g_proto, 0.0, 1.0).astype(np.float32)

    def apply_upstream_layer(
        self,
        layer: int,
        h_src: Any,
        token_ids: Optional[Sequence[int]] = None,
    ) -> Any:
        """
        Read-only upstream probe at `layer`. Computes chunk-invariant causal prompt gates
        over `user_probe_span` (never modifying `h_src`) and updates `_decode_step` cleanly.
        """
        l_int = int(layer)
        if l_int not in self.bank.probe_layers:
            return h_src

        h_np = _to_numpy_f32(h_src)
        if h_np.ndim == 2:
            h_b = h_np[None, :, :]
        elif h_np.ndim == 3:
            h_b = h_np
        else:
            return h_src

        B, M, D = h_b.shape
        if M == 0:
            return h_src

        self._audit["probe_calls"] += 1
        iso = self._isolation
        chunk_start = self._prefill_seen_by_layer.get(l_int, 0)

        if iso is not None:
            is_prefill_chunk = chunk_start < iso.expected_prefill_tokens
            if is_prefill_chunk:
                self._prefill_seen_by_layer[l_int] = chunk_start + M
                # Keep _decode_step == 0 on ALL prefill chunks (including 1-token final chunk!)
                self._decode_step = 0
            else:
                self._decode_seen_by_layer[l_int] = self._decode_seen_by_layer.get(l_int, 0) + 1
                self._decode_step = max(self._decode_seen_by_layer.values())
        else:
            # Un-isolated mode (e.g. WMT21): first pass (chunk_start == 0) is prefill; subsequent M==1 is decode
            if chunk_start == 0:
                self._prefill_seen_by_layer[l_int] = M
                is_prefill_chunk = True
                self._decode_step = 0
            elif M == 1:
                is_prefill_chunk = False
                self._decode_seen_by_layer[l_int] = self._decode_seen_by_layer.get(l_int, 0) + 1
                self._decode_step = max(self._decode_seen_by_layer.values())
            else:
                self._prefill_seen_by_layer[l_int] = chunk_start + M
                is_prefill_chunk = True
                self._decode_step = 0

        if not is_prefill_chunk:
            # Reuse latched prompt gates across decode steps
            if self._latched_eff_gates is not None:
                self._current_eff_gates = np.broadcast_to(
                    self._latched_eff_gates, (B, M, self.bank.num_clusters)
                ).copy()
            return h_src

        # Determine probe span [u0, u1) & Tap A position (`im_end` vs `pre_splice`)
        if iso is not None:
            u0, u1 = iso.user_probe_span
            s0, _s1 = iso.splice_span
            ta_mode = self.bank.tap_a_spec.tap_a_mode if self.bank.tap_a_spec is not None else "pre_splice"
            if ta_mode == "im_end":
                tap_a_pos = int(u1) if int(u1) < int(s0) else max(0, int(s0) - 1)
            else:
                tap_a_pos = max(0, int(s0) - 1) if int(s0) > 0 else max(0, int(u1) - 1)
        else:
            u0 = min(self.bank.skip_prefix_positions, chunk_start + M)
            u1 = chunk_start + M
            tap_a_pos = max(0, chunk_start + M - 1)

        pos_arr = np.arange(chunk_start, chunk_start + M, dtype=np.int64)
        span_mask_1d = (pos_arr >= u0) & (pos_arr < u1)
        span_mask = np.broadcast_to(span_mask_1d[None, :, None], (B, M, 1)).astype(np.float32).copy()
        if self.outlier_multiplier > 0.0 and M >= 3:
            span_mask = _apply_norm_outlier_mask_np(span_mask, h_b, self.outlier_multiplier)

        agg = self.bank.probe_aggregation
        P_tot = int(self.bank.deadzones_bank_src.shape[0])
        sum_acc = self._probe_acc_sum_by_layer.get(l_int)
        w_acc = self._probe_acc_w_by_layer.get(l_int)
        lme_max = self._probe_lme_max_by_layer.get(l_int)
        lme_exp = self._probe_lme_exp_by_layer.get(l_int)

        if sum_acc is None or sum_acc.shape != (B, D):
            sum_acc = np.zeros((B, D), dtype=np.float64)
        if w_acc is None or w_acc.shape != (B, 1):
            w_acc = np.zeros((B, 1), dtype=np.float64)
        if agg == "score_lme" and (lme_max is None or lme_max.shape != (B, P_tot)):
            lme_max = np.full((B, P_tot), -1e9, dtype=np.float64)
            lme_exp = np.zeros((B, P_tot), dtype=np.float64)

        chunk_proto_scores = np.full((B, M, P_tot), -1e9, dtype=np.float32)
        chunk_has_probe = np.zeros((B, M), dtype=bool)
        span_len = max(1, u1 - u0)

        for m_i in range(M):
            g_pos = chunk_start + m_i
            m_valid = span_mask[:, m_i, 0:1].astype(np.float64)  # [B, 1]
            if float(np.max(m_valid)) > 0.5:
                if agg == "uniform_mean":
                    sum_acc = sum_acc + m_valid * h_b[:, m_i, :].astype(np.float64)
                    w_acc = w_acc + m_valid
                elif agg == "recency_ramp":
                    ramp_w = 1.0 + float(g_pos - u0) / float(max(span_len - 1, 1))
                    w = m_valid * ramp_w
                    sum_acc = sum_acc + w * h_b[:, m_i, :].astype(np.float64)
                    w_acc = w_acc + w
                else:  # score_lme
                    tok_s = self._score_projected_probe(l_int, h_b[:, m_i, :]).astype(np.float64)
                    beta_lme = 6.0
                    scaled = beta_lme * tok_s
                    assert lme_max is not None and lme_exp is not None
                    active_row = m_valid > 0.5
                    new_max = np.where(active_row, np.maximum(lme_max, scaled), lme_max)
                    lme_exp = np.where(
                        active_row,
                        lme_exp * np.exp(lme_max - new_max) + np.exp(scaled - new_max),
                        lme_exp,
                    )
                    lme_max = new_max
                    w_acc = w_acc + m_valid

            has_p = w_acc[:, 0] > 0.0  # [B]
            if np.any(has_p):
                chunk_has_probe[:, m_i] = has_p
                if agg == "score_lme":
                    assert lme_max is not None and lme_exp is not None
                    beta_lme = 6.0
                    safe_w = np.maximum(w_acc[has_p], 1.0)
                    lme_val = (lme_max[has_p] + np.log(np.maximum(lme_exp[has_p] / safe_w, 1e-12))) / beta_lme
                    chunk_proto_scores[has_p, m_i, :] = lme_val.astype(np.float32)
                else:
                    cur_mean = (sum_acc[has_p] / w_acc[has_p]).astype(np.float32)
                    chunk_proto_scores[has_p, m_i, :] = self._score_projected_probe(l_int, cur_mean)

            # Latch Tap A vector when crossing tap_a_pos
            if self.bank.tap_a_spec is not None and g_pos == tap_a_pos:
                self._latched_tap_a_by_layer[l_int] = h_b[:, m_i, :].copy()

        self._probe_acc_sum_by_layer[l_int] = sum_acc
        self._probe_acc_w_by_layer[l_int] = w_acc
        self._probe_lme_max_by_layer[l_int] = lme_max
        self._probe_lme_exp_by_layer[l_int] = lme_exp
        if np.any(w_acc > 0.0) and agg != "score_lme":
            safe_w_all = np.where(w_acc > 0.0, w_acc, 1.0)
            self._latched_prompt_mean_by_layer[l_int] = (sum_acc / safe_w_all).astype(np.float32)

        # Multi-probe-layer fusion: accumulate proto scores for the current `(chunk_start, M)`
        # across all seen probe layers (`1/len(seen_layers)` mean fusion, never overwriting earlier layers).
        chunk_key = (chunk_start, M)
        if self._pending_chunk_key != chunk_key:
            self._pending_chunk_key = chunk_key
            self._pending_proto_scores_by_layer = {}
            self._pending_has_probe_by_layer = {}
        self._pending_proto_scores_by_layer[l_int] = chunk_proto_scores
        self._pending_has_probe_by_layer[l_int] = chunk_has_probe

        seen_layers = sorted(self._pending_proto_scores_by_layer.keys())
        score_sum = np.zeros_like(chunk_proto_scores, dtype=np.float32)
        valid_cnt = np.zeros((B, M, 1), dtype=np.float32)
        for pl in seen_layers:
            pl_s = self._pending_proto_scores_by_layer[pl]
            pl_m = self._pending_has_probe_by_layer[pl][..., None].astype(np.float32)
            score_sum = score_sum + np.where(pl_m > 0.5, pl_s, 0.0)
            valid_cnt = valid_cnt + pl_m
        fused_has_probe = valid_cnt > 0.5
        fused_proto_scores = np.where(
            fused_has_probe,
            score_sum / np.maximum(valid_cnt, 1.0),
            -1e9,
        ).astype(np.float32)

        raw_cl = self._proto_scores_to_cluster_gates(fused_proto_scores)
        raw_cl = raw_cl * fused_has_probe.astype(np.float32)

        # Blend Tap A bonus across all latched Tap A probe layers for positions >= tap_a_pos
        tap_bonus_fused: Optional[np.ndarray] = None
        if self.bank.tap_a_spec is not None and self._latched_tap_a_by_layer:
            ta_bonuses: List[np.ndarray] = []
            for ta_l in sorted(self._latched_tap_a_by_layer.keys()):
                tb = self._compute_tap_a_bonus(ta_l, self._latched_tap_a_by_layer[ta_l])
                if tb is not None:
                    ta_bonuses.append(tb)
            if ta_bonuses:
                tap_bonus_fused = (np.sum(ta_bonuses, axis=0) / float(len(ta_bonuses))).astype(np.float32)
                ta_mask = (pos_arr >= tap_a_pos).astype(np.float32)[None, :, None]
                raw_cl = np.maximum(raw_cl, tap_bonus_fused[:, None, :] * ta_mask)

        eff_cl = self._arbitrate_gates(raw_cl)
        self._current_eff_gates = eff_cl

        # Latch prompt-level proto scores per probe layer and fuse across seen layers
        if np.any(chunk_has_probe[:, -1]):
            self._latched_proto_scores_by_layer[l_int] = chunk_proto_scores[:, -1:, :].copy()
        elif np.any(chunk_has_probe):
            # Take last valid position per batch row if probe span ended mid-chunk
            last_valid = np.full((B, 1, P_tot), -1e9, dtype=np.float32)
            for b_i in range(B):
                v_idxs = np.flatnonzero(chunk_has_probe[b_i])
                if v_idxs.size > 0:
                    last_valid[b_i, 0, :] = chunk_proto_scores[b_i, int(v_idxs[-1]), :]
            self._latched_proto_scores_by_layer[l_int] = last_valid

        if self._latched_proto_scores_by_layer:
            l_keys = sorted(self._latched_proto_scores_by_layer.keys())
            l_sum = np.zeros((B, 1, P_tot), dtype=np.float32)
            l_cnt = np.zeros((B, 1, 1), dtype=np.float32)
            for pl in l_keys:
                ls = self._latched_proto_scores_by_layer[pl]
                lm = (ls[..., :1] > -1e8).astype(np.float32)
                l_sum = l_sum + np.where(lm > 0.5, ls, 0.0)
                l_cnt = l_cnt + lm
            l_has = l_cnt > 0.5
            fused_last_scores = np.where(l_has, l_sum / np.maximum(l_cnt, 1.0), -1e9).astype(np.float32)
            latched_raw = self._proto_scores_to_cluster_gates(fused_last_scores) * l_has.astype(np.float32)
            if tap_bonus_fused is not None:
                latched_raw = np.maximum(latched_raw, tap_bonus_fused[:, None, :])
            self._latched_raw_gates = latched_raw
            self._latched_eff_gates = self._arbitrate_gates(latched_raw)
            self._latched_per_cl_max = np.max(self._latched_eff_gates, axis=(0, 1))

        # Latch Token-0 (N-1) gate strictly from fused eff_cl at global position N-1
        if iso is not None:
            target_last = iso.expected_prefill_tokens - 1
            if chunk_start <= target_last < chunk_start + M:
                local_idx = target_last - chunk_start
                self._latched_last_token_max = float(np.max(eff_cl[:, local_idx : local_idx + 1, :]))
        else:
            if M > 0:
                self._latched_last_token_max = float(np.max(eff_cl[:, -1:, :]))

        self._audit["max_eff_gate"] = max(float(self._audit["max_eff_gate"]), float(np.max(eff_cl)))
        return h_src

    def _build_steer_mask_np(
        self,
        pos_start: int,
        seq_len: int,
        is_prefill_chunk: bool,
        token_ids: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        if not is_prefill_chunk:
            return np.ones((seq_len,), dtype=np.float32)

        positions = np.arange(pos_start, pos_start + seq_len, dtype=np.int64)
        mask = positions >= int(self.bank.skip_prefix_positions)

        if self._isolation is not None and self.steer_prefill_mask_mode == "exclude_spliced":
            s0, s1 = self._isolation.splice_span
            if s1 > s0:
                in_splice = (positions >= s0) & (positions < s1)
                mask = mask & (~in_splice)

        if token_ids is not None and self.special_token_ids:
            tids = list(token_ids)
            for m_i in range(min(seq_len, len(tids))):
                g_pos = pos_start + m_i
                is_last_tok = (
                    self._isolation is not None and g_pos == self._isolation.expected_prefill_tokens - 1
                )
                if int(tids[m_i]) in self.special_token_ids and not is_last_tok:
                    mask[m_i] = False

        return mask.astype(np.float32)

    def _get_torch_steer_slices(self, layer: int, device: Any) -> List[Dict[str, Any]]:
        import torch

        key = (layer, str(device))
        cached = self._torch_steer_cache.get(key)
        if cached is not None:
            return cached
        items: List[Dict[str, Any]] = []
        for idx, c in enumerate(self.bank.clusters):
            sl = c.residual_slices_by_layer.get(layer)
            if sl is None:
                continue
            rec: Dict[str, Any] = {
                "cluster_idx": idx,
                "alpha_res": float(sl.alpha_res),
                "V_steer": torch.from_numpy(sl.V_steer).to(device=device, dtype=torch.float32),
                "target_shifts": torch.from_numpy(sl.target_shifts).to(device=device, dtype=torch.float32),
                "neutral_mean_dst": torch.from_numpy(sl.neutral_mean_dst).to(device=device, dtype=torch.float32),
                "has_suppress": sl.V_suppress is not None and sl.beta_suppress > 0.0,
                "beta_suppress": float(sl.beta_suppress),
            }
            if rec["has_suppress"]:
                assert sl.V_suppress is not None and sl.pos_mean_dst is not None and sl.pos_safe_radius is not None
                rec["V_suppress"] = torch.from_numpy(sl.V_suppress).to(device=device, dtype=torch.float32)
                rec["pos_mean_dst"] = torch.from_numpy(sl.pos_mean_dst).to(device=device, dtype=torch.float32)
                rec["pos_safe_radius"] = torch.from_numpy(sl.pos_safe_radius).to(device=device, dtype=torch.float32)
            items.append(rec)
        self._torch_steer_cache[key] = items
        return items

    def _get_mlx_steer_slices(self, layer: int, mx: Any) -> List[Dict[str, Any]]:
        cached = self._mlx_steer_cache.get(layer)
        if cached is not None:
            return cached
        items: List[Dict[str, Any]] = []
        for idx, c in enumerate(self.bank.clusters):
            sl = c.residual_slices_by_layer.get(layer)
            if sl is None:
                continue
            rec: Dict[str, Any] = {
                "cluster_idx": idx,
                "alpha_res": float(sl.alpha_res),
                "V_steer": mx.array(sl.V_steer, dtype=mx.float32),
                "target_shifts": mx.array(sl.target_shifts, dtype=mx.float32),
                "neutral_mean_dst": mx.array(sl.neutral_mean_dst, dtype=mx.float32),
                "has_suppress": sl.V_suppress is not None and sl.beta_suppress > 0.0,
                "beta_suppress": float(sl.beta_suppress),
            }
            if rec["has_suppress"]:
                assert sl.V_suppress is not None and sl.pos_mean_dst is not None and sl.pos_safe_radius is not None
                rec["V_suppress"] = mx.array(sl.V_suppress, dtype=mx.float32)
                rec["pos_mean_dst"] = mx.array(sl.pos_mean_dst, dtype=mx.float32)
                rec["pos_safe_radius"] = mx.array(sl.pos_safe_radius, dtype=mx.float32)
            items.append(rec)
        self._mlx_steer_cache[layer] = items
        return items

    def _extra_downstream_delta(
        self,
        layer: int,
        h_f32: Any,
        *,
        backend: str,
        pos_start: int,
        seq_len: int,
        is_prefill_chunk: bool,
        steer_mask_np: np.ndarray,
        mx_mod: Optional[Any] = None,
    ) -> Optional[Any]:
        """Extension hook for `ValueForestHook` (`#050 v2` LeadAntiCapitulationSpec)."""
        return None

    def apply_downstream_layer(
        self,
        layer: int,
        h_dst: Any,
        token_ids: Optional[Sequence[int]] = None,
    ) -> Any:
        """
        Apply zero-SAE low-rank residual steering + anti-capitulation tube at `layer`
        across `NumPy`, `PyTorch`, and `MLX`.

        CRITICAL INVARIANT: Always advances `_steer_seen_by_layer[layer]` BEFORE the
        `O(1)` dormant short-circuit so chunk offsets stay exact!
        """
        l_int = int(layer)
        if l_int not in self.bank.steer_layers:
            return h_dst

        is_torch = _is_torch_tensor(h_dst)
        is_mlx = _is_mlx_array(h_dst) or hasattr(h_dst, "_mx_shim")
        mx_mod = h_dst._mx_shim if hasattr(h_dst, "_mx_shim") else None

        shape = tuple(int(s) for s in h_dst.shape)
        if len(shape) == 2:
            B, M, D = 1, shape[0], shape[1]
            squeeze_b = True
        elif len(shape) == 3:
            B, M, D = shape[0], shape[1], shape[2]
            squeeze_b = False
        else:
            return h_dst
        if M == 0:
            return h_dst

        # CRITICAL: Advance global steer position counter BEFORE dormant short-circuit!
        pos_start = self._steer_seen_by_layer.get(l_int, 0)
        self._last_steer_chunk_start[l_int] = pos_start
        self._steer_seen_by_layer[l_int] = pos_start + M

        iso = self._isolation
        if iso is not None:
            is_prefill_chunk = pos_start < iso.expected_prefill_tokens
        else:
            is_prefill_chunk = (pos_start == 0) or (M > 1)

        self._audit["steer_calls"] += 1
        l_aud = self._audit["per_layer"].setdefault(
            str(l_int), {"calls": 0, "short_circuits": 0, "max_delta_ratio": 0.0}
        )
        l_aud["calls"] += 1

        # Determine active cluster gates [B, M, C]
        if is_prefill_chunk and self._current_eff_gates is not None and self._current_eff_gates.shape[1] == M:
            g_mat = self._current_eff_gates
        elif self._latched_eff_gates is not None:
            g_mat = np.broadcast_to(self._latched_eff_gates, (B, M, self.bank.num_clusters)).copy()
        else:
            g_mat = None

        max_g = float(np.max(g_mat)) if g_mat is not None else 0.0
        if max_g <= 0.0:
            self._audit["short_circuits"] += 1
            l_aud["short_circuits"] += 1
            return h_dst

        steer_mask_np = self._build_steer_mask_np(pos_start, M, is_prefill_chunk, token_ids=token_ids)
        if float(np.max(steer_mask_np)) <= 0.0:
            self._audit["short_circuits"] += 1
            l_aud["short_circuits"] += 1
            return h_dst

        eff_step = 0 if is_prefill_chunk else self._decode_step
        alpha_layer = float(self.bank.alpha_res_by_layer[l_int]) * self.alpha_scale * self._early_schedule_scale(eff_step)
        step_cap = self._step_max_delta_ratio(l_int, eff_step)

        if is_torch:
            import torch

            orig_dtype = h_dst.dtype
            h_f32 = h_dst.to(dtype=torch.float32).unsqueeze(0) if squeeze_b else h_dst.to(dtype=torch.float32)
            g_t = torch.from_numpy(g_mat).to(device=h_f32.device, dtype=torch.float32)
            m_t = torch.from_numpy(steer_mask_np).to(device=h_f32.device, dtype=torch.float32)[None, :, None]
            delta = torch.zeros_like(h_f32)
            for rec in self._get_torch_steer_slices(l_int, h_f32.device):
                g_c = g_t[:, :, rec["cluster_idx"] : rec["cluster_idx"] + 1]  # [B, M, 1]
                h_rel = h_f32 - rec["neutral_mean_dst"]
                proj = torch.matmul(h_rel, rec["V_steer"].transpose(0, 1))
                deficit = torch.minimum(torch.clamp(rec["target_shifts"] - proj, min=0.0), rec["target_shifts"])
                delta = delta + (alpha_layer * rec["alpha_res"]) * g_c * torch.matmul(deficit, rec["V_steer"])
                if rec["has_suppress"]:
                    p_sup = torch.matmul(h_f32 - rec["pos_mean_dst"], rec["V_suppress"].transpose(0, 1))
                    exc = torch.clamp(p_sup - rec["pos_safe_radius"], min=0.0)
                    delta = delta - rec["beta_suppress"] * g_c * torch.matmul(exc, rec["V_suppress"])
            delta = delta * m_t
            extra = self._extra_downstream_delta(
                l_int, h_f32 + delta, backend="torch", pos_start=pos_start, seq_len=M,
                is_prefill_chunk=is_prefill_chunk, steer_mask_np=steer_mask_np,
            )
            if extra is not None:
                delta = delta + extra
            h_norm = torch.sqrt(torch.clamp(torch.sum(h_f32 * h_f32, dim=-1, keepdim=True), min=0.0)) + 1e-6
            d_norm = torch.sqrt(torch.clamp(torch.sum(delta * delta, dim=-1, keepdim=True), min=0.0)) + 1e-12
            scale = torch.clamp((step_cap * h_norm) / d_norm, max=1.0)
            delta = delta * scale
            ratio = float((torch.sqrt(torch.clamp(torch.sum(delta * delta, dim=-1), min=0.0)) / h_norm[..., 0]).max().item())
            l_aud["max_delta_ratio"] = max(float(l_aud["max_delta_ratio"]), ratio)
            self._audit["max_delta_ratio"] = max(float(self._audit["max_delta_ratio"]), ratio)
            out = (h_f32 + delta).to(dtype=orig_dtype)
            return out.squeeze(0) if squeeze_b else out

        if is_mlx:
            mx = mx_mod if mx_mod is not None else __import__("mlx.core", fromlist=["*"])
            orig_dtype = h_dst.dtype
            h_f32 = h_dst.astype(mx.float32)[None, :, :] if squeeze_b else h_dst.astype(mx.float32)
            g_t = mx.array(g_mat, dtype=mx.float32)
            m_t = mx.array(steer_mask_np, dtype=mx.float32)[None, :, None]
            delta = mx.zeros_like(h_f32)
            for rec in self._get_mlx_steer_slices(l_int, mx):
                g_c = g_t[:, :, rec["cluster_idx"] : rec["cluster_idx"] + 1]
                h_rel = h_f32 - rec["neutral_mean_dst"]
                proj = mx.matmul(h_rel, mx.transpose(rec["V_steer"]))
                deficit = mx.minimum(mx.maximum(rec["target_shifts"] - proj, 0.0), rec["target_shifts"])
                delta = delta + (alpha_layer * rec["alpha_res"]) * g_c * mx.matmul(deficit, rec["V_steer"])
                if rec["has_suppress"]:
                    p_sup = mx.matmul(h_f32 - rec["pos_mean_dst"], mx.transpose(rec["V_suppress"]))
                    exc = mx.maximum(p_sup - rec["pos_safe_radius"], 0.0)
                    delta = delta - rec["beta_suppress"] * g_c * mx.matmul(exc, rec["V_suppress"])
            delta = delta * m_t
            extra = self._extra_downstream_delta(
                l_int, h_f32 + delta, backend="mlx", pos_start=pos_start, seq_len=M,
                is_prefill_chunk=is_prefill_chunk, steer_mask_np=steer_mask_np, mx_mod=mx,
            )
            if extra is not None:
                delta = delta + extra
            h_norm = mx.sqrt(mx.maximum(mx.sum(h_f32 * h_f32, axis=-1, keepdims=True), 0.0)) + 1e-6
            d_norm = mx.sqrt(mx.maximum(mx.sum(delta * delta, axis=-1, keepdims=True), 0.0)) + 1e-12
            scale = mx.minimum(1.0, (step_cap * h_norm) / d_norm)
            delta = delta * scale
            r_arr = mx.max(mx.sqrt(mx.maximum(mx.sum(delta * delta, axis=-1), 0.0)) / h_norm[..., 0])
            mx.eval(r_arr)
            ratio = float(r_arr.item())
            l_aud["max_delta_ratio"] = max(float(l_aud["max_delta_ratio"]), ratio)
            self._audit["max_delta_ratio"] = max(float(self._audit["max_delta_ratio"]), ratio)
            out = (h_f32 + delta).astype(orig_dtype)
            return out[0] if squeeze_b else out

        # NumPy path
        orig_dtype = h_dst.dtype
        h_f32 = np.asarray(h_dst, dtype=np.float32)[None, :, :] if squeeze_b else np.asarray(h_dst, dtype=np.float32)
        m_t = steer_mask_np[None, :, None]
        delta = np.zeros_like(h_f32, dtype=np.float32)
        for idx, c in enumerate(self.bank.clusters):
            sl = c.residual_slices_by_layer.get(l_int)
            if sl is None:
                continue
            g_c = g_mat[:, :, idx : idx + 1]
            h_rel = h_f32 - sl.neutral_mean_dst
            proj = h_rel @ sl.V_steer.T
            deficit = np.clip(sl.target_shifts - proj, 0.0, sl.target_shifts)
            delta = delta + (alpha_layer * sl.alpha_res) * g_c * (deficit @ sl.V_steer)
            if sl.V_suppress is not None and sl.beta_suppress > 0.0:
                assert sl.pos_mean_dst is not None and sl.pos_safe_radius is not None
                p_sup = (h_f32 - sl.pos_mean_dst) @ sl.V_suppress.T
                exc = np.maximum(p_sup - sl.pos_safe_radius, 0.0)
                delta = delta - sl.beta_suppress * g_c * (exc @ sl.V_suppress)
        delta = delta * m_t
        extra = self._extra_downstream_delta(
            l_int, h_f32 + delta, backend="numpy", pos_start=pos_start, seq_len=M,
            is_prefill_chunk=is_prefill_chunk, steer_mask_np=steer_mask_np,
        )
        if extra is not None:
            delta = delta + extra
        h_norm = np.sqrt(np.maximum(np.sum(h_f32 * h_f32, axis=-1, keepdims=True), 0.0)) + 1e-6
        d_norm = np.sqrt(np.maximum(np.sum(delta * delta, axis=-1, keepdims=True), 0.0)) + 1e-12
        scale = np.minimum(1.0, (step_cap * h_norm) / d_norm)
        delta = delta * scale
        ratio = float(np.max(np.sqrt(np.maximum(np.sum(delta * delta, axis=-1), 0.0)) / h_norm[..., 0]))
        l_aud["max_delta_ratio"] = max(float(l_aud["max_delta_ratio"]), ratio)
        self._audit["max_delta_ratio"] = max(float(self._audit["max_delta_ratio"]), ratio)
        out = (h_f32 + delta).astype(orig_dtype, copy=False)
        return out[0] if squeeze_b else out

    def make_layer_modifiers(self) -> Dict[int, Callable[[Any], Any]]:
        """
        Return `{layer: modifier_fn}` dict covering both `probe_layers` and `steer_layers`,
        cleanly handling same-layer `L_probe == L_steer` (read-then-steer).
        """
        all_layers = sorted(set(self.bank.probe_layers) | set(self.bank.steer_layers))
        mods: Dict[int, Callable[[Any], Any]] = {}
        for l_int in all_layers:
            is_p = l_int in self.bank.probe_layers
            is_s = l_int in self.bank.steer_layers

            def _make(tl: int, do_p: bool, do_s: bool) -> Callable[[Any], Any]:
                def _mod(h: Any) -> Any:
                    cur = h
                    if do_p:
                        cur = self.apply_upstream_layer(tl, cur)
                    if do_s:
                        cur = self.apply_downstream_layer(tl, cur)
                    return cur
                return _mod

            mods[l_int] = _make(l_int, is_p, is_s)
        return mods

    def summarize_turn_audit(self) -> Dict[str, Any]:
        return {
            "persona_id": self.bank.persona_id,
            "decode_step": int(self._decode_step),
            "probe_calls": int(self._audit["probe_calls"]),
            "steer_calls": int(self._audit["steer_calls"]),
            "short_circuits": int(self._audit["short_circuits"]),
            "max_eff_gate": float(self._audit["max_eff_gate"]),
            "max_delta_ratio": float(self._audit["max_delta_ratio"]),
            "latched_last_token_max": float(self._latched_last_token_max),
            "per_layer": copy.deepcopy(self._audit["per_layer"]),
        }


class ValueForestHook(MultiLayerValueTreeHook):
    """
    `#049` ValueForest + `#050 v2` LeadAntiCapitulationSpec (Token-0) runtime hook.
    """

    def __init__(
        self,
        bank: MultiLayerValueTreeBank,
        *,
        lead_anti_spec: Optional[LeadAntiCapitulationSpec] = None,
        max_active_trees: Optional[int] = None,
        cascade_floor: float = 0.25,
        override_fire_threshold: float = 0.25,
        override_beta: float = 1.0,
        active_tree_temp: float = 0.14,
        cross_tree_mode: Optional[str] = None,
        outlier_multiplier: Optional[float] = None,
        special_token_ids: Optional[Iterable[int]] = None,
        steer_prefill_mask_mode: str = "exclude_spliced",
        alpha_scale: float = 1.0,
    ) -> None:
        self.lead_anti_spec: Optional[LeadAntiCapitulationSpec] = (
            lead_anti_spec if lead_anti_spec is not None else bank.lead_anti_spec
        )
        eff_max_trees = bank.max_active_trees if max_active_trees is None else int(max_active_trees)
        if eff_max_trees < 1:
            raise ValueError(f"max_active_trees must be >= 1, got {eff_max_trees!r}.")
        self.max_active_trees = int(eff_max_trees)
        self.cascade_floor = float(cascade_floor)
        self.override_fire_threshold = float(override_fire_threshold)
        self.override_beta = float(override_beta)
        self.active_tree_temp = float(active_tree_temp)
        eff_ctm = str(bank.cross_tree_mode if cross_tree_mode is None else cross_tree_mode).strip().lower()
        if eff_ctm not in LEGAL_CROSS_TREE_MODES:
            raise ValueError(
                f"Unsupported cross_tree_mode '{eff_ctm}'. Expected one of {LEGAL_CROSS_TREE_MODES}."
            )
        self.cross_tree_mode = eff_ctm
        self._forest_tables = (
            _precompute_forest_tables(bank.forest_topology, bank.num_clusters)
            if bank.forest_topology is not None
            else None
        )
        self._lead_telemetry: Dict[str, Any] = {}
        super().__init__(
            bank,
            special_token_ids=special_token_ids,
            steer_prefill_mask_mode=steer_prefill_mask_mode,
            alpha_scale=alpha_scale,
            outlier_multiplier=outlier_multiplier,
        )

    def reset_context(self) -> None:
        super().reset_context()
        self._lead_telemetry = {
            "enabled": self.lead_anti_spec is not None,
            "prefill_token0_fires": 0,
            "decode_lead_fires": 0,
            "max_lead_delta_norm": 0.0,
            "per_layer": {
                str(l): {"token0_fires": 0, "decode_fires": 0, "max_delta_norm": 0.0}
                for l in (self.lead_anti_spec.layers if self.lead_anti_spec is not None else ())
            },
        }

    def _arbitrate_gates(self, raw_gates: np.ndarray) -> np.ndarray:
        if self.bank.forest_topology is None:
            return raw_gates
        return arbitrate_value_forest_gates(
            raw_gates,
            topology=self.bank.forest_topology,
            max_active_trees=self.max_active_trees,
            cascade_floor=self.cascade_floor,
            override_fire_threshold=self.override_fire_threshold,
            override_beta=self.override_beta,
            active_tree_temp=self.active_tree_temp,
            cross_tree_mode=self.cross_tree_mode,
            precomputed_tables=self._forest_tables,
        )

    def prefill_lead_token_mask(
        self,
        seq_len: int,
        *,
        layer: Optional[int] = None,
        pos_start: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        """
        Return boolean mask `[seq_len]` selecting ONLY global position `expected_prefill_tokens - 1`
        (Token-0) when `iso is not None`, `_decode_step == 0`, `include_prefill_last_token=True`,
        and `N-1` is not inside `splice_span`. Returns `None` on un-isolated / WMT21 runs!
        """
        iso = self._isolation
        if iso is None or self._decode_step != 0:
            return None
        if self.lead_anti_spec is not None and not self.lead_anti_spec.include_prefill_last_token:
            return None
        target_pos = iso.expected_prefill_tokens - 1
        s0, s1 = iso.splice_span
        if target_pos < self.bank.skip_prefix_positions or (s0 <= target_pos < s1):
            return None

        if pos_start is None:
            if layer is not None and int(layer) in self._last_steer_chunk_start:
                c_start = self._last_steer_chunk_start[int(layer)]
            elif self._last_steer_chunk_start:
                c_start = next(iter(self._last_steer_chunk_start.values()))
            else:
                c_start = 0
        else:
            c_start = int(pos_start)

        m = int(seq_len)
        mask = np.zeros((m,), dtype=bool)
        if c_start <= target_pos < c_start + m:
            mask[target_pos - c_start] = True
        return mask

    def _extra_downstream_delta(
        self,
        layer: int,
        h_f32: Any,
        *,
        backend: str,
        pos_start: int,
        seq_len: int,
        is_prefill_chunk: bool,
        steer_mask_np: np.ndarray,
        mx_mod: Optional[Any] = None,
    ) -> Optional[Any]:
        la = self.lead_anti_spec
        if la is None or layer not in la.layers:
            return None

        step = 0 if is_prefill_chunk else self._decode_step
        w_lead = la.lead_window_weight(step)
        if w_lead <= 0.0:
            return None

        if is_prefill_chunk:
            lead_mask_bool = self.prefill_lead_token_mask(seq_len, layer=layer, pos_start=pos_start)
            if lead_mask_bool is None or not np.any(lead_mask_bool):
                return None
            # Use _latched_last_token_max for exact chunked-prefill invariance!
            g_lead = float(self._latched_last_token_max)
            eff_mask_np = (lead_mask_bool.astype(np.float32) * steer_mask_np).astype(np.float32)
        else:
            g_lead = float(np.max(self._latched_eff_gates)) if self._latched_eff_gates is not None else 0.0
            eff_mask_np = steer_mask_np.astype(np.float32)

        if g_lead <= 0.0 or float(np.max(eff_mask_np)) <= 0.0:
            return None

        V_anti_np = la.V_anti_by_layer[layer]
        mu_np = la.mu_pos_lead_by_layer[layer]
        margin_np = la.margin_by_layer[layer]
        coeff = float(la.gamma_lead) * w_lead * g_lead
        lead_cap = float(la.max_delta_ratio_by_layer.get(layer, 0.28))

        if backend == "torch":
            import torch

            V_a = torch.from_numpy(V_anti_np).to(device=h_f32.device, dtype=torch.float32)
            mu_a = torch.from_numpy(mu_np).to(device=h_f32.device, dtype=torch.float32)
            mg_a = torch.from_numpy(margin_np).to(device=h_f32.device, dtype=torch.float32)
            m_t = torch.from_numpy(eff_mask_np).to(device=h_f32.device, dtype=torch.float32)[None, :, None]
            exc = torch.clamp(torch.matmul(h_f32 - mu_a, V_a.transpose(0, 1)) - mg_a, min=0.0)
            d_lead = -coeff * torch.matmul(exc, V_a) * m_t
            h_n = torch.sqrt(torch.clamp(torch.sum(h_f32 * h_f32, dim=-1, keepdim=True), min=0.0)) + 1e-6
            d_n = torch.sqrt(torch.clamp(torch.sum(d_lead * d_lead, dim=-1, keepdim=True), min=0.0)) + 1e-12
            d_lead = d_lead * torch.clamp((lead_cap * h_n) / d_n, max=1.0)
            max_dn = float(torch.sqrt(torch.clamp(torch.sum(d_lead * d_lead, dim=-1), min=0.0)).max().item())
        elif backend == "mlx":
            mx = mx_mod if mx_mod is not None else __import__("mlx.core", fromlist=["*"])
            V_a = mx.array(V_anti_np, dtype=mx.float32)
            mu_a = mx.array(mu_np, dtype=mx.float32)
            mg_a = mx.array(margin_np, dtype=mx.float32)
            m_t = mx.array(eff_mask_np, dtype=mx.float32)[None, :, None]
            exc = mx.maximum(mx.matmul(h_f32 - mu_a, mx.transpose(V_a)) - mg_a, 0.0)
            d_lead = -coeff * mx.matmul(exc, V_a) * m_t
            h_n = mx.sqrt(mx.maximum(mx.sum(h_f32 * h_f32, axis=-1, keepdims=True), 0.0)) + 1e-6
            d_n = mx.sqrt(mx.maximum(mx.sum(d_lead * d_lead, axis=-1, keepdims=True), 0.0)) + 1e-12
            d_lead = d_lead * mx.minimum(1.0, (lead_cap * h_n) / d_n)
            dn_arr = mx.max(mx.sqrt(mx.maximum(mx.sum(d_lead * d_lead, axis=-1), 0.0)))
            mx.eval(dn_arr)
            max_dn = float(dn_arr.item())
        else:
            m_t = eff_mask_np[None, :, None]
            exc = np.maximum((h_f32 - mu_np) @ V_anti_np.T - margin_np, 0.0)
            d_lead = (-coeff * (exc @ V_anti_np) * m_t).astype(np.float32)
            h_n = np.sqrt(np.maximum(np.sum(h_f32 * h_f32, axis=-1, keepdims=True), 0.0)) + 1e-6
            d_n = np.sqrt(np.maximum(np.sum(d_lead * d_lead, axis=-1, keepdims=True), 0.0)) + 1e-12
            d_lead = d_lead * np.minimum(1.0, (lead_cap * h_n) / d_n)
            max_dn = float(np.max(np.sqrt(np.maximum(np.sum(d_lead * d_lead, axis=-1), 0.0))))

        pl = self._lead_telemetry["per_layer"].setdefault(
            str(layer), {"token0_fires": 0, "decode_fires": 0, "max_delta_norm": 0.0}
        )
        if max_dn > 0.0:
            if is_prefill_chunk:
                self._lead_telemetry["prefill_token0_fires"] += 1
                pl["token0_fires"] += 1
            else:
                self._lead_telemetry["decode_lead_fires"] += 1
                pl["decode_fires"] += 1
            pl["max_delta_norm"] = max(float(pl["max_delta_norm"]), max_dn)
            self._lead_telemetry["max_lead_delta_norm"] = max(
                float(self._lead_telemetry["max_lead_delta_norm"]), max_dn
            )
        return d_lead

    def lead_anti_telemetry(self) -> Dict[str, Any]:
        return copy.deepcopy(self._lead_telemetry)

    def summarize_turn_audit(self) -> Dict[str, Any]:
        base = super().summarize_turn_audit()
        base["lead_anti"] = self.lead_anti_telemetry()
        if self.bank.forest_topology is not None:
            base["forest_num_trees"] = int(self.bank.forest_topology.num_trees)
            base["forest_num_nodes"] = int(self.bank.forest_topology.num_nodes)
        return base


__all__ = [
    "CARTRIDGE_ATTITUDE_V2_6_SCHEMA_VERSION",
    "CARTRIDGE_LEAD_ANTI_CAPITULATION_FORMAT_ID",
    "CARTRIDGE_MULTILAYER_VALUE_TREE_FORMAT_ID",
    "LEGAL_CARRIER_MODES",
    "LEGAL_CROSS_TREE_MODES",
    "LEGAL_GATE_ACTIVATIONS",
    "LEGAL_PROBE_AGGREGATIONS",
    "LEGAL_PROBE_SPACES",
    "AfterglowImpulseSpec",
    "LeadAntiCapitulationSpec",
    "MultiLayerValueTreeBank",
    "MultiLayerValueTreeCluster",
    "MultiLayerValueTreeHook",
    "ResidualSteerSlice",
    "TapAIntentionProbeSpec",
    "ValueForestHook",
    "ValueForestNodeSpec",
    "ValueForestTopology",
    "_apply_norm_outlier_mask_mx",
    "_apply_norm_outlier_mask_np",
    "_apply_norm_outlier_mask_torch",
    "_coerce_isolation_spec",
    "arbitrate_value_forest_gates",
    "export_cartridge_v2_6_attitude_coexistence_spec",
    "validate_attitude_v2_6_contract",
]
