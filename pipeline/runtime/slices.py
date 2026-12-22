"""
Runtime SAE Slices, Validation Helpers, and Conditional Synaptic Bridge Tensors (`pipeline/runtime/slices.py`).

Extracted from `pipeline/backends/base.py`:
  - `validate_clamp_mode` & v2.1 clamp/bridge constants (`LEGAL_V2_1_CLAMP_MODES`,
    `FORBIDDEN_SOFTPLUS_MODES`, `SAE_SECTION_TYPES`, `LEGAL_BRIDGE_STATE_MODES`,
    `LEGAL_BRIDGE_BANK_TYPES`, `FORBIDDEN_BRIDGE_MODES`).
  - `LayerActivationItem` & `LayerSaeSlice` (per-layer bidirectional zero-softplus SAE slices).
  - `SynapticBridgeItem`, `load_synaptic_bridge_safetensors`, `save_synaptic_bridge_safetensors`
    (pure conjunctive dual-factor `A ⊗ B -> C` conditional dormant synaptic bridges).
"""

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, NamedTuple, Optional, Tuple

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file as load_safetensors_numpy
from safetensors.numpy import save_file as save_safetensors_numpy

LEGAL_V2_1_CLAMP_MODES: Tuple[str, ...] = ("group_b_threshold_band", "group_a_active_only")
FORBIDDEN_SOFTPLUS_MODES = frozenset(
    {"softplus", "softplus_floor", "deprecated_softplus", "baseline_deprecated_softplus"}
)
SAE_SECTION_TYPES = frozenset(
    {"sae_slice", "sae_soft_clamp", "sae_bidirectional", "sae_sensitized"}
)

LEGAL_BRIDGE_STATE_MODES: Tuple[str, ...] = ("per_turn_stateless",)
LEGAL_BRIDGE_BANK_TYPES: Tuple[str, ...] = ("synaptic_bridge_bank",)
FORBIDDEN_BRIDGE_MODES = frozenset(
    {
        "single_factor",
        "unary",
        "a_to_c",
        "additive",
        "additive_or",
        "additive_ablation",
        "unconditional",
        "unconditional_ablation",
    }
)


def validate_clamp_mode(clamp_mode: str, allow_legacy_v2_0: bool = False) -> str:
    """
    Validate SAE clamp_mode and strictly forbid deprecated `softplus` / `softplus_floor`
    on Cartridge v2.1 (`Style` v2.1, `Cognition`, `Concept`, `Logic`).
    """
    mode = (clamp_mode or "").strip().lower()
    if mode in FORBIDDEN_SOFTPLUS_MODES:
        raise ValueError(
            f"Forbidden deprecated softplus clamp_mode '{clamp_mode}'! "
            f"Cartridge v2.1 strictly requires one of {LEGAL_V2_1_CLAMP_MODES}."
        )
    if mode in LEGAL_V2_1_CLAMP_MODES:
        return mode
    if allow_legacy_v2_0 and mode == "legacy_v2_0_softplus":
        return mode
    raise ValueError(
        f"Unsupported clamp_mode '{clamp_mode}'. Expected one of {LEGAL_V2_1_CLAMP_MODES}."
    )


def _parse_layer_float_map(raw: Any) -> Dict[int, float]:
    if not isinstance(raw, dict):
        return {}
    out: Dict[int, float] = {}
    for k, v in raw.items():
        if v is not None:
            out[int(k)] = float(v)
    return out


class LayerActivationItem(NamedTuple):
    """Per-text sequence activation record returned by `extract_layer_activations(..., pooling='none')`."""

    hidden_states: np.ndarray  # shape [L_valid, d_model], float32
    token_ids: list[int]       # length L_valid


@dataclass
class LayerSaeSlice:
    """Per-layer v2.1 bidirectional SAE slice with threshold-band width, sensitization & gain/norm envelope."""

    layer: int
    role: str = "style"  # "style" | "thought" | "cognition" | "logic" | "concept" | "mood"
    clamp_mode: str = "group_b_threshold_band"
    apply_b_dec_to_input: bool = False

    # Positive boost sub-dictionary
    W_enc_pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    W_dec_pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    b_enc_pos: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    theta_pos: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    band_width_pos: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    target_levels_pos: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    pos_indices: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int32))
    sensitivity_G_pos: Optional[np.ndarray] = None
    q85_neutral_pos: Optional[np.ndarray] = None

    # Negative suppression sub-dictionary
    W_enc_neg: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    W_dec_neg: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    b_enc_neg: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    theta_neg: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    band_width_neg: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    neg_indices: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int32))

    # Envelope parameters
    alpha_pos: float = 1.0
    alpha_neg: float = 1.0
    max_delta_ratio: Optional[float] = None
    skip_prefix_positions: int = 2

    @classmethod
    def from_slice_tensors(
        cls,
        tensors: Dict[str, np.ndarray],
        layer: int,
        role: str = "style",
        clamp_mode: str = "group_b_threshold_band",
        apply_b_dec_to_input: bool = False,
        alpha_pos: float = 1.0,
        alpha_neg: float = 1.0,
        max_delta_ratio: Optional[float] = None,
        skip_prefix_positions: int = 2,
    ) -> "LayerSaeSlice":
        """
        Construct `LayerSaeSlice` from either:
          - Invoker single-polarity tensors (`W_enc_slice`, `W_dec_slice`, `b_enc_slice`,
            `theta_slice`, `band_width_slice`, `target_levels`, `feature_indices`)
          - Bidirectional tensors (`W_enc_pos` / `W_enc_neg`, etc.)
        """
        valid_mode = validate_clamp_mode(clamp_mode, allow_legacy_v2_0=False)
        role_norm = (role or "style").strip().lower()

        sens_raw = (
            tensors["sensitivity_G_pos"]
            if "sensitivity_G_pos" in tensors
            else tensors.get("sensitivity_G")
        )
        sensitivity_G_pos = (
            np.ascontiguousarray(sens_raw, dtype=np.float32).reshape(-1)
            if sens_raw is not None
            else None
        )
        q85_raw = (
            tensors["q85_neutral_pos"]
            if "q85_neutral_pos" in tensors
            else tensors.get("q85_neutral")
        )
        q85_neutral_pos = (
            np.ascontiguousarray(q85_raw, dtype=np.float32).reshape(-1)
            if q85_raw is not None
            else None
        )

        is_bidir = any(
            k in tensors for k in ("W_enc_pos", "W_enc_neg", "pos_indices", "neg_indices")
        )

        if is_bidir:
            d_model = 0
            for key_2d, is_enc in (
                ("W_enc_pos", True),
                ("W_enc_neg", True),
                ("W_dec_pos", False),
                ("W_dec_neg", False),
            ):
                if key_2d in tensors and tensors[key_2d].ndim == 2 and tensors[key_2d].size > 0:
                    d_model = int(tensors[key_2d].shape[1] if is_enc else tensors[key_2d].shape[0])
                    break
            if d_model == 0:
                for key_2d, is_enc in (
                    ("W_enc_pos", True),
                    ("W_enc_neg", True),
                    ("W_dec_pos", False),
                    ("W_dec_neg", False),
                ):
                    if key_2d in tensors and tensors[key_2d].ndim == 2:
                        cand_d = int(
                            tensors[key_2d].shape[1] if is_enc else tensors[key_2d].shape[0]
                        )
                        if cand_d > 0:
                            d_model = cand_d
                            break

            if "W_enc_pos" in tensors and tensors["W_enc_pos"].shape[0] > 0:
                W_enc_pos = np.ascontiguousarray(tensors["W_enc_pos"], dtype=np.float32)
                m_pos = int(W_enc_pos.shape[0])
                W_dec_pos = np.ascontiguousarray(tensors["W_dec_pos"], dtype=np.float32)
                b_enc_pos = np.ascontiguousarray(
                    tensors.get("b_enc_pos", np.zeros((m_pos,), dtype=np.float32)),
                    dtype=np.float32,
                ).reshape(m_pos)
                theta_pos = np.ascontiguousarray(
                    tensors.get("theta_pos", np.zeros((m_pos,), dtype=np.float32)),
                    dtype=np.float32,
                ).reshape(m_pos)
                bw_pos_raw = tensors.get("band_width_pos")
                band_width_pos = (
                    np.ascontiguousarray(bw_pos_raw, dtype=np.float32).reshape(m_pos)
                    if bw_pos_raw is not None
                    else np.full((m_pos,), 0.05, dtype=np.float32)
                )
                target_levels_pos = np.ascontiguousarray(
                    tensors.get("target_levels_pos", np.ones((m_pos,), dtype=np.float32)),
                    dtype=np.float32,
                ).reshape(m_pos)
                pos_idx_raw = tensors.get("pos_indices")
                pos_indices = (
                    np.ascontiguousarray(pos_idx_raw, dtype=np.int32).reshape(m_pos)
                    if pos_idx_raw is not None
                    else np.arange(m_pos, dtype=np.int32)
                )
            else:
                W_enc_pos = np.zeros((0, d_model), dtype=np.float32)
                W_dec_pos = np.zeros((d_model, 0), dtype=np.float32)
                b_enc_pos = np.zeros((0,), dtype=np.float32)
                theta_pos = np.zeros((0,), dtype=np.float32)
                band_width_pos = np.zeros((0,), dtype=np.float32)
                target_levels_pos = np.zeros((0,), dtype=np.float32)
                pos_indices = np.zeros((0,), dtype=np.int32)

            if "W_enc_neg" in tensors and tensors["W_enc_neg"].shape[0] > 0:
                W_enc_neg = np.ascontiguousarray(tensors["W_enc_neg"], dtype=np.float32)
                m_neg = int(W_enc_neg.shape[0])
                W_dec_neg = np.ascontiguousarray(tensors["W_dec_neg"], dtype=np.float32)
                b_enc_neg = np.ascontiguousarray(
                    tensors.get("b_enc_neg", np.zeros((m_neg,), dtype=np.float32)),
                    dtype=np.float32,
                ).reshape(m_neg)
                theta_neg = np.ascontiguousarray(
                    tensors.get("theta_neg", np.zeros((m_neg,), dtype=np.float32)),
                    dtype=np.float32,
                ).reshape(m_neg)
                bw_neg_raw = tensors.get("band_width_neg")
                band_width_neg = (
                    np.ascontiguousarray(bw_neg_raw, dtype=np.float32).reshape(m_neg)
                    if bw_neg_raw is not None
                    else np.full((m_neg,), 0.05, dtype=np.float32)
                )
                neg_idx_raw = tensors.get("neg_indices")
                neg_indices = (
                    np.ascontiguousarray(neg_idx_raw, dtype=np.int32).reshape(m_neg)
                    if neg_idx_raw is not None
                    else np.arange(m_neg, dtype=np.int32)
                )
            else:
                W_enc_neg = np.zeros((0, d_model), dtype=np.float32)
                W_dec_neg = np.zeros((d_model, 0), dtype=np.float32)
                b_enc_neg = np.zeros((0,), dtype=np.float32)
                theta_neg = np.zeros((0,), dtype=np.float32)
                band_width_neg = np.zeros((0,), dtype=np.float32)
                neg_indices = np.zeros((0,), dtype=np.int32)
        else:
            if "W_enc_slice" not in tensors or "W_dec_slice" not in tensors:
                raise KeyError(
                    "Single-polarity slice tensors must include 'W_enc_slice' and 'W_dec_slice'."
                )
            W_enc_pos = np.ascontiguousarray(tensors["W_enc_slice"], dtype=np.float32)
            W_dec_pos = np.ascontiguousarray(tensors["W_dec_slice"], dtype=np.float32)
            m_pos, d_model = int(W_enc_pos.shape[0]), int(W_enc_pos.shape[1])
            b_enc_pos = np.ascontiguousarray(
                tensors.get("b_enc_slice", np.zeros((m_pos,), dtype=np.float32)),
                dtype=np.float32,
            ).reshape(m_pos)
            theta_pos = np.ascontiguousarray(
                tensors.get("theta_slice", np.zeros((m_pos,), dtype=np.float32)),
                dtype=np.float32,
            ).reshape(m_pos)
            bw_raw = tensors.get("band_width_slice")
            band_width_pos = (
                np.ascontiguousarray(bw_raw, dtype=np.float32).reshape(m_pos)
                if bw_raw is not None
                else np.full((m_pos,), 0.05, dtype=np.float32)
            )
            target_levels_pos = np.ascontiguousarray(
                tensors.get("target_levels", np.ones((m_pos,), dtype=np.float32)),
                dtype=np.float32,
            ).reshape(m_pos)
            idx_raw = tensors.get("feature_indices")
            pos_indices = (
                np.ascontiguousarray(idx_raw, dtype=np.int32).reshape(m_pos)
                if idx_raw is not None
                else np.arange(m_pos, dtype=np.int32)
            )

            W_enc_neg = np.zeros((0, d_model), dtype=np.float32)
            W_dec_neg = np.zeros((d_model, 0), dtype=np.float32)
            b_enc_neg = np.zeros((0,), dtype=np.float32)
            theta_neg = np.zeros((0,), dtype=np.float32)
            band_width_neg = np.zeros((0,), dtype=np.float32)
            neg_indices = np.zeros((0,), dtype=np.int32)

        return cls(
            layer=int(layer),
            role=role_norm,
            clamp_mode=valid_mode,
            apply_b_dec_to_input=bool(apply_b_dec_to_input),
            W_enc_pos=W_enc_pos,
            W_dec_pos=W_dec_pos,
            b_enc_pos=b_enc_pos,
            theta_pos=theta_pos,
            band_width_pos=band_width_pos,
            target_levels_pos=target_levels_pos,
            pos_indices=pos_indices,
            sensitivity_G_pos=sensitivity_G_pos,
            q85_neutral_pos=q85_neutral_pos,
            W_enc_neg=W_enc_neg,
            W_dec_neg=W_dec_neg,
            b_enc_neg=b_enc_neg,
            theta_neg=theta_neg,
            band_width_neg=band_width_neg,
            neg_indices=neg_indices,
            alpha_pos=float(alpha_pos),
            alpha_neg=float(alpha_neg),
            max_delta_ratio=float(max_delta_ratio) if max_delta_ratio is not None else None,
            skip_prefix_positions=int(skip_prefix_positions),
        )


def _check_finite_array(arr: np.ndarray, name: str, owner: str = "SynapticBridgeItem") -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values detected in {owner}.{name}.")


def _validate_forbidden_bridge_mode(cfg: Optional[Dict[str, Any]], context: str) -> None:
    if not isinstance(cfg, dict):
        return
    if cfg.get("single_factor") is True:
        raise ValueError(
            f"Forbidden single-factor bridge flag in {context}: "
            "Cartridge v2.2 bridges strictly require conjunctive dual-factor A ⊗ B -> C."
        )
    for key in ("mode", "bridge_mode", "factor_mode", "ablation_mode", "type"):
        val = cfg.get(key)
        if isinstance(val, str):
            norm = val.strip().lower()
            if norm in FORBIDDEN_BRIDGE_MODES:
                raise ValueError(
                    f"Forbidden bridge {key}='{val}' in {context}! "
                    "Only conjunctive dual-factor A ⊗ B -> C bridges are permitted."
                )


@dataclass
class SynapticBridgeItem:
    """
    Cartridge v2.2 Slot 5 Pure Conjunctive Dual-Factor Conditional Dormant Synaptic Bridge (`A ⊗ B -> C`).

    Observes raw upstream activations at `src_layer` via disjoint factor probes `A` and `B`,
    computes causal outer-product conjunction `phi_t = a_t ⊗ b_t` and gated sensitization
    `s_bridge = tanh(u_t / (c_target + 1e-6)) * I[s_raw > deadzone]`, and conditionally writes
    sensitized threshold-band steering to `dst_layer` with O(1) short-circuiting when dormant.
    """

    bridge_id: str
    src_layer: int
    dst_layer: int
    file_path: str = ""
    rule_name: str = "custom"
    enabled: bool = True
    clamp_mode: str = "group_b_threshold_band"
    apply_b_dec_to_input_A: bool = False
    apply_b_dec_to_input_B: bool = False
    apply_b_dec_to_input_C: bool = False
    d_content_guard: Optional[int] = None
    gate_deadzone: float = 0.24
    sensitization_kappa: float = 0.55
    alpha_pos: float = 4.5
    alpha_neg: float = 1.2
    max_delta_ratio: Optional[float] = 0.22
    skip_prefix_positions: int = 2
    direct_anchor_k: int = 0
    direct_gate_min: float = 0.50
    direct_floor_scale: float = 0.75

    # Upstream factor A
    A_feature_indices: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    A_W_enc: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    A_b_enc: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    A_theta: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    A_ref_levels_p75: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    A_b_dec: Optional[np.ndarray] = None

    # Upstream factor B
    B_feature_indices: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    B_W_enc: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    B_b_enc: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    B_theta: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    B_ref_levels_p75: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    B_b_dec: Optional[np.ndarray] = None

    # Downstream consequence C (positive + optional negative)
    C_pos_indices: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    C_W_enc_pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    C_b_enc_pos: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    C_W_dec_pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    C_theta_base_pos: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    C_q85_neutral_pos: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    C_sensitivity_G_pos: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    C_band_width_pos: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    C_target_levels_pos: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))

    C_neg_indices: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    C_W_enc_neg: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    C_b_enc_neg: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    C_W_dec_neg: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    C_theta_neg: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    C_band_width_neg: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    C_b_dec: Optional[np.ndarray] = None

    # Cross-layer bilinear matrix [M_pos, K_A * K_B]
    M_pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))

    def __post_init__(self) -> None:
        self.bridge_id = str(self.bridge_id or "").strip()
        if not self.bridge_id:
            raise ValueError("SynapticBridgeItem.bridge_id must be a non-empty string.")

        self.src_layer = int(self.src_layer)
        self.dst_layer = int(self.dst_layer)
        if self.src_layer < 0 or self.src_layer >= self.dst_layer:
            raise ValueError(
                f"SynapticBridgeItem '{self.bridge_id}' requires 0 <= src_layer < dst_layer, "
                f"got src_layer={self.src_layer}, dst_layer={self.dst_layer}."
            )

        self.file_path = str(self.file_path or "")
        self.rule_name = str(self.rule_name or "custom")
        self.enabled = bool(self.enabled)
        self.clamp_mode = validate_clamp_mode(self.clamp_mode, allow_legacy_v2_0=False)
        self.apply_b_dec_to_input_A = bool(self.apply_b_dec_to_input_A)
        self.apply_b_dec_to_input_B = bool(self.apply_b_dec_to_input_B)
        self.apply_b_dec_to_input_C = bool(self.apply_b_dec_to_input_C)

        self.gate_deadzone = float(self.gate_deadzone)
        if not (0.0 <= self.gate_deadzone < 1.0):
            raise ValueError(
                f"Bridge '{self.bridge_id}' gate_deadzone must be in [0.0, 1.0), got {self.gate_deadzone}."
            )
        self.sensitization_kappa = float(self.sensitization_kappa)
        if not (0.0 <= self.sensitization_kappa <= 1.0):
            raise ValueError(
                f"Bridge '{self.bridge_id}' sensitization_kappa must be in [0.0, 1.0], "
                f"got {self.sensitization_kappa}."
            )
        self.alpha_pos = float(self.alpha_pos)
        if self.alpha_pos < 0.0:
            raise ValueError(f"Bridge '{self.bridge_id}' alpha_pos must be >= 0.0, got {self.alpha_pos}.")
        self.alpha_neg = float(self.alpha_neg)
        if self.alpha_neg < 0.0:
            raise ValueError(f"Bridge '{self.bridge_id}' alpha_neg must be >= 0.0, got {self.alpha_neg}.")
        if self.max_delta_ratio is not None:
            self.max_delta_ratio = float(self.max_delta_ratio)
            if not (0.0 < self.max_delta_ratio <= 1.0):
                raise ValueError(
                    f"Bridge '{self.bridge_id}' max_delta_ratio must be in (0.0, 1.0] or None, "
                    f"got {self.max_delta_ratio}."
                )
        self.skip_prefix_positions = int(self.skip_prefix_positions)
        if self.skip_prefix_positions < 0:
            raise ValueError(
                f"Bridge '{self.bridge_id}' skip_prefix_positions must be >= 0, "
                f"got {self.skip_prefix_positions}."
            )
        self.direct_anchor_k = int(self.direct_anchor_k)
        if self.direct_anchor_k < 0:
            raise ValueError(
                f"Bridge '{self.bridge_id}' direct_anchor_k must be >= 0, "
                f"got {self.direct_anchor_k}."
            )
        self.direct_gate_min = float(self.direct_gate_min)
        if not (0.0 <= self.direct_gate_min <= 1.0):
            raise ValueError(
                f"Bridge '{self.bridge_id}' direct_gate_min must be in [0.0, 1.0], "
                f"got {self.direct_gate_min}."
            )
        self.direct_floor_scale = float(self.direct_floor_scale)
        if not (0.0 <= self.direct_floor_scale <= 2.0):
            raise ValueError(
                f"Bridge '{self.bridge_id}' direct_floor_scale must be in [0.0, 2.0], "
                f"got {self.direct_floor_scale}."
            )

        # Normalize index arrays
        self.A_feature_indices = np.ascontiguousarray(self.A_feature_indices, dtype=np.int64).reshape(-1)
        self.B_feature_indices = np.ascontiguousarray(self.B_feature_indices, dtype=np.int64).reshape(-1)
        self.C_pos_indices = np.ascontiguousarray(self.C_pos_indices, dtype=np.int64).reshape(-1)
        self.C_neg_indices = np.ascontiguousarray(self.C_neg_indices, dtype=np.int64).reshape(-1)

        k_a = int(self.A_feature_indices.shape[0])
        k_b = int(self.B_feature_indices.shape[0])
        if k_a <= 0 or k_b <= 0:
            raise ValueError(
                f"Bridge '{self.bridge_id}' violates conjunctive dual-factor invariant: "
                f"K_A={k_a}, K_B={k_b}. Both A and B must be non-empty."
            )

        if (
            np.any(self.A_feature_indices < 0)
            or np.any(self.B_feature_indices < 0)
            or np.any(self.C_pos_indices < 0)
            or np.any(self.C_neg_indices < 0)
        ):
            raise ValueError(f"Bridge '{self.bridge_id}' feature indices must all be >= 0.")

        overlap = set(self.A_feature_indices.tolist()) & set(self.B_feature_indices.tolist())
        if overlap:
            raise ValueError(
                f"Bridge '{self.bridge_id}' upstream factors A and B must be disjoint; "
                f"overlapping indices: {sorted(overlap)[:8]}"
            )

        # Normalize matrices & vectors
        self.A_W_enc = np.ascontiguousarray(self.A_W_enc, dtype=np.float32)
        self.B_W_enc = np.ascontiguousarray(self.B_W_enc, dtype=np.float32)
        self.C_W_enc_pos = np.ascontiguousarray(self.C_W_enc_pos, dtype=np.float32)
        self.C_W_dec_pos = np.ascontiguousarray(self.C_W_dec_pos, dtype=np.float32)
        self.M_pos = np.ascontiguousarray(self.M_pos, dtype=np.float32)

        if self.A_W_enc.ndim != 2 or self.A_W_enc.shape[0] != k_a or self.A_W_enc.shape[1] <= 0:
            raise ValueError(
                f"Bridge '{self.bridge_id}' A_W_enc must have shape ({k_a}, d_model > 0), got {self.A_W_enc.shape}."
            )
        d_model = int(self.A_W_enc.shape[1])

        if self.B_W_enc.shape != (k_b, d_model):
            raise ValueError(
                f"Bridge '{self.bridge_id}' B_W_enc shape {self.B_W_enc.shape} != expected ({k_b}, {d_model})."
            )

        m_pos = int(self.C_pos_indices.shape[0])
        if m_pos <= 0:
            raise ValueError(f"Bridge '{self.bridge_id}' C_pos_indices must be non-empty (M_pos > 0).")
        if self.C_W_enc_pos.shape != (m_pos, d_model):
            raise ValueError(
                f"Bridge '{self.bridge_id}' C_W_enc_pos shape {self.C_W_enc_pos.shape} != expected ({m_pos}, {d_model})."
            )
        if self.C_W_dec_pos.shape != (d_model, m_pos):
            raise ValueError(
                f"Bridge '{self.bridge_id}' C_W_dec_pos shape {self.C_W_dec_pos.shape} != expected ({d_model}, {m_pos})."
            )

        self.A_b_enc = np.ascontiguousarray(self.A_b_enc, dtype=np.float32).reshape(-1)
        self.A_theta = np.ascontiguousarray(self.A_theta, dtype=np.float32).reshape(-1)
        self.A_ref_levels_p75 = np.ascontiguousarray(self.A_ref_levels_p75, dtype=np.float32).reshape(-1)
        if (
            self.A_b_enc.shape != (k_a,)
            or self.A_theta.shape != (k_a,)
            or self.A_ref_levels_p75.shape != (k_a,)
        ):
            raise ValueError(f"Bridge '{self.bridge_id}' A 1D vector lengths must equal K_A={k_a}.")
        _check_finite_array(self.A_W_enc, "A_W_enc")
        _check_finite_array(self.A_b_enc, "A_b_enc")
        _check_finite_array(self.A_theta, "A_theta")
        _check_finite_array(self.A_ref_levels_p75, "A_ref_levels_p75")
        self.A_ref_levels_p75 = np.maximum(self.A_ref_levels_p75, 1e-4).astype(np.float32)

        self.B_b_enc = np.ascontiguousarray(self.B_b_enc, dtype=np.float32).reshape(-1)
        self.B_theta = np.ascontiguousarray(self.B_theta, dtype=np.float32).reshape(-1)
        self.B_ref_levels_p75 = np.ascontiguousarray(self.B_ref_levels_p75, dtype=np.float32).reshape(-1)
        if (
            self.B_b_enc.shape != (k_b,)
            or self.B_theta.shape != (k_b,)
            or self.B_ref_levels_p75.shape != (k_b,)
        ):
            raise ValueError(f"Bridge '{self.bridge_id}' B 1D vector lengths must equal K_B={k_b}.")
        _check_finite_array(self.B_W_enc, "B_W_enc")
        _check_finite_array(self.B_b_enc, "B_b_enc")
        _check_finite_array(self.B_theta, "B_theta")
        _check_finite_array(self.B_ref_levels_p75, "B_ref_levels_p75")
        self.B_ref_levels_p75 = np.maximum(self.B_ref_levels_p75, 1e-4).astype(np.float32)

        self.C_b_enc_pos = np.ascontiguousarray(self.C_b_enc_pos, dtype=np.float32).reshape(-1)
        self.C_theta_base_pos = np.ascontiguousarray(self.C_theta_base_pos, dtype=np.float32).reshape(-1)
        # Preserve negative q85_neutral values strictly (NEVER clip at 0.0)
        self.C_q85_neutral_pos = np.ascontiguousarray(self.C_q85_neutral_pos, dtype=np.float32).reshape(-1)
        self.C_sensitivity_G_pos = np.ascontiguousarray(
            self.C_sensitivity_G_pos, dtype=np.float32
        ).reshape(-1)
        self.C_band_width_pos = np.ascontiguousarray(self.C_band_width_pos, dtype=np.float32).reshape(-1)
        self.C_target_levels_pos = np.ascontiguousarray(
            self.C_target_levels_pos, dtype=np.float32
        ).reshape(-1)

        for vec_name, vec in (
            ("C_b_enc_pos", self.C_b_enc_pos),
            ("C_theta_base_pos", self.C_theta_base_pos),
            ("C_q85_neutral_pos", self.C_q85_neutral_pos),
            ("C_sensitivity_G_pos", self.C_sensitivity_G_pos),
            ("C_band_width_pos", self.C_band_width_pos),
            ("C_target_levels_pos", self.C_target_levels_pos),
        ):
            if vec.shape != (m_pos,):
                raise ValueError(
                    f"Bridge '{self.bridge_id}' {vec_name} shape {vec.shape} != expected ({m_pos},)."
                )
            _check_finite_array(vec, vec_name)

        _check_finite_array(self.C_W_enc_pos, "C_W_enc_pos")
        _check_finite_array(self.C_W_dec_pos, "C_W_dec_pos")
        if np.any(self.C_sensitivity_G_pos < -1e-6):
            raise ValueError(
                f"Bridge '{self.bridge_id}' C_sensitivity_G_pos must be >= -1e-6, "
                f"min={float(np.min(self.C_sensitivity_G_pos))}."
            )
        self.C_sensitivity_G_pos = np.maximum(self.C_sensitivity_G_pos, 0.0).astype(np.float32)

        # Normalize optional C_neg arrays
        m_neg = int(self.C_neg_indices.shape[0])
        if m_neg == 0:
            self.C_W_enc_neg = np.zeros((0, d_model), dtype=np.float32)
            self.C_W_dec_neg = np.zeros((d_model, 0), dtype=np.float32)
            self.C_b_enc_neg = np.zeros((0,), dtype=np.float32)
            self.C_theta_neg = np.zeros((0,), dtype=np.float32)
            self.C_band_width_neg = np.zeros((0,), dtype=np.float32)
        else:
            self.C_W_enc_neg = np.ascontiguousarray(self.C_W_enc_neg, dtype=np.float32)
            self.C_W_dec_neg = np.ascontiguousarray(self.C_W_dec_neg, dtype=np.float32)
            self.C_b_enc_neg = np.ascontiguousarray(self.C_b_enc_neg, dtype=np.float32).reshape(-1)
            self.C_theta_neg = np.ascontiguousarray(self.C_theta_neg, dtype=np.float32).reshape(-1)
            self.C_band_width_neg = np.ascontiguousarray(
                self.C_band_width_neg, dtype=np.float32
            ).reshape(-1)
            if self.C_W_enc_neg.shape != (m_neg, d_model):
                raise ValueError(
                    f"Bridge '{self.bridge_id}' C_W_enc_neg shape {self.C_W_enc_neg.shape} != expected ({m_neg}, {d_model})."
                )
            if self.C_W_dec_neg.shape != (d_model, m_neg):
                raise ValueError(
                    f"Bridge '{self.bridge_id}' C_W_dec_neg shape {self.C_W_dec_neg.shape} != expected ({d_model}, {m_neg})."
                )
            for vec_name, vec in (
                ("C_b_enc_neg", self.C_b_enc_neg),
                ("C_theta_neg", self.C_theta_neg),
                ("C_band_width_neg", self.C_band_width_neg),
            ):
                if vec.shape != (m_neg,):
                    raise ValueError(
                        f"Bridge '{self.bridge_id}' {vec_name} shape {vec.shape} != expected ({m_neg},)."
                    )
                _check_finite_array(vec, vec_name)
            _check_finite_array(self.C_W_enc_neg, "C_W_enc_neg")
            _check_finite_array(self.C_W_dec_neg, "C_W_dec_neg")

        # Validate b_dec vectors & apply_b_dec_to_input invariants
        for side, flag, attr_name in (
            ("A", self.apply_b_dec_to_input_A, "A_b_dec"),
            ("B", self.apply_b_dec_to_input_B, "B_b_dec"),
            ("C", self.apply_b_dec_to_input_C, "C_b_dec"),
        ):
            b_dec_val = getattr(self, attr_name)
            if b_dec_val is not None:
                arr = np.ascontiguousarray(b_dec_val, dtype=np.float32).reshape(-1)
                if arr.shape != (d_model,):
                    raise ValueError(
                        f"Bridge '{self.bridge_id}' {attr_name} shape {arr.shape} != expected ({d_model},)."
                    )
                _check_finite_array(arr, attr_name)
                setattr(self, attr_name, arr)
            elif flag:
                raise ValueError(
                    f"Bridge '{self.bridge_id}' has apply_b_dec_to_input_{side}=True "
                    f"but {attr_name} is None."
                )

        # Validate d_content_guard (e.g. PP-MSAE B_content boundary)
        if self.d_content_guard is not None:
            self.d_content_guard = int(self.d_content_guard)
            if self.d_content_guard <= 0:
                raise ValueError(
                    f"Bridge '{self.bridge_id}' d_content_guard must be > 0, got {self.d_content_guard}."
                )
            if np.any(self.C_pos_indices >= self.d_content_guard):
                bad = self.C_pos_indices[self.C_pos_indices >= self.d_content_guard]
                raise ValueError(
                    f"Bridge '{self.bridge_id}' C_pos_indices {bad.tolist()[:8]} violate "
                    f"d_content_guard={self.d_content_guard} (PP-MSAE B_delta write forbidden)."
                )
            if m_neg > 0 and np.any(self.C_neg_indices >= self.d_content_guard):
                bad = self.C_neg_indices[self.C_neg_indices >= self.d_content_guard]
                raise ValueError(
                    f"Bridge '{self.bridge_id}' C_neg_indices {bad.tolist()[:8]} violate "
                    f"d_content_guard={self.d_content_guard} (PP-MSAE B_delta write forbidden)."
                )

        # Validate bilinear conjunction matrix M_pos
        if self.M_pos.shape != (m_pos, k_a * k_b):
            raise ValueError(
                f"Bridge '{self.bridge_id}' M_pos shape {self.M_pos.shape} != expected ({m_pos}, {k_a * k_b})."
            )
        _check_finite_array(self.M_pos, "M_pos")
        if np.any(self.M_pos < 0.0):
            raise ValueError(
                f"Bridge '{self.bridge_id}' M_pos must be strictly non-negative (>= 0.0), "
                f"min={float(np.min(self.M_pos))}."
            )

    @property
    def k_a(self) -> int:
        return int(self.A_feature_indices.shape[0])

    @property
    def k_b(self) -> int:
        return int(self.B_feature_indices.shape[0])

    @property
    def num_pos(self) -> int:
        return int(self.C_pos_indices.shape[0])

    @property
    def num_neg(self) -> int:
        return int(self.C_neg_indices.shape[0])

    @property
    def d_model(self) -> int:
        return int(self.A_W_enc.shape[1])

    def sparsity_stats(self) -> Dict[str, Any]:
        total = int(self.M_pos.size)
        nonzero = int(np.count_nonzero(self.M_pos > 0.0))
        return {
            "k_a": self.k_a,
            "k_b": self.k_b,
            "num_pos": self.num_pos,
            "num_neg": self.num_neg,
            "d_model": self.d_model,
            "m_total": total,
            "m_nonzero": nonzero,
            "m_density": (float(nonzero) / float(total)) if total > 0 else 0.0,
        }

    def effective_probe_bias_A(self) -> np.ndarray:
        if self.apply_b_dec_to_input_A and self.A_b_dec is not None:
            return (
                self.A_b_enc.astype(np.float64)
                - (self.A_W_enc.astype(np.float64) @ self.A_b_dec.astype(np.float64))
            ).astype(np.float32)
        return np.ascontiguousarray(self.A_b_enc, dtype=np.float32)

    def effective_probe_bias_B(self) -> np.ndarray:
        if self.apply_b_dec_to_input_B and self.B_b_dec is not None:
            return (
                self.B_b_enc.astype(np.float64)
                - (self.B_W_enc.astype(np.float64) @ self.B_b_dec.astype(np.float64))
            ).astype(np.float32)
        return np.ascontiguousarray(self.B_b_enc, dtype=np.float32)


def _read_bridge_config_metadata(path: str) -> Dict[str, Any]:
    stem, _ = os.path.splitext(path)
    cfg_path = f"{stem}_config.json"
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Bridge config '{cfg_path}' must be a JSON object.")
        return data

    try:
        with safe_open(path, framework="numpy") as f:
            meta = f.metadata()
        if isinstance(meta, dict) and meta.get("bridge_config"):
            raw = meta["bridge_config"]
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(parsed, dict):
                return parsed
    except Exception:
        pass
    return {}


def _load_bridge_raw_tensors(path: str) -> Dict[str, np.ndarray]:
    try:
        return load_safetensors_numpy(path)
    except Exception:
        from safetensors.torch import load_file as load_st_torch

        raw_pt = load_st_torch(path, device="cpu")
        out: Dict[str, np.ndarray] = {}
        for k, v in raw_pt.items():
            if k.endswith("_indices"):
                out[k] = np.ascontiguousarray(v.detach().cpu().numpy(), dtype=np.int64)
            else:
                out[k] = np.ascontiguousarray(v.detach().cpu().float().numpy(), dtype=np.float32)
        return out


def _pick_first_non_none(*values: Any) -> Any:
    for v in values:
        if v is not None:
            return v
    return None


def load_synaptic_bridge_safetensors(
    path: str,
    *,
    bridge_id: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
    section_defaults: Optional[Dict[str, Any]] = None,
) -> SynapticBridgeItem:
    """
    Load a `scheme_c_sparse_synaptic_bridge_v1` `.safetensors` + companion `_config.json` (or
    embedded `bridge_config` metadata), preserving `int64` feature indices and enforcing all v2.2 guardrails.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Synaptic bridge file not found: {path}")

    tensors = _load_bridge_raw_tensors(path)
    cfg = _read_bridge_config_metadata(path)
    ov = dict(overrides) if overrides is not None else {}
    sec_def = dict(section_defaults) if section_defaults is not None else {}

    _validate_forbidden_bridge_mode(cfg, f"bridge config for '{path}'")
    _validate_forbidden_bridge_mode(ov, f"manifest overrides for '{path}'")

    # Layer resolution & consistency check
    cfg_src = _pick_first_non_none(cfg.get("source_layer"), cfg.get("src_layer"))
    cfg_dst = _pick_first_non_none(cfg.get("target_layer"), cfg.get("dst_layer"))
    ov_src = _pick_first_non_none(ov.get("src_layer"), ov.get("source_layer"))
    ov_dst = _pick_first_non_none(ov.get("dst_layer"), ov.get("target_layer"))

    if cfg_src is not None and ov_src is not None and int(cfg_src) != int(ov_src):
        raise ValueError(
            f"Bridge '{path}' src_layer mismatch: config specifies {int(cfg_src)}, "
            f"manifest override specifies {int(ov_src)}."
        )
    if cfg_dst is not None and ov_dst is not None and int(cfg_dst) != int(ov_dst):
        raise ValueError(
            f"Bridge '{path}' dst_layer mismatch: config specifies {int(cfg_dst)}, "
            f"manifest override specifies {int(ov_dst)}."
        )

    src_layer_val = _pick_first_non_none(ov_src, cfg_src, sec_def.get("src_layer"))
    dst_layer_val = _pick_first_non_none(ov_dst, cfg_dst, sec_def.get("dst_layer"))
    if src_layer_val is None or dst_layer_val is None:
        raise ValueError(f"Bridge '{path}' must specify both src_layer and dst_layer.")

    # Bridge ID precedence
    stem_name = os.path.splitext(os.path.basename(path))[0]
    eff_id = _pick_first_non_none(
        bridge_id if (bridge_id is not None and str(bridge_id).strip()) else None,
        ov.get("id"),
        ov.get("bridge_id"),
        cfg.get("bridge_id"),
        cfg.get("id"),
        stem_name,
    )

    # Per-slice apply_b_dec_to_input authority
    def _resolve_apply_b_dec(slice_key: str) -> bool:
        slice_dict = cfg.get(slice_key)
        if isinstance(slice_dict, dict) and slice_dict.get("apply_b_dec_to_input") is not None:
            return bool(slice_dict["apply_b_dec_to_input"])
        side_letter = slice_key.split("_")[-1]
        if cfg.get(f"apply_b_dec_to_input_{side_letter}") is not None:
            return bool(cfg[f"apply_b_dec_to_input_{side_letter}"])
        if ov.get("apply_b_dec_to_input") is not None:
            return bool(ov["apply_b_dec_to_input"])
        if cfg.get("apply_b_dec_to_input") is not None:
            return bool(cfg["apply_b_dec_to_input"])
        if sec_def.get("apply_b_dec_to_input") is not None:
            return bool(sec_def["apply_b_dec_to_input"])
        return False

    apply_b_dec_A = _resolve_apply_b_dec("slice_A")
    apply_b_dec_B = _resolve_apply_b_dec("slice_B")
    apply_b_dec_C = _resolve_apply_b_dec("slice_C")

    # Strict d_content_guard: min when both cfg slice_C and overrides specify non-None
    slice_c_cfg = cfg.get("slice_C") if isinstance(cfg.get("slice_C"), dict) else {}
    cfg_guard = _pick_first_non_none(slice_c_cfg.get("d_content_guard"), cfg.get("d_content_guard"))
    ov_guard = ov.get("d_content_guard")
    if cfg_guard is not None and ov_guard is not None:
        eff_guard: Optional[int] = min(int(cfg_guard), int(ov_guard))
    else:
        raw_guard = _pick_first_non_none(cfg_guard, ov_guard, sec_def.get("d_content_guard"))
        eff_guard = int(raw_guard) if raw_guard is not None else None

    # Hyperparameter precedence: overrides > cfg > section_defaults > defaults
    eff_gate_deadzone = float(
        _pick_first_non_none(
            ov.get("gate_deadzone"),
            cfg.get("gate_deadzone"),
            cfg.get("deadzone"),
            sec_def.get("gate_deadzone"),
            0.24,
        )
    )
    eff_kappa = float(
        _pick_first_non_none(
            ov.get("sensitization_kappa"),
            ov.get("kappa"),
            cfg.get("sensitization_kappa"),
            cfg.get("kappa"),
            sec_def.get("sensitization_kappa"),
            0.55,
        )
    )
    eff_alpha_pos = float(
        _pick_first_non_none(
            ov.get("alpha_pos"),
            cfg.get("alpha_pos"),
            sec_def.get("alpha_pos"),
            4.5,
        )
    )
    eff_alpha_neg = float(
        _pick_first_non_none(
            ov.get("alpha_neg"),
            cfg.get("alpha_neg"),
            sec_def.get("alpha_neg"),
            1.2,
        )
    )
    eff_max_delta_ratio_raw = _pick_first_non_none(
        ov.get("max_delta_ratio"),
        cfg.get("max_delta_ratio"),
        sec_def.get("max_delta_ratio"),
        0.22,
    )
    eff_max_delta_ratio = (
        float(eff_max_delta_ratio_raw) if eff_max_delta_ratio_raw is not None else None
    )
    eff_clamp_mode = str(
        _pick_first_non_none(
            ov.get("clamp_mode"),
            cfg.get("clamp_mode"),
            sec_def.get("clamp_mode"),
            "group_b_threshold_band",
        )
    )
    eff_skip_prefix = int(
        _pick_first_non_none(
            ov.get("skip_prefix_positions"),
            cfg.get("skip_prefix_positions"),
            sec_def.get("skip_prefix_positions"),
            2,
        )
    )
    eff_direct_anchor_k = int(
        _pick_first_non_none(
            ov.get("direct_anchor_k"),
            cfg.get("direct_anchor_k"),
            sec_def.get("direct_anchor_k"),
            0,
        )
    )
    eff_direct_gate_min = float(
        _pick_first_non_none(
            ov.get("direct_gate_min"),
            cfg.get("direct_gate_min"),
            sec_def.get("direct_gate_min"),
            0.50,
        )
    )
    eff_direct_floor_scale = float(
        _pick_first_non_none(
            ov.get("direct_floor_scale"),
            cfg.get("direct_floor_scale"),
            sec_def.get("direct_floor_scale"),
            0.75,
        )
    )
    eff_enabled = bool(
        _pick_first_non_none(ov.get("enabled"), cfg.get("enabled"), sec_def.get("enabled"), True)
    )
    eff_rule_name = str(
        _pick_first_non_none(
            ov.get("rule_name"), cfg.get("rule_name"), cfg.get("rule"), sec_def.get("rule_name"), "custom"
        )
    )

    # Required tensors
    A_W_enc = np.ascontiguousarray(tensors["A_W_enc"], dtype=np.float32)
    B_W_enc = np.ascontiguousarray(tensors["B_W_enc"], dtype=np.float32)
    C_W_enc_pos = np.ascontiguousarray(tensors["C_W_enc_pos"], dtype=np.float32)
    C_W_dec_pos = np.ascontiguousarray(tensors["C_W_dec_pos"], dtype=np.float32)
    d_model = int(A_W_enc.shape[1]) if A_W_enc.ndim == 2 else 0
    m_pos = int(C_W_enc_pos.shape[0]) if C_W_enc_pos.ndim == 2 else 0

    # Optional C_neg tensors (0-row default when omitted)
    has_neg = (
        "C_neg_indices" in tensors
        and "C_W_enc_neg" in tensors
        and int(tensors["C_neg_indices"].shape[0]) > 0
        and int(tensors["C_W_enc_neg"].shape[0]) > 0
    )
    if has_neg:
        C_neg_indices = np.ascontiguousarray(tensors["C_neg_indices"], dtype=np.int64)
        C_W_enc_neg = np.ascontiguousarray(tensors["C_W_enc_neg"], dtype=np.float32)
        C_W_dec_neg = np.ascontiguousarray(tensors["C_W_dec_neg"], dtype=np.float32)
        m_neg = int(C_neg_indices.shape[0])
        C_b_enc_neg = np.ascontiguousarray(
            tensors.get("C_b_enc_neg", np.zeros((m_neg,), dtype=np.float32)), dtype=np.float32
        )
        C_theta_neg = np.ascontiguousarray(
            tensors.get("C_theta_neg", np.zeros((m_neg,), dtype=np.float32)), dtype=np.float32
        )
        C_band_width_neg = np.ascontiguousarray(
            tensors.get("C_band_width_neg", np.full((m_neg,), 0.05, dtype=np.float32)),
            dtype=np.float32,
        )
    else:
        C_neg_indices = np.zeros((0,), dtype=np.int64)
        C_W_enc_neg = np.zeros((0, d_model), dtype=np.float32)
        C_W_dec_neg = np.zeros((d_model, 0), dtype=np.float32)
        C_b_enc_neg = np.zeros((0,), dtype=np.float32)
        C_theta_neg = np.zeros((0,), dtype=np.float32)
        C_band_width_neg = np.zeros((0,), dtype=np.float32)

    return SynapticBridgeItem(
        bridge_id=str(eff_id),
        src_layer=int(src_layer_val),
        dst_layer=int(dst_layer_val),
        file_path=str(path),
        rule_name=eff_rule_name,
        enabled=eff_enabled,
        clamp_mode=eff_clamp_mode,
        apply_b_dec_to_input_A=apply_b_dec_A,
        apply_b_dec_to_input_B=apply_b_dec_B,
        apply_b_dec_to_input_C=apply_b_dec_C,
        d_content_guard=eff_guard,
        gate_deadzone=eff_gate_deadzone,
        sensitization_kappa=eff_kappa,
        alpha_pos=eff_alpha_pos,
        alpha_neg=eff_alpha_neg,
        max_delta_ratio=eff_max_delta_ratio,
        skip_prefix_positions=eff_skip_prefix,
        direct_anchor_k=eff_direct_anchor_k,
        direct_gate_min=eff_direct_gate_min,
        direct_floor_scale=eff_direct_floor_scale,
        A_feature_indices=np.ascontiguousarray(tensors["A_feature_indices"], dtype=np.int64),
        A_W_enc=A_W_enc,
        A_b_enc=np.ascontiguousarray(tensors["A_b_enc"], dtype=np.float32),
        A_theta=np.ascontiguousarray(tensors["A_theta"], dtype=np.float32),
        A_ref_levels_p75=np.ascontiguousarray(tensors["A_ref_levels_p75"], dtype=np.float32),
        A_b_dec=(
            np.ascontiguousarray(tensors["A_b_dec"], dtype=np.float32)
            if "A_b_dec" in tensors
            else None
        ),
        B_feature_indices=np.ascontiguousarray(tensors["B_feature_indices"], dtype=np.int64),
        B_W_enc=B_W_enc,
        B_b_enc=np.ascontiguousarray(tensors["B_b_enc"], dtype=np.float32),
        B_theta=np.ascontiguousarray(tensors["B_theta"], dtype=np.float32),
        B_ref_levels_p75=np.ascontiguousarray(tensors["B_ref_levels_p75"], dtype=np.float32),
        B_b_dec=(
            np.ascontiguousarray(tensors["B_b_dec"], dtype=np.float32)
            if "B_b_dec" in tensors
            else None
        ),
        C_pos_indices=np.ascontiguousarray(tensors["C_pos_indices"], dtype=np.int64),
        C_W_enc_pos=C_W_enc_pos,
        C_b_enc_pos=np.ascontiguousarray(tensors["C_b_enc_pos"], dtype=np.float32),
        C_W_dec_pos=C_W_dec_pos,
        C_theta_base_pos=np.ascontiguousarray(tensors["C_theta_base_pos"], dtype=np.float32),
        C_q85_neutral_pos=np.ascontiguousarray(
            tensors.get("C_q85_neutral_pos", np.zeros((m_pos,), dtype=np.float32)),
            dtype=np.float32,
        ),
        C_sensitivity_G_pos=np.ascontiguousarray(
            tensors.get("C_sensitivity_G_pos", np.zeros((m_pos,), dtype=np.float32)),
            dtype=np.float32,
        ),
        C_band_width_pos=np.ascontiguousarray(
            tensors.get("C_band_width_pos", np.full((m_pos,), 0.05, dtype=np.float32)),
            dtype=np.float32,
        ),
        C_target_levels_pos=np.ascontiguousarray(tensors["C_target_levels_pos"], dtype=np.float32),
        C_neg_indices=C_neg_indices,
        C_W_enc_neg=C_W_enc_neg,
        C_b_enc_neg=C_b_enc_neg,
        C_W_dec_neg=C_W_dec_neg,
        C_theta_neg=C_theta_neg,
        C_band_width_neg=C_band_width_neg,
        C_b_dec=(
            np.ascontiguousarray(tensors["C_b_dec"], dtype=np.float32)
            if "C_b_dec" in tensors
            else None
        ),
        M_pos=np.ascontiguousarray(tensors["M_pos"], dtype=np.float32),
    )


def save_synaptic_bridge_safetensors(
    path: str,
    bridge: SynapticBridgeItem,
) -> Tuple[str, str]:
    """
    Serialize a `SynapticBridgeItem` into Invoker-compatible `scheme_c_sparse_synaptic_bridge_v1`
    `.safetensors` (with `bridge_config` header metadata) plus companion `<stem>_config.json`.
    """
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    tensors: Dict[str, np.ndarray] = {
        "A_feature_indices": np.ascontiguousarray(bridge.A_feature_indices, dtype=np.int64),
        "A_W_enc": np.ascontiguousarray(bridge.A_W_enc, dtype=np.float32),
        "A_b_enc": np.ascontiguousarray(bridge.A_b_enc, dtype=np.float32),
        "A_theta": np.ascontiguousarray(bridge.A_theta, dtype=np.float32),
        "A_ref_levels_p75": np.ascontiguousarray(bridge.A_ref_levels_p75, dtype=np.float32),
        "B_feature_indices": np.ascontiguousarray(bridge.B_feature_indices, dtype=np.int64),
        "B_W_enc": np.ascontiguousarray(bridge.B_W_enc, dtype=np.float32),
        "B_b_enc": np.ascontiguousarray(bridge.B_b_enc, dtype=np.float32),
        "B_theta": np.ascontiguousarray(bridge.B_theta, dtype=np.float32),
        "B_ref_levels_p75": np.ascontiguousarray(bridge.B_ref_levels_p75, dtype=np.float32),
        "C_pos_indices": np.ascontiguousarray(bridge.C_pos_indices, dtype=np.int64),
        "C_W_enc_pos": np.ascontiguousarray(bridge.C_W_enc_pos, dtype=np.float32),
        "C_b_enc_pos": np.ascontiguousarray(bridge.C_b_enc_pos, dtype=np.float32),
        "C_W_dec_pos": np.ascontiguousarray(bridge.C_W_dec_pos, dtype=np.float32),
        "C_theta_base_pos": np.ascontiguousarray(bridge.C_theta_base_pos, dtype=np.float32),
        "C_q85_neutral_pos": np.ascontiguousarray(bridge.C_q85_neutral_pos, dtype=np.float32),
        "C_sensitivity_G_pos": np.ascontiguousarray(bridge.C_sensitivity_G_pos, dtype=np.float32),
        "C_band_width_pos": np.ascontiguousarray(bridge.C_band_width_pos, dtype=np.float32),
        "C_target_levels_pos": np.ascontiguousarray(bridge.C_target_levels_pos, dtype=np.float32),
        "C_neg_indices": np.ascontiguousarray(bridge.C_neg_indices, dtype=np.int64),
        "C_W_enc_neg": np.ascontiguousarray(bridge.C_W_enc_neg, dtype=np.float32),
        "C_b_enc_neg": np.ascontiguousarray(bridge.C_b_enc_neg, dtype=np.float32),
        "C_W_dec_neg": np.ascontiguousarray(bridge.C_W_dec_neg, dtype=np.float32),
        "C_theta_neg": np.ascontiguousarray(bridge.C_theta_neg, dtype=np.float32),
        "C_band_width_neg": np.ascontiguousarray(bridge.C_band_width_neg, dtype=np.float32),
        "M_pos": np.ascontiguousarray(bridge.M_pos, dtype=np.float32),
    }
    if bridge.A_b_dec is not None:
        tensors["A_b_dec"] = np.ascontiguousarray(bridge.A_b_dec, dtype=np.float32)
    if bridge.B_b_dec is not None:
        tensors["B_b_dec"] = np.ascontiguousarray(bridge.B_b_dec, dtype=np.float32)
    if bridge.C_b_dec is not None:
        tensors["C_b_dec"] = np.ascontiguousarray(bridge.C_b_dec, dtype=np.float32)

    bridge_cfg: Dict[str, Any] = {
        "schema": "scheme_c_sparse_synaptic_bridge_v1",
        "bridge_id": bridge.bridge_id,
        "rule_name": bridge.rule_name,
        "source_layer": int(bridge.src_layer),
        "target_layer": int(bridge.dst_layer),
        "clamp_mode": bridge.clamp_mode,
        "gate_deadzone": float(bridge.gate_deadzone),
        "sensitization_kappa": float(bridge.sensitization_kappa),
        "alpha_pos": float(bridge.alpha_pos),
        "alpha_neg": float(bridge.alpha_neg),
        "max_delta_ratio": float(bridge.max_delta_ratio) if bridge.max_delta_ratio is not None else None,
        "skip_prefix_positions": int(bridge.skip_prefix_positions),
        "direct_anchor_k": int(bridge.direct_anchor_k),
        "direct_gate_min": float(bridge.direct_gate_min),
        "direct_floor_scale": float(bridge.direct_floor_scale),
        "enabled": bool(bridge.enabled),
        "slice_A": {
            "apply_b_dec_to_input": bool(bridge.apply_b_dec_to_input_A),
            "k": int(bridge.k_a),
        },
        "slice_B": {
            "apply_b_dec_to_input": bool(bridge.apply_b_dec_to_input_B),
            "k": int(bridge.k_b),
        },
        "slice_C": {
            "apply_b_dec_to_input": bool(bridge.apply_b_dec_to_input_C),
            "d_content_guard": (
                int(bridge.d_content_guard) if bridge.d_content_guard is not None else None
            ),
            "num_pos": int(bridge.num_pos),
            "num_neg": int(bridge.num_neg),
        },
    }

    metadata = {
        "schema": "scheme_c_sparse_synaptic_bridge_v1",
        "bridge_config": json.dumps(bridge_cfg, ensure_ascii=False),
    }
    save_safetensors_numpy(tensors, path, metadata=metadata)

    stem, _ = os.path.splitext(path)
    cfg_path = f"{stem}_config.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(bridge_cfg, f, ensure_ascii=False, indent=2)

    return path, cfg_path


__all__ = [
    "FORBIDDEN_BRIDGE_MODES",
    "FORBIDDEN_SOFTPLUS_MODES",
    "LEGAL_BRIDGE_BANK_TYPES",
    "LEGAL_BRIDGE_STATE_MODES",
    "LEGAL_V2_1_CLAMP_MODES",
    "LayerActivationItem",
    "LayerSaeSlice",
    "SAE_SECTION_TYPES",
    "SynapticBridgeItem",
    "load_synaptic_bridge_safetensors",
    "save_synaptic_bridge_safetensors",
    "validate_clamp_mode",
]
