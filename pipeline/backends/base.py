"""
Symmetric Dual-Backend Core Abstractions, Model Structural Resolvers, Plasticity Controllers,
and Universal Cartridge Loader.

Supports:
  - Cartridge v2.0 (`style_sae_slice.safetensors` residual-preserving Soft Clamping,
    `lexical_match_only` `keyword_patch.safetensors`, `logic_prompt.safetensors`)
  - Cartridge v2.1 (Scheme A Living Cartridge & Mother-Furnace Protocol: heterogeneous multi-layer
    `LayerSaeSlice` for `Style`/`Thought`/`Cognition`/`Concept`/`Logic`, zero `softplus_floor`,
    `group_b_threshold_band` / `group_a_active_only`, bidirectional positive boost + negative
    suppression, per-layer gain/norm envelopes, attention-sink prefix masking, and False Free Will v2
    dynamic threshold sensitization `theta_t = theta_base - s_t * G`).
  - Cartridge v2.2 (Slot 5 `bridges`: pure conjunctive dual-factor `A ⊗ B -> C` conditional
    dormant synaptic bridges, `scheme_c_sparse_synaptic_bridge_v1`, `per_turn_stateless` Phase 1).
"""

import copy
import importlib.util
import json
import logging
import math
import os
import re
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple, Union

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file as load_safetensors_numpy
from safetensors.numpy import save_file as save_safetensors_numpy

from pipeline.faceted_concepts import (
    FACETED_CONCEPTS_FORMAT_ID,
    VALID_FACET_TYPES,
    ConceptEntityCore,
    ConceptFacetItem,
    FacetedConceptConfig,
    load_faceted_concepts_safetensors,
    match_entity_aliases,
    save_faceted_concepts_safetensors,
)
from pipeline.libs.sae_loader import load_sae_slice_safetensors, save_sae_slice_safetensors

logger = logging.getLogger("cartridge.backends")

LEGAL_V2_1_CLAMP_MODES: Tuple[str, ...] = ("group_b_threshold_band", "group_a_active_only")
FORBIDDEN_SOFTPLUS_MODES = frozenset(
    {"softplus", "softplus_floor", "deprecated_softplus", "baseline_deprecated_softplus"}
)
SAE_SECTION_TYPES = frozenset(
    {"sae_slice", "sae_soft_clamp", "sae_bidirectional", "sae_sensitized"}
)

LEGAL_BRIDGE_STATE_MODES: Tuple[str, ...] = ("per_turn_stateless",)
LEGAL_BRIDGE_BANK_TYPES: Tuple[str, ...] = ("synaptic_bridge_bank",)
ALIDADE_FORMAT_ID = "alidade_context_gated_register_furnace_v1"
GEARBOX_STAGE1_FORMAT_ID = "gearbox_v2_stage1a"
GEARBOX_CLUTCH_FORMAT_ID = "gearbox_v2_clutch"
GEARBOX_FORMAT_IDS = frozenset({GEARBOX_CLUTCH_FORMAT_ID, GEARBOX_STAGE1_FORMAT_ID})
SUPPORTED_GEARBOX_LANGS: Tuple[str, ...] = ("zh", "en", "ja", "fr")
CANONICAL_GEARBOX_CLUTCH_NAME: str = "P_prose"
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

_FORBIDDEN_4BIT_RE = re.compile(
    r"(?:^|[-_/\s])(?:4-?bit|int4|nf4|fp4)(?:$|[-_/\s])",
    flags=re.IGNORECASE,
)

# Common chat/template control token strings across Qwen2/Qwen3/Qwen3.5, Llama, Gemma
KNOWN_CONTROL_TOKEN_STRINGS: Tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<bos>",
    "<eos>",
    "<pad>",
    "<s>",
    "</s>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<think>",
    "</think>",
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


def validate_v2_1_precision(model_id_or_precision: str) -> None:
    """
    Reject 4-bit quantized runtimes/checkpoints (`4bit`, `4-bit`, `int4`, `nf4`, `fp4`)
    when Cartridge v2.1 (`group_b_threshold_band` / `group_a_active_only`) is active.
    """
    if not model_id_or_precision:
        return
    raw = str(model_id_or_precision).strip()
    if raw.lower() in ("4bit", "4-bit", "int4", "nf4", "fp4") or _FORBIDDEN_4BIT_RE.search(raw):
        raise ValueError(
            f"4-bit quantization ('{model_id_or_precision}') is strictly forbidden for Cartridge v2.1! "
            f"Use '8bit' MLX (affine g64) or 'bf16' Torch instead."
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
    token_ids: List[int]       # length L_valid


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


def _lookup_single_token_id(
    tokenizer: Any, token_str: str, allow_encode: bool = False
) -> Optional[int]:
    if tokenizer is None:
        return None
    unk_id = getattr(tokenizer, "unk_token_id", None)
    unk_tok = getattr(tokenizer, "unk_token", None)

    if hasattr(tokenizer, "convert_tokens_to_ids") and callable(tokenizer.convert_tokens_to_ids):
        try:
            tid = tokenizer.convert_tokens_to_ids(token_str)
            if isinstance(tid, (int, np.integer)):
                tid_int = int(tid)
                if tid_int >= 0 and (unk_id is None or tid_int != int(unk_id) or token_str == unk_tok):
                    return tid_int
        except Exception:
            pass

    added_enc = getattr(tokenizer, "added_tokens_encoder", None)
    if isinstance(added_enc, dict) and token_str in added_enc:
        tid = added_enc[token_str]
        if isinstance(tid, (int, np.integer)) and int(tid) >= 0:
            return int(tid)

    if allow_encode and hasattr(tokenizer, "encode") and callable(tokenizer.encode):
        try:
            enc = tokenizer.encode(token_str, add_special_tokens=False)
            if isinstance(enc, (list, tuple)) and len(enc) == 1:
                tid_int = int(enc[0])
                if tid_int >= 0 and (unk_id is None or tid_int != int(unk_id) or token_str == unk_tok):
                    return tid_int
        except Exception:
            pass
    return None


def resolve_chat_role_token_ids(tokenizer: Optional[Any]) -> Dict[str, Any]:
    """
    Resolve ChatML (`<|im_start|>`/`<|im_end|>`), Llama 3 (`<|start_header_id|>`/`<|end_header_id|>`/
    `<|eot_id|>`), Gemma (`<start_of_turn>`/`<end_of_turn>`), and single-token role IDs (`user`,
    `assistant`, `system`, `model`) from `tokenizer` without touching global vocab state.
    """
    im_start_id = _lookup_single_token_id(tokenizer, "<|im_start|>", allow_encode=False)
    im_end_id = _lookup_single_token_id(tokenizer, "<|im_end|>", allow_encode=False)
    start_header_id = _lookup_single_token_id(tokenizer, "<|start_header_id|>", allow_encode=False)
    end_header_id = _lookup_single_token_id(tokenizer, "<|end_header_id|>", allow_encode=False)
    eot_id = _lookup_single_token_id(tokenizer, "<|eot_id|>", allow_encode=False)
    start_of_turn_id = _lookup_single_token_id(tokenizer, "<start_of_turn>", allow_encode=False)
    end_of_turn_id = _lookup_single_token_id(tokenizer, "<end_of_turn>", allow_encode=False)

    turn_start_ids: Set[int] = {
        tid for tid in (im_start_id, start_header_id, start_of_turn_id) if tid is not None
    }
    turn_end_ids: Set[int] = {
        tid for tid in (im_end_id, eot_id, end_of_turn_id) if tid is not None
    }

    user_ids: Set[int] = set()
    for u_tok in ("user",):
        tid = _lookup_single_token_id(tokenizer, u_tok, allow_encode=True)
        if tid is not None:
            user_ids.add(tid)

    assistant_ids: Set[int] = set()
    for a_tok in ("assistant", "model"):
        tid = _lookup_single_token_id(tokenizer, a_tok, allow_encode=True)
        if tid is not None:
            assistant_ids.add(tid)

    system_ids: Set[int] = set()
    sys_tid = _lookup_single_token_id(tokenizer, "system", allow_encode=True)
    if sys_tid is not None:
        system_ids.add(sys_tid)

    special_ids = get_special_token_ids(tokenizer)
    special_ids.update(turn_start_ids)
    special_ids.update(turn_end_ids)
    if end_header_id is not None:
        special_ids.add(end_header_id)

    return {
        "turn_start_ids": turn_start_ids,
        "turn_end_ids": turn_end_ids,
        "im_start_id": im_start_id,
        "im_end_id": im_end_id,
        "start_header_id": start_header_id,
        "end_header_id": end_header_id,
        "eot_id": eot_id,
        "start_of_turn_id": start_of_turn_id,
        "end_of_turn_id": end_of_turn_id,
        "user_ids": user_ids,
        "assistant_ids": assistant_ids,
        "system_ids": system_ids,
        "user_id": next(iter(user_ids), None),
        "assistant_id": next(iter(assistant_ids), None),
        "special_ids": special_ids,
    }


def has_chat_turn_marker(token_ids: Sequence[int], role_ids: Optional[Dict[str, Any]]) -> bool:
    """Return True iff `role_ids` has chat-turn start tokens and at least one appears in `token_ids`."""
    if not role_ids:
        return False
    turn_starts: Set[int] = role_ids.get("turn_start_ids") or set()
    if not turn_starts:
        return False
    for tid in token_ids:
        if int(tid) in turn_starts:
            return True
    return False


def _find_latest_user_turn_bounds(
    ids_list: List[int], role_ids: Optional[Dict[str, Any]]
) -> Optional[Tuple[int, int, int, int]]:
    """
    Locate `(turn_start_pos, content_start_pos, turn_end_pos, probe_end_pos)` for the latest
    user turn in `ids_list`, or `None` if no chat-turn start marker is found.
    """
    if not role_ids or not ids_list:
        return None
    turn_start_ids: Set[int] = role_ids.get("turn_start_ids") or set()
    if not turn_start_ids:
        return None

    turn_end_ids: Set[int] = role_ids.get("turn_end_ids") or set()
    end_header_id = role_ids.get("end_header_id")
    user_ids: Set[int] = role_ids.get("user_ids") or set()
    assistant_ids: Set[int] = role_ids.get("assistant_ids") or set()

    n = len(ids_list)
    start_positions = [i for i, t in enumerate(ids_list) if t in turn_start_ids]
    if not start_positions:
        return None

    chosen_start: Optional[int] = None
    if user_ids:
        for pos in reversed(start_positions):
            if pos + 1 < n and ids_list[pos + 1] in user_ids:
                chosen_start = pos
                break
    if chosen_start is None:
        last_pos = start_positions[-1]
        if (
            len(start_positions) >= 2
            and last_pos + 1 < n
            and assistant_ids
            and ids_list[last_pos + 1] in assistant_ids
        ):
            chosen_start = start_positions[-2]
        else:
            chosen_start = last_pos

    content_start = chosen_start + 1
    if content_start < n and (
        ids_list[content_start] in user_ids or ids_list[content_start] in assistant_ids
    ):
        content_start += 1
    if end_header_id is not None and content_start < n and ids_list[content_start] == int(end_header_id):
        content_start += 1

    turn_end = n
    probe_end = n
    for j in range(chosen_start + 1, n):
        if ids_list[j] in turn_start_ids:
            probe_end = j
            if turn_end == n:
                turn_end = j
            break
        if turn_end == n and ids_list[j] in turn_end_ids:
            turn_end = j

    return chosen_start, min(content_start, turn_end), turn_end, probe_end


def extract_latest_user_probe_ids(
    token_ids: Sequence[int],
    role_ids: Optional[Dict[str, Any]],
    max_probe_tokens: Optional[int] = None,
) -> List[int]:
    """
    Extract only the latest `<|im_start|>user ...` turn from a multi-turn token sequence so
    thousands of prior technical KV tokens cannot dilute the Alidade register dial.
    """
    ids_list = [int(t) for t in token_ids]
    if not ids_list:
        return []
    bounds = _find_latest_user_turn_bounds(ids_list, role_ids)
    if bounds is None:
        if max_probe_tokens is not None and max_probe_tokens > 0 and len(ids_list) > max_probe_tokens:
            return ids_list[-int(max_probe_tokens) :]
        return ids_list

    turn_start, content_start, _turn_end, probe_end = bounds
    probe = ids_list[turn_start:probe_end]
    if max_probe_tokens is not None and max_probe_tokens > 0 and len(probe) > max_probe_tokens:
        header_len = max(0, min(content_start - turn_start, int(max_probe_tokens)))
        tail_len = int(max_probe_tokens) - header_len
        if tail_len > 0:
            probe = probe[:header_len] + probe[-tail_len:]
        else:
            probe = probe[-int(max_probe_tokens) :]
    return probe


def locate_latest_user_window(
    token_ids: Optional[Sequence[int]],
    seq_len: Optional[int] = None,
    latest_turn_window_tokens: int = 96,
    skip_prefix_positions: int = 2,
    role_ids: Optional[Dict[str, Any]] = None,
    special_token_ids: Optional[Set[int]] = None,
) -> Tuple[int, int, np.ndarray]:
    """
    Compute `(win_s, win_e, win_mask)` over a sequence of length `L`, isolating the trailing
    `latest_turn_window_tokens` content tokens of the latest user turn while excluding
    `skip_prefix_positions` attention sinks and `special_token_ids`.
    """
    if token_ids is not None:
        ids_list = [int(t) for t in token_ids]
        n = len(ids_list) if seq_len is None else min(len(ids_list), int(seq_len))
        ids_list = ids_list[:n]
    else:
        n = int(seq_len or 0)
        ids_list = []

    if n <= 0:
        return 0, 0, np.zeros((0,), dtype=bool)

    spec_ids: Set[int] = set(special_token_ids or set())
    if role_ids:
        spec_ids.update(role_ids.get("turn_start_ids") or set())
        spec_ids.update(role_ids.get("turn_end_ids") or set())
        if role_ids.get("end_header_id") is not None:
            spec_ids.add(int(role_ids["end_header_id"]))
        spec_ids.update(role_ids.get("special_ids") or set())

    win_k = max(1, int(latest_turn_window_tokens))
    skip_k = max(0, int(skip_prefix_positions))

    bounds = _find_latest_user_turn_bounds(ids_list, role_ids) if ids_list else None
    if bounds is not None:
        _turn_start, content_start, turn_end, _probe_end = bounds
        win_e = max(0, min(n, turn_end))
        win_s = max(content_start, win_e - win_k)
        # Preserve attention-sink skip at sequence start when the turn begins at pos 0
        if _turn_start == 0:
            win_s = max(win_s, min(skip_k, win_e))
    else:
        win_e = n
        win_s = max(min(skip_k, n), n - win_k)

    win_mask = np.zeros((n,), dtype=bool)
    for pos in range(win_s, win_e):
        if ids_list and ids_list[pos] in spec_ids:
            continue
        win_mask[pos] = True

    if not np.any(win_mask):
        # Fallback within [content_start_or_0, win_e) ignoring skip_k if prompt is ultra-short
        fb_start = bounds[1] if bounds is not None else 0
        fb_end = win_e if win_e > fb_start else n
        for pos in range(fb_start, fb_end):
            if ids_list and ids_list[pos] in spec_ids:
                continue
            win_mask[pos] = True
        if not np.any(win_mask) and ids_list:
            for pos in range(n):
                if ids_list[pos] not in spec_ids:
                    win_mask[pos] = True
        if np.any(win_mask):
            nz = np.flatnonzero(win_mask)
            win_s = int(nz[0])
            win_e = int(nz[-1]) + 1

    return int(win_s), int(win_e), win_mask


_FR_DIACRITICS = frozenset("àâäçéèêëîïôöùûüÿœæÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸŒÆ")
_FR_ELISION_RE = re.compile(
    r"\b(?:c'|l'|d'|qu'|j'|n'|s'il|s'est|jusqu'|lorsqu'|puisqu')",
    re.IGNORECASE,
)
_LATIN_WORD_RE = re.compile(r"[a-zàâäçéèêëîïôöùûüÿœæ]+", re.IGNORECASE)
_FR_FUNCTION_WORDS = frozenset(
    {
        "le", "la", "les", "des", "une", "est", "sont", "pour", "dans", "avec",
        "nous", "vous", "qui", "que", "mais", "pourquoi", "quand", "comment",
        "être", "avoir", "chez", "comme", "sans", "sous", "aux", "ce", "cette",
        "ces", "son", "sa", "ses", "mon", "ma", "mes", "au", "du", "ne", "pas",
        "très", "où", "par", "je", "tu", "il", "elle", "ils", "elles", "était",
        "été", "faire", "fait", "aussi", "tout", "tous", "après", "avant",
        "entre", "vers", "toujours", "jamais", "rien", "quelque", "plusieurs",
        "dont", "lorsque", "tandis",
    }
)
_EN_FUNCTION_WORDS = frozenset(
    {
        "the", "and", "that", "with", "for", "from", "why", "when", "what",
        "how", "this", "you", "your", "are", "have", "into", "about", "would",
        "could", "should", "was", "were", "been", "being", "their", "there",
        "these", "those", "which", "who", "whom", "where", "while", "after",
        "before", "between", "through", "during", "only", "just", "than",
        "then", "also", "some", "such", "more", "most", "very", "here",
        "does", "did", "can", "will",
    }
)


def detect_turn_language(text: str) -> str:
    """
    Deterministic script + function-word language router for Gearbox v2 (`zh | en | ja | fr | unknown`).
    """
    s = str(text or "")
    kana_count = 0
    cjk_count = 0
    latin_count = 0
    other_script_count = 0

    for ch in s:
        cp = ord(ch)
        if (0x3040 <= cp <= 0x309F) or (0x30A0 <= cp <= 0x30FF) or (0xFF66 <= cp <= 0xFF9F):
            kana_count += 1
        elif (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF):
            cjk_count += 1
        elif (
            (0x0041 <= cp <= 0x005A)
            or (0x0061 <= cp <= 0x007A)
            or (0x00C0 <= cp <= 0x024F and cp not in (0x00D7, 0x00F7))
        ):
            latin_count += 1
        elif (
            (0x0400 <= cp <= 0x04FF)
            or (0x0600 <= cp <= 0x06FF)
            or (0xAC00 <= cp <= 0xD7AF)
            or (0x1100 <= cp <= 0x11FF)
            or (0x3130 <= cp <= 0x318F)
            or (0x0900 <= cp <= 0x097F)
            or (0x0E00 <= cp <= 0x0E7F)
            or (0x0590 <= cp <= 0x05FF)
            or (0x0370 <= cp <= 0x03FF)
        ):
            other_script_count += 1

    total_alpha = kana_count + cjk_count + latin_count + other_script_count
    if total_alpha == 0:
        return "unknown"

    if kana_count >= 1 and ((kana_count + cjk_count) / total_alpha >= 0.2 or kana_count >= 2):
        return "ja"

    if other_script_count > 0 and (
        other_script_count >= max(latin_count, cjk_count, kana_count)
        or other_script_count > (latin_count + cjk_count + kana_count) * 0.3
    ):
        return "unknown"

    if kana_count == 0 and (cjk_count >= 2 or (cjk_count >= 1 and cjk_count >= latin_count * 0.25)):
        return "zh"

    if latin_count >= 3 and latin_count >= other_script_count * 2:
        fr_diacritic_count = sum(1 for ch in s if ch in _FR_DIACRITICS)
        fr_elision_hits = len(_FR_ELISION_RE.findall(s))
        words = [w.lower() for w in _LATIN_WORD_RE.findall(s)]
        fr_word_hits = sum(1 for w in words if w in _FR_FUNCTION_WORDS)
        en_word_hits = sum(1 for w in words if w in _EN_FUNCTION_WORDS)
        fr_score = fr_diacritic_count + 2 * fr_elision_hits + 2 * fr_word_hits
        en_score = 2 * en_word_hits
        return "fr" if (fr_score >= 2 and fr_score > en_score) else "en"

    return "unknown"


def extract_latest_user_text(prompt_or_messages: Union[str, Sequence[Mapping[str, str]]]) -> str:
    """Extract the latest user message text from a messages sequence or rendered chat prompt."""
    if not isinstance(prompt_or_messages, (str, bytes)) and isinstance(prompt_or_messages, Sequence):
        for item in reversed(prompt_or_messages):
            if isinstance(item, Mapping) and str(item.get("role", "")).strip().lower() == "user":
                return str(item.get("content", "")).strip()
        if len(prompt_or_messages) > 0 and isinstance(prompt_or_messages[-1], Mapping):
            return str(prompt_or_messages[-1].get("content", "")).strip()
        return ""

    s = str(prompt_or_messages or "")
    best_pos = -1
    best_marker = ""
    best_end = ""
    for start_tag, end_tag in (
        ("<|im_start|>user\n", "<|im_end|>"),
        ("<|start_header_id|>user<|end_header_id|>", "<|eot_id|>"),
        ("<start_of_turn>user\n", "<end_of_turn>"),
    ):
        idx = s.rfind(start_tag)
        if idx > best_pos:
            best_pos = idx
            best_marker = start_tag
            best_end = end_tag

    if best_pos >= 0:
        tail = s[best_pos + len(best_marker) :]
        end_idx = tail.find(best_end)
        if end_idx >= 0:
            tail = tail[:end_idx]
        return tail.strip()
    return s.strip()


def find_assistant_header_index(
    token_ids: Sequence[int],
    role_ids: Optional[Mapping[str, Any]],
) -> Optional[int]:
    """
    Locate the start index of the trailing assistant turn header (`<|im_start|>assistant`,
    `<|start_header_id|>assistant`, `<start_of_turn>model`) for turn-local pre-assistant splicing.
    """
    if not role_ids or not token_ids:
        return None
    ids = [int(t) for t in token_ids]
    n = len(ids)

    turn_start_ids: Set[int] = set(int(x) for x in (role_ids.get("turn_start_ids") or set()))
    if not turn_start_ids and role_ids.get("im_start_id") is not None:
        turn_start_ids.add(int(role_ids["im_start_id"]))
    if not turn_start_ids:
        return None

    assistant_ids: Set[int] = set(int(x) for x in (role_ids.get("assistant_ids") or set()))
    if not assistant_ids and role_ids.get("assistant_id") is not None:
        assistant_ids.add(int(role_ids["assistant_id"]))

    if assistant_ids:
        for pos in range(n - 2, -1, -1):
            if ids[pos] in turn_start_ids and ids[pos + 1] in assistant_ids:
                return pos
        return None

    for pos in range(n - 1, max(2, n - 16) - 1, -1):
        if ids[pos] in turn_start_ids:
            return pos
    return None


def _compute_dial_gate_batch(
    h_src_np: np.ndarray,
    *,
    expected_d_model: int,
    slice_prose_intent: "AlidadeDialSlice",
    slice_tech_intent: "AlidadeDialSlice",
    w_prose: np.ndarray,
    w_tech: np.ndarray,
    bias: float,
    temperature: float,
    gate_deadzone: float,
    latest_turn_window_tokens: int,
    skip_prefix_positions: int,
    owner_name: str,
    token_ids: Optional[Any] = None,
    role_ids: Optional[Dict[str, Any]] = None,
    tokenizer: Optional[Any] = None,
    special_token_ids: Optional[Set[int]] = None,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Shared batch register-dial gate computation for Alidade v1 and Gearbox v2."""
    h_arr = np.asarray(h_src_np, dtype=np.float32)
    if h_arr.ndim == 2:
        h_batch = h_arr[None, :, :]
    elif h_arr.ndim == 3:
        h_batch = h_arr
    else:
        raise ValueError(f"h_src_np must be 2D or 3D, got shape {h_arr.shape}.")

    bsz, seq_len, d_model = h_batch.shape
    if d_model != expected_d_model:
        raise ValueError(f"h_src_np d_model={d_model} != {owner_name} d_model={expected_d_model}.")

    eff_role_ids = (
        role_ids
        if role_ids is not None
        else (resolve_chat_role_token_ids(tokenizer) if tokenizer is not None else None)
    )
    eff_special = set(special_token_ids or set())
    if eff_role_ids:
        eff_special.update(eff_role_ids.get("special_ids") or set())

    rows_tids: List[Optional[Sequence[int]]] = [None] * bsz
    if token_ids is not None:
        if isinstance(token_ids, np.ndarray):
            if token_ids.ndim == 1:
                rows_tids = [token_ids.tolist()] * bsz
            elif token_ids.ndim == 2:
                rows_tids = [token_ids[i].tolist() for i in range(min(bsz, token_ids.shape[0]))]
        elif isinstance(token_ids, (list, tuple)):
            if len(token_ids) > 0 and isinstance(token_ids[0], (list, tuple, np.ndarray)):
                rows_tids = [list(token_ids[i]) if i < len(token_ids) else None for i in range(bsz)]
            else:
                rows_tids = [list(token_ids)] * bsz

    gates = np.zeros((bsz,), dtype=np.float32)
    details: List[Dict[str, Any]] = []
    for b in range(bsz):
        tids_b = rows_tids[b]
        win_s, win_e, win_mask = locate_latest_user_window(
            tids_b,
            seq_len=seq_len,
            latest_turn_window_tokens=latest_turn_window_tokens,
            skip_prefix_positions=skip_prefix_positions,
            role_ids=eff_role_ids,
            special_token_ids=eff_special,
        )
        if not np.any(win_mask):
            gates[b] = 0.0
            details.append({"win_s": win_s, "win_e": win_e, "n_valid": 0, "u": 0.0, "r": 0.0, "gate": 0.0})
            continue

        h_valid = h_batch[b][win_mask]
        f_p = np.mean(slice_prose_intent.encode_normalized(h_valid), axis=0)
        f_t = np.mean(slice_tech_intent.encode_normalized(h_valid), axis=0)
        u = float(f_p @ w_prose - f_t @ w_tech + bias)
        scaled = float(np.clip(u / temperature, -40.0, 40.0))
        r = 1.0 / (1.0 + math.exp(-scaled))
        g = r if r > gate_deadzone else 0.0
        gates[b] = float(g)
        details.append(
            {
                "win_s": win_s,
                "win_e": win_e,
                "n_valid": int(np.count_nonzero(win_mask)),
                "u": u,
                "r": float(r),
                "gate": float(g),
            }
        )
    return gates, details


@dataclass
class AlidadeDialSlice:
    """Read-only upstream register dial slice (`factor_name` in `'A'` prose / `'B'` tech)."""

    layer: int
    factor_name: str
    feature_indices: np.ndarray
    W_enc: np.ndarray
    b_enc: np.ndarray
    theta: np.ndarray
    ref_levels_p75: np.ndarray
    apply_b_dec_to_input: bool = False
    b_dec: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.layer = int(self.layer)
        if self.layer < 0:
            raise ValueError(f"AlidadeDialSlice.layer must be >= 0, got {self.layer}.")
        self.factor_name = str(self.factor_name or "").strip()
        if not self.factor_name:
            raise ValueError("AlidadeDialSlice.factor_name must be non-empty.")

        self.feature_indices = np.ascontiguousarray(self.feature_indices, dtype=np.int64).reshape(-1)
        k = int(self.feature_indices.shape[0])
        if k <= 0:
            raise ValueError(f"AlidadeDialSlice '{self.factor_name}' feature_indices must be non-empty.")
        if np.any(self.feature_indices < 0):
            raise ValueError(f"AlidadeDialSlice '{self.factor_name}' feature_indices must be >= 0.")

        self.W_enc = np.ascontiguousarray(self.W_enc, dtype=np.float32)
        if self.W_enc.ndim != 2 or self.W_enc.shape[0] != k or self.W_enc.shape[1] <= 0:
            raise ValueError(
                f"AlidadeDialSlice '{self.factor_name}' W_enc must have shape ({k}, d_model > 0), "
                f"got {self.W_enc.shape}."
            )
        d_model = int(self.W_enc.shape[1])

        self.b_enc = np.ascontiguousarray(self.b_enc, dtype=np.float32).reshape(-1)
        self.theta = np.ascontiguousarray(self.theta, dtype=np.float32).reshape(-1)
        self.ref_levels_p75 = np.ascontiguousarray(self.ref_levels_p75, dtype=np.float32).reshape(-1)
        for vec_name, vec in (
            ("b_enc", self.b_enc),
            ("theta", self.theta),
            ("ref_levels_p75", self.ref_levels_p75),
        ):
            if vec.shape != (k,):
                raise ValueError(
                    f"AlidadeDialSlice '{self.factor_name}' {vec_name} shape {vec.shape} != ({k},)."
                )
            _check_finite_array(vec, vec_name, owner=f"AlidadeDialSlice({self.factor_name})")
        _check_finite_array(self.W_enc, "W_enc", owner=f"AlidadeDialSlice({self.factor_name})")
        self.ref_levels_p75 = np.maximum(self.ref_levels_p75, 1e-4).astype(np.float32)

        self.apply_b_dec_to_input = bool(self.apply_b_dec_to_input)
        if self.b_dec is not None:
            b_dec_arr = np.ascontiguousarray(self.b_dec, dtype=np.float32).reshape(-1)
            if b_dec_arr.shape != (d_model,):
                raise ValueError(
                    f"AlidadeDialSlice '{self.factor_name}' b_dec shape {b_dec_arr.shape} != ({d_model},)."
                )
            _check_finite_array(b_dec_arr, "b_dec", owner=f"AlidadeDialSlice({self.factor_name})")
            self.b_dec = b_dec_arr
        elif self.apply_b_dec_to_input:
            raise ValueError(
                f"AlidadeDialSlice '{self.factor_name}' has apply_b_dec_to_input=True but b_dec is None."
            )

    @property
    def k(self) -> int:
        return int(self.feature_indices.shape[0])

    @property
    def d_model(self) -> int:
        return int(self.W_enc.shape[1])

    def encode_normalized(self, x_f32: np.ndarray) -> np.ndarray:
        """Encode hidden states into normalized clamped SAE activations in `[0.0, 3.0]`."""
        x_arr = np.asarray(x_f32, dtype=np.float32)
        x_in = (x_arr - self.b_dec) if (self.apply_b_dec_to_input and self.b_dec is not None) else x_arr
        pre = x_in @ self.W_enc.T + self.b_enc
        f = np.maximum(pre, 0.0) * (pre > self.theta).astype(np.float32)
        return np.clip(f / np.maximum(self.ref_levels_p75, 1e-4), 0.0, 3.0).astype(np.float32)


@dataclass
class AlidadeConsoleSlice:
    """Per-layer Alidade console de-shelling & sensitized prose slice (`L15/L18/L24`)."""

    layer: int
    pos_indices: np.ndarray
    W_enc_pos: np.ndarray
    b_enc_pos: np.ndarray
    W_dec_pos: np.ndarray
    theta_pos: np.ndarray
    band_width_pos: np.ndarray
    target_levels_pos: np.ndarray
    q85_neutral_pos: np.ndarray
    sensitivity_G_pos: np.ndarray
    neg_indices: np.ndarray
    W_enc_neg: np.ndarray
    b_enc_neg: np.ndarray
    W_dec_neg: np.ndarray
    theta_neg: np.ndarray
    band_width_neg: np.ndarray
    opening_anti_shell_dir: np.ndarray
    opening_dir_scale: float = 1.0
    apply_b_dec_to_input: bool = False
    b_dec: Optional[np.ndarray] = None
    d_content_guard: Optional[int] = None
    allow_pos_b_delta: bool = False

    def __post_init__(self) -> None:
        self.layer = int(self.layer)
        if self.layer < 0:
            raise ValueError(f"AlidadeConsoleSlice.layer must be >= 0, got {self.layer}.")

        self.pos_indices = np.ascontiguousarray(self.pos_indices, dtype=np.int64).reshape(-1)
        self.neg_indices = np.ascontiguousarray(self.neg_indices, dtype=np.int64).reshape(-1)
        if np.any(self.pos_indices < 0) or np.any(self.neg_indices < 0):
            raise ValueError(f"AlidadeConsoleSlice(L{self.layer}) feature indices must be >= 0.")

        self.W_enc_pos = np.ascontiguousarray(self.W_enc_pos, dtype=np.float32)
        self.W_dec_pos = np.ascontiguousarray(self.W_dec_pos, dtype=np.float32)
        self.W_enc_neg = np.ascontiguousarray(self.W_enc_neg, dtype=np.float32)
        self.W_dec_neg = np.ascontiguousarray(self.W_dec_neg, dtype=np.float32)
        self.opening_anti_shell_dir = np.ascontiguousarray(
            self.opening_anti_shell_dir, dtype=np.float32
        ).reshape(-1)

        d_model = 0
        if self.W_enc_pos.ndim == 2 and self.W_enc_pos.shape[1] > 0:
            d_model = int(self.W_enc_pos.shape[1])
        elif self.W_enc_neg.ndim == 2 and self.W_enc_neg.shape[1] > 0:
            d_model = int(self.W_enc_neg.shape[1])
        elif self.opening_anti_shell_dir.size > 0:
            d_model = int(self.opening_anti_shell_dir.shape[0])
        if d_model <= 0:
            raise ValueError(f"AlidadeConsoleSlice(L{self.layer}) could not infer d_model > 0.")

        m_pos = int(self.pos_indices.shape[0])
        if m_pos == 0:
            self.W_enc_pos = np.zeros((0, d_model), dtype=np.float32)
            self.W_dec_pos = np.zeros((d_model, 0), dtype=np.float32)
            self.b_enc_pos = np.zeros((0,), dtype=np.float32)
            self.theta_pos = np.zeros((0,), dtype=np.float32)
            self.band_width_pos = np.zeros((0,), dtype=np.float32)
            self.target_levels_pos = np.zeros((0,), dtype=np.float32)
            self.q85_neutral_pos = np.zeros((0,), dtype=np.float32)
            self.sensitivity_G_pos = np.zeros((0,), dtype=np.float32)
        else:
            if self.W_enc_pos.shape != (m_pos, d_model):
                raise ValueError(
                    f"AlidadeConsoleSlice(L{self.layer}) W_enc_pos {self.W_enc_pos.shape} != ({m_pos}, {d_model})."
                )
            if self.W_dec_pos.shape != (d_model, m_pos):
                raise ValueError(
                    f"AlidadeConsoleSlice(L{self.layer}) W_dec_pos {self.W_dec_pos.shape} != ({d_model}, {m_pos})."
                )
            _check_finite_array(self.W_enc_pos, "W_enc_pos", owner=f"AlidadeConsoleSlice(L{self.layer})")
            _check_finite_array(self.W_dec_pos, "W_dec_pos", owner=f"AlidadeConsoleSlice(L{self.layer})")
            self.b_enc_pos = np.ascontiguousarray(self.b_enc_pos, dtype=np.float32).reshape(-1)
            self.theta_pos = np.ascontiguousarray(self.theta_pos, dtype=np.float32).reshape(-1)
            self.band_width_pos = np.ascontiguousarray(self.band_width_pos, dtype=np.float32).reshape(-1)
            self.target_levels_pos = np.ascontiguousarray(
                self.target_levels_pos, dtype=np.float32
            ).reshape(-1)
            self.q85_neutral_pos = np.ascontiguousarray(self.q85_neutral_pos, dtype=np.float32).reshape(-1)
            self.sensitivity_G_pos = np.ascontiguousarray(
                self.sensitivity_G_pos, dtype=np.float32
            ).reshape(-1)
            for vec_name, vec in (
                ("b_enc_pos", self.b_enc_pos),
                ("theta_pos", self.theta_pos),
                ("band_width_pos", self.band_width_pos),
                ("target_levels_pos", self.target_levels_pos),
                ("q85_neutral_pos", self.q85_neutral_pos),
                ("sensitivity_G_pos", self.sensitivity_G_pos),
            ):
                if vec.shape != (m_pos,):
                    raise ValueError(
                        f"AlidadeConsoleSlice(L{self.layer}) {vec_name} {vec.shape} != ({m_pos},)."
                    )
                _check_finite_array(vec, vec_name, owner=f"AlidadeConsoleSlice(L{self.layer})")
            if np.any(self.sensitivity_G_pos < -1e-6):
                raise ValueError(
                    f"AlidadeConsoleSlice(L{self.layer}) sensitivity_G_pos must be >= 0, "
                    f"min={float(np.min(self.sensitivity_G_pos))}."
                )
            self.sensitivity_G_pos = np.maximum(self.sensitivity_G_pos, 0.0).astype(np.float32)

        m_neg = int(self.neg_indices.shape[0])
        if m_neg == 0:
            self.W_enc_neg = np.zeros((0, d_model), dtype=np.float32)
            self.W_dec_neg = np.zeros((d_model, 0), dtype=np.float32)
            self.b_enc_neg = np.zeros((0,), dtype=np.float32)
            self.theta_neg = np.zeros((0,), dtype=np.float32)
            self.band_width_neg = np.zeros((0,), dtype=np.float32)
        else:
            if self.W_enc_neg.shape != (m_neg, d_model):
                raise ValueError(
                    f"AlidadeConsoleSlice(L{self.layer}) W_enc_neg {self.W_enc_neg.shape} != ({m_neg}, {d_model})."
                )
            if self.W_dec_neg.shape != (d_model, m_neg):
                raise ValueError(
                    f"AlidadeConsoleSlice(L{self.layer}) W_dec_neg {self.W_dec_neg.shape} != ({d_model}, {m_neg})."
                )
            _check_finite_array(self.W_enc_neg, "W_enc_neg", owner=f"AlidadeConsoleSlice(L{self.layer})")
            _check_finite_array(self.W_dec_neg, "W_dec_neg", owner=f"AlidadeConsoleSlice(L{self.layer})")
            self.b_enc_neg = np.ascontiguousarray(self.b_enc_neg, dtype=np.float32).reshape(-1)
            self.theta_neg = np.ascontiguousarray(self.theta_neg, dtype=np.float32).reshape(-1)
            self.band_width_neg = np.ascontiguousarray(self.band_width_neg, dtype=np.float32).reshape(-1)
            for vec_name, vec in (
                ("b_enc_neg", self.b_enc_neg),
                ("theta_neg", self.theta_neg),
                ("band_width_neg", self.band_width_neg),
            ):
                if vec.shape != (m_neg,):
                    raise ValueError(
                        f"AlidadeConsoleSlice(L{self.layer}) {vec_name} {vec.shape} != ({m_neg},)."
                    )
                _check_finite_array(vec, vec_name, owner=f"AlidadeConsoleSlice(L{self.layer})")

        if self.opening_anti_shell_dir.shape != (d_model,):
            raise ValueError(
                f"AlidadeConsoleSlice(L{self.layer}) opening_anti_shell_dir "
                f"{self.opening_anti_shell_dir.shape} != ({d_model},)."
            )
        _check_finite_array(
            self.opening_anti_shell_dir,
            "opening_anti_shell_dir",
            owner=f"AlidadeConsoleSlice(L{self.layer})",
        )
        dir_norm = float(np.linalg.norm(self.opening_anti_shell_dir.astype(np.float64)))
        if dir_norm > 1e-6:
            self.opening_anti_shell_dir = (self.opening_anti_shell_dir / dir_norm).astype(np.float32)
        else:
            self.opening_anti_shell_dir = np.zeros((d_model,), dtype=np.float32)

        self.opening_dir_scale = float(self.opening_dir_scale)
        self.apply_b_dec_to_input = bool(self.apply_b_dec_to_input)
        self.allow_pos_b_delta = bool(self.allow_pos_b_delta)

        if self.b_dec is not None:
            b_dec_arr = np.ascontiguousarray(self.b_dec, dtype=np.float32).reshape(-1)
            if b_dec_arr.shape != (d_model,):
                raise ValueError(
                    f"AlidadeConsoleSlice(L{self.layer}) b_dec {b_dec_arr.shape} != ({d_model},)."
                )
            _check_finite_array(b_dec_arr, "b_dec", owner=f"AlidadeConsoleSlice(L{self.layer})")
            self.b_dec = b_dec_arr
        elif self.apply_b_dec_to_input:
            raise ValueError(
                f"AlidadeConsoleSlice(L{self.layer}) has apply_b_dec_to_input=True but b_dec is None."
            )

        if self.d_content_guard is not None:
            self.d_content_guard = int(self.d_content_guard)
            if self.d_content_guard <= 0:
                raise ValueError(
                    f"AlidadeConsoleSlice(L{self.layer}) d_content_guard must be > 0, "
                    f"got {self.d_content_guard}."
                )
            if m_neg > 0 and np.any(self.neg_indices >= self.d_content_guard):
                bad = self.neg_indices[self.neg_indices >= self.d_content_guard]
                raise ValueError(
                    f"AlidadeConsoleSlice(L{self.layer}) neg_indices {bad.tolist()[:8]} violate "
                    f"d_content_guard={self.d_content_guard}."
                )
            if not self.allow_pos_b_delta and m_pos > 0 and np.any(self.pos_indices >= self.d_content_guard):
                bad = self.pos_indices[self.pos_indices >= self.d_content_guard]
                raise ValueError(
                    f"AlidadeConsoleSlice(L{self.layer}) pos_indices {bad.tolist()[:8]} violate "
                    f"d_content_guard={self.d_content_guard} (allow_pos_b_delta=False)."
                )

    @property
    def d_model(self) -> int:
        return int(self.opening_anti_shell_dir.shape[0])

    @property
    def num_pos(self) -> int:
        return int(self.pos_indices.shape[0])

    @property
    def num_neg(self) -> int:
        return int(self.neg_indices.shape[0])


@dataclass
class AlidadeRuntimeConfig:
    """
    Declarative runtime configuration for upstream `invoker #018` Alidade Console BIOS Prose Clutch
    (`alidade_context_gated_register_furnace_v1`).
    """

    alidade_id: str = "qwen3_8b_alidade_v1"
    model_repo: str = "Qwen/Qwen3-8B"
    dial_layer: int = 12
    slice_prose_intent: Optional[AlidadeDialSlice] = None
    slice_tech_intent: Optional[AlidadeDialSlice] = None
    w_prose: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    w_tech: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    bias: float = 0.0
    temperature: float = 1.0
    gate_deadzone: float = 0.25
    latest_turn_window_tokens: int = 96
    skip_prefix_positions: int = 2
    console_slices: Dict[int, AlidadeConsoleSlice] = field(default_factory=dict)
    opening_window_steps: int = 24
    sensitization_kappa: float = 0.30
    alpha_pos: float = 0.35
    alpha_neg: float = 0.65
    opening_dir_gain: float = 0.0
    steady_register_floor: float = 0.0
    max_delta_ratio: float = 0.22
    clamp_mode: str = "group_b_threshold_band"
    p_clutch: Optional[np.ndarray] = None
    clutch_r0: float = 1.0
    clutch_manifold_band_ratio: float = 0.25

    def __post_init__(self) -> None:
        self.alidade_id = str(self.alidade_id or "").strip() or "qwen3_8b_alidade_v1"
        self.model_repo = str(self.model_repo or "").strip() or "Qwen/Qwen3-8B"
        self.dial_layer = int(self.dial_layer)
        if self.dial_layer < 0:
            raise ValueError(f"AlidadeRuntimeConfig.dial_layer must be >= 0, got {self.dial_layer}.")

        if self.slice_prose_intent is None or self.slice_tech_intent is None:
            raise ValueError(
                "AlidadeRuntimeConfig requires both slice_prose_intent and slice_tech_intent."
            )
        if self.slice_prose_intent.layer != self.dial_layer:
            raise ValueError(
                f"slice_prose_intent.layer ({self.slice_prose_intent.layer}) != dial_layer ({self.dial_layer})."
            )
        if self.slice_tech_intent.layer != self.dial_layer:
            raise ValueError(
                f"slice_tech_intent.layer ({self.slice_tech_intent.layer}) != dial_layer ({self.dial_layer})."
            )
        if self.slice_prose_intent.d_model != self.slice_tech_intent.d_model:
            raise ValueError(
                f"Alidade dial d_model mismatch: prose={self.slice_prose_intent.d_model}, "
                f"tech={self.slice_tech_intent.d_model}."
            )
        overlap = set(self.slice_prose_intent.feature_indices.tolist()) & set(
            self.slice_tech_intent.feature_indices.tolist()
        )
        if overlap:
            raise ValueError(
                f"Alidade dial prose and tech feature_indices must be strictly disjoint; "
                f"overlap={sorted(overlap)[:8]}"
            )
        d_model = self.slice_prose_intent.d_model

        self.w_prose = np.ascontiguousarray(self.w_prose, dtype=np.float32).reshape(-1)
        self.w_tech = np.ascontiguousarray(self.w_tech, dtype=np.float32).reshape(-1)
        if self.w_prose.shape != (self.slice_prose_intent.k,):
            raise ValueError(
                f"Alidade w_prose shape {self.w_prose.shape} != ({self.slice_prose_intent.k},)."
            )
        if self.w_tech.shape != (self.slice_tech_intent.k,):
            raise ValueError(
                f"Alidade w_tech shape {self.w_tech.shape} != ({self.slice_tech_intent.k},)."
            )
        _check_finite_array(self.w_prose, "w_prose", owner="AlidadeRuntimeConfig")
        _check_finite_array(self.w_tech, "w_tech", owner="AlidadeRuntimeConfig")
        if np.any(self.w_prose < 0.0):
            raise ValueError(f"Alidade w_prose must be >= 0.0, min={float(np.min(self.w_prose))}.")
        if np.any(self.w_tech < 0.0):
            raise ValueError(f"Alidade w_tech must be >= 0.0, min={float(np.min(self.w_tech))}.")

        self.bias = float(self.bias)
        if not math.isfinite(self.bias):
            raise ValueError("AlidadeRuntimeConfig.bias must be finite.")
        self.temperature = float(self.temperature)
        if not (math.isfinite(self.temperature) and self.temperature > 0.0):
            raise ValueError(f"AlidadeRuntimeConfig.temperature must be > 0, got {self.temperature}.")
        self.gate_deadzone = float(self.gate_deadzone)
        if not (0.0 <= self.gate_deadzone < 1.0):
            raise ValueError(
                f"AlidadeRuntimeConfig.gate_deadzone must be in [0.0, 1.0), got {self.gate_deadzone}."
            )
        self.latest_turn_window_tokens = int(self.latest_turn_window_tokens)
        if self.latest_turn_window_tokens <= 0:
            raise ValueError("AlidadeRuntimeConfig.latest_turn_window_tokens must be > 0.")
        self.skip_prefix_positions = int(self.skip_prefix_positions)
        if self.skip_prefix_positions < 0:
            raise ValueError("AlidadeRuntimeConfig.skip_prefix_positions must be >= 0.")

        self.opening_window_steps = int(self.opening_window_steps)
        if self.opening_window_steps <= 0:
            raise ValueError("AlidadeRuntimeConfig.opening_window_steps must be > 0.")
        self.sensitization_kappa = float(self.sensitization_kappa)
        if not (0.0 <= self.sensitization_kappa <= 1.0):
            raise ValueError(
                f"AlidadeRuntimeConfig.sensitization_kappa must be in [0.0, 1.0], "
                f"got {self.sensitization_kappa}."
            )
        self.alpha_pos = float(self.alpha_pos)
        if self.alpha_pos < 0.0:
            raise ValueError(f"AlidadeRuntimeConfig.alpha_pos must be >= 0.0, got {self.alpha_pos}.")
        self.alpha_neg = float(self.alpha_neg)
        if self.alpha_neg < 0.0:
            raise ValueError(f"AlidadeRuntimeConfig.alpha_neg must be >= 0.0, got {self.alpha_neg}.")
        self.opening_dir_gain = float(self.opening_dir_gain)
        if self.opening_dir_gain < 0.0:
            raise ValueError(
                f"AlidadeRuntimeConfig.opening_dir_gain must be >= 0.0, got {self.opening_dir_gain}."
            )
        self.steady_register_floor = float(self.steady_register_floor)
        if not (0.0 <= self.steady_register_floor <= 1.0):
            raise ValueError(
                f"AlidadeRuntimeConfig.steady_register_floor must be in [0.0, 1.0], "
                f"got {self.steady_register_floor}."
            )
        self.max_delta_ratio = float(self.max_delta_ratio)
        if not (0.0 < self.max_delta_ratio <= 1.0):
            raise ValueError(
                f"AlidadeRuntimeConfig.max_delta_ratio must be in (0.0, 1.0], got {self.max_delta_ratio}."
            )
        self.clamp_mode = validate_clamp_mode(self.clamp_mode, allow_legacy_v2_0=False)

        norm_console: Dict[int, AlidadeConsoleSlice] = {}
        for l_key, cs in (self.console_slices or {}).items():
            l_int = int(l_key)
            if cs.layer != l_int:
                raise ValueError(
                    f"Console slice key {l_int} mismatches AlidadeConsoleSlice.layer={cs.layer}."
                )
            if cs.d_model != d_model:
                raise ValueError(
                    f"Console slice L{l_int} d_model={cs.d_model} != dial d_model={d_model}."
                )
            norm_console[l_int] = cs
        self.console_slices = dict(sorted(norm_console.items()))

        if self.p_clutch is not None:
            p_arr = np.ascontiguousarray(self.p_clutch, dtype=np.float32)
            if p_arr.ndim != 2 or p_arr.shape[0] <= 0 or p_arr.shape[1] != d_model:
                raise ValueError(
                    f"Alidade p_clutch must have shape (K_soft > 0, {d_model}), got {p_arr.shape}."
                )
            _check_finite_array(p_arr, "p_clutch", owner="AlidadeRuntimeConfig")
            self.p_clutch = p_arr

        self.clutch_r0 = float(self.clutch_r0)
        if not (math.isfinite(self.clutch_r0) and self.clutch_r0 > 0.0):
            raise ValueError(f"AlidadeRuntimeConfig.clutch_r0 must be > 0, got {self.clutch_r0}.")
        self.clutch_manifold_band_ratio = float(self.clutch_manifold_band_ratio)
        if self.clutch_manifold_band_ratio < 0.0:
            raise ValueError(
                f"AlidadeRuntimeConfig.clutch_manifold_band_ratio must be >= 0.0, "
                f"got {self.clutch_manifold_band_ratio}."
            )

    @property
    def d_model(self) -> int:
        return self.slice_prose_intent.d_model

    def compute_gate_batch(
        self,
        h_src_np: np.ndarray,
        token_ids: Optional[Any] = None,
        *,
        role_ids: Optional[Dict[str, Any]] = None,
        tokenizer: Optional[Any] = None,
        special_token_ids: Optional[Set[int]] = None,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Compute per-row Alidade gate values `g in [0.0, 1.0]` and window metadata from raw
        `dial_layer` hidden states `h_src_np` (`[L, D]` or `[B, L, D]`).
        """
        assert self.slice_prose_intent is not None and self.slice_tech_intent is not None
        return _compute_dial_gate_batch(
            h_src_np,
            expected_d_model=self.d_model,
            slice_prose_intent=self.slice_prose_intent,
            slice_tech_intent=self.slice_tech_intent,
            w_prose=self.w_prose,
            w_tech=self.w_tech,
            bias=self.bias,
            temperature=self.temperature,
            gate_deadzone=self.gate_deadzone,
            latest_turn_window_tokens=self.latest_turn_window_tokens,
            skip_prefix_positions=self.skip_prefix_positions,
            owner_name="Alidade",
            token_ids=token_ids,
            role_ids=role_ids,
            tokenizer=tokenizer,
            special_token_ids=special_token_ids,
        )

    def compute_gate(
        self,
        h_src_np: np.ndarray,
        token_ids: Optional[Any] = None,
        *,
        role_ids: Optional[Dict[str, Any]] = None,
        tokenizer: Optional[Any] = None,
        special_token_ids: Optional[Set[int]] = None,
    ) -> Union[float, np.ndarray]:
        """Compute scalar gate `float` (for 2D or batch-1 input) or 1D `np.ndarray` (for `B > 1`)."""
        h_arr = np.asarray(h_src_np, dtype=np.float32)
        gates, _ = self.compute_gate_batch(
            h_arr,
            token_ids=token_ids,
            role_ids=role_ids,
            tokenizer=tokenizer,
            special_token_ids=special_token_ids,
        )
        if h_arr.ndim == 2 or gates.shape[0] == 1:
            return float(gates[0])
        return gates


def compute_alidade_opening_weight(
    step: int,
    opening_window_steps: int,
    steady_register_floor: float,
) -> float:
    """Cosine-tapered opening-window weight collapsing to `steady_register_floor` after window."""
    if opening_window_steps > 0 and step < opening_window_steps:
        cos_w = 0.5 * (1.0 + math.cos(math.pi * float(step) / float(opening_window_steps)))
        return float(steady_register_floor + (1.0 - steady_register_floor) * cos_w)
    return float(steady_register_floor)


def compute_alidade_console_delta_np(
    x_last_f32: np.ndarray,
    cs: AlidadeConsoleSlice,
    alidade: AlidadeRuntimeConfig,
    eff_g: float,
    step: int,
    non_spec_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Pure-NumPy reference for Alidade console residual modulation on last token(s) `x_last_f32`.
    Shared across unit tests to verify `< 1e-5` parity on MLX & Torch backends.
    """
    x_arr = np.asarray(x_last_f32, dtype=np.float32)
    if eff_g <= 0.0:
        return np.zeros_like(x_arr, dtype=np.float32)

    x_in = (x_arr - cs.b_dec) if (cs.apply_b_dec_to_input and cs.b_dec is not None) else x_arr
    d_console: Optional[np.ndarray] = None

    # 1. Negative suppression
    eff_alpha_neg = float(alidade.alpha_neg) * float(eff_g)
    if cs.num_neg > 0 and eff_alpha_neg > 0.0:
        pre_neg = x_in @ cs.W_enc_neg.T + cs.b_enc_neg
        f_neg = np.maximum(pre_neg, 0.0) * (pre_neg > cs.theta_neg).astype(np.float32)
        active_neg = f_neg > 0.0
        active_scale = min(eff_alpha_neg, 1.0)
        if alidade.clamp_mode == "group_a_active_only" or eff_alpha_neg <= 1.0:
            delta_f_neg = np.where(active_neg, -active_scale * f_neg, 0.0).astype(np.float32)
        else:
            bw_neg = np.maximum(cs.band_width_neg, 1e-6)
            in_band_neg = (~active_neg) & (pre_neg >= (cs.theta_neg - bw_neg)) & (pre_neg <= cs.theta_neg)
            band_coef = min(max(eff_alpha_neg - 1.0, 0.0), 1.0)
            band_atten = -band_coef * np.maximum(pre_neg, 0.0)
            delta_f_neg = np.where(
                active_neg,
                -1.0 * f_neg,
                np.where(in_band_neg, band_atten, 0.0),
            ).astype(np.float32)
        d_console = (delta_f_neg @ cs.W_dec_neg.T).astype(np.float32)

    # 2. Positive prose sensitization
    eff_alpha_pos = float(alidade.alpha_pos) * float(eff_g)
    if cs.num_pos > 0 and eff_alpha_pos > 0.0:
        pre_pos = x_in @ cs.W_enc_pos.T + cs.b_enc_pos
        theta_eff = cs.theta_pos - float(alidade.sensitization_kappa) * float(eff_g) * cs.sensitivity_G_pos
        sensitized_active = pre_pos > theta_eff
        boost = eff_alpha_pos * cs.target_levels_pos
        if alidade.clamp_mode == "group_a_active_only":
            delta_f_pos = np.where(sensitized_active, boost, 0.0).astype(np.float32)
        else:
            bw_pos = np.maximum(cs.band_width_pos, 1e-6)
            in_band_pos = (
                (~sensitized_active) & (pre_pos >= (theta_eff - bw_pos)) & (pre_pos <= theta_eff)
            )
            band_pos = np.clip((pre_pos - (theta_eff - bw_pos)) / bw_pos, 0.0, 1.0)
            soft_floor = boost * (0.25 + 0.75 * band_pos)
            delta_f_pos = np.where(
                sensitized_active,
                boost,
                np.where(in_band_pos, soft_floor, 0.0),
            ).astype(np.float32)
        d_pos = (delta_f_pos @ cs.W_dec_pos.T).astype(np.float32)
        d_console = d_pos if d_console is None else (d_console + d_pos)

    # 3. Opening-window trajectory
    w_open = compute_alidade_opening_weight(
        step, alidade.opening_window_steps, alidade.steady_register_floor
    )
    eff_open_gain = float(alidade.opening_dir_gain) * float(cs.opening_dir_scale) * float(w_open)
    if eff_open_gain > 0.0 and np.any(cs.opening_anti_shell_dir != 0.0):
        d_open = (eff_open_gain * cs.opening_anti_shell_dir).astype(np.float32)
        d_console = d_open if d_console is None else (d_console + d_open)

    if d_console is None:
        return np.zeros_like(x_arr, dtype=np.float32)

    if non_spec_mask is not None:
        d_console = d_console * np.asarray(non_spec_mask, dtype=np.float32)

    # 4. L2 norm cap by alidade.max_delta_ratio
    norm_x = np.linalg.norm(x_arr, ord=2, axis=-1, keepdims=True)
    norm_dc = np.linalg.norm(d_console, ord=2, axis=-1, keepdims=True)
    scale = np.where(
        norm_dc > float(alidade.max_delta_ratio) * norm_x,
        (float(alidade.max_delta_ratio) * norm_x) / np.maximum(norm_dc, 1e-12),
        1.0,
    )
    return (d_console * scale).astype(np.float32)


def compute_alidade_prefix_layout(
    config: Optional["CartridgeRuntimeConfig"],
    logic_coeff: Optional[float] = None,
    alidade_gate_g: Optional[float] = None,
) -> Tuple[int, int]:
    """Return `(num_clutch_tokens, num_logic_tokens)` to prepend at L0."""
    if config is None:
        return 0, 0
    num_clutch = 0
    if (
        config.alidade is not None
        and config.alidade_enabled
        and config.alidade_enable_clutch
        and config.alidade.p_clutch is not None
        and alidade_gate_g is not None
        and float(alidade_gate_g) > 0.0
    ):
        num_clutch = int(config.alidade.p_clutch.shape[0])

    num_logic = 0
    l_coeff = config.logic_coeff if logic_coeff is None else float(logic_coeff)
    if config.logic_prompt is not None and l_coeff > 0.0:
        num_logic = int(config.logic_prompt.shape[0])

    return num_clutch, num_logic


def default_alidade_telemetry(enabled: bool = False) -> Dict[str, Any]:
    """Return canonical initial Alidade telemetry dictionary."""
    return {
        "enabled": bool(enabled),
        "gate_g": 0.0,
        "chat_turn_detected": False,
        "clutch_attached": False,
        "console_active": False,
        "console_scale": 0.0,
        "decode_step": 0,
        "console_steps": 0,
        "short_circuited": False,
    }


class AlidadeProbeStop(Exception):
    """Internal control-flow sentinel to abort forward passes immediately after Alidade `dial_layer`."""


def resolve_alidade_runtime_flags(
    config: "CartridgeRuntimeConfig",
    gate_g: Optional[float],
    *,
    chat_detected: bool = False,
    short_circuited: bool = False,
) -> Dict[str, Any]:
    """
    Compute shared Alidade runtime flags (`clutch_active`, `console_active`, `console_scale`,
    `eff_g`, and initial `telemetry`) identically for MLX and PyTorch backends.
    """
    alidade = config.alidade
    if alidade is None or not config.alidade_enabled:
        return {
            "active": False,
            "gate_latched": True,
            "gate_g": 0.0,
            "clutch_active": False,
            "console_active": False,
            "console_scale": 0.0,
            "eff_g": 0.0,
            "telemetry": default_alidade_telemetry(enabled=False),
        }

    tel = default_alidade_telemetry(enabled=True)
    tel["chat_turn_detected"] = bool(chat_detected)
    tel["short_circuited"] = bool(short_circuited)

    if gate_g is None:
        return {
            "active": True,
            "gate_latched": False,
            "gate_g": 0.0,
            "clutch_active": False,
            "console_active": False,
            "console_scale": 0.0,
            "eff_g": 0.0,
            "telemetry": tel,
        }

    g_val = float(gate_g)
    clutch_active = bool(
        g_val > 0.0 and config.alidade_enable_clutch and alidade.p_clutch is not None
    )
    raw_scale = float(config.alidade_clutch_console_scale) if clutch_active else 1.0
    console_active = bool(g_val > 0.0 and ((not clutch_active) or raw_scale > 0.0))
    console_scale = raw_scale if console_active else (raw_scale if clutch_active else 0.0)
    eff_g = (g_val * raw_scale) if console_active else 0.0

    tel["gate_g"] = g_val
    tel["clutch_attached"] = clutch_active
    tel["console_active"] = console_active
    tel["console_scale"] = float(console_scale)

    return {
        "active": True,
        "gate_latched": True,
        "gate_g": g_val,
        "clutch_active": clutch_active,
        "console_active": console_active,
        "console_scale": float(console_scale),
        "eff_g": float(eff_g),
        "telemetry": tel,
    }


def _resolve_alidade_safetensors_path(path: str, prefix: str = "qwen3_8b_alidade_v1") -> str:
    if os.path.isfile(path):
        return path
    if os.path.isdir(path):
        preferred = os.path.join(path, f"{prefix}.safetensors")
        if os.path.isfile(preferred):
            return preferred
        cands = sorted(
            os.path.join(path, fname)
            for fname in os.listdir(path)
            if fname.endswith(".safetensors") and "alidade" in fname.lower()
        )
        if len(cands) == 1:
            return cands[0]
        all_st = sorted(
            os.path.join(path, fname)
            for fname in os.listdir(path)
            if fname.endswith(".safetensors")
        )
        if len(all_st) == 1:
            return all_st[0]
        if len(cands) > 1:
            raise ValueError(f"Ambiguous Alidade .safetensors files in '{path}': {cands}")
        raise FileNotFoundError(f"No Alidade .safetensors asset found in directory '{path}'.")
    raise FileNotFoundError(f"Alidade furnace path not found: {path}")


def _read_alidade_config_metadata(path: str) -> Dict[str, Any]:
    stem, _ = os.path.splitext(path)
    cfg_path = f"{stem}_config.json"
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Alidade config '{cfg_path}' must be a JSON object.")
        return data
    try:
        with safe_open(path, framework="numpy") as f:
            meta = f.metadata()
        if isinstance(meta, dict) and meta.get("alidade_config"):
            raw = meta["alidade_config"]
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(parsed, dict):
                return parsed
    except Exception:
        pass
    return {}


def load_alidade_furnace_safetensors(
    path: str,
    prefix: str = "qwen3_8b_alidade_v1",
) -> AlidadeRuntimeConfig:
    """
    Load an upstream `invoker #018` Alidade BIOS furnace (`.safetensors` + `_config.json` or
    `alidade_config` header metadata) from a file or directory.
    """
    st_path = _resolve_alidade_safetensors_path(path, prefix=prefix)
    tensors = _load_bridge_raw_tensors(st_path)
    cfg = _read_alidade_config_metadata(st_path)

    fmt = cfg.get("format")
    if fmt is not None and str(fmt).strip() != ALIDADE_FORMAT_ID:
        raise ValueError(
            f"Unsupported Alidade format '{fmt}' in '{st_path}'; expected '{ALIDADE_FORMAT_ID}'."
        )

    dial_sec = cfg.get("dial") if isinstance(cfg.get("dial"), dict) else {}
    console_sec = cfg.get("console") if isinstance(cfg.get("console"), dict) else {}
    clutch_sec = cfg.get("clutch") if isinstance(cfg.get("clutch"), dict) else {}

    dial_layer_raw = _pick_first_non_none(cfg.get("dial_layer"), dial_sec.get("layer"), 12)
    dial_layer = int(dial_layer_raw)

    prose_sec = dial_sec.get("prose") if isinstance(dial_sec.get("prose"), dict) else {}
    tech_sec = dial_sec.get("tech") if isinstance(dial_sec.get("tech"), dict) else {}
    prose_apply_b_dec = bool(
        _pick_first_non_none(
            prose_sec.get("apply_b_dec_to_input"),
            dial_sec.get("prose_apply_b_dec_to_input"),
            dial_sec.get("apply_b_dec_to_input"),
            cfg.get("apply_b_dec_to_input"),
            False,
        )
    )
    tech_apply_b_dec = bool(
        _pick_first_non_none(
            tech_sec.get("apply_b_dec_to_input"),
            dial_sec.get("tech_apply_b_dec_to_input"),
            dial_sec.get("apply_b_dec_to_input"),
            cfg.get("apply_b_dec_to_input"),
            False,
        )
    )

    slice_prose = AlidadeDialSlice(
        layer=dial_layer,
        factor_name="A",
        feature_indices=np.ascontiguousarray(tensors["dial_prose_feature_indices"], dtype=np.int64),
        W_enc=np.ascontiguousarray(tensors["dial_prose_W_enc"], dtype=np.float32),
        b_enc=np.ascontiguousarray(tensors["dial_prose_b_enc"], dtype=np.float32),
        theta=np.ascontiguousarray(tensors["dial_prose_theta"], dtype=np.float32),
        ref_levels_p75=np.ascontiguousarray(tensors["dial_prose_ref_levels_p75"], dtype=np.float32),
        apply_b_dec_to_input=prose_apply_b_dec,
        b_dec=(
            np.ascontiguousarray(tensors["dial_prose_b_dec"], dtype=np.float32)
            if "dial_prose_b_dec" in tensors
            else None
        ),
    )
    slice_tech = AlidadeDialSlice(
        layer=dial_layer,
        factor_name="B",
        feature_indices=np.ascontiguousarray(tensors["dial_tech_feature_indices"], dtype=np.int64),
        W_enc=np.ascontiguousarray(tensors["dial_tech_W_enc"], dtype=np.float32),
        b_enc=np.ascontiguousarray(tensors["dial_tech_b_enc"], dtype=np.float32),
        theta=np.ascontiguousarray(tensors["dial_tech_theta"], dtype=np.float32),
        ref_levels_p75=np.ascontiguousarray(tensors["dial_tech_ref_levels_p75"], dtype=np.float32),
        apply_b_dec_to_input=tech_apply_b_dec,
        b_dec=(
            np.ascontiguousarray(tensors["dial_tech_b_dec"], dtype=np.float32)
            if "dial_tech_b_dec" in tensors
            else None
        ),
    )

    # Discover console layer indices from config or tensor keys
    raw_layers = _pick_first_non_none(cfg.get("console_layers"), console_sec.get("layers"))
    if raw_layers is not None:
        console_layer_ids = sorted(int(x) for x in raw_layers)
    else:
        discovered: Set[int] = set()
        for k in tensors.keys():
            m = re.match(r"^L(\d+)_(?:pos_indices|neg_indices|opening_anti_shell_dir)$", k)
            if m:
                discovered.add(int(m.group(1)))
        console_layer_ids = sorted(discovered)

    per_layer_cfg = (
        console_sec.get("per_layer")
        if isinstance(console_sec.get("per_layer"), dict)
        else (cfg.get("console_slices") if isinstance(cfg.get("console_slices"), dict) else {})
    )
    default_console_apply_b_dec = _pick_first_non_none(
        console_sec.get("apply_b_dec_to_input"), cfg.get("apply_b_dec_to_input"), False
    )
    default_d_content_guard = _pick_first_non_none(
        console_sec.get("d_content_guard"), cfg.get("d_content_guard")
    )
    default_allow_pos_b_delta = _pick_first_non_none(
        console_sec.get("allow_pos_b_delta"), cfg.get("allow_pos_b_delta"), False
    )

    console_slices: Dict[int, AlidadeConsoleSlice] = {}
    for l_idx in console_layer_ids:
        lp = f"L{l_idx}"
        l_meta = (
            per_layer_cfg.get(str(l_idx))
            if isinstance(per_layer_cfg.get(str(l_idx)), dict)
            else (per_layer_cfg.get(l_idx) if isinstance(per_layer_cfg.get(l_idx), dict) else {})
        )
        d_model = slice_prose.d_model
        pos_idx = (
            np.ascontiguousarray(tensors[f"{lp}_pos_indices"], dtype=np.int64)
            if f"{lp}_pos_indices" in tensors
            else np.zeros((0,), dtype=np.int64)
        )
        m_pos = int(pos_idx.shape[0])
        neg_idx = (
            np.ascontiguousarray(tensors[f"{lp}_neg_indices"], dtype=np.int64)
            if f"{lp}_neg_indices" in tensors
            else np.zeros((0,), dtype=np.int64)
        )
        m_neg = int(neg_idx.shape[0])

        cs = AlidadeConsoleSlice(
            layer=l_idx,
            pos_indices=pos_idx,
            W_enc_pos=(
                tensors[f"{lp}_W_enc_pos"]
                if f"{lp}_W_enc_pos" in tensors
                else np.zeros((m_pos, d_model), dtype=np.float32)
            ),
            b_enc_pos=(
                tensors[f"{lp}_b_enc_pos"]
                if f"{lp}_b_enc_pos" in tensors
                else np.zeros((m_pos,), dtype=np.float32)
            ),
            W_dec_pos=(
                tensors[f"{lp}_W_dec_pos"]
                if f"{lp}_W_dec_pos" in tensors
                else np.zeros((d_model, m_pos), dtype=np.float32)
            ),
            theta_pos=(
                tensors[f"{lp}_theta_pos"]
                if f"{lp}_theta_pos" in tensors
                else np.zeros((m_pos,), dtype=np.float32)
            ),
            band_width_pos=(
                tensors[f"{lp}_band_width_pos"]
                if f"{lp}_band_width_pos" in tensors
                else np.full((m_pos,), 0.05, dtype=np.float32)
            ),
            target_levels_pos=(
                tensors[f"{lp}_target_levels_pos"]
                if f"{lp}_target_levels_pos" in tensors
                else np.ones((m_pos,), dtype=np.float32)
            ),
            q85_neutral_pos=(
                tensors[f"{lp}_q85_neutral_pos"]
                if f"{lp}_q85_neutral_pos" in tensors
                else np.zeros((m_pos,), dtype=np.float32)
            ),
            sensitivity_G_pos=(
                tensors[f"{lp}_sensitivity_G_pos"]
                if f"{lp}_sensitivity_G_pos" in tensors
                else np.zeros((m_pos,), dtype=np.float32)
            ),
            neg_indices=neg_idx,
            W_enc_neg=(
                tensors[f"{lp}_W_enc_neg"]
                if f"{lp}_W_enc_neg" in tensors
                else np.zeros((m_neg, d_model), dtype=np.float32)
            ),
            b_enc_neg=(
                tensors[f"{lp}_b_enc_neg"]
                if f"{lp}_b_enc_neg" in tensors
                else np.zeros((m_neg,), dtype=np.float32)
            ),
            W_dec_neg=(
                tensors[f"{lp}_W_dec_neg"]
                if f"{lp}_W_dec_neg" in tensors
                else np.zeros((d_model, m_neg), dtype=np.float32)
            ),
            theta_neg=(
                tensors[f"{lp}_theta_neg"]
                if f"{lp}_theta_neg" in tensors
                else np.zeros((m_neg,), dtype=np.float32)
            ),
            band_width_neg=(
                tensors[f"{lp}_band_width_neg"]
                if f"{lp}_band_width_neg" in tensors
                else np.full((m_neg,), 0.05, dtype=np.float32)
            ),
            opening_anti_shell_dir=(
                tensors[f"{lp}_opening_anti_shell_dir"]
                if f"{lp}_opening_anti_shell_dir" in tensors
                else np.zeros((d_model,), dtype=np.float32)
            ),
            opening_dir_scale=float(_pick_first_non_none(l_meta.get("opening_dir_scale"), 1.0)),
            apply_b_dec_to_input=bool(
                _pick_first_non_none(l_meta.get("apply_b_dec_to_input"), default_console_apply_b_dec)
            ),
            b_dec=(
                np.ascontiguousarray(tensors[f"{lp}_b_dec"], dtype=np.float32)
                if f"{lp}_b_dec" in tensors
                else None
            ),
            d_content_guard=_pick_first_non_none(
                l_meta.get("d_content_guard"), default_d_content_guard
            ),
            allow_pos_b_delta=bool(
                _pick_first_non_none(l_meta.get("allow_pos_b_delta"), default_allow_pos_b_delta)
            ),
        )
        console_slices[l_idx] = cs

    stem_name = os.path.splitext(os.path.basename(st_path))[0]
    p_clutch = (
        np.ascontiguousarray(tensors["clutch_p_soft"], dtype=np.float32)
        if "clutch_p_soft" in tensors and tensors["clutch_p_soft"].size > 0
        else None
    )

    return AlidadeRuntimeConfig(
        alidade_id=str(_pick_first_non_none(cfg.get("alidade_id"), stem_name)),
        model_repo=str(_pick_first_non_none(cfg.get("model_repo"), cfg.get("base_model"), "Qwen/Qwen3-8B")),
        dial_layer=dial_layer,
        slice_prose_intent=slice_prose,
        slice_tech_intent=slice_tech,
        w_prose=np.ascontiguousarray(tensors["dial_w_prose"], dtype=np.float32),
        w_tech=np.ascontiguousarray(tensors["dial_w_tech"], dtype=np.float32),
        bias=float(_pick_first_non_none(dial_sec.get("bias"), cfg.get("bias"), 0.0)),
        temperature=float(
            _pick_first_non_none(dial_sec.get("temperature"), cfg.get("temperature"), 1.0)
        ),
        gate_deadzone=float(
            _pick_first_non_none(dial_sec.get("gate_deadzone"), cfg.get("gate_deadzone"), 0.25)
        ),
        latest_turn_window_tokens=int(
            _pick_first_non_none(
                dial_sec.get("latest_turn_window_tokens"), cfg.get("latest_turn_window_tokens"), 96
            )
        ),
        skip_prefix_positions=int(
            _pick_first_non_none(
                dial_sec.get("skip_prefix_positions"), cfg.get("skip_prefix_positions"), 2
            )
        ),
        console_slices=console_slices,
        opening_window_steps=int(
            _pick_first_non_none(
                console_sec.get("opening_window_steps"), cfg.get("opening_window_steps"), 24
            )
        ),
        sensitization_kappa=float(
            _pick_first_non_none(
                console_sec.get("sensitization_kappa"), cfg.get("sensitization_kappa"), 0.30
            )
        ),
        alpha_pos=float(_pick_first_non_none(console_sec.get("alpha_pos"), cfg.get("alpha_pos"), 0.35)),
        alpha_neg=float(_pick_first_non_none(console_sec.get("alpha_neg"), cfg.get("alpha_neg"), 0.65)),
        opening_dir_gain=float(
            _pick_first_non_none(console_sec.get("opening_dir_gain"), cfg.get("opening_dir_gain"), 0.0)
        ),
        steady_register_floor=float(
            _pick_first_non_none(
                console_sec.get("steady_register_floor"), cfg.get("steady_register_floor"), 0.0
            )
        ),
        max_delta_ratio=float(
            _pick_first_non_none(console_sec.get("max_delta_ratio"), cfg.get("max_delta_ratio"), 0.22)
        ),
        clamp_mode=str(
            _pick_first_non_none(
                console_sec.get("clamp_mode"), cfg.get("clamp_mode"), "group_b_threshold_band"
            )
        ),
        p_clutch=p_clutch,
        clutch_r0=float(_pick_first_non_none(clutch_sec.get("r0"), cfg.get("clutch_r0"), 1.0)),
        clutch_manifold_band_ratio=float(
            _pick_first_non_none(
                clutch_sec.get("manifold_band_ratio"), cfg.get("clutch_manifold_band_ratio"), 0.25
            )
        ),
    )


def save_alidade_furnace_safetensors(
    path: str,
    config: AlidadeRuntimeConfig,
) -> Tuple[str, str]:
    """
    Serialize an `AlidadeRuntimeConfig` into upstream-compatible
    `alidade_context_gated_register_furnace_v1` `.safetensors` + `<stem>_config.json`.
    """
    if os.path.isdir(path) or not path.endswith(".safetensors"):
        os.makedirs(path, exist_ok=True)
        out_st_path = os.path.join(path, f"{config.alidade_id}.safetensors")
    else:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        out_st_path = path

    sp = config.slice_prose_intent
    st = config.slice_tech_intent
    assert sp is not None and st is not None

    tensors: Dict[str, np.ndarray] = {
        "dial_prose_feature_indices": np.ascontiguousarray(sp.feature_indices, dtype=np.int64),
        "dial_prose_W_enc": np.ascontiguousarray(sp.W_enc, dtype=np.float32),
        "dial_prose_b_enc": np.ascontiguousarray(sp.b_enc, dtype=np.float32),
        "dial_prose_theta": np.ascontiguousarray(sp.theta, dtype=np.float32),
        "dial_prose_ref_levels_p75": np.ascontiguousarray(sp.ref_levels_p75, dtype=np.float32),
        "dial_tech_feature_indices": np.ascontiguousarray(st.feature_indices, dtype=np.int64),
        "dial_tech_W_enc": np.ascontiguousarray(st.W_enc, dtype=np.float32),
        "dial_tech_b_enc": np.ascontiguousarray(st.b_enc, dtype=np.float32),
        "dial_tech_theta": np.ascontiguousarray(st.theta, dtype=np.float32),
        "dial_tech_ref_levels_p75": np.ascontiguousarray(st.ref_levels_p75, dtype=np.float32),
        "dial_w_prose": np.ascontiguousarray(config.w_prose, dtype=np.float32),
        "dial_w_tech": np.ascontiguousarray(config.w_tech, dtype=np.float32),
    }
    if sp.b_dec is not None:
        tensors["dial_prose_b_dec"] = np.ascontiguousarray(sp.b_dec, dtype=np.float32)
    if st.b_dec is not None:
        tensors["dial_tech_b_dec"] = np.ascontiguousarray(st.b_dec, dtype=np.float32)

    per_layer_cfg: Dict[str, Any] = {}
    for l_idx, cs in sorted(config.console_slices.items()):
        lp = f"L{l_idx}"
        tensors[f"{lp}_pos_indices"] = np.ascontiguousarray(cs.pos_indices, dtype=np.int64)
        tensors[f"{lp}_W_enc_pos"] = np.ascontiguousarray(cs.W_enc_pos, dtype=np.float32)
        tensors[f"{lp}_b_enc_pos"] = np.ascontiguousarray(cs.b_enc_pos, dtype=np.float32)
        tensors[f"{lp}_W_dec_pos"] = np.ascontiguousarray(cs.W_dec_pos, dtype=np.float32)
        tensors[f"{lp}_theta_pos"] = np.ascontiguousarray(cs.theta_pos, dtype=np.float32)
        tensors[f"{lp}_band_width_pos"] = np.ascontiguousarray(cs.band_width_pos, dtype=np.float32)
        tensors[f"{lp}_target_levels_pos"] = np.ascontiguousarray(cs.target_levels_pos, dtype=np.float32)
        tensors[f"{lp}_q85_neutral_pos"] = np.ascontiguousarray(cs.q85_neutral_pos, dtype=np.float32)
        tensors[f"{lp}_sensitivity_G_pos"] = np.ascontiguousarray(cs.sensitivity_G_pos, dtype=np.float32)
        tensors[f"{lp}_neg_indices"] = np.ascontiguousarray(cs.neg_indices, dtype=np.int64)
        tensors[f"{lp}_W_enc_neg"] = np.ascontiguousarray(cs.W_enc_neg, dtype=np.float32)
        tensors[f"{lp}_b_enc_neg"] = np.ascontiguousarray(cs.b_enc_neg, dtype=np.float32)
        tensors[f"{lp}_W_dec_neg"] = np.ascontiguousarray(cs.W_dec_neg, dtype=np.float32)
        tensors[f"{lp}_theta_neg"] = np.ascontiguousarray(cs.theta_neg, dtype=np.float32)
        tensors[f"{lp}_band_width_neg"] = np.ascontiguousarray(cs.band_width_neg, dtype=np.float32)
        tensors[f"{lp}_opening_anti_shell_dir"] = np.ascontiguousarray(
            cs.opening_anti_shell_dir, dtype=np.float32
        )
        if cs.b_dec is not None:
            tensors[f"{lp}_b_dec"] = np.ascontiguousarray(cs.b_dec, dtype=np.float32)

        per_layer_cfg[str(l_idx)] = {
            "opening_dir_scale": float(cs.opening_dir_scale),
            "apply_b_dec_to_input": bool(cs.apply_b_dec_to_input),
            "d_content_guard": int(cs.d_content_guard) if cs.d_content_guard is not None else None,
            "allow_pos_b_delta": bool(cs.allow_pos_b_delta),
        }

    if config.p_clutch is not None:
        tensors["clutch_p_soft"] = np.ascontiguousarray(config.p_clutch, dtype=np.float32)

    alidade_cfg: Dict[str, Any] = {
        "format": ALIDADE_FORMAT_ID,
        "alidade_id": config.alidade_id,
        "model_repo": config.model_repo,
        "dial_layer": int(config.dial_layer),
        "dial": {
            "layer": int(config.dial_layer),
            "bias": float(config.bias),
            "temperature": float(config.temperature),
            "gate_deadzone": float(config.gate_deadzone),
            "latest_turn_window_tokens": int(config.latest_turn_window_tokens),
            "skip_prefix_positions": int(config.skip_prefix_positions),
            "prose_apply_b_dec_to_input": bool(sp.apply_b_dec_to_input),
            "tech_apply_b_dec_to_input": bool(st.apply_b_dec_to_input),
        },
        "console": {
            "layers": sorted(config.console_slices.keys()),
            "clamp_mode": config.clamp_mode,
            "opening_window_steps": int(config.opening_window_steps),
            "sensitization_kappa": float(config.sensitization_kappa),
            "alpha_pos": float(config.alpha_pos),
            "alpha_neg": float(config.alpha_neg),
            "opening_dir_gain": float(config.opening_dir_gain),
            "steady_register_floor": float(config.steady_register_floor),
            "max_delta_ratio": float(config.max_delta_ratio),
            "per_layer": per_layer_cfg,
        },
        "clutch": {
            "has_p_clutch": config.p_clutch is not None,
            "num_soft_tokens": int(config.p_clutch.shape[0]) if config.p_clutch is not None else 0,
            "r0": float(config.clutch_r0),
            "manifold_band_ratio": float(config.clutch_manifold_band_ratio),
        },
    }

    metadata = {
        "format": ALIDADE_FORMAT_ID,
        "alidade_config": json.dumps(alidade_cfg, ensure_ascii=False),
    }
    save_safetensors_numpy(tensors, out_st_path, metadata=metadata)

    stem, _ = os.path.splitext(out_st_path)
    cfg_path = f"{stem}_config.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(alidade_cfg, f, ensure_ascii=False, indent=2)

    return out_st_path, cfg_path


@dataclass
class GearboxFadeSchedule:
    """Decode-step additive attention-mask fade schedule for Gearbox v2 ephemeral clutch."""

    fade_start_step: Optional[int] = 64
    fade_biases: Tuple[float, ...] = (-2.0, -5.0, -10.0, -10000.0)

    def __post_init__(self) -> None:
        if self.fade_start_step is not None:
            self.fade_start_step = int(self.fade_start_step)
            if self.fade_start_step < 0:
                raise ValueError(
                    f"GearboxFadeSchedule.fade_start_step must be >= 0 or None, got {self.fade_start_step}."
                )
        if self.fade_biases is None:
            self.fade_biases = (-10000.0,)
        else:
            biases = tuple(float(b) for b in self.fade_biases)
            self.fade_biases = biases if len(biases) > 0 else (-10000.0,)
        for b in self.fade_biases:
            if not math.isfinite(b):
                raise ValueError(
                    f"GearboxFadeSchedule.fade_biases must contain only finite floats, got {self.fade_biases}."
                )

    def bias_for_step(self, decode_step: int) -> float:
        if self.fade_start_step is None or int(decode_step) < self.fade_start_step:
            return 0.0
        offset = int(decode_step) - self.fade_start_step
        idx = min(offset, len(self.fade_biases) - 1)
        return float(self.fade_biases[idx])


@dataclass
class GearboxGearEntry:
    """Single language-specific gear soft-prompt entry for Gearbox v2."""

    gear_name: str = CANONICAL_GEARBOX_CLUTCH_NAME
    lang: str = "zh"
    p_soft: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    r0: float = 1.0
    manifold_band_ratio: float = 0.25
    k_soft: int = 16
    system_prompt: str = ""
    kl_window_tokens: int = 48
    slot_mode: str = "turn_local_pre_assistant"

    def __post_init__(self) -> None:
        self.gear_name = str(self.gear_name or "").strip()
        if self.gear_name != CANONICAL_GEARBOX_CLUTCH_NAME:
            raise ValueError(
                f"Gearbox v2 enforces a single structure-only clutch '{CANONICAL_GEARBOX_CLUTCH_NAME}', "
                f"got '{self.gear_name}'."
            )
        self.lang = str(self.lang or "").strip().lower()
        if self.lang not in SUPPORTED_GEARBOX_LANGS:
            raise ValueError(
                f"GearboxGearEntry.lang must be one of {SUPPORTED_GEARBOX_LANGS}, got '{self.lang}'."
            )
        self.p_soft = np.ascontiguousarray(self.p_soft, dtype=np.float32)
        if self.p_soft.ndim != 2 or self.p_soft.shape[0] < 1 or self.p_soft.shape[1] <= 0:
            raise ValueError(
                f"GearboxGearEntry({self.lang}/{self.gear_name}).p_soft must have shape "
                f"(K_soft >= 1, d_model > 0), got {self.p_soft.shape}."
            )
        _check_finite_array(
            self.p_soft,
            "p_soft",
            owner=f"GearboxGearEntry({self.lang}/{self.gear_name})",
        )
        self.k_soft = int(self.p_soft.shape[0])

        self.r0 = float(self.r0)
        if not (math.isfinite(self.r0) and self.r0 > 0.0):
            raise ValueError(
                f"GearboxGearEntry({self.lang}/{self.gear_name}).r0 must be > 0 and finite, got {self.r0}."
            )
        self.manifold_band_ratio = float(self.manifold_band_ratio)
        if not (math.isfinite(self.manifold_band_ratio) and 0.0 <= self.manifold_band_ratio < 1.0):
            raise ValueError(
                f"GearboxGearEntry({self.lang}/{self.gear_name}).manifold_band_ratio must be in [0.0, 1.0), "
                f"got {self.manifold_band_ratio}."
            )
        self.system_prompt = str(self.system_prompt or "")
        self.kl_window_tokens = int(self.kl_window_tokens)
        if self.kl_window_tokens <= 0:
            raise ValueError(
                f"GearboxGearEntry({self.lang}/{self.gear_name}).kl_window_tokens must be > 0, "
                f"got {self.kl_window_tokens}."
            )
        self.slot_mode = str(self.slot_mode or "").strip()
        if self.slot_mode != "turn_local_pre_assistant":
            raise ValueError(
                f"GearboxGearEntry({self.lang}/{self.gear_name}).slot_mode must be "
                f"'turn_local_pre_assistant', got '{self.slot_mode}'."
            )

    @property
    def d_model(self) -> int:
        return int(self.p_soft.shape[1])


@dataclass
class GearboxTrackConfig:
    """Per-language Gearbox v2 register dial + multi-gear soft-prompt track."""

    lang: str
    dial_layer: int = 12
    slice_prose_intent: Optional[AlidadeDialSlice] = None
    slice_tech_intent: Optional[AlidadeDialSlice] = None
    w_prose: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    w_tech: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    bias: float = -0.6493061443340549
    temperature: float = 0.5
    gate_deadzone: float = 0.25
    latest_turn_window_tokens: int = 96
    skip_prefix_positions: int = 2
    gears: Dict[str, GearboxGearEntry] = field(default_factory=dict)
    default_gear: str = "P_prose"

    def __post_init__(self) -> None:
        self.lang = str(self.lang or "").strip().lower()
        if self.lang not in SUPPORTED_GEARBOX_LANGS:
            raise ValueError(
                f"GearboxTrackConfig.lang must be one of {SUPPORTED_GEARBOX_LANGS}, got '{self.lang}'."
            )
        self.dial_layer = int(self.dial_layer)
        if self.dial_layer < 0:
            raise ValueError(f"GearboxTrackConfig({self.lang}).dial_layer must be >= 0, got {self.dial_layer}.")

        if self.slice_prose_intent is None or self.slice_tech_intent is None:
            raise ValueError(
                f"GearboxTrackConfig({self.lang}) requires both slice_prose_intent and slice_tech_intent."
            )
        if self.slice_prose_intent.layer != self.dial_layer:
            raise ValueError(
                f"GearboxTrackConfig({self.lang}) slice_prose_intent.layer "
                f"({self.slice_prose_intent.layer}) != dial_layer ({self.dial_layer})."
            )
        if self.slice_tech_intent.layer != self.dial_layer:
            raise ValueError(
                f"GearboxTrackConfig({self.lang}) slice_tech_intent.layer "
                f"({self.slice_tech_intent.layer}) != dial_layer ({self.dial_layer})."
            )
        if self.slice_prose_intent.d_model != self.slice_tech_intent.d_model:
            raise ValueError(
                f"GearboxTrackConfig({self.lang}) dial d_model mismatch: "
                f"prose={self.slice_prose_intent.d_model}, tech={self.slice_tech_intent.d_model}."
            )
        overlap = set(self.slice_prose_intent.feature_indices.tolist()) & set(
            self.slice_tech_intent.feature_indices.tolist()
        )
        if overlap:
            raise ValueError(
                f"GearboxTrackConfig({self.lang}) dial prose and tech feature_indices must be strictly "
                f"disjoint; overlap={sorted(overlap)[:8]}"
            )
        d_model = self.slice_prose_intent.d_model

        self.w_prose = np.ascontiguousarray(self.w_prose, dtype=np.float32).reshape(-1)
        self.w_tech = np.ascontiguousarray(self.w_tech, dtype=np.float32).reshape(-1)
        if self.w_prose.shape != (self.slice_prose_intent.k,):
            raise ValueError(
                f"GearboxTrackConfig({self.lang}) w_prose shape {self.w_prose.shape} != ({self.slice_prose_intent.k},)."
            )
        if self.w_tech.shape != (self.slice_tech_intent.k,):
            raise ValueError(
                f"GearboxTrackConfig({self.lang}) w_tech shape {self.w_tech.shape} != ({self.slice_tech_intent.k},)."
            )
        _check_finite_array(self.w_prose, "w_prose", owner=f"GearboxTrackConfig({self.lang})")
        _check_finite_array(self.w_tech, "w_tech", owner=f"GearboxTrackConfig({self.lang})")
        if np.any(self.w_prose < 0.0):
            raise ValueError(f"GearboxTrackConfig({self.lang}) w_prose must be >= 0.0.")
        if np.any(self.w_tech < 0.0):
            raise ValueError(f"GearboxTrackConfig({self.lang}) w_tech must be >= 0.0.")

        self.bias = float(self.bias)
        if not math.isfinite(self.bias):
            raise ValueError(f"GearboxTrackConfig({self.lang}).bias must be finite.")
        self.temperature = float(self.temperature)
        if not (math.isfinite(self.temperature) and self.temperature > 0.0):
            raise ValueError(
                f"GearboxTrackConfig({self.lang}).temperature must be > 0, got {self.temperature}."
            )
        self.gate_deadzone = float(self.gate_deadzone)
        if not (0.0 <= self.gate_deadzone < 1.0):
            raise ValueError(
                f"GearboxTrackConfig({self.lang}).gate_deadzone must be in [0.0, 1.0), got {self.gate_deadzone}."
            )
        self.latest_turn_window_tokens = int(self.latest_turn_window_tokens)
        if self.latest_turn_window_tokens <= 0:
            raise ValueError(f"GearboxTrackConfig({self.lang}).latest_turn_window_tokens must be > 0.")
        self.skip_prefix_positions = int(self.skip_prefix_positions)
        if self.skip_prefix_positions < 0:
            raise ValueError(f"GearboxTrackConfig({self.lang}).skip_prefix_positions must be >= 0.")

        if not self.gears:
            raise ValueError(f"GearboxTrackConfig({self.lang}).gears must be non-empty.")
        norm_gears: Dict[str, GearboxGearEntry] = {}
        for g_key, g_entry in self.gears.items():
            key_str = str(g_key).strip()
            if g_entry.gear_name != key_str:
                raise ValueError(
                    f"GearboxTrackConfig({self.lang}) gear key '{key_str}' mismatches "
                    f"GearboxGearEntry.gear_name='{g_entry.gear_name}'."
                )
            if g_entry.lang != self.lang:
                raise ValueError(
                    f"GearboxTrackConfig({self.lang}) gear '{key_str}' has lang='{g_entry.lang}'."
                )
            if g_entry.d_model != d_model:
                raise ValueError(
                    f"GearboxTrackConfig({self.lang}) gear '{key_str}' d_model={g_entry.d_model} != dial d_model={d_model}."
                )
            norm_gears[key_str] = g_entry
        if set(norm_gears.keys()) != {CANONICAL_GEARBOX_CLUTCH_NAME}:
            raise ValueError(
                f"GearboxTrackConfig({self.lang}) requires strictly single clutch "
                f"'{CANONICAL_GEARBOX_CLUTCH_NAME}', got {sorted(norm_gears.keys())}."
            )
        self.gears = norm_gears

        self.default_gear = str(self.default_gear or "").strip()
        if self.default_gear != CANONICAL_GEARBOX_CLUTCH_NAME:
            raise ValueError(
                f"GearboxTrackConfig({self.lang}).default_gear must be '{CANONICAL_GEARBOX_CLUTCH_NAME}', "
                f"got '{self.default_gear}'."
            )

    @property
    def d_model(self) -> int:
        return self.slice_prose_intent.d_model

    def compute_gate_batch(
        self,
        h_src_np: np.ndarray,
        token_ids: Optional[Any] = None,
        *,
        role_ids: Optional[Dict[str, Any]] = None,
        tokenizer: Optional[Any] = None,
        special_token_ids: Optional[Set[int]] = None,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        assert self.slice_prose_intent is not None and self.slice_tech_intent is not None
        return _compute_dial_gate_batch(
            h_src_np,
            expected_d_model=self.d_model,
            slice_prose_intent=self.slice_prose_intent,
            slice_tech_intent=self.slice_tech_intent,
            w_prose=self.w_prose,
            w_tech=self.w_tech,
            bias=self.bias,
            temperature=self.temperature,
            gate_deadzone=self.gate_deadzone,
            latest_turn_window_tokens=self.latest_turn_window_tokens,
            skip_prefix_positions=self.skip_prefix_positions,
            owner_name=f"GearboxTrack({self.lang})",
            token_ids=token_ids,
            role_ids=role_ids,
            tokenizer=tokenizer,
            special_token_ids=special_token_ids,
        )

    def compute_gate(
        self,
        h_src_np: np.ndarray,
        token_ids: Optional[Any] = None,
        *,
        role_ids: Optional[Dict[str, Any]] = None,
        tokenizer: Optional[Any] = None,
        special_token_ids: Optional[Set[int]] = None,
    ) -> Union[float, np.ndarray]:
        h_arr = np.asarray(h_src_np, dtype=np.float32)
        gates, _ = self.compute_gate_batch(
            h_arr,
            token_ids=token_ids,
            role_ids=role_ids,
            tokenizer=tokenizer,
            special_token_ids=special_token_ids,
        )
        if h_arr.ndim == 2 or gates.shape[0] == 1:
            return float(gates[0])
        return gates


@dataclass
class GearboxRuntimeConfig:
    """Declarative runtime configuration for Gearbox v2 Turn-Local Ephemeral Clutch (`invoker #021`)."""

    gearbox_id: str = "qwen3_8b_gearbox_v2"
    format_id: str = GEARBOX_CLUTCH_FORMAT_ID
    model_repo: str = "Qwen/Qwen3-8B"
    tracks: Dict[str, GearboxTrackConfig] = field(default_factory=dict)
    fade_schedule: GearboxFadeSchedule = field(default_factory=GearboxFadeSchedule)
    require_chat_turn: bool = True

    def __post_init__(self) -> None:
        self.gearbox_id = str(self.gearbox_id or "").strip() or "qwen3_8b_gearbox_v2"
        self.format_id = str(self.format_id or "").strip()
        if self.format_id not in GEARBOX_FORMAT_IDS:
            raise ValueError(
                f"Unsupported Gearbox format_id '{self.format_id}'; expected one of {sorted(GEARBOX_FORMAT_IDS)}."
            )
        self.model_repo = str(self.model_repo or "").strip() or "Qwen/Qwen3-8B"
        if not self.tracks:
            raise ValueError("GearboxRuntimeConfig.tracks must be non-empty.")

        norm_tracks: Dict[str, GearboxTrackConfig] = {}
        ref_d_model: Optional[int] = None
        for lang_key, track in self.tracks.items():
            l_str = str(lang_key).strip().lower()
            if l_str != track.lang:
                raise ValueError(
                    f"GearboxRuntimeConfig track key '{l_str}' mismatches track.lang='{track.lang}'."
                )
            if ref_d_model is None:
                ref_d_model = track.d_model
            elif track.d_model != ref_d_model:
                raise ValueError(
                    f"GearboxRuntimeConfig track '{l_str}' d_model={track.d_model} != {ref_d_model}."
                )
            norm_tracks[l_str] = track
        self.tracks = dict(sorted(norm_tracks.items()))
        if not isinstance(self.fade_schedule, GearboxFadeSchedule):
            raise ValueError("GearboxRuntimeConfig.fade_schedule must be a GearboxFadeSchedule.")
        self.require_chat_turn = bool(self.require_chat_turn)

    @property
    def langs(self) -> List[str]:
        return sorted(self.tracks.keys())

    @property
    def d_model(self) -> int:
        first_track = next(iter(self.tracks.values()))
        return first_track.d_model

    def available_gears(self, lang: Optional[str] = None) -> List[str]:
        if lang is not None:
            l_norm = str(lang).strip().lower()
            tr = self.tracks.get(l_norm)
            return list(tr.gears.keys()) if tr is not None else []
        return [CANONICAL_GEARBOX_CLUTCH_NAME]

    def resolve_gear(self, lang: str) -> GearboxGearEntry:
        l_norm = str(lang or "").strip().lower()
        if l_norm not in self.tracks:
            raise ValueError(
                f"Unsupported Gearbox language '{lang}'; loaded tracks={self.langs}."
            )
        return self.tracks[l_norm].gears[CANONICAL_GEARBOX_CLUTCH_NAME]


def default_gearbox_telemetry(enabled: bool = False) -> Dict[str, Any]:
    """Return canonical initial Gearbox v2 telemetry dictionary."""
    return {
        "enabled": bool(enabled),
        "lang": "",
        "gear_name": "",
        "gate_g": 0.0,
        "chat_turn_detected": False,
        "clutch_active": False,
        "clutch_kv_start": None,
        "clutch_kv_end": None,
        "fade_start_step": None,
        "fade_steps_applied": 0,
        "decode_step": 0,
        "last_fade_bias": 0.0,
        "short_circuited": False,
        "short_circuit_reason": "",
    }


def _make_gearbox_route_dict(
    *,
    enabled: bool,
    lang: str = "",
    gear_name: str = "",
    gate_g: float = 0.0,
    chat_turn_detected: bool = False,
    target_split_idx: Optional[int] = None,
    k_soft: int = 0,
    clutch_active: bool = False,
    fade_schedule: Optional[GearboxFadeSchedule] = None,
    short_circuited: bool = False,
    short_circuit_reason: str = "",
) -> Dict[str, Any]:
    fs = fade_schedule if fade_schedule is not None else GearboxFadeSchedule()
    tel = default_gearbox_telemetry(enabled=enabled)
    tel["lang"] = lang
    tel["gear_name"] = gear_name
    tel["gate_g"] = float(gate_g)
    tel["chat_turn_detected"] = bool(chat_turn_detected)
    tel["clutch_active"] = bool(clutch_active)
    tel["fade_start_step"] = fs.fade_start_step if enabled else None
    tel["short_circuited"] = bool(short_circuited)
    tel["short_circuit_reason"] = str(short_circuit_reason)
    return {
        "enabled": bool(enabled),
        "lang": lang,
        "gear_name": gear_name,
        "gate_g": float(gate_g),
        "chat_turn_detected": bool(chat_turn_detected),
        "target_split_idx": target_split_idx,
        "k_soft": int(k_soft),
        "clutch_active": bool(clutch_active),
        "fade_start_step": fs.fade_start_step if enabled else None,
        "fade_biases": tuple(fs.fade_biases),
        "short_circuited": bool(short_circuited),
        "short_circuit_reason": str(short_circuit_reason),
        "telemetry": tel,
    }


def prepare_gearbox_probe_context(
    tokenizer: Optional[Any],
    token_ids: Sequence[int],
    config: "CartridgeRuntimeConfig",
    *,
    prompt_text: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """
    Perform O(1) Gearbox v2 routing checks, language detection, and gear validation prior
    to running the single `dial_layer` forward pass. Returns `(probe_ctx, route_dict)` where
    `probe_ctx is None` indicates an O(1) short-circuit (zero forward passes required).
    """
    gearbox = config.gearbox
    if gearbox is None or not config.gearbox_enabled:
        return None, _make_gearbox_route_dict(
            enabled=False,
            short_circuited=True,
            short_circuit_reason="gearbox_disabled",
        )

    fade_sched = (
        config.gearbox_fade_schedule_override
        if config.gearbox_fade_schedule_override is not None
        else gearbox.fade_schedule
    )
    require_chat = (
        gearbox.require_chat_turn
        if config.gearbox_require_chat_turn is None
        else bool(config.gearbox_require_chat_turn)
    )

    ids_list = [int(t) for t in token_ids]
    role_ids = resolve_chat_role_token_ids(tokenizer)
    split_idx = find_assistant_header_index(ids_list, role_ids)
    chat_detected = (split_idx is not None) or has_chat_turn_marker(ids_list, role_ids)

    if len(ids_list) <= 1:
        return None, _make_gearbox_route_dict(
            enabled=True,
            chat_turn_detected=chat_detected,
            fade_schedule=fade_sched,
            short_circuited=True,
            short_circuit_reason="empty_or_single_token",
        )

    if require_chat and split_idx is None:
        return None, _make_gearbox_route_dict(
            enabled=True,
            chat_turn_detected=chat_detected,
            fade_schedule=fade_sched,
            short_circuited=True,
            short_circuit_reason="missing_assistant_header",
        )

    if config.gearbox_lang_override is not None and str(config.gearbox_lang_override).strip():
        eff_lang = str(config.gearbox_lang_override).strip().lower()
    else:
        if prompt_text is not None:
            user_text = extract_latest_user_text(prompt_text)
        elif tokenizer is not None and hasattr(tokenizer, "decode"):
            bounds = _find_latest_user_turn_bounds(ids_list, role_ids)
            if bounds is not None:
                user_ids_slice = ids_list[bounds[1] : bounds[2]]
            else:
                user_ids_slice = ids_list
            try:
                user_text = str(tokenizer.decode(user_ids_slice, skip_special_tokens=True) or "")
            except Exception:
                user_text = ""
        else:
            user_text = ""
        eff_lang = detect_turn_language(user_text)

    if eff_lang not in gearbox.tracks:
        return None, _make_gearbox_route_dict(
            enabled=True,
            lang=eff_lang,
            chat_turn_detected=chat_detected,
            target_split_idx=split_idx,
            fade_schedule=fade_sched,
            short_circuited=True,
            short_circuit_reason=f"unsupported_lang:{eff_lang}",
        )

    track = gearbox.tracks[eff_lang]
    gear_entry = gearbox.resolve_gear(eff_lang)
    probe_ids = extract_latest_user_probe_ids(ids_list, role_ids) or ids_list
    ctx: Dict[str, Any] = {
        "lang": eff_lang,
        "track": track,
        "gear_entry": gear_entry,
        "probe_ids": probe_ids,
        "role_ids": role_ids,
        "split_idx": split_idx,
        "chat_detected": chat_detected,
        "fade_schedule": fade_sched,
    }
    return ctx, {}


def finalize_gearbox_probe_route(
    probe_ctx: Dict[str, Any],
    h_dial_np: np.ndarray,
    config: "CartridgeRuntimeConfig",
) -> Dict[str, Any]:
    """Compute `gate_g` and finalize the Gearbox v2 route dictionary from `dial_layer` hidden states."""
    track: GearboxTrackConfig = probe_ctx["track"]
    gear_entry: GearboxGearEntry = probe_ctx["gear_entry"]
    role_ids: Dict[str, Any] = probe_ctx["role_ids"]
    merged_special: Set[int] = set(config.special_token_ids)
    merged_special.update(role_ids.get("special_ids") or set())

    gate_g = float(
        track.compute_gate(
            h_dial_np,
            token_ids=probe_ctx["probe_ids"],
            role_ids=role_ids,
            special_token_ids=merged_special,
        )
    )
    split_idx = probe_ctx["split_idx"]
    clutch_active = bool(gate_g > 0.0 and split_idx is not None and gear_entry.k_soft > 0)
    return _make_gearbox_route_dict(
        enabled=True,
        lang=probe_ctx["lang"],
        gear_name=gear_entry.gear_name,
        gate_g=gate_g,
        chat_turn_detected=probe_ctx["chat_detected"],
        target_split_idx=split_idx,
        k_soft=gear_entry.k_soft,
        clutch_active=clutch_active,
        fade_schedule=probe_ctx["fade_schedule"],
        short_circuited=False,
        short_circuit_reason="",
    )


def default_faceted_concept_telemetry(enabled: bool = False) -> Dict[str, Any]:
    """Return canonical initial Cartridge v2.3 Slot 4 Faceted Concept telemetry dictionary."""
    return {
        "enabled": bool(enabled),
        "chat_turn_detected": False,
        "matched_entities": [],
        "type_ee_hits": [],
        "type_ef_scores": {},
        "winning_facets": [],
        "stage": None,
        "stage_blocked_facets": [],
        "stage_shield_applied": False,
        "capsule_active": False,
        "capsule_text": "",
        "capsule_num_tokens": 0,
        "capsule_kv_start": None,
        "capsule_kv_end": None,
        "fade_start_step": None,
        "fade_steps_applied": 0,
        "decode_step": 0,
        "last_fade_bias": 0.0,
        "short_circuited": False,
        "short_circuit_reason": "",
        "probe_forward_layers": [],
    }


def _make_faceted_concept_route_dict(
    *,
    enabled: bool,
    chat_turn_detected: bool = False,
    target_split_idx: Optional[int] = None,
    capsule_active: bool = False,
    capsule_text: str = "",
    capsule_token_ids: Optional[Sequence[int]] = None,
    matched_entities: Optional[Sequence[str]] = None,
    type_ee_hits: Optional[Sequence[str]] = None,
    type_ef_scores: Optional[Mapping[str, float]] = None,
    winning_facets: Optional[Sequence[str]] = None,
    stage: Optional[int] = None,
    stage_blocked_facets: Optional[Sequence[str]] = None,
    stage_shield_applied: bool = False,
    fade_start_step: Optional[int] = 64,
    fade_biases: Sequence[float] = (-2.0, -5.0, -10.0, -10000.0),
    short_circuited: bool = False,
    short_circuit_reason: str = "",
    probe_forward_layers: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    cap_ids = [int(t) for t in (capsule_token_ids or ())]
    m_ents = list(matched_entities or ())
    ee_hits = list(type_ee_hits or ())
    ef_scores = {str(k): float(v) for k, v in (type_ef_scores or {}).items()}
    winners = list(winning_facets or ())
    blocked = list(stage_blocked_facets or ())
    p_layers = [int(l) for l in (probe_forward_layers or ())]
    tel = default_faceted_concept_telemetry(enabled=enabled)
    tel["chat_turn_detected"] = bool(chat_turn_detected)
    tel["matched_entities"] = list(m_ents)
    tel["type_ee_hits"] = list(ee_hits)
    tel["type_ef_scores"] = dict(ef_scores)
    tel["winning_facets"] = list(winners)
    tel["stage"] = int(stage) if stage is not None else None
    tel["stage_blocked_facets"] = list(blocked)
    tel["stage_shield_applied"] = bool(stage_shield_applied)
    tel["capsule_active"] = bool(capsule_active)
    tel["capsule_text"] = str(capsule_text)
    tel["capsule_num_tokens"] = len(cap_ids)
    tel["fade_start_step"] = int(fade_start_step) if (enabled and fade_start_step is not None) else None
    tel["short_circuited"] = bool(short_circuited)
    tel["short_circuit_reason"] = str(short_circuit_reason)
    tel["probe_forward_layers"] = list(p_layers)
    return {
        "enabled": bool(enabled),
        "chat_turn_detected": bool(chat_turn_detected),
        "target_split_idx": target_split_idx,
        "capsule_active": bool(capsule_active),
        "capsule_text": str(capsule_text),
        "capsule_token_ids": cap_ids,
        "k_cap": len(cap_ids),
        "matched_entities": m_ents,
        "type_ee_hits": ee_hits,
        "type_ef_scores": ef_scores,
        "winning_facets": winners,
        "stage": int(stage) if stage is not None else None,
        "stage_blocked_facets": blocked,
        "stage_shield_applied": bool(stage_shield_applied),
        "fade_start_step": int(fade_start_step) if (enabled and fade_start_step is not None) else None,
        "fade_biases": tuple(float(b) for b in fade_biases),
        "short_circuited": bool(short_circuited),
        "short_circuit_reason": str(short_circuit_reason),
        "probe_forward_layers": p_layers,
        "telemetry": tel,
    }


def _decode_latest_user_text_from_ids(
    tokenizer: Optional[Any],
    ids_list: List[int],
    role_ids: Optional[Dict[str, Any]],
) -> str:
    if tokenizer is None or not hasattr(tokenizer, "decode"):
        return ""
    bounds = _find_latest_user_turn_bounds(ids_list, role_ids)
    user_ids_slice = ids_list[bounds[1] : bounds[2]] if bounds is not None else ids_list
    try:
        return str(tokenizer.decode(user_ids_slice, skip_special_tokens=True) or "")
    except Exception:
        return ""


def prepare_faceted_concept_probe_context(
    tokenizer: Optional[Any],
    token_ids: Sequence[int],
    config: "CartridgeRuntimeConfig",
    *,
    prompt_text: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """
    Perform latest-turn entity lexical gating (`A == 0` -> O(1) short-circuit with 0 forward passes)
    and zero-matrix `Type-EE` evaluation prior to any `Type-EF` hidden-state probe pass.
    """
    pack = config.faceted_concepts
    if pack is None or not config.faceted_concepts_enabled:
        return None, _make_faceted_concept_route_dict(
            enabled=False,
            short_circuited=True,
            short_circuit_reason="concepts_disabled",
        )

    ids_list = [int(t) for t in token_ids]
    role_ids = resolve_chat_role_token_ids(tokenizer)
    split_idx = find_assistant_header_index(ids_list, role_ids)
    chat_detected = (split_idx is not None) or has_chat_turn_marker(ids_list, role_ids)
    eff_stage = config.concept_stage

    if len(ids_list) <= 1:
        return None, _make_faceted_concept_route_dict(
            enabled=True,
            chat_turn_detected=chat_detected,
            stage=eff_stage,
            fade_start_step=pack.fade_start_step,
            fade_biases=pack.fade_biases,
            short_circuited=True,
            short_circuit_reason="empty_or_single_token",
        )

    if pack.require_chat_turn and split_idx is None:
        return None, _make_faceted_concept_route_dict(
            enabled=True,
            chat_turn_detected=chat_detected,
            stage=eff_stage,
            fade_start_step=pack.fade_start_step,
            fade_biases=pack.fade_biases,
            short_circuited=True,
            short_circuit_reason="missing_assistant_header",
        )

    if prompt_text is not None:
        user_text = extract_latest_user_text(prompt_text)
    else:
        user_text = _decode_latest_user_text_from_ids(tokenizer, ids_list, role_ids)

    matched_entities: List[str] = []
    for eid, ent in pack.entities.items():
        if match_entity_aliases(user_text, ent.anchor_aliases, ent.exclude_aliases):
            matched_entities.append(eid)
            continue
        for fac in pack.facets:
            if (
                fac.enabled
                and fac.entity_id == eid
                and match_entity_aliases(user_text, fac.anchor_aliases, ent.exclude_aliases)
            ):
                matched_entities.append(eid)
                break

    if not matched_entities:
        return None, _make_faceted_concept_route_dict(
            enabled=True,
            chat_turn_detected=chat_detected,
            target_split_idx=split_idx,
            stage=eff_stage,
            fade_start_step=pack.fade_start_step,
            fade_biases=pack.fade_biases,
            short_circuited=True,
            short_circuit_reason="no_entity_match",
        )

    matched_set = set(matched_entities)
    ee_candidates: List[ConceptFacetItem] = []
    ef_candidates: List[ConceptFacetItem] = []
    for fac in pack.facets:
        if not fac.enabled or fac.entity_id not in matched_set:
            continue
        ent = pack.entities[fac.entity_id]
        if not match_entity_aliases(user_text, fac.anchor_aliases, ent.exclude_aliases):
            continue
        if fac.facet_type == "type_ee":
            if match_entity_aliases(user_text, fac.secondary_aliases, ent.exclude_aliases):
                ee_candidates.append(fac)
        elif fac.facet_type == "type_ef":
            ef_candidates.append(fac)

    probe_ids = extract_latest_user_probe_ids(ids_list, role_ids) or ids_list
    required_layers = sorted({int(f.src_layer) for f in ef_candidates})
    ctx: Dict[str, Any] = {
        "pack": pack,
        "user_text": user_text,
        "probe_ids": probe_ids,
        "role_ids": role_ids,
        "split_idx": split_idx,
        "chat_detected": chat_detected,
        "matched_entities": matched_entities,
        "ee_candidates": ee_candidates,
        "ef_candidates": ef_candidates,
        "required_layers": required_layers,
    }
    if not ef_candidates:
        return None, finalize_faceted_concept_route(
            ctx, {}, config, tokenizer=tokenizer
        )
    return ctx, {}


def finalize_faceted_concept_route(
    probe_ctx: Dict[str, Any],
    hidden_by_layer: Mapping[int, np.ndarray],
    config: "CartridgeRuntimeConfig",
    *,
    tokenizer: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Score `Type-EF` facets across `hidden_by_layer`, apply `stage_range` locking + lateral
    competition + `top_k` arbitration, and format/tokenize the ephemeral micro-capsule.
    """
    pack: FacetedConceptConfig = probe_ctx["pack"]
    role_ids: Dict[str, Any] = probe_ctx["role_ids"]
    probe_ids: List[int] = probe_ctx["probe_ids"]
    split_idx: Optional[int] = probe_ctx["split_idx"]
    eff_stage = config.concept_stage
    eff_top_k = (
        int(config.concept_top_k_override)
        if config.concept_top_k_override is not None
        else int(pack.top_k)
    )

    merged_special: Set[int] = set(config.special_token_ids)
    merged_special.update(role_ids.get("special_ids") or set())

    type_ef_scores: Dict[str, float] = {}
    stage_blocked_facets: List[str] = []
    active_ef: List[Tuple[ConceptFacetItem, float]] = []

    for fac in probe_ctx["ef_candidates"]:
        h_layer = hidden_by_layer.get(int(fac.src_layer))
        raw_gate = 0.0
        if h_layer is not None:
            h_arr = np.asarray(h_layer, dtype=np.float32)
            if h_arr.ndim == 3:
                h_arr = h_arr[0]
            if h_arr.ndim == 2 and h_arr.shape[0] > 0:
                _, _, win_mask = locate_latest_user_window(
                    probe_ids,
                    seq_len=h_arr.shape[0],
                    latest_turn_window_tokens=fac.latest_turn_window_tokens,
                    skip_prefix_positions=fac.skip_prefix_positions,
                    role_ids=role_ids,
                    special_token_ids=merged_special,
                )
                if np.any(win_mask):
                    raw_gate, _ = fac.score_hidden_window(h_arr[win_mask])
        type_ef_scores[fac.facet_id] = float(raw_gate)
        if raw_gate > 0.0:
            if fac.matches_stage(eff_stage):
                active_ef.append((fac, float(raw_gate)))
            elif eff_stage is not None and int(eff_stage) < int(fac.stage_range[0]):
                stage_blocked_facets.append(fac.facet_id)

    type_ee_hits: List[str] = []
    active_ee: List[ConceptFacetItem] = []
    for fac in probe_ctx["ee_candidates"]:
        if fac.matches_stage(eff_stage):
            type_ee_hits.append(fac.facet_id)
            active_ee.append(fac)
        elif eff_stage is not None and int(eff_stage) < int(fac.stage_range[0]):
            stage_blocked_facets.append(fac.facet_id)

    comp_ef: List[Tuple[ConceptFacetItem, float]] = []
    if active_ef:
        max_ef = max(g for _, g in active_ef)
        comp_ef = [
            (f, g) for f, g in active_ef if g >= pack.sibling_competition_ratio * max_ef
        ]
        comp_ef.sort(key=lambda item: (item[1], item[0].priority, item[0].facet_id), reverse=True)

    active_ee.sort(key=lambda f: (f.priority, f.facet_id), reverse=True)
    ordered_candidates: List[ConceptFacetItem] = list(active_ee) + [f for f, _ in comp_ef]

    def _encode_text(txt: str) -> List[int]:
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            return [int(t) for t in tokenizer.encode(txt, add_special_tokens=False)]
        return []

    shield_needed = bool(
        pack.stage_shield_enabled and eff_stage is not None and len(stage_blocked_facets) > 0
    )
    shield_str = (
        f"当前仅至第{int(eff_stage)}阶段，后续未发生，勿剧透未来结局。" if shield_needed else ""
    )

    winners: List[ConceptFacetItem] = []
    capsule_text = ""
    capsule_token_ids: List[int] = []
    stage_shield_applied = False

    if ordered_candidates:
        selected: List[ConceptFacetItem] = []
        for cand in ordered_candidates:
            if len(selected) >= eff_top_k:
                break
            trial = selected + [cand]
            seen_ents: List[str] = []
            for item in trial:
                if item.entity_id not in seen_ents:
                    seen_ents.append(item.entity_id)
            body_parts = [pack.entities[eid].core_capsule for eid in seen_ents]
            body_parts.extend(item.capsule_text for item in trial)
            if shield_str:
                body_parts.append(shield_str)
            trial_text = pack.capsule_prefix_template.format(body=" ".join(body_parts))
            trial_ids = _encode_text(trial_text)
            if selected and trial_ids and len(trial_ids) > pack.max_capsule_tokens:
                continue
            selected = trial

        winners = selected or [ordered_candidates[0]]
        seen_ents = []
        for item in winners:
            if item.entity_id not in seen_ents:
                seen_ents.append(item.entity_id)
        body_parts = [pack.entities[eid].core_capsule for eid in seen_ents]
        body_parts.extend(item.capsule_text for item in winners)
        if shield_str:
            body_parts.append(shield_str)
            stage_shield_applied = True
        capsule_text = pack.capsule_prefix_template.format(body=" ".join(body_parts))
        capsule_token_ids = _encode_text(capsule_text)
        if not capsule_token_ids:
            # Fallback to pre-tokenized cached arrays when tokenizer is omitted in unit tests
            fallback_ids: List[int] = []
            for eid in seen_ents:
                ct = pack.entities[eid].core_token_ids
                if ct is not None:
                    fallback_ids.extend(int(t) for t in ct.tolist())
            for item in winners:
                if item.capsule_token_ids is not None:
                    fallback_ids.extend(int(t) for t in item.capsule_token_ids.tolist())
            capsule_token_ids = fallback_ids
        if len(capsule_token_ids) > pack.max_capsule_tokens:
            capsule_token_ids = capsule_token_ids[: pack.max_capsule_tokens]
    elif shield_needed:
        ent_id = probe_ctx["matched_entities"][0]
        body_parts = [pack.entities[ent_id].core_capsule, shield_str]
        capsule_text = pack.capsule_prefix_template.format(body=" ".join(body_parts))
        capsule_token_ids = _encode_text(capsule_text)
        if not capsule_token_ids and pack.entities[ent_id].core_token_ids is not None:
            capsule_token_ids = [int(t) for t in pack.entities[ent_id].core_token_ids.tolist()]
        if len(capsule_token_ids) > pack.max_capsule_tokens:
            capsule_token_ids = capsule_token_ids[: pack.max_capsule_tokens]
        stage_shield_applied = bool(len(capsule_token_ids) > 0)

    capsule_active = bool(len(capsule_token_ids) > 0 and split_idx is not None)
    short_circuited = not capsule_active
    short_reason = (
        ""
        if capsule_active
        else ("stage_blocked_all" if stage_blocked_facets else "zero_facet_gate")
    )

    return _make_faceted_concept_route_dict(
        enabled=True,
        chat_turn_detected=probe_ctx["chat_detected"],
        target_split_idx=split_idx,
        capsule_active=capsule_active,
        capsule_text=capsule_text if capsule_active else "",
        capsule_token_ids=capsule_token_ids if capsule_active else (),
        matched_entities=probe_ctx["matched_entities"],
        type_ee_hits=type_ee_hits,
        type_ef_scores=type_ef_scores,
        winning_facets=[f.facet_id for f in winners],
        stage=eff_stage,
        stage_blocked_facets=stage_blocked_facets,
        stage_shield_applied=stage_shield_applied if capsule_active else False,
        fade_start_step=pack.fade_start_step,
        fade_biases=pack.fade_biases,
        short_circuited=short_circuited,
        short_circuit_reason=short_reason,
        probe_forward_layers=probe_ctx.get("required_layers") or (),
    )


def _resolve_gearbox_safetensors_path(path: str, prefix: str = "qwen3_8b_gearbox_v2") -> str:
    if os.path.isfile(path):
        return path
    if os.path.isdir(path):
        for cand_name in (
            f"{prefix}.safetensors",
            "qwen3_8b_gearbox_v2.safetensors",
            "qwen3_8b_gearbox_v2_stage1b.safetensors",
        ):
            preferred = os.path.join(path, cand_name)
            if os.path.isfile(preferred):
                return preferred
        cands = sorted(
            os.path.join(path, fname)
            for fname in os.listdir(path)
            if fname.endswith(".safetensors") and "gearbox" in fname.lower()
        )
        if len(cands) == 1:
            return cands[0]
        all_st = sorted(
            os.path.join(path, fname)
            for fname in os.listdir(path)
            if fname.endswith(".safetensors")
        )
        if len(all_st) == 1:
            return all_st[0]
        if len(cands) > 1:
            raise ValueError(f"Ambiguous Gearbox v2 .safetensors files in '{path}': {cands}")
        raise FileNotFoundError(f"No Gearbox v2 .safetensors asset found in directory '{path}'.")
    raise FileNotFoundError(f"Gearbox v2 asset path not found: {path}")


def _read_gearbox_config_metadata(path: str) -> Dict[str, Any]:
    stem, _ = os.path.splitext(path)
    cfg_path = f"{stem}_config.json"
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Gearbox config '{cfg_path}' must be a JSON object.")
        return data
    try:
        with safe_open(path, framework="numpy") as f:
            meta = f.metadata()
        if isinstance(meta, dict):
            if meta.get("gearbox_config"):
                raw = meta["gearbox_config"]
                parsed = json.loads(raw) if isinstance(raw, str) else raw
                if isinstance(parsed, dict):
                    if "format" not in parsed and meta.get("format"):
                        parsed["format"] = meta["format"]
                    return parsed
            if meta.get("format"):
                return {"format": meta["format"]}
    except Exception:
        pass
    return {}


def load_gearbox_v2_safetensors(
    path: str,
    prefix: str = "qwen3_8b_gearbox_v2",
) -> GearboxRuntimeConfig:
    """
    Load an upstream `invoker #021` Gearbox v2 single-clutch artifact (`.safetensors` + `_config.json` or
    embedded `gearbox_config` metadata), accepting `gearbox_v2_clutch` and single-clutch `gearbox_v2_stage1a`.
    """
    st_path = _resolve_gearbox_safetensors_path(path, prefix=prefix)
    tensors = _load_bridge_raw_tensors(st_path)
    cfg = _read_gearbox_config_metadata(st_path)

    raw_fmt = cfg.get("format")
    fmt = str(raw_fmt).strip() if raw_fmt is not None else GEARBOX_CLUTCH_FORMAT_ID
    if fmt == "gearbox_v2_multigear" or fmt not in GEARBOX_FORMAT_IDS:
        raise ValueError(
            f"Unsupported or retired multi-gear Gearbox format '{fmt}' in '{st_path}'; "
            f"expected one of {sorted(GEARBOX_FORMAT_IDS)}."
        )

    fade_sec = cfg.get("fade_schedule") if isinstance(cfg.get("fade_schedule"), dict) else {}
    raw_fade_start = _pick_first_non_none(
        fade_sec.get("fade_start_step"),
        cfg.get("fade_start_step"),
        64,
    )
    raw_fade_biases = _pick_first_non_none(
        fade_sec.get("fade_biases"),
        cfg.get("fade_biases"),
        (-2.0, -5.0, -10.0, -10000.0),
    )
    fade_schedule = GearboxFadeSchedule(
        fade_start_step=int(raw_fade_start) if raw_fade_start is not None else None,
        fade_biases=tuple(float(x) for x in raw_fade_biases),
    )

    tracks_cfg = cfg.get("tracks") if isinstance(cfg.get("tracks"), dict) else {}
    top_dial_sec = cfg.get("dial") if isinstance(cfg.get("dial"), dict) else {}
    top_gears_sec = cfg.get("gears") if isinstance(cfg.get("gears"), dict) else {}

    discovered_langs: List[str] = []
    if isinstance(cfg.get("langs"), (list, tuple)) and cfg["langs"]:
        discovered_langs = [str(l).strip().lower() for l in cfg["langs"]]
    elif tracks_cfg:
        discovered_langs = sorted(str(l).strip().lower() for l in tracks_cfg.keys())
    else:
        lang_set: Set[str] = set()
        for k in tensors.keys():
            m = re.match(r"^([a-z]{2})__dial_prose_W_enc$", k)
            if m:
                lang_set.add(m.group(1))
        discovered_langs = sorted(lang_set)

    if not discovered_langs:
        raise ValueError(f"Could not discover any language tracks in Gearbox v2 asset '{st_path}'.")

    tracks: Dict[str, GearboxTrackConfig] = {}
    for lang in discovered_langs:
        t_sec = tracks_cfg.get(lang) if isinstance(tracks_cfg.get(lang), dict) else {}
        d_sec = t_sec.get("dial") if isinstance(t_sec.get("dial"), dict) else top_dial_sec
        dial_layer = int(
            _pick_first_non_none(
                t_sec.get("dial_layer"),
                d_sec.get("layer"),
                cfg.get("dial_layer"),
                12,
            )
        )
        prose_sec = d_sec.get("prose") if isinstance(d_sec.get("prose"), dict) else {}
        tech_sec = d_sec.get("tech") if isinstance(d_sec.get("tech"), dict) else {}
        prose_apply_b_dec = bool(
            _pick_first_non_none(
                prose_sec.get("apply_b_dec_to_input"),
                d_sec.get("prose_apply_b_dec_to_input"),
                d_sec.get("apply_b_dec_to_input"),
                cfg.get("apply_b_dec_to_input"),
                False,
            )
        )
        tech_apply_b_dec = bool(
            _pick_first_non_none(
                tech_sec.get("apply_b_dec_to_input"),
                d_sec.get("tech_apply_b_dec_to_input"),
                d_sec.get("apply_b_dec_to_input"),
                cfg.get("apply_b_dec_to_input"),
                False,
            )
        )

        p_prefix = f"{lang}__dial_prose"
        t_prefix = f"{lang}__dial_tech"
        slice_prose = AlidadeDialSlice(
            layer=dial_layer,
            factor_name="A",
            feature_indices=np.ascontiguousarray(tensors[f"{p_prefix}_feature_indices"], dtype=np.int64),
            W_enc=np.ascontiguousarray(tensors[f"{p_prefix}_W_enc"], dtype=np.float32),
            b_enc=np.ascontiguousarray(tensors[f"{p_prefix}_b_enc"], dtype=np.float32),
            theta=np.ascontiguousarray(tensors[f"{p_prefix}_theta"], dtype=np.float32),
            ref_levels_p75=np.ascontiguousarray(tensors[f"{p_prefix}_ref_levels_p75"], dtype=np.float32),
            apply_b_dec_to_input=prose_apply_b_dec,
            b_dec=(
                np.ascontiguousarray(tensors[f"{p_prefix}_b_dec"], dtype=np.float32)
                if f"{p_prefix}_b_dec" in tensors
                else None
            ),
        )
        slice_tech = AlidadeDialSlice(
            layer=dial_layer,
            factor_name="B",
            feature_indices=np.ascontiguousarray(tensors[f"{t_prefix}_feature_indices"], dtype=np.int64),
            W_enc=np.ascontiguousarray(tensors[f"{t_prefix}_W_enc"], dtype=np.float32),
            b_enc=np.ascontiguousarray(tensors[f"{t_prefix}_b_enc"], dtype=np.float32),
            theta=np.ascontiguousarray(tensors[f"{t_prefix}_theta"], dtype=np.float32),
            ref_levels_p75=np.ascontiguousarray(tensors[f"{t_prefix}_ref_levels_p75"], dtype=np.float32),
            apply_b_dec_to_input=tech_apply_b_dec,
            b_dec=(
                np.ascontiguousarray(tensors[f"{t_prefix}_b_dec"], dtype=np.float32)
                if f"{t_prefix}_b_dec" in tensors
                else None
            ),
        )

        track_gears_meta = t_sec.get("gears") if isinstance(t_sec.get("gears"), dict) else top_gears_sec
        gear_prefix_re = re.compile(rf"^{re.escape(lang)}__gear_(.+)__p_soft$")
        tensor_gear_names = sorted(
            m.group(1)
            for k in tensors.keys()
            for m in [gear_prefix_re.match(k)]
            if m is not None
        )
        cand_gear_names: List[str] = list(tensor_gear_names)
        if isinstance(track_gears_meta, dict):
            for g_name in track_gears_meta.keys():
                if g_name not in cand_gear_names and f"{lang}__gear_{g_name}__p_soft" in tensors:
                    cand_gear_names.append(g_name)

        if not cand_gear_names:
            raise ValueError(f"No gear p_soft tensors found for lang='{lang}' in '{st_path}'.")
        if cand_gear_names != [CANONICAL_GEARBOX_CLUTCH_NAME]:
            raise ValueError(
                f"Gearbox track '{lang}' in '{st_path}' must contain strictly single clutch "
                f"'{CANONICAL_GEARBOX_CLUTCH_NAME}', got {cand_gear_names}."
            )

        gears_dict: Dict[str, GearboxGearEntry] = {}
        for g_name in cand_gear_names:
            p_soft_arr = np.ascontiguousarray(tensors[f"{lang}__gear_{g_name}__p_soft"], dtype=np.float32)
            g_meta = (
                track_gears_meta.get(g_name)
                if isinstance(track_gears_meta, dict) and isinstance(track_gears_meta.get(g_name), dict)
                else {}
            )
            gears_dict[g_name] = GearboxGearEntry(
                gear_name=g_name,
                lang=lang,
                p_soft=p_soft_arr,
                r0=float(_pick_first_non_none(g_meta.get("r0"), 1.0)),
                manifold_band_ratio=float(_pick_first_non_none(g_meta.get("manifold_band_ratio"), 0.25)),
                k_soft=int(_pick_first_non_none(g_meta.get("k_soft"), p_soft_arr.shape[0])),
                system_prompt=str(_pick_first_non_none(g_meta.get("system_prompt"), "")),
                kl_window_tokens=int(_pick_first_non_none(g_meta.get("kl_window_tokens"), 48)),
                slot_mode=str(_pick_first_non_none(g_meta.get("slot_mode"), "turn_local_pre_assistant")),
            )

        default_gear = str(
            _pick_first_non_none(
                t_sec.get("default_gear"),
                cfg.get("default_gear"),
                "P_prose" if "P_prose" in gears_dict else cand_gear_names[0],
            )
        )
        tracks[lang] = GearboxTrackConfig(
            lang=lang,
            dial_layer=dial_layer,
            slice_prose_intent=slice_prose,
            slice_tech_intent=slice_tech,
            w_prose=np.ascontiguousarray(tensors[f"{lang}__dial_w_prose"], dtype=np.float32),
            w_tech=np.ascontiguousarray(tensors[f"{lang}__dial_w_tech"], dtype=np.float32),
            bias=float(_pick_first_non_none(d_sec.get("bias"), cfg.get("bias"), -0.6493061443340549)),
            temperature=float(_pick_first_non_none(d_sec.get("temperature"), cfg.get("temperature"), 0.5)),
            gate_deadzone=float(_pick_first_non_none(d_sec.get("gate_deadzone"), cfg.get("gate_deadzone"), 0.25)),
            latest_turn_window_tokens=int(
                _pick_first_non_none(
                    d_sec.get("latest_turn_window_tokens"), cfg.get("latest_turn_window_tokens"), 96
                )
            ),
            skip_prefix_positions=int(
                _pick_first_non_none(
                    d_sec.get("skip_prefix_positions"), cfg.get("skip_prefix_positions"), 2
                )
            ),
            gears=gears_dict,
            default_gear=default_gear,
        )

    stem_name = os.path.splitext(os.path.basename(st_path))[0]
    return GearboxRuntimeConfig(
        gearbox_id=str(_pick_first_non_none(cfg.get("gearbox_id"), stem_name)),
        format_id=fmt,
        model_repo=str(_pick_first_non_none(cfg.get("model_repo"), cfg.get("base_model"), "Qwen/Qwen3-8B")),
        tracks=tracks,
        fade_schedule=fade_schedule,
        require_chat_turn=bool(_pick_first_non_none(cfg.get("require_chat_turn"), True)),
    )


def save_gearbox_v2_safetensors(
    path: str,
    config: GearboxRuntimeConfig,
) -> Tuple[str, str]:
    """Serialize a single-clutch `GearboxRuntimeConfig` (`gearbox_v2_clutch`) into `.safetensors` + `_config.json`."""
    if os.path.isdir(path) or not path.endswith(".safetensors"):
        os.makedirs(path, exist_ok=True)
        out_st_path = os.path.join(path, f"{config.gearbox_id}.safetensors")
    else:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        out_st_path = path

    fmt = GEARBOX_CLUTCH_FORMAT_ID

    tensors: Dict[str, np.ndarray] = {}
    tracks_cfg: Dict[str, Any] = {}
    for lang, tr in sorted(config.tracks.items()):
        sp = tr.slice_prose_intent
        st = tr.slice_tech_intent
        assert sp is not None and st is not None
        tensors[f"{lang}__dial_prose_feature_indices"] = np.ascontiguousarray(sp.feature_indices, dtype=np.int64)
        tensors[f"{lang}__dial_prose_W_enc"] = np.ascontiguousarray(sp.W_enc, dtype=np.float32)
        tensors[f"{lang}__dial_prose_b_enc"] = np.ascontiguousarray(sp.b_enc, dtype=np.float32)
        tensors[f"{lang}__dial_prose_theta"] = np.ascontiguousarray(sp.theta, dtype=np.float32)
        tensors[f"{lang}__dial_prose_ref_levels_p75"] = np.ascontiguousarray(sp.ref_levels_p75, dtype=np.float32)
        if sp.b_dec is not None:
            tensors[f"{lang}__dial_prose_b_dec"] = np.ascontiguousarray(sp.b_dec, dtype=np.float32)

        tensors[f"{lang}__dial_tech_feature_indices"] = np.ascontiguousarray(st.feature_indices, dtype=np.int64)
        tensors[f"{lang}__dial_tech_W_enc"] = np.ascontiguousarray(st.W_enc, dtype=np.float32)
        tensors[f"{lang}__dial_tech_b_enc"] = np.ascontiguousarray(st.b_enc, dtype=np.float32)
        tensors[f"{lang}__dial_tech_theta"] = np.ascontiguousarray(st.theta, dtype=np.float32)
        tensors[f"{lang}__dial_tech_ref_levels_p75"] = np.ascontiguousarray(st.ref_levels_p75, dtype=np.float32)
        if st.b_dec is not None:
            tensors[f"{lang}__dial_tech_b_dec"] = np.ascontiguousarray(st.b_dec, dtype=np.float32)

        tensors[f"{lang}__dial_w_prose"] = np.ascontiguousarray(tr.w_prose, dtype=np.float32)
        tensors[f"{lang}__dial_w_tech"] = np.ascontiguousarray(tr.w_tech, dtype=np.float32)

        gears_cfg: Dict[str, Any] = {}
        for g_name, g_entry in tr.gears.items():
            tensors[f"{lang}__gear_{g_name}__p_soft"] = np.ascontiguousarray(g_entry.p_soft, dtype=np.float32)
            gears_cfg[g_name] = {
                "r0": float(g_entry.r0),
                "manifold_band_ratio": float(g_entry.manifold_band_ratio),
                "k_soft": int(g_entry.k_soft),
                "system_prompt": g_entry.system_prompt,
                "kl_window_tokens": int(g_entry.kl_window_tokens),
                "slot_mode": g_entry.slot_mode,
            }

        tracks_cfg[lang] = {
            "dial_layer": int(tr.dial_layer),
            "default_gear": tr.default_gear,
            "dial": {
                "layer": int(tr.dial_layer),
                "bias": float(tr.bias),
                "temperature": float(tr.temperature),
                "gate_deadzone": float(tr.gate_deadzone),
                "latest_turn_window_tokens": int(tr.latest_turn_window_tokens),
                "skip_prefix_positions": int(tr.skip_prefix_positions),
                "prose_apply_b_dec_to_input": bool(sp.apply_b_dec_to_input),
                "tech_apply_b_dec_to_input": bool(st.apply_b_dec_to_input),
            },
            "gears": gears_cfg,
        }

    first_lang = sorted(config.tracks.keys())[0]
    gearbox_cfg: Dict[str, Any] = {
        "format": fmt,
        "gearbox_id": config.gearbox_id,
        "model_repo": config.model_repo,
        "langs": sorted(config.tracks.keys()),
        "require_chat_turn": bool(config.require_chat_turn),
        "fade_schedule": {
            "fade_start_step": (
                int(config.fade_schedule.fade_start_step)
                if config.fade_schedule.fade_start_step is not None
                else None
            ),
            "fade_biases": [float(b) for b in config.fade_schedule.fade_biases],
        },
        "dial": tracks_cfg[first_lang]["dial"],
        "gears": tracks_cfg[first_lang]["gears"],
        "default_gear": tracks_cfg[first_lang]["default_gear"],
        "tracks": tracks_cfg,
    }

    metadata = {
        "format": fmt,
        "gearbox_config": json.dumps(gearbox_cfg, ensure_ascii=False),
    }
    save_safetensors_numpy(tensors, out_st_path, metadata=metadata)

    stem, _ = os.path.splitext(out_st_path)
    cfg_path = f"{stem}_config.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(gearbox_cfg, f, ensure_ascii=False, indent=2)

    return out_st_path, cfg_path


class DynamicThresholdPlasticityController:
    """
    False Free Will v2 Cross-Turn Dynamic Threshold Sensitization Controller (`theta_t`).

    Maintains a bounded scalar warmth state `s_t in [0.0, 1.0]` that lowers SAE gating thresholds:
        `theta_t = theta_base - s_t * sensitivity_G`
    enabling subconscious post-amnesia behavioral warmth without global residual bias or `c_t` inflation.
    """

    def __init__(
        self,
        s_0: float = 0.0,
        gamma: float = 0.70,
        auto_trigger: bool = True,
        trigger_threshold: float = 0.15,
        shock_gain: float = 1.5,
        min_epsilon: float = 1e-4,
    ):
        self.gamma = gamma
        self.s_t: float = float(np.clip(float(s_0), 0.0, 1.0))
        self.auto_trigger: bool = bool(auto_trigger)
        self.trigger_threshold: float = float(trigger_threshold)
        self.shock_gain: float = float(shock_gain)
        self.min_epsilon: float = float(min_epsilon)
        self.last_resonance_score: float = 0.0

    @property
    def gamma(self) -> float:
        return self._gamma

    @gamma.setter
    def gamma(self, value: float) -> None:
        g = float(value)
        if not (0.0 < g < 1.0):
            raise ValueError(f"gamma must strictly satisfy 0.0 < gamma < 1.0, got {value}.")
        self._gamma = g

    def set_warmth(self, s: float) -> float:
        self.s_t = float(np.clip(float(s), 0.0, 1.0))
        return self.s_t

    def apply_shock(self, delta_s: float = 1.0) -> float:
        self.s_t = float(np.clip(self.s_t + float(delta_s), 0.0, 1.0))
        return self.s_t

    def step_decay(self, steps: int = 1) -> float:
        n_steps = int(steps)
        if n_steps < 0:
            raise ValueError(f"steps must be >= 0, got {steps}.")
        if n_steps == 0:
            return self.s_t
        self.s_t = float(self.s_t * (self._gamma ** n_steps))
        if self.s_t < self.min_epsilon:
            self.s_t = 0.0
        return self.s_t

    def reset(self) -> None:
        self.s_t = 0.0
        self.last_resonance_score = 0.0

    def effective_theta(
        self,
        theta_base: np.ndarray,
        sensitivity_G: Optional[np.ndarray],
    ) -> np.ndarray:
        theta_arr = np.asarray(theta_base, dtype=np.float32)
        if sensitivity_G is not None and self.s_t > 0.0:
            g_arr = np.asarray(sensitivity_G, dtype=np.float32).reshape(theta_arr.shape)
            return (theta_arr - float(self.s_t) * g_arr).astype(np.float32)
        return theta_arr.copy()

    def score_prompt_resonance(
        self,
        hidden_states: np.ndarray,
        slices: Sequence[LayerSaeSlice],
    ) -> float:
        """
        Score endogenous prompt resonance against base unshifted positive SAE features on non-sink tokens.

        Computes per-token top-k (`k = max(1, M_pos // 4)`) mean relative intensity (`pre / max(c_base, 0.25)`
        when `pre > theta_pos` and `pre > 0`) and combines 85th-percentile and max token response (`0.25 * q85 + 0.75 * max`)
        so concrete episodic mentions in multi-token prompts strongly register (`>= 0.3-1.0`) while unrelated
        neutral prompts remain near `0.0` (`< trigger_threshold`).
        """
        if not slices:
            return 0.0
        h_arr = np.asarray(hidden_states, dtype=np.float32)
        if h_arr.size == 0 or h_arr.ndim < 2:
            return 0.0
        h_2d = h_arr.reshape(-1, h_arr.shape[-1])
        if h_2d.shape[0] == 0:
            return 0.0

        best_resonance = 0.0
        for sl in slices:
            if sl.W_enc_pos.ndim != 2 or sl.W_enc_pos.shape[0] <= 0:
                continue
            m_pos = int(sl.W_enc_pos.shape[0])
            pre = h_2d @ sl.W_enc_pos.T + sl.b_enc_pos
            active = (pre > sl.theta_pos) & (pre > 0.0)
            denom = np.maximum(sl.target_levels_pos, 0.25)
            rel = np.where(active, np.maximum(pre, 0.0) / denom, 0.0)

            k = max(1, m_pos // 4)
            if k >= m_pos:
                tok_scores = np.mean(rel, axis=-1)
            else:
                top_vals = np.partition(rel, m_pos - k, axis=-1)[:, -k:]
                tok_scores = np.mean(top_vals, axis=-1)

            q85_tok = float(np.quantile(tok_scores, 0.85))
            max_tok = float(np.max(tok_scores))
            sl_res = 0.25 * q85_tok + 0.75 * max_tok
            if sl_res > best_resonance:
                best_resonance = sl_res

        return float(best_resonance)

    def observe_and_update(
        self,
        resonance_score: float,
        decay_first: bool = True,
    ) -> float:
        res = float(resonance_score)
        self.last_resonance_score = res
        if decay_first:
            self.step_decay(1)
        if self.auto_trigger and res > self.trigger_threshold:
            delta = self.shock_gain * (res - self.trigger_threshold)
            self.s_t = float(np.clip(self.s_t + delta, 0.0, 1.0))
        return self.s_t


class LegacyWaterLevelController:
    """
    False Free Will v1 Pure-`c_t` Water-Level Baseline Controller (for ablation/comparison).

    Inflates target feature levels `c_t = c_base + eta * delta_c` while keeping gating thresholds fixed
    at `theta_base` (which fails on neutral inputs whenever `pre < theta_base - band_width`).
    """

    def __init__(
        self,
        c_base: Sequence[float],
        delta_c: Optional[Sequence[float]] = None,
        gamma: float = 0.70,
    ):
        g = float(gamma)
        if not (0.0 < g < 1.0):
            raise ValueError(f"gamma must strictly satisfy 0.0 < gamma < 1.0, got {gamma}.")
        self.gamma: float = g
        self.c_base: np.ndarray = np.ascontiguousarray(c_base, dtype=np.float32).reshape(-1)
        if delta_c is not None:
            dc = np.ascontiguousarray(delta_c, dtype=np.float32).reshape(-1)
            if dc.shape != self.c_base.shape:
                raise ValueError(
                    f"delta_c shape {dc.shape} must match c_base shape {self.c_base.shape}."
                )
            self.delta_c: np.ndarray = dc
        else:
            self.delta_c = np.maximum(self.c_base, 0.5).astype(np.float32)
        self.c_t: np.ndarray = self.c_base.copy()

    def apply_shock(self, eta: float = 2.0) -> np.ndarray:
        self.c_t = (self.c_t + float(eta) * self.delta_c).astype(np.float32)
        return self.c_t.copy()

    def step_decay(self, steps: int = 1) -> np.ndarray:
        n_steps = int(steps)
        if n_steps < 0:
            raise ValueError(f"steps must be >= 0, got {steps}.")
        if n_steps == 0:
            return self.c_t.copy()
        diff = (self.gamma ** n_steps) * (self.c_t - self.c_base)
        if float(np.linalg.norm(diff)) < 1e-4:
            self.c_t = self.c_base.copy()
        else:
            self.c_t = (self.c_base + diff).astype(np.float32)
        return self.c_t.copy()

    def distance_from_base(self) -> float:
        return float(
            np.linalg.norm(self.c_t.astype(np.float64) - self.c_base.astype(np.float64), ord=2)
        )

    def reset(self) -> None:
        self.c_t = self.c_base.copy()


@dataclass
class CartridgeRuntimeConfig:
    """Framework-agnostic runtime representation of a v2.0, v2.1, or v2.2 Cartridge bundle."""

    name: str = "Unnamed"
    version: str = "2.0"
    base_model: str = ""
    cartridge_dir: str = ""
    manifest: Dict[str, Any] = field(default_factory=dict)

    # Style steering configuration
    style_type: str = "none"  # "sae_soft_clamp" | "none"
    style_layers: List[int] = field(default_factory=list)
    style_coeff: float = 1.0  # alpha for v2 sae_soft_clamp (default 1.0)

    # v2 SAE Soft Clamping sub-dictionary arrays (single-slice / v2.0 compatibility)
    W_enc_slice: Optional[np.ndarray] = None      # [M, d_model] float32
    W_dec_slice: Optional[np.ndarray] = None      # [d_model, M] float32 (unit L2 columns)
    b_enc_slice: Optional[np.ndarray] = None      # [M] float32
    theta_slice: Optional[np.ndarray] = None      # [M] float32
    target_levels: Optional[np.ndarray] = None    # [M] float32
    feature_indices: Optional[np.ndarray] = None  # [M] int32
    beta: float = 4.0
    max_delta_ratio: float = 0.25
    clamp_prefill_mode: str = "non_special"       # "non_special" | "decode_or_last" | "all"

    # Concept steering configuration
    concept_mode: str = "lexical_match_only"      # "lexical_match_only" | "sae_slice" | "sae_sensitized" | "none"
    concept_layers: List[int] = field(default_factory=list)
    concept_coeff: float = 0.5
    keyword_patches: Dict[str, np.ndarray] = field(default_factory=dict)  # {term: [d_model]}

    # Logic soft prompt configuration (Prefix-Tuning)
    logic_prompt: Optional[np.ndarray] = None     # [num_soft_tokens, d_model] float32
    logic_coeff: float = 1.0

    # Special control token IDs to mask out (`0.0`) during steering
    special_token_ids: Set[int] = field(default_factory=set)

    # Cartridge v2.1 multi-layer bidirectional zero-softplus runtime fields
    clamp_mode: str = "legacy_v2_0_softplus"      # "group_b_threshold_band" | "group_a_active_only" | "legacy_v2_0_softplus"
    layer_slices: Dict[int, List[LayerSaeSlice]] = field(default_factory=dict)
    alpha_pos_by_layer: Dict[int, float] = field(default_factory=dict)
    alpha_neg_by_layer: Dict[int, float] = field(default_factory=dict)
    max_delta_ratio_by_layer: Dict[int, float] = field(default_factory=dict)
    skip_prefix_positions: int = 2
    warmth_state_s: float = 0.0

    # False Free Will v2 plasticity defaults & v1 ablation override
    warmth_gamma: float = 0.70
    warmth_auto_trigger: bool = True
    warmth_trigger_threshold: float = 0.15
    warmth_shock_gain: float = 1.5
    dynamic_c_t_override_by_layer: Dict[int, np.ndarray] = field(default_factory=dict)

    # Cartridge v2.2 Slot 5: Conditional Dormant Synaptic Bridges (Phase 1 stateless)
    bridges: List[SynapticBridgeItem] = field(default_factory=list)
    bridges_state_mode: str = "per_turn_stateless"
    bridges_enabled: bool = True
    bridge_coeff: float = 1.0
    bridge_marginal_max_delta_ratio: float = 0.0
    bridge_combined_max_delta_ratio: float = 0.38

    # Alidade Console BIOS Prose Clutch (Declarative Upstream invoker #018)
    alidade: Optional[AlidadeRuntimeConfig] = None
    alidade_enabled: bool = True
    alidade_enable_clutch: bool = True
    alidade_clutch_console_scale: float = 0.0
    alidade_require_chat_turn: bool = True

    # Gearbox v2 Turn-Local Ephemeral Clutch (Declarative Upstream invoker #021)
    gearbox: Optional[GearboxRuntimeConfig] = None
    gearbox_enabled: bool = True
    gearbox_lang_override: Optional[str] = None
    gearbox_fade_schedule_override: Optional[GearboxFadeSchedule] = None
    gearbox_require_chat_turn: Optional[bool] = None

    # Cartridge v2.3 Slot 4: Compound Concept Prism Facets & Turn-Local Ephemeral Micro-Capsules
    faceted_concepts: Optional[FacetedConceptConfig] = None
    faceted_concepts_enabled: bool = True
    concept_stage: Optional[int] = None
    concept_top_k_override: Optional[int] = None

    # Cartridge v2.3 Slot 3: Attitude Metadata Stub (plugin seam for invoker #025)
    attitude_meta: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        self.bridge_marginal_max_delta_ratio = float(self.bridge_marginal_max_delta_ratio)
        if self.bridge_marginal_max_delta_ratio < 0.0:
            raise ValueError(
                f"bridge_marginal_max_delta_ratio must be >= 0.0, got {self.bridge_marginal_max_delta_ratio}."
            )
        self.bridge_combined_max_delta_ratio = float(self.bridge_combined_max_delta_ratio)
        if not (0.0 < self.bridge_combined_max_delta_ratio <= 1.0):
            raise ValueError(
                f"bridge_combined_max_delta_ratio must be in (0.0, 1.0], got {self.bridge_combined_max_delta_ratio}."
            )
        if self.concept_stage is not None:
            self.concept_stage = int(self.concept_stage)
            if self.concept_stage < 1:
                raise ValueError(f"concept_stage must be >= 1, got {self.concept_stage}.")
        if self.concept_top_k_override is not None:
            self.concept_top_k_override = int(self.concept_top_k_override)
            if self.concept_top_k_override < 1:
                raise ValueError(
                    f"concept_top_k_override must be >= 1, got {self.concept_top_k_override}."
                )


def resolve_backend_name(backend: str = "auto") -> str:
    """
    Resolve backend identifier (`'auto' | 'mlx' | 'torch'`).
    Priority for `'auto'`: CUDA (`'torch'`) -> Darwin with `mlx.core` (`'mlx'`) -> `'torch'`.
    """
    b = (backend or "auto").strip().lower()
    if b in ("pt", "pytorch", "cuda"):
        return "torch"
    if b in ("mlx", "torch"):
        return b
    if b != "auto":
        raise ValueError(f"Unsupported backend '{backend}'. Expected 'auto', 'mlx', or 'torch'.")

    # 1. Check CUDA availability first
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            if torch.cuda.is_available():
                return "torch"
        except Exception:
            pass

    # 2. Check Apple Silicon MLX on macOS
    if sys.platform == "darwin" and importlib.util.find_spec("mlx.core") is not None:
        try:
            import mlx.core as _mx  # noqa: F401

            return "mlx"
        except Exception:
            pass

    # 3. Default fallback
    return "torch"


def create_backend(
    backend: str = "auto",
    precision: str = "auto",
    **kwargs: Any,
) -> "CartridgeBackend":
    """Factory creating `MLXBackend` or `TorchBackend` with lazy framework imports."""
    resolved = resolve_backend_name(backend)
    if resolved == "mlx":
        from pipeline.backends.mlx_backend import MLXBackend

        return MLXBackend(precision=precision, **kwargs)
    else:
        from pipeline.backends.torch_backend import TorchBackend

        return TorchBackend(precision=precision, **kwargs)


def _resolve_attr_chain(root: Any, chain: str) -> Optional[Any]:
    cur = root
    if not chain:
        return cur
    for part in chain.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


# Candidate attribute paths ordered from most specific (multimodal Qwen3.5) to standard CausalLM
_LAYER_CHAIN_CANDIDATES: Tuple[str, ...] = (
    "language_model.model.layers",        # MLX Qwen3.5 (Model -> TextModel -> Qwen3_5TextModel.layers)
    "model.language_model.model.layers",  # Nested multimodal causal wrapper
    "model.language_model.layers",        # HF Qwen3_5ForConditionalGeneration -> Qwen3_5Model -> Qwen3_5TextModel.layers
    "language_model.layers",              # Direct language_model wrapper
    "model.layers",                       # Standard Llama / Qwen2 / Qwen3 / Qwen3_5ForCausalLM / Gemma
    "layers",                             # Unwrapped text backbone / toy CausalLM
    "transformer.h",                      # GPT-2 / Qwen1 / Falcon
    "model.decoder.layers",               # OPT / BART decoder
)

_EMBED_CHAIN_CANDIDATES: Tuple[Tuple[str, str], ...] = (
    ("language_model.model", "embed_tokens"),
    ("model.language_model.model", "embed_tokens"),
    ("model.language_model", "embed_tokens"),
    ("language_model", "embed_tokens"),
    ("model", "embed_tokens"),
    ("", "embed_tokens"),
    ("transformer", "wte"),
    ("model.decoder", "embed_tokens"),
)


def get_transformer_layers(model: Any) -> Any:
    """
    Locate the sequence/list of transformer decoder layers across standard CausalLMs
    and multimodal wrappers (such as `Qwen3.5` in both MLX and HuggingFace Transformers).
    """
    for chain in _LAYER_CHAIN_CANDIDATES:
        candidate = _resolve_attr_chain(model, chain)
        if candidate is not None and hasattr(candidate, "__len__") and hasattr(candidate, "__getitem__"):
            return candidate
    raise AttributeError(
        f"Cannot locate transformer layers on model of type '{type(model).__name__}'. "
        f"Checked paths: {_LAYER_CHAIN_CANDIDATES}"
    )


def get_embed_tokens(model: Any) -> Any:
    """Locate the token embedding layer (`embed_tokens` / `wte`) on CausalLM or multimodal `Qwen3.5`."""
    for parent_chain, attr_name in _EMBED_CHAIN_CANDIDATES:
        parent = _resolve_attr_chain(model, parent_chain)
        if parent is not None and hasattr(parent, attr_name):
            emb = getattr(parent, attr_name)
            if emb is not None:
                return emb

    if hasattr(model, "get_input_embeddings") and callable(model.get_input_embeddings):
        emb = model.get_input_embeddings()
        if emb is not None:
            return emb

    raise AttributeError(
        f"Cannot locate token embedding module on model of type '{type(model).__name__}'."
    )


def set_embed_tokens(model: Any, new_embed: Any) -> None:
    """Replace the token embedding layer (`embed_tokens` / `wte`) in-place on CausalLM or multimodal `Qwen3.5`."""
    for parent_chain, attr_name in _EMBED_CHAIN_CANDIDATES:
        parent = _resolve_attr_chain(model, parent_chain)
        if parent is not None and hasattr(parent, attr_name) and getattr(parent, attr_name) is not None:
            setattr(parent, attr_name, new_embed)
            return

    if hasattr(model, "set_input_embeddings") and callable(model.set_input_embeddings):
        model.set_input_embeddings(new_embed)
        return

    raise AttributeError(
        f"Cannot replace token embedding module on model of type '{type(model).__name__}'."
    )


def _default_model_cache_roots() -> List[str]:
    roots: List[str] = []
    for env_key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        val = os.environ.get(env_key)
        if val:
            roots.append(os.path.expanduser(val))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(os.path.join(os.path.expanduser(hf_home), "hub"))
    roots.extend(
        [
            "/Users/kael/Library/XDG/data/ai-models/HF/hub",
            "/Users/kael/Library/XDG/data/ai-models/HF",
            "/Users/kael/workbench/HF/hub",
            os.path.expanduser("~/.cache/huggingface/hub"),
        ]
    )
    deduped: List[str] = []
    seen: Set[str] = set()
    for r in roots:
        abs_r = os.path.abspath(r)
        if abs_r not in seen:
            seen.add(abs_r)
            deduped.append(abs_r)
    return deduped


def _pick_snapshot_dir(repo_cache_dir: str) -> Optional[str]:
    if os.path.exists(os.path.join(repo_cache_dir, "config.json")):
        return repo_cache_dir
    snapshots_dir = os.path.join(repo_cache_dir, "snapshots")
    if os.path.isdir(snapshots_dir):
        for snap in sorted(os.listdir(snapshots_dir)):
            if snap.startswith("."):
                continue
            snap_path = os.path.join(snapshots_dir, snap)
            if os.path.exists(os.path.join(snap_path, "config.json")):
                return snap_path
    return None


def resolve_model_path(path_or_repo: str, auto_download: bool = False) -> str:
    """Resolve local HF cache directory (`snapshots/...`) or download/lookup via `huggingface_hub`."""
    if os.path.exists(path_or_repo):
        picked = _pick_snapshot_dir(path_or_repo)
        return picked if picked is not None else path_or_repo

    cleaned = path_or_repo.strip().rstrip("/\\")
    hf_dir_name = f"models--{cleaned.replace('/', '--')}" if "/" in cleaned else None
    repo_leaf = cleaned.split("/")[-1]

    for root in _default_model_cache_roots():
        if not os.path.isdir(root):
            continue
        if hf_dir_name:
            picked = _pick_snapshot_dir(os.path.join(root, hf_dir_name))
            if picked is not None:
                return picked
        picked_leaf = _pick_snapshot_dir(os.path.join(root, repo_leaf))
        if picked_leaf is not None:
            return picked_leaf

    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=path_or_repo, local_files_only=not auto_download)


def parse_layers(input_spec: Union[int, str, Sequence[int]], max_layers: int = 32) -> List[int]:
    """Parse layer spec (`42`, `'15'`, `'15,16'`, `'15-20'`, `'20+'`, or `[42]`) into sorted int list."""
    if isinstance(input_spec, int):
        return [input_spec]
    if isinstance(input_spec, (list, tuple, set)):
        return sorted(int(x) for x in input_spec)

    spec_str = str(input_spec).strip()
    if not spec_str or spec_str.lower() == "none":
        return []

    selected: Set[int] = set()
    for part in spec_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part and not part.startswith("-"):
            start_s, end_s = part.split("-", 1)
            selected.update(range(int(start_s), int(end_s) + 1))
        elif part.endswith("+"):
            start = int(part[:-1])
            selected.update(range(start, max_layers))
        else:
            selected.add(int(part))
    return sorted(selected)


def get_special_token_ids(
    tokenizer: Optional[Any] = None,
    extra_special_ids: Optional[Iterable[int]] = None,
) -> Set[int]:
    """
    Collect all special/template control token IDs (`<bos>`, `<eos>`, `<pad>`, `<|im_start|>`,
    `<|im_end|>`, etc.) from `tokenizer` plus optional `extra_special_ids`.
    """
    special_ids: Set[int] = set()
    if extra_special_ids is not None:
        for tid in extra_special_ids:
            if tid is not None and int(tid) >= 0:
                special_ids.add(int(tid))

    if tokenizer is None:
        return special_ids

    all_spec = getattr(tokenizer, "all_special_ids", None)
    if all_spec is not None:
        for tid in all_spec:
            if isinstance(tid, int) and tid >= 0:
                special_ids.add(tid)

    for attr in (
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "sep_token_id",
        "cls_token_id",
    ):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int) and val >= 0:
            special_ids.add(val)

    added_dec = getattr(tokenizer, "added_tokens_decoder", None)
    if isinstance(added_dec, dict):
        for tid, tok_obj in added_dec.items():
            if getattr(tok_obj, "special", False) and isinstance(tid, int) and tid >= 0:
                special_ids.add(tid)

    if hasattr(tokenizer, "convert_tokens_to_ids") and callable(tokenizer.convert_tokens_to_ids):
        unk_id = getattr(tokenizer, "unk_token_id", None)
        unk_tok = getattr(tokenizer, "unk_token", None)
        for tok_str in KNOWN_CONTROL_TOKEN_STRINGS:
            try:
                tid = tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0:
                    if unk_id is None or tid != unk_id or tok_str == unk_tok:
                        special_ids.add(tid)
            except Exception:
                continue

    return special_ids


def match_lexical_concept_vector(
    prompt_text: Optional[str],
    keyword_patches: Dict[str, np.ndarray],
) -> Optional[np.ndarray]:
    """
    Inspect `prompt_text` for matching concept terms in `keyword_patches`.
    If one or more terms match, return their averaged float32 delta vector `[d_model]`;
    if zero terms match, return `None` (zero cross-topic leakage).
    """
    if not prompt_text or not keyword_patches:
        return None
    matched = [
        np.asarray(vec, dtype=np.float32)
        for term, vec in keyword_patches.items()
        if term and term in prompt_text
    ]
    if not matched:
        return None
    if len(matched) == 1:
        return matched[0]
    return np.mean(np.stack(matched, axis=0), axis=0).astype(np.float32)


def _load_safetensors_dict(path: str) -> Dict[str, np.ndarray]:
    """Load a `.safetensors` tensor dictionary into float32 numpy arrays."""
    ext = os.path.splitext(path)[1].lower()
    if ext != ".safetensors":
        raise ValueError(
            f"Unsupported Cartridge weight format '{ext or '<none>'}' at '{path}'. "
            "Cartridge v2.x strictly requires '.safetensors' files."
        )
    if not os.path.isfile(path):
        return {}
    try:
        raw = load_safetensors_numpy(path)
        return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in raw.items()}
    except Exception:
        pass
    try:
        from safetensors.torch import load_file as load_st_torch

        raw_pt = load_st_torch(path, device="cpu")
        return {
            k: np.ascontiguousarray(v.detach().cpu().float().numpy(), dtype=np.float32)
            for k, v in raw_pt.items()
        }
    except Exception:
        import mlx.core as mx

        raw_mx = mx.load(path)
        return {
            k: np.ascontiguousarray(np.array(v.astype(mx.float32)), dtype=np.float32)
            for k, v in raw_mx.items()
        }


def _normalize_layer_list(val: Any) -> List[int]:
    if val is None:
        return []
    if isinstance(val, int):
        return [val]
    if isinstance(val, (list, tuple)):
        return [int(x) for x in val]
    return parse_layers(str(val))


def _load_sae_slice_section(
    cartridge_dir: str,
    section_meta: Dict[str, Any],
    default_role: str,
    cfg: CartridgeRuntimeConfig,
    require_explicit_sae: bool = False,
) -> Tuple[List[int], Optional[Dict[str, np.ndarray]]]:
    """
    Load multi-layer (`files: {layer: path}`) or single-file (`file` + `layers`) SAE slices
    for a manifest section (`style`, `cognition`, `concept`, or `logic`), strictly rejecting
    any softplus mode on v2.1 / `cognition` / `concept` / `logic` slices.
    """
    if not isinstance(section_meta, dict):
        return [], None

    has_files_map = isinstance(section_meta.get("files"), dict) and len(section_meta["files"]) > 0
    sec_type = str(section_meta.get("type", "")).strip().lower()
    sec_mode = str(section_meta.get("mode", "")).strip().lower()
    has_sae_markers = (
        has_files_map
        or ("clamp_mode" in section_meta and section_meta.get("clamp_mode") is not None)
        or sec_type in SAE_SECTION_TYPES
        or sec_mode in ("sae_slice", "sae_sensitized")
        or (default_role == "cognition" and "file" in section_meta)
    )
    if require_explicit_sae and not has_sae_markers:
        return [], None

    raw_mode = section_meta.get("clamp_mode")
    eff_mode = validate_clamp_mode(
        str(raw_mode) if raw_mode is not None else "group_b_threshold_band",
        allow_legacy_v2_0=False,
    )

    sec_alpha_pos_map = _parse_layer_float_map(section_meta.get("alpha_pos_by_layer"))
    sec_alpha_neg_map = _parse_layer_float_map(section_meta.get("alpha_neg_by_layer"))
    sec_max_ratio_map = _parse_layer_float_map(section_meta.get("max_delta_ratio_by_layer"))

    apply_b_dec = bool(section_meta.get("apply_b_dec_to_input", False))
    sec_alpha_pos = float(
        section_meta.get("default_alpha", section_meta.get("alpha", section_meta.get("default_coeff", 1.0)))
    )
    sec_alpha_neg = float(section_meta.get("default_alpha_neg", section_meta.get("alpha_neg", 1.0)))
    sec_max_ratio = (
        float(section_meta["max_delta_ratio"])
        if section_meta.get("max_delta_ratio") is not None
        else None
    )
    layer_roles = (
        section_meta.get("layer_roles")
        if isinstance(section_meta.get("layer_roles"), dict)
        else {}
    )

    loaded_layers: List[int] = []
    first_raw_slice: Optional[Dict[str, np.ndarray]] = None

    if has_files_map:
        for l_key, rel_path in sorted(section_meta["files"].items(), key=lambda kv: int(kv[0])):
            l_idx = int(l_key)
            role = str(
                layer_roles.get(str(l_idx), layer_roles.get(l_idx, default_role))
            ).strip().lower()
            rel_str = str(rel_path)
            slice_path = rel_str if os.path.isabs(rel_str) else os.path.join(cartridge_dir, rel_str)
            tensors = load_sae_slice_safetensors(slice_path)
            if first_raw_slice is None:
                first_raw_slice = tensors

            base_a_pos = sec_alpha_pos_map.get(
                l_idx, 1.0 if default_role in ("style", "concept") else sec_alpha_pos
            )
            sl_alpha_pos = cfg.alpha_pos_by_layer.get(l_idx, base_a_pos)
            sl_alpha_neg = cfg.alpha_neg_by_layer.get(
                l_idx, sec_alpha_neg_map.get(l_idx, sec_alpha_neg)
            )
            sl_max_ratio = cfg.max_delta_ratio_by_layer.get(
                l_idx, sec_max_ratio_map.get(l_idx, sec_max_ratio)
            )

            sl = LayerSaeSlice.from_slice_tensors(
                tensors=tensors,
                layer=l_idx,
                role=role,
                clamp_mode=eff_mode,
                apply_b_dec_to_input=apply_b_dec,
                alpha_pos=sl_alpha_pos,
                alpha_neg=sl_alpha_neg,
                max_delta_ratio=sl_max_ratio,
                skip_prefix_positions=cfg.skip_prefix_positions,
            )
            cfg.layer_slices.setdefault(l_idx, []).append(sl)
            loaded_layers.append(l_idx)
    elif "file" in section_meta:
        sec_layers = _normalize_layer_list(
            section_meta.get("layers")
            if "layers" in section_meta
            else section_meta.get("layer")
        )
        file_str = str(section_meta["file"])
        slice_path = file_str if os.path.isabs(file_str) else os.path.join(cartridge_dir, file_str)
        if os.path.isfile(slice_path) and sec_layers:
            tensors = load_sae_slice_safetensors(slice_path)
            first_raw_slice = tensors
            for l_idx in sec_layers:
                role = str(
                    layer_roles.get(str(l_idx), layer_roles.get(l_idx, default_role))
                ).strip().lower()
                base_a_pos = sec_alpha_pos_map.get(
                    l_idx, 1.0 if default_role in ("style", "concept") else sec_alpha_pos
                )
                sl_alpha_pos = cfg.alpha_pos_by_layer.get(l_idx, base_a_pos)
                sl_alpha_neg = cfg.alpha_neg_by_layer.get(
                    l_idx, sec_alpha_neg_map.get(l_idx, sec_alpha_neg)
                )
                sl_max_ratio = cfg.max_delta_ratio_by_layer.get(
                    l_idx, sec_max_ratio_map.get(l_idx, sec_max_ratio)
                )
                sl = LayerSaeSlice.from_slice_tensors(
                    tensors=tensors,
                    layer=l_idx,
                    role=role,
                    clamp_mode=eff_mode,
                    apply_b_dec_to_input=apply_b_dec,
                    alpha_pos=sl_alpha_pos,
                    alpha_neg=sl_alpha_neg,
                    max_delta_ratio=sl_max_ratio,
                    skip_prefix_positions=cfg.skip_prefix_positions,
                )
                cfg.layer_slices.setdefault(l_idx, []).append(sl)
                loaded_layers.append(l_idx)

    if loaded_layers and cfg.clamp_mode == "legacy_v2_0_softplus":
        cfg.clamp_mode = eff_mode

    return loaded_layers, first_raw_slice


def load_cartridge_bundle(cartridge_dir: str) -> CartridgeRuntimeConfig:
    """
    Universal Cartridge v2.x loader supporting:
      - **v2.0** cartridges (`version: "2.0"`, `style.type == "sae_soft_clamp"`,
        `style_sae_slice.safetensors`, `concept.mode == "lexical_match_only"`, `logic_prompt.safetensors`)
      - **v2.1** multi-layer Invoker/Mother-Furnace & False Free Will v2 cartridges
        (`style`/`cognition`/`concept`/`logic` SAE slices, per-layer gain & norm-cap envelopes,
        and `"plasticity"` threshold sensitization parameters)
      - **v2.2** Slot 5 `"bridges"` (`synaptic_bridge_bank`, `per_turn_stateless`, pure conjunctive
        dual-factor `A ⊗ B -> C` conditional dormant bridges) & Alidade BIOS Prose Clutch (`"2.2"`).
    """
    if not os.path.isdir(cartridge_dir):
        raise FileNotFoundError(f"Cartridge directory not found: {cartridge_dir}")

    manifest_path = os.path.join(cartridge_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"manifest.json not found in {cartridge_dir}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest: Dict[str, Any] = json.load(f)

    raw_version = manifest.get("version")
    if not isinstance(raw_version, str) or not raw_version.strip().startswith("2"):
        raise ValueError(
            f"Unsupported or missing Cartridge manifest version '{raw_version}' in '{manifest_path}'. "
            "Cartridge v1 is retired; manifest.json must explicitly specify version '2.x'."
        )
    version = raw_version.strip()
    name = str(manifest.get("name", os.path.basename(cartridge_dir)))
    base_model = str(manifest.get("base_model", ""))

    cfg = CartridgeRuntimeConfig(
        name=name,
        version=version,
        base_model=base_model,
        cartridge_dir=cartridge_dir,
        manifest=manifest,
    )

    # Top-level optional v2.1 envelope defaults
    cfg.alpha_pos_by_layer.update(_parse_layer_float_map(manifest.get("alpha_pos_by_layer")))
    cfg.alpha_neg_by_layer.update(_parse_layer_float_map(manifest.get("alpha_neg_by_layer")))
    cfg.max_delta_ratio_by_layer.update(
        _parse_layer_float_map(manifest.get("max_delta_ratio_by_layer"))
    )

    # Optional False Free Will v2 "plasticity" manifest section
    plasticity_meta = manifest.get("plasticity")
    if isinstance(plasticity_meta, dict):
        if plasticity_meta.get("gamma") is not None:
            gamma_val = float(plasticity_meta["gamma"])
            if not (0.0 < gamma_val < 1.0):
                raise ValueError(
                    f"plasticity.gamma must strictly satisfy 0.0 < gamma < 1.0, got {gamma_val}."
                )
            cfg.warmth_gamma = gamma_val
        if plasticity_meta.get("initial_warmth") is not None:
            cfg.warmth_state_s = float(
                np.clip(float(plasticity_meta["initial_warmth"]), 0.0, 1.0)
            )
        elif plasticity_meta.get("s_0") is not None:
            cfg.warmth_state_s = float(np.clip(float(plasticity_meta["s_0"]), 0.0, 1.0))
        if plasticity_meta.get("auto_trigger") is not None:
            cfg.warmth_auto_trigger = bool(plasticity_meta["auto_trigger"])
        if plasticity_meta.get("trigger_threshold") is not None:
            cfg.warmth_trigger_threshold = float(plasticity_meta["trigger_threshold"])
        if plasticity_meta.get("shock_gain") is not None:
            cfg.warmth_shock_gain = float(plasticity_meta["shock_gain"])

    # --- 1. Style / Thought Resolution ---
    style_meta = manifest.get("style") if isinstance(manifest.get("style"), dict) else {}
    if style_meta:
        s_layers = _normalize_layer_list(
            style_meta.get("layers") if "layers" in style_meta else style_meta.get("layer")
        )
    else:
        s_layers = []
    cfg.style_layers = s_layers

    cfg.skip_prefix_positions = int(
        style_meta.get("skip_prefix_positions", manifest.get("skip_prefix_positions", 2))
    )

    style_type_raw = str(style_meta.get("type", "")).strip().lower()
    if style_type_raw == "repe_vector":
        raise ValueError(
            "Cartridge v1 'repe_vector' style steering is no longer supported; use 'sae_soft_clamp'."
        )
    if "file" in style_meta and style_meta.get("file") is not None:
        if not str(style_meta["file"]).strip().lower().endswith(".safetensors"):
            raise ValueError(
                f"Unsupported style weight file '{style_meta['file']}': Cartridge v2.x strictly requires '.safetensors'."
            )
    has_style_files = isinstance(style_meta.get("files"), dict) and len(style_meta["files"]) > 0
    has_style_clamp_mode = "clamp_mode" in style_meta and style_meta.get("clamp_mode") is not None
    raw_style_clamp_mode = (
        str(style_meta.get("clamp_mode", "")).strip().lower() if has_style_clamp_mode else ""
    )
    is_legacy_v2_0_single_style = (
        not has_style_files
        and "file" in style_meta
        and raw_style_clamp_mode in ("softplus_floor", "legacy_v2_0_softplus")
        and not isinstance(manifest.get("cognition"), dict)
        and str(style_meta.get("apply_b_dec_to_input", "")).strip().lower() != "false"
    )
    sae_slice_rel = style_meta.get("file", "style_sae_slice.safetensors")
    sae_slice_path = os.path.join(cartridge_dir, sae_slice_rel)

    if has_style_files or (has_style_clamp_mode and not is_legacy_v2_0_single_style):
        # v2.1 Multi-layer or explicit clamp_mode path (softplus strictly forbidden)
        loaded_style_layers, first_slice = _load_sae_slice_section(
            cartridge_dir=cartridge_dir,
            section_meta=style_meta,
            default_role="style",
            cfg=cfg,
            require_explicit_sae=False,
        )
        cfg.style_type = "sae_soft_clamp"
        if not cfg.style_layers and loaded_style_layers:
            cfg.style_layers = sorted(loaded_style_layers)
        cfg.style_coeff = float(
            style_meta.get("default_alpha", style_meta.get("alpha", style_meta.get("default_coeff", 1.0)))
        )
        cfg.beta = float(style_meta.get("beta", 4.0))
        if style_meta.get("max_delta_ratio") is not None:
            cfg.max_delta_ratio = float(style_meta["max_delta_ratio"])
        cfg.clamp_prefill_mode = str(style_meta.get("clamp_prefill_mode", "non_special"))

        # Populate legacy single-slice attributes from the first loaded style slice
        if cfg.style_layers:
            first_l = cfg.style_layers[0]
            first_list = cfg.layer_slices.get(first_l, [])
            if first_list:
                sl0 = first_list[0]
                if sl0.W_enc_pos.size > 0:
                    cfg.W_enc_slice = sl0.W_enc_pos
                    cfg.W_dec_slice = sl0.W_dec_pos
                    cfg.b_enc_slice = sl0.b_enc_pos
                    cfg.theta_slice = sl0.theta_pos
                    cfg.target_levels = sl0.target_levels_pos
                    cfg.feature_indices = sl0.pos_indices
        elif first_slice is not None and "W_enc_slice" in first_slice:
            cfg.W_enc_slice = first_slice["W_enc_slice"]
            cfg.W_dec_slice = first_slice["W_dec_slice"]
            cfg.b_enc_slice = first_slice["b_enc_slice"]
            cfg.theta_slice = first_slice["theta_slice"]
            cfg.target_levels = first_slice["target_levels"]
            cfg.feature_indices = first_slice["feature_indices"]
    elif style_type_raw == "sae_soft_clamp" or (
        not style_type_raw and os.path.isfile(sae_slice_path)
    ):
        # Legacy v2.0 single-slice path (preserves legacy_v2_0_softplus compatibility)
        slice_dict = load_sae_slice_safetensors(sae_slice_path)
        cfg.style_type = "sae_soft_clamp"
        cfg.clamp_mode = "legacy_v2_0_softplus"
        cfg.W_enc_slice = slice_dict["W_enc_slice"]
        cfg.W_dec_slice = slice_dict["W_dec_slice"]
        cfg.b_enc_slice = slice_dict["b_enc_slice"]
        cfg.theta_slice = slice_dict["theta_slice"]
        cfg.target_levels = slice_dict["target_levels"]
        cfg.feature_indices = slice_dict["feature_indices"]
        cfg.style_coeff = float(
            style_meta.get("default_alpha", style_meta.get("alpha", style_meta.get("default_coeff", 1.0)))
        )
        cfg.beta = float(style_meta.get("beta", 4.0))
        cfg.max_delta_ratio = float(style_meta.get("max_delta_ratio", 0.25))
        cfg.clamp_prefill_mode = str(style_meta.get("clamp_prefill_mode", "non_special"))
    elif style_type_raw not in ("", "none"):
        raise ValueError(
            f"Unsupported style.type='{style_type_raw}' in manifest.json. Expected 'sae_soft_clamp' or 'none'."
        )

    # --- 2. Optional Cognition SAE Slice Section (softplus strictly forbidden) ---
    cognition_meta = manifest.get("cognition")
    if isinstance(cognition_meta, dict):
        _load_sae_slice_section(
            cartridge_dir=cartridge_dir,
            section_meta=cognition_meta,
            default_role="cognition",
            cfg=cfg,
            require_explicit_sae=False,
        )

    # --- 3. Concept Resolution (SAE Sensitized/Slice OR Lexical Match Only) ---
    concept_meta = manifest.get("concept") if isinstance(manifest.get("concept"), dict) else {}
    if concept_meta:
        c_layers = _normalize_layer_list(
            concept_meta.get("layers") if "layers" in concept_meta else concept_meta.get("layer")
        )
    else:
        c_layers = []
    cfg.concept_layers = c_layers

    concept_type_str = str(concept_meta.get("type", "")).strip().lower()
    concept_mode_str = str(concept_meta.get("mode", "")).strip().lower()
    if concept_mode_str == "global_vector" or concept_type_str == "global_vector":
        raise ValueError(
            "Cartridge v1 'global_vector' concept steering is no longer supported; use 'lexical_match_only' or SAE slices."
        )
    if "file" in concept_meta and concept_meta.get("file") is not None:
        if not str(concept_meta["file"]).strip().lower().endswith(".safetensors"):
            raise ValueError(
                f"Unsupported concept weight file '{concept_meta['file']}': Cartridge v2.x strictly requires '.safetensors'."
            )
    has_concept_files = (
        isinstance(concept_meta.get("files"), dict) and len(concept_meta["files"]) > 0
    )
    concept_is_sae = (
        has_concept_files
        or ("clamp_mode" in concept_meta and concept_meta.get("clamp_mode") is not None)
        or concept_type_str in SAE_SECTION_TYPES
        or concept_mode_str in ("sae_slice", "sae_sensitized")
    )

    if concept_is_sae:
        loaded_c_layers, _ = _load_sae_slice_section(
            cartridge_dir=cartridge_dir,
            section_meta=concept_meta,
            default_role="concept",
            cfg=cfg,
            require_explicit_sae=False,
        )
        if not cfg.concept_layers and loaded_c_layers:
            cfg.concept_layers = sorted(loaded_c_layers)
        cfg.concept_coeff = float(
            concept_meta.get(
                "default_alpha",
                concept_meta.get(
                    "alpha",
                    concept_meta.get("default_coeff", concept_meta.get("coeff", 1.0)),
                ),
            )
        )
        has_sensitized = any(
            sl.role == "concept" and sl.sensitivity_G_pos is not None
            for slices_l in cfg.layer_slices.values()
            for sl in slices_l
        )
        cfg.concept_mode = "sae_sensitized" if has_sensitized else "sae_slice"
    else:
        cfg.concept_coeff = float(concept_meta.get("default_coeff", concept_meta.get("coeff", 0.5)))

        kp_rel = str(concept_meta.get("file", "keyword_patch.safetensors"))
        kp_path = os.path.join(cartridge_dir, kp_rel)
        if os.path.isfile(kp_path):
            cfg.keyword_patches = {
                k: v.reshape(-1) for k, v in _load_safetensors_dict(kp_path).items()
            }
        elif "file" not in concept_meta and os.path.isfile(
            os.path.join(cartridge_dir, "keyword_patch.pt")
        ):
            raise ValueError(
                "Legacy '.pt' concept weight 'keyword_patch.pt' is not supported; Cartridge v2.x strictly requires '.safetensors'."
            )

        if "mode" in concept_meta:
            raw_c_mode = str(concept_meta["mode"]).strip().lower()
            cfg.concept_mode = "none" if raw_c_mode == "disabled" else raw_c_mode
        else:
            cfg.concept_mode = "lexical_match_only"

    # --- 4. Logic Resolution (Soft Prompt Prefix AND/OR SAE Logic Slices) ---
    logic_meta = manifest.get("logic") if isinstance(manifest.get("logic"), dict) else {}
    cfg.logic_coeff = float(logic_meta.get("default_coeff", logic_meta.get("coeff", 1.0)))

    # Validate & load optional Logic SAE slices (forbidding softplus if clamp_mode specified)
    if logic_meta:
        _load_sae_slice_section(
            cartridge_dir=cartridge_dir,
            section_meta=logic_meta,
            default_role="logic",
            cfg=cfg,
            require_explicit_sae=True,
        )

    logic_type_str = str(logic_meta.get("type", "")).strip().lower()
    lp_rel = str(logic_meta.get("prompt_file", logic_meta.get("file", "logic_prompt.safetensors")))
    if logic_type_str not in SAE_SECTION_TYPES:
        if ("file" in logic_meta or "prompt_file" in logic_meta) and not lp_rel.strip().lower().endswith(
            ".safetensors"
        ):
            raise ValueError(
                f"Unsupported logic weight file '{lp_rel}': Cartridge v2.x strictly requires '.safetensors'."
            )
        lp_path = os.path.join(cartridge_dir, lp_rel)
        if os.path.isfile(lp_path):
            td = _load_safetensors_dict(lp_path)
            lvec = td.get("logic_prompt")
            if lvec is None and td and all(
                k not in td for k in ("W_enc_slice", "W_enc_pos", "W_enc_neg")
            ):
                lvec = next(iter(td.values()))
            if lvec is not None:
                cfg.logic_prompt = lvec
        elif (
            "file" not in logic_meta
            and "prompt_file" not in logic_meta
            and os.path.isfile(os.path.join(cartridge_dir, "logic_prompt.pt"))
        ):
            raise ValueError(
                "Legacy '.pt' logic weight 'logic_prompt.pt' is not supported; Cartridge v2.x strictly requires '.safetensors'."
            )

    # --- 5. Optional Slot 5: Conditional Dormant Synaptic Bridges (v2.2, Phase 1 stateless) ---
    bridges_meta = manifest.get("bridges")
    if isinstance(bridges_meta, dict) and bridges_meta:
        bank_type = str(bridges_meta.get("type", "synaptic_bridge_bank")).strip().lower()
        if bank_type not in LEGAL_BRIDGE_BANK_TYPES:
            raise ValueError(
                f"Unsupported bridges.type='{bank_type}'. Expected one of {LEGAL_BRIDGE_BANK_TYPES}."
            )
        state_mode = str(bridges_meta.get("state_mode", "per_turn_stateless")).strip().lower()
        if state_mode not in LEGAL_BRIDGE_STATE_MODES:
            raise ValueError(
                f"Unsupported bridges.state_mode='{state_mode}'. "
                f"Phase 1 strictly requires one of {LEGAL_BRIDGE_STATE_MODES}."
            )
        cfg.bridges_state_mode = state_mode
        if bridges_meta.get("enabled") is not None:
            cfg.bridges_enabled = bool(bridges_meta["enabled"])
        if bridges_meta.get("default_coeff") is not None or bridges_meta.get("coeff") is not None:
            cfg.bridge_coeff = float(
                _pick_first_non_none(bridges_meta.get("default_coeff"), bridges_meta.get("coeff"))
            )
        if bridges_meta.get("marginal_max_delta_ratio") is not None:
            cfg.bridge_marginal_max_delta_ratio = float(bridges_meta["marginal_max_delta_ratio"])
        if bridges_meta.get("combined_max_delta_ratio") is not None:
            cfg.bridge_combined_max_delta_ratio = float(bridges_meta["combined_max_delta_ratio"])
        cfg.__post_init__()

        if bridges_meta.get("default_clamp_mode") is not None:
            validate_clamp_mode(str(bridges_meta["default_clamp_mode"]), allow_legacy_v2_0=False)
        if bridges_meta.get("default_sensitization_kappa") is not None:
            def_kappa = float(bridges_meta["default_sensitization_kappa"])
            if not (0.0 <= def_kappa <= 1.0):
                raise ValueError(
                    f"bridges.default_sensitization_kappa must be in [0.0, 1.0], got {def_kappa}."
                )
        if bridges_meta.get("default_gate_deadzone") is not None:
            def_dz = float(bridges_meta["default_gate_deadzone"])
            if not (0.0 <= def_dz < 1.0):
                raise ValueError(
                    f"bridges.default_gate_deadzone must be in [0.0, 1.0), got {def_dz}."
                )

        section_defaults: Dict[str, Any] = {
            "gate_deadzone": bridges_meta.get("default_gate_deadzone"),
            "sensitization_kappa": bridges_meta.get("default_sensitization_kappa"),
            "clamp_mode": bridges_meta.get("default_clamp_mode"),
            "alpha_pos": bridges_meta.get("default_alpha_pos"),
            "alpha_neg": bridges_meta.get("default_alpha_neg"),
            "max_delta_ratio": bridges_meta.get("default_max_delta_ratio"),
            "skip_prefix_positions": bridges_meta.get(
                "skip_prefix_positions", cfg.skip_prefix_positions
            ),
            "direct_anchor_k": bridges_meta.get("default_direct_anchor_k"),
            "direct_gate_min": bridges_meta.get("default_direct_gate_min"),
            "direct_floor_scale": bridges_meta.get("default_direct_floor_scale"),
            "d_content_guard": bridges_meta.get("d_content_guard"),
            "apply_b_dec_to_input": bridges_meta.get("apply_b_dec_to_input"),
        }

        items_raw = bridges_meta.get("items") or []
        if not isinstance(items_raw, list):
            raise ValueError("manifest['bridges']['items'] must be a list.")

        seen_ids: Set[str] = set()
        for item_meta in items_raw:
            if not isinstance(item_meta, dict):
                raise ValueError("Each entry in manifest['bridges']['items'] must be an object.")
            rel_file = item_meta.get("file")
            if not rel_file:
                raise ValueError("Each bridge item in manifest['bridges']['items'] must specify 'file'.")
            item_path = (
                str(rel_file)
                if os.path.isabs(str(rel_file))
                else os.path.join(cartridge_dir, str(rel_file))
            )
            bridge_item = load_synaptic_bridge_safetensors(
                item_path,
                bridge_id=item_meta.get("id"),
                overrides=item_meta,
                section_defaults=section_defaults,
            )
            if bridge_item.bridge_id in seen_ids:
                raise ValueError(
                    f"Duplicate bridge id '{bridge_item.bridge_id}' in manifest['bridges']['items']."
                )
            seen_ids.add(bridge_item.bridge_id)
            cfg.bridges.append(bridge_item)

    # --- 6. Optional Console BIOS Alidade Prose Clutch ---
    alidade_meta = manifest.get("alidade")
    if isinstance(alidade_meta, dict) and alidade_meta:
        alidade_ref = _pick_first_non_none(
            alidade_meta.get("file"), alidade_meta.get("dir"), alidade_meta.get("path")
        )
        if alidade_ref:
            alidade_path = (
                str(alidade_ref)
                if os.path.isabs(str(alidade_ref))
                else os.path.join(cartridge_dir, str(alidade_ref))
            )
            cfg.alidade = load_alidade_furnace_safetensors(alidade_path)
        if alidade_meta.get("enabled") is not None:
            cfg.alidade_enabled = bool(alidade_meta["enabled"])
        if alidade_meta.get("enable_clutch") is not None:
            cfg.alidade_enable_clutch = bool(alidade_meta["enable_clutch"])
        if alidade_meta.get("clutch_console_scale") is not None:
            cfg.alidade_clutch_console_scale = float(alidade_meta["clutch_console_scale"])
        if alidade_meta.get("require_chat_turn") is not None:
            cfg.alidade_require_chat_turn = bool(alidade_meta["require_chat_turn"])

    # --- 7. Optional Gearbox v2 Turn-Local Ephemeral Clutch ---
    gearbox_meta = manifest.get("gearbox")
    if isinstance(gearbox_meta, dict) and gearbox_meta:
        gearbox_ref = _pick_first_non_none(
            gearbox_meta.get("file"), gearbox_meta.get("dir"), gearbox_meta.get("path")
        )
        if gearbox_ref:
            gearbox_path = (
                str(gearbox_ref)
                if os.path.isabs(str(gearbox_ref))
                else os.path.join(cartridge_dir, str(gearbox_ref))
            )
            cfg.gearbox = load_gearbox_v2_safetensors(gearbox_path)
        if gearbox_meta.get("enabled") is not None:
            cfg.gearbox_enabled = bool(gearbox_meta["enabled"])
        if gearbox_meta.get("lang_override") is not None:
            cfg.gearbox_lang_override = str(gearbox_meta["lang_override"]).strip().lower() or None
        if gearbox_meta.get("require_chat_turn") is not None:
            cfg.gearbox_require_chat_turn = bool(gearbox_meta["require_chat_turn"])
        fade_ov = gearbox_meta.get("fade_schedule")
        if isinstance(fade_ov, dict) and fade_ov:
            raw_fs = fade_ov.get("fade_start_step")
            raw_fb = fade_ov.get("fade_biases", (-2.0, -5.0, -10.0, -10000.0))
            cfg.gearbox_fade_schedule_override = GearboxFadeSchedule(
                fade_start_step=int(raw_fs) if raw_fs is not None else None,
                fade_biases=tuple(float(b) for b in raw_fb),
            )

    # --- 8. Optional Slot 4: Compound Concept Prism Facets (v2.3) ---
    concepts_meta = manifest.get("concepts")
    if isinstance(concepts_meta, dict) and concepts_meta:
        c_type = str(concepts_meta.get("type", "faceted_concept_pack")).strip().lower()
        if c_type != "faceted_concept_pack":
            raise ValueError(
                f"Unsupported manifest['concepts']['type']='{c_type}'. "
                "Expected 'faceted_concept_pack'."
            )
        c_ref = _pick_first_non_none(
            concepts_meta.get("file"), concepts_meta.get("dir"), concepts_meta.get("path")
        )
        if c_ref:
            c_path = (
                str(c_ref)
                if os.path.isabs(str(c_ref))
                else os.path.join(cartridge_dir, str(c_ref))
            )
            cfg.faceted_concepts = load_faceted_concepts_safetensors(c_path)
        if concepts_meta.get("enabled") is not None:
            cfg.faceted_concepts_enabled = bool(concepts_meta["enabled"])
        if concepts_meta.get("stage") is not None:
            cfg.concept_stage = int(concepts_meta["stage"])
        if concepts_meta.get("top_k") is not None:
            cfg.concept_top_k_override = int(concepts_meta["top_k"])
        cfg.__post_init__()

    # --- 9. Optional Slot 3: Attitude Metadata Stub (v2.3, plugin seam for invoker #025) ---
    attitude_meta = manifest.get("attitude")
    if isinstance(attitude_meta, dict):
        cfg.attitude_meta = dict(attitude_meta)

    return cfg


_SLOT_ROLES: Dict[str, Set[str]] = {
    "style": {"style", "thought"},
    "cognition": {"cognition", "worldview", "mood"},
    "concept": {"concept"},
    "logic": {"logic"},
}

_MIXER_QUANT_SUFFIX_RE = re.compile(
    r"[-_](?:4bit|8bit|awq|gptq|1m-4bit|int4|int8|bnb|fp16|bf16|mlx).*$",
    flags=re.IGNORECASE,
)


def _normalize_mixer_model_stem(model_id: str) -> str:
    if not model_id:
        return ""
    leaf = model_id.strip().rstrip("/\\").split("/")[-1]
    if leaf.startswith("models--"):
        parts = leaf.split("--")
        leaf = parts[-1] if parts else leaf
    return _MIXER_QUANT_SUFFIX_RE.sub("", leaf).lower()


def _validate_donor_base_model(base_model: str, donor_model: str, slot_name: str) -> None:
    if not base_model or not donor_model:
        return
    b_stem = _normalize_mixer_model_stem(base_model)
    d_stem = _normalize_mixer_model_stem(donor_model)
    if b_stem and d_stem and b_stem != d_stem and b_stem not in d_stem and d_stem not in b_stem:
        raise ValueError(
            f"Incompatible base_model for slot '{slot_name}': base uses '{base_model}' "
            f"(stem='{b_stem}'), while donor specifies '{donor_model}' (stem='{d_stem}')."
        )


def _resolve_cartridge_cfg(
    cartridge_or_dir: Union[str, CartridgeRuntimeConfig],
) -> CartridgeRuntimeConfig:
    if isinstance(cartridge_or_dir, CartridgeRuntimeConfig):
        return cartridge_or_dir
    return load_cartridge_bundle(str(cartridge_or_dir))


def _layer_slice_to_tensors(sl: LayerSaeSlice) -> Dict[str, np.ndarray]:
    """Serialize a `LayerSaeSlice` into single-polarity or bidirectional `.safetensors` tensors."""
    has_pos = sl.W_enc_pos.ndim == 2 and sl.W_enc_pos.shape[0] > 0
    has_neg = sl.W_enc_neg.ndim == 2 and sl.W_enc_neg.shape[0] > 0

    if not has_neg and has_pos:
        out: Dict[str, np.ndarray] = {
            "W_enc_slice": np.ascontiguousarray(sl.W_enc_pos, dtype=np.float32),
            "W_dec_slice": np.ascontiguousarray(sl.W_dec_pos, dtype=np.float32),
            "b_enc_slice": np.ascontiguousarray(sl.b_enc_pos, dtype=np.float32),
            "theta_slice": np.ascontiguousarray(sl.theta_pos, dtype=np.float32),
            "band_width_slice": np.ascontiguousarray(sl.band_width_pos, dtype=np.float32),
            "target_levels": np.ascontiguousarray(sl.target_levels_pos, dtype=np.float32),
            "feature_indices": np.ascontiguousarray(sl.pos_indices, dtype=np.int32),
        }
    else:
        d_model = (
            int(sl.W_enc_pos.shape[1])
            if sl.W_enc_pos.ndim == 2 and sl.W_enc_pos.shape[1] > 0
            else (int(sl.W_enc_neg.shape[1]) if sl.W_enc_neg.ndim == 2 else 0)
        )
        out = {
            "W_enc_pos": np.ascontiguousarray(
                sl.W_enc_pos if has_pos else np.zeros((0, d_model), dtype=np.float32),
                dtype=np.float32,
            ),
            "W_dec_pos": np.ascontiguousarray(
                sl.W_dec_pos if has_pos else np.zeros((d_model, 0), dtype=np.float32),
                dtype=np.float32,
            ),
            "b_enc_pos": np.ascontiguousarray(sl.b_enc_pos, dtype=np.float32),
            "theta_pos": np.ascontiguousarray(sl.theta_pos, dtype=np.float32),
            "band_width_pos": np.ascontiguousarray(sl.band_width_pos, dtype=np.float32),
            "target_levels_pos": np.ascontiguousarray(sl.target_levels_pos, dtype=np.float32),
            "pos_indices": np.ascontiguousarray(sl.pos_indices, dtype=np.int32),
            "W_enc_neg": np.ascontiguousarray(
                sl.W_enc_neg if has_neg else np.zeros((0, d_model), dtype=np.float32),
                dtype=np.float32,
            ),
            "W_dec_neg": np.ascontiguousarray(
                sl.W_dec_neg if has_neg else np.zeros((d_model, 0), dtype=np.float32),
                dtype=np.float32,
            ),
            "b_enc_neg": np.ascontiguousarray(sl.b_enc_neg, dtype=np.float32),
            "theta_neg": np.ascontiguousarray(sl.theta_neg, dtype=np.float32),
            "band_width_neg": np.ascontiguousarray(sl.band_width_neg, dtype=np.float32),
            "neg_indices": np.ascontiguousarray(sl.neg_indices, dtype=np.int32),
        }

    if sl.sensitivity_G_pos is not None:
        out["sensitivity_G_pos"] = np.ascontiguousarray(sl.sensitivity_G_pos, dtype=np.float32)
    if sl.q85_neutral_pos is not None:
        out["q85_neutral_pos"] = np.ascontiguousarray(sl.q85_neutral_pos, dtype=np.float32)
    return out


def _collect_section_slices(
    cfg: CartridgeRuntimeConfig,
    roles: Set[str],
) -> List[Tuple[int, LayerSaeSlice]]:
    collected: List[Tuple[int, LayerSaeSlice]] = []
    for l_idx in sorted(cfg.layer_slices.keys()):
        for sl in cfg.layer_slices[l_idx]:
            if sl.role.strip().lower() in roles:
                collected.append((l_idx, sl))
    return collected


def _build_manifest_dict(
    composed: CartridgeRuntimeConfig,
    section_files: Optional[Dict[str, Dict[int, str]]] = None,
    *,
    bridge_files: Optional[Dict[str, str]] = None,
    alidade_file: Optional[str] = None,
    gearbox_file: Optional[str] = None,
    concepts_file: Optional[str] = None,
    force_static_plasticity: bool = False,
) -> Dict[str, Any]:
    files_map = section_files or {}
    manifest: Dict[str, Any] = {
        "version": str(composed.version or "2.0"),
        "name": composed.name,
        "base_model": composed.base_model,
        "skip_prefix_positions": int(composed.skip_prefix_positions),
        "plasticity": {
            "gamma": float(composed.warmth_gamma),
            "initial_warmth": 0.0 if force_static_plasticity else float(composed.warmth_state_s),
            "auto_trigger": False if force_static_plasticity else bool(composed.warmth_auto_trigger),
        },
    }
    if not force_static_plasticity:
        manifest["plasticity"]["trigger_threshold"] = float(composed.warmth_trigger_threshold)
        manifest["plasticity"]["shock_gain"] = float(composed.warmth_shock_gain)

    if composed.alpha_pos_by_layer:
        manifest["alpha_pos_by_layer"] = {
            str(int(k)): float(v) for k, v in sorted(composed.alpha_pos_by_layer.items())
        }
    if composed.alpha_neg_by_layer:
        manifest["alpha_neg_by_layer"] = {
            str(int(k)): float(v) for k, v in sorted(composed.alpha_neg_by_layer.items())
        }
    if composed.max_delta_ratio_by_layer:
        manifest["max_delta_ratio_by_layer"] = {
            str(int(k)): float(v) for k, v in sorted(composed.max_delta_ratio_by_layer.items())
        }

    def _populate_sae_meta(
        sec_items: List[Tuple[int, LayerSaeSlice]],
        sec_file_lookup: Dict[int, str],
    ) -> Dict[str, Any]:
        sl0 = sec_items[0][1]
        meta: Dict[str, Any] = {
            "files": {
                str(l_idx): sec_file_lookup.get(l_idx, f"{sl.role}_L{l_idx}_sae_slice.safetensors")
                for l_idx, sl in sec_items
            },
            "layer_roles": {str(l_idx): sl.role for l_idx, sl in sec_items},
            "clamp_mode": sl0.clamp_mode,
            "apply_b_dec_to_input": bool(sl0.apply_b_dec_to_input),
            "alpha_pos_by_layer": {
                str(l_idx): float(composed.alpha_pos_by_layer.get(l_idx, sl.alpha_pos))
                for l_idx, sl in sec_items
            },
            "alpha_neg_by_layer": {
                str(l_idx): float(composed.alpha_neg_by_layer.get(l_idx, sl.alpha_neg))
                for l_idx, sl in sec_items
            },
        }
        max_ratios: Dict[str, float] = {}
        for l_idx, sl in sec_items:
            mr = composed.max_delta_ratio_by_layer.get(l_idx, sl.max_delta_ratio)
            if mr is not None:
                max_ratios[str(l_idx)] = float(mr)
        if max_ratios:
            meta["max_delta_ratio_by_layer"] = max_ratios
        return meta

    # 1. Style section
    style_items = _collect_section_slices(composed, _SLOT_ROLES["style"])
    if style_items:
        style_meta = _populate_sae_meta(style_items, files_map.get("style", {}))
        style_meta["type"] = "sae_soft_clamp"
        style_meta["layers"] = sorted({l_idx for l_idx, _ in style_items})
        style_meta["default_alpha"] = float(composed.style_coeff)
        style_meta["beta"] = float(composed.beta)
        style_meta["max_delta_ratio"] = float(composed.max_delta_ratio)
        style_meta["clamp_prefill_mode"] = composed.clamp_prefill_mode
        style_meta["skip_prefix_positions"] = int(composed.skip_prefix_positions)
        manifest["style"] = style_meta
    elif composed.style_type == "sae_soft_clamp" and composed.W_enc_slice is not None:
        manifest["style"] = {
            "type": "sae_soft_clamp",
            "file": "style_sae_slice.safetensors",
            "layers": list(composed.style_layers),
            "default_alpha": float(composed.style_coeff),
            "beta": float(composed.beta),
            "max_delta_ratio": float(composed.max_delta_ratio),
            "clamp_prefill_mode": composed.clamp_prefill_mode,
        }
        if composed.clamp_mode in LEGAL_V2_1_CLAMP_MODES:
            manifest["style"]["clamp_mode"] = composed.clamp_mode

    # 2. Cognition section
    cog_items = _collect_section_slices(composed, _SLOT_ROLES["cognition"])
    if cog_items:
        manifest["cognition"] = _populate_sae_meta(cog_items, files_map.get("cognition", {}))

    # 3. Concept section
    concept_items = _collect_section_slices(composed, _SLOT_ROLES["concept"])
    if concept_items:
        c_meta = _populate_sae_meta(concept_items, files_map.get("concept", {}))
        c_meta["type"] = "sae_slice"
        c_meta["mode"] = (
            composed.concept_mode
            if composed.concept_mode in ("sae_slice", "sae_sensitized")
            else "sae_slice"
        )
        c_meta["layers"] = sorted({l_idx for l_idx, _ in concept_items})
        c_meta["default_coeff"] = float(composed.concept_coeff)
        manifest["concept"] = c_meta
    elif composed.concept_mode == "lexical_match_only" and composed.keyword_patches:
        manifest["concept"] = {
            "mode": "lexical_match_only",
            "file": "keyword_patch.safetensors",
            "layers": list(composed.concept_layers),
            "default_coeff": float(composed.concept_coeff),
        }
    else:
        manifest["concept"] = {"mode": "disabled"}

    # 4. Logic section
    logic_items = _collect_section_slices(composed, _SLOT_ROLES["logic"])
    logic_meta: Dict[str, Any] = {"default_coeff": float(composed.logic_coeff)}
    if logic_items:
        logic_meta.update(_populate_sae_meta(logic_items, files_map.get("logic", {})))
    if composed.logic_prompt is not None:
        if logic_items:
            logic_meta["prompt_file"] = "logic_prompt.safetensors"
        else:
            logic_meta["file"] = "logic_prompt.safetensors"
    if logic_items or composed.logic_prompt is not None:
        manifest["logic"] = logic_meta

    # 5. Optional Slot 5: Bridges section
    if composed.bridges:
        b_files = bridge_files or {}
        items_list: List[Dict[str, Any]] = []
        for b in composed.bridges:
            entry: Dict[str, Any] = {
                "id": b.bridge_id,
                "file": b_files.get(b.bridge_id, f"bridges/{b.bridge_id}.safetensors"),
                "src_layer": int(b.src_layer),
                "dst_layer": int(b.dst_layer),
                "rule_name": b.rule_name,
                "enabled": bool(b.enabled),
                "clamp_mode": b.clamp_mode,
                "gate_deadzone": float(b.gate_deadzone),
                "sensitization_kappa": float(b.sensitization_kappa),
                "alpha_pos": float(b.alpha_pos),
                "alpha_neg": float(b.alpha_neg),
                "max_delta_ratio": float(b.max_delta_ratio) if b.max_delta_ratio is not None else None,
                "skip_prefix_positions": int(b.skip_prefix_positions),
                "direct_anchor_k": int(b.direct_anchor_k),
                "direct_gate_min": float(b.direct_gate_min),
                "direct_floor_scale": float(b.direct_floor_scale),
            }
            if b.d_content_guard is not None:
                entry["d_content_guard"] = int(b.d_content_guard)
            items_list.append(entry)
        bridges_section: Dict[str, Any] = {
            "type": "synaptic_bridge_bank",
            "state_mode": composed.bridges_state_mode,
            "enabled": bool(composed.bridges_enabled),
            "default_coeff": float(composed.bridge_coeff),
            "combined_max_delta_ratio": float(composed.bridge_combined_max_delta_ratio),
            "items": items_list,
        }
        if float(composed.bridge_marginal_max_delta_ratio) > 0.0:
            bridges_section["marginal_max_delta_ratio"] = float(
                composed.bridge_marginal_max_delta_ratio
            )
        manifest["bridges"] = bridges_section

    # 6. Optional Alidade BIOS section (omitted when alidade is None for 100% backward compatibility)
    if composed.alidade is not None:
        manifest["alidade"] = {
            "format": ALIDADE_FORMAT_ID,
            "alidade_id": composed.alidade.alidade_id,
            "file": alidade_file or f"alidade/{composed.alidade.alidade_id}.safetensors",
            "enabled": bool(composed.alidade_enabled),
            "enable_clutch": bool(composed.alidade_enable_clutch),
            "clutch_console_scale": float(composed.alidade_clutch_console_scale),
            "require_chat_turn": bool(composed.alidade_require_chat_turn),
        }

    # 7. Optional Gearbox v2 section (omitted when gearbox is None for 100% backward compatibility)
    if composed.gearbox is not None:
        gb_sec: Dict[str, Any] = {
            "format": GEARBOX_CLUTCH_FORMAT_ID,
            "gearbox_id": composed.gearbox.gearbox_id,
            "file": gearbox_file or f"gearbox/{composed.gearbox.gearbox_id}.safetensors",
            "enabled": bool(composed.gearbox_enabled),
            "langs": composed.gearbox.langs,
        }
        if composed.gearbox_lang_override is not None:
            gb_sec["lang_override"] = composed.gearbox_lang_override
        if composed.gearbox_require_chat_turn is not None:
            gb_sec["require_chat_turn"] = bool(composed.gearbox_require_chat_turn)
        if composed.gearbox_fade_schedule_override is not None:
            gb_sec["fade_schedule"] = {
                "fade_start_step": (
                    int(composed.gearbox_fade_schedule_override.fade_start_step)
                    if composed.gearbox_fade_schedule_override.fade_start_step is not None
                    else None
                ),
                "fade_biases": [float(b) for b in composed.gearbox_fade_schedule_override.fade_biases],
            }
        manifest["gearbox"] = gb_sec

    # 8. Optional Slot 4 Compound Concept Prism Pack (omitted when faceted_concepts is None)
    if composed.faceted_concepts is not None:
        fc_sec: Dict[str, Any] = {
            "type": "faceted_concept_pack",
            "format": FACETED_CONCEPTS_FORMAT_ID,
            "pack_id": composed.faceted_concepts.pack_id,
            "file": concepts_file or f"concepts/{composed.faceted_concepts.pack_id}.safetensors",
            "enabled": bool(composed.faceted_concepts_enabled),
        }
        if composed.concept_stage is not None:
            fc_sec["stage"] = int(composed.concept_stage)
        if composed.concept_top_k_override is not None:
            fc_sec["top_k"] = int(composed.concept_top_k_override)
        manifest["concepts"] = fc_sec

    # 9. Optional Slot 3 Attitude Metadata Stub (v2.3)
    if composed.attitude_meta is not None:
        manifest["attitude"] = dict(composed.attitude_meta)

    return manifest


def compose_cartridges(
    base_cartridge: Union[str, CartridgeRuntimeConfig],
    *,
    style_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    cognition_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    concept_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    logic_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    bridges_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    faceted_concepts_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    extra_bridges: Optional[Sequence[Union[str, SynapticBridgeItem]]] = None,
    name: Optional[str] = None,
    max_delta_ratio_by_layer: Optional[Dict[int, float]] = None,
) -> CartridgeRuntimeConfig:
    """
    Compose a 4+1-slot Cartridge v2.1/v2.2 runtime configuration by selectively hot-swapping
    `style`, `cognition`, `concept`, `logic`, and/or `bridges` slots from donor cartridges
    onto `base_cartridge`, with optional `extra_bridges` appending.
    """
    base_cfg = _resolve_cartridge_cfg(base_cartridge)
    composed = copy.deepcopy(base_cfg)

    donors: List[Tuple[str, Optional[Union[str, CartridgeRuntimeConfig]]]] = [
        ("style", style_from),
        ("cognition", cognition_from),
        ("concept", concept_from),
        ("logic", logic_from),
    ]

    for slot_name, donor_ref in donors:
        if donor_ref is None:
            continue
        donor = _resolve_cartridge_cfg(donor_ref)
        _validate_donor_base_model(composed.base_model, donor.base_model, slot_name)
        if not composed.base_model and donor.base_model:
            composed.base_model = donor.base_model

        slot_roles = _SLOT_ROLES[slot_name]

        # Strip existing slices owned by this slot
        for l_idx in list(composed.layer_slices.keys()):
            kept = [
                sl
                for sl in composed.layer_slices[l_idx]
                if sl.role.strip().lower() not in slot_roles
            ]
            if kept:
                composed.layer_slices[l_idx] = kept
            else:
                del composed.layer_slices[l_idx]

        # Copy donor slices owned by this slot, materializing donor per-layer envelopes
        copied_layers: Set[int] = set()
        for l_idx in sorted(donor.layer_slices.keys()):
            for sl in donor.layer_slices[l_idx]:
                if sl.role.strip().lower() in slot_roles:
                    new_sl = copy.deepcopy(sl)
                    new_sl.alpha_pos = float(donor.alpha_pos_by_layer.get(l_idx, sl.alpha_pos))
                    new_sl.alpha_neg = float(donor.alpha_neg_by_layer.get(l_idx, sl.alpha_neg))
                    donor_mr = donor.max_delta_ratio_by_layer.get(l_idx, sl.max_delta_ratio)
                    new_sl.max_delta_ratio = float(donor_mr) if donor_mr is not None else None
                    composed.layer_slices.setdefault(l_idx, []).append(new_sl)
                    copied_layers.add(l_idx)

        if composed.clamp_mode == "legacy_v2_0_softplus" and copied_layers:
            if donor.clamp_mode in LEGAL_V2_1_CLAMP_MODES:
                composed.clamp_mode = donor.clamp_mode
            else:
                first_l = min(copied_layers)
                composed.clamp_mode = composed.layer_slices[first_l][0].clamp_mode

        # Copy slot-specific scalar & v2.0 payload fields
        if slot_name == "style":
            composed.style_type = donor.style_type
            composed.style_layers = (
                list(donor.style_layers) if donor.style_layers else sorted(copied_layers)
            )
            composed.style_coeff = float(donor.style_coeff)
            composed.W_enc_slice = copy.deepcopy(donor.W_enc_slice)
            composed.W_dec_slice = copy.deepcopy(donor.W_dec_slice)
            composed.b_enc_slice = copy.deepcopy(donor.b_enc_slice)
            composed.theta_slice = copy.deepcopy(donor.theta_slice)
            composed.target_levels = copy.deepcopy(donor.target_levels)
            composed.feature_indices = copy.deepcopy(donor.feature_indices)
            composed.beta = float(donor.beta)
        elif slot_name == "concept":
            composed.concept_mode = donor.concept_mode
            composed.concept_layers = (
                list(donor.concept_layers) if donor.concept_layers else sorted(copied_layers)
            )
            composed.concept_coeff = float(donor.concept_coeff)
            composed.keyword_patches = copy.deepcopy(donor.keyword_patches)
            if faceted_concepts_from is None and donor.faceted_concepts is not None:
                composed.faceted_concepts = copy.deepcopy(donor.faceted_concepts)
                composed.faceted_concepts_enabled = bool(donor.faceted_concepts_enabled)
                composed.concept_stage = donor.concept_stage
                composed.concept_top_k_override = donor.concept_top_k_override
        elif slot_name == "logic":
            composed.logic_prompt = copy.deepcopy(donor.logic_prompt)
            composed.logic_coeff = float(donor.logic_coeff)

    if bridges_from is not None:
        donor_b = _resolve_cartridge_cfg(bridges_from)
        _validate_donor_base_model(composed.base_model, donor_b.base_model, "bridges")
        if not composed.base_model and donor_b.base_model:
            composed.base_model = donor_b.base_model
        composed.bridges = copy.deepcopy(donor_b.bridges)
        composed.bridges_state_mode = donor_b.bridges_state_mode
        composed.bridges_enabled = bool(donor_b.bridges_enabled)
        composed.bridge_coeff = float(donor_b.bridge_coeff)
        composed.bridge_marginal_max_delta_ratio = float(donor_b.bridge_marginal_max_delta_ratio)
        composed.bridge_combined_max_delta_ratio = float(donor_b.bridge_combined_max_delta_ratio)

    if faceted_concepts_from is not None:
        donor_fc = _resolve_cartridge_cfg(faceted_concepts_from)
        _validate_donor_base_model(composed.base_model, donor_fc.base_model, "concepts")
        if not composed.base_model and donor_fc.base_model:
            composed.base_model = donor_fc.base_model
        composed.faceted_concepts = copy.deepcopy(donor_fc.faceted_concepts)
        composed.faceted_concepts_enabled = bool(donor_fc.faceted_concepts_enabled)
        composed.concept_stage = donor_fc.concept_stage
        composed.concept_top_k_override = donor_fc.concept_top_k_override

    if extra_bridges is not None:
        existing_ids = {b.bridge_id for b in composed.bridges}
        for eb in extra_bridges:
            if isinstance(eb, SynapticBridgeItem):
                b_item = copy.deepcopy(eb)
            else:
                b_item = load_synaptic_bridge_safetensors(str(eb))
            if b_item.bridge_id in existing_ids:
                raise ValueError(
                    f"Duplicate bridge_id '{b_item.bridge_id}' in compose_cartridges extra_bridges."
                )
            existing_ids.add(b_item.bridge_id)
            composed.bridges.append(b_item)

    if composed.bridges and composed.clamp_mode == "legacy_v2_0_softplus":
        composed.clamp_mode = composed.bridges[0].clamp_mode

    # Clear any empty layer lists
    composed.layer_slices = {
        l_idx: sls for l_idx, sls in sorted(composed.layer_slices.items()) if sls
    }

    if name is not None:
        composed.name = str(name)
    if max_delta_ratio_by_layer is not None:
        composed.max_delta_ratio_by_layer.update(
            {int(k): float(v) for k, v in max_delta_ratio_by_layer.items()}
        )

    composed.manifest = _build_manifest_dict(composed, force_static_plasticity=False)
    return composed


def export_composed_cartridge(
    output_dir: str,
    base_cartridge: Union[str, CartridgeRuntimeConfig],
    *,
    style_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    cognition_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    concept_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    logic_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    bridges_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    faceted_concepts_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    extra_bridges: Optional[Sequence[Union[str, SynapticBridgeItem]]] = None,
    name: Optional[str] = None,
    max_delta_ratio_by_layer: Optional[Dict[int, float]] = None,
) -> str:
    """
    Compose and serialize a self-contained v2.1/v2.2/v2.3 Cartridge bundle to `output_dir`,
    verifying round-trip reloadability via `load_cartridge_bundle(output_dir)`.
    """
    composed = compose_cartridges(
        base_cartridge,
        style_from=style_from,
        cognition_from=cognition_from,
        concept_from=concept_from,
        logic_from=logic_from,
        bridges_from=bridges_from,
        faceted_concepts_from=faceted_concepts_from,
        extra_bridges=extra_bridges,
        name=name,
        max_delta_ratio_by_layer=max_delta_ratio_by_layer,
    )

    os.makedirs(output_dir, exist_ok=True)
    used_filenames: Set[str] = set()
    section_files: Dict[str, Dict[int, str]] = {
        "style": {},
        "cognition": {},
        "concept": {},
        "logic": {},
    }

    role_to_section: Dict[str, str] = {}
    for sec_name, roles_set in _SLOT_ROLES.items():
        for r in roles_set:
            role_to_section[r] = sec_name

    for l_idx in sorted(composed.layer_slices.keys()):
        for sl in composed.layer_slices[l_idx]:
            role_norm = sl.role.strip().lower()
            sec_name = role_to_section.get(role_norm, "cognition")
            cand_name = f"{role_norm}_L{l_idx}_sae_slice.safetensors"
            if cand_name in used_filenames:
                suffix_idx = 2
                while f"{role_norm}_L{l_idx}_{suffix_idx}_sae_slice.safetensors" in used_filenames:
                    suffix_idx += 1
                cand_name = f"{role_norm}_L{l_idx}_{suffix_idx}_sae_slice.safetensors"
            used_filenames.add(cand_name)
            save_sae_slice_safetensors(
                os.path.join(output_dir, cand_name),
                _layer_slice_to_tensors(sl),
            )
            section_files[sec_name][l_idx] = cand_name

    # Save optional scalar / v2.0 tensors if present
    if (
        composed.style_type == "sae_soft_clamp"
        and not section_files["style"]
        and composed.W_enc_slice is not None
    ):
        legacy_dict: Dict[str, np.ndarray] = {
            "W_enc_slice": np.ascontiguousarray(composed.W_enc_slice, dtype=np.float32),
            "W_dec_slice": np.ascontiguousarray(composed.W_dec_slice, dtype=np.float32),
            "b_enc_slice": np.ascontiguousarray(composed.b_enc_slice, dtype=np.float32),
            "theta_slice": np.ascontiguousarray(composed.theta_slice, dtype=np.float32),
            "target_levels": np.ascontiguousarray(composed.target_levels, dtype=np.float32),
            "feature_indices": np.ascontiguousarray(
                composed.feature_indices
                if composed.feature_indices is not None
                else np.arange(composed.W_enc_slice.shape[0], dtype=np.int32),
                dtype=np.int32,
            ),
        }
        save_sae_slice_safetensors(os.path.join(output_dir, "style_sae_slice.safetensors"), legacy_dict)

    if composed.concept_mode == "lexical_match_only" and composed.keyword_patches:
        kp_tensors = {
            str(k): np.ascontiguousarray(v, dtype=np.float32)
            for k, v in composed.keyword_patches.items()
        }
        save_safetensors_numpy(kp_tensors, os.path.join(output_dir, "keyword_patch.safetensors"))

    if composed.logic_prompt is not None:
        save_safetensors_numpy(
            {"logic_prompt": np.ascontiguousarray(composed.logic_prompt, dtype=np.float32)},
            os.path.join(output_dir, "logic_prompt.safetensors"),
        )

    # Save optional Slot 5 bridges
    bridge_files: Dict[str, str] = {}
    if composed.bridges:
        bridges_dir = os.path.join(output_dir, "bridges")
        os.makedirs(bridges_dir, exist_ok=True)
        for b in composed.bridges:
            rel_b = f"bridges/{b.bridge_id}.safetensors"
            save_synaptic_bridge_safetensors(os.path.join(output_dir, rel_b), b)
            bridge_files[b.bridge_id] = rel_b

    # Save optional Alidade BIOS asset
    alidade_file_rel: Optional[str] = None
    if composed.alidade is not None:
        alidade_dir = os.path.join(output_dir, "alidade")
        os.makedirs(alidade_dir, exist_ok=True)
        alidade_file_rel = f"alidade/{composed.alidade.alidade_id}.safetensors"
        save_alidade_furnace_safetensors(os.path.join(output_dir, alidade_file_rel), composed.alidade)

    # Save optional Gearbox v2 asset
    gearbox_file_rel: Optional[str] = None
    if composed.gearbox is not None:
        gearbox_dir = os.path.join(output_dir, "gearbox")
        os.makedirs(gearbox_dir, exist_ok=True)
        gearbox_file_rel = f"gearbox/{composed.gearbox.gearbox_id}.safetensors"
        save_gearbox_v2_safetensors(os.path.join(output_dir, gearbox_file_rel), composed.gearbox)

    # Save optional Slot 4 Faceted Concept Pack asset
    concepts_file_rel: Optional[str] = None
    if composed.faceted_concepts is not None:
        concepts_dir = os.path.join(output_dir, "concepts")
        os.makedirs(concepts_dir, exist_ok=True)
        concepts_file_rel = f"concepts/{composed.faceted_concepts.pack_id}.safetensors"
        save_faceted_concepts_safetensors(
            os.path.join(output_dir, concepts_file_rel), composed.faceted_concepts
        )

    manifest = _build_manifest_dict(
        composed,
        section_files=section_files,
        bridge_files=bridge_files,
        alidade_file=alidade_file_rel,
        gearbox_file=gearbox_file_rel,
        concepts_file=concepts_file_rel,
        force_static_plasticity=True,
    )
    with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # Verify self-contained directory loads cleanly
    load_cartridge_bundle(output_dir)
    return output_dir


class CartridgeBackend(ABC):
    """Abstract symmetric interface implemented by `MLXBackend` and `TorchBackend`."""

    name: str = "base"

    def __init__(self, precision: str = "auto", **kwargs: Any):
        self.precision = precision
        self.extra_kwargs = kwargs

    @abstractmethod
    def load_model_and_tokenizer(
        self,
        model_path: str,
        auto_download: bool = False,
        **kwargs: Any,
    ) -> Tuple[Any, Any]:
        """Load base model and HuggingFace tokenizer for this backend."""

    @abstractmethod
    def attach_cartridge(
        self,
        model: Any,
        config: CartridgeRuntimeConfig,
        tokenizer: Optional[Any] = None,
        prompt_text: Optional[str] = None,
        style_coeff: Optional[float] = None,
        concept_coeff: Optional[float] = None,
        logic_coeff: Optional[float] = None,
        bridge_coeff: Optional[float] = None,
        special_token_ids: Optional[Iterable[int]] = None,
        preprobed_alidade_gate: Optional[float] = None,
        preprobed_gearbox: Optional[Dict[str, Any]] = None,
        preprobed_concepts: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Attach Style, Concept, Cognition, Logic, Bridges, Alidade BIOS, Gearbox v2, and Faceted Concept hooks to `model`."""

    @abstractmethod
    def remove_hooks(self, model: Optional[Any] = None) -> None:
        """Cleanly remove all active hooks and restore original module/class methods."""

    def reset_bridge_state(self) -> None:
        """Reset transient per-turn bridge state and telemetry counters."""
        return None

    def get_last_bridge_telemetry(self) -> Dict[str, Dict[str, Any]]:
        """Return a deep copy of bridge telemetry from the most recent or active session."""
        return {}

    def probe_alidade_gate(
        self,
        model: Any,
        tokenizer: Optional[Any],
        token_ids: Sequence[int],
        config: CartridgeRuntimeConfig,
    ) -> Tuple[float, Dict[str, Any]]:
        """Run pre-generation read-only latest-turn dial probe (default 0.0)."""
        return 0.0, default_alidade_telemetry(
            enabled=bool(config.alidade is not None and config.alidade_enabled)
        )

    def reset_alidade_state(self) -> None:
        """Reset transient Alidade BIOS gate/decode-step state and telemetry counters."""
        return None

    def get_last_alidade_telemetry(self) -> Dict[str, Any]:
        """Return a deep copy of Alidade BIOS telemetry from the most recent or active session."""
        return default_alidade_telemetry(enabled=False)

    def probe_gearbox_gate(
        self,
        model: Any,
        tokenizer: Optional[Any],
        token_ids: Sequence[int],
        config: CartridgeRuntimeConfig,
        *,
        prompt_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run pre-generation read-only Gearbox v2 language + register-dial probe."""
        enabled = bool(config.gearbox is not None and config.gearbox_enabled)
        tel = default_gearbox_telemetry(enabled=enabled)
        return {
            "enabled": enabled,
            "lang": "",
            "gear_name": "",
            "gate_g": 0.0,
            "chat_turn_detected": False,
            "target_split_idx": None,
            "k_soft": 0,
            "clutch_active": False,
            "fade_start_step": None,
            "fade_biases": (-10000.0,),
            "short_circuited": False,
            "short_circuit_reason": "",
            "telemetry": tel,
        }

    def reset_gearbox_state(self) -> None:
        """Reset transient Gearbox v2 turn-local clutch state and telemetry counters."""
        return None

    def get_last_gearbox_telemetry(self) -> Dict[str, Any]:
        """Return a deep copy of Gearbox v2 telemetry from the most recent or active session."""
        return default_gearbox_telemetry(enabled=False)

    def probe_faceted_concepts(
        self,
        model: Any,
        tokenizer: Optional[Any],
        token_ids: Sequence[int],
        config: CartridgeRuntimeConfig,
        *,
        prompt_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run pre-generation read-only Slot 4 Compound Concept Prism probe."""
        enabled = bool(config.faceted_concepts is not None and config.faceted_concepts_enabled)
        return _make_faceted_concept_route_dict(enabled=enabled)

    def reset_faceted_concept_state(self) -> None:
        """Reset transient Slot 4 faceted concept capsule state and telemetry counters."""
        return None

    def get_last_faceted_concept_telemetry(self) -> Dict[str, Any]:
        """Return a deep copy of Slot 4 faceted concept telemetry from the most recent or active session."""
        return default_faceted_concept_telemetry(enabled=False)

    @abstractmethod
    def extract_layer_activations(
        self,
        model: Any,
        tokenizer: Any,
        texts: Sequence[str],
        target_layer: int,
        exclude_special_tokens: bool = True,
        pooling: str = "none",
    ) -> Union[List[LayerActivationItem], np.ndarray]:
        """
        Extract residual stream hidden states at `target_layer` (`layers[target_layer]` output).
        - If `pooling == 'none'`: returns `List[LayerActivationItem(hidden_states, token_ids)]`
          where `hidden_states` has shape `[L_valid, d_model]` (float32).
        - If `pooling == 'last'` (or `'mean'`): returns `np.ndarray` of shape `[N, d_model]` (float32).
        """

    @abstractmethod
    def generate(
        self,
        model: Any,
        tokenizer: Any,
        prompt: str,
        cartridge: Optional[CartridgeRuntimeConfig] = None,
        max_tokens: int = 200,
        temperature: float = 0.7,
        add_special_tokens: bool = True,
        style_coeff: Optional[float] = None,
        concept_coeff: Optional[float] = None,
        logic_coeff: Optional[float] = None,
        bridge_coeff: Optional[float] = None,
        preprobed_alidade_gate: Optional[float] = None,
        preprobed_gearbox: Optional[Dict[str, Any]] = None,
        preprobed_concepts: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Generate text with optional `cartridge` attached and guaranteed cleanup in `finally`."""

    def prepare_token_ids_with_prefixes(
        self,
        token_ids: List[int],
        config: Optional[CartridgeRuntimeConfig],
        tokenizer: Optional[Any] = None,
        logic_coeff: Optional[float] = None,
        alidade_gate_g: Optional[float] = None,
        gearbox_route: Optional[Dict[str, Any]] = None,
        concept_route: Optional[Dict[str, Any]] = None,
    ) -> List[int]:
        """
        Prepend `num_clutch` + `num_logic` dummy `pad_id` tokens before real `token_ids`,
        and/or splice Gearbox v2 `p_soft` + Faceted Concept `capsule_token_ids` directly before
        the assistant header (`[Gearbox p_soft (k_gb), Capsule Tokens (k_cap)]`).
        """
        if config is None:
            return list(token_ids)

        pad_id = 0
        if tokenizer is not None:
            cand = getattr(tokenizer, "pad_token_id", None)
            if isinstance(cand, int) and cand >= 0:
                pad_id = cand

        gb_active = bool(gearbox_route is not None and gearbox_route.get("clutch_active"))
        k_gb = int(gearbox_route.get("k_soft", 0)) if gb_active else 0
        cap_active = bool(concept_route is not None and concept_route.get("capsule_active"))
        cap_ids = (
            [int(t) for t in (concept_route.get("capsule_token_ids") or ())]
            if cap_active
            else []
        )

        # Compute leading soft-prefix counts (Alidade L0 clutch is suppressed when Gearbox is active)
        if config.gearbox is not None and config.gearbox_enabled:
            l_coeff = config.logic_coeff if logic_coeff is None else float(logic_coeff)
            num_clutch = 0
            num_logic = (
                int(config.logic_prompt.shape[0])
                if (config.logic_prompt is not None and l_coeff > 0.0)
                else 0
            )
        else:
            num_clutch, num_logic = compute_alidade_prefix_layout(
                config, logic_coeff=logic_coeff, alidade_gate_g=alidade_gate_g
            )

        out_ids = list(token_ids)
        if k_gb > 0 or len(cap_ids) > 0:
            split_idx = (
                gearbox_route.get("target_split_idx")
                if k_gb > 0 and gearbox_route is not None
                else (concept_route.get("target_split_idx") if concept_route is not None else None)
            )
            if split_idx is not None:
                s_idx = max(0, min(int(split_idx), len(out_ids)))
                ephemeral = ([pad_id] * k_gb) + cap_ids
                out_ids = out_ids[:s_idx] + ephemeral + out_ids[s_idx:]

        total_soft = num_clutch + num_logic
        if total_soft <= 0:
            return out_ids
        return ([pad_id] * total_soft) + out_ids

    def prepare_token_ids_with_logic(
        self,
        token_ids: List[int],
        config: Optional[CartridgeRuntimeConfig],
        tokenizer: Optional[Any] = None,
        logic_coeff: Optional[float] = None,
    ) -> List[int]:
        """Prepend `num_soft_tokens` dummy token IDs when `config.logic_prompt` is active."""
        return self.prepare_token_ids_with_prefixes(
            token_ids,
            config,
            tokenizer=tokenizer,
            logic_coeff=logic_coeff,
            alidade_gate_g=None,
        )
