"""
Symmetric Dual-Backend Core Abstractions, Model Structural Resolvers, Plasticity Controllers,
and Universal Cartridge Loader.

Supports:
  - Cartridge v1 (`style_vector.safetensors` / `.pt`, `global_concept1_vector`, `logic_prompt`)
  - Cartridge v2.0 (`style_sae_slice.safetensors` residual-preserving Soft Clamping,
    `lexical_match_only` `keyword_patch.safetensors`, `logic_prompt.safetensors`)
  - Cartridge v2.1 (Scheme A Living Cartridge & Mother-Furnace Protocol: heterogeneous multi-layer
    `LayerSaeSlice` for `Style`/`Thought`/`Cognition`/`Concept`/`Logic`, zero `softplus_floor`,
    `group_b_threshold_band` / `group_a_active_only`, bidirectional positive boost + negative
    suppression, per-layer gain/norm envelopes, attention-sink prefix masking, and False Free Will v2
    dynamic threshold sensitization `theta_t = theta_base - s_t * G`).
"""

import copy
import importlib.util
import json
import logging
import os
import re
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple, Union

import numpy as np
from safetensors.numpy import load_file as load_safetensors_numpy
from safetensors.numpy import save_file as save_safetensors_numpy

from pipeline.libs.sae_loader import load_sae_slice_safetensors, save_sae_slice_safetensors

logger = logging.getLogger("cartridge.backends")

LEGAL_V2_1_CLAMP_MODES: Tuple[str, ...] = ("group_b_threshold_band", "group_a_active_only")
FORBIDDEN_SOFTPLUS_MODES = frozenset(
    {"softplus", "softplus_floor", "deprecated_softplus", "baseline_deprecated_softplus"}
)
SAE_SECTION_TYPES = frozenset(
    {"sae_slice", "sae_soft_clamp", "sae_bidirectional", "sae_sensitized"}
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
    """Framework-agnostic runtime representation of a v1, v2.0, or v2.1 Cartridge bundle."""

    name: str = "Unnamed"
    version: str = "2.0"
    base_model: str = ""
    cartridge_dir: str = ""
    manifest: Dict[str, Any] = field(default_factory=dict)

    # Style steering configuration
    style_type: str = "none"  # "none" | "repe_vector" | "sae_soft_clamp"
    style_layers: List[int] = field(default_factory=list)
    style_coeff: float = 1.0  # alpha for v2 sae_soft_clamp (default 1.0); s_coeff for v1 repe_vector (default 0.5)
    style_vector: Optional[np.ndarray] = None  # [d_model] float32 (v1 RepE)

    # v2 SAE Soft Clamping sub-dictionary arrays (single-slice / legacy compatibility)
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
    concept_mode: str = "lexical_match_only"      # "none" | "global_vector" | "lexical_match_only" | "sae_slice" | "sae_sensitized"
    concept_layers: List[int] = field(default_factory=list)
    concept_coeff: float = 0.5
    global_concept_vector: Optional[np.ndarray] = None  # [d_model] float32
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


def _load_tensor_dict_flexible(path: str) -> Dict[str, np.ndarray]:
    """Load `.safetensors` or legacy `.pt` tensor dictionary into float32 numpy arrays."""
    if not os.path.isfile(path):
        return {}
    ext = os.path.splitext(path)[1].lower()
    if ext == ".safetensors":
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
    elif ext in (".pt", ".pth", ".bin"):
        import torch

        try:
            obj = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            return {
                str(k): np.ascontiguousarray(
                    v.detach().cpu().float().numpy() if hasattr(v, "detach") else np.asarray(v),
                    dtype=np.float32,
                )
                for k, v in obj.items()
            }
        arr = obj.detach().cpu().float().numpy() if hasattr(obj, "detach") else np.asarray(obj)
        stem = os.path.splitext(os.path.basename(path))[0]
        return {stem: np.ascontiguousarray(arr, dtype=np.float32)}
    return {}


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
    Universal Cartridge loader supporting:
      - **v1** cartridges (`manifest.json` without `version`, `style_vector.safetensors`/`.pt`,
        `global_concept1_vector.safetensors`/`.pt`, `keyword_patch`, `logic_prompt`)
      - **v2.0** cartridges (`version: "2.0"`, `style.type == "sae_soft_clamp"`,
        `style_sae_slice.safetensors`, `concept.mode == "lexical_match_only"`, `logic_prompt.safetensors`)
      - **v2.1** multi-layer Invoker/Mother-Furnace & False Free Will v2 cartridges
        (`style`/`cognition`/`concept`/`logic` SAE slices, per-layer gain & norm-cap envelopes,
        and `"plasticity"` threshold sensitization parameters).
    """
    if not os.path.isdir(cartridge_dir):
        raise FileNotFoundError(f"Cartridge directory not found: {cartridge_dir}")

    manifest_path = os.path.join(cartridge_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"manifest.json not found in {cartridge_dir}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest: Dict[str, Any] = json.load(f)

    version = str(manifest.get("version", "1.0")).strip()
    name = str(manifest.get("name", os.path.basename(cartridge_dir)))
    base_model = str(manifest.get("base_model", ""))
    legacy_layers = manifest.get("layers") or {}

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
            style_meta.get("layers")
            if "layers" in style_meta
            else style_meta.get("layer", legacy_layers.get("style"))
        )
    else:
        s_layers = _normalize_layer_list(legacy_layers.get("style"))
    cfg.style_layers = s_layers

    cfg.skip_prefix_positions = int(
        style_meta.get("skip_prefix_positions", manifest.get("skip_prefix_positions", 2))
    )

    style_type_raw = str(style_meta.get("type", "")).strip().lower()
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
        not style_type_raw and version.startswith("2") and os.path.isfile(sae_slice_path)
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
    else:
        # Check v1 / RepE style vector (.safetensors or .pt)
        rep_file = style_meta.get("file")
        rep_candidates = (
            [rep_file] if rep_file else ["style_vector.safetensors", "style_vector.pt"]
        )
        for cand in rep_candidates:
            cand_path = os.path.join(cartridge_dir, cand)
            if os.path.isfile(cand_path):
                td = _load_tensor_dict_flexible(cand_path)
                vec = td.get("style_vector")
                if vec is None and td:
                    vec = next(iter(td.values()))
                if vec is not None:
                    cfg.style_type = "repe_vector"
                    cfg.style_vector = vec.reshape(-1)
                    cfg.style_coeff = float(style_meta.get("default_coeff", 0.5))
                    break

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

    # --- 3. Concept Resolution (SAE Sensitized/Slice OR Lexical Patch / Global Vector) ---
    concept_meta = manifest.get("concept") if isinstance(manifest.get("concept"), dict) else {}
    if concept_meta:
        c_layers = _normalize_layer_list(
            concept_meta.get("layers")
            if "layers" in concept_meta
            else concept_meta.get("layer", legacy_layers.get("concept"))
        )
    else:
        c_layers = _normalize_layer_list(legacy_layers.get("concept"))
    cfg.concept_layers = c_layers

    concept_type_str = str(concept_meta.get("type", "")).strip().lower()
    concept_mode_str = str(concept_meta.get("mode", "")).strip().lower()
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

        kp_rel = concept_meta.get("file", "keyword_patch.safetensors")
        for kp_cand in (
            [kp_rel] if "file" in concept_meta else ["keyword_patch.safetensors", "keyword_patch.pt"]
        ):
            kp_path = os.path.join(cartridge_dir, kp_cand)
            if os.path.isfile(kp_path):
                cfg.keyword_patches = {
                    k: v.reshape(-1) for k, v in _load_tensor_dict_flexible(kp_path).items()
                }
                break

        for gc_cand in ("global_concept1_vector.safetensors", "global_concept1_vector.pt"):
            gc_path = os.path.join(cartridge_dir, gc_cand)
            if os.path.isfile(gc_path):
                td = _load_tensor_dict_flexible(gc_path)
                gvec = td.get("global_concept1_vector")
                if gvec is None and td:
                    gvec = next(iter(td.values()))
                if gvec is not None:
                    cfg.global_concept_vector = gvec.reshape(-1)
                    break

        if "mode" in concept_meta:
            raw_c_mode = str(concept_meta["mode"]).strip().lower()
            cfg.concept_mode = "none" if raw_c_mode == "disabled" else raw_c_mode
        elif version.startswith("2"):
            cfg.concept_mode = "lexical_match_only"
        elif cfg.global_concept_vector is not None:
            cfg.concept_mode = "global_vector"
        elif cfg.keyword_patches:
            cfg.concept_mode = "lexical_match_only"
        else:
            cfg.concept_mode = "none"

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
    lp_rel = logic_meta.get("prompt_file", logic_meta.get("file", "logic_prompt.safetensors"))
    if logic_type_str not in SAE_SECTION_TYPES:
        for lp_cand in (
            [lp_rel]
            if ("file" in logic_meta or "prompt_file" in logic_meta)
            else ["logic_prompt.safetensors", "logic_prompt.pt"]
        ):
            lp_path = os.path.join(cartridge_dir, str(lp_cand))
            if os.path.isfile(lp_path):
                td = _load_tensor_dict_flexible(lp_path)
                lvec = td.get("logic_prompt")
                if lvec is None and td and all(
                    k not in td for k in ("W_enc_slice", "W_enc_pos", "W_enc_neg")
                ):
                    lvec = next(iter(td.values()))
                if lvec is not None:
                    cfg.logic_prompt = lvec
                    break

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
    force_static_plasticity: bool = False,
) -> Dict[str, Any]:
    files_map = section_files or {}
    manifest: Dict[str, Any] = {
        "version": "2.0",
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
    elif composed.style_type == "repe_vector" and composed.style_vector is not None:
        manifest["style"] = {
            "type": "repe_vector",
            "file": "style_vector.safetensors",
            "layers": list(composed.style_layers),
            "default_coeff": float(composed.style_coeff),
        }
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
    elif composed.concept_mode == "global_vector" and composed.global_concept_vector is not None:
        manifest["concept"] = {
            "mode": "global_vector",
            "file": "global_concept1_vector.safetensors",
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

    return manifest


def compose_cartridges(
    base_cartridge: Union[str, CartridgeRuntimeConfig],
    *,
    style_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    cognition_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    concept_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    logic_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    name: Optional[str] = None,
    max_delta_ratio_by_layer: Optional[Dict[int, float]] = None,
) -> CartridgeRuntimeConfig:
    """
    Compose a 4-slot Cartridge v2.1 runtime configuration by selectively hot-swapping
    `style`, `cognition`, `concept`, and/or `logic` slots from donor cartridges onto `base_cartridge`.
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

        # Copy slot-specific scalar & legacy payload fields
        if slot_name == "style":
            composed.style_type = donor.style_type
            composed.style_layers = (
                list(donor.style_layers) if donor.style_layers else sorted(copied_layers)
            )
            composed.style_coeff = float(donor.style_coeff)
            composed.style_vector = copy.deepcopy(donor.style_vector)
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
            composed.global_concept_vector = copy.deepcopy(donor.global_concept_vector)
        elif slot_name == "logic":
            composed.logic_prompt = copy.deepcopy(donor.logic_prompt)
            composed.logic_coeff = float(donor.logic_coeff)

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
    name: Optional[str] = None,
    max_delta_ratio_by_layer: Optional[Dict[int, float]] = None,
) -> str:
    """
    Compose and serialize a self-contained v2.1 Cartridge bundle to `output_dir`,
    verifying round-trip reloadability via `load_cartridge_bundle(output_dir)`.
    """
    composed = compose_cartridges(
        base_cartridge,
        style_from=style_from,
        cognition_from=cognition_from,
        concept_from=concept_from,
        logic_from=logic_from,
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

    # Save optional scalar / legacy tensors if present
    if composed.style_type == "repe_vector" and composed.style_vector is not None:
        save_safetensors_numpy(
            {"style_vector": np.ascontiguousarray(composed.style_vector, dtype=np.float32)},
            os.path.join(output_dir, "style_vector.safetensors"),
        )
    elif (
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
    elif composed.concept_mode == "global_vector" and composed.global_concept_vector is not None:
        save_safetensors_numpy(
            {
                "global_concept1_vector": np.ascontiguousarray(
                    composed.global_concept_vector, dtype=np.float32
                )
            },
            os.path.join(output_dir, "global_concept1_vector.safetensors"),
        )

    if composed.logic_prompt is not None:
        save_safetensors_numpy(
            {"logic_prompt": np.ascontiguousarray(composed.logic_prompt, dtype=np.float32)},
            os.path.join(output_dir, "logic_prompt.safetensors"),
        )

    manifest = _build_manifest_dict(
        composed,
        section_files=section_files,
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
        special_token_ids: Optional[Iterable[int]] = None,
    ) -> None:
        """Attach Style, Concept, Cognition, and Logic runtime hooks to `model`."""

    @abstractmethod
    def remove_hooks(self, model: Optional[Any] = None) -> None:
        """Cleanly remove all active hooks and restore original module/class methods."""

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
    ) -> str:
        """Generate text with optional `cartridge` attached and guaranteed cleanup in `finally`."""

    def prepare_token_ids_with_logic(
        self,
        token_ids: List[int],
        config: Optional[CartridgeRuntimeConfig],
        tokenizer: Optional[Any] = None,
        logic_coeff: Optional[float] = None,
    ) -> List[int]:
        """Prepend `num_soft_tokens` dummy token IDs when `config.logic_prompt` is active."""
        if config is None or config.logic_prompt is None:
            return list(token_ids)
        l_coeff = config.logic_coeff if logic_coeff is None else float(logic_coeff)
        if l_coeff <= 0.0:
            return list(token_ids)
        num_soft = int(config.logic_prompt.shape[0])
        pad_id = 0
        if tokenizer is not None:
            cand = getattr(tokenizer, "pad_token_id", None)
            if isinstance(cand, int) and cand >= 0:
                pad_id = cand
        return [pad_id] * num_soft + list(token_ids)
