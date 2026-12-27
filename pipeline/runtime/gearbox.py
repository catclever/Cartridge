"""
Gearbox v2 Turn-Local Ephemeral Clutch Runtime & Serialization (`pipeline/runtime/gearbox.py`).

Extracted from `pipeline/backends/base.py`:
  - `GEARBOX_STAGE1_FORMAT_ID`, `GEARBOX_CLUTCH_FORMAT_ID`, `GEARBOX_FORMAT_IDS`,
    `SUPPORTED_GEARBOX_LANGS`, `CANONICAL_GEARBOX_CLUTCH_NAME`,
    `CANONICAL_CLUTCH_OBJECTIVE`, `DELTA_CLUTCH_OBJECTIVE`,
    `EMBODIED_CLUTCH_OBJECTIVE`, `DIALOGUE_1P_CLUTCH_OBJECTIVE`,
    `NARRATOR_3P_CLUTCH_OBJECTIVE`, `DIRECT_2P_CLUTCH_OBJECTIVE`,
    `LEGAL_CLUTCH_OBJECTIVES`, `GEARBOX_PERSON_PRESETS`
  - `GearboxDialSlice`, `ProbeEarlyStop`, `GearboxFadeSchedule`, `GearboxGearEntry`,
    `GearboxTrackConfig`, `GearboxRuntimeConfig`, `TurnProbeIsolationSpec`
  - `compute_latest_user_probe_isolation`, `build_turn_probe_isolation_for_routes`
  - `default_gearbox_telemetry`, `prepare_gearbox_probe_context`, `finalize_gearbox_probe_route`
  - `load_gearbox_v2_safetensors`, `save_gearbox_v2_safetensors`
"""

import copy
import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file as save_safetensors_numpy

from pipeline.runtime.chat_window import (
    _find_latest_user_turn_bounds,
    detect_turn_language,
    extract_latest_user_probe_ids,
    extract_latest_user_text,
    find_assistant_header_index,
    has_chat_turn_marker,
    locate_latest_user_window,
    resolve_chat_role_token_ids,
)
from pipeline.runtime.slices import (
    _check_finite_array,
    _load_bridge_raw_tensors,
    _pick_first_non_none,
)

if TYPE_CHECKING:
    from pipeline.runtime.bundle_io import CartridgeRuntimeConfig

GEARBOX_STAGE1_FORMAT_ID = "gearbox_v2_stage1a"
GEARBOX_CLUTCH_FORMAT_ID = "gearbox_v2_clutch"
GEARBOX_FORMAT_IDS = frozenset({GEARBOX_CLUTCH_FORMAT_ID, GEARBOX_STAGE1_FORMAT_ID})
SUPPORTED_GEARBOX_LANGS: Tuple[str, ...] = ("zh", "en", "ja", "fr")
CANONICAL_GEARBOX_CLUTCH_NAME: str = "P_prose"
CANONICAL_CLUTCH_OBJECTIVE: str = "content_anchored_kl"
DELTA_CLUTCH_OBJECTIVE: str = "pure_format_delta"
EMBODIED_CLUTCH_OBJECTIVE: str = "pure_embodied_delta"
DIALOGUE_1P_CLUTCH_OBJECTIVE: str = "pure_1p_dialogue_delta"
NARRATOR_3P_CLUTCH_OBJECTIVE: str = "pure_3p_narrator_delta"
DIRECT_2P_CLUTCH_OBJECTIVE: str = "pure_2p_direct_delta"
LEGAL_CLUTCH_OBJECTIVES = frozenset(
    {
        CANONICAL_CLUTCH_OBJECTIVE,
        DELTA_CLUTCH_OBJECTIVE,
        EMBODIED_CLUTCH_OBJECTIVE,
        DIALOGUE_1P_CLUTCH_OBJECTIVE,
        NARRATOR_3P_CLUTCH_OBJECTIVE,
        DIRECT_2P_CLUTCH_OBJECTIVE,
    }
)
GEARBOX_PERSON_PRESETS: Tuple[str, ...] = (
    "0p_format",
    "0p_crisp_terse_t84",
    "0p_crisp_balanced_t144",
    "1p_embodied",
    "3p_narrator",
    "2p_direct",
)
GEARBOX_PRESET_TO_OBJECTIVE: Dict[str, str] = {
    "0p_format": DELTA_CLUTCH_OBJECTIVE,
    "0p_crisp_terse_t84": DELTA_CLUTCH_OBJECTIVE,
    "0p_crisp_balanced_t144": DELTA_CLUTCH_OBJECTIVE,
    "1p_embodied": EMBODIED_CLUTCH_OBJECTIVE,
    "1p_dialogue": DIALOGUE_1P_CLUTCH_OBJECTIVE,
    "3p_narrator": NARRATOR_3P_CLUTCH_OBJECTIVE,
    "2p_direct": DIRECT_2P_CLUTCH_OBJECTIVE,
}


def _compute_dial_gate_batch(
    h_src_np: np.ndarray,
    *,
    expected_d_model: int,
    slice_prose_intent: "GearboxDialSlice",
    slice_tech_intent: "GearboxDialSlice",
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
    """Shared batch register-dial gate computation for Gearbox v2."""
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
class GearboxDialSlice:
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
            raise ValueError(f"GearboxDialSlice.layer must be >= 0, got {self.layer}.")
        self.factor_name = str(self.factor_name or "").strip()
        if not self.factor_name:
            raise ValueError("GearboxDialSlice.factor_name must be non-empty.")

        self.feature_indices = np.ascontiguousarray(self.feature_indices, dtype=np.int64).reshape(-1)
        k = int(self.feature_indices.shape[0])
        if k <= 0:
            raise ValueError(f"GearboxDialSlice '{self.factor_name}' feature_indices must be non-empty.")
        if np.any(self.feature_indices < 0):
            raise ValueError(f"GearboxDialSlice '{self.factor_name}' feature_indices must be >= 0.")

        self.W_enc = np.ascontiguousarray(self.W_enc, dtype=np.float32)
        if self.W_enc.ndim != 2 or self.W_enc.shape[0] != k or self.W_enc.shape[1] <= 0:
            raise ValueError(
                f"GearboxDialSlice '{self.factor_name}' W_enc must have shape ({k}, d_model > 0), "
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
                    f"GearboxDialSlice '{self.factor_name}' {vec_name} shape {vec.shape} != ({k},)."
                )
            _check_finite_array(vec, vec_name, owner=f"GearboxDialSlice({self.factor_name})")
        _check_finite_array(self.W_enc, "W_enc", owner=f"GearboxDialSlice({self.factor_name})")
        self.ref_levels_p75 = np.maximum(self.ref_levels_p75, 1e-4).astype(np.float32)

        self.apply_b_dec_to_input = bool(self.apply_b_dec_to_input)
        if self.b_dec is not None:
            b_dec_arr = np.ascontiguousarray(self.b_dec, dtype=np.float32).reshape(-1)
            if b_dec_arr.shape != (d_model,):
                raise ValueError(
                    f"GearboxDialSlice '{self.factor_name}' b_dec shape {b_dec_arr.shape} != ({d_model},)."
                )
            _check_finite_array(b_dec_arr, "b_dec", owner=f"GearboxDialSlice({self.factor_name})")
            self.b_dec = b_dec_arr
        elif self.apply_b_dec_to_input:
            raise ValueError(
                f"GearboxDialSlice '{self.factor_name}' has apply_b_dec_to_input=True but b_dec is None."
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


class ProbeEarlyStop(Exception):
    """Internal control-flow sentinel to abort partial probe forward passes immediately after target layer."""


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
    slice_prose_intent: Optional[GearboxDialSlice] = None
    slice_tech_intent: Optional[GearboxDialSlice] = None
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
    """Declarative runtime configuration for Gearbox v2 Turn-Local Ephemeral Clutch (`invoker #021 / #036 / #037 / #040`)."""

    gearbox_id: str = "qwen3_8b_gearbox_v2"
    format_id: str = GEARBOX_CLUTCH_FORMAT_ID
    model_repo: str = "Qwen/Qwen3-8B"
    tracks: Dict[str, GearboxTrackConfig] = field(default_factory=dict)
    fade_schedule: GearboxFadeSchedule = field(default_factory=GearboxFadeSchedule)
    require_chat_turn: bool = True
    clutch_objective: str = CANONICAL_CLUTCH_OBJECTIVE

    def __post_init__(self) -> None:
        self.gearbox_id = str(self.gearbox_id or "").strip() or "qwen3_8b_gearbox_v2"
        self.format_id = str(self.format_id or "").strip()
        if self.format_id not in GEARBOX_FORMAT_IDS:
            raise ValueError(
                f"Unsupported Gearbox format_id '{self.format_id}'; expected one of {sorted(GEARBOX_FORMAT_IDS)}."
            )
        self.model_repo = str(self.model_repo or "").strip() or "Qwen/Qwen3-8B"
        self.clutch_objective = (
            CANONICAL_CLUTCH_OBJECTIVE
            if self.clutch_objective is None
            else str(self.clutch_objective).strip()
        )
        if self.clutch_objective not in LEGAL_CLUTCH_OBJECTIVES:
            raise ValueError(
                f"Unsupported Gearbox clutch_objective '{self.clutch_objective}'; "
                f"expected one of {sorted(LEGAL_CLUTCH_OBJECTIVES)}."
            )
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


@dataclass(frozen=True)
class TurnProbeIsolationSpec:
    """
    Canonical Cartridge v2.6 Turn-Probe Isolation contract (`invoker #036`).

    Captures the exact index spans inside the final prefill sequence:
      - `user_probe_span = (u0, u1)`: latest user message tokens before `split_idx`,
        excluding `<|im_start|>user\\n`, attention sinks `[0..skip_prefix_positions)`,
        `<|im_end|>`, and prior conversation history.
      - `splice_span = (s0, s1)`: turn-local pre-assistant ephemeral zone `[Gearbox p_soft,
        Concept v2 Capsules]` excluded from downstream steering (`exclude_spliced`).
      - `expected_prefill_tokens`: exact prefill sequence length after splicing.
    """

    user_probe_span: Tuple[int, int]
    splice_span: Tuple[int, int]
    expected_prefill_tokens: int
    co_splice_order: Tuple[str, ...] = ("gearbox_p_prose_optional", "concept_v2_capsules")
    gearbox_tokens: int = 0
    capsule_tokens: int = 0
    forbid_pre_user_soft_tokens: bool = True

    def __post_init__(self) -> None:
        if len(self.user_probe_span) != 2:
            raise ValueError(f"user_probe_span must have length 2, got {self.user_probe_span!r}.")
        if len(self.splice_span) != 2:
            raise ValueError(f"splice_span must have length 2, got {self.splice_span!r}.")
        u0, u1 = int(self.user_probe_span[0]), int(self.user_probe_span[1])
        s0, s1 = int(self.splice_span[0]), int(self.splice_span[1])
        exp_n = int(self.expected_prefill_tokens)
        gb_n = int(self.gearbox_tokens)
        cap_n = int(self.capsule_tokens)
        co_order = tuple(
            str(x)
            for x in (
                self.co_splice_order
                if self.co_splice_order is not None
                else ("gearbox_p_prose_optional", "concept_v2_capsules")
            )
        )
        forbid_flag = bool(self.forbid_pre_user_soft_tokens)

        object.__setattr__(self, "user_probe_span", (u0, u1))
        object.__setattr__(self, "splice_span", (s0, s1))
        object.__setattr__(self, "expected_prefill_tokens", exp_n)
        object.__setattr__(self, "co_splice_order", co_order)
        object.__setattr__(self, "gearbox_tokens", gb_n)
        object.__setattr__(self, "capsule_tokens", cap_n)
        object.__setattr__(self, "forbid_pre_user_soft_tokens", forbid_flag)

        if gb_n < 0:
            raise ValueError(f"TurnProbeIsolationSpec.gearbox_tokens must be >= 0, got {gb_n}.")
        if cap_n < 0:
            raise ValueError(f"TurnProbeIsolationSpec.capsule_tokens must be >= 0, got {cap_n}.")
        if not (0 <= u0 <= u1 <= s0 <= s1 <= exp_n):
            raise ValueError(
                "Invalid TurnProbeIsolationSpec bounds: expected 0 <= u0 <= u1 <= s0 <= s1 <= exp_n, "
                f"got user_probe_span={(u0, u1)}, splice_span={(s0, s1)}, expected_prefill_tokens={exp_n}."
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_probe_span": [int(self.user_probe_span[0]), int(self.user_probe_span[1])],
            "splice_span": [int(self.splice_span[0]), int(self.splice_span[1])],
            "expected_prefill_tokens": int(self.expected_prefill_tokens),
            "co_splice_order": list(self.co_splice_order),
            "gearbox_tokens": int(self.gearbox_tokens),
            "capsule_tokens": int(self.capsule_tokens),
            "forbid_pre_user_soft_tokens": bool(self.forbid_pre_user_soft_tokens),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TurnProbeIsolationSpec":
        u_raw = data["user_probe_span"]
        s_raw = data["splice_span"]
        return cls(
            user_probe_span=(int(u_raw[0]), int(u_raw[1])),
            splice_span=(int(s_raw[0]), int(s_raw[1])),
            expected_prefill_tokens=int(data["expected_prefill_tokens"]),
            co_splice_order=tuple(
                data.get("co_splice_order")
                or ("gearbox_p_prose_optional", "concept_v2_capsules")
            ),
            gearbox_tokens=int(data.get("gearbox_tokens", 0)),
            capsule_tokens=int(data.get("capsule_tokens", 0)),
            forbid_pre_user_soft_tokens=bool(data.get("forbid_pre_user_soft_tokens", True)),
        )


def compute_latest_user_probe_isolation(
    token_ids: Sequence[int],
    role_ids: Optional[Mapping[str, Any]],
    *,
    split_idx: Optional[int] = None,
    gearbox_tokens: int = 0,
    capsule_tokens: int = 0,
    skip_prefix_positions: int = 2,
    forbid_pre_user_soft_tokens: bool = True,
) -> TurnProbeIsolationSpec:
    """
    Compute `TurnProbeIsolationSpec` on an un-spliced `token_ids` sequence by locating
    the final user message before `split_idx`, skipping template turn/role headers
    (`<|im_start|>user\\n`, `<|turn>user\\n`, `<start_of_turn>user\\n`,
    `<|start_header_id|>user<|end_header_id|>\\n\\n`), leading `newline_ids`, attention
    sinks `[0, skip_prefix_positions)`, and trailing turn-end markers (`turn_end_ids`),
    with clean raw non-chat fallback.
    """
    gb_n = int(gearbox_tokens)
    cap_n = int(capsule_tokens)
    skip_k = max(0, int(skip_prefix_positions))
    ids_list = [int(t) for t in token_ids]
    raw_n = len(ids_list)

    s0 = raw_n if split_idx is None else max(0, min(int(split_idx), raw_n))
    s1 = s0 + gb_n + cap_n
    exp_n = raw_n + gb_n + cap_n

    prefix_ids = ids_list[:s0]
    role_dict = dict(role_ids) if role_ids is not None else None
    bounds = _find_latest_user_turn_bounds(prefix_ids, role_dict) if prefix_ids else None
    if bounds is not None:
        _turn_start, content_start, turn_end, _probe_end = bounds
        u1 = max(0, min(int(turn_end), s0))
        u0 = max(int(content_start), min(skip_k, u1))
        newline_ids: Set[int] = (
            {int(x) for x in (role_dict.get("newline_ids") or set())}
            if role_dict is not None
            else set()
        )
        while u0 < u1 and prefix_ids[u0] in newline_ids:
            u0 += 1
        u0 = max(0, min(u0, u1))
    else:
        u1 = s0
        u0 = min(skip_k, u1)

    return TurnProbeIsolationSpec(
        user_probe_span=(u0, u1),
        splice_span=(s0, s1),
        expected_prefill_tokens=exp_n,
        co_splice_order=("gearbox_p_prose_optional", "concept_v2_capsules"),
        gearbox_tokens=gb_n,
        capsule_tokens=cap_n,
        forbid_pre_user_soft_tokens=bool(forbid_pre_user_soft_tokens),
    )


def build_turn_probe_isolation_for_routes(
    token_ids: Sequence[int],
    role_ids: Optional[Mapping[str, Any]],
    *,
    gearbox_route: Optional[Mapping[str, Any]] = None,
    concept_route: Optional[Mapping[str, Any]] = None,
    num_pre_user_soft_tokens: int = 0,
    skip_prefix_positions: int = 2,
    forbid_pre_user_soft_tokens: bool = False,
) -> TurnProbeIsolationSpec:
    """
    Build `TurnProbeIsolationSpec` for active `gearbox_route` / `concept_route` splices and
    optional legacy pre-user `logic_prompt` soft tokens (`num_pre_user_soft_tokens`).
    Rejects `num_pre_user_soft_tokens > 0` with `ValueError` when `forbid_pre_user_soft_tokens=True`.
    """
    n_pre = int(num_pre_user_soft_tokens)
    if n_pre < 0:
        raise ValueError(f"num_pre_user_soft_tokens must be >= 0, got {n_pre}.")
    if forbid_pre_user_soft_tokens and n_pre > 0:
        raise ValueError(
            "Cartridge v2.6 coexistence guard (`forbid_pre_user_soft_tokens=True`) "
            f"forbids prepending {n_pre} pre-user soft tokens."
        )

    ids_list = [int(t) for t in token_ids]
    role_dict = dict(role_ids) if role_ids is not None else None

    gb_active = bool(gearbox_route is not None and gearbox_route.get("clutch_active"))
    k_gb = int(gearbox_route.get("k_soft", 0)) if (gb_active and gearbox_route is not None) else 0
    cap_active = bool(concept_route is not None and concept_route.get("capsule_active"))
    if cap_active and concept_route is not None:
        cap_ids = concept_route.get("capsule_token_ids")
        k_cap = int(len(cap_ids)) if cap_ids is not None else int(concept_route.get("k_cap", 0))
    else:
        k_cap = 0

    split_idx: Optional[int] = None
    if k_gb > 0 and gearbox_route is not None:
        split_idx = gearbox_route.get("target_split_idx")
    elif k_cap > 0 and concept_route is not None:
        split_idx = concept_route.get("target_split_idx")
    elif gearbox_route is not None and gearbox_route.get("target_split_idx") is not None:
        split_idx = gearbox_route.get("target_split_idx")
    elif concept_route is not None and concept_route.get("target_split_idx") is not None:
        split_idx = concept_route.get("target_split_idx")
    else:
        split_idx = find_assistant_header_index(ids_list, role_dict)

    if split_idx is None:
        k_gb = 0
        k_cap = 0

    base_spec = compute_latest_user_probe_isolation(
        ids_list,
        role_dict,
        split_idx=split_idx,
        gearbox_tokens=k_gb,
        capsule_tokens=k_cap,
        skip_prefix_positions=skip_prefix_positions,
        forbid_pre_user_soft_tokens=forbid_pre_user_soft_tokens,
    )
    if n_pre == 0:
        return base_spec
    return TurnProbeIsolationSpec(
        user_probe_span=(
            base_spec.user_probe_span[0] + n_pre,
            base_spec.user_probe_span[1] + n_pre,
        ),
        splice_span=(
            base_spec.splice_span[0] + n_pre,
            base_spec.splice_span[1] + n_pre,
        ),
        expected_prefill_tokens=base_spec.expected_prefill_tokens + n_pre,
        co_splice_order=base_spec.co_splice_order,
        gearbox_tokens=base_spec.gearbox_tokens,
        capsule_tokens=base_spec.capsule_tokens,
        forbid_pre_user_soft_tokens=bool(forbid_pre_user_soft_tokens),
    )


def default_gearbox_telemetry(enabled: bool = False) -> Dict[str, Any]:
    """Return canonical initial Gearbox v2 telemetry dictionary."""
    return {
        "enabled": bool(enabled),
        "lang": "",
        "gear_name": "",
        "clutch_objective": "",
        "gate_g": 0.0,
        "chat_turn_detected": False,
        "clutch_active": False,
        "clutch_kv_start": None,
        "clutch_kv_end": None,
        "fade_start_step": None,
        "attn_fade_hooks_installed": False,
        "fade_steps_applied": 0,
        "decode_step": 0,
        "last_fade_bias": 0.0,
        "turn_probe_isolation": None,
        "short_circuited": False,
        "short_circuit_reason": "",
    }


def _make_gearbox_route_dict(
    *,
    enabled: bool,
    lang: str = "",
    gear_name: str = "",
    clutch_objective: str = "",
    gate_g: float = 0.0,
    chat_turn_detected: bool = False,
    target_split_idx: Optional[int] = None,
    k_soft: int = 0,
    clutch_active: bool = False,
    fade_schedule: Optional[GearboxFadeSchedule] = None,
    attn_fade_hooks_installed: bool = False,
    turn_probe_isolation: Optional[Dict[str, Any]] = None,
    short_circuited: bool = False,
    short_circuit_reason: str = "",
) -> Dict[str, Any]:
    fs = fade_schedule if fade_schedule is not None else GearboxFadeSchedule()
    iso_copy = copy.deepcopy(turn_probe_isolation) if turn_probe_isolation is not None else None
    tel = default_gearbox_telemetry(enabled=enabled)
    tel["lang"] = lang
    tel["gear_name"] = gear_name
    tel["clutch_objective"] = str(clutch_objective or "")
    tel["gate_g"] = float(gate_g)
    tel["chat_turn_detected"] = bool(chat_turn_detected)
    tel["clutch_active"] = bool(clutch_active)
    tel["fade_start_step"] = fs.fade_start_step if enabled else None
    tel["attn_fade_hooks_installed"] = bool(attn_fade_hooks_installed)
    tel["turn_probe_isolation"] = copy.deepcopy(iso_copy)
    tel["short_circuited"] = bool(short_circuited)
    tel["short_circuit_reason"] = str(short_circuit_reason)
    return {
        "enabled": bool(enabled),
        "lang": lang,
        "gear_name": gear_name,
        "clutch_objective": str(clutch_objective or ""),
        "gate_g": float(gate_g),
        "chat_turn_detected": bool(chat_turn_detected),
        "target_split_idx": target_split_idx,
        "k_soft": int(k_soft),
        "clutch_active": bool(clutch_active),
        "fade_start_step": fs.fade_start_step if enabled else None,
        "fade_biases": tuple(fs.fade_biases),
        "attn_fade_hooks_installed": bool(attn_fade_hooks_installed),
        "turn_probe_isolation": iso_copy,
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
            clutch_objective=(gearbox.clutch_objective if gearbox is not None else ""),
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
            clutch_objective=gearbox.clutch_objective,
            chat_turn_detected=chat_detected,
            fade_schedule=fade_sched,
            short_circuited=True,
            short_circuit_reason="empty_or_single_token",
        )

    if require_chat and split_idx is None:
        return None, _make_gearbox_route_dict(
            enabled=True,
            clutch_objective=gearbox.clutch_objective,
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
            clutch_objective=gearbox.clutch_objective,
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
        "clutch_objective": gearbox.clutch_objective,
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
    clutch_obj = str(
        probe_ctx.get("clutch_objective")
        or (config.gearbox.clutch_objective if config.gearbox is not None else "")
    )
    return _make_gearbox_route_dict(
        enabled=True,
        lang=probe_ctx["lang"],
        gear_name=gear_entry.gear_name,
        clutch_objective=clutch_obj,
        gate_g=gate_g,
        chat_turn_detected=probe_ctx["chat_detected"],
        target_split_idx=split_idx,
        k_soft=gear_entry.k_soft,
        clutch_active=clutch_active,
        fade_schedule=probe_ctx["fade_schedule"],
        attn_fade_hooks_installed=False,
        turn_probe_isolation=probe_ctx.get("turn_probe_isolation"),
        short_circuited=False,
        short_circuit_reason="",
    )


def _resolve_gearbox_safetensors_path(path: str, prefix: str = "qwen3_8b_gearbox_v2") -> str:
    if os.path.isfile(path):
        return path
    if os.path.isdir(path):
        candidates: List[str] = []
        if prefix == "qwen3_8b_gearbox_v2":
            candidates.append("qwen3_8b_gearbox_v2_delta.safetensors")
        else:
            candidates.append(f"{prefix}_delta.safetensors")
        candidates.extend(
            [
                f"{prefix}.safetensors",
                "qwen3_8b_gearbox_v2_delta.safetensors",
                "qwen3_8b_gearbox_v2.safetensors",
                "qwen3_8b_gearbox_v2_stage1b.safetensors",
            ]
        )
        seen_cands: Set[str] = set()
        for cand_name in candidates:
            if cand_name in seen_cands:
                continue
            seen_cands.add(cand_name)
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
                    if "clutch_objective" not in parsed and meta.get("clutch_objective"):
                        parsed["clutch_objective"] = meta["clutch_objective"]
                    return parsed
            if meta.get("format") or meta.get("clutch_objective"):
                out_meta: Dict[str, Any] = {}
                if meta.get("format"):
                    out_meta["format"] = meta["format"]
                if meta.get("clutch_objective"):
                    out_meta["clutch_objective"] = meta["clutch_objective"]
                return out_meta
    except Exception:
        pass
    return {}


def _infer_clutch_objective_from_name(gearbox_id: str, filename: str) -> str:
    """Fallback objective inference when `_config.json` omits `clutch_objective`."""
    hay = f"{gearbox_id} {filename}".lower()
    if "1p_embodied" in hay or "embodied" in hay:
        return EMBODIED_CLUTCH_OBJECTIVE
    if "3p_narrator" in hay or "narrator" in hay:
        return NARRATOR_3P_CLUTCH_OBJECTIVE
    if "2p_direct" in hay or "direct" in hay:
        return DIRECT_2P_CLUTCH_OBJECTIVE
    if "1p_dialogue" in hay:
        return DIALOGUE_1P_CLUTCH_OBJECTIVE
    if "0p_format" in hay or "0p_crisp" in hay or "delta" in hay:
        return DELTA_CLUTCH_OBJECTIVE
    return CANONICAL_CLUTCH_OBJECTIVE


def load_gearbox_v2_safetensors(
    path: str,
    prefix: str = "qwen3_8b_gearbox_v2",
) -> GearboxRuntimeConfig:
    """
    Load an upstream `invoker #021 / #036 / #037 / #040` Gearbox v2 single-clutch artifact
    (`.safetensors` + `_config.json` or embedded `gearbox_config` metadata), accepting
    `gearbox_v2_clutch` and single-clutch `gearbox_v2_stage1a`, preserving explicit
    `"fade_start_step": null` and resolving `clutch_objective` (`content_anchored_kl`,
    `pure_format_delta`, `pure_embodied_delta`, `pure_1p_dialogue_delta`,
    `pure_3p_narrator_delta`, `pure_2p_direct_delta`).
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
    # [BUG FIX - Explicit Null fade_start_step Preservation]
    # 1. Problem fixed: `_pick_first_non_none(fade_sec.get("fade_start_step"), cfg.get("fade_start_step"), 64)`
    #    skipped explicit `None` (`"fade_start_step": null` in `qwen3_8b_gearbox_v2_delta_config.json` and
    #    embedded safetensors metadata) and replaced it with default `64`.
    # 2. Method / logic used: Check explicit key presence in `fade_sec` and `cfg` first so an explicit
    #    `None` is preserved verbatim, falling back to `64` only when the key is absent from both.
    # 3. Caveats: `fade_start_step=None` disables decode-step attention fade hooks in runtime backends.
    if "fade_start_step" in fade_sec:
        raw_fade_start = fade_sec["fade_start_step"]
    elif "fade_start_step" in cfg:
        raw_fade_start = cfg["fade_start_step"]
    else:
        raw_fade_start = 64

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
        slice_prose = GearboxDialSlice(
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
        slice_tech = GearboxDialSlice(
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
    gearbox_id = str(_pick_first_non_none(cfg.get("gearbox_id"), stem_name))
    raw_obj = _pick_first_non_none(cfg.get("clutch_objective"), cfg.get("distill_mode"))
    if raw_obj is not None and str(raw_obj).strip():
        clutch_objective = str(raw_obj).strip()
        if clutch_objective in GEARBOX_PRESET_TO_OBJECTIVE:
            clutch_objective = GEARBOX_PRESET_TO_OBJECTIVE[clutch_objective]
    else:
        clutch_objective = _infer_clutch_objective_from_name(gearbox_id, os.path.basename(st_path))

    return GearboxRuntimeConfig(
        gearbox_id=gearbox_id,
        format_id=fmt,
        model_repo=str(_pick_first_non_none(cfg.get("model_repo"), cfg.get("base_model"), "Qwen/Qwen3-8B")),
        tracks=tracks,
        fade_schedule=fade_schedule,
        require_chat_turn=bool(_pick_first_non_none(cfg.get("require_chat_turn"), True)),
        clutch_objective=clutch_objective,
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
        "clutch_objective": config.clutch_objective,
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
        "clutch_objective": config.clutch_objective,
        "gearbox_config": json.dumps(gearbox_cfg, ensure_ascii=False),
    }
    save_safetensors_numpy(tensors, out_st_path, metadata=metadata)

    stem, _ = os.path.splitext(out_st_path)
    cfg_path = f"{stem}_config.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(gearbox_cfg, f, ensure_ascii=False, indent=2)

    return out_st_path, cfg_path


__all__ = [
    "CANONICAL_CLUTCH_OBJECTIVE",
    "CANONICAL_GEARBOX_CLUTCH_NAME",
    "DELTA_CLUTCH_OBJECTIVE",
    "DIALOGUE_1P_CLUTCH_OBJECTIVE",
    "DIRECT_2P_CLUTCH_OBJECTIVE",
    "EMBODIED_CLUTCH_OBJECTIVE",
    "GEARBOX_CLUTCH_FORMAT_ID",
    "GEARBOX_FORMAT_IDS",
    "GEARBOX_PERSON_PRESETS",
    "GEARBOX_PRESET_TO_OBJECTIVE",
    "GEARBOX_STAGE1_FORMAT_ID",
    "LEGAL_CLUTCH_OBJECTIVES",
    "NARRATOR_3P_CLUTCH_OBJECTIVE",
    "SUPPORTED_GEARBOX_LANGS",
    "GearboxDialSlice",
    "GearboxFadeSchedule",
    "GearboxGearEntry",
    "GearboxRuntimeConfig",
    "GearboxTrackConfig",
    "ProbeEarlyStop",
    "TurnProbeIsolationSpec",
    "build_turn_probe_isolation_for_routes",
    "compute_latest_user_probe_isolation",
    "default_gearbox_telemetry",
    "finalize_gearbox_probe_route",
    "load_gearbox_v2_safetensors",
    "prepare_gearbox_probe_context",
    "save_gearbox_v2_safetensors",
]
