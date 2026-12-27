"""
Early-to-Mid Layer Voice Projector & Anti-Warmth Shell Runtime (`pipeline/runtime/early_voice.py`).

Implements Cartridge `#054` optional Phase 1 runtime hooks aligned with upstream `invoker #059`:
  - `EarlyVoiceProjectorBank` / `EarlyVoiceProjectorLayerParam` (`early_voice_projector_bank_v1`)
  - `AntiWarmthShellBank` / `AntiWarmthShellLayerParam` (`anti_warmth_shell_bank_v1`)
  - `EarlyVoiceProjectorHook` (multi-backend: NumPy / Apple MLX / PyTorch)
  - `AntiWarmthShellHook` (multi-backend: NumPy / Apple MLX / PyTorch)
  - `default_early_voice_telemetry`, `default_anti_warmth_telemetry`

Key invariants enforced:
  1. Zero import from `invoker` or `orrery`.
  2. Strict `float32` `.safetensors` + companion `_config.json` atomic serialization.
  3. Safe anti-loop defaults (`mask_mode="assistant_and_decode"`, `steady_scale=0.35`,
     `max_delta_ratio_steady=0.045`, warning if `steady_scale >= 0.8`).
  4. Exact `0.0` delta on `[0, splice_end)` (user prompt span and spliced Gearbox tokens) under
     `assistant_and_decode`, preserving upstream `L12/L18/L20` probe invariance.
  5. Exact `O(1)` short-circuit returning `h` unchanged when `gate_g <= 0.0`, `coeff/gamma <= 0.0`,
     `seq_len == 0`, or no masked positions are active.
  6. Safe `TurnProbeIsolationSpec.from_dict(...)` normalization when dict isolation is passed.
"""

from __future__ import annotations

import copy
import json
import math
import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file as save_safetensors_numpy

from pipeline.runtime.gearbox import TurnProbeIsolationSpec

# ---------------------------------------------------------------------------
# Constants & Safe Defaults (#059 anti-loop red line)
# ---------------------------------------------------------------------------

EARLY_VOICE_PROJECTOR_FORMAT_ID: str = "early_voice_projector_bank_v1"
ANTI_WARMTH_SHELL_FORMAT_ID: str = "anti_warmth_shell_bank_v1"
LEGAL_EARLY_MASK_MODES: Tuple[str, ...] = ("assistant_and_decode", "exclude_spliced")

DEFAULT_MASK_MODE: str = "assistant_and_decode"
DEFAULT_LEAD_WINDOW_TOKENS: int = 22
DEFAULT_LEAD_BOOST: float = 1.42
DEFAULT_STEADY_SCALE: float = 0.35
DEFAULT_MAX_DELTA_RATIO_LEAD: float = 0.10
DEFAULT_MAX_DELTA_RATIO_STEADY: float = 0.045
DEFAULT_ANTI_WARMTH_GAMMA: float = 0.35


# ---------------------------------------------------------------------------
# Pure Helpers
# ---------------------------------------------------------------------------


def _is_mlx_array(x: Any) -> bool:
    return type(x).__module__.startswith("mlx.")


def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch")


def _check_finite_f32(arr: np.ndarray, name: str, owner: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{owner}.{name} contains non-finite values (NaN/Inf).")


def _coerce_isolation(
    isolation: Optional[Union[TurnProbeIsolationSpec, Mapping[str, Any]]],
) -> Optional[TurnProbeIsolationSpec]:
    if isolation is None:
        return None
    if isinstance(isolation, TurnProbeIsolationSpec):
        return isolation
    if isinstance(isolation, Mapping):
        return TurnProbeIsolationSpec.from_dict(dict(isolation))
    raise TypeError(
        f"Expected TurnProbeIsolationSpec, Mapping, or None; got {type(isolation).__name__}."
    )


def _atomic_write_json(path: str, payload: Mapping[str, Any]) -> None:
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def _atomic_save_safetensors(
    tensors: Dict[str, np.ndarray],
    path: str,
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    tmp_path = f"{path}.tmp.{os.getpid()}"
    save_safetensors_numpy(tensors, tmp_path, metadata=metadata)
    os.replace(tmp_path, path)


def _build_position_steering_mask(
    start_pos: int,
    seq_len: int,
    *,
    mask_mode: str = DEFAULT_MASK_MODE,
    isolation: Optional[TurnProbeIsolationSpec] = None,
    skip_prefix_positions: int = 2,
) -> np.ndarray:
    """
    Build boolean steering mask of shape `[seq_len]` for positions `[start_pos, start_pos + seq_len)`.

    - `assistant_and_decode`:
        If `isolation is not None`: `pos >= isolation.splice_span[1]` (strictly protects
        user span and spliced Gearbox/capsule tokens; falls back to
        `max(expected_prefill_tokens - 1, user_probe_span[1], skip_prefix_positions)` when
        `splice_span[1] == 0`).
        If `isolation is None`: on prefill (`start_pos == 0 and seq_len > 1`) steer only `[-1]`;
        otherwise `pos >= skip_prefix_positions`.
    - `exclude_spliced`:
        `pos >= skip_prefix_positions` AND NOT inside `[splice_span[0], splice_span[1])`.
    """
    mode = str(mask_mode or DEFAULT_MASK_MODE).strip().lower()
    if mode not in LEGAL_EARLY_MASK_MODES:
        raise ValueError(
            f"Unsupported mask_mode '{mask_mode}'. Expected one of {LEGAL_EARLY_MASK_MODES}."
        )
    if seq_len <= 0:
        return np.zeros((0,), dtype=bool)

    positions = np.arange(int(start_pos), int(start_pos) + int(seq_len), dtype=np.int64)
    skip_p = max(0, int(skip_prefix_positions))

    if mode == "assistant_and_decode":
        if isolation is not None:
            s_end = int(isolation.splice_span[1])
            if s_end > 0:
                return positions >= s_end
            fallback_start = max(
                int(isolation.expected_prefill_tokens) - 1,
                int(isolation.user_probe_span[1]),
                skip_p,
            )
            return positions >= fallback_start
        if int(start_pos) == 0 and int(seq_len) > 1:
            mask = np.zeros((int(seq_len),), dtype=bool)
            mask[-1] = True
            return mask
        return positions >= skip_p

    # exclude_spliced
    mask = positions >= skip_p
    if isolation is not None:
        s0, s1 = int(isolation.splice_span[0]), int(isolation.splice_span[1])
        if s1 > s0:
            mask = mask & ~((positions >= s0) & (positions < s1))
    return mask


def _build_lead_window_mask(
    start_pos: int,
    seq_len: int,
    *,
    isolation: Optional[TurnProbeIsolationSpec] = None,
    lead_window_tokens: int = DEFAULT_LEAD_WINDOW_TOKENS,
) -> np.ndarray:
    """
    Build boolean lead-window mask of shape `[seq_len]` for `[start_pos, start_pos + seq_len)`.

    - If `isolation is None`: on prefill (`start_pos == 0 and seq_len > 1`) only `[-1]`,
      else all `True`.
    - If `isolation is not None`:
      `lead_lo = max(0, expected_prefill_tokens - 1)`,
      `lead_hi = expected_prefill_tokens + max(0, lead_window_tokens)`,
      `(pos >= lead_lo) & (pos < lead_hi)`.
    """
    if seq_len <= 0:
        return np.zeros((0,), dtype=bool)
    if isolation is None:
        if int(start_pos) == 0 and int(seq_len) > 1:
            mask = np.zeros((int(seq_len),), dtype=bool)
            mask[-1] = True
            return mask
        return np.ones((int(seq_len),), dtype=bool)

    positions = np.arange(int(start_pos), int(start_pos) + int(seq_len), dtype=np.int64)
    exp_p = int(isolation.expected_prefill_tokens)
    lead_lo = max(0, exp_p - 1)
    lead_hi = exp_p + max(0, int(lead_window_tokens))
    return (positions >= lead_lo) & (positions < lead_hi)


def _build_schedule_and_cap_np(
    start_pos: int,
    seq_len: int,
    *,
    isolation: Optional[TurnProbeIsolationSpec] = None,
    lead_window_tokens: int = DEFAULT_LEAD_WINDOW_TOKENS,
    lead_boost: float = DEFAULT_LEAD_BOOST,
    steady_scale: float = DEFAULT_STEADY_SCALE,
    max_delta_ratio_lead: float = DEFAULT_MAX_DELTA_RATIO_LEAD,
    max_delta_ratio_steady: float = DEFAULT_MAX_DELTA_RATIO_STEADY,
    steady_decay_end_token: Optional[int] = None,
    inferred_prefill_tokens: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build `(lead_mask [M] bool, sched_w [M] float32, cap_w [M] float32)`.

    When `steady_decay_end_token is None`: preserves exact #054 constant steady tail.
    When `steady_decay_end_token is not None`:
      - Inside lead window (`pos < lead_hi`): `lead_boost` / `max_delta_ratio_lead`.
      - Between `lead_hi` and `decay_end`: linear decay `steady_scale * (1 - t)` /
        `max_delta_ratio_steady * (1 - t)` where `t = clip((pos - lead_hi) / max(1, decay_end - lead_hi), 0, 1)`.
      - At `pos >= decay_end`: exact `0.0` weight and exact `0.0` cap.
    """
    lead_mask_np = _build_lead_window_mask(
        start_pos,
        seq_len,
        isolation=isolation,
        lead_window_tokens=lead_window_tokens,
    )
    if seq_len <= 0:
        z = np.zeros((0,), dtype=np.float32)
        return lead_mask_np, z, z

    if steady_decay_end_token is None:
        sched_w_np = np.where(lead_mask_np, lead_boost, steady_scale).astype(np.float32)
        cap_w_np = np.where(lead_mask_np, max_delta_ratio_lead, max_delta_ratio_steady).astype(np.float32)
        return lead_mask_np, sched_w_np, cap_w_np

    positions = np.arange(int(start_pos), int(start_pos) + int(seq_len), dtype=np.int64)
    lead_win = max(0, int(lead_window_tokens))
    dec_end_off = int(steady_decay_end_token)

    if isolation is not None:
        exp_p = int(isolation.expected_prefill_tokens)
        lead_lo = max(0, exp_p - 1)
        lead_hi = exp_p + lead_win
        decay_end = exp_p + dec_end_off
        span = float(max(1, decay_end - lead_hi))
        t = np.clip((positions - lead_hi).astype(np.float32) / span, 0.0, 1.0)
        tail_factor = (1.0 - t).astype(np.float32)
        sched_w_np = np.where(
            positions < lead_lo,
            np.float32(steady_scale),
            np.where(
                positions < lead_hi,
                np.float32(lead_boost),
                np.where(
                    positions >= decay_end,
                    np.float32(0.0),
                    np.float32(steady_scale) * tail_factor,
                ),
            ),
        ).astype(np.float32)
        cap_w_np = np.where(
            positions < lead_lo,
            np.float32(max_delta_ratio_steady),
            np.where(
                positions < lead_hi,
                np.float32(max_delta_ratio_lead),
                np.where(
                    positions >= decay_end,
                    np.float32(0.0),
                    np.float32(max_delta_ratio_steady) * tail_factor,
                ),
            ),
        ).astype(np.float32)
        return lead_mask_np, sched_w_np, cap_w_np

    # isolation is None
    if int(start_pos) == 0 and int(seq_len) > 1:
        sched_w_np = np.where(lead_mask_np, lead_boost, 0.0).astype(np.float32)
        cap_w_np = np.where(lead_mask_np, max_delta_ratio_lead, 0.0).astype(np.float32)
        return lead_mask_np, sched_w_np, cap_w_np

    exp_p = int(inferred_prefill_tokens) if inferred_prefill_tokens is not None else 0
    lead_hi = exp_p + lead_win
    decay_end = exp_p + dec_end_off
    span = float(max(1, decay_end - lead_hi))
    t = np.clip((positions - lead_hi).astype(np.float32) / span, 0.0, 1.0)
    tail_factor = (1.0 - t).astype(np.float32)
    sched_w_np = np.where(
        positions < lead_hi,
        np.float32(lead_boost),
        np.where(
            positions >= decay_end,
            np.float32(0.0),
            np.float32(steady_scale) * tail_factor,
        ),
    ).astype(np.float32)
    cap_w_np = np.where(
        positions < lead_hi,
        np.float32(max_delta_ratio_lead),
        np.where(
            positions >= decay_end,
            np.float32(0.0),
            np.float32(max_delta_ratio_steady) * tail_factor,
        ),
    ).astype(np.float32)
    return lead_mask_np, sched_w_np, cap_w_np


def _overlap_slice(
    start_pos: int,
    seq_len: int,
    span: Tuple[int, int],
) -> Optional[Tuple[int, int]]:
    s0, s1 = int(span[0]), int(span[1])
    if s1 <= s0 or seq_len <= 0:
        return None
    ov0 = max(int(start_pos), s0)
    ov1 = min(int(start_pos) + int(seq_len), s1)
    if ov1 <= ov0:
        return None
    return ov0 - int(start_pos), ov1 - int(start_pos)


def _resolve_companion_paths(path: str) -> Tuple[str, str]:
    p = str(path)
    if p.lower().endswith(".safetensors"):
        st_path = p
        cfg_path = f"{p[: -len('.safetensors')]}_config.json"
    elif p.lower().endswith("_config.json"):
        cfg_path = p
        st_path = f"{p[: -len('_config.json')]}.safetensors"
    else:
        st_path = f"{p}.safetensors"
        cfg_path = f"{p}_config.json"
    return st_path, cfg_path


def _load_safetensors_numpy(st_path: str) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    tensors: Dict[str, np.ndarray] = {}
    meta: Dict[str, str] = {}
    with safe_open(st_path, framework="numpy") as f:
        raw_meta = f.metadata()
        if isinstance(raw_meta, dict):
            meta = {str(k): str(v) for k, v in raw_meta.items()}
        for key in f.keys():
            tensors[str(key)] = np.ascontiguousarray(f.get_tensor(key), dtype=np.float32)
    return tensors, meta


# ---------------------------------------------------------------------------
# Telemetry Defaults
# ---------------------------------------------------------------------------


def default_early_voice_telemetry(enabled: bool = False) -> Dict[str, Any]:
    """Return canonical initial telemetry dictionary for `EarlyVoiceProjectorHook`."""
    return {
        "enabled": bool(enabled),
        "book_name": "",
        "layers": [],
        "mask_mode": DEFAULT_MASK_MODE,
        "coeff": 0.0,
        "coeff_scale": 1.0,
        "effective_coeff": 0.0,
        "steady_decay_end_token": None,
        "gate_g": 0.0,
        "active_tokens": 0,
        "lead_tokens_steered": 0,
        "short_circuit_calls": 0,
        "max_delta_ratio_seen": 0.0,
        "mean_delta_ratio_seen": 0.0,
        "user_span_delta_max": 0.0,
        "spliced_span_delta_max": 0.0,
    }


def default_anti_warmth_telemetry(enabled: bool = False) -> Dict[str, Any]:
    """Return canonical initial telemetry dictionary for `AntiWarmthShellHook`."""
    return {
        "enabled": bool(enabled),
        "layers": [],
        "mask_mode": DEFAULT_MASK_MODE,
        "gamma": 0.0,
        "gamma_scale": 1.0,
        "effective_gamma": 0.0,
        "steady_decay_end_token": None,
        "gate_g": 0.0,
        "active_tokens": 0,
        "short_circuit_calls": 0,
        "deadzone_zero_calls": 0,
        "max_excess_seen": 0.0,
        "max_delta_ratio_seen": 0.0,
        "mean_delta_ratio_seen": 0.0,
        "user_span_delta_max": 0.0,
        "spliced_span_delta_max": 0.0,
    }


# ---------------------------------------------------------------------------
# EarlyVoiceProjectorBank
# ---------------------------------------------------------------------------


@dataclass
class EarlyVoiceProjectorLayerParam:
    """Per-layer weights for `EarlyVoiceProjectorBank` (`early_voice_projector_bank_v1`)."""

    layer: int
    rms: float
    v_anti_rlhf: np.ndarray  # [D] float32
    v_contrast: np.ndarray   # [D] float32
    v_cadence: np.ndarray    # [D] float32
    U_voice: np.ndarray      # [r, D] float32
    mu_target: np.ndarray    # [D] float32
    mu_rlhf: np.ndarray      # [D] float32
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.layer = int(self.layer)
        self.rms = float(self.rms)
        owner = f"EarlyVoiceProjectorLayerParam(L{self.layer})"
        if not (math.isfinite(self.rms) and self.rms > 0.0):
            raise ValueError(f"{owner}.rms must be finite and > 0, got {self.rms}.")

        self.v_anti_rlhf = np.ascontiguousarray(self.v_anti_rlhf, dtype=np.float32).reshape(-1)
        d = int(self.v_anti_rlhf.shape[0])
        if d <= 0:
            raise ValueError(f"{owner}.v_anti_rlhf must be non-empty.")

        self.v_contrast = np.ascontiguousarray(self.v_contrast, dtype=np.float32).reshape(-1)
        self.v_cadence = np.ascontiguousarray(self.v_cadence, dtype=np.float32).reshape(-1)
        self.mu_target = np.ascontiguousarray(self.mu_target, dtype=np.float32).reshape(-1)
        self.mu_rlhf = np.ascontiguousarray(self.mu_rlhf, dtype=np.float32).reshape(-1)
        for v_name, vec in (
            ("v_anti_rlhf", self.v_anti_rlhf),
            ("v_contrast", self.v_contrast),
            ("v_cadence", self.v_cadence),
            ("mu_target", self.mu_target),
            ("mu_rlhf", self.mu_rlhf),
        ):
            if vec.shape != (d,):
                raise ValueError(f"{owner}.{v_name} shape {vec.shape} != ({d},).")
            _check_finite_f32(vec, v_name, owner)

        uv = np.ascontiguousarray(self.U_voice, dtype=np.float32)
        if uv.size == 0:
            uv = np.zeros((0, d), dtype=np.float32)
        elif uv.ndim == 1:
            uv = uv.reshape(1, d)
        if uv.ndim != 2 or int(uv.shape[1]) != d:
            raise ValueError(f"{owner}.U_voice shape {uv.shape} incompatible with d_model={d}.")
        _check_finite_f32(uv, "U_voice", owner)
        self.U_voice = uv

    @property
    def d_model(self) -> int:
        return int(self.v_anti_rlhf.shape[0])

    @property
    def u_voice_rank(self) -> int:
        return int(self.U_voice.shape[0])


@dataclass
class EarlyVoiceProjectorBank:
    """Framework-agnostic bank of early-to-mid layer voice projection operators."""

    book_name: str
    model_repo: str
    d_model: int
    layers: Tuple[int, ...]
    rank: int
    layer_params: Dict[int, EarlyVoiceProjectorLayerParam]
    format_id: str = EARLY_VOICE_PROJECTOR_FORMAT_ID
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.format_id = str(self.format_id or EARLY_VOICE_PROJECTOR_FORMAT_ID).strip()
        if self.format_id != EARLY_VOICE_PROJECTOR_FORMAT_ID:
            raise ValueError(
                f"Unsupported EarlyVoiceProjectorBank format '{self.format_id}'; "
                f"expected '{EARLY_VOICE_PROJECTOR_FORMAT_ID}'."
            )
        self.book_name = str(self.book_name or "").strip()
        self.model_repo = str(self.model_repo or "").strip()
        self.d_model = int(self.d_model)
        if self.d_model <= 0:
            raise ValueError(f"EarlyVoiceProjectorBank.d_model must be > 0, got {self.d_model}.")
        self.layers = tuple(sorted(int(l) for l in self.layers))
        self.rank = int(self.rank)
        norm_params: Dict[int, EarlyVoiceProjectorLayerParam] = {}
        for k, v in self.layer_params.items():
            l_i = int(k)
            if v.d_model != self.d_model:
                raise ValueError(
                    f"EarlyVoiceProjectorBank layer L{l_i} d_model={v.d_model} != {self.d_model}."
                )
            norm_params[l_i] = v
        self.layer_params = norm_params
        for l_i in self.layers:
            if l_i not in self.layer_params:
                raise ValueError(f"Missing layer_params entry for layer L{l_i}.")

    def save_safetensors(self, path: str) -> Tuple[str, str]:
        st_path, cfg_path = _resolve_companion_paths(path)
        parent = os.path.dirname(os.path.abspath(st_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        tensors: Dict[str, np.ndarray] = {}
        lp_cfg: Dict[str, Any] = {}
        for l_i in self.layers:
            lp = self.layer_params[l_i]
            prefix = f"L{l_i}"
            tensors[f"{prefix}.v_anti_rlhf"] = np.ascontiguousarray(lp.v_anti_rlhf, dtype=np.float32)
            tensors[f"{prefix}.v_contrast"] = np.ascontiguousarray(lp.v_contrast, dtype=np.float32)
            tensors[f"{prefix}.v_cadence"] = np.ascontiguousarray(lp.v_cadence, dtype=np.float32)
            tensors[f"{prefix}.U_voice"] = np.ascontiguousarray(lp.U_voice, dtype=np.float32)
            tensors[f"{prefix}.mu_target"] = np.ascontiguousarray(lp.mu_target, dtype=np.float32)
            tensors[f"{prefix}.mu_rlhf"] = np.ascontiguousarray(lp.mu_rlhf, dtype=np.float32)
            lp_cfg[str(l_i)] = {
                "layer": int(lp.layer),
                "rms": float(lp.rms),
                "u_voice_rank": int(lp.u_voice_rank),
                "diagnostics": copy.deepcopy(lp.diagnostics),
            }

        cfg_payload: Dict[str, Any] = {
            "format": self.format_id,
            "book_name": self.book_name,
            "model_repo": self.model_repo,
            "d_model": int(self.d_model),
            "layers": [int(l) for l in self.layers],
            "rank": int(self.rank),
            "layer_params": lp_cfg,
            "metadata": copy.deepcopy(self.metadata),
        }
        _atomic_save_safetensors(
            tensors,
            st_path,
            metadata={"format": self.format_id, "book_name": self.book_name},
        )
        _atomic_write_json(cfg_path, cfg_payload)
        return st_path, cfg_path

    @classmethod
    def load_safetensors(cls, path: str) -> "EarlyVoiceProjectorBank":
        st_path, cfg_path = _resolve_companion_paths(path)
        if not os.path.isfile(st_path):
            raise FileNotFoundError(f"EarlyVoiceProjectorBank safetensors not found: '{st_path}'.")
        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(f"EarlyVoiceProjectorBank config JSON not found: '{cfg_path}'.")

        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if not isinstance(cfg, dict):
            raise ValueError(f"Config '{cfg_path}' must be a JSON object.")

        fmt = str(cfg.get("format", "")).strip()
        if fmt != EARLY_VOICE_PROJECTOR_FORMAT_ID:
            raise ValueError(
                f"Unsupported EarlyVoiceProjectorBank format '{fmt}' in '{cfg_path}'; "
                f"expected '{EARLY_VOICE_PROJECTOR_FORMAT_ID}'."
            )

        tensors, _ = _load_safetensors_numpy(st_path)
        layers = tuple(sorted(int(l) for l in cfg["layers"]))
        lp_raw = cfg.get("layer_params", {})
        layer_params: Dict[int, EarlyVoiceProjectorLayerParam] = {}
        for l_i in layers:
            prefix = f"L{l_i}"
            meta_l = lp_raw.get(str(l_i)) or lp_raw.get(l_i)
            if not isinstance(meta_l, Mapping):
                raise ValueError(f"Missing layer_params['{l_i}'] in '{cfg_path}'.")
            layer_params[l_i] = EarlyVoiceProjectorLayerParam(
                layer=int(meta_l.get("layer", l_i)),
                rms=float(meta_l["rms"]),
                v_anti_rlhf=tensors[f"{prefix}.v_anti_rlhf"],
                v_contrast=tensors[f"{prefix}.v_contrast"],
                v_cadence=tensors[f"{prefix}.v_cadence"],
                U_voice=tensors[f"{prefix}.U_voice"],
                mu_target=tensors[f"{prefix}.mu_target"],
                mu_rlhf=tensors[f"{prefix}.mu_rlhf"],
                diagnostics=copy.deepcopy(dict(meta_l.get("diagnostics") or {})),
            )

        return cls(
            book_name=str(cfg.get("book_name", "")),
            model_repo=str(cfg.get("model_repo", "")),
            d_model=int(cfg["d_model"]),
            layers=layers,
            rank=int(cfg.get("rank", 0)),
            layer_params=layer_params,
            format_id=fmt,
            metadata=copy.deepcopy(dict(cfg.get("metadata") or {})),
        )


# ---------------------------------------------------------------------------
# AntiWarmthShellBank
# ---------------------------------------------------------------------------


@dataclass
class AntiWarmthShellLayerParam:
    """Per-layer weights for `AntiWarmthShellBank` (`anti_warmth_shell_bank_v1`)."""

    layer: int
    V_shell: np.ndarray  # [r, D] float32
    margin: np.ndarray   # [r] float32
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.layer = int(self.layer)
        owner = f"AntiWarmthShellLayerParam(L{self.layer})"
        vs = np.ascontiguousarray(self.V_shell, dtype=np.float32)
        if vs.ndim == 1:
            vs = vs.reshape(1, -1)
        if vs.ndim != 2 or int(vs.shape[0]) <= 0 or int(vs.shape[1]) <= 0:
            raise ValueError(f"{owner}.V_shell must have shape (r > 0, D > 0), got {vs.shape}.")
        _check_finite_f32(vs, "V_shell", owner)
        self.V_shell = vs

        mg = np.ascontiguousarray(self.margin, dtype=np.float32).reshape(-1)
        if mg.shape != (int(vs.shape[0]),):
            raise ValueError(f"{owner}.margin shape {mg.shape} != ({vs.shape[0]},).")
        _check_finite_f32(mg, "margin", owner)
        self.margin = mg

    @property
    def d_model(self) -> int:
        return int(self.V_shell.shape[1])

    @property
    def rank(self) -> int:
        return int(self.V_shell.shape[0])


@dataclass
class AntiWarmthShellBank:
    """Framework-agnostic bank of anti-warmth / anti-sycophancy shell deadzone suppressors."""

    model_repo: str
    d_model: int
    layers: Tuple[int, ...]
    rank: int
    margin_quantile: float
    layer_params: Dict[int, AntiWarmthShellLayerParam]
    format_id: str = ANTI_WARMTH_SHELL_FORMAT_ID
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.format_id = str(self.format_id or ANTI_WARMTH_SHELL_FORMAT_ID).strip()
        if self.format_id != ANTI_WARMTH_SHELL_FORMAT_ID:
            raise ValueError(
                f"Unsupported AntiWarmthShellBank format '{self.format_id}'; "
                f"expected '{ANTI_WARMTH_SHELL_FORMAT_ID}'."
            )
        self.model_repo = str(self.model_repo or "").strip()
        self.d_model = int(self.d_model)
        if self.d_model <= 0:
            raise ValueError(f"AntiWarmthShellBank.d_model must be > 0, got {self.d_model}.")
        self.layers = tuple(sorted(int(l) for l in self.layers))
        self.rank = int(self.rank)
        self.margin_quantile = float(self.margin_quantile)
        norm_params: Dict[int, AntiWarmthShellLayerParam] = {}
        for k, v in self.layer_params.items():
            l_i = int(k)
            if v.d_model != self.d_model:
                raise ValueError(
                    f"AntiWarmthShellBank layer L{l_i} d_model={v.d_model} != {self.d_model}."
                )
            norm_params[l_i] = v
        self.layer_params = norm_params
        for l_i in self.layers:
            if l_i not in self.layer_params:
                raise ValueError(f"Missing layer_params entry for layer L{l_i}.")

    def save_safetensors(self, path: str) -> Tuple[str, str]:
        st_path, cfg_path = _resolve_companion_paths(path)
        parent = os.path.dirname(os.path.abspath(st_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        tensors: Dict[str, np.ndarray] = {}
        lp_cfg: Dict[str, Any] = {}
        for l_i in self.layers:
            lp = self.layer_params[l_i]
            prefix = f"L{l_i}"
            tensors[f"{prefix}.V_shell"] = np.ascontiguousarray(lp.V_shell, dtype=np.float32)
            tensors[f"{prefix}.margin"] = np.ascontiguousarray(lp.margin, dtype=np.float32)
            lp_cfg[str(l_i)] = {
                "layer": int(lp.layer),
                "rank": int(lp.rank),
                "diagnostics": copy.deepcopy(lp.diagnostics),
            }

        cfg_payload: Dict[str, Any] = {
            "format": self.format_id,
            "model_repo": self.model_repo,
            "d_model": int(self.d_model),
            "layers": [int(l) for l in self.layers],
            "rank": int(self.rank),
            "margin_quantile": float(self.margin_quantile),
            "layer_params": lp_cfg,
            "metadata": copy.deepcopy(self.metadata),
        }
        _atomic_save_safetensors(
            tensors,
            st_path,
            metadata={"format": self.format_id},
        )
        _atomic_write_json(cfg_path, cfg_payload)
        return st_path, cfg_path

    @classmethod
    def load_safetensors(cls, path: str) -> "AntiWarmthShellBank":
        st_path, cfg_path = _resolve_companion_paths(path)
        if not os.path.isfile(st_path):
            raise FileNotFoundError(f"AntiWarmthShellBank safetensors not found: '{st_path}'.")
        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(f"AntiWarmthShellBank config JSON not found: '{cfg_path}'.")

        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if not isinstance(cfg, dict):
            raise ValueError(f"Config '{cfg_path}' must be a JSON object.")

        fmt = str(cfg.get("format", "")).strip()
        if fmt != ANTI_WARMTH_SHELL_FORMAT_ID:
            raise ValueError(
                f"Unsupported AntiWarmthShellBank format '{fmt}' in '{cfg_path}'; "
                f"expected '{ANTI_WARMTH_SHELL_FORMAT_ID}'."
            )

        tensors, _ = _load_safetensors_numpy(st_path)
        layers = tuple(sorted(int(l) for l in cfg["layers"]))
        lp_raw = cfg.get("layer_params", {})
        layer_params: Dict[int, AntiWarmthShellLayerParam] = {}
        for l_i in layers:
            prefix = f"L{l_i}"
            meta_l = lp_raw.get(str(l_i)) or lp_raw.get(l_i)
            if not isinstance(meta_l, Mapping):
                raise ValueError(f"Missing layer_params['{l_i}'] in '{cfg_path}'.")
            layer_params[l_i] = AntiWarmthShellLayerParam(
                layer=int(meta_l.get("layer", l_i)),
                V_shell=tensors[f"{prefix}.V_shell"],
                margin=tensors[f"{prefix}.margin"],
                diagnostics=copy.deepcopy(dict(meta_l.get("diagnostics") or {})),
            )

        return cls(
            model_repo=str(cfg.get("model_repo", "")),
            d_model=int(cfg["d_model"]),
            layers=layers,
            rank=int(cfg.get("rank", 0)),
            margin_quantile=float(cfg.get("margin_quantile", 0.55)),
            layer_params=layer_params,
            format_id=fmt,
            metadata=copy.deepcopy(dict(cfg.get("metadata") or {})),
        )


# ---------------------------------------------------------------------------
# EarlyVoiceProjectorHook
# ---------------------------------------------------------------------------


class EarlyVoiceProjectorHook:
    """
    Multi-backend (`NumPy` / `MLX` / `PyTorch`) early-to-mid layer voice projector hook.

    Strictly preserves `[0, splice_end)` under `mask_mode="assistant_and_decode"` and executes
    O(1) zero-matmul short-circuit when `gate_g <= 0.0` or `coeff <= 0.0`.
    """

    def __init__(
        self,
        bank: EarlyVoiceProjectorBank,
        *,
        layers: Optional[Sequence[int]] = None,
        coeff: float = 1.0,
        anti_rlhf_coeff: float = 0.06,
        contrast_coeff: float = 0.08,
        cadence_coeff: float = 0.04,
        subspace_coeff: float = 0.04,
        lead_window_tokens: int = DEFAULT_LEAD_WINDOW_TOKENS,
        lead_boost: float = DEFAULT_LEAD_BOOST,
        steady_scale: float = DEFAULT_STEADY_SCALE,
        max_delta_ratio_lead: float = DEFAULT_MAX_DELTA_RATIO_LEAD,
        max_delta_ratio_steady: float = DEFAULT_MAX_DELTA_RATIO_STEADY,
        steady_decay_end_token: Optional[int] = None,
        mask_mode: str = DEFAULT_MASK_MODE,
        skip_prefix_positions: int = 2,
    ) -> None:
        self.bank = bank
        if layers is None:
            self.layers: Tuple[int, ...] = tuple(int(l) for l in bank.layers)
        else:
            req = tuple(sorted({int(l) for l in layers}))
            missing = [l for l in req if l not in bank.layer_params]
            if missing:
                raise ValueError(f"Requested layers {missing} not present in EarlyVoiceProjectorBank.")
            self.layers = req

        self.coeff = float(coeff)
        self.anti_rlhf_coeff = float(anti_rlhf_coeff)
        self.contrast_coeff = float(contrast_coeff)
        self.cadence_coeff = float(cadence_coeff)
        self.subspace_coeff = float(subspace_coeff)
        self.lead_window_tokens = int(lead_window_tokens)
        self.lead_boost = float(lead_boost)
        self.steady_scale = float(steady_scale)
        self.max_delta_ratio_lead = float(max_delta_ratio_lead)
        self.max_delta_ratio_steady = float(max_delta_ratio_steady)
        if steady_decay_end_token is not None:
            sde = int(steady_decay_end_token)
            if sde < self.lead_window_tokens:
                raise ValueError(
                    f"EarlyVoiceProjectorHook steady_decay_end_token ({sde}) must be >= "
                    f"lead_window_tokens ({self.lead_window_tokens})."
                )
            self.steady_decay_end_token: Optional[int] = sde
        else:
            self.steady_decay_end_token = None
        self.mask_mode = str(mask_mode or DEFAULT_MASK_MODE).strip().lower()
        if self.mask_mode not in LEGAL_EARLY_MASK_MODES:
            raise ValueError(
                f"Unsupported mask_mode '{mask_mode}'. Expected one of {LEGAL_EARLY_MASK_MODES}."
            )
        self.skip_prefix_positions = max(0, int(skip_prefix_positions))

        if self.steady_scale >= 0.8:
            warnings.warn(
                f"EarlyVoiceProjectorHook steady_scale={self.steady_scale} >= 0.8 risks decode "
                "repetition loops (upstream #059 graveyard caveat); recommended <= 0.45.",
                RuntimeWarning,
                stacklevel=2,
            )

        self._base_vec_np: Dict[int, np.ndarray] = {}
        for l_i in self.layers:
            lp = bank.layer_params[l_i]
            self._base_vec_np[l_i] = np.ascontiguousarray(
                (
                    self.anti_rlhf_coeff * lp.v_anti_rlhf
                    + self.contrast_coeff * lp.v_contrast
                    + self.cadence_coeff * lp.v_cadence
                )
                * float(lp.rms),
                dtype=np.float32,
            )

        self._torch_cache: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self._mlx_cache: Dict[int, Dict[str, Any]] = {}

        self._isolation: Optional[TurnProbeIsolationSpec] = None
        self._gate_g: float = 0.0
        self._coeff_scale: float = 1.0
        self._inferred_prefill_tokens: Dict[int, Optional[int]] = {l: None for l in self.layers}
        self._seen_tokens: Dict[int, int] = {l: 0 for l in self.layers}
        self._telemetry: Dict[str, Any] = self._fresh_telemetry()
        self._ratio_sum: float = 0.0

    def _fresh_telemetry(self) -> Dict[str, Any]:
        tel = default_early_voice_telemetry(enabled=True)
        tel["book_name"] = self.bank.book_name
        tel["layers"] = list(self.layers)
        tel["mask_mode"] = self.mask_mode
        tel["coeff"] = float(self.coeff)
        c_scale = float(getattr(self, "_coeff_scale", 1.0))
        tel["coeff_scale"] = c_scale
        tel["effective_coeff"] = float(self.coeff) * c_scale
        tel["steady_decay_end_token"] = self.steady_decay_end_token
        tel["gate_g"] = float(getattr(self, "_gate_g", 0.0))
        return tel

    def set_turn_coact_scale(self, scale: float) -> None:
        s = float(scale)
        if not (math.isfinite(s) and s >= 0.0):
            raise ValueError(f"EarlyVoiceProjectorHook coact scale must be finite and >= 0.0, got {scale!r}.")
        self._coeff_scale = s
        self._telemetry["coeff_scale"] = s
        self._telemetry["effective_coeff"] = float(self.coeff) * s

    def reset_turn(
        self,
        isolation: Optional[Union[TurnProbeIsolationSpec, Mapping[str, Any]]] = None,
        gate_g: float = 0.0,
        coeff_scale: float = 1.0,
    ) -> None:
        c_scale = float(coeff_scale)
        if not (math.isfinite(c_scale) and c_scale >= 0.0):
            raise ValueError(f"EarlyVoiceProjectorHook coeff_scale must be finite and >= 0.0, got {coeff_scale!r}.")
        self._isolation = _coerce_isolation(isolation)
        self._gate_g = float(gate_g)
        self._coeff_scale = c_scale
        self._inferred_prefill_tokens = {l: None for l in self.layers}
        self._seen_tokens = {l: 0 for l in self.layers}
        self._ratio_sum = 0.0
        self._telemetry = self._fresh_telemetry()

    def _get_torch_tensors(self, layer: int, device: Any) -> Dict[str, Any]:
        import torch

        key = (int(layer), str(device))
        cached = self._torch_cache.get(key)
        if cached is not None:
            return cached
        lp = self.bank.layer_params[int(layer)]
        item = {
            "base_vec": torch.from_numpy(self._base_vec_np[int(layer)]).to(device=device, dtype=torch.float32),
            "U_voice": torch.from_numpy(lp.U_voice).to(device=device, dtype=torch.float32),
            "U_voice_T": torch.from_numpy(np.ascontiguousarray(lp.U_voice.T)).to(device=device, dtype=torch.float32),
            "mu_target": torch.from_numpy(lp.mu_target).to(device=device, dtype=torch.float32),
        }
        self._torch_cache[key] = item
        return item

    def _get_mlx_tensors(self, layer: int) -> Dict[str, Any]:
        import mlx.core as mx

        key = int(layer)
        cached = self._mlx_cache.get(key)
        if cached is not None:
            return cached
        lp = self.bank.layer_params[key]
        item = {
            "base_vec": mx.array(self._base_vec_np[key], dtype=mx.float32),
            "U_voice": mx.array(lp.U_voice, dtype=mx.float32),
            "U_voice_T": mx.array(np.ascontiguousarray(lp.U_voice.T), dtype=mx.float32),
            "mu_target": mx.array(lp.mu_target, dtype=mx.float32),
        }
        self._mlx_cache[key] = item
        return item

    def _record_span_delta_max_np(
        self,
        start_pos: int,
        seq_len: int,
        d_nrm_np: np.ndarray,
    ) -> None:
        if self._isolation is None or d_nrm_np.size == 0:
            return
        d_pos = np.max(d_nrm_np, axis=0).reshape(-1)
        u_ov = _overlap_slice(start_pos, seq_len, self._isolation.user_probe_span)
        if u_ov is not None:
            u_max = float(np.max(d_pos[u_ov[0] : u_ov[1]]))
            if u_max > self._telemetry["user_span_delta_max"]:
                self._telemetry["user_span_delta_max"] = u_max
        s_ov = _overlap_slice(start_pos, seq_len, self._isolation.splice_span)
        if s_ov is not None:
            s_max = float(np.max(d_pos[s_ov[0] : s_ov[1]]))
            if s_max > self._telemetry["spliced_span_delta_max"]:
                self._telemetry["spliced_span_delta_max"] = s_max

    def apply_to_hidden(self, layer: int, h: Any) -> Any:
        l_i = int(layer)
        if l_i not in self.layers:
            return h

        is_2d = len(h.shape) == 2
        if not is_2d and len(h.shape) != 3:
            raise ValueError(f"EarlyVoiceProjectorHook expects 2D or 3D hidden state, got shape {tuple(h.shape)}.")

        seq_len = int(h.shape[-2])
        start_pos = int(self._seen_tokens.get(l_i, 0))
        self._seen_tokens[l_i] = start_pos + seq_len
        if self._isolation is None and start_pos == 0 and seq_len > 1:
            self._inferred_prefill_tokens[l_i] = seq_len

        eff_scale = float(self._gate_g) * float(self.coeff) * float(self._coeff_scale)
        if eff_scale <= 0.0 or seq_len == 0:
            self._telemetry["short_circuit_calls"] += 1
            return h

        steer_mask_np = _build_position_steering_mask(
            start_pos,
            seq_len,
            mask_mode=self.mask_mode,
            isolation=self._isolation,
            skip_prefix_positions=self.skip_prefix_positions,
        )
        if not np.any(steer_mask_np):
            self._telemetry["short_circuit_calls"] += 1
            return h

        lead_mask_np, sched_w_np, cap_w_np = _build_schedule_and_cap_np(
            start_pos,
            seq_len,
            isolation=self._isolation,
            lead_window_tokens=self.lead_window_tokens,
            lead_boost=self.lead_boost,
            steady_scale=self.steady_scale,
            max_delta_ratio_lead=self.max_delta_ratio_lead,
            max_delta_ratio_steady=self.max_delta_ratio_steady,
            steady_decay_end_token=self.steady_decay_end_token,
            inferred_prefill_tokens=self._inferred_prefill_tokens.get(l_i),
        )
        if np.all(sched_w_np[steer_mask_np] <= 0.0):
            self._telemetry["short_circuit_calls"] += 1
            return h
        steer_f_np = steer_mask_np.astype(np.float32)
        n_active_pos = int(np.count_nonzero(steer_mask_np))
        n_lead_pos = int(np.count_nonzero(steer_mask_np & lead_mask_np))

        if _is_mlx_array(h):
            import mlx.core as mx

            orig_dtype = h.dtype
            h3 = h[None, :, :] if is_2d else h
            h_f32 = h3.astype(mx.float32)
            t_dict = self._get_mlx_tensors(l_i)
            delta = t_dict["base_vec"]
            if self.subspace_coeff != 0.0 and int(t_dict["U_voice"].shape[0]) > 0:
                proj = ((t_dict["mu_target"] - h_f32) @ t_dict["U_voice_T"]) @ t_dict["U_voice"]
                delta = delta + float(self.subspace_coeff) * proj
            s_m = mx.array(steer_f_np[None, :, None], dtype=mx.float32)
            s_b = mx.array(steer_mask_np[None, :, None])
            sw = mx.array(sched_w_np[None, :, None], dtype=mx.float32)
            cw = mx.array(cap_w_np[None, :, None], dtype=mx.float32)

            delta = delta * s_m * sw * eff_scale
            h_nrm = mx.sqrt(mx.maximum(mx.sum(h_f32 * h_f32, axis=-1, keepdims=True), 0.0)) + 1e-6
            d_nrm = mx.sqrt(mx.maximum(mx.sum(delta * delta, axis=-1, keepdims=True), 0.0))
            max_d = cw * h_nrm
            safe_dn = mx.maximum(d_nrm, 1e-12)
            scale = mx.where(d_nrm > max_d, max_d / safe_dn, 1.0)
            delta_capped = delta * scale
            out3 = mx.where(s_b, (h_f32 + delta_capped).astype(orig_dtype), h3)

            d_cap_nrm = mx.sqrt(mx.maximum(mx.sum(delta_capped * delta_capped, axis=-1, keepdims=True), 0.0))
            ratio_arr = d_cap_nrm / h_nrm
            mx.eval(d_cap_nrm, ratio_arr)
            d_nrm_np = np.array(d_cap_nrm, dtype=np.float32)[..., 0]
            ratio_np = np.array(ratio_arr, dtype=np.float32)[..., 0]
            out = out3[0] if is_2d else out3
        elif _is_torch_tensor(h):
            import torch

            orig_dtype = h.dtype
            h3 = h.unsqueeze(0) if is_2d else h
            h_f32 = h3.to(dtype=torch.float32)
            t_dict = self._get_torch_tensors(l_i, h.device)
            delta = t_dict["base_vec"]
            if self.subspace_coeff != 0.0 and int(t_dict["U_voice"].shape[0]) > 0:
                proj = ((t_dict["mu_target"] - h_f32) @ t_dict["U_voice_T"]) @ t_dict["U_voice"]
                delta = delta + float(self.subspace_coeff) * proj
            s_m = torch.from_numpy(steer_f_np[None, :, None]).to(device=h.device, dtype=torch.float32)
            s_b = torch.from_numpy(steer_mask_np[None, :, None]).to(device=h.device, dtype=torch.bool)
            sw = torch.from_numpy(sched_w_np[None, :, None]).to(device=h.device, dtype=torch.float32)
            cw = torch.from_numpy(cap_w_np[None, :, None]).to(device=h.device, dtype=torch.float32)

            delta = delta * s_m * sw * eff_scale
            h_nrm = torch.sqrt(torch.clamp(torch.sum(h_f32 * h_f32, dim=-1, keepdim=True), min=0.0)) + 1e-6
            d_nrm = torch.sqrt(torch.clamp(torch.sum(delta * delta, dim=-1, keepdim=True), min=0.0))
            max_d = cw * h_nrm
            safe_dn = torch.clamp(d_nrm, min=1e-12)
            scale = torch.where(d_nrm > max_d, max_d / safe_dn, torch.ones_like(d_nrm))
            delta_capped = delta * scale
            out3 = torch.where(s_b, (h_f32 + delta_capped).to(dtype=orig_dtype), h3)

            d_cap_nrm = torch.sqrt(torch.clamp(torch.sum(delta_capped * delta_capped, dim=-1, keepdim=True), min=0.0))
            ratio_t = d_cap_nrm / h_nrm
            d_nrm_np = d_cap_nrm.detach().to(device="cpu", dtype=torch.float32).numpy()[..., 0]
            ratio_np = ratio_t.detach().to(device="cpu", dtype=torch.float32).numpy()[..., 0]
            out = out3.squeeze(0) if is_2d else out3
        else:
            h_np = np.asarray(h)
            orig_dtype = h_np.dtype
            h3 = h_np[None, :, :] if is_2d else h_np
            h_f32 = h3.astype(np.float32, copy=False)
            lp = self.bank.layer_params[l_i]
            delta = self._base_vec_np[l_i]
            if self.subspace_coeff != 0.0 and lp.U_voice.shape[0] > 0:
                proj = ((lp.mu_target - h_f32) @ lp.U_voice.T) @ lp.U_voice
                delta = delta + float(self.subspace_coeff) * proj
            s_m = steer_f_np[None, :, None]
            s_b = steer_mask_np[None, :, None]
            sw = sched_w_np[None, :, None]
            cw = cap_w_np[None, :, None]

            delta = delta * s_m * sw * eff_scale
            h_nrm = np.sqrt(np.maximum(np.sum(h_f32 * h_f32, axis=-1, keepdims=True), 0.0)) + 1e-6
            d_nrm = np.sqrt(np.maximum(np.sum(delta * delta, axis=-1, keepdims=True), 0.0))
            max_d = cw * h_nrm
            safe_dn = np.maximum(d_nrm, 1e-12)
            scale = np.where(d_nrm > max_d, max_d / safe_dn, 1.0).astype(np.float32)
            delta_capped = delta * scale
            out3 = np.where(s_b, (h_f32 + delta_capped).astype(orig_dtype), h3)

            d_nrm_np = np.sqrt(np.maximum(np.sum(delta_capped * delta_capped, axis=-1, keepdims=True), 0.0))[..., 0]
            ratio_np = (d_nrm_np / h_nrm[..., 0]).astype(np.float32)
            out = out3[0] if is_2d else out3

        bsz = int(d_nrm_np.shape[0])
        active_vals = ratio_np[:, steer_mask_np]
        if active_vals.size > 0:
            self._telemetry["active_tokens"] += bsz * n_active_pos
            self._telemetry["lead_tokens_steered"] += bsz * n_lead_pos
            self._ratio_sum += float(np.sum(active_vals))
            cur_max = float(np.max(active_vals))
            if cur_max > self._telemetry["max_delta_ratio_seen"]:
                self._telemetry["max_delta_ratio_seen"] = cur_max
            self._telemetry["mean_delta_ratio_seen"] = (
                self._ratio_sum / float(self._telemetry["active_tokens"])
            )
        self._record_span_delta_max_np(start_pos, seq_len, d_nrm_np)
        return out

    def apply_layer(self, layer: int, h: Any) -> Any:
        return self.apply_to_hidden(layer, h)

    def summarize_turn_audit(self) -> Dict[str, Any]:
        return copy.deepcopy(self._telemetry)


# ---------------------------------------------------------------------------
# AntiWarmthShellHook
# ---------------------------------------------------------------------------


class AntiWarmthShellHook:
    """
    Multi-backend (`NumPy` / `MLX` / `PyTorch`) anti-warmth / anti-sycophancy shell hook.

    Applies one-sided deadzone suppression along `V_shell` rows strictly on masked
    positions (`mask_mode="assistant_and_decode"` by default).
    """

    def __init__(
        self,
        bank: AntiWarmthShellBank,
        *,
        layers: Optional[Sequence[int]] = None,
        gamma: float = DEFAULT_ANTI_WARMTH_GAMMA,
        lead_window_tokens: int = DEFAULT_LEAD_WINDOW_TOKENS,
        lead_boost: float = DEFAULT_LEAD_BOOST,
        steady_scale: float = DEFAULT_STEADY_SCALE,
        max_delta_ratio_lead: float = DEFAULT_MAX_DELTA_RATIO_LEAD,
        max_delta_ratio_steady: float = DEFAULT_MAX_DELTA_RATIO_STEADY,
        steady_decay_end_token: Optional[int] = None,
        mask_mode: str = DEFAULT_MASK_MODE,
        skip_prefix_positions: int = 2,
    ) -> None:
        self.bank = bank
        if layers is None:
            self.layers: Tuple[int, ...] = tuple(int(l) for l in bank.layers)
        else:
            req = tuple(sorted({int(l) for l in layers}))
            missing = [l for l in req if l not in bank.layer_params]
            if missing:
                raise ValueError(f"Requested layers {missing} not present in AntiWarmthShellBank.")
            self.layers = req

        self.gamma = float(gamma)
        self.lead_window_tokens = int(lead_window_tokens)
        self.lead_boost = float(lead_boost)
        self.steady_scale = float(steady_scale)
        self.max_delta_ratio_lead = float(max_delta_ratio_lead)
        self.max_delta_ratio_steady = float(max_delta_ratio_steady)
        if steady_decay_end_token is not None:
            sde = int(steady_decay_end_token)
            if sde < self.lead_window_tokens:
                raise ValueError(
                    f"AntiWarmthShellHook steady_decay_end_token ({sde}) must be >= "
                    f"lead_window_tokens ({self.lead_window_tokens})."
                )
            self.steady_decay_end_token: Optional[int] = sde
        else:
            self.steady_decay_end_token = None
        self.mask_mode = str(mask_mode or DEFAULT_MASK_MODE).strip().lower()
        if self.mask_mode not in LEGAL_EARLY_MASK_MODES:
            raise ValueError(
                f"Unsupported mask_mode '{mask_mode}'. Expected one of {LEGAL_EARLY_MASK_MODES}."
            )
        self.skip_prefix_positions = max(0, int(skip_prefix_positions))

        if self.steady_scale >= 0.8:
            warnings.warn(
                f"AntiWarmthShellHook steady_scale={self.steady_scale} >= 0.8 risks decode "
                "repetition loops (upstream #059 graveyard caveat); recommended <= 0.45.",
                RuntimeWarning,
                stacklevel=2,
            )

        self._torch_cache: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self._mlx_cache: Dict[int, Dict[str, Any]] = {}

        self._isolation: Optional[TurnProbeIsolationSpec] = None
        self._gate_g: float = 0.0
        self._gamma_scale: float = 1.0
        self._inferred_prefill_tokens: Dict[int, Optional[int]] = {l: None for l in self.layers}
        self._seen_tokens: Dict[int, int] = {l: 0 for l in self.layers}
        self._telemetry: Dict[str, Any] = self._fresh_telemetry()
        self._ratio_sum: float = 0.0

    def _fresh_telemetry(self) -> Dict[str, Any]:
        tel = default_anti_warmth_telemetry(enabled=True)
        tel["layers"] = list(self.layers)
        tel["mask_mode"] = self.mask_mode
        tel["gamma"] = float(self.gamma)
        g_scale = float(getattr(self, "_gamma_scale", 1.0))
        tel["gamma_scale"] = g_scale
        tel["effective_gamma"] = float(self.gamma) * g_scale
        tel["steady_decay_end_token"] = self.steady_decay_end_token
        tel["gate_g"] = float(getattr(self, "_gate_g", 0.0))
        return tel

    def set_turn_coact_scale(self, scale: float) -> None:
        s = float(scale)
        if not (math.isfinite(s) and s >= 0.0):
            raise ValueError(f"AntiWarmthShellHook coact scale must be finite and >= 0.0, got {scale!r}.")
        self._gamma_scale = s
        self._telemetry["gamma_scale"] = s
        self._telemetry["effective_gamma"] = float(self.gamma) * s

    def reset_turn(
        self,
        isolation: Optional[Union[TurnProbeIsolationSpec, Mapping[str, Any]]] = None,
        gate_g: float = 0.0,
        gamma_scale: float = 1.0,
    ) -> None:
        g_scale = float(gamma_scale)
        if not (math.isfinite(g_scale) and g_scale >= 0.0):
            raise ValueError(f"AntiWarmthShellHook gamma_scale must be finite and >= 0.0, got {gamma_scale!r}.")
        self._isolation = _coerce_isolation(isolation)
        self._gate_g = float(gate_g)
        self._gamma_scale = g_scale
        self._inferred_prefill_tokens = {l: None for l in self.layers}
        self._seen_tokens = {l: 0 for l in self.layers}
        self._ratio_sum = 0.0
        self._telemetry = self._fresh_telemetry()

    def _get_torch_tensors(self, layer: int, device: Any) -> Dict[str, Any]:
        import torch

        key = (int(layer), str(device))
        cached = self._torch_cache.get(key)
        if cached is not None:
            return cached
        lp = self.bank.layer_params[int(layer)]
        item = {
            "V_shell": torch.from_numpy(lp.V_shell).to(device=device, dtype=torch.float32),
            "V_shell_T": torch.from_numpy(np.ascontiguousarray(lp.V_shell.T)).to(device=device, dtype=torch.float32),
            "margin": torch.from_numpy(lp.margin).to(device=device, dtype=torch.float32),
        }
        self._torch_cache[key] = item
        return item

    def _get_mlx_tensors(self, layer: int) -> Dict[str, Any]:
        import mlx.core as mx

        key = int(layer)
        cached = self._mlx_cache.get(key)
        if cached is not None:
            return cached
        lp = self.bank.layer_params[key]
        item = {
            "V_shell": mx.array(lp.V_shell, dtype=mx.float32),
            "V_shell_T": mx.array(np.ascontiguousarray(lp.V_shell.T), dtype=mx.float32),
            "margin": mx.array(lp.margin, dtype=mx.float32),
        }
        self._mlx_cache[key] = item
        return item

    def _record_span_delta_max_np(
        self,
        start_pos: int,
        seq_len: int,
        d_nrm_np: np.ndarray,
    ) -> None:
        if self._isolation is None or d_nrm_np.size == 0:
            return
        d_pos = np.max(d_nrm_np, axis=0).reshape(-1)
        u_ov = _overlap_slice(start_pos, seq_len, self._isolation.user_probe_span)
        if u_ov is not None:
            u_max = float(np.max(d_pos[u_ov[0] : u_ov[1]]))
            if u_max > self._telemetry["user_span_delta_max"]:
                self._telemetry["user_span_delta_max"] = u_max
        s_ov = _overlap_slice(start_pos, seq_len, self._isolation.splice_span)
        if s_ov is not None:
            s_max = float(np.max(d_pos[s_ov[0] : s_ov[1]]))
            if s_max > self._telemetry["spliced_span_delta_max"]:
                self._telemetry["spliced_span_delta_max"] = s_max

    def apply_to_hidden(self, layer: int, h: Any) -> Any:
        l_i = int(layer)
        if l_i not in self.layers:
            return h

        is_2d = len(h.shape) == 2
        if not is_2d and len(h.shape) != 3:
            raise ValueError(f"AntiWarmthShellHook expects 2D or 3D hidden state, got shape {tuple(h.shape)}.")

        seq_len = int(h.shape[-2])
        start_pos = int(self._seen_tokens.get(l_i, 0))
        self._seen_tokens[l_i] = start_pos + seq_len
        if self._isolation is None and start_pos == 0 and seq_len > 1:
            self._inferred_prefill_tokens[l_i] = seq_len

        eff_scale = float(self._gate_g) * float(self.gamma) * float(self._gamma_scale)
        if eff_scale <= 0.0 or seq_len == 0:
            self._telemetry["short_circuit_calls"] += 1
            return h

        steer_mask_np = _build_position_steering_mask(
            start_pos,
            seq_len,
            mask_mode=self.mask_mode,
            isolation=self._isolation,
            skip_prefix_positions=self.skip_prefix_positions,
        )
        if not np.any(steer_mask_np):
            self._telemetry["short_circuit_calls"] += 1
            return h

        lead_mask_np, sched_w_np, cap_w_np = _build_schedule_and_cap_np(
            start_pos,
            seq_len,
            isolation=self._isolation,
            lead_window_tokens=self.lead_window_tokens,
            lead_boost=self.lead_boost,
            steady_scale=self.steady_scale,
            max_delta_ratio_lead=self.max_delta_ratio_lead,
            max_delta_ratio_steady=self.max_delta_ratio_steady,
            steady_decay_end_token=self.steady_decay_end_token,
            inferred_prefill_tokens=self._inferred_prefill_tokens.get(l_i),
        )
        if np.all(sched_w_np[steer_mask_np] <= 0.0):
            self._telemetry["short_circuit_calls"] += 1
            return h
        steer_f_np = steer_mask_np.astype(np.float32)

        if _is_mlx_array(h):
            import mlx.core as mx

            orig_dtype = h.dtype
            h3 = h[None, :, :] if is_2d else h
            h_f32 = h3.astype(mx.float32)
            t_dict = self._get_mlx_tensors(l_i)
            s_m = mx.array(steer_f_np[None, :, None], dtype=mx.float32)
            excess = mx.maximum(h_f32 @ t_dict["V_shell_T"] - t_dict["margin"], 0.0) * s_m
            max_ex_arr = mx.max(excess)
            mx.eval(max_ex_arr)
            max_ex = float(max_ex_arr.item())
            if max_ex <= 0.0:
                self._telemetry["deadzone_zero_calls"] += 1
                return h

            sw = mx.array(sched_w_np[None, :, None], dtype=mx.float32)
            cw = mx.array(cap_w_np[None, :, None], dtype=mx.float32)
            delta = -(excess @ t_dict["V_shell"]) * sw * eff_scale
            h_nrm = mx.sqrt(mx.maximum(mx.sum(h_f32 * h_f32, axis=-1, keepdims=True), 0.0)) + 1e-6
            d_nrm = mx.sqrt(mx.maximum(mx.sum(delta * delta, axis=-1, keepdims=True), 0.0))
            max_d = cw * h_nrm
            safe_dn = mx.maximum(d_nrm, 1e-12)
            scale = mx.where(d_nrm > max_d, max_d / safe_dn, 1.0)
            delta_capped = delta * scale
            pos_active = mx.max(excess, axis=-1, keepdims=True) > 0.0
            out3 = mx.where(pos_active, (h_f32 + delta_capped).astype(orig_dtype), h3)

            d_cap_nrm = mx.sqrt(mx.maximum(mx.sum(delta_capped * delta_capped, axis=-1, keepdims=True), 0.0))
            ratio_arr = d_cap_nrm / h_nrm
            mx.eval(pos_active, d_cap_nrm, ratio_arr)
            active_mask_np = np.array(pos_active)[..., 0].astype(bool)
            d_nrm_np = np.array(d_cap_nrm, dtype=np.float32)[..., 0]
            ratio_np = np.array(ratio_arr, dtype=np.float32)[..., 0]
            out = out3[0] if is_2d else out3
        elif _is_torch_tensor(h):
            import torch

            orig_dtype = h.dtype
            h3 = h.unsqueeze(0) if is_2d else h
            h_f32 = h3.to(dtype=torch.float32)
            t_dict = self._get_torch_tensors(l_i, h.device)
            s_m = torch.from_numpy(steer_f_np[None, :, None]).to(device=h.device, dtype=torch.float32)
            excess = torch.clamp(h_f32 @ t_dict["V_shell_T"] - t_dict["margin"], min=0.0) * s_m
            max_ex = float(excess.max().item())
            if max_ex <= 0.0:
                self._telemetry["deadzone_zero_calls"] += 1
                return h

            sw = torch.from_numpy(sched_w_np[None, :, None]).to(device=h.device, dtype=torch.float32)
            cw = torch.from_numpy(cap_w_np[None, :, None]).to(device=h.device, dtype=torch.float32)
            delta = -(excess @ t_dict["V_shell"]) * sw * eff_scale
            h_nrm = torch.sqrt(torch.clamp(torch.sum(h_f32 * h_f32, dim=-1, keepdim=True), min=0.0)) + 1e-6
            d_nrm = torch.sqrt(torch.clamp(torch.sum(delta * delta, dim=-1, keepdim=True), min=0.0))
            max_d = cw * h_nrm
            safe_dn = torch.clamp(d_nrm, min=1e-12)
            scale = torch.where(d_nrm > max_d, max_d / safe_dn, torch.ones_like(d_nrm))
            delta_capped = delta * scale
            pos_active = excess.amax(dim=-1, keepdim=True) > 0.0
            out3 = torch.where(pos_active, (h_f32 + delta_capped).to(dtype=orig_dtype), h3)

            d_cap_nrm = torch.sqrt(torch.clamp(torch.sum(delta_capped * delta_capped, dim=-1, keepdim=True), min=0.0))
            ratio_t = d_cap_nrm / h_nrm
            active_mask_np = pos_active.detach().to(device="cpu").numpy()[..., 0].astype(bool)
            d_nrm_np = d_cap_nrm.detach().to(device="cpu", dtype=torch.float32).numpy()[..., 0]
            ratio_np = ratio_t.detach().to(device="cpu", dtype=torch.float32).numpy()[..., 0]
            out = out3.squeeze(0) if is_2d else out3
        else:
            h_np = np.asarray(h)
            orig_dtype = h_np.dtype
            h3 = h_np[None, :, :] if is_2d else h_np
            h_f32 = h3.astype(np.float32, copy=False)
            lp = self.bank.layer_params[l_i]
            s_m = steer_f_np[None, :, None]
            excess = np.maximum(h_f32 @ lp.V_shell.T - lp.margin, 0.0) * s_m
            max_ex = float(np.max(excess))
            if max_ex <= 0.0:
                self._telemetry["deadzone_zero_calls"] += 1
                return h

            sw = sched_w_np[None, :, None]
            cw = cap_w_np[None, :, None]
            delta = -(excess @ lp.V_shell) * sw * eff_scale
            h_nrm = np.sqrt(np.maximum(np.sum(h_f32 * h_f32, axis=-1, keepdims=True), 0.0)) + 1e-6
            d_nrm = np.sqrt(np.maximum(np.sum(delta * delta, axis=-1, keepdims=True), 0.0))
            max_d = cw * h_nrm
            safe_dn = np.maximum(d_nrm, 1e-12)
            scale = np.where(d_nrm > max_d, max_d / safe_dn, 1.0).astype(np.float32)
            delta_capped = delta * scale
            pos_active = np.max(excess, axis=-1, keepdims=True) > 0.0
            out3 = np.where(pos_active, (h_f32 + delta_capped).astype(orig_dtype), h3)

            active_mask_np = pos_active[..., 0].astype(bool)
            d_nrm_np = np.sqrt(np.maximum(np.sum(delta_capped * delta_capped, axis=-1, keepdims=True), 0.0))[..., 0]
            ratio_np = (d_nrm_np / h_nrm[..., 0]).astype(np.float32)
            out = out3[0] if is_2d else out3

        if max_ex > self._telemetry["max_excess_seen"]:
            self._telemetry["max_excess_seen"] = max_ex
        active_vals = ratio_np[active_mask_np]
        if active_vals.size > 0:
            self._telemetry["active_tokens"] += int(active_vals.size)
            self._ratio_sum += float(np.sum(active_vals))
            cur_max = float(np.max(active_vals))
            if cur_max > self._telemetry["max_delta_ratio_seen"]:
                self._telemetry["max_delta_ratio_seen"] = cur_max
            self._telemetry["mean_delta_ratio_seen"] = (
                self._ratio_sum / float(self._telemetry["active_tokens"])
            )
        self._record_span_delta_max_np(start_pos, seq_len, d_nrm_np)
        return out

    def apply_layer(self, layer: int, h: Any) -> Any:
        return self.apply_to_hidden(layer, h)

    def summarize_turn_audit(self) -> Dict[str, Any]:
        return copy.deepcopy(self._telemetry)


__all__ = [
    "ANTI_WARMTH_SHELL_FORMAT_ID",
    "DEFAULT_ANTI_WARMTH_GAMMA",
    "DEFAULT_LEAD_BOOST",
    "DEFAULT_LEAD_WINDOW_TOKENS",
    "DEFAULT_MASK_MODE",
    "DEFAULT_MAX_DELTA_RATIO_LEAD",
    "DEFAULT_MAX_DELTA_RATIO_STEADY",
    "DEFAULT_STEADY_SCALE",
    "EARLY_VOICE_PROJECTOR_FORMAT_ID",
    "LEGAL_EARLY_MASK_MODES",
    "AntiWarmthShellBank",
    "AntiWarmthShellHook",
    "AntiWarmthShellLayerParam",
    "EarlyVoiceProjectorBank",
    "EarlyVoiceProjectorHook",
    "EarlyVoiceProjectorLayerParam",
    "default_anti_warmth_telemetry",
    "default_early_voice_telemetry",
]
