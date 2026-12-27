"""
Zero-Summary Whole-Book `BookActivator` Slot 2 Runtime Engine
(`pipeline/runtime/book_activator.py`).

Implements the Cartridge v2.7 canonical Slot 2 `BookActivator` bank & dual-backend
(`NumPy` / `PyTorch` / `MLX`) runtime hook with 100% lossless compatibility with both:
  - Canonical format: `cartridge_v2_7_book_activator_slot2_v1`
  - Upstream `invoker` format: `book_activator_stage2_steer_bank_v1`

Core `#055` laws enforced:
  1. **Deep Commitment Stack**: defaults to `L18/20/22` with conservative Inverted-U
     alphas `{18: 0.14, 20: 0.16, 22: 0.16}` and `max_delta_ratio=0.14`.
  2. **Dual-Center Zeroing**: Chat mode (`isolation is not None` and
     `chat_gate_mode == "user_span_causal_mean_latch"`) uses `(mu_chat_obj, tau_chat, sat_chat)`;
     Raw mode (`isolation is None`, e.g., `WMT21`) uses `(mu_raw_obj, tau_raw, sat_raw)`.
  3. **Chat User-Span Causal Mean Latch + Post-User-Span Steering Mask**:
     accumulates `p_sum, p_cnt` strictly over non-spike eligible user-turn tokens
     `u0 <= gpos < u1` (`||h||_2 <= outlier_multiplier * rms`), latches at `u1`,
     restricts steering strictly to `positions >= max(u1, s1)` (when `s1 > s0`, else `u1`),
     guarantees exact `0.0` delta on `[0, max(u1, s1))` (sinks, user prompt, `<|im_end|>`,
     `splice_span`), and executes `O(1)` zero-matmul dormant short-circuit during decode
     whenever latched gate `<= 0.0` (0% decode EMA drift).
  4. **Hard Redlines**: zero `softplus_floor > 0`, `apply_b_dec_to_input == False`,
     `steer_prefill_mask_mode == "exclude_spliced"`, `skip_prefix_positions >= 1`.
  5. **Duck-Typed `Slot2CognitionBank` / `Slot2CognitionHook` Protocol**: drop-in compatible
     with Cartridge Slot 2 / Slot 3 / Gearbox multi-slot orchestration.
"""

from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file as save_safetensors_numpy

from pipeline.runtime.gearbox import TurnProbeIsolationSpec
from pipeline.runtime.slot2_cognition import (
    LEGAL_CHAT_GATE_MODES,
    _align_token_ids_with_isolation,
    _coerce_isolation,
    _is_mlx_array,
    _is_torch_tensor,
    _mlx_available,
    _validate_no_softplus_or_bdec_config,
    orthonormalize_columns,
    project_out_orthonormal,
    unit_vector_f64,
)

# ---------------------------------------------------------------------------
# Constants & Canonical Defaults
# ---------------------------------------------------------------------------

CARTRIDGE_BOOK_ACTIVATOR_FORMAT_ID: str = "cartridge_v2_7_book_activator_slot2_v1"
UPSTREAM_BOOK_ACTIVATOR_FORMAT_ID: str = "book_activator_stage2_steer_bank_v1"
SUPPORTED_BOOK_ACTIVATOR_FORMAT_IDS: frozenset[str] = frozenset(
    {CARTRIDGE_BOOK_ACTIVATOR_FORMAT_ID, UPSTREAM_BOOK_ACTIVATOR_FORMAT_ID}
)

DEFAULT_BOOK_ACTIVATOR_LAYERS: Tuple[int, ...] = (18, 20, 22)
DEFAULT_BOOK_ACTIVATOR_ALPHAS: Dict[int, float] = {18: 0.14, 20: 0.16, 22: 0.16}
DEFAULT_BOOK_ACTIVATOR_MAX_DELTA_RATIO: float = 0.14
DEFAULT_OUTLIER_MULTIPLIER: float = 5.0

LEGAL_BOOK_ACTIVATOR_SCORE_MODES: Tuple[str, ...] = ("subspace_energy", "subspace_purity")
LEGAL_BOOK_ACTIVATOR_FILTER_MODES: Tuple[str, ...] = (
    "s1_all_pruned",
    "s2a_auto_cog_filtered",
    "s2b_atlas_mask",
)
LEGAL_STEER_PREFILL_MASK_MODES: Tuple[str, ...] = ("exclude_spliced",)

FORBIDDEN_DEADZONE_TAGS: frozenset[str] = frozenset(
    {
        "modern_literary",
        "translated_literary",
        "modern_lit_bg",
        "tier_a_modern_lit",
        "literary_bg",
        "book_primary",
        "book_secondary",
    }
)


# ---------------------------------------------------------------------------
# Pure Helpers
# ---------------------------------------------------------------------------


def _check_finite_f32(arr: np.ndarray, name: str, owner: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{owner}.{name} contains non-finite values (NaN/Inf).")


def compute_dual_center_gate_score_np(
    x_c: np.ndarray,
    W_ccs: np.ndarray,
    U_gate_basis: np.ndarray,
    mu_center: np.ndarray,
    *,
    score_mode: str = "subspace_energy",
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute Dual-Center active-subspace energy or purity score in `float64`."""
    mode = str(score_mode or "subspace_energy").strip().lower()
    if mode not in LEGAL_BOOK_ACTIVATOR_SCORE_MODES:
        raise ValueError(
            f"Unsupported score_mode '{score_mode}'. Expected one of {LEGAL_BOOK_ACTIVATOR_SCORE_MODES}."
        )
    xc64 = np.asarray(x_c, dtype=np.float64)
    w64 = np.asarray(W_ccs, dtype=np.float64)
    ug64 = np.asarray(U_gate_basis, dtype=np.float64)
    mc64 = np.asarray(mu_center, dtype=np.float64).reshape(-1)
    if ug64.ndim == 1:
        ug64 = ug64[:, None]
    if ug64.size == 0 or ug64.shape[1] == 0:
        return np.zeros(xc64.shape[:-1], dtype=np.float64)
    z = xc64 @ w64
    dz = z - mc64
    energy = np.linalg.norm(dz @ ug64, axis=-1)
    if mode == "subspace_energy":
        return energy
    mu_ambient = mc64 @ w64.T
    denom = np.linalg.norm(xc64 - mu_ambient, axis=-1) + float(eps)
    return energy / denom


def _validate_book_activator_redlines(cfg: Mapping[str, Any], *, owner: str = "BookActivatorSlot2Bank") -> None:
    _validate_no_softplus_or_bdec_config(cfg, owner=owner)
    mask_mode = str(cfg.get("steer_prefill_mask_mode", "exclude_spliced")).strip()
    if mask_mode not in LEGAL_STEER_PREFILL_MASK_MODES:
        raise ValueError(
            f"{owner} requires steer_prefill_mask_mode='exclude_spliced' (got '{mask_mode}')."
        )
    skip_pos = int(cfg.get("skip_prefix_positions", 1))
    if skip_pos < 1:
        raise ValueError(
            f"{owner} requires skip_prefix_positions >= 1 for Attention Sink exclusion (got {skip_pos})."
        )


# ---------------------------------------------------------------------------
# Dataclasses & Lossless Dual-Format Serialization
# ---------------------------------------------------------------------------


@dataclass
class BookActivatorLayerParam:
    """Native per-layer geometry & dual-center subspace gate parameters (`#055`)."""

    layer: int
    rms: float
    mu_bg: np.ndarray              # [D] float32
    V_lit: np.ndarray              # [D, r_lit] float32 (orthonormal)
    W_ccs: np.ndarray              # [D, d_c] float32 (orthonormal, orthogonal to V_lit)
    A_units: np.ndarray            # [d_c, K_sel] float32 (unit-norm columns)
    U_steer: np.ndarray            # [K_sel, D] float32 (unit-norm rows, orthogonal to V_lit)
    U_gate_basis: np.ndarray       # [d_c, r_gate] float32 (orthonormal active-unit subspace)
    mu_chat_obj: np.ndarray        # [d_c] float32
    mu_raw_obj: np.ndarray         # [d_c] float32
    tau_chat: float
    sat_chat: float
    tau_raw: float
    sat_raw: float
    selected_unit_ids: Tuple[int, ...] = ()
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.layer = int(self.layer)
        self.rms = float(self.rms)
        if not (math.isfinite(self.rms) and self.rms > 0.0):
            raise ValueError(f"BookActivatorLayerParam(L{self.layer}).rms must be finite and > 0, got {self.rms}.")
        owner = f"BookActivatorLayerParam(L{self.layer})"

        self.mu_bg = np.ascontiguousarray(self.mu_bg, dtype=np.float32).reshape(-1)
        d = int(self.mu_bg.shape[0])
        if d <= 0:
            raise ValueError(f"{owner}.mu_bg must be non-empty.")
        _check_finite_f32(self.mu_bg, "mu_bg", owner)

        vlit = np.ascontiguousarray(self.V_lit, dtype=np.float32)
        if vlit.size == 0:
            vlit = np.zeros((d, 0), dtype=np.float32)
        elif vlit.ndim == 1:
            vlit = vlit.reshape(d, 1)
        if vlit.ndim != 2 or int(vlit.shape[0]) != d:
            raise ValueError(f"{owner}.V_lit shape {vlit.shape} incompatible with d_model={d}.")
        _check_finite_f32(vlit, "V_lit", owner)
        self.V_lit = vlit

        wccs = np.ascontiguousarray(self.W_ccs, dtype=np.float32)
        if wccs.ndim == 1:
            wccs = wccs.reshape(d, 1)
        if wccs.ndim != 2 or int(wccs.shape[0]) != d or int(wccs.shape[1]) <= 0:
            raise ValueError(f"{owner}.W_ccs must have shape ({d}, d_c > 0), got {wccs.shape}.")
        _check_finite_f32(wccs, "W_ccs", owner)
        self.W_ccs = wccs
        dc = int(wccs.shape[1])

        a_units = np.ascontiguousarray(self.A_units, dtype=np.float32)
        if a_units.size == 0:
            a_units = np.zeros((dc, 0), dtype=np.float32)
        elif a_units.ndim == 1:
            a_units = a_units.reshape(dc, 1)
        if a_units.ndim != 2 or int(a_units.shape[0]) != dc:
            raise ValueError(f"{owner}.A_units shape {a_units.shape} incompatible with d_c={dc}.")
        _check_finite_f32(a_units, "A_units", owner)
        self.A_units = a_units
        k_sel = int(a_units.shape[1])

        u_steer = np.ascontiguousarray(self.U_steer, dtype=np.float32)
        if u_steer.size == 0:
            u_steer = np.zeros((0, d), dtype=np.float32)
        elif u_steer.ndim == 1:
            u_steer = u_steer.reshape(1, d)
        if u_steer.ndim != 2 or u_steer.shape != (k_sel, d):
            raise ValueError(
                f"{owner}.U_steer shape {u_steer.shape} != expected ({k_sel}, {d})."
            )
        _check_finite_f32(u_steer, "U_steer", owner)
        self.U_steer = u_steer

        ugb = np.ascontiguousarray(self.U_gate_basis, dtype=np.float32)
        if ugb.size == 0:
            ugb = np.zeros((dc, 0), dtype=np.float32)
        elif ugb.ndim == 1:
            ugb = ugb.reshape(dc, 1)
        if ugb.ndim != 2 or int(ugb.shape[0]) != dc:
            raise ValueError(f"{owner}.U_gate_basis shape {ugb.shape} incompatible with d_c={dc}.")
        _check_finite_f32(ugb, "U_gate_basis", owner)
        self.U_gate_basis = ugb

        self.mu_chat_obj = np.ascontiguousarray(self.mu_chat_obj, dtype=np.float32).reshape(-1)
        self.mu_raw_obj = np.ascontiguousarray(self.mu_raw_obj, dtype=np.float32).reshape(-1)
        if self.mu_chat_obj.shape != (dc,):
            raise ValueError(f"{owner}.mu_chat_obj shape {self.mu_chat_obj.shape} != ({dc},).")
        if self.mu_raw_obj.shape != (dc,):
            raise ValueError(f"{owner}.mu_raw_obj shape {self.mu_raw_obj.shape} != ({dc},).")
        _check_finite_f32(self.mu_chat_obj, "mu_chat_obj", owner)
        _check_finite_f32(self.mu_raw_obj, "mu_raw_obj", owner)

        self.tau_chat = float(self.tau_chat)
        self.sat_chat = float(max(float(self.sat_chat), self.tau_chat + 1e-4))
        self.tau_raw = float(self.tau_raw)
        self.sat_raw = float(max(float(self.sat_raw), self.tau_raw + 1e-4))
        self.selected_unit_ids = tuple(int(i) for i in self.selected_unit_ids)
        self.diagnostics = dict(self.diagnostics or {})

    @property
    def d_model(self) -> int:
        return int(self.mu_bg.shape[0])

    @property
    def d_c(self) -> int:
        return int(self.W_ccs.shape[1])

    @property
    def num_units(self) -> int:
        return int(self.U_steer.shape[0])

    @property
    def v_lit_rank(self) -> int:
        return int(self.V_lit.shape[1])

    @property
    def gate_rank(self) -> int:
        return int(self.U_gate_basis.shape[1])


@dataclass
class BookActivatorSlot2Bank:
    """
    Framework-agnostic Zero-Summary Whole-Book `BookActivator` Slot 2 Bank.

    Losslessly loads & saves both canonical (`cartridge_v2_7_book_activator_slot2_v1`)
    and upstream `invoker` (`book_activator_stage2_steer_bank_v1`) `.safetensors` + `_config.json`.
    Exposes duck-typed `Slot2CognitionBank` attributes (`persona_id`, `layers`, `alpha_by_layer`,
    `d_model`, `num_clusters`, `score_mode`, `gate_mode`, `chat_gate_mode`, `router_mode`,
    `router_ema_rho`, `metadata`).
    """

    book_id: str
    layer_params: Dict[int, BookActivatorLayerParam]
    alpha_by_layer: Optional[Mapping[int, float]] = None
    variant_name: str = "book_activator_slot2"
    model_repo: str = "Qwen/Qwen3-8B"
    format_id: str = CARTRIDGE_BOOK_ACTIVATOR_FORMAT_ID
    filter_mode: str = "s2a_auto_cog_filtered"
    score_mode: str = "subspace_energy"
    gate_mode: str = "causal_ema"
    chat_gate_mode: str = "user_span_causal_mean_latch"
    router_mode: str = "topk_r2"
    top_k: int = 2
    ema_rho: float = 0.05
    gate_warmup_tokens: int = 4
    max_delta_ratio: float = DEFAULT_BOOK_ACTIVATOR_MAX_DELTA_RATIO
    outlier_multiplier: float = DEFAULT_OUTLIER_MULTIPLIER
    skip_prefix_positions: int = 1
    steer_prefill_mask_mode: str = "exclude_spliced"
    apply_b_dec_to_input: bool = False
    softplus_floor: float = 0.0
    pruning_audit: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.book_id = str(self.book_id or "").strip()
        if not self.book_id:
            raise ValueError("BookActivatorSlot2Bank.book_id must be non-empty.")
        self.variant_name = str(self.variant_name or "book_activator_slot2").strip()
        self.format_id = str(self.format_id or CARTRIDGE_BOOK_ACTIVATOR_FORMAT_ID).strip()
        if self.format_id not in SUPPORTED_BOOK_ACTIVATOR_FORMAT_IDS:
            raise ValueError(
                f"Unsupported BookActivatorSlot2Bank format_id '{self.format_id}'. "
                f"Expected one of {sorted(SUPPORTED_BOOK_ACTIVATOR_FORMAT_IDS)}."
            )
        self.filter_mode = str(self.filter_mode or "s2a_auto_cog_filtered").strip()
        if self.filter_mode not in LEGAL_BOOK_ACTIVATOR_FILTER_MODES:
            raise ValueError(
                f"Unsupported filter_mode '{self.filter_mode}'. "
                f"Expected one of {LEGAL_BOOK_ACTIVATOR_FILTER_MODES}."
            )
        self.score_mode = str(self.score_mode or "subspace_energy").strip().lower()
        if self.score_mode not in LEGAL_BOOK_ACTIVATOR_SCORE_MODES:
            raise ValueError(
                f"Unsupported score_mode '{self.score_mode}'. "
                f"Expected one of {LEGAL_BOOK_ACTIVATOR_SCORE_MODES}."
            )
        self.gate_mode = str(self.gate_mode or "causal_ema").strip().lower()
        if self.gate_mode != "causal_ema":
            raise ValueError(f"BookActivatorSlot2Bank requires gate_mode='causal_ema', got '{self.gate_mode}'.")
        self.chat_gate_mode = str(self.chat_gate_mode or "user_span_causal_mean_latch").strip().lower()
        if self.chat_gate_mode not in LEGAL_CHAT_GATE_MODES:
            raise ValueError(
                f"Unsupported chat_gate_mode '{self.chat_gate_mode}'. Expected one of {LEGAL_CHAT_GATE_MODES}."
            )
        self.router_mode = str(self.router_mode or "topk_r2").strip().lower()
        if self.router_mode != "topk_r2":
            raise ValueError(f"BookActivatorSlot2Bank requires router_mode='topk_r2', got '{self.router_mode}'.")

        self.top_k = max(1, int(self.top_k))
        self.ema_rho = float(self.ema_rho)
        if not (0.0 < self.ema_rho <= 1.0):
            raise ValueError(f"ema_rho must be in (0, 1], got {self.ema_rho}.")
        self.gate_warmup_tokens = max(0, int(self.gate_warmup_tokens))
        self.max_delta_ratio = float(self.max_delta_ratio)
        if not (math.isfinite(self.max_delta_ratio) and self.max_delta_ratio > 0.0):
            raise ValueError(f"max_delta_ratio must be finite and > 0, got {self.max_delta_ratio}.")
        self.outlier_multiplier = float(self.outlier_multiplier)
        if not (math.isfinite(self.outlier_multiplier) and self.outlier_multiplier > 0.0):
            raise ValueError(f"outlier_multiplier must be finite and > 0, got {self.outlier_multiplier}.")

        # Hard redlines
        self.skip_prefix_positions = int(self.skip_prefix_positions)
        if self.skip_prefix_positions < 1:
            raise ValueError(
                f"BookActivatorSlot2Bank requires skip_prefix_positions >= 1 (got {self.skip_prefix_positions})."
            )
        self.steer_prefill_mask_mode = str(self.steer_prefill_mask_mode or "exclude_spliced").strip()
        if self.steer_prefill_mask_mode not in LEGAL_STEER_PREFILL_MASK_MODES:
            raise ValueError(
                f"BookActivatorSlot2Bank requires steer_prefill_mask_mode='exclude_spliced' "
                f"(got '{self.steer_prefill_mask_mode}')."
            )
        self.softplus_floor = float(self.softplus_floor)
        if self.softplus_floor > 0.0:
            raise ValueError(
                f"BookActivatorSlot2Bank strictly forbids softplus_floor > 0 (got {self.softplus_floor})."
            )
        self.apply_b_dec_to_input = bool(self.apply_b_dec_to_input)
        if self.apply_b_dec_to_input:
            raise ValueError("BookActivatorSlot2Bank requires apply_b_dec_to_input=False.")

        if not self.layer_params:
            raise ValueError("BookActivatorSlot2Bank.layer_params must be non-empty.")
        norm_lp: Dict[int, BookActivatorLayerParam] = {}
        ref_d: Optional[int] = None
        for k, lp in self.layer_params.items():
            li = int(k)
            if lp.layer != li:
                raise ValueError(f"layer_params key {li} mismatches lp.layer={lp.layer}.")
            if ref_d is None:
                ref_d = lp.d_model
            elif lp.d_model != ref_d:
                raise ValueError(f"Layer L{li} d_model={lp.d_model} != {ref_d}.")
            norm_lp[li] = lp
        self.layer_params = dict(sorted(norm_lp.items()))

        raw_alpha = dict(self.alpha_by_layer or {})
        norm_alpha: Dict[int, float] = {}
        for li in self.layer_params:
            if li in raw_alpha:
                norm_alpha[li] = float(raw_alpha[li])
            elif str(li) in raw_alpha:  # type: ignore[operator]
                norm_alpha[li] = float(raw_alpha[str(li)])  # type: ignore[index]
            elif li in DEFAULT_BOOK_ACTIVATOR_ALPHAS:
                norm_alpha[li] = float(DEFAULT_BOOK_ACTIVATOR_ALPHAS[li])
            else:
                norm_alpha[li] = 0.14
        self.alpha_by_layer = norm_alpha

        self.pruning_audit = dict(self.pruning_audit or {})
        self.metadata = dict(self.metadata or {})
        self.metadata.setdefault("cohab_orthogonalized_against_slot3", False)
        self.metadata.setdefault("dual_center_zeroing", True)
        self.metadata.setdefault("zero_summary_whole_book", True)
        self.metadata.setdefault("tier_a_modern_lit_excluded_from_tau", True)

    # --- Slot2CognitionBank duck-typing interface ---

    @property
    def persona_id(self) -> str:
        return self.book_id

    @property
    def layers(self) -> Tuple[int, ...]:
        return tuple(sorted(self.layer_params.keys()))

    @property
    def d_model(self) -> int:
        return next(iter(self.layer_params.values())).d_model

    @property
    def d_c(self) -> int:
        return next(iter(self.layer_params.values())).d_c

    @property
    def num_clusters(self) -> int:
        first = next(iter(self.layer_params.values()))
        return int(len(first.selected_unit_ids) if first.selected_unit_ids else first.num_units)

    @property
    def gate_metric(self) -> str:
        return self.score_mode

    @property
    def router_ema_rho(self) -> float:
        return self.ema_rho

    @property
    def ema_warmup_tokens(self) -> int:
        return self.gate_warmup_tokens

    def to_config_dict(self, *, format_id: Optional[str] = None) -> Dict[str, Any]:
        eff_fmt = str(format_id or self.format_id).strip()
        if eff_fmt not in SUPPORTED_BOOK_ACTIVATOR_FORMAT_IDS:
            raise ValueError(f"Unsupported format_id '{eff_fmt}'.")

        layers_cfg: Dict[str, Any] = {}
        for l_i in self.layers:
            lp = self.layer_params[l_i]
            layers_cfg[str(l_i)] = {
                "layer": int(l_i),
                "rms": float(lp.rms),
                "v_lit_rank": int(lp.v_lit_rank),
                "d_c": int(lp.d_c),
                "n_units_selected": int(lp.num_units),
                "tau_chat": float(lp.tau_chat),
                "sat_chat": float(lp.sat_chat),
                "tau_raw": float(lp.tau_raw),
                "sat_raw": float(lp.sat_raw),
                "selected_unit_ids": [int(i) for i in lp.selected_unit_ids],
                "diagnostics": dict(lp.diagnostics),
            }

        cfg: Dict[str, Any] = {
            "format": eff_fmt,
            "book_id": self.book_id,
            "variant_name": self.variant_name,
            "model_repo": self.model_repo,
            "d_model": int(self.d_model),
            "d_c": int(self.d_c),
            "layers": [int(l) for l in self.layers],
            "filter_mode": self.filter_mode,
            "gate_metric": self.score_mode,
            "alpha_by_layer": {str(l): float(self.alpha_by_layer[l]) for l in self.layers},
            "top_k": int(self.top_k),
            "ema_rho": float(self.ema_rho),
            "gate_warmup_tokens": int(self.gate_warmup_tokens),
            "max_delta_ratio": float(self.max_delta_ratio),
            "outlier_multiplier": float(self.outlier_multiplier),
            "skip_prefix_positions": int(self.skip_prefix_positions),
            "steer_prefill_mask_mode": str(self.steer_prefill_mask_mode),
            "layer_params": layers_cfg,
            "pruning_audit": dict(self.pruning_audit),
            "compilation_metadata": dict(self.metadata),
        }
        if eff_fmt == CARTRIDGE_BOOK_ACTIVATOR_FORMAT_ID:
            cfg.update(
                {
                    "persona_id": self.book_id,
                    "num_clusters": int(self.num_clusters),
                    "score_mode": self.score_mode,
                    "gate_mode": self.gate_mode,
                    "chat_gate_mode": self.chat_gate_mode,
                    "router_mode": self.router_mode,
                    "apply_b_dec_to_input": False,
                    "softplus_floor": 0.0,
                    "metadata": dict(self.metadata),
                }
            )
        return cfg

    def save_safetensors(
        self,
        path: str,
        *,
        format_id: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Save `.safetensors` weights + sibling `<stem>_config.json` + header metadata fallback."""
        st_path = str(path)
        if not st_path.lower().endswith(".safetensors"):
            st_path = st_path + ".safetensors"
        parent = os.path.dirname(os.path.abspath(st_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        stem = st_path[: -len(".safetensors")]
        cfg_path = f"{stem}_config.json"

        eff_fmt = str(format_id or self.format_id).strip()
        tensors: Dict[str, np.ndarray] = {}
        for l_i in self.layers:
            lp = self.layer_params[l_i]
            pref = f"L{l_i}"
            tensors[f"{pref}.mu_bg"] = np.ascontiguousarray(lp.mu_bg, dtype=np.float32)
            if lp.V_lit.shape[1] > 0:
                tensors[f"{pref}.V_lit"] = np.ascontiguousarray(lp.V_lit, dtype=np.float32)
            tensors[f"{pref}.W_ccs"] = np.ascontiguousarray(lp.W_ccs, dtype=np.float32)
            tensors[f"{pref}.A_units"] = np.ascontiguousarray(lp.A_units, dtype=np.float32)
            tensors[f"{pref}.U_steer"] = np.ascontiguousarray(lp.U_steer, dtype=np.float32)
            tensors[f"{pref}.U_gate_basis"] = np.ascontiguousarray(lp.U_gate_basis, dtype=np.float32)
            tensors[f"{pref}.mu_chat_obj"] = np.ascontiguousarray(lp.mu_chat_obj, dtype=np.float32)
            tensors[f"{pref}.mu_raw_obj"] = np.ascontiguousarray(lp.mu_raw_obj, dtype=np.float32)

        cfg = self.to_config_dict(format_id=eff_fmt)
        cfg_json = json.dumps(cfg, ensure_ascii=False)
        save_safetensors_numpy(
            tensors,
            st_path,
            metadata={
                "format": eff_fmt,
                "book_activator_config": cfg_json,
            },
        )
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        return st_path, cfg_path

    @classmethod
    def load_safetensors(cls, path: str) -> "BookActivatorSlot2Bank":
        """
        Losslessly load and validate either:
          - canonical `cartridge_v2_7_book_activator_slot2_v1`, or
          - upstream `invoker` `book_activator_stage2_steer_bank_v1`.
        """
        st_path = str(path)
        if not st_path.lower().endswith(".safetensors") and os.path.isfile(st_path + ".safetensors"):
            st_path = st_path + ".safetensors"
        if not os.path.isfile(st_path):
            raise FileNotFoundError(f"BookActivatorSlot2Bank safetensors file not found: {st_path}")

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
        elif "book_activator_config" in header_meta:
            cfg = json.loads(header_meta["book_activator_config"])
        elif "slot2_cognition_config" in header_meta:
            cfg = json.loads(header_meta["slot2_cognition_config"])
        else:
            raise FileNotFoundError(
                f"Missing BookActivator config JSON at '{cfg_path}' and no embedded metadata."
            )

        fmt = str(cfg.get("format") or "").strip()
        if fmt not in SUPPORTED_BOOK_ACTIVATOR_FORMAT_IDS:
            raise ValueError(
                f"Invalid BookActivatorSlot2Bank format '{fmt}'. "
                f"Expected one of {sorted(SUPPORTED_BOOK_ACTIVATOR_FORMAT_IDS)}."
            )
        _validate_book_activator_redlines(cfg, owner="BookActivatorSlot2Bank")

        d_model = int(cfg["d_model"])
        raw_lps = cfg.get("layer_params") or {}
        layers = [int(l) for l in (cfg.get("layers") or sorted(int(k) for k in raw_lps.keys()))]

        layer_params: Dict[int, BookActivatorLayerParam] = {}
        for l_i in layers:
            lcfg = raw_lps[str(l_i)]
            pref = f"L{l_i}"
            v_lit_key = f"{pref}.V_lit"
            r_lit = int(lcfg.get("v_lit_rank", 0))
            if v_lit_key in tensors and (r_lit > 0 or tensors[v_lit_key].size > 0):
                V_lit = tensors[v_lit_key]
            else:
                V_lit = np.zeros((d_model, 0), dtype=np.float32)

            sel_ids = tuple(int(i) for i in (lcfg.get("selected_unit_ids") or ()))
            layer_params[l_i] = BookActivatorLayerParam(
                layer=l_i,
                rms=float(lcfg["rms"]),
                mu_bg=tensors[f"{pref}.mu_bg"],
                V_lit=V_lit,
                W_ccs=tensors[f"{pref}.W_ccs"],
                A_units=tensors[f"{pref}.A_units"],
                U_steer=tensors[f"{pref}.U_steer"],
                U_gate_basis=tensors[f"{pref}.U_gate_basis"],
                mu_chat_obj=tensors[f"{pref}.mu_chat_obj"],
                mu_raw_obj=tensors[f"{pref}.mu_raw_obj"],
                tau_chat=float(lcfg["tau_chat"]),
                sat_chat=float(lcfg["sat_chat"]),
                tau_raw=float(lcfg["tau_raw"]),
                sat_raw=float(lcfg["sat_raw"]),
                selected_unit_ids=sel_ids,
                diagnostics=dict(lcfg.get("diagnostics") or {}),
            )

        score_mode = str(cfg.get("score_mode") or cfg.get("gate_metric") or "subspace_energy").strip().lower()
        chat_gate_mode = str(cfg.get("chat_gate_mode") or "user_span_causal_mean_latch").strip().lower()
        meta_raw = dict(cfg.get("metadata") or cfg.get("compilation_metadata") or {})
        meta_raw.setdefault("loaded_from_format", fmt)
        meta_raw.setdefault("cohab_orthogonalized_against_slot3", False)

        alpha_raw = cfg.get("alpha_by_layer") or {}
        alpha_by_layer = {int(k): float(v) for k, v in alpha_raw.items()}

        return cls(
            book_id=str(cfg.get("book_id") or cfg.get("persona_id") or "").strip(),
            layer_params=layer_params,
            alpha_by_layer=alpha_by_layer,
            variant_name=str(cfg.get("variant_name") or "book_activator_slot2"),
            model_repo=str(cfg.get("model_repo") or "Qwen/Qwen3-8B"),
            format_id=fmt,
            filter_mode=str(cfg.get("filter_mode") or "s2a_auto_cog_filtered"),
            score_mode=score_mode,
            gate_mode=str(cfg.get("gate_mode") or "causal_ema"),
            chat_gate_mode=chat_gate_mode,
            router_mode=str(cfg.get("router_mode") or "topk_r2"),
            top_k=int(cfg.get("top_k", 2)),
            ema_rho=float(cfg.get("ema_rho", 0.05)),
            gate_warmup_tokens=int(cfg.get("gate_warmup_tokens", 4)),
            max_delta_ratio=float(cfg.get("max_delta_ratio", DEFAULT_BOOK_ACTIVATOR_MAX_DELTA_RATIO)),
            outlier_multiplier=float(cfg.get("outlier_multiplier", DEFAULT_OUTLIER_MULTIPLIER)),
            skip_prefix_positions=int(cfg.get("skip_prefix_positions", 1)),
            steer_prefill_mask_mode=str(cfg.get("steer_prefill_mask_mode", "exclude_spliced")),
            apply_b_dec_to_input=False,
            softplus_floor=0.0,
            pruning_audit=dict(cfg.get("pruning_audit") or {}),
            metadata=meta_raw,
        )


# ---------------------------------------------------------------------------
# Dual-Backend (NumPy / PyTorch / MLX) Runtime Hook
# ---------------------------------------------------------------------------


@dataclass
class _PackedBookActivatorLayer:
    layer: int
    K: int
    rms: float
    spike_cap: float
    alpha_eff: float
    mu_bg: np.ndarray        # [D] float32
    V_lit: np.ndarray        # [D, r_lit] float32
    W_ccs: np.ndarray        # [D, d_c] float32
    A_units: np.ndarray      # [d_c, K] float32
    U_steer: np.ndarray      # [K, D] float32
    U_gate_basis: np.ndarray # [d_c, r_gate] float32
    mu_chat_obj: np.ndarray  # [d_c] float32
    mu_chat_amb: np.ndarray  # [D] float32
    mu_raw_obj: np.ndarray   # [d_c] float32
    mu_raw_amb: np.ndarray   # [D] float32
    tau_chat: float
    span_chat: float
    tau_raw: float
    span_raw: float
    unit_ids: Tuple[int, ...]


def _pack_ba_layer(
    lp: BookActivatorLayerParam,
    *,
    alpha_eff: float,
    outlier_multiplier: float,
) -> _PackedBookActivatorLayer:
    mu_chat_amb = np.ascontiguousarray(lp.mu_chat_obj @ lp.W_ccs.T, dtype=np.float32)
    mu_raw_amb = np.ascontiguousarray(lp.mu_raw_obj @ lp.W_ccs.T, dtype=np.float32)
    return _PackedBookActivatorLayer(
        layer=lp.layer,
        K=int(lp.U_steer.shape[0]),
        rms=float(lp.rms),
        spike_cap=float(outlier_multiplier) * float(lp.rms),
        alpha_eff=float(alpha_eff),
        mu_bg=np.ascontiguousarray(lp.mu_bg, dtype=np.float32),
        V_lit=np.ascontiguousarray(lp.V_lit, dtype=np.float32),
        W_ccs=np.ascontiguousarray(lp.W_ccs, dtype=np.float32),
        A_units=np.ascontiguousarray(lp.A_units, dtype=np.float32),
        U_steer=np.ascontiguousarray(lp.U_steer, dtype=np.float32),
        U_gate_basis=np.ascontiguousarray(lp.U_gate_basis, dtype=np.float32),
        mu_chat_obj=np.ascontiguousarray(lp.mu_chat_obj, dtype=np.float32),
        mu_chat_amb=mu_chat_amb,
        mu_raw_obj=np.ascontiguousarray(lp.mu_raw_obj, dtype=np.float32),
        mu_raw_amb=mu_raw_amb,
        tau_chat=float(lp.tau_chat),
        span_chat=float(max(lp.sat_chat - lp.tau_chat, 1e-4)),
        tau_raw=float(lp.tau_raw),
        span_raw=float(max(lp.sat_raw - lp.tau_raw, 1e-4)),
        unit_ids=tuple(int(i) for i in (lp.selected_unit_ids or tuple(range(lp.num_units)))),
    )


class BookActivatorSlot2Hook:
    """
    Chunk-invariant, dual-backend (`NumPy` / `PyTorch` / `MLX`) Slot 2 `BookActivator` hook.

    Guarantees:
      1. `< 1e-5` numerical parity across NumPy, PyTorch, and MLX (all scalar MLX ops
         wrapped via `mx.array(float(c), dtype=mx.float32)`).
      2. Dual-Center Zeroing: `chat` mode uses `(mu_chat_obj, tau_chat, sat_chat)`,
         `raw` mode uses `(mu_raw_obj, tau_raw, sat_raw)`.
      3. Chat User-Span Causal Mean Latch + Post-User-Span Steering Mask (`#045/#055`):
         - Accumulates `(p_sum, p_cnt)` strictly on non-spike eligible tokens `u0 <= gpos < u1`.
         - Steering mask strictly applies to `positions >= max(u1, s1)` (when `s1 > s0`, else `u1`),
           leaving `[0, max(u1, s1))` at exact `0.0` delta (`spliced_delta == 0.0`).
         - Instant `O(1)` zero-matmul dormant short-circuit when `pos_start >= u1` and latched gate `<= 0.0`.
         - Zero decode EMA drift over arbitrarily many decode steps.
      4. Raw mode preserves causal `uniform_mean` + slow `ema_rho` streaming.
      5. Exact chunked-prefill invariance `<= 1e-5` across arbitrary chunk splits.
    """

    def __init__(
        self,
        bank: BookActivatorSlot2Bank,
        *,
        special_token_ids: Optional[Iterable[int]] = None,
        stateless: bool = False,
        alpha_scale: float = 1.0,
    ) -> None:
        if not isinstance(bank, BookActivatorSlot2Bank):
            raise TypeError(f"Expected BookActivatorSlot2Bank, got {type(bank).__name__}.")
        self.bank = bank
        self.special_token_ids: Set[int] = {int(t) for t in (special_token_ids or ())}
        self.stateless: bool = bool(stateless)
        self.alpha_scale: float = float(alpha_scale)

        self._packed: Dict[int, _PackedBookActivatorLayer] = {
            li: _pack_ba_layer(
                lp,
                alpha_eff=float(bank.alpha_by_layer[li]) * self.alpha_scale,
                outlier_multiplier=float(bank.outlier_multiplier),
            )
            for li, lp in bank.layer_params.items()
        }
        self._torch_cache: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self._mlx_cache: Dict[int, Dict[str, Any]] = {}

        self._isolation: Optional[TurnProbeIsolationSpec] = None
        self._is_chat_turn: bool = False
        self._aligned_token_ids: Optional[List[int]] = None
        self._expected_prefill_tokens: Optional[int] = None
        self._seen_tokens_by_layer: Dict[int, int] = {}
        # Streaming states stored as NumPy float32 for backend-agnostic chunking & precision parity
        self._prefill_sum_by_layer: Dict[int, np.ndarray] = {}
        self._prefill_cnt_by_layer: Dict[int, np.ndarray] = {}
        self._decode_ema_by_layer: Dict[int, np.ndarray] = {}
        self._chat_latched_ready: Dict[int, bool] = {}
        self._chat_latched_max_gate: Dict[int, float] = {}
        self._turn_coact_scale: float = 1.0
        self._audit_by_layer: Dict[int, Dict[str, Any]] = {}
        self.reset_turn()

    def _refresh_chat_turn_flag(self) -> None:
        self._is_chat_turn = (self._isolation is not None) and (
            self.bank.chat_gate_mode == "user_span_causal_mean_latch"
        )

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
            "active_unit_ids": [],
        }

    def reset_turn(
        self,
        isolation: Optional[Union[TurnProbeIsolationSpec, Mapping[str, Any]]] = None,
        token_ids: Optional[Sequence[int]] = None,
    ) -> None:
        """Reset all per-turn streaming / latch states, token cursors, and audit counters."""
        iso_obj = _coerce_isolation(isolation)
        self._isolation = iso_obj
        self._refresh_chat_turn_flag()
        self._aligned_token_ids = _align_token_ids_with_isolation(token_ids, iso_obj)
        if iso_obj is not None and int(iso_obj.expected_prefill_tokens) > 0:
            self._expected_prefill_tokens = int(iso_obj.expected_prefill_tokens)
        elif self._aligned_token_ids is not None:
            self._expected_prefill_tokens = len(self._aligned_token_ids)
        else:
            self._expected_prefill_tokens = None

        self._seen_tokens_by_layer = {l: 0 for l in self.bank.layers}
        self._prefill_sum_by_layer = {}
        self._prefill_cnt_by_layer = {}
        self._decode_ema_by_layer = {}
        self._chat_latched_ready = {l: False for l in self.bank.layers}
        self._chat_latched_max_gate = {l: 0.0 for l in self.bank.layers}
        self._turn_coact_scale = 1.0
        self._audit_by_layer = {l: self._default_audit_entry() for l in self.bank.layers}

    def set_turn_coact_scale(self, scale: float) -> None:
        """Set turn-local co-activation backoff multiplier (finite >= 0.0); reset to 1.0 on reset_turn."""
        s = float(scale)
        if not (math.isfinite(s) and s >= 0.0):
            raise ValueError(
                f"BookActivatorSlot2Hook turn_coact_scale must be finite and >= 0.0, got {scale!r}."
            )
        self._turn_coact_scale = s

    def set_turn_isolation(
        self,
        iso: Optional[Union[TurnProbeIsolationSpec, Mapping[str, Any]]] = None,
        token_ids: Optional[Sequence[int]] = None,
    ) -> None:
        """Update turn isolation & optional `token_ids` without resetting in-flight streaming state."""
        iso_obj = _coerce_isolation(iso)
        self._isolation = iso_obj
        self._refresh_chat_turn_flag()
        if token_ids is not None:
            self._aligned_token_ids = _align_token_ids_with_isolation(token_ids, iso_obj)
        if iso_obj is not None and int(iso_obj.expected_prefill_tokens) > 0:
            self._expected_prefill_tokens = int(iso_obj.expected_prefill_tokens)
        elif self._aligned_token_ids is not None:
            self._expected_prefill_tokens = len(self._aligned_token_ids)

    @property
    def active_center_mode(self) -> str:
        return "chat" if self._is_chat_turn else "raw"

    def _build_base_active_mask_np(self, pos_start: int, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(positions [M] int64, active [M] bool)` respecting sinks, splice_span, special tokens."""
        positions = np.arange(pos_start, pos_start + seq_len, dtype=np.int64)
        active = positions >= int(self.bank.skip_prefix_positions)

        if self._isolation is not None:
            s0, s1 = self._isolation.splice_span
            if s1 > s0:
                in_splice = (positions >= int(s0)) & (positions < int(s1))
                active &= ~in_splice

        if self._aligned_token_ids is not None and self.special_token_ids:
            tids = self._aligned_token_ids
            n_t = len(tids)
            for m_i in range(seq_len):
                g_pos = pos_start + m_i
                if 0 <= g_pos < n_t and tids[g_pos] in self.special_token_ids:
                    active[m_i] = False

        return positions, active

    def _build_chat_masks_np(
        self,
        pos_start: int,
        seq_len: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return `(positions [M], steer_mask [M] float32, user_elig [M] float32)` for Chat Mode.

        - `user_elig`: `1.0` strictly on eligible tokens inside `user_probe_span = [u0, u1)`.
        - `steer_mask`: `1.0` strictly on eligible post-user-span tokens `positions >= max(u1, s1)`
          (when `s1 > s0`, else `u1`), keeping `[0, max(u1, s1))` at exact `0.0` delta.
        """
        assert self._isolation is not None
        u0, u1 = self._isolation.user_probe_span
        s0, s1 = self._isolation.splice_span
        positions, active = self._build_base_active_mask_np(pos_start, seq_len)

        in_user = (positions >= int(u0)) & (positions < int(u1))
        user_elig = (active & in_user).astype(np.float32)

        steer_post_start = max(int(u1), int(s1)) if int(s1) > int(s0) else int(u1)
        steer_mask = (active & (positions >= steer_post_start)).astype(np.float32)
        return positions, steer_mask, user_elig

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
        active_unit_ids: Sequence[int] = (),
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
        if active_unit_ids:
            merged = sorted(set(rec["active_unit_ids"]) | {int(u) for u in active_unit_ids})
            rec["active_unit_ids"] = merged

    def _advance_raw_probe_np(
        self,
        layer: int,
        h_f32: np.ndarray,
        positions: np.ndarray,
        active: np.ndarray,
        spike_cap: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Advance causal `uniform_mean` (prefill) + slow `ema_rho` (decode/continuation) probe
        in `float32` for Raw Mode (`isolation=None` or `legacy_continuous_ema`).

        Keeping the accumulator strictly in `float32` ensures `< 1e-5` parity across
        NumPy, PyTorch, and MLX while enforcing `outlier_multiplier * rms` spike immunity.
        """
        B, M, D = h_f32.shape
        q_out = np.zeros((B, M, D), dtype=np.float32)
        ready = np.zeros((B, M), dtype=np.float32)

        prev_sum = None if self.stateless else self._prefill_sum_by_layer.get(layer)
        prev_cnt = None if self.stateless else self._prefill_cnt_by_layer.get(layer)
        prev_ema = None if self.stateless else self._decode_ema_by_layer.get(layer)

        p_sum = prev_sum.copy() if prev_sum is not None else np.zeros((B, D), dtype=np.float32)
        p_cnt = prev_cnt.copy() if prev_cnt is not None else np.zeros((B,), dtype=np.float32)
        d_ema: Optional[np.ndarray] = prev_ema.copy() if prev_ema is not None else None

        exp_pf = self._expected_prefill_tokens
        warmup = int(self.bank.gate_warmup_tokens)
        rho = np.float32(self.bank.ema_rho)
        one_m = np.float32(1.0 - self.bank.ema_rho)
        norms = np.sqrt(np.maximum(np.sum(h_f32 * h_f32, axis=-1), np.float32(0.0)))

        for b in range(B):
            has_ema_b = (d_ema is not None)
            ema_b = d_ema[b].copy() if d_ema is not None else None
            for m_i in range(M):
                vec = h_f32[b, m_i]
                if not active[m_i]:
                    if has_ema_b and ema_b is not None:
                        q_out[b, m_i] = ema_b
                    elif p_cnt[b] > 0.0:
                        q_out[b, m_i] = p_sum[b] / p_cnt[b]
                    else:
                        q_out[b, m_i] = vec
                    ready[b, m_i] = 0.0
                    continue

                gpos = int(positions[m_i])
                is_spike = float(norms[b, m_i]) > float(spike_cap)
                if exp_pf is not None:
                    is_prefill_tok = gpos < int(exp_pf)
                else:
                    is_prefill_tok = (M > 1) or (p_cnt[b] <= 0.0 and not has_ema_b)

                if is_prefill_tok:
                    if not is_spike:
                        p_sum[b] = p_sum[b] + vec
                        p_cnt[b] = p_cnt[b] + np.float32(1.0)
                    if p_cnt[b] > 0.0:
                        q_out[b, m_i] = p_sum[b] / p_cnt[b]
                    else:
                        q_out[b, m_i] = vec
                    ready[b, m_i] = 1.0 if ((p_cnt[b] >= warmup) and (not is_spike)) else 0.0
                else:
                    if not has_ema_b or ema_b is None:
                        ema_b = (p_sum[b] / p_cnt[b]).copy() if p_cnt[b] > 0.0 else vec.copy()
                        has_ema_b = True
                    if not is_spike:
                        ema_b = one_m * ema_b + rho * vec
                    q_out[b, m_i] = ema_b
                    ready[b, m_i] = 1.0 if ((p_cnt[b] >= warmup) or (warmup == 0)) else 0.0

            if has_ema_b and ema_b is not None:
                if d_ema is None:
                    d_ema = np.zeros((B, D), dtype=np.float32)
                d_ema[b] = ema_b

        if not self.stateless:
            self._prefill_sum_by_layer[layer] = p_sum
            self._prefill_cnt_by_layer[layer] = p_cnt
            if d_ema is not None:
                self._decode_ema_by_layer[layer] = d_ema

        return q_out, ready

    def _compute_chat_probe_np(
        self,
        layer: int,
        h_f32: np.ndarray,
        positions: np.ndarray,
        user_elig: np.ndarray,
        spike_cap: float,
        u1: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute causal `uniform_mean` probe strictly over non-spike tokens inside `[u0, u1)`,
        freezing/latching across `positions >= u1`. Returns `(q_elig [B, M, D], ready [B, M], chunk_C [B, M])`.
        """
        B, M, D = h_f32.shape
        prev_sum = None if self.stateless else self._prefill_sum_by_layer.get(layer)
        prev_cnt = None if self.stateless else self._prefill_cnt_by_layer.get(layer)
        p_sum_prev = prev_sum if prev_sum is not None else np.zeros((B, D), dtype=np.float32)
        p_cnt_prev = prev_cnt if prev_cnt is not None else np.zeros((B,), dtype=np.float32)

        norms = np.sqrt(np.maximum(np.sum(h_f32 * h_f32, axis=-1), np.float32(0.0)))
        not_spike = (norms <= np.float32(spike_cap)).astype(np.float32)
        eff_elig = user_elig[None, :] * not_spike  # [B, M]

        if np.any(user_elig > 0.0):
            idx_m = np.arange(M, dtype=np.int64)
            tri = (idx_m[:, None] >= idx_m[None, :]).astype(np.float32)  # [M, M]
            h_masked = h_f32 * eff_elig[:, :, None]
            chunk_S = p_sum_prev[:, None, :] + np.matmul(tri, h_masked)
            chunk_C = p_cnt_prev[:, None] + np.cumsum(eff_elig, axis=1)
            if not self.stateless:
                self._prefill_sum_by_layer[layer] = chunk_S[:, -1, :].copy()
                self._prefill_cnt_by_layer[layer] = chunk_C[:, -1].copy()
        else:
            chunk_S = np.broadcast_to(p_sum_prev[:, None, :], (B, M, D))
            chunk_C = np.broadcast_to(p_cnt_prev[:, None], (B, M))

        q_elig = chunk_S / np.maximum(chunk_C[:, :, None], np.float32(1.0))

        warmup = int(self.bank.gate_warmup_tokens)
        post_u1 = (positions >= int(u1))[None, :]
        if warmup > 0:
            ready_in_u = (chunk_C >= float(warmup)) & (not_spike > 0.5)
            ready_post = chunk_C >= 1.0
            ready = np.where(post_u1, ready_post, ready_in_u).astype(np.float32)
        else:
            ready = np.where(post_u1, chunk_C >= 1.0, (chunk_C >= 1.0) & (not_spike > 0.5)).astype(np.float32)

        return q_elig.astype(np.float32, copy=False), ready, chunk_C.astype(np.float32, copy=False)

    def _get_torch_tensors(self, layer: int, device: Any) -> Dict[str, Any]:
        import torch

        key = (layer, str(device))
        cached = self._torch_cache.get(key)
        if cached is not None:
            return cached
        p = self._packed[layer]
        d = {
            "mu_bg": torch.from_numpy(p.mu_bg).to(device=device, dtype=torch.float32),
            "V_lit": torch.from_numpy(p.V_lit).to(device=device, dtype=torch.float32),
            "W_ccs": torch.from_numpy(p.W_ccs).to(device=device, dtype=torch.float32),
            "A_units": torch.from_numpy(p.A_units).to(device=device, dtype=torch.float32),
            "U_steer": torch.from_numpy(p.U_steer).to(device=device, dtype=torch.float32),
            "U_gate_basis": torch.from_numpy(p.U_gate_basis).to(device=device, dtype=torch.float32),
            "mu_chat_obj": torch.from_numpy(p.mu_chat_obj).to(device=device, dtype=torch.float32),
            "mu_chat_amb": torch.from_numpy(p.mu_chat_amb).to(device=device, dtype=torch.float32),
            "mu_raw_obj": torch.from_numpy(p.mu_raw_obj).to(device=device, dtype=torch.float32),
            "mu_raw_amb": torch.from_numpy(p.mu_raw_amb).to(device=device, dtype=torch.float32),
        }
        self._torch_cache[key] = d
        return d

    def _get_mlx_tensors(self, layer: int, mx: Any) -> Dict[str, Any]:
        cached = self._mlx_cache.get(layer)
        if cached is not None:
            return cached
        p = self._packed[layer]
        d = {
            "mu_bg": mx.array(p.mu_bg, dtype=mx.float32),
            "V_lit": mx.array(p.V_lit, dtype=mx.float32),
            "W_ccs": mx.array(p.W_ccs, dtype=mx.float32),
            "A_units": mx.array(p.A_units, dtype=mx.float32),
            "U_steer": mx.array(p.U_steer, dtype=mx.float32),
            "U_gate_basis": mx.array(p.U_gate_basis, dtype=mx.float32),
            "mu_chat_obj": mx.array(p.mu_chat_obj, dtype=mx.float32),
            "mu_chat_amb": mx.array(p.mu_chat_amb, dtype=mx.float32),
            "mu_raw_obj": mx.array(p.mu_raw_obj, dtype=mx.float32),
            "mu_raw_amb": mx.array(p.mu_raw_amb, dtype=mx.float32),
        }
        self._mlx_cache[layer] = d
        return d

    # ---- NumPy execution path ----
    def _apply_numpy(self, layer: int, h: np.ndarray) -> np.ndarray:
        p = self._packed[layer]
        if h.ndim not in (2, 3):
            raise ValueError(f"BookActivatorSlot2Hook expects 2D or 3D hidden state, got shape {h.shape}.")
        M = int(h.shape[-2])
        if M == 0:
            return h

        pos_start = 0 if self.stateless else self._seen_tokens_by_layer.get(layer, 0)
        if not self.stateless:
            self._seen_tokens_by_layer[layer] = pos_start + M

        is_decode_call = (
            (not self.stateless)
            and (self._expected_prefill_tokens is not None)
            and (pos_start >= int(self._expected_prefill_tokens))
        )

        # O(1) zero-matmul, zero-cast dormant decode short-circuit in Chat Mode!
        if self._is_chat_turn:
            assert self._isolation is not None
            _u0, u1 = self._isolation.user_probe_span
            if (
                (not self.stateless)
                and pos_start >= int(u1)
                and self._chat_latched_ready.get(layer, False)
                and self._chat_latched_max_gate.get(layer, 0.0) <= 0.0
            ):
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h

        orig_dtype = h.dtype
        squeeze_b = h.ndim == 2
        h_orig_3d = h[None, :, :] if squeeze_b else h
        h_f32 = np.asarray(h_orig_3d, dtype=np.float32)

        if self._is_chat_turn:
            assert self._isolation is not None
            _u0, u1 = self._isolation.user_probe_span
            positions, steer_mask, user_elig = self._build_chat_masks_np(pos_start, M)
            q_elig, ready, chunk_C = self._compute_chat_probe_np(
                layer, h_f32, positions, user_elig, p.spike_cap, int(u1)
            )
            mu_c, mu_amb, tau, span = p.mu_chat_obj, p.mu_chat_amb, p.tau_chat, p.span_chat

            needs_latch = (
                (not self.stateless)
                and (pos_start + M >= int(u1))
                and (not self._chat_latched_ready.get(layer, False))
            )
            if float(np.max(chunk_C)) <= 0.0:
                if needs_latch:
                    self._commit_chat_latch(layer, 0.0)
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h
            if (not needs_latch) and (not np.any(steer_mask > 0.0)):
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h
            if p.K == 0 or p.U_gate_basis.shape[1] == 0:
                if needs_latch:
                    self._commit_chat_latch(layer, 0.0)
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h
            eff_mask = steer_mask[None, :] * ready
        else:
            positions, active = self._build_base_active_mask_np(pos_start, M)
            q_elig, ready = self._advance_raw_probe_np(layer, h_f32, positions, active, p.spike_cap)
            mu_c, mu_amb, tau, span = p.mu_raw_obj, p.mu_raw_amb, p.tau_raw, p.span_raw
            needs_latch = False
            if p.K == 0 or p.U_gate_basis.shape[1] == 0 or (not np.any(active)):
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h
            eff_mask = active.astype(np.float32)[None, :] * ready

        # Exact #055 Dual-Center Steering Math
        x_c = q_elig - p.mu_bg
        if p.V_lit.shape[1] > 0:
            x_c = x_c - (x_c @ p.V_lit) @ p.V_lit.T
        z = x_c @ p.W_ccs
        dz = z - mu_c
        e_active = np.sqrt(np.maximum(np.sum((dz @ p.U_gate_basis) ** 2, axis=-1), np.float32(0.0)))
        if self.bank.score_mode == "subspace_purity":
            diff_amb = x_c - mu_amb
            denom = np.sqrt(np.maximum(np.sum(diff_amb * diff_amb, axis=-1), np.float32(0.0))) + np.float32(1e-6)
            scores = e_active / denom
        else:
            scores = e_active

        gates_raw = np.clip((scores - np.float32(tau)) / np.float32(span), np.float32(0.0), np.float32(1.0))

        # Commit chat latch BEFORE applying steer_mask so chunks ending at u1 or inside splice_span latch properly
        if needs_latch:
            final_c = self._prefill_cnt_by_layer.get(layer)
            has_any_u = bool(final_c is not None and float(np.max(final_c)) >= 1.0)
            latched_g = float(np.max(gates_raw[:, -1])) if has_any_u else 0.0
            self._commit_chat_latch(layer, latched_g)

        gates = gates_raw * eff_mask
        max_g = float(np.max(gates))
        eff_alpha = float(p.alpha_eff) * float(self._turn_coact_scale)
        if max_g <= 0.0 or eff_alpha == 0.0:
            self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
            return h

        # Top-k r^2-normalized routing with deterministic lowest-index tie-break
        r_abs = np.abs(dz @ p.A_units)  # [B, M, K]
        k_eff = min(int(self.bank.top_k), p.K)
        if 0 < k_eff < p.K:
            rem = r_abs.copy()
            topk_mask = np.zeros_like(r_abs, dtype=np.float32)
            for _ in range(k_eff):
                idx = np.argmax(rem, axis=-1, keepdims=True)
                one_hot = np.zeros_like(r_abs, dtype=np.float32)
                np.put_along_axis(one_hot, idx, np.float32(1.0), axis=-1)
                topk_mask = np.maximum(topk_mask, one_hot)
                rem = np.where(one_hot > 0.5, np.float32(-1e9), rem)
            r_sel = r_abs * topk_mask
        else:
            r_sel = r_abs

        w_raw = r_sel * r_sel
        w_sum = np.sum(w_raw, axis=-1, keepdims=True)
        w_norm = np.where(w_sum > np.float32(1e-12), w_raw / np.maximum(w_sum, np.float32(1e-12)), np.float32(0.0))
        d_dir = w_norm @ p.U_steer
        dx_book = (gates[:, :, None] * np.float32(eff_alpha * p.rms)) * d_dir

        # Per-token relative norm ceiling (`max_delta_ratio`)
        h_nrm = np.sqrt(np.maximum(np.sum(h_f32 * h_f32, axis=-1, keepdims=True), np.float32(0.0)))
        d_nrm = np.sqrt(np.maximum(np.sum(dx_book * dx_book, axis=-1, keepdims=True), np.float32(0.0)))
        max_allowed = np.float32(self.bank.max_delta_ratio) * h_nrm
        scale = np.where(d_nrm > max_allowed, max_allowed / np.maximum(d_nrm, np.float32(1e-12)), np.float32(1.0))
        delta = dx_book * scale

        delta_nrm_post = np.sqrt(np.maximum(np.sum(delta * delta, axis=-1), np.float32(0.0)))
        actual_ratio = float(np.max(delta_nrm_post / np.maximum(h_nrm[..., 0], np.float32(1e-6))))
        tokens_fired = int(np.sum(gates > 0.0))
        active_u_mask = np.any((gates[:, :, None] > 0.0) & (w_norm > 0.0), axis=(0, 1))
        active_uids = [int(p.unit_ids[j]) for j in np.where(active_u_mask)[0]]
        self._record_audit(
            layer,
            M,
            max_g,
            tokens_fired,
            False,
            actual_ratio,
            is_decode=is_decode_call,
            active_unit_ids=active_uids,
        )

        out = np.where(d_nrm > np.float32(0.0), (h_f32 + delta).astype(orig_dtype, copy=False), h_orig_3d)
        return out[0] if squeeze_b else out

    # ---- PyTorch execution path ----
    def _apply_torch(self, layer: int, h: Any) -> Any:
        import torch

        p = self._packed[layer]
        if h.ndim not in (2, 3):
            raise ValueError(f"BookActivatorSlot2Hook expects 2D or 3D hidden state, got shape {tuple(h.shape)}.")
        M = int(h.shape[-2])
        if M == 0:
            return h

        pos_start = 0 if self.stateless else self._seen_tokens_by_layer.get(layer, 0)
        if not self.stateless:
            self._seen_tokens_by_layer[layer] = pos_start + M

        is_decode_call = (
            (not self.stateless)
            and (self._expected_prefill_tokens is not None)
            and (pos_start >= int(self._expected_prefill_tokens))
        )

        # O(1) zero-matmul, zero-cast dormant decode short-circuit in Chat Mode!
        if self._is_chat_turn:
            assert self._isolation is not None
            _u0, u1 = self._isolation.user_probe_span
            if (
                (not self.stateless)
                and pos_start >= int(u1)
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
        dev = h_f32.device
        td = self._get_torch_tensors(layer, dev)

        if self._is_chat_turn:
            assert self._isolation is not None
            _u0, u1 = self._isolation.user_probe_span
            positions, steer_mask_np, user_elig_np = self._build_chat_masks_np(pos_start, M)
            prev_sum_np = None if self.stateless else self._prefill_sum_by_layer.get(layer)
            prev_cnt_np = None if self.stateless else self._prefill_cnt_by_layer.get(layer)
            p_sum_t = (
                torch.from_numpy(prev_sum_np).to(device=dev, dtype=torch.float32)
                if prev_sum_np is not None
                else torch.zeros((B, D), device=dev, dtype=torch.float32)
            )
            p_cnt_t = (
                torch.from_numpy(prev_cnt_np).to(device=dev, dtype=torch.float32)
                if prev_cnt_np is not None
                else torch.zeros((B,), device=dev, dtype=torch.float32)
            )

            norms = torch.sqrt(torch.clamp(torch.sum(h_f32 * h_f32, dim=-1), min=0.0))
            not_spike = (norms <= p.spike_cap).to(dtype=torch.float32)

            if np.any(user_elig_np > 0.0):
                u_elig_t = torch.from_numpy(user_elig_np).to(device=dev, dtype=torch.float32)[None, :]
                eff_elig = u_elig_t * not_spike
                idx_m = torch.arange(M, device=dev)
                tri = (idx_m[:, None] >= idx_m[None, :]).to(dtype=torch.float32)
                h_masked = h_f32 * eff_elig.unsqueeze(-1)
                chunk_S = p_sum_t.unsqueeze(1) + torch.matmul(tri, h_masked)
                chunk_C = p_cnt_t.unsqueeze(1) + torch.cumsum(eff_elig, dim=1)
                if not self.stateless:
                    self._prefill_sum_by_layer[layer] = chunk_S[:, -1, :].detach().cpu().numpy().astype(np.float32)
                    self._prefill_cnt_by_layer[layer] = chunk_C[:, -1].detach().cpu().numpy().astype(np.float32)
            else:
                chunk_S = p_sum_t.unsqueeze(1).expand(B, M, D)
                chunk_C = p_cnt_t.unsqueeze(1).expand(B, M)

            needs_latch = (
                (not self.stateless)
                and (pos_start + M >= int(u1))
                and (not self._chat_latched_ready.get(layer, False))
            )
            max_c = float(chunk_C.max().item())
            if max_c <= 0.0:
                if needs_latch:
                    self._commit_chat_latch(layer, 0.0)
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h
            if (not needs_latch) and (not np.any(steer_mask_np > 0.0)):
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h
            if p.K == 0 or p.U_gate_basis.shape[1] == 0:
                if needs_latch:
                    self._commit_chat_latch(layer, 0.0)
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h

            q_elig = chunk_S / torch.clamp(chunk_C.unsqueeze(-1), min=1.0)
            warmup = int(self.bank.gate_warmup_tokens)
            post_u1_t = torch.from_numpy((positions >= int(u1)).astype(bool)).to(device=dev)[None, :]
            if warmup > 0:
                ready_in_u = (chunk_C >= float(warmup)) & (not_spike > 0.5)
            else:
                ready_in_u = (chunk_C >= 1.0) & (not_spike > 0.5)
            ready = torch.where(post_u1_t, chunk_C >= 1.0, ready_in_u).to(dtype=torch.float32)
            steer_mask_t = torch.from_numpy(steer_mask_np).to(device=dev, dtype=torch.float32)[None, :]
            eff_mask = steer_mask_t * ready
            mu_c, mu_amb, tau, span = td["mu_chat_obj"], td["mu_chat_amb"], p.tau_chat, p.span_chat
        else:
            positions, active = self._build_base_active_mask_np(pos_start, M)
            h_cpu_np = h_f32.detach().cpu().numpy()
            q_np, ready_np = self._advance_raw_probe_np(layer, h_cpu_np, positions, active, p.spike_cap)
            needs_latch = False
            if p.K == 0 or p.U_gate_basis.shape[1] == 0 or (not np.any(active)):
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h
            q_elig = torch.from_numpy(q_np).to(device=dev, dtype=torch.float32)
            ready = torch.from_numpy(ready_np).to(device=dev, dtype=torch.float32)
            active_t = torch.from_numpy(active.astype(np.float32)).to(device=dev, dtype=torch.float32)[None, :]
            eff_mask = active_t * ready
            mu_c, mu_amb, tau, span = td["mu_raw_obj"], td["mu_raw_amb"], p.tau_raw, p.span_raw

        x_c = q_elig - td["mu_bg"]
        if p.V_lit.shape[1] > 0:
            x_c = x_c - torch.matmul(torch.matmul(x_c, td["V_lit"]), td["V_lit"].transpose(0, 1))
        z = torch.matmul(x_c, td["W_ccs"])
        dz = z - mu_c
        e_active = torch.sqrt(torch.clamp(torch.sum(torch.matmul(dz, td["U_gate_basis"]) ** 2, dim=-1), min=0.0))
        if self.bank.score_mode == "subspace_purity":
            diff_amb = x_c - mu_amb
            denom = torch.sqrt(torch.clamp(torch.sum(diff_amb * diff_amb, dim=-1), min=0.0)) + 1e-6
            scores = e_active / denom
        else:
            scores = e_active

        gates_raw = torch.clamp((scores - float(tau)) / float(span), min=0.0, max=1.0)

        if needs_latch:
            final_c = self._prefill_cnt_by_layer.get(layer)
            has_any_u = bool(final_c is not None and float(np.max(final_c)) >= 1.0)
            latched_g = float(gates_raw[:, -1].max().item()) if has_any_u else 0.0
            self._commit_chat_latch(layer, latched_g)

        gates = gates_raw * eff_mask
        max_g = float(gates.max().item())
        eff_alpha = float(p.alpha_eff) * float(self._turn_coact_scale)
        if max_g <= 0.0 or eff_alpha == 0.0:
            self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
            return h

        r_abs = torch.abs(torch.matmul(dz, td["A_units"]))
        k_eff = min(int(self.bank.top_k), p.K)
        if 0 < k_eff < p.K:
            rem = r_abs.clone()
            topk_mask = torch.zeros_like(r_abs)
            for _ in range(k_eff):
                idx = torch.argmax(rem, dim=-1, keepdim=True)
                one_hot = torch.zeros_like(r_abs).scatter_(-1, idx, 1.0)
                topk_mask = torch.maximum(topk_mask, one_hot)
                rem = torch.where(one_hot > 0.5, torch.full_like(rem, -1e9), rem)
            r_sel = r_abs * topk_mask
        else:
            r_sel = r_abs

        w_raw = r_sel * r_sel
        w_sum = torch.sum(w_raw, dim=-1, keepdim=True)
        w_norm = torch.where(w_sum > 1e-12, w_raw / torch.clamp(w_sum, min=1e-12), torch.zeros_like(w_raw))
        d_dir = torch.matmul(w_norm, td["U_steer"])
        dx_book = (gates.unsqueeze(-1) * float(eff_alpha * p.rms)) * d_dir

        h_nrm = torch.sqrt(torch.clamp(torch.sum(h_f32 * h_f32, dim=-1, keepdim=True), min=0.0))
        d_nrm = torch.sqrt(torch.clamp(torch.sum(dx_book * dx_book, dim=-1, keepdim=True), min=0.0))
        max_allowed = float(self.bank.max_delta_ratio) * h_nrm
        scale = torch.where(
            d_nrm > max_allowed, max_allowed / torch.clamp(d_nrm, min=1e-12), torch.ones_like(d_nrm)
        )
        delta = dx_book * scale

        delta_nrm_post = torch.sqrt(torch.clamp(torch.sum(delta * delta, dim=-1), min=0.0))
        actual_ratio = float((delta_nrm_post / torch.clamp(h_nrm[..., 0], min=1e-6)).max().item())
        tokens_fired = int((gates > 0.0).sum().item())
        active_u_mask = ((gates.unsqueeze(-1) > 0.0) & (w_norm > 0.0)).any(dim=0).any(dim=0).detach().cpu().numpy()
        active_uids = [int(p.unit_ids[j]) for j in np.where(active_u_mask)[0]]
        self._record_audit(
            layer,
            M,
            max_g,
            tokens_fired,
            False,
            actual_ratio,
            is_decode=is_decode_call,
            active_unit_ids=active_uids,
        )

        out = torch.where(d_nrm > 0.0, (h_f32 + delta).to(dtype=orig_dtype), h_orig_3d)
        return out.squeeze(0) if squeeze_b else out

    # ---- MLX execution path (explicit mx.array scalars to prevent numpy/mlx dtype promotion traps) ----
    def _apply_mlx(self, layer: int, h: Any, mx_mod: Optional[Any] = None) -> Any:
        if mx_mod is None:
            import mlx.core as mx
        else:
            mx = mx_mod

        p = self._packed[layer]
        if len(h.shape) not in (2, 3):
            raise ValueError(f"BookActivatorSlot2Hook expects 2D or 3D hidden state, got shape {h.shape}.")
        M = int(h.shape[-2])
        if M == 0:
            return h

        pos_start = 0 if self.stateless else self._seen_tokens_by_layer.get(layer, 0)
        if not self.stateless:
            self._seen_tokens_by_layer[layer] = pos_start + M

        is_decode_call = (
            (not self.stateless)
            and (self._expected_prefill_tokens is not None)
            and (pos_start >= int(self._expected_prefill_tokens))
        )

        # O(1) zero-matmul, zero-cast dormant decode short-circuit in Chat Mode!
        if self._is_chat_turn:
            assert self._isolation is not None
            _u0, u1 = self._isolation.user_probe_span
            if (
                (not self.stateless)
                and pos_start >= int(u1)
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
        md = self._get_mlx_tensors(layer, mx)

        mx_zero = mx.array(0.0, dtype=mx.float32)
        mx_one = mx.array(1.0, dtype=mx.float32)
        mx_eps6 = mx.array(1e-6, dtype=mx.float32)
        mx_eps12 = mx.array(1e-12, dtype=mx.float32)
        mx_neg_inf = mx.array(-1e9, dtype=mx.float32)
        mx_half = mx.array(0.5, dtype=mx.float32)
        mx_spike = mx.array(float(p.spike_cap), dtype=mx.float32)

        if self._is_chat_turn:
            assert self._isolation is not None
            _u0, u1 = self._isolation.user_probe_span
            positions, steer_mask_np, user_elig_np = self._build_chat_masks_np(pos_start, M)
            prev_sum_np = None if self.stateless else self._prefill_sum_by_layer.get(layer)
            prev_cnt_np = None if self.stateless else self._prefill_cnt_by_layer.get(layer)
            p_sum_m = (
                mx.array(prev_sum_np, dtype=mx.float32)
                if prev_sum_np is not None
                else mx.zeros((B, D), dtype=mx.float32)
            )
            p_cnt_m = (
                mx.array(prev_cnt_np, dtype=mx.float32)
                if prev_cnt_np is not None
                else mx.zeros((B,), dtype=mx.float32)
            )

            norms = mx.sqrt(mx.maximum(mx.sum(h_f32 * h_f32, axis=-1), mx_zero))
            not_spike = (norms <= mx_spike).astype(mx.float32)

            if np.any(user_elig_np > 0.0):
                u_elig_m = mx.array(user_elig_np, dtype=mx.float32)[None, :]
                eff_elig = u_elig_m * not_spike
                idx_m = np.arange(M, dtype=np.int64)
                tri_np = (idx_m[:, None] >= idx_m[None, :]).astype(np.float32)
                tri_m = mx.array(tri_np, dtype=mx.float32)
                h_masked = h_f32 * eff_elig[:, :, None]
                chunk_S = p_sum_m[:, None, :] + mx.matmul(tri_m, h_masked)
                chunk_C = p_cnt_m[:, None] + mx.cumsum(eff_elig, axis=1)
                if not self.stateless:
                    last_s = chunk_S[:, -1, :]
                    last_c = chunk_C[:, -1]
                    mx.eval(last_s, last_c)
                    self._prefill_sum_by_layer[layer] = np.asarray(last_s, dtype=np.float32)
                    self._prefill_cnt_by_layer[layer] = np.asarray(last_c, dtype=np.float32)
            else:
                chunk_S = mx.broadcast_to(p_sum_m[:, None, :], (B, M, D))
                chunk_C = mx.broadcast_to(p_cnt_m[:, None], (B, M))

            needs_latch = (
                (not self.stateless)
                and (pos_start + M >= int(u1))
                and (not self._chat_latched_ready.get(layer, False))
            )
            max_c_arr = mx.max(chunk_C)
            mx.eval(max_c_arr)
            if float(max_c_arr.item()) <= 0.0:
                if needs_latch:
                    self._commit_chat_latch(layer, 0.0)
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h
            if (not needs_latch) and (not np.any(steer_mask_np > 0.0)):
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h
            if p.K == 0 or p.U_gate_basis.shape[1] == 0:
                if needs_latch:
                    self._commit_chat_latch(layer, 0.0)
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h

            q_elig = chunk_S / mx.maximum(chunk_C[:, :, None], mx_one)
            warmup = int(self.bank.gate_warmup_tokens)
            post_u1_m = mx.array((positions >= int(u1)).astype(np.float32), dtype=mx.float32)[None, :] > mx_half
            if warmup > 0:
                ready_in_u = (chunk_C >= mx.array(float(warmup), dtype=mx.float32)) & (not_spike > mx_half)
            else:
                ready_in_u = (chunk_C >= mx_one) & (not_spike > mx_half)
            ready = mx.where(post_u1_m, chunk_C >= mx_one, ready_in_u).astype(mx.float32)
            steer_mask_m = mx.array(steer_mask_np, dtype=mx.float32)[None, :]
            eff_mask = steer_mask_m * ready
            mu_c = md["mu_chat_obj"]
            mu_amb = md["mu_chat_amb"]
            mx_tau = mx.array(float(p.tau_chat), dtype=mx.float32)
            mx_span = mx.array(float(p.span_chat), dtype=mx.float32)
        else:
            positions, active = self._build_base_active_mask_np(pos_start, M)
            mx.eval(h_f32)
            h_cpu_np = np.asarray(h_f32, dtype=np.float32)
            q_np, ready_np = self._advance_raw_probe_np(layer, h_cpu_np, positions, active, p.spike_cap)
            needs_latch = False
            if p.K == 0 or p.U_gate_basis.shape[1] == 0 or (not np.any(active)):
                self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
                return h
            q_elig = mx.array(q_np, dtype=mx.float32)
            ready = mx.array(ready_np, dtype=mx.float32)
            active_m = mx.array(active.astype(np.float32), dtype=mx.float32)[None, :]
            eff_mask = active_m * ready
            mu_c = md["mu_raw_obj"]
            mu_amb = md["mu_raw_amb"]
            mx_tau = mx.array(float(p.tau_raw), dtype=mx.float32)
            mx_span = mx.array(float(p.span_raw), dtype=mx.float32)

        x_c = q_elig - md["mu_bg"]
        if p.V_lit.shape[1] > 0:
            x_c = x_c - mx.matmul(mx.matmul(x_c, md["V_lit"]), mx.transpose(md["V_lit"]))
        z = mx.matmul(x_c, md["W_ccs"])
        dz = z - mu_c
        g_proj = mx.matmul(dz, md["U_gate_basis"])
        e_active = mx.sqrt(mx.maximum(mx.sum(g_proj * g_proj, axis=-1), mx_zero))
        if self.bank.score_mode == "subspace_purity":
            diff_amb = x_c - mu_amb
            denom = mx.sqrt(mx.maximum(mx.sum(diff_amb * diff_amb, axis=-1), mx_zero)) + mx_eps6
            scores = e_active / denom
        else:
            scores = e_active

        gates_raw = mx.clip((scores - mx_tau) / mx_span, mx_zero, mx_one)

        if needs_latch:
            final_c = self._prefill_cnt_by_layer.get(layer)
            has_any_u = bool(final_c is not None and float(np.max(final_c)) >= 1.0)
            if has_any_u:
                lg_arr = mx.max(gates_raw[:, -1])
                mx.eval(lg_arr)
                latched_g = float(lg_arr.item())
            else:
                latched_g = 0.0
            self._commit_chat_latch(layer, latched_g)

        gates = gates_raw * eff_mask
        max_g_arr = mx.max(gates)
        mx.eval(max_g_arr)
        max_g = float(max_g_arr.item())
        eff_alpha = float(p.alpha_eff) * float(self._turn_coact_scale)
        if max_g <= 0.0 or eff_alpha == 0.0:
            self._record_audit(layer, M, 0.0, 0, True, is_decode=is_decode_call)
            return h

        r_abs = mx.abs(mx.matmul(dz, md["A_units"]))
        k_eff = min(int(self.bank.top_k), p.K)
        if 0 < k_eff < p.K:
            k_arange = mx.arange(p.K, dtype=mx.int32)[None, None, :]
            rem = r_abs
            topk_mask = mx.zeros_like(r_abs)
            for _ in range(k_eff):
                idx = mx.argmax(rem, axis=-1, keepdims=True)
                one_hot = (k_arange == idx).astype(mx.float32)
                topk_mask = mx.maximum(topk_mask, one_hot)
                rem = mx.where(one_hot > mx_half, mx_neg_inf, rem)
            r_sel = r_abs * topk_mask
        else:
            r_sel = r_abs

        w_raw = r_sel * r_sel
        w_sum = mx.sum(w_raw, axis=-1, keepdims=True)
        w_norm = mx.where(w_sum > mx_eps12, w_raw / mx.maximum(w_sum, mx_eps12), mx_zero)
        d_dir = mx.matmul(w_norm, md["U_steer"])
        mx_gain = mx.array(float(eff_alpha * p.rms), dtype=mx.float32)
        dx_book = (gates[:, :, None] * mx_gain) * d_dir

        h_nrm = mx.sqrt(mx.maximum(mx.sum(h_f32 * h_f32, axis=-1, keepdims=True), mx_zero))
        d_nrm = mx.sqrt(mx.maximum(mx.sum(dx_book * dx_book, axis=-1, keepdims=True), mx_zero))
        mx_cap = mx.array(float(self.bank.max_delta_ratio), dtype=mx.float32)
        max_allowed = mx_cap * h_nrm
        scale = mx.where(d_nrm > max_allowed, max_allowed / mx.maximum(d_nrm, mx_eps12), mx_one)
        delta = dx_book * scale

        delta_nrm_post = mx.sqrt(mx.maximum(mx.sum(delta * delta, axis=-1), mx_zero))
        ratio_arr = mx.max(delta_nrm_post / mx.maximum(h_nrm[..., 0], mx_eps6))
        fired_arr = mx.sum((gates > mx_zero).astype(mx.int32))
        u_mask_arr = mx.any((gates[:, :, None] > mx_zero) & (w_norm > mx_zero), axis=(0, 1))
        mx.eval(ratio_arr, fired_arr, u_mask_arr)
        active_u_np = np.asarray(u_mask_arr, dtype=bool)
        active_uids = [int(p.unit_ids[j]) for j in np.where(active_u_np)[0]]
        self._record_audit(
            layer,
            M,
            max_g,
            int(fired_arr.item()),
            False,
            float(ratio_arr.item()),
            is_decode=is_decode_call,
            active_unit_ids=active_uids,
        )

        out = mx.where(d_nrm > mx_zero, (h_f32 + delta).astype(orig_dtype), h_orig_3d)
        return out[0] if squeeze_b else out

    # ---- Public Slot2CognitionHook-compatible protocol ----

    def apply_layer(self, layer: int, h: Any) -> Any:
        """Apply Slot 2 `BookActivator` steering at `layer` across NumPy, PyTorch, or MLX."""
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
        active_uids = sorted(
            {int(u) for d in self._audit_by_layer.values() for u in (d.get("active_unit_ids") or ())}
        )
        return {
            "persona_id": self.bank.persona_id,
            "book_id": self.bank.book_id,
            "variant_name": self.bank.variant_name,
            "layers": list(self.bank.layers),
            "score_mode": self.bank.score_mode,
            "gate_mode": self.bank.gate_mode,
            "chat_gate_mode": self.bank.chat_gate_mode,
            "center_mode": self.active_center_mode,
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
            "active_unit_ids": active_uids,
            "per_layer": per_layer,
        }


__all__ = [
    "BookActivatorLayerParam",
    "BookActivatorSlot2Bank",
    "BookActivatorSlot2Hook",
    "CARTRIDGE_BOOK_ACTIVATOR_FORMAT_ID",
    "DEFAULT_BOOK_ACTIVATOR_ALPHAS",
    "DEFAULT_BOOK_ACTIVATOR_LAYERS",
    "DEFAULT_BOOK_ACTIVATOR_MAX_DELTA_RATIO",
    "DEFAULT_OUTLIER_MULTIPLIER",
    "FORBIDDEN_DEADZONE_TAGS",
    "LEGAL_BOOK_ACTIVATOR_FILTER_MODES",
    "LEGAL_BOOK_ACTIVATOR_SCORE_MODES",
    "LEGAL_STEER_PREFILL_MASK_MODES",
    "SUPPORTED_BOOK_ACTIVATOR_FORMAT_IDS",
    "UPSTREAM_BOOK_ACTIVATOR_FORMAT_ID",
    "_mlx_available",
    "compute_dual_center_gate_score_np",
    "orthonormalize_columns",
    "project_out_orthonormal",
    "unit_vector_f64",
]
