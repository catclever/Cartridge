"""
Apple Silicon MLX Backend for LSA-Cartridge v2.0–v2.6 (`pipeline/backends/mlx_backend.py`).

[IMPORTANT - MLX Class-Level Monkey Patching Mandate]
1. Problem addressed: Replacing `__call__` on an `mx.nn.Module` instance (`layer.__call__ = ...`)
   silently fails or raises `IndexError` during `mlx_lm.generate()` / `@mx.compile` tree traversal.
2. Method / logic used: Always patch `__call__` on the layer/embedding CLASS (`LayerType.__call__`,
   `EmbedType.__call__`), storing `_original_call` once on the class, filtering via instance-level
   attributes (`_layer_idx`, `_is_style_layer`, `_is_concept_layer`, `_cartridge_state`,
   `_v21_slices`, `_bridge_src_bank`, `_bridge_dst_items`, `_slot2_active`, `_slot3_probe`,
   `_slot3_steer`, `_cohab_shared`), and restoring the exact original `__call__` method
   in `remove_hooks()`.
3. Caveats: Supports heterogeneous layer classes, multimodal wrappers (`Qwen3.5`), 8-bit affine g64
   quantization (strictly banning 4-bit whenever v2.1–v2.6 / Slot 2 multi-topic / Slot 3 ValueForest
   is attached), fixed per-layer hook order `("slot2", "style", "slot3")` (`style_before_attitude`),
   shared-layer per-position joint L2 norm ceiling (`0.18` steady / `0.28` Token-0 & lead window),
   and independent `TurnProbeIsolationSpec` both with Gearbox and with `--no_gearbox`.
   Always invoke `remove_hooks()` inside a `finally` block.
"""

import copy
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from pipeline.libs.hf_resolver import resolve_model_path, validate_v2_1_precision
from pipeline.runtime.backend_abc import (
    CartridgeBackend,
    _merge_config_dicts,
    extract_model_config_dict,
    get_embed_tokens,
    get_transformer_layers,
    list_all_layer_types,
)
from pipeline.runtime.bundle_io import (
    CartridgeRuntimeConfig,
    match_lexical_concept_vector,
)
from pipeline.runtime.chat_window import get_special_token_ids, resolve_chat_role_token_ids
from pipeline.runtime.cohab_decoupling import (
    LEGAL_DYNAMIC_ORTHO_MODES,
    _compute_per_position_cap_np,
    project_out_active_delta_1d,
    scale_value_tree_bank_doses,
    summarize_dynamic_ortho_audit,
    summarize_joint_delta_audit,
)
from pipeline.runtime.concept_atlas_v2 import (
    CONCEPT_ATLAS_V2_FORMAT_ID,
    ConceptAtlasV2Config,
    ConceptAtlasV2Router,
    _make_concept_atlas_short_route,
    default_concept_atlas_telemetry,
    finalize_concept_atlas_route,
    prepare_concept_atlas_probe_context,
)
from pipeline.runtime.faceted_probe import (
    _make_faceted_concept_route_dict,
    default_faceted_concept_telemetry,
    finalize_faceted_concept_route,
    prepare_faceted_concept_probe_context,
)
from pipeline.runtime.gearbox import (
    GearboxFadeSchedule,
    GearboxRuntimeConfig,
    ProbeEarlyStop,
    TurnProbeIsolationSpec,
    build_turn_probe_isolation_for_routes,
    default_gearbox_telemetry,
    finalize_gearbox_probe_route,
    prepare_gearbox_probe_context,
)
from pipeline.runtime.slices import (
    LEGAL_BRIDGE_STATE_MODES,
    LEGAL_V2_1_CLAMP_MODES,
    LayerActivationItem,
    LayerSaeSlice,
    SynapticBridgeItem,
    validate_clamp_mode,
)
from pipeline.runtime.book_activator import BookActivatorSlot2Bank, BookActivatorSlot2Hook
from pipeline.runtime.early_voice import (
    AntiWarmthShellHook,
    EarlyVoiceProjectorHook,
    default_anti_warmth_telemetry,
    default_early_voice_telemetry,
)
from pipeline.runtime.slot2_cognition import Slot2CognitionHook
from pipeline.runtime.slot3_attitude import ValueForestHook

logger = logging.getLogger("cartridge.backends.mlx")


def _mlx_causal_cummax(mx: Any, arr: Any) -> Any:
    """Causal prefix cumulative maximum along the sequence axis (`axis=-2`)."""
    seq_len = int(arr.shape[-2])
    if seq_len <= 1:
        return arr
    if hasattr(mx, "cummax"):
        return mx.cummax(arr, axis=-2)
    cur = arr
    step = 1
    while step < seq_len:
        head = cur[..., :step, :]
        tail = mx.maximum(cur[..., step:, :], cur[..., :-step, :])
        cur = mx.concatenate([head, tail], axis=-2)
        step *= 2
    return cur


@dataclass
class _MLXPreparedSlice:
    role: str
    clamp_mode: str
    eff_alpha_pos: float
    eff_alpha_neg: float
    sl_max_delta_ratio: Optional[float] = None
    is_sensitized: bool = False
    W_enc_pos_T: Optional[Any] = None
    W_dec_pos_T: Optional[Any] = None
    b_enc_pos: Optional[Any] = None
    theta_eff_pos: Optional[Any] = None
    band_width_pos: Optional[Any] = None
    target_levels_pos: Optional[Any] = None
    W_enc_neg_T: Optional[Any] = None
    W_dec_neg_T: Optional[Any] = None
    b_enc_neg: Optional[Any] = None
    theta_neg: Optional[Any] = None
    band_width_neg: Optional[Any] = None


@dataclass
class _MLXBatchedProbeBank:
    src_layer: int
    W_probe_all_T: Any     # [d_model, K_total] float32
    b_probe_all: Any       # [K_total] float32
    theta_probe_all: Any   # [K_total] float32
    ref_p75_probe_all: Any # [K_total] float32


@dataclass
class _MLXPreparedBridge:
    bridge_id: str
    src_layer: int
    dst_layer: int
    clamp_mode: str
    a_start: int
    a_end: int
    b_start: int
    b_end: int
    k_a: int
    k_b: int
    gate_deadzone: float
    sensitization_kappa: float
    eff_alpha_pos: float
    eff_alpha_neg: float
    max_delta_ratio: Optional[float]
    apply_b_dec_to_input_C: bool
    C_b_dec: Optional[Any]
    M_pos_T: Any               # [k_a * k_b, M_pos]
    C_W_enc_pos_T: Any         # [d_model, M_pos]
    C_b_enc_pos: Any           # [M_pos]
    C_W_dec_pos_T: Any         # [M_pos, d_model]
    C_theta_base_pos: Any      # [M_pos]
    C_sensitivity_G_pos: Any   # [M_pos]
    C_band_width_pos: Any      # [M_pos]
    C_target_levels_pos: Any   # [M_pos]
    has_neg: bool = False
    C_W_enc_neg_T: Optional[Any] = None
    C_b_enc_neg: Optional[Any] = None
    C_W_dec_neg_T: Optional[Any] = None
    C_theta_neg: Optional[Any] = None
    C_band_width_neg: Optional[Any] = None
    direct_anchor_k: int = 0
    has_direct_anchor: bool = False
    direct_gate_min: float = 0.50
    direct_floor_scale: float = 0.75
    C_direct_anchor_mask: Optional[Any] = None


@dataclass
class _MLXHookState:
    style_type: str
    style_coeff: float

    # v2.0 legacy SAE Soft Clamping arrays (float32 mx.array)
    W_enc_slice_T: Optional[Any] = None  # [d_model, M]
    W_dec_slice_T: Optional[Any] = None  # [M, d_model]
    b_enc_slice: Optional[Any] = None    # [M]
    theta_slice: Optional[Any] = None    # [M]
    target_levels: Optional[Any] = None  # [M]
    beta: float = 4.0
    max_delta_ratio: float = 0.25
    clamp_prefill_mode: str = "non_special"

    # v2.1 flags
    is_v2_1: bool = False
    skip_prefix_positions: int = 2

    # Concept steering
    concept_mode: str = "lexical_match_only"
    concept_coeff: float = 0.0
    active_concept_vec: Optional[Any] = None
    keyword_patches: Optional[Dict[str, np.ndarray]] = None
    prompt_text_provided: bool = False
    prompt_text_checked: bool = False
    tokenizer: Optional[Any] = None

    # Logic soft prompt
    logic_prompt_scaled: Optional[Any] = None  # [num_soft, d_model]
    is_first_pass: bool = True

    # Special control token masking
    special_ids_mx: Optional[Any] = None       # [K] int32
    current_clamp_mask: Optional[Any] = None   # [B, L, 1] or [L, 1] float32
    current_non_spec_mask: Optional[Any] = None  # [B, L, 1] or [L, 1] float32

    # v2.2 Slot 5 Bridges (per_turn_stateless)
    bridge_skip_prefix_positions: int = 2
    bridge_marginal_max_delta_ratio: float = 0.0
    bridge_combined_max_delta_ratio: float = 0.38
    current_bridge_probe_mask: Optional[Any] = None
    bridge_pending_all: Dict[int, Any] = field(default_factory=dict)
    bridge_ctx_all: Dict[int, Any] = field(default_factory=dict)
    bridge_src_batch_shape: Dict[int, Tuple[int, ...]] = field(default_factory=dict)
    bridge_telemetry: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Gearbox v2 Turn-Local Ephemeral Clutch
    gearbox_active: bool = False
    gearbox_clutch_active: bool = False
    gearbox_p_soft: Optional[Any] = None  # [K_soft, d_model] float32
    gearbox_clutch_kv_start: int = 0
    gearbox_clutch_kv_end: int = 0
    gearbox_fade_schedule: GearboxFadeSchedule = field(default_factory=GearboxFadeSchedule)
    gearbox_seen_tokens: int = 0
    gearbox_injected: bool = False
    gearbox_decode_step: int = 0
    gearbox_step_audit: List[Dict[str, Any]] = field(default_factory=list)
    gearbox_telemetry: Dict[str, Any] = field(default_factory=lambda: default_gearbox_telemetry(False))

    # Cartridge v2.3 Slot 4: Compound Concept Prism Micro-Capsule & Shared Ephemeral Span
    concepts_active: bool = False
    capsule_active: bool = False
    capsule_kv_start: int = 0
    capsule_kv_end: int = 0
    ephemeral_active: bool = False
    ephemeral_track_tokens: bool = False
    ephemeral_seen_tokens: int = 0
    ephemeral_kv_start: int = 0
    ephemeral_kv_end: int = 0
    ephemeral_fade_schedule: GearboxFadeSchedule = field(default_factory=GearboxFadeSchedule)
    ephemeral_injected: bool = False
    ephemeral_decode_step: int = 0
    faceted_concept_telemetry: Dict[str, Any] = field(
        default_factory=lambda: default_faceted_concept_telemetry(False)
    )
    concept_atlas_telemetry: Dict[str, Any] = field(
        default_factory=lambda: default_concept_atlas_telemetry(False)
    )

    # Cartridge v2.6 / v2.7 Slot 2 + Slot 3 ValueForest + Cohabitation
    slot2_hook: Optional[Union[Slot2CognitionHook, BookActivatorSlot2Hook]] = None
    slot3_hook: Optional[ValueForestHook] = None
    # Cartridge #054 Optional Early-to-Mid Layer Voice Projector & Anti-Warmth Shell
    early_voice_hook: Optional[EarlyVoiceProjectorHook] = None
    anti_warmth_hook: Optional[AntiWarmthShellHook] = None
    early_voice_gate_g: float = 0.0
    slot4_coact_slot2_scale: float = 0.55
    slot4_coact_early_voice_scale: float = 0.60
    slot4_coact_applied: bool = False
    cohab_shared_layers: Set[int] = field(default_factory=set)
    cohab_joint_max_delta_ratio: Optional[float] = None
    cohab_early_joint_max_delta_ratio: Optional[float] = None
    cohab_early_window_steps: int = 16
    cohab_early_decay_steps: int = 8
    cohab_parallel_clean_readout: bool = False
    cohab_dynamic_ortho_mode: Optional[str] = None
    cohab_joint_audit_by_layer: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    cohab_dynamic_ortho_audit_by_layer: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    turn_probe_isolation: Optional[TurnProbeIsolationSpec] = None
    current_chunk_token_ids: Optional[List[int]] = None


def _snapshot_faceted_concept_telemetry(state: Optional[_MLXHookState]) -> Dict[str, Any]:
    if state is None:
        return default_faceted_concept_telemetry(False)
    return copy.deepcopy(state.faceted_concept_telemetry)


def _snapshot_concept_atlas_telemetry(state: Optional[_MLXHookState]) -> Dict[str, Any]:
    if state is None:
        return default_concept_atlas_telemetry(False)
    return copy.deepcopy(state.concept_atlas_telemetry)


def _snapshot_gearbox_telemetry(state: Optional[_MLXHookState]) -> Dict[str, Any]:
    if state is None:
        return default_gearbox_telemetry(False)
    return copy.deepcopy(state.gearbox_telemetry)


def _snapshot_bridge_telemetry(state: Optional[_MLXHookState]) -> Dict[str, Dict[str, Any]]:
    if state is None or not state.bridge_telemetry:
        return {}
    snap: Dict[str, Dict[str, Any]] = {}
    for bid, entry in state.bridge_telemetry.items():
        snap[bid] = {k: copy.deepcopy(v) for k, v in entry.items() if not k.startswith("_")}
    return snap


def _snapshot_early_voice_telemetry(state: Optional[_MLXHookState]) -> Dict[str, Any]:
    if state is None or state.early_voice_hook is None:
        return default_early_voice_telemetry(False)
    return copy.deepcopy(state.early_voice_hook.summarize_turn_audit())


def _snapshot_anti_warmth_telemetry(state: Optional[_MLXHookState]) -> Dict[str, Any]:
    if state is None or state.anti_warmth_hook is None:
        return default_anti_warmth_telemetry(False)
    return copy.deepcopy(state.anti_warmth_hook.summarize_turn_audit())


def _snapshot_slot2_telemetry(state: Optional[_MLXHookState]) -> Dict[str, Any]:
    if state is None or state.slot2_hook is None:
        return {"enabled": False}
    out = state.slot2_hook.summarize_turn_audit()
    out["enabled"] = True
    return copy.deepcopy(out)


def _snapshot_slot3_telemetry(state: Optional[_MLXHookState]) -> Dict[str, Any]:
    if state is None or state.slot3_hook is None:
        return {"enabled": False}
    out = state.slot3_hook.summarize_turn_audit()
    out["enabled"] = True
    out["lead_anti_telemetry"] = state.slot3_hook.lead_anti_telemetry()
    return copy.deepcopy(out)


def _snapshot_cohab_telemetry(state: Optional[_MLXHookState]) -> Dict[str, Any]:
    if state is None:
        return {
            "enabled": False,
            "shared_layers": [],
            "parallel_clean_readout": False,
            "dynamic_ortho_mode": None,
            "slot2": {"enabled": False},
            "slot3": {"enabled": False},
            "joint_delta": summarize_joint_delta_audit({}),
            "dynamic_ortho": summarize_dynamic_ortho_audit({}),
        }
    return {
        "enabled": bool(state.slot2_hook is not None or state.slot3_hook is not None),
        "shared_layers": sorted(state.cohab_shared_layers),
        "parallel_clean_readout": bool(state.cohab_parallel_clean_readout),
        "dynamic_ortho_mode": state.cohab_dynamic_ortho_mode,
        "joint_max_delta_ratio": state.cohab_joint_max_delta_ratio,
        "early_joint_max_delta_ratio": state.cohab_early_joint_max_delta_ratio,
        "turn_probe_isolation": (
            state.turn_probe_isolation.to_dict()
            if isinstance(state.turn_probe_isolation, TurnProbeIsolationSpec)
            else (dict(state.turn_probe_isolation) if isinstance(state.turn_probe_isolation, Mapping) else None)
        ),
        "slot2": _snapshot_slot2_telemetry(state),
        "slot3": _snapshot_slot3_telemetry(state),
        "slot4_coact_applied": bool(state.slot4_coact_applied),
        "slot4_coact_slot2_scale": float(state.slot4_coact_slot2_scale),
        "slot4_coact_early_voice_scale": float(state.slot4_coact_early_voice_scale),
        "joint_delta": summarize_joint_delta_audit(state.cohab_joint_audit_by_layer),
        "dynamic_ortho": summarize_dynamic_ortho_audit(state.cohab_dynamic_ortho_audit_by_layer),
    }


def _inspect_mlx_model_4bit(model: Any) -> Optional[str]:
    """Return descriptive reason if `model` appears to be 4-bit quantized, else None."""
    for attr in ("model_path", "name_or_path"):
        val = getattr(model, attr, None)
        if val:
            try:
                validate_v2_1_precision(str(val))
            except ValueError as err:
                return str(err)

    for cfg_attr in ("config", "args"):
        cfg_obj = getattr(model, cfg_attr, None)
        if cfg_obj is None:
            continue
        if isinstance(cfg_obj, dict):
            q_info = cfg_obj.get("quantization") or cfg_obj.get("quantization_config")
            if isinstance(q_info, dict) and q_info.get("bits") == 4:
                return "Model config specifies 4-bit quantization."
        else:
            q_info = getattr(cfg_obj, "quantization", None) or getattr(
                cfg_obj, "quantization_config", None
            )
            if isinstance(q_info, dict) and q_info.get("bits") == 4:
                return "Model args/config specifies 4-bit quantization."
            if getattr(cfg_obj, "bits", None) == 4:
                return "Model args/config specifies bits=4."

    if hasattr(model, "modules") and callable(model.modules):
        try:
            for mod in model.modules():
                if getattr(mod, "bits", None) == 4:
                    return f"4-bit quantized module detected ({type(mod).__name__}, bits=4)."
        except Exception:
            pass
    return None


class MLXBackend(CartridgeBackend):
    """Apple Metal MLX runtime backend implementing v2.0–v2.6 Cartridge engines & decoupled cohabitation."""

    name: str = "mlx"

    def __init__(self, precision: str = "auto", **kwargs: Any):
        super().__init__(precision=precision, **kwargs)
        self._patched_classes: List[type] = []
        self._hooked_model: Optional[Any] = None
        self._loaded_precision: str = precision
        self._loaded_model_path: str = ""
        self._loaded_model_config: Optional[Dict[str, Any]] = None
        self._loaded_model_ref_id: Optional[int] = None
        self._active_state: Optional[_MLXHookState] = None
        self._last_bridge_telemetry: Dict[str, Dict[str, Any]] = {}
        self._last_gearbox_telemetry: Dict[str, Any] = default_gearbox_telemetry(False)
        self._last_probe_gearbox_meta: Optional[Dict[str, Any]] = None
        self._last_faceted_concept_telemetry: Dict[str, Any] = default_faceted_concept_telemetry(False)
        self._last_concept_atlas_telemetry: Dict[str, Any] = default_concept_atlas_telemetry(False)
        self._last_probe_concepts_meta: Optional[Dict[str, Any]] = None
        self._concept_atlas_routers: Dict[int, ConceptAtlasV2Router] = {}
        self._last_slot2_telemetry: Dict[str, Any] = {"enabled": False}
        self._last_slot3_telemetry: Dict[str, Any] = {"enabled": False}
        self._last_early_voice_telemetry: Dict[str, Any] = default_early_voice_telemetry(False)
        self._last_anti_warmth_telemetry: Dict[str, Any] = default_anti_warmth_telemetry(False)
        self._last_cohab_telemetry: Dict[str, Any] = _snapshot_cohab_telemetry(None)

    def get_model_config(self, model: Any) -> Optional[Dict[str, Any]]:
        """
        Extract normalized model config on MLX from `model.args` / `model.config` / `config.json`,
        merging cached `config.json` from `load_model_and_tokenizer` when inspecting the loaded model.
        """
        in_mem_cfg = extract_model_config_dict(model)
        if self._loaded_model_config is not None and (
            model is None or id(model) == self._loaded_model_ref_id
        ):
            return _merge_config_dicts(self._loaded_model_config, in_mem_cfg)
        return in_mem_cfg

    def list_all_layer_types(
        self,
        model: Any,
        model_config: Optional[Mapping[str, Any]] = None,
        backbone_key: str = "",
    ) -> Dict[int, str]:
        """Inspect transformer layer attention types across MLX blocks, `model.args`, and `config.json`."""
        eff_cfg = _merge_config_dicts(self.get_model_config(model), model_config)
        return list_all_layer_types(model, model_config=eff_cfg, backbone_key=backbone_key)

    def reset_turn(
        self,
        *,
        isolation: Optional[Union[TurnProbeIsolationSpec, Mapping[str, Any]]] = None,
        token_ids: Optional[Sequence[int]] = None,
        gate_g: Optional[float] = None,
    ) -> None:
        """Synchronously reset per-turn Slot 2, Slot 3, early voice, cohabitation norm-cap, and bridge state before prefill."""
        st = self._active_state
        if st is None:
            return
        iso_obj = (
            TurnProbeIsolationSpec.from_dict(isolation)
            if isinstance(isolation, Mapping)
            else isolation
        )
        st.turn_probe_isolation = iso_obj
        st.current_chunk_token_ids = None
        st.cohab_joint_audit_by_layer.clear()
        st.cohab_dynamic_ortho_audit_by_layer.clear()
        st.ephemeral_seen_tokens = 0
        st.gearbox_seen_tokens = 0
        st.gearbox_injected = False
        st.ephemeral_injected = False
        st.gearbox_decode_step = 0
        st.ephemeral_decode_step = 0
        st.is_first_pass = True
        self.reset_bridge_state()
        if gate_g is not None:
            st.early_voice_gate_g = float(gate_g)
        coact_active = bool(st.capsule_active)
        eff_s2_coact = float(st.slot4_coact_slot2_scale) if coact_active else 1.0
        eff_ev_coact = float(st.slot4_coact_early_voice_scale) if coact_active else 1.0
        st.slot4_coact_applied = coact_active
        if st.early_voice_hook is not None:
            st.early_voice_hook.reset_turn(isolation=iso_obj, gate_g=st.early_voice_gate_g)
            if hasattr(st.early_voice_hook, "set_turn_coact_scale"):
                st.early_voice_hook.set_turn_coact_scale(eff_ev_coact)
        if st.anti_warmth_hook is not None:
            st.anti_warmth_hook.reset_turn(isolation=iso_obj, gate_g=st.early_voice_gate_g)
        if st.slot2_hook is not None:
            st.slot2_hook.reset_turn(isolation=iso_obj, token_ids=token_ids)
            if hasattr(st.slot2_hook, "set_turn_coact_scale"):
                st.slot2_hook.set_turn_coact_scale(eff_s2_coact)
        if st.slot3_hook is not None:
            st.slot3_hook.reset_context()
            st.slot3_hook.set_turn_probe_isolation(
                iso_obj, steer_prefill_mask_mode="exclude_spliced"
            )

    def get_last_early_voice_telemetry(self) -> Dict[str, Any]:
        if self._active_state is not None:
            return _snapshot_early_voice_telemetry(self._active_state)
        return copy.deepcopy(self._last_early_voice_telemetry)

    def get_last_anti_warmth_telemetry(self) -> Dict[str, Any]:
        if self._active_state is not None:
            return _snapshot_anti_warmth_telemetry(self._active_state)
        return copy.deepcopy(self._last_anti_warmth_telemetry)

    def get_last_slot2_telemetry(self) -> Dict[str, Any]:
        if self._active_state is not None:
            return _snapshot_slot2_telemetry(self._active_state)
        return copy.deepcopy(self._last_slot2_telemetry)

    def get_last_slot3_telemetry(self) -> Dict[str, Any]:
        if self._active_state is not None:
            return _snapshot_slot3_telemetry(self._active_state)
        return copy.deepcopy(self._last_slot3_telemetry)

    def get_last_cohab_telemetry(self) -> Dict[str, Any]:
        if self._active_state is not None:
            return _snapshot_cohab_telemetry(self._active_state)
        return copy.deepcopy(self._last_cohab_telemetry)

    def reset_bridge_state(self) -> None:
        if self._active_state is not None:
            self._active_state.bridge_pending_all.clear()
            self._active_state.bridge_ctx_all.clear()
            self._active_state.bridge_src_batch_shape.clear()
            self._active_state.current_bridge_probe_mask = None
            for tel in self._active_state.bridge_telemetry.values():
                tel["triggered"] = False
                tel["active_steps"] = 0
                tel["dormant_steps"] = 0
                tel["max_gate_s"] = 0.0
                tel["mean_gate_s"] = 0.0
                tel["max_delta_norm_ratio"] = 0.0
                tel["_sum_mean_gate_s"] = 0.0
        else:
            self._last_bridge_telemetry.clear()

    def get_last_bridge_telemetry(self) -> Dict[str, Dict[str, Any]]:
        if self._active_state is not None:
            return _snapshot_bridge_telemetry(self._active_state)
        return copy.deepcopy(self._last_bridge_telemetry)

    def reset_gearbox_state(self) -> None:
        self._last_probe_gearbox_meta = None
        if self._active_state is not None:
            self._active_state.gearbox_seen_tokens = 0
            self._active_state.gearbox_injected = False
            self._active_state.gearbox_decode_step = 0
            self._active_state.gearbox_step_audit.clear()
            self._active_state.gearbox_telemetry = default_gearbox_telemetry(
                enabled=self._active_state.gearbox_active
            )
            if not self._active_state.capsule_active:
                self._active_state.ephemeral_injected = False
                self._active_state.ephemeral_decode_step = 0
        else:
            self._last_gearbox_telemetry = default_gearbox_telemetry(False)

    def get_last_gearbox_telemetry(self) -> Dict[str, Any]:
        if self._active_state is not None:
            return _snapshot_gearbox_telemetry(self._active_state)
        return copy.deepcopy(self._last_gearbox_telemetry)

    def _get_or_create_concept_atlas_router(
        self, atlas: ConceptAtlasV2Config
    ) -> ConceptAtlasV2Router:
        key = id(atlas)
        router = self._concept_atlas_routers.get(key)
        if router is None or router.config is not atlas:
            router = ConceptAtlasV2Router(atlas)
            self._concept_atlas_routers[key] = router
        return router

    def reset_faceted_concept_state(self) -> None:
        self._last_probe_concepts_meta = None
        for router in self._concept_atlas_routers.values():
            router.reset()
        if self._active_state is not None:
            self._active_state.capsule_active = False
            self._active_state.capsule_kv_start = 0
            self._active_state.capsule_kv_end = 0
            self._active_state.ephemeral_injected = False
            self._active_state.ephemeral_decode_step = 0
            self._active_state.faceted_concept_telemetry = default_faceted_concept_telemetry(
                enabled=self._active_state.concepts_active
            )
            self._active_state.concept_atlas_telemetry = default_concept_atlas_telemetry(
                enabled=self._active_state.concepts_active
            )
        else:
            self._last_faceted_concept_telemetry = default_faceted_concept_telemetry(False)
            self._last_concept_atlas_telemetry = default_concept_atlas_telemetry(False)

    def reset_concept_atlas_state(self) -> None:
        self.reset_faceted_concept_state()

    def get_last_faceted_concept_telemetry(self) -> Dict[str, Any]:
        if self._active_state is not None:
            return _snapshot_faceted_concept_telemetry(self._active_state)
        return copy.deepcopy(self._last_faceted_concept_telemetry)

    def get_last_concept_atlas_telemetry(self) -> Dict[str, Any]:
        if self._active_state is not None:
            return _snapshot_concept_atlas_telemetry(self._active_state)
        return copy.deepcopy(self._last_concept_atlas_telemetry)

    def _capture_layers_partial_pass(
        self,
        model: Any,
        probe_ids: Sequence[int],
        needed_layers: Sequence[int],
    ) -> Dict[int, np.ndarray]:
        import mlx.core as mx

        req = sorted({int(l) for l in needed_layers})
        if not req:
            return {}
        layers = get_transformer_layers(model)
        num_layers = len(layers)
        for l_idx in req:
            if not (0 <= l_idx < num_layers):
                raise ValueError(
                    f"Probe layer={l_idx} out of bounds for model with {num_layers} layers."
                )

        max_layer = req[-1]
        req_set = set(req)
        inst_to_layer = {id(layers[l_idx]): l_idx for l_idx in range(max_layer + 1) if l_idx in req_set or l_idx == max_layer}
        prev_calls: Dict[type, Any] = {}
        orig_calls: Dict[type, Any] = {}
        for l_idx in range(max_layer + 1):
            cls = type(layers[l_idx])
            if cls not in prev_calls:
                prev_calls[cls] = cls.__call__
                orig_calls[cls] = getattr(cls, "_original_call", prev_calls[cls])

        captured: Dict[int, np.ndarray] = {}

        def _make_probe_call(cls_orig: Any) -> Any:
            def probe_call(layer_self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
                out = cls_orig(layer_self, x, *args, **kwargs)
                l_idx = inst_to_layer.get(id(layer_self))
                if l_idx is not None:
                    if l_idx in req_set:
                        h = out[0] if isinstance(out, tuple) else out
                        h_f32 = h.astype(mx.float32)
                        mx.eval(h_f32)
                        captured[l_idx] = np.array(h_f32, dtype=np.float32)
                    if l_idx == max_layer:
                        raise ProbeEarlyStop()
                return out

            return probe_call

        input_ids = mx.array([[int(t) for t in probe_ids]], dtype=mx.int32)
        for cls, orig_fn in orig_calls.items():
            cls.__call__ = _make_probe_call(orig_fn)
        try:
            try:
                _ = model(input_ids)
            except ProbeEarlyStop:
                pass
        finally:
            for cls, prev_fn in prev_calls.items():
                cls.__call__ = prev_fn

        missing = [l_idx for l_idx in req if l_idx not in captured]
        if missing:
            raise RuntimeError(f"Probe layers {missing} were not executed during partial forward pass.")
        return captured

    def _probe_turn_local_gates(
        self,
        model: Any,
        tokenizer: Optional[Any],
        token_ids: Sequence[int],
        config: CartridgeRuntimeConfig,
        *,
        prompt_text: Optional[str] = None,
        preprobed_gearbox: Optional[Dict[str, Any]] = None,
        preprobed_concepts: Optional[Dict[str, Any]] = None,
        probe_gearbox: bool = True,
        probe_concepts: bool = True,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        gb_route = preprobed_gearbox
        gb_ctx: Optional[Dict[str, Any]] = None
        if probe_gearbox and gb_route is None and config.gearbox is not None and config.gearbox_enabled:
            gb_ctx, gb_short = prepare_gearbox_probe_context(
                tokenizer, token_ids, config, prompt_text=prompt_text
            )
            if gb_ctx is None:
                gb_route = gb_short

        fc_route = preprobed_concepts
        fc_ctx: Optional[Dict[str, Any]] = None
        ca_ctx: Optional[Dict[str, Any]] = None
        atlas_cfg = getattr(config, "concept_atlas", None)
        atlas_enabled = bool(atlas_cfg is not None and getattr(config, "concept_atlas_enabled", True))
        if probe_concepts and fc_route is None:
            if atlas_enabled and atlas_cfg is not None:
                router = self._get_or_create_concept_atlas_router(atlas_cfg)
                ca_ctx, ca_short = prepare_concept_atlas_probe_context(
                    tokenizer, token_ids, config, router, prompt_text=prompt_text
                )
                if ca_ctx is None:
                    fc_route = ca_short
            elif config.faceted_concepts is not None and config.faceted_concepts_enabled:
                fc_ctx, fc_short = prepare_faceted_concept_probe_context(
                    tokenizer, token_ids, config, prompt_text=prompt_text
                )
                if fc_ctx is None:
                    fc_route = fc_short

        concept_ctx = ca_ctx if ca_ctx is not None else fc_ctx
        finalize_concept_fn = (
            finalize_concept_atlas_route if ca_ctx is not None else finalize_faceted_concept_route
        )

        if gb_ctx is not None and concept_ctx is not None:
            if gb_ctx["probe_ids"] == concept_ctx["probe_ids"]:
                needed = sorted(
                    {int(gb_ctx["track"].dial_layer)} | {int(l) for l in concept_ctx["required_layers"]}
                )
                hidden_map = self._capture_layers_partial_pass(model, gb_ctx["probe_ids"], needed)
                gb_route = finalize_gearbox_probe_route(
                    gb_ctx, hidden_map[int(gb_ctx["track"].dial_layer)], config
                )
                fc_route = finalize_concept_fn(
                    concept_ctx, hidden_map, config, tokenizer=tokenizer
                )
            else:
                gb_hidden = self._capture_layers_partial_pass(
                    model, gb_ctx["probe_ids"], [int(gb_ctx["track"].dial_layer)]
                )
                gb_route = finalize_gearbox_probe_route(
                    gb_ctx, gb_hidden[int(gb_ctx["track"].dial_layer)], config
                )
                c_hidden = self._capture_layers_partial_pass(
                    model, concept_ctx["probe_ids"], concept_ctx["required_layers"]
                )
                fc_route = finalize_concept_fn(
                    concept_ctx, c_hidden, config, tokenizer=tokenizer
                )
        elif gb_ctx is not None:
            gb_hidden = self._capture_layers_partial_pass(
                model, gb_ctx["probe_ids"], [int(gb_ctx["track"].dial_layer)]
            )
            gb_route = finalize_gearbox_probe_route(
                gb_ctx, gb_hidden[int(gb_ctx["track"].dial_layer)], config
            )
        elif concept_ctx is not None:
            c_hidden = self._capture_layers_partial_pass(
                model, concept_ctx["probe_ids"], concept_ctx["required_layers"]
            )
            fc_route = finalize_concept_fn(
                concept_ctx, c_hidden, config, tokenizer=tokenizer
            )

        if probe_gearbox and gb_route is not None:
            role_ids = (
                gb_ctx["role_ids"]
                if gb_ctx is not None and "role_ids" in gb_ctx
                else resolve_chat_role_token_ids(tokenizer)
            )
            isolation = build_turn_probe_isolation_for_routes(
                token_ids,
                role_ids,
                gearbox_route=gb_route,
                concept_route=fc_route,
                num_pre_user_soft_tokens=0,
                skip_prefix_positions=int(config.skip_prefix_positions),
                forbid_pre_user_soft_tokens=bool(config.forbid_pre_user_soft_tokens),
            )
            iso_dict = isolation.to_dict()
            if gb_route is preprobed_gearbox:
                gb_route = copy.deepcopy(gb_route)
            gb_route["turn_probe_isolation"] = iso_dict
            if isinstance(gb_route.get("telemetry"), dict):
                gb_route["telemetry"]["turn_probe_isolation"] = copy.deepcopy(iso_dict)
            self._last_probe_gearbox_meta = copy.deepcopy(gb_route)
            self._last_gearbox_telemetry = copy.deepcopy(gb_route["telemetry"])
        if probe_concepts and fc_route is not None:
            self._last_probe_concepts_meta = copy.deepcopy(fc_route)
            self._last_faceted_concept_telemetry = copy.deepcopy(fc_route["telemetry"])
            if fc_route.get("engine") == CONCEPT_ATLAS_V2_FORMAT_ID:
                self._last_concept_atlas_telemetry = copy.deepcopy(fc_route["telemetry"])
        return gb_route, fc_route

    def probe_faceted_concepts(
        self,
        model: Any,
        tokenizer: Optional[Any],
        token_ids: Sequence[int],
        config: CartridgeRuntimeConfig,
        *,
        prompt_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        _, fc_route = self._probe_turn_local_gates(
            model,
            tokenizer,
            token_ids,
            config,
            prompt_text=prompt_text,
            probe_gearbox=False,
            probe_concepts=True,
        )
        if fc_route is None:
            if getattr(config, "concept_atlas", None) is not None:
                fc_route = _make_concept_atlas_short_route(
                    enabled=bool(getattr(config, "concept_atlas_enabled", True)),
                    short_circuit_reason="concept_atlas_disabled",
                )
                self._last_concept_atlas_telemetry = copy.deepcopy(fc_route["telemetry"])
            else:
                fc_route = _make_faceted_concept_route_dict(
                    enabled=bool(config.faceted_concepts is not None and config.faceted_concepts_enabled),
                    short_circuited=True,
                    short_circuit_reason="concepts_disabled",
                )
            self._last_probe_concepts_meta = copy.deepcopy(fc_route)
            self._last_faceted_concept_telemetry = copy.deepcopy(fc_route["telemetry"])
        return fc_route

    def probe_concept_atlas(
        self,
        model: Any,
        tokenizer: Optional[Any],
        token_ids: Sequence[int],
        config: CartridgeRuntimeConfig,
        *,
        prompt_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.probe_faceted_concepts(
            model, tokenizer, token_ids, config, prompt_text=prompt_text
        )

    def probe_gearbox_gate(
        self,
        model: Any,
        tokenizer: Optional[Any],
        token_ids: Sequence[int],
        config: CartridgeRuntimeConfig,
        *,
        prompt_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        probe_ctx, short_route = prepare_gearbox_probe_context(
            tokenizer, token_ids, config, prompt_text=prompt_text
        )
        if probe_ctx is None:
            role_ids = resolve_chat_role_token_ids(tokenizer)
            isolation = build_turn_probe_isolation_for_routes(
                token_ids,
                role_ids,
                gearbox_route=short_route,
                concept_route=None,
                num_pre_user_soft_tokens=0,
                skip_prefix_positions=int(config.skip_prefix_positions),
                forbid_pre_user_soft_tokens=bool(config.forbid_pre_user_soft_tokens),
            )
            iso_dict = isolation.to_dict()
            short_route["turn_probe_isolation"] = iso_dict
            if isinstance(short_route.get("telemetry"), dict):
                short_route["telemetry"]["turn_probe_isolation"] = copy.deepcopy(iso_dict)
            self._last_probe_gearbox_meta = copy.deepcopy(short_route)
            self._last_gearbox_telemetry = copy.deepcopy(short_route["telemetry"])
            return short_route

        import mlx.core as mx

        track = probe_ctx["track"]
        layers = get_transformer_layers(model)
        num_layers = len(layers)
        if not (0 <= track.dial_layer < num_layers):
            raise ValueError(
                f"Gearbox dial_layer={track.dial_layer} out of bounds for model with {num_layers} layers."
            )

        target_inst = layers[track.dial_layer]
        LayerType = type(target_inst)
        prev_call = LayerType.__call__
        orig_call = getattr(LayerType, "_original_call", prev_call)
        captured: List[np.ndarray] = []

        def probe_call(layer_self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
            out = orig_call(layer_self, x, *args, **kwargs)
            if layer_self is target_inst:
                h = out[0] if isinstance(out, tuple) else out
                h_f32 = h.astype(mx.float32)
                mx.eval(h_f32)
                captured.append(np.array(h_f32, dtype=np.float32))
                raise ProbeEarlyStop()
            return out

        input_ids = mx.array([probe_ctx["probe_ids"]], dtype=mx.int32)
        LayerType.__call__ = probe_call
        try:
            try:
                _ = model(input_ids)
            except ProbeEarlyStop:
                pass
        finally:
            LayerType.__call__ = prev_call

        if not captured:
            raise RuntimeError(
                f"Gearbox dial_layer={track.dial_layer} was not executed during probe pass."
            )

        route = finalize_gearbox_probe_route(probe_ctx, captured[0], config)
        isolation = build_turn_probe_isolation_for_routes(
            token_ids,
            probe_ctx["role_ids"],
            gearbox_route=route,
            concept_route=None,
            num_pre_user_soft_tokens=0,
            skip_prefix_positions=int(config.skip_prefix_positions),
            forbid_pre_user_soft_tokens=bool(config.forbid_pre_user_soft_tokens),
        )
        iso_dict = isolation.to_dict()
        route["turn_probe_isolation"] = iso_dict
        if isinstance(route.get("telemetry"), dict):
            route["telemetry"]["turn_probe_isolation"] = copy.deepcopy(iso_dict)
        self._last_probe_gearbox_meta = copy.deepcopy(route)
        self._last_gearbox_telemetry = copy.deepcopy(route["telemetry"])
        return route

    def load_model_and_tokenizer(
        self,
        model_path: str,
        auto_download: bool = False,
        precision: Optional[str] = None,
        v2_1: bool = False,
        trust_remote_code: bool = True,
        **kwargs: Any,
    ) -> Tuple[Any, Any]:
        import mlx.core as mx
        from mlx_lm import load as mlx_load
        from transformers import AutoTokenizer

        eff_precision = (precision or self.precision or "auto").strip().lower()
        if v2_1:
            validate_v2_1_precision(eff_precision)
            validate_v2_1_precision(model_path)

        resolved_path = resolve_model_path(model_path, auto_download=auto_download)
        if v2_1:
            validate_v2_1_precision(resolved_path)

        model_cfg: Dict[str, Any] = {}
        cfg_file = os.path.join(resolved_path, "config.json")
        if os.path.isfile(cfg_file):
            try:
                with open(cfg_file, "r", encoding="utf-8") as f:
                    loaded_cfg = json.load(f)
                if isinstance(loaded_cfg, dict):
                    model_cfg = loaded_cfg
            except Exception:
                model_cfg = {}

        if v2_1:
            q_info = model_cfg.get("quantization") or model_cfg.get("quantization_config")
            if isinstance(q_info, dict) and q_info.get("bits") == 4:
                raise ValueError(
                    f"4-bit checkpoint '{resolved_path}' is strictly forbidden for Cartridge v2.1!"
                )

        model, tokenizer_wrapper = mlx_load(resolved_path)

        if eff_precision in ("8bit", "8-bit"):
            q_info = model_cfg.get("quantization") or model_cfg.get("quantization_config")
            if q_info is None:
                from mlx_lm.utils import quantize_model

                logger.info("Applying in-memory MLX affine 8-bit quantization (group_size=64, bits=8)...")
                model, model_cfg = quantize_model(
                    model,
                    model_cfg,
                    group_size=64,
                    bits=8,
                    mode="affine",
                )
                mx.eval(model.parameters())

        self._loaded_precision = eff_precision
        self._loaded_model_path = resolved_path
        self._loaded_model_config = copy.deepcopy(model_cfg) if model_cfg else None
        self._loaded_model_ref_id = id(model)

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                resolved_path,
                trust_remote_code=trust_remote_code,
                local_files_only=not auto_download,
            )
        except Exception:
            tokenizer = getattr(tokenizer_wrapper, "_tokenizer", tokenizer_wrapper)
        return model, tokenizer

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
        slot2_coeff: Optional[float] = None,
        slot3_coeff: Optional[float] = None,
        special_token_ids: Optional[Iterable[int]] = None,
        preprobed_gearbox: Optional[Dict[str, Any]] = None,
        preprobed_concepts: Optional[Dict[str, Any]] = None,
        turn_probe_isolation: Optional[TurnProbeIsolationSpec] = None,
    ) -> None:
        import mlx.core as mx

        gb_route = (
            preprobed_gearbox
            if preprobed_gearbox is not None
            else self._last_probe_gearbox_meta
        )
        self._last_probe_gearbox_meta = None
        fc_route = (
            preprobed_concepts
            if preprobed_concepts is not None
            else self._last_probe_concepts_meta
        )
        self._last_probe_concepts_meta = None
        self.remove_hooks(model)

        # Validate clamp_mode, bridge state_mode, and 4-bit prohibition for v2.1–v2.6 cartridges
        validate_clamp_mode(config.clamp_mode, allow_legacy_v2_0=True)
        state_mode = str(config.bridges_state_mode or "per_turn_stateless").strip().lower()
        if state_mode not in LEGAL_BRIDGE_STATE_MODES:
            raise ValueError(
                f"Unsupported bridges_state_mode '{config.bridges_state_mode}'. "
                f"Phase 1 strictly requires one of {LEGAL_BRIDGE_STATE_MODES}."
            )

        gearbox_cfg = config.gearbox
        gearbox_active = bool(gearbox_cfg is not None and config.gearbox_enabled)
        atlas_cfg = getattr(config, "concept_atlas", None)
        atlas_active = bool(atlas_cfg is not None and getattr(config, "concept_atlas_enabled", True))
        concepts_cfg = config.faceted_concepts
        faceted_active = bool(
            concepts_cfg is not None and config.faceted_concepts_enabled and not atlas_active
        )
        concepts_active = bool(atlas_active or faceted_active)
        has_slot2_bank = config.slot2_cognition_bank is not None
        has_slot3_bank = config.slot3_attitude_bank is not None
        has_early_voice_bank = bool(
            config.early_voice_bank is not None
            and config.early_voice_enabled
            and float(config.early_voice_coeff) > 0.0
        )
        has_anti_warmth_bank = bool(
            config.anti_warmth_bank is not None
            and config.anti_warmth_enabled
            and float(config.anti_warmth_gamma) > 0.0
        )

        is_v2_1 = (
            bool(config.layer_slices)
            or bool(config.bridges)
            or gearbox_active
            or concepts_active
            or has_slot2_bank
            or has_slot3_bank
            or has_early_voice_bank
            or has_anti_warmth_bank
            or (config.clamp_mode in LEGAL_V2_1_CLAMP_MODES)
        )
        if is_v2_1:
            validate_v2_1_precision(self.precision)
            validate_v2_1_precision(self._loaded_precision)
            validate_v2_1_precision(self._loaded_model_path)
            err_4bit = _inspect_mlx_model_4bit(model)
            if err_4bit is not None:
                raise ValueError(
                    f"4-bit quantized model is strictly forbidden for Cartridge v2.1/v2.6: {err_4bit}"
                )

        layers = get_transformer_layers(model)
        embed = get_embed_tokens(model)
        num_layers = len(layers)

        s_coeff = config.style_coeff if style_coeff is None else float(style_coeff)
        c_coeff = config.concept_coeff if concept_coeff is None else float(concept_coeff)
        l_coeff = config.logic_coeff if logic_coeff is None else float(logic_coeff)
        b_coeff = config.bridge_coeff if bridge_coeff is None else float(bridge_coeff)
        s2_coeff = config.slot2_coeff if slot2_coeff is None else float(slot2_coeff)
        s3_coeff = config.slot3_coeff if slot3_coeff is None else float(slot3_coeff)

        eff_forbid_pre_user = bool(
            config.forbid_pre_user_soft_tokens or has_slot2_bank or has_slot3_bank
        )
        if eff_forbid_pre_user and l_coeff > 0.0 and config.logic_prompt is not None:
            raise ValueError(
                "Cartridge v2.6 coexistence guard (`forbid_pre_user_soft_tokens=True`) "
                "forbids attaching pre-user `logic_prompt` soft tokens."
            )

        # Filter & validate active bridges
        active_bridges: List[SynapticBridgeItem] = (
            [b for b in config.bridges if b.enabled]
            if (config.bridges_enabled and b_coeff > 0.0)
            else []
        )
        for b in active_bridges:
            if not (0 <= b.src_layer < b.dst_layer < num_layers):
                raise ValueError(
                    f"Bridge '{b.bridge_id}' layer indices (src={b.src_layer}, dst={b.dst_layer}) "
                    f"invalid for model with {num_layers} layers."
                )

        bridge_skip_prefix = int(config.skip_prefix_positions)
        if active_bridges and bridge_skip_prefix == 2:
            unique_skips = {int(b.skip_prefix_positions) for b in active_bridges}
            if len(unique_skips) == 1:
                bridge_skip_prefix = next(iter(unique_skips))
            elif any(s != 2 for s in unique_skips):
                bridge_skip_prefix = max(unique_skips)

        # Build effective v2.1 per-layer slices (including single-slice v2.1 fallback)
        effective_layer_slices: Dict[int, List[LayerSaeSlice]] = dict(config.layer_slices)
        if not effective_layer_slices and config.clamp_mode in LEGAL_V2_1_CLAMP_MODES:
            if config.style_type == "sae_soft_clamp" and config.W_enc_slice is not None:
                base_tensors: Dict[str, np.ndarray] = {
                    "W_enc_slice": config.W_enc_slice,
                    "W_dec_slice": config.W_dec_slice,
                    "b_enc_slice": config.b_enc_slice,
                    "theta_slice": config.theta_slice,
                    "target_levels": config.target_levels,
                    "feature_indices": (
                        config.feature_indices
                        if config.feature_indices is not None
                        else np.arange(config.W_enc_slice.shape[0], dtype=np.int32)
                    ),
                }
                for l_idx in config.style_layers:
                    effective_layer_slices[l_idx] = [
                        LayerSaeSlice.from_slice_tensors(
                            tensors=base_tensors,
                            layer=l_idx,
                            role="style",
                            clamp_mode=config.clamp_mode,
                            alpha_pos=config.alpha_pos_by_layer.get(l_idx, 1.0),
                            alpha_neg=config.alpha_neg_by_layer.get(l_idx, 1.0),
                            max_delta_ratio=config.max_delta_ratio_by_layer.get(
                                l_idx, config.max_delta_ratio
                            ),
                            skip_prefix_positions=config.skip_prefix_positions,
                        )
                    ]

        merged_special: Set[int] = set(config.special_token_ids)
        merged_special.update(get_special_token_ids(tokenizer, extra_special_ids=special_token_ids))
        special_ids_mx = (
            mx.array(sorted(merged_special), dtype=mx.int32) if merged_special else None
        )

        # Instantiate Slot 2 Cognition Hook (BookActivator v2.7 OR Multi-Topic v2.6) & Slot 3 ValueForest
        slot2_hook: Optional[Union[Slot2CognitionHook, BookActivatorSlot2Hook]] = None
        if config.slot2_cognition_bank is not None and config.slot2_cognition_enabled and s2_coeff > 0.0:
            for l_s2 in config.slot2_cognition_bank.layers:
                if not (0 <= l_s2 < num_layers):
                    raise ValueError(
                        f"Slot 2 cognition layer L{l_s2} out of bounds for model with {num_layers} layers."
                    )
            if isinstance(config.slot2_cognition_bank, BookActivatorSlot2Bank):
                slot2_hook = BookActivatorSlot2Hook(
                    config.slot2_cognition_bank,
                    special_token_ids=merged_special,
                    alpha_scale=float(s2_coeff),
                )
            else:
                slot2_hook = Slot2CognitionHook(
                    config.slot2_cognition_bank,
                    special_token_ids=merged_special,
                    alpha_scale=float(s2_coeff),
                )

        slot3_hook: Optional[ValueForestHook] = None
        if config.slot3_attitude_bank is not None and config.slot3_attitude_enabled and s3_coeff > 0.0:
            for l_s3 in set(config.slot3_attitude_bank.probe_layers) | set(
                config.slot3_attitude_bank.steer_layers
            ):
                if not (0 <= l_s3 < num_layers):
                    raise ValueError(
                        f"Slot 3 attitude layer L{l_s3} out of bounds for model with {num_layers} layers."
                    )
            eff_s3_bank = (
                scale_value_tree_bank_doses(config.slot3_attitude_bank, res_scale=float(s3_coeff))
                if abs(float(s3_coeff) - 1.0) > 1e-6
                else config.slot3_attitude_bank
            )
            eff_lead_spec = (
                config.slot3_lead_anti_spec
                if config.slot3_lead_anti_spec is not None
                else eff_s3_bank.lead_anti_spec
            )
            slot3_hook = ValueForestHook(
                eff_s3_bank,
                lead_anti_spec=eff_lead_spec,
                special_token_ids=merged_special,
                steer_prefill_mask_mode="exclude_spliced",
            )

        # Instantiate optional #054 EarlyVoiceProjectorHook & AntiWarmthShellHook
        # Gate defaults fail-closed to 0.0 when Gearbox is disabled/unavailable so WMT21/code stay untouched.
        if config.early_voice_gate_override is not None:
            eff_early_gate_g = float(config.early_voice_gate_override)
        elif isinstance(gb_route, dict):
            eff_early_gate_g = float(gb_route.get("gate_g", 0.0))
        else:
            eff_early_gate_g = 0.0

        early_voice_hook: Optional[EarlyVoiceProjectorHook] = None
        if has_early_voice_bank and config.early_voice_bank is not None:
            for l_ev in config.early_voice_bank.layers:
                if not (0 <= l_ev < num_layers):
                    raise ValueError(
                        f"EarlyVoiceProjector layer L{l_ev} out of bounds for model with {num_layers} layers."
                    )
            early_voice_hook = EarlyVoiceProjectorHook(
                config.early_voice_bank,
                coeff=float(config.early_voice_coeff),
                lead_window_tokens=int(config.early_voice_lead_window_tokens),
                lead_boost=float(config.early_voice_lead_boost),
                steady_scale=float(config.early_voice_steady_scale),
                max_delta_ratio_lead=float(config.early_voice_max_delta_ratio_lead),
                max_delta_ratio_steady=float(config.early_voice_max_delta_ratio_steady),
                steady_decay_end_token=config.early_voice_steady_decay_end_token,
                mask_mode=str(config.early_voice_mask_mode),
                skip_prefix_positions=int(config.skip_prefix_positions),
            )

        anti_warmth_hook: Optional[AntiWarmthShellHook] = None
        if has_anti_warmth_bank and config.anti_warmth_bank is not None:
            for l_aw in config.anti_warmth_bank.layers:
                if not (0 <= l_aw < num_layers):
                    raise ValueError(
                        f"AntiWarmthShell layer L{l_aw} out of bounds for model with {num_layers} layers."
                    )
            anti_warmth_hook = AntiWarmthShellHook(
                config.anti_warmth_bank,
                gamma=float(config.anti_warmth_gamma),
                lead_window_tokens=int(config.early_voice_lead_window_tokens),
                lead_boost=float(config.early_voice_lead_boost),
                steady_scale=float(config.early_voice_steady_scale),
                max_delta_ratio_lead=float(config.early_voice_max_delta_ratio_lead),
                max_delta_ratio_steady=float(config.early_voice_max_delta_ratio_steady),
                steady_decay_end_token=config.early_voice_steady_decay_end_token,
                mask_mode=str(config.early_voice_mask_mode),
                skip_prefix_positions=int(config.skip_prefix_positions),
            )

        # Resolve shared layers and per-position joint norm ceilings (#044 + #050 v2)
        ev_layer_set: Set[int] = set(early_voice_hook.layers) if early_voice_hook is not None else set()
        aw_layer_set: Set[int] = set(anti_warmth_hook.layers) if anti_warmth_hook is not None else set()
        s2_layer_set: Set[int] = set(slot2_hook.bank.layers) if slot2_hook is not None else set()
        s3_probe_set: Set[int] = set(slot3_hook.bank.probe_layers) if slot3_hook is not None else set()
        s3_steer_set: Set[int] = set(slot3_hook.bank.steer_layers) if slot3_hook is not None else set()
        cohab_shared_layers: Set[int] = s2_layer_set & (s3_probe_set | s3_steer_set)

        cohab_cfg = config.cohab_contract if isinstance(config.cohab_contract, dict) else {}
        if isinstance(cohab_cfg.get("shared_layers"), (list, tuple)):
            cohab_shared_layers |= {int(l) for l in cohab_cfg["shared_layers"]}

        cohab_joint_cap: Optional[float] = None
        cohab_early_cap: Optional[float] = None
        cohab_early_win = 16
        cohab_early_dec = 8
        cohab_parallel_clean = False
        cohab_dyn_ortho: Optional[str] = None
        if cohab_shared_layers:
            cohab_joint_cap = float(cohab_cfg.get("joint_max_delta_ratio", 0.18))
            if slot3_hook is not None and slot3_hook.lead_anti_spec is not None:
                cohab_early_cap = float(cohab_cfg.get("early_joint_max_delta_ratio", 0.28))
                cohab_early_win = int(slot3_hook.lead_anti_spec.lead_window_tokens)
                cohab_early_dec = int(slot3_hook.lead_anti_spec.lead_decay_tokens)
            cohab_parallel_clean = bool(cohab_cfg.get("parallel_clean_readout", True))
            raw_dyn_cfg = cohab_cfg.get("dynamic_ortho_mode")
            if raw_dyn_cfg is not None:
                norm_dyn = str(raw_dyn_cfg).strip().lower()
                if norm_dyn not in LEGAL_DYNAMIC_ORTHO_MODES:
                    raise ValueError(
                        f"Unsupported cohab_contract.dynamic_ortho_mode='{raw_dyn_cfg}'. "
                        f"Expected one of {LEGAL_DYNAMIC_ORTHO_MODES}."
                    )
                cohab_dyn_ortho = None if norm_dyn == "none" else norm_dyn
            else:
                o_diag = (
                    cohab_cfg.get("ortho_diag")
                    if isinstance(cohab_cfg.get("ortho_diag"), Mapping)
                    else {}
                )
                is_static_union = (
                    str(cohab_cfg.get("ortho_strategy", "")).strip().lower() == "static_union"
                    or (
                        slot2_hook is not None
                        and bool(
                            slot2_hook.bank.metadata.get("cohab_orthogonalized_against_slot3", False)
                        )
                        and str(o_diag.get("strategy", "")).strip().lower() != "dynamic_active_delta"
                        and (
                            o_diag.get("slot3_basis_rank") is not None
                            or o_diag.get("per_layer") is not None
                        )
                    )
                )
                cohab_dyn_ortho = None if is_static_union else "active_delta"
        else:
            cohab_parallel_clean = bool(cohab_cfg.get("parallel_clean_readout", False))

        # Resolve active concept vector
        active_concept_mx = None
        if config.concept_mode == "lexical_match_only" and config.keyword_patches:
            if prompt_text is not None:
                matched_np = match_lexical_concept_vector(prompt_text, config.keyword_patches)
                if matched_np is not None:
                    active_concept_mx = mx.array(matched_np, dtype=mx.float32)

        state = _MLXHookState(
            style_type=config.style_type,
            style_coeff=s_coeff,
            beta=float(config.beta),
            max_delta_ratio=float(config.max_delta_ratio),
            clamp_prefill_mode=config.clamp_prefill_mode,
            is_v2_1=is_v2_1,
            skip_prefix_positions=int(config.skip_prefix_positions),
            concept_mode=config.concept_mode,
            concept_coeff=c_coeff,
            active_concept_vec=active_concept_mx,
            keyword_patches=config.keyword_patches,
            prompt_text_provided=(prompt_text is not None),
            tokenizer=tokenizer,
            is_first_pass=True,
            special_ids_mx=special_ids_mx,
            bridge_skip_prefix_positions=bridge_skip_prefix,
            bridge_marginal_max_delta_ratio=float(config.bridge_marginal_max_delta_ratio),
            bridge_combined_max_delta_ratio=float(config.bridge_combined_max_delta_ratio),
            slot2_hook=slot2_hook,
            slot3_hook=slot3_hook,
            early_voice_hook=early_voice_hook,
            anti_warmth_hook=anti_warmth_hook,
            early_voice_gate_g=eff_early_gate_g,
            slot4_coact_slot2_scale=float(config.slot4_coact_slot2_scale),
            slot4_coact_early_voice_scale=float(config.slot4_coact_early_voice_scale),
            cohab_shared_layers=cohab_shared_layers,
            cohab_joint_max_delta_ratio=cohab_joint_cap,
            cohab_early_joint_max_delta_ratio=cohab_early_cap,
            cohab_early_window_steps=cohab_early_win,
            cohab_early_decay_steps=cohab_early_dec,
            cohab_parallel_clean_readout=cohab_parallel_clean,
            cohab_dynamic_ortho_mode=cohab_dyn_ortho,
        )

        if not is_v2_1 and config.style_type == "sae_soft_clamp" and config.W_enc_slice is not None:
            state.W_enc_slice_T = mx.array(
                np.ascontiguousarray(config.W_enc_slice.T), dtype=mx.float32
            )
            state.W_dec_slice_T = mx.array(
                np.ascontiguousarray(config.W_dec_slice.T), dtype=mx.float32
            )
            state.b_enc_slice = mx.array(config.b_enc_slice, dtype=mx.float32)
            state.theta_slice = mx.array(config.theta_slice, dtype=mx.float32)
            state.target_levels = mx.array(config.target_levels, dtype=mx.float32)

        if config.logic_prompt is not None and l_coeff > 0.0:
            state.logic_prompt_scaled = (
                mx.array(config.logic_prompt, dtype=mx.float32) * float(l_coeff)
            )

        # Precompile per-layer v2.1 slices into MLX float32 arrays
        warmth_s = float(config.warmth_state_s)
        prepared_by_layer: Dict[int, List[_MLXPreparedSlice]] = {}
        max_ratio_by_layer: Dict[int, float] = {}
        for l_idx, slices_l in effective_layer_slices.items():
            prep_list: List[_MLXPreparedSlice] = []
            layer_has_sens = any(s_item.sensitivity_G_pos is not None for s_item in slices_l)
            for sl in slices_l:
                valid_sl_mode = validate_clamp_mode(sl.clamp_mode, allow_legacy_v2_0=False)
                if sl.role in ("style", "thought"):
                    if s_coeff <= 0.0:
                        continue
                    eff_alpha_pos = float(s_coeff) * float(
                        config.alpha_pos_by_layer.get(l_idx, sl.alpha_pos)
                    )
                    # [BUG FIX - Bidirectional Style alpha_neg Scaling Parity (#042)]
                    # 1. Problem fixed: `eff_alpha_neg` for `style`/`thought` was previously
                    #    unscaled by `style_coeff` (`s_coeff`), breaking gain scaling parity.
                    # 2. Resolution: Scale `eff_alpha_neg` by `s_coeff` identically to
                    #    `eff_alpha_pos`; when `s_coeff <= 0.0` the slice is skipped (`0.0`),
                    #    and for `eff_alpha_neg <= 1.0` runtime stays strictly active-only.
                    # 3. Caveat: Keep `mlx_backend.py` and `torch_backend.py` identical here.
                    eff_alpha_neg = float(s_coeff) * float(
                        config.alpha_neg_by_layer.get(l_idx, sl.alpha_neg)
                    )
                elif sl.role == "concept":
                    if c_coeff <= 0.0:
                        continue
                    eff_alpha_pos = float(c_coeff) * float(
                        config.alpha_pos_by_layer.get(l_idx, sl.alpha_pos)
                    )
                    eff_alpha_neg = float(config.alpha_neg_by_layer.get(l_idx, sl.alpha_neg))
                elif sl.role == "logic":
                    if l_coeff <= 0.0:
                        continue
                    eff_alpha_pos = float(l_coeff) * float(
                        config.alpha_pos_by_layer.get(l_idx, sl.alpha_pos)
                    )
                    eff_alpha_neg = float(l_coeff) * float(
                        config.alpha_neg_by_layer.get(l_idx, sl.alpha_neg)
                    )
                else:
                    eff_alpha_pos = float(config.alpha_pos_by_layer.get(l_idx, sl.alpha_pos))
                    eff_alpha_neg = float(config.alpha_neg_by_layer.get(l_idx, sl.alpha_neg))

                has_pos = sl.W_enc_pos.shape[0] > 0 and eff_alpha_pos > 0.0
                has_neg = sl.W_enc_neg.shape[0] > 0 and eff_alpha_neg > 0.0
                if not has_pos and not has_neg:
                    continue

                is_sensitized = bool(sl.sensitivity_G_pos is not None and warmth_s > 0.0)
                if is_sensitized:
                    theta_eff_np = (sl.theta_pos - warmth_s * sl.sensitivity_G_pos).astype(
                        np.float32
                    )
                else:
                    theta_eff_np = sl.theta_pos

                eff_target_levels_pos = sl.target_levels_pos
                if l_idx in config.dynamic_c_t_override_by_layer:
                    cand_c_t = np.asarray(
                        config.dynamic_c_t_override_by_layer[l_idx], dtype=np.float32
                    )
                    if cand_c_t.shape == sl.target_levels_pos.shape:
                        if (not layer_has_sens) or (sl.sensitivity_G_pos is not None):
                            eff_target_levels_pos = np.ascontiguousarray(cand_c_t, dtype=np.float32)

                # [BUG FIX - Per-Slice max_delta_ratio Enforcement Under Layer Envelope (#042)]
                # 1. Problem fixed: Setting `sl_max_ratio = None` whenever `l_idx` appeared in
                #    `config.max_delta_ratio_by_layer` let a larger layer envelope (e.g., L24=0.22)
                #    silently disable a tighter per-slice cap (e.g., Style=0.11); conversely,
                #    clamping per-slice when `sl.max_delta_ratio >= layer_cap` (e.g. 0.25 == 0.25)
                #    interfered with Slot 5 bridge crowded-vs-uncrowded semantics on shared layers.
                # 2. Resolution: Enforce per-slice `sl_max_ratio = float(sl.max_delta_ratio)`
                #    specifically when `sl.max_delta_ratio` is strictly tighter than `layer_cap`
                #    (or when `layer_cap is None`); when `sl.max_delta_ratio >= layer_cap`, keep
                #    `sl_max_ratio = None` so the layer envelope (`layer_max_ratio`) handles capping.
                # 3. Caveat: Tighter top-level `max_delta_ratio_by_layer` overrides still win via
                #    `layer_max_ratio`, and Slot 5 bridge uncrowding semantics stay 100% intact.
                layer_cap = (
                    float(config.max_delta_ratio_by_layer[l_idx])
                    if l_idx in config.max_delta_ratio_by_layer
                    else None
                )
                sl_max_ratio: Optional[float] = (
                    None
                    if (
                        sl.max_delta_ratio is None
                        or (layer_cap is not None and float(sl.max_delta_ratio) >= layer_cap)
                    )
                    else float(sl.max_delta_ratio)
                )
                ps = _MLXPreparedSlice(
                    role=sl.role,
                    clamp_mode=valid_sl_mode,
                    eff_alpha_pos=eff_alpha_pos,
                    eff_alpha_neg=eff_alpha_neg,
                    sl_max_delta_ratio=sl_max_ratio,
                    is_sensitized=is_sensitized,
                )
                if has_pos:
                    ps.W_enc_pos_T = mx.array(
                        np.ascontiguousarray(sl.W_enc_pos.T), dtype=mx.float32
                    )
                    ps.W_dec_pos_T = mx.array(
                        np.ascontiguousarray(sl.W_dec_pos.T), dtype=mx.float32
                    )
                    ps.b_enc_pos = mx.array(sl.b_enc_pos, dtype=mx.float32)
                    ps.theta_eff_pos = mx.array(theta_eff_np, dtype=mx.float32)
                    ps.band_width_pos = mx.array(sl.band_width_pos, dtype=mx.float32)
                    ps.target_levels_pos = mx.array(eff_target_levels_pos, dtype=mx.float32)
                if has_neg:
                    ps.W_enc_neg_T = mx.array(
                        np.ascontiguousarray(sl.W_enc_neg.T), dtype=mx.float32
                    )
                    ps.W_dec_neg_T = mx.array(
                        np.ascontiguousarray(sl.W_dec_neg.T), dtype=mx.float32
                    )
                    ps.b_enc_neg = mx.array(sl.b_enc_neg, dtype=mx.float32)
                    ps.theta_neg = mx.array(sl.theta_neg, dtype=mx.float32)
                    ps.band_width_neg = mx.array(sl.band_width_neg, dtype=mx.float32)
                prep_list.append(ps)

            if prep_list:
                prepared_by_layer[l_idx] = prep_list
                if l_idx in config.max_delta_ratio_by_layer:
                    max_ratio_by_layer[l_idx] = float(config.max_delta_ratio_by_layer[l_idx])
                elif len(prep_list) == 1 and prep_list[0].sl_max_delta_ratio is not None:
                    max_ratio_by_layer[l_idx] = float(prep_list[0].sl_max_delta_ratio)
                elif any(s.max_delta_ratio is not None for s in slices_l):
                    max_ratio_by_layer[l_idx] = min(
                        0.30,
                        max(
                            float(config.max_delta_ratio),
                            sum(
                                float(s.max_delta_ratio)
                                for s in slices_l
                                if s.max_delta_ratio is not None
                            ),
                        ),
                    )
                else:
                    max_ratio_by_layer[l_idx] = float(config.max_delta_ratio)

        # Precompile same-source BatchedProbeBanks & downstream PreparedBridges
        bridge_src_banks: Dict[int, _MLXBatchedProbeBank] = {}
        bridge_dst_items_by_layer: Dict[int, List[_MLXPreparedBridge]] = {}
        bridge_offsets: Dict[str, Tuple[int, int, int, int]] = {}

        bridges_by_src: Dict[int, List[SynapticBridgeItem]] = {}
        bridges_by_dst: Dict[int, List[SynapticBridgeItem]] = {}
        for b in active_bridges:
            bridges_by_src.setdefault(b.src_layer, []).append(b)
            bridges_by_dst.setdefault(b.dst_layer, []).append(b)
            state.bridge_telemetry[b.bridge_id] = {
                "src_layer": int(b.src_layer),
                "dst_layer": int(b.dst_layer),
                "triggered": False,
                "active_steps": 0,
                "dormant_steps": 0,
                "max_gate_s": 0.0,
                "mean_gate_s": 0.0,
                "max_delta_norm_ratio": 0.0,
                "_sum_mean_gate_s": 0.0,
            }

        for src_l, src_list in bridges_by_src.items():
            w_parts: List[np.ndarray] = []
            b_parts: List[np.ndarray] = []
            t_parts: List[np.ndarray] = []
            r_parts: List[np.ndarray] = []
            offset = 0
            for b in src_list:
                a_start = offset
                a_end = a_start + b.k_a
                b_start = a_end
                b_end = b_start + b.k_b
                offset = b_end
                bridge_offsets[b.bridge_id] = (a_start, a_end, b_start, b_end)

                w_parts.extend([b.A_W_enc, b.B_W_enc])
                b_parts.extend([b.effective_probe_bias_A(), b.effective_probe_bias_B()])
                t_parts.extend([b.A_theta, b.B_theta])
                r_parts.extend([b.A_ref_levels_p75, b.B_ref_levels_p75])

            W_all_np = np.concatenate(w_parts, axis=0).astype(np.float32)
            bridge_src_banks[src_l] = _MLXBatchedProbeBank(
                src_layer=src_l,
                W_probe_all_T=mx.array(np.ascontiguousarray(W_all_np.T), dtype=mx.float32),
                b_probe_all=mx.array(np.concatenate(b_parts, axis=0), dtype=mx.float32),
                theta_probe_all=mx.array(np.concatenate(t_parts, axis=0), dtype=mx.float32),
                ref_p75_probe_all=mx.array(np.concatenate(r_parts, axis=0), dtype=mx.float32),
            )

        for dst_l, dst_list in bridges_by_dst.items():
            prep_bridges: List[_MLXPreparedBridge] = []
            for b in dst_list:
                a_start, a_end, b_start, b_end = bridge_offsets[b.bridge_id]
                eff_a_pos = float(b_coeff) * float(b.alpha_pos)
                eff_a_neg = float(b_coeff) * float(b.alpha_neg)
                has_neg = b.num_neg > 0 and eff_a_neg > 0.0
                m_pos = int(b.C_pos_indices.shape[0])
                eff_anchor_k = min(int(b.direct_anchor_k), m_pos)
                has_anchor = eff_anchor_k > 0 and float(b.direct_floor_scale) > 0.0
                anchor_mask_mx = None
                if has_anchor:
                    anchor_mask_np = np.zeros((m_pos,), dtype=np.float32)
                    anchor_mask_np[:eff_anchor_k] = 1.0
                    anchor_mask_mx = mx.array(anchor_mask_np, dtype=mx.float32)
                pb = _MLXPreparedBridge(
                    bridge_id=b.bridge_id,
                    src_layer=b.src_layer,
                    dst_layer=b.dst_layer,
                    clamp_mode=b.clamp_mode,
                    a_start=a_start,
                    a_end=a_end,
                    b_start=b_start,
                    b_end=b_end,
                    k_a=b.k_a,
                    k_b=b.k_b,
                    gate_deadzone=float(b.gate_deadzone),
                    sensitization_kappa=float(b.sensitization_kappa),
                    eff_alpha_pos=eff_a_pos,
                    eff_alpha_neg=eff_a_neg,
                    max_delta_ratio=b.max_delta_ratio,
                    apply_b_dec_to_input_C=bool(b.apply_b_dec_to_input_C),
                    C_b_dec=(
                        mx.array(b.C_b_dec, dtype=mx.float32)
                        if (b.apply_b_dec_to_input_C and b.C_b_dec is not None)
                        else None
                    ),
                    M_pos_T=mx.array(np.ascontiguousarray(b.M_pos.T), dtype=mx.float32),
                    C_W_enc_pos_T=mx.array(
                        np.ascontiguousarray(b.C_W_enc_pos.T), dtype=mx.float32
                    ),
                    C_b_enc_pos=mx.array(b.C_b_enc_pos, dtype=mx.float32),
                    C_W_dec_pos_T=mx.array(
                        np.ascontiguousarray(b.C_W_dec_pos.T), dtype=mx.float32
                    ),
                    C_theta_base_pos=mx.array(b.C_theta_base_pos, dtype=mx.float32),
                    C_sensitivity_G_pos=mx.array(b.C_sensitivity_G_pos, dtype=mx.float32),
                    C_band_width_pos=mx.array(b.C_band_width_pos, dtype=mx.float32),
                    C_target_levels_pos=mx.array(b.C_target_levels_pos, dtype=mx.float32),
                    has_neg=has_neg,
                    direct_anchor_k=eff_anchor_k,
                    has_direct_anchor=has_anchor,
                    direct_gate_min=float(b.direct_gate_min),
                    direct_floor_scale=float(b.direct_floor_scale),
                    C_direct_anchor_mask=anchor_mask_mx,
                )
                if has_neg:
                    pb.C_W_enc_neg_T = mx.array(
                        np.ascontiguousarray(b.C_W_enc_neg.T), dtype=mx.float32
                    )
                    pb.C_b_enc_neg = mx.array(b.C_b_enc_neg, dtype=mx.float32)
                    pb.C_W_dec_neg_T = mx.array(
                        np.ascontiguousarray(b.C_W_dec_neg.T), dtype=mx.float32
                    )
                    pb.C_theta_neg = mx.array(b.C_theta_neg, dtype=mx.float32)
                    pb.C_band_width_neg = mx.array(b.C_band_width_neg, dtype=mx.float32)
                prep_bridges.append(pb)
            bridge_dst_items_by_layer[dst_l] = prep_bridges

            if dst_l not in max_ratio_by_layer:
                if dst_l in config.max_delta_ratio_by_layer:
                    max_ratio_by_layer[dst_l] = float(config.max_delta_ratio_by_layer[dst_l])
                elif len(dst_list) == 1 and dst_list[0].max_delta_ratio is not None:
                    max_ratio_by_layer[dst_l] = float(dst_list[0].max_delta_ratio)
                else:
                    max_ratio_by_layer[dst_l] = float(config.max_delta_ratio)

        # Configure Gearbox v2 + Slot 4 Faceted Concept Turn-Local Ephemeral Slot
        num_logic = (
            int(state.logic_prompt_scaled.shape[0])
            if state.logic_prompt_scaled is not None
            else 0
        )
        if gearbox_active and gearbox_cfg is not None:
            eff_fade = (
                config.gearbox_fade_schedule_override
                if config.gearbox_fade_schedule_override is not None
                else gearbox_cfg.fade_schedule
            )
            state.gearbox_active = True
            state.gearbox_fade_schedule = eff_fade
            if isinstance(gb_route, dict) and gb_route.get("telemetry"):
                gb_tel = copy.deepcopy(gb_route["telemetry"])
            else:
                gb_tel = default_gearbox_telemetry(enabled=True)
            gb_tel["enabled"] = True
            gb_tel["fade_start_step"] = eff_fade.fade_start_step

            if (
                isinstance(gb_route, dict)
                and bool(gb_route.get("clutch_active"))
                and gb_route.get("target_split_idx") is not None
            ):
                eff_lang = str(gb_route.get("lang", "")).strip().lower()
                gear_entry = gearbox_cfg.resolve_gear(eff_lang)
                kv_start = num_logic + int(gb_route["target_split_idx"])
                kv_end = kv_start + int(gear_entry.k_soft)
                state.gearbox_clutch_active = True
                state.gearbox_p_soft = mx.array(gear_entry.p_soft, dtype=mx.float32)
                state.gearbox_clutch_kv_start = kv_start
                state.gearbox_clutch_kv_end = kv_end
                gb_tel["clutch_active"] = True
                gb_tel["clutch_kv_start"] = kv_start
                gb_tel["clutch_kv_end"] = kv_end
            else:
                state.gearbox_clutch_active = False
            state.gearbox_telemetry = gb_tel
        else:
            state.gearbox_active = False
            state.gearbox_clutch_active = False
            state.gearbox_telemetry = default_gearbox_telemetry(enabled=False)

        num_soft_prefix = num_logic
        state.concepts_active = concepts_active
        concept_fade_capsule = True
        if atlas_active and atlas_cfg is not None:
            concept_fade = GearboxFadeSchedule(
                fade_start_step=atlas_cfg.fade_schedule.fade_start_step,
                fade_biases=atlas_cfg.fade_schedule.fade_biases,
            )
            concept_fade_capsule = bool(
                fc_route.get("fade_capsule", False) if isinstance(fc_route, dict) else False
            )
            if isinstance(fc_route, dict) and fc_route.get("telemetry"):
                ca_tel = copy.deepcopy(fc_route["telemetry"])
            else:
                ca_tel = default_concept_atlas_telemetry(enabled=True)
            ca_tel["enabled"] = True
            ca_tel["fade_start_step"] = concept_fade.fade_start_step
            ca_tel["fade_capsule"] = concept_fade_capsule
            k_cap = int(fc_route.get("k_cap", 0)) if isinstance(fc_route, dict) else 0
            cap_split = fc_route.get("target_split_idx") if isinstance(fc_route, dict) else None
            if (
                isinstance(fc_route, dict)
                and bool(fc_route.get("capsule_active"))
                and cap_split is not None
                and k_cap > 0
            ):
                k_gb_offset = (
                    state.gearbox_clutch_kv_end - state.gearbox_clutch_kv_start
                    if state.gearbox_clutch_active
                    else 0
                )
                cap_kv_s = num_soft_prefix + int(cap_split) + k_gb_offset
                cap_kv_e = cap_kv_s + k_cap
                state.capsule_active = True
                state.capsule_kv_start = cap_kv_s
                state.capsule_kv_end = cap_kv_e
                ca_tel["capsule_active"] = True
                ca_tel["capsule_kv_start"] = cap_kv_s
                ca_tel["capsule_kv_end"] = cap_kv_e
            else:
                state.capsule_active = False
            state.concept_atlas_telemetry = ca_tel
            state.faceted_concept_telemetry = copy.deepcopy(ca_tel)
        elif faceted_active and concepts_cfg is not None:
            concept_fade = GearboxFadeSchedule(
                fade_start_step=concepts_cfg.fade_start_step,
                fade_biases=concepts_cfg.fade_biases,
            )
            if isinstance(fc_route, dict) and fc_route.get("telemetry"):
                fc_tel = copy.deepcopy(fc_route["telemetry"])
            else:
                fc_tel = default_faceted_concept_telemetry(enabled=True)
            fc_tel["enabled"] = True
            fc_tel["fade_start_step"] = concept_fade.fade_start_step
            k_cap = int(fc_route.get("k_cap", 0)) if isinstance(fc_route, dict) else 0
            cap_split = (
                fc_route.get("target_split_idx") if isinstance(fc_route, dict) else None
            )
            if (
                isinstance(fc_route, dict)
                and bool(fc_route.get("capsule_active"))
                and cap_split is not None
                and k_cap > 0
            ):
                k_gb_offset = (
                    state.gearbox_clutch_kv_end - state.gearbox_clutch_kv_start
                    if state.gearbox_clutch_active
                    else 0
                )
                cap_kv_s = num_soft_prefix + int(cap_split) + k_gb_offset
                cap_kv_e = cap_kv_s + k_cap
                state.capsule_active = True
                state.capsule_kv_start = cap_kv_s
                state.capsule_kv_end = cap_kv_e
                fc_tel["capsule_active"] = True
                fc_tel["capsule_kv_start"] = cap_kv_s
                fc_tel["capsule_kv_end"] = cap_kv_e
            else:
                state.capsule_active = False
            state.faceted_concept_telemetry = fc_tel
            state.concept_atlas_telemetry = default_concept_atlas_telemetry(enabled=False)
        else:
            concept_fade = GearboxFadeSchedule(fade_start_step=None)
            concept_fade_capsule = False
            state.capsule_active = False
            state.faceted_concept_telemetry = default_faceted_concept_telemetry(enabled=False)
            state.concept_atlas_telemetry = default_concept_atlas_telemetry(enabled=False)

        # Unify Turn-Local Ephemeral Span [Gearbox p_soft, Capsule Tokens]
        # Respect `fade_capsule=False` (Concepts v2): never fade Concept Atlas capsule span!
        if state.gearbox_clutch_active and state.capsule_active:
            state.ephemeral_active = True
            state.ephemeral_kv_start = state.gearbox_clutch_kv_start
            if concept_fade_capsule:
                state.ephemeral_kv_end = state.capsule_kv_end
                gb_fs = state.gearbox_fade_schedule.fade_start_step
                cp_fs = concept_fade.fade_start_step
                if gb_fs is not None and cp_fs is not None:
                    eff_fs = min(gb_fs, cp_fs)
                else:
                    eff_fs = gb_fs if gb_fs is not None else cp_fs
                state.ephemeral_fade_schedule = GearboxFadeSchedule(
                    fade_start_step=eff_fs,
                    fade_biases=state.gearbox_fade_schedule.fade_biases,
                )
            else:
                state.ephemeral_kv_end = state.gearbox_clutch_kv_end
                state.ephemeral_fade_schedule = state.gearbox_fade_schedule
        elif state.gearbox_clutch_active:
            state.ephemeral_active = True
            state.ephemeral_kv_start = state.gearbox_clutch_kv_start
            state.ephemeral_kv_end = state.gearbox_clutch_kv_end
            state.ephemeral_fade_schedule = state.gearbox_fade_schedule
        elif state.capsule_active:
            state.ephemeral_active = True
            state.ephemeral_kv_start = state.capsule_kv_start
            state.ephemeral_kv_end = state.capsule_kv_end
            state.ephemeral_fade_schedule = (
                concept_fade if concept_fade_capsule else GearboxFadeSchedule(fade_start_step=None)
            )
        else:
            state.ephemeral_active = False
            state.ephemeral_kv_start = 0
            state.ephemeral_kv_end = 0
        state.ephemeral_track_tokens = bool(
            state.gearbox_active
            or state.ephemeral_active
            or slot2_hook is not None
            or slot3_hook is not None
            or early_voice_hook is not None
            or anti_warmth_hook is not None
        )
        install_attn_fade_hooks = bool(
            state.ephemeral_active
            and state.ephemeral_kv_end > state.ephemeral_kv_start
            and state.ephemeral_fade_schedule.fade_start_step is not None
        )
        if state.gearbox_active and gearbox_cfg is not None:
            state.gearbox_telemetry["clutch_objective"] = gearbox_cfg.clutch_objective
            state.gearbox_telemetry["attn_fade_hooks_installed"] = bool(
                state.ephemeral_active
                and state.ephemeral_fade_schedule.fade_start_step is not None
                and state.gearbox_clutch_active
            )

        # Resolve initial TurnProbeIsolationSpec if provided or embedded in gb_route
        eff_iso = (
            TurnProbeIsolationSpec.from_dict(turn_probe_isolation)
            if isinstance(turn_probe_isolation, Mapping)
            else turn_probe_isolation
        )
        if eff_iso is None and isinstance(gb_route, dict) and isinstance(gb_route.get("turn_probe_isolation"), dict):
            try:
                eff_iso = TurnProbeIsolationSpec.from_dict(gb_route["turn_probe_isolation"])
            except Exception:
                eff_iso = None
        state.turn_probe_isolation = eff_iso

        # Configure instance attributes on embedding and target layers (union of ALL active slots!)
        style_set = set(config.style_layers)
        concept_set = set(config.concept_layers)
        slice_set = set(prepared_by_layer.keys())
        bridge_src_set = set(bridge_src_banks.keys())
        bridge_dst_set = set(bridge_dst_items_by_layer.keys())

        embed._cartridge_state = state
        embed._logic_prompt = state.logic_prompt_scaled
        embed._is_first_pass = True

        unique_layer_classes: List[type] = []
        for idx, layer in enumerate(layers):
            is_s = idx in style_set
            is_c = idx in concept_set
            has_v21 = idx in slice_set
            is_b_src = idx in bridge_src_set
            is_b_dst = idx in bridge_dst_set
            is_ev = idx in ev_layer_set
            is_aw = idx in aw_layer_set
            is_s2 = idx in s2_layer_set
            is_s3_p = idx in s3_probe_set
            is_s3_d = idx in s3_steer_set
            is_shared = idx in cohab_shared_layers
            layer._layer_idx = idx
            layer._is_style_layer = is_s
            layer._is_concept_layer = is_c
            layer._v21_slices = prepared_by_layer.get(idx)
            layer._v21_max_delta_ratio = max_ratio_by_layer.get(idx, float(config.max_delta_ratio))
            layer._bridge_src_bank = bridge_src_banks.get(idx)
            layer._bridge_dst_items = bridge_dst_items_by_layer.get(idx)
            layer._early_voice_active = is_ev
            layer._anti_warmth_active = is_aw
            layer._slot2_active = is_s2
            layer._slot3_probe = is_s3_p
            layer._slot3_steer = is_s3_d
            layer._cohab_shared = is_shared
            layer._cartridge_state = (
                state
                if (
                    is_s
                    or is_c
                    or has_v21
                    or is_b_src
                    or is_b_dst
                    or is_ev
                    or is_aw
                    or is_s2
                    or is_s3_p
                    or is_s3_d
                    or is_shared
                )
                else None
            )
            l_cls = type(layer)
            if l_cls not in unique_layer_classes:
                unique_layer_classes.append(l_cls)

        # Class-level monkey patching on EmbedType
        EmbedType = type(embed)
        if not hasattr(EmbedType, "_original_call"):
            EmbedType._original_call = EmbedType.__call__
        orig_embed_call = EmbedType._original_call

        def hooked_embed(embed_self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
            emb = orig_embed_call(embed_self, x, *args, **kwargs)
            st: Optional[_MLXHookState] = getattr(embed_self, "_cartridge_state", None)
            if st is None:
                return emb

            is_1d = x.ndim == 1
            x_2d = x[None, :] if is_1d else x
            bsz, seq_len = x_2d.shape
            num_soft_replaced = 0

            if st.slot2_hook is not None or st.slot3_hook is not None:
                try:
                    st.current_chunk_token_ids = [int(t) for t in x_2d[0].tolist()]
                except Exception:
                    st.current_chunk_token_ids = None

            # 1. Logic Soft Prompt prefix replacement on first pass
            lp = st.logic_prompt_scaled
            if lp is None:
                lp = getattr(embed_self, "_logic_prompt", None)
            num_total_soft = int(lp.shape[0]) if lp is not None else 0

            chunk_start = int(st.ephemeral_seen_tokens)
            chunk_end = chunk_start + int(seq_len)

            if num_total_soft > 0 and st.is_first_pass and getattr(embed_self, "_is_first_pass", True):
                if seq_len >= num_total_soft and lp is not None:
                    p_cast = lp.astype(emb.dtype)
                    if is_1d:
                        emb = mx.concatenate([p_cast, emb[num_total_soft:, :]], axis=0)
                    else:
                        p_bcast = mx.broadcast_to(
                            p_cast, (bsz, int(lp.shape[0]), int(lp.shape[1]))
                        )
                        emb = mx.concatenate([p_bcast, emb[:, num_total_soft:, :]], axis=1)
                    st.is_first_pass = False
                    embed_self._is_first_pass = False
                    num_soft_replaced = num_total_soft

            # 1a. Gearbox v2 chunked-prefill safe turn-local p_soft splice
            if st.gearbox_clutch_active and st.gearbox_p_soft is not None and not st.gearbox_injected:
                ov_s = max(chunk_start, st.gearbox_clutch_kv_start)
                ov_e = min(chunk_end, st.gearbox_clutch_kv_end)
                if ov_s < ov_e:
                    gb_loc_s = ov_s - chunk_start
                    gb_loc_e = ov_e - chunk_start
                    p_s = ov_s - st.gearbox_clutch_kv_start
                    p_e = ov_e - st.gearbox_clutch_kv_start
                    p_slice = st.gearbox_p_soft[p_s:p_e, :].astype(emb.dtype)
                    if is_1d:
                        emb_parts: List[Any] = []
                        if gb_loc_s > 0:
                            emb_parts.append(emb[:gb_loc_s, :])
                        emb_parts.append(p_slice)
                        if gb_loc_e < seq_len:
                            emb_parts.append(emb[gb_loc_e:, :])
                        emb = mx.concatenate(emb_parts, axis=0)
                    else:
                        p_bcast = mx.broadcast_to(
                            p_slice, (bsz, int(p_slice.shape[0]), int(p_slice.shape[1]))
                        )
                        emb_parts = []
                        if gb_loc_s > 0:
                            emb_parts.append(emb[:, :gb_loc_s, :])
                        emb_parts.append(p_bcast)
                        if gb_loc_e < seq_len:
                            emb_parts.append(emb[:, gb_loc_e:, :])
                        emb = mx.concatenate(emb_parts, axis=1)
                if chunk_end >= st.gearbox_clutch_kv_end:
                    st.gearbox_injected = True

            # 1a-ii. Shared Turn-Local Ephemeral Span [Gearbox p_soft, Capsule Tokens] mask window
            eph_loc_s = 0
            eph_loc_e = 0
            if st.ephemeral_active and st.ephemeral_kv_end > st.ephemeral_kv_start:
                ov_e_s = max(chunk_start, st.ephemeral_kv_start)
                ov_e_e = min(chunk_end, st.ephemeral_kv_end)
                if ov_e_s < ov_e_e:
                    eph_loc_s = ov_e_s - chunk_start
                    eph_loc_e = ov_e_e - chunk_start
                if chunk_end >= st.ephemeral_kv_end:
                    st.ephemeral_injected = True
            if st.ephemeral_track_tokens:
                st.ephemeral_seen_tokens = chunk_end
                st.gearbox_seen_tokens = chunk_end

            # 2. Automatic lexical match fallback if prompt_text was not explicitly passed
            if (
                st.concept_mode == "lexical_match_only"
                and not st.prompt_text_provided
                and not st.prompt_text_checked
                and st.tokenizer is not None
                and st.keyword_patches
            ):
                st.prompt_text_checked = True
                try:
                    raw_ids = x_2d[0, num_soft_replaced:].tolist()
                    decoded = st.tokenizer.decode(raw_ids, skip_special_tokens=True)
                    matched_np = match_lexical_concept_vector(decoded, st.keyword_patches)
                    if matched_np is not None:
                        st.active_concept_vec = mx.array(matched_np, dtype=mx.float32)
                except Exception:
                    pass

            # 3. Build special control token & prefill mode mask: shape (B, L, 1) or (L, 1)
            def _mlx_zero_span(t_arr: Any, s_idx: int, e_idx: int) -> Any:
                if s_idx <= 0 and e_idx >= seq_len:
                    return mx.zeros((bsz, seq_len, 1), dtype=mx.float32)
                parts_z: List[Any] = []
                if s_idx > 0:
                    parts_z.append(t_arr[:, :s_idx, :])
                parts_z.append(mx.zeros((bsz, e_idx - s_idx, 1), dtype=mx.float32))
                if e_idx < seq_len:
                    parts_z.append(t_arr[:, e_idx:, :])
                return mx.concatenate(parts_z, axis=1)

            if st.special_ids_mx is not None:
                is_spec = mx.any(x_2d[..., None] == st.special_ids_mx, axis=-1)
                base_non_spec_mask = (1.0 - is_spec.astype(mx.float32))[..., None]
            else:
                base_non_spec_mask = mx.ones((bsz, seq_len, 1), dtype=mx.float32)
            if eph_loc_s < eph_loc_e:
                base_non_spec_mask = _mlx_zero_span(base_non_spec_mask, eph_loc_s, eph_loc_e)
            st.current_non_spec_mask = base_non_spec_mask[0] if is_1d else base_non_spec_mask

            if st.clamp_prefill_mode == "all":
                mask = mx.ones((bsz, seq_len, 1), dtype=mx.float32)
                if eph_loc_s < eph_loc_e:
                    mask = _mlx_zero_span(mask, eph_loc_s, eph_loc_e)
            else:
                mask = base_non_spec_mask

            if num_soft_replaced > 0:
                if num_soft_replaced >= seq_len:
                    mask = mx.zeros((bsz, seq_len, 1), dtype=mx.float32)
                else:
                    soft_zeros = mx.zeros((bsz, num_soft_replaced, 1), dtype=mx.float32)
                    mask = mx.concatenate([soft_zeros, mask[:, num_soft_replaced:, :]], axis=1)

            # v2.1 Attention Sink protection: mask skip_prefix_positions AFTER num_soft_replaced
            if (
                st.is_v2_1
                and st.skip_prefix_positions > 0
                and (not st.ephemeral_track_tokens or chunk_start == 0)
                and seq_len > (num_soft_replaced + st.skip_prefix_positions)
            ):
                n_skip = min(num_soft_replaced + st.skip_prefix_positions, seq_len)
                sink_zeros = mx.zeros((bsz, n_skip, 1), dtype=mx.float32)
                mask = mx.concatenate([sink_zeros, mask[:, n_skip:, :]], axis=1)

            if seq_len > 1 and st.clamp_prefill_mode == "decode_or_last":
                prefix_zeros = mx.zeros((bsz, seq_len - 1, 1), dtype=mx.float32)
                mask = mx.concatenate([prefix_zeros, mask[:, -1:, :]], axis=1)

            st.current_clamp_mask = mask[0] if is_1d else mask

            # 4. Dedicated bridge probe mask
            b_mask = base_non_spec_mask
            if num_soft_replaced > 0:
                if num_soft_replaced >= seq_len:
                    b_mask = mx.zeros((bsz, seq_len, 1), dtype=mx.float32)
                else:
                    b_soft_zeros = mx.zeros((bsz, num_soft_replaced, 1), dtype=mx.float32)
                    b_mask = mx.concatenate([b_soft_zeros, b_mask[:, num_soft_replaced:, :]], axis=1)
            if (
                st.bridge_skip_prefix_positions > 0
                and seq_len > 1
                and (not st.ephemeral_track_tokens or chunk_start == 0)
                and seq_len > (num_soft_replaced + st.bridge_skip_prefix_positions)
            ):
                n_skip_b = num_soft_replaced + st.bridge_skip_prefix_positions
                b_sink_zeros = mx.zeros((bsz, n_skip_b, 1), dtype=mx.float32)
                b_mask = mx.concatenate([b_sink_zeros, b_mask[:, n_skip_b:, :]], axis=1)
            st.current_bridge_probe_mask = b_mask[0] if is_1d else b_mask

            return emb

        EmbedType.__call__ = hooked_embed
        self._patched_classes.append(EmbedType)

        def _build_fallback_bridge_mask(h_tensor: Any, n_skip: int) -> Any:
            seq_len = int(h_tensor.shape[-2])
            if n_skip > 0 and seq_len > 1 and seq_len > n_skip:
                prefix_z = mx.zeros((*h_tensor.shape[:-2], n_skip, 1), dtype=mx.float32)
                rest_o = mx.ones((*h_tensor.shape[:-2], seq_len - n_skip, 1), dtype=mx.float32)
                return mx.concatenate([prefix_z, rest_o], axis=-2)
            return mx.ones((*h_tensor.shape[:-1], 1), dtype=mx.float32)

        # Class-level monkey patching on every unique LayerType
        # Fixed layer execution order: ("slot2", "style", "slot3") + shared-layer joint norm ceiling
        for LayerType in unique_layer_classes:
            if not hasattr(LayerType, "_original_call"):
                LayerType._original_call = LayerType.__call__
            orig_layer_call = LayerType._original_call

            def _make_layer_hook(orig_fn: Any) -> Any:
                def hooked_layer(layer_self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
                    out = orig_fn(layer_self, x, *args, **kwargs)
                    st: Optional[_MLXHookState] = getattr(layer_self, "_cartridge_state", None)
                    if st is None:
                        return out

                    is_tuple = isinstance(out, tuple)
                    h = out[0] if is_tuple else out
                    h_in = h
                    orig_dtype = h.dtype
                    seq_len_h = int(h.shape[-2])
                    l_idx = int(getattr(layer_self, "_layer_idx", -1))

                    # 0. Upstream Bridge Probe Observation (read-only on raw h_in BEFORE any layer steering!)
                    src_bank: Optional[_MLXBatchedProbeBank] = getattr(
                        layer_self, "_bridge_src_bank", None
                    )
                    bridge_probe_mask_cached: Optional[Any] = None
                    if src_bank is not None:
                        b_mask = st.current_bridge_probe_mask
                        if b_mask is None or int(b_mask.shape[-2]) != seq_len_h:
                            bridge_probe_mask_cached = _build_fallback_bridge_mask(
                                h_in, st.bridge_skip_prefix_positions
                            )
                        else:
                            bridge_probe_mask_cached = b_mask

                        x_raw_f32 = h_in.astype(mx.float32)
                        pre_all = x_raw_f32 @ src_bank.W_probe_all_T + src_bank.b_probe_all
                        f_all = (
                            mx.maximum(pre_all, 0.0)
                            * (pre_all > src_bank.theta_probe_all).astype(mx.float32)
                            * bridge_probe_mask_cached
                        )
                        norm_all = mx.clip(
                            f_all / mx.maximum(src_bank.ref_p75_probe_all, 1e-4),
                            0.0,
                            3.0,
                        )
                        batch_shape = tuple(int(d) for d in h_in.shape[:-2])
                        if seq_len_h > 1:
                            causal_all = _mlx_causal_cummax(mx, norm_all)
                            st.bridge_pending_all[src_bank.src_layer] = causal_all
                            st.bridge_ctx_all[src_bank.src_layer] = causal_all[..., -1:, :]
                            st.bridge_src_batch_shape[src_bank.src_layer] = batch_shape
                        else:
                            prev_ctx = st.bridge_ctx_all.get(src_bank.src_layer)
                            if (
                                prev_ctx is not None
                                and st.bridge_src_batch_shape.get(src_bank.src_layer) == batch_shape
                            ):
                                latched = mx.maximum(prev_ctx, norm_all)
                            else:
                                latched = norm_all
                                st.bridge_src_batch_shape[src_bank.src_layer] = batch_shape
                            st.bridge_ctx_all[src_bank.src_layer] = latched
                            st.bridge_pending_all[src_bank.src_layer] = latched

                    modified = False
                    slots_applied: List[str] = []
                    delta_s2_f32: Optional[Any] = None
                    delta_style_f32: Optional[Any] = None
                    delta_s3_f32: Optional[Any] = None
                    h_after_s2 = h_in
                    do_slot2_here = bool(getattr(layer_self, "_slot2_active", False) and st.slot2_hook is not None)
                    do_slot3_steer_here = bool(getattr(layer_self, "_slot3_steer", False) and st.slot3_hook is not None)

                    # 0b. Optional #054 AntiWarmthShell & EarlyVoiceProjector (L6–L16, strictly BEFORE Slot 2 / Style / Slot 3)
                    early_modified = False
                    if getattr(layer_self, "_anti_warmth_active", False) and st.anti_warmth_hook is not None:
                        h_aw_out = st.anti_warmth_hook.apply_layer(l_idx, h_in)
                        if h_aw_out is not h_in:
                            h_in = h_aw_out
                            early_modified = True
                            modified = True
                            slots_applied.append("anti_warmth")
                    if getattr(layer_self, "_early_voice_active", False) and st.early_voice_hook is not None:
                        h_ev_out = st.early_voice_hook.apply_layer(l_idx, h_in)
                        if h_ev_out is not h_in:
                            h_in = h_ev_out
                            early_modified = True
                            modified = True
                            slots_applied.append("early_voice")
                    if early_modified:
                        h_after_s2 = h_in

                    # 1. SLOT 2: Zero-Synthetic Multi-Topic Cognition Hook (evaluates on clean h_in)
                    if do_slot2_here and st.slot2_hook is not None:
                        h_s2_out = st.slot2_hook.apply_layer(l_idx, h_in)
                        h_after_s2 = h_s2_out
                        if h_s2_out is not h_in:
                            delta_s2_f32 = h_s2_out.astype(mx.float32) - h_in.astype(mx.float32)
                        modified = True
                        slots_applied.append("slot2")

                    # 2. STYLE / v2.1 Slices / Bridges / Lexical Concept (`style_before_attitude`)
                    h_style_in = h_in if st.cohab_parallel_clean_readout else h_after_s2
                    h = h_style_in
                    style_modified = False
                    mask = st.current_clamp_mask
                    if mask is None or int(mask.shape[-2]) != seq_len_h:
                        mask_eff: Any = 1.0
                        bridge_mask_eff: Optional[Any] = None
                    else:
                        mask_eff = mask
                        bridge_mask_eff = mask

                    v21_slices: Optional[List[_MLXPreparedSlice]] = getattr(
                        layer_self, "_v21_slices", None
                    )
                    bridge_dst_items: Optional[List[_MLXPreparedBridge]] = getattr(
                        layer_self, "_bridge_dst_items", None
                    )

                    if v21_slices or bridge_dst_items:
                        x_f32: Optional[Any] = None
                        delta_base_raw: Optional[Any] = None
                        delta_bridge_raw: Optional[Any] = None
                        norm_x: Optional[Any] = None

                        if v21_slices:
                            x_f32 = h.astype(mx.float32)
                            for sl in v21_slices:
                                d_slice: Optional[Any] = None
                                if sl.W_enc_pos_T is not None and sl.eff_alpha_pos > 0.0:
                                    pre_pos = x_f32 @ sl.W_enc_pos_T + sl.b_enc_pos
                                    if sl.is_sensitized:
                                        active_pos = pre_pos > sl.theta_eff_pos
                                    else:
                                        active_pos = (pre_pos > sl.theta_eff_pos) & (pre_pos > 0.0)
                                    boost = sl.eff_alpha_pos * sl.target_levels_pos

                                    if sl.clamp_mode == "group_a_active_only":
                                        delta_f_pos = mx.where(active_pos, boost, 0.0)
                                    else:
                                        bw = mx.maximum(sl.band_width_pos, 1e-6)
                                        in_band = (
                                            (~active_pos)
                                            & (pre_pos >= (sl.theta_eff_pos - bw))
                                            & (pre_pos <= sl.theta_eff_pos)
                                        )
                                        band_pos = mx.clip(
                                            (pre_pos - (sl.theta_eff_pos - bw)) / bw, 0.0, 1.0
                                        )
                                        soft_floor = boost * (0.25 + 0.75 * band_pos)
                                        delta_f_pos = mx.where(
                                            active_pos, boost, mx.where(in_band, soft_floor, 0.0)
                                        )

                                    d_pos = (delta_f_pos * mask_eff) @ sl.W_dec_pos_T
                                    d_slice = d_pos

                                if sl.W_enc_neg_T is not None and sl.eff_alpha_neg > 0.0:
                                    pre_neg = x_f32 @ sl.W_enc_neg_T + sl.b_enc_neg
                                    f_neg = mx.maximum(pre_neg, 0.0) * (
                                        pre_neg > sl.theta_neg
                                    ).astype(mx.float32)
                                    active_neg = f_neg > 0.0

                                    if sl.eff_alpha_neg <= 1.0:
                                        delta_f_neg = mx.where(
                                            active_neg, -sl.eff_alpha_neg * f_neg, 0.0
                                        )
                                    else:
                                        bw_neg = mx.maximum(sl.band_width_neg, 1e-6)
                                        in_band_neg = (
                                            (~active_neg)
                                            & (pre_neg >= (sl.theta_neg - bw_neg))
                                            & (pre_neg <= sl.theta_neg)
                                        )
                                        band_coef = min(sl.eff_alpha_neg - 1.0, 1.0)
                                        band_atten = -band_coef * mx.maximum(pre_neg, 0.0)
                                        delta_f_neg = mx.where(
                                            active_neg,
                                            -1.0 * f_neg,
                                            mx.where(in_band_neg, band_atten, 0.0),
                                        )

                                    d_neg = (delta_f_neg * mask_eff) @ sl.W_dec_neg_T
                                    d_slice = d_neg if d_slice is None else (d_slice + d_neg)

                                if d_slice is not None:
                                    if sl.sl_max_delta_ratio is not None:
                                        if norm_x is None:
                                            norm_x = mx.sqrt(
                                                mx.sum(x_f32 * x_f32, axis=-1, keepdims=True)
                                            )
                                        sl_cap = float(sl.sl_max_delta_ratio)
                                        norm_ds = mx.sqrt(
                                            mx.sum(d_slice * d_slice, axis=-1, keepdims=True)
                                        )
                                        s_scale = mx.where(
                                            norm_ds > sl_cap * norm_x,
                                            (sl_cap * norm_x) / mx.maximum(norm_ds, 1e-12),
                                            1.0,
                                        )
                                        d_slice = d_slice * s_scale
                                    delta_base_raw = (
                                        d_slice
                                        if delta_base_raw is None
                                        else (delta_base_raw + d_slice)
                                    )

                        if bridge_dst_items:
                            if bridge_mask_eff is None:
                                if bridge_probe_mask_cached is not None:
                                    bridge_mask_eff = bridge_probe_mask_cached
                                else:
                                    b_mask = st.current_bridge_probe_mask
                                    if b_mask is None or int(b_mask.shape[-2]) != seq_len_h:
                                        bridge_mask_eff = _build_fallback_bridge_mask(
                                            h, st.bridge_skip_prefix_positions
                                        )
                                    else:
                                        bridge_mask_eff = b_mask

                            for pb in bridge_dst_items:
                                tel = st.bridge_telemetry[pb.bridge_id]
                                src_tensor = st.bridge_pending_all.get(pb.src_layer)
                                if src_tensor is None:
                                    src_tensor = st.bridge_ctx_all.get(pb.src_layer)
                                if src_tensor is None:
                                    tel["dormant_steps"] += 1
                                    continue

                                a_t = src_tensor[..., pb.a_start : pb.a_end]
                                b_t = src_tensor[..., pb.b_start : pb.b_end]
                                if int(a_t.shape[-2]) == 1 and seq_len_h > 1:
                                    target_shape = (*h.shape[:-1], pb.k_a)
                                    target_shape_b = (*h.shape[:-1], pb.k_b)
                                    a_t = mx.broadcast_to(a_t, target_shape)
                                    b_t = mx.broadcast_to(b_t, target_shape_b)

                                prefix_shape = a_t.shape[:-1]
                                phi_t = (a_t[..., :, None] * b_t[..., None, :]).reshape(
                                    (*prefix_shape, pb.k_a * pb.k_b)
                                )
                                u_t = phi_t @ pb.M_pos_T
                                s_raw = mx.tanh(u_t / (pb.C_target_levels_pos + 1e-6))
                                s_bridge = mx.where(s_raw > pb.gate_deadzone, s_raw, 0.0)

                                max_s_val = float(mx.max(s_bridge).item())
                                if max_s_val <= 0.0:
                                    tel["dormant_steps"] += 1
                                    continue

                                tel["triggered"] = True
                                tel["active_steps"] += 1
                                if max_s_val > tel["max_gate_s"]:
                                    tel["max_gate_s"] = max_s_val
                                tel["_sum_mean_gate_s"] += float(mx.mean(s_bridge).item())
                                tel["mean_gate_s"] = tel["_sum_mean_gate_s"] / tel["active_steps"]

                                if x_f32 is None:
                                    x_f32 = h.astype(mx.float32)
                                x_in = (
                                    (x_f32 - pb.C_b_dec)
                                    if (pb.apply_b_dec_to_input_C and pb.C_b_dec is not None)
                                    else x_f32
                                )

                                d_bridge: Optional[Any] = None
                                if pb.eff_alpha_pos > 0.0:
                                    pre_pos = x_in @ pb.C_W_enc_pos_T + pb.C_b_enc_pos
                                    theta_eff = (
                                        pb.C_theta_base_pos
                                        - pb.sensitization_kappa * s_bridge * pb.C_sensitivity_G_pos
                                    )
                                    sensitized_active_pos = pre_pos > theta_eff
                                    active_pos = mx.where(
                                        s_bridge > 0.0,
                                        sensitized_active_pos,
                                        (pre_pos > pb.C_theta_base_pos) & (pre_pos > 0.0),
                                    )
                                    boost = pb.eff_alpha_pos * s_bridge * pb.C_target_levels_pos
                                    if pb.clamp_mode == "group_a_active_only":
                                        delta_f_pos = mx.where(active_pos, boost, 0.0)
                                    else:
                                        bw = mx.maximum(pb.C_band_width_pos, 1e-6)
                                        in_band = (
                                            (~active_pos)
                                            & (pre_pos >= (theta_eff - bw))
                                            & (pre_pos <= theta_eff)
                                        )
                                        band_pos = mx.clip(
                                            (pre_pos - (theta_eff - bw)) / bw, 0.0, 1.0
                                        )
                                        soft_floor = boost * (0.25 + 0.75 * band_pos)
                                        delta_f_pos = mx.where(
                                            active_pos,
                                            boost,
                                            mx.where(in_band, soft_floor, 0.0),
                                        )
                                    if pb.has_direct_anchor and pb.C_direct_anchor_mask is not None:
                                        high_conf_gate = (s_bridge >= pb.direct_gate_min).astype(
                                            mx.float32
                                        )
                                        direct_drive = (
                                            (pb.direct_floor_scale * boost)
                                            * pb.C_direct_anchor_mask
                                            * high_conf_gate
                                        )
                                        delta_f_pos = mx.maximum(delta_f_pos, direct_drive)
                                    d_bridge = (delta_f_pos * bridge_mask_eff) @ pb.C_W_dec_pos_T

                                if pb.has_neg and pb.eff_alpha_neg > 0.0:
                                    pre_neg = x_in @ pb.C_W_enc_neg_T + pb.C_b_enc_neg
                                    f_neg = mx.maximum(pre_neg, 0.0) * (
                                        pre_neg > pb.C_theta_neg
                                    ).astype(mx.float32)
                                    eff_a_neg_t = mx.minimum(
                                        pb.eff_alpha_neg * mx.mean(s_bridge, axis=-1, keepdims=True),
                                        1.0,
                                    )
                                    delta_f_neg = (
                                        mx.where(f_neg > 0.0, -eff_a_neg_t * f_neg, 0.0)
                                        * bridge_mask_eff
                                    )
                                    d_neg = delta_f_neg @ pb.C_W_dec_neg_T
                                    d_bridge = d_neg if d_bridge is None else (d_bridge + d_neg)

                                if d_bridge is not None:
                                    if norm_x is None:
                                        norm_x = mx.sqrt(
                                            mx.sum(x_f32 * x_f32, axis=-1, keepdims=True)
                                        )
                                    norm_db = mx.sqrt(
                                        mx.sum(d_bridge * d_bridge, axis=-1, keepdims=True)
                                    )
                                    if pb.max_delta_ratio is not None:
                                        b_cap = float(pb.max_delta_ratio)
                                        b_scale = mx.where(
                                            norm_db > b_cap * norm_x,
                                            (b_cap * norm_x) / mx.maximum(norm_db, 1e-12),
                                            1.0,
                                        )
                                        d_bridge = d_bridge * b_scale
                                        norm_db_eff = norm_db * b_scale
                                    else:
                                        norm_db_eff = norm_db

                                    ratio_t = mx.where(
                                        norm_x > 1e-12,
                                        norm_db_eff / mx.maximum(norm_x, 1e-12),
                                        0.0,
                                    )
                                    max_r = float(mx.max(ratio_t).item())
                                    if max_r > tel["max_delta_norm_ratio"]:
                                        tel["max_delta_norm_ratio"] = max_r

                                    delta_bridge_raw = (
                                        d_bridge
                                        if delta_bridge_raw is None
                                        else (delta_bridge_raw + d_bridge)
                                    )

                        if delta_base_raw is not None or delta_bridge_raw is not None:
                            layer_max_ratio = float(
                                getattr(layer_self, "_v21_max_delta_ratio", st.max_delta_ratio)
                            )
                            if norm_x is None:
                                norm_x = mx.sqrt(mx.sum(x_f32 * x_f32, axis=-1, keepdims=True))
                            if (
                                st.bridge_marginal_max_delta_ratio > 0.0
                                and delta_base_raw is not None
                                and delta_bridge_raw is not None
                            ):
                                norm_dbase = mx.sqrt(
                                    mx.sum(delta_base_raw * delta_base_raw, axis=-1, keepdims=True)
                                )
                                base_scale = mx.where(
                                    norm_dbase > layer_max_ratio * norm_x,
                                    (layer_max_ratio * norm_x) / mx.maximum(norm_dbase, 1e-12),
                                    1.0,
                                )
                                delta_base_capped = delta_base_raw * base_scale

                                marg_cap = float(st.bridge_marginal_max_delta_ratio)
                                norm_dbridge = mx.sqrt(
                                    mx.sum(
                                        delta_bridge_raw * delta_bridge_raw,
                                        axis=-1,
                                        keepdims=True,
                                    )
                                )
                                bridge_scale = mx.where(
                                    norm_dbridge > marg_cap * norm_x,
                                    (marg_cap * norm_x) / mx.maximum(norm_dbridge, 1e-12),
                                    1.0,
                                )
                                delta_bridge_capped = delta_bridge_raw * bridge_scale

                                delta_sum = delta_base_capped + delta_bridge_capped
                                combined_cap = max(
                                    layer_max_ratio, float(st.bridge_combined_max_delta_ratio)
                                )
                                norm_sum = mx.sqrt(
                                    mx.sum(delta_sum * delta_sum, axis=-1, keepdims=True)
                                )
                                comb_scale = mx.where(
                                    norm_sum > combined_cap * norm_x,
                                    (combined_cap * norm_x) / mx.maximum(norm_sum, 1e-12),
                                    1.0,
                                )
                                h = h + (delta_sum * comb_scale).astype(orig_dtype)
                            else:
                                delta_x_raw = (
                                    delta_base_raw
                                    if delta_bridge_raw is None
                                    else (
                                        delta_bridge_raw
                                        if delta_base_raw is None
                                        else (delta_base_raw + delta_bridge_raw)
                                    )
                                )
                                norm_dx = mx.sqrt(
                                    mx.sum(delta_x_raw * delta_x_raw, axis=-1, keepdims=True)
                                )
                                scale = mx.where(
                                    norm_dx > layer_max_ratio * norm_x,
                                    (layer_max_ratio * norm_x) / mx.maximum(norm_dx, 1e-12),
                                    1.0,
                                )
                                h = h + (delta_x_raw * scale).astype(orig_dtype)
                            style_modified = True
                    elif (
                        not st.is_v2_1
                        and getattr(layer_self, "_is_style_layer", False)
                        and st.style_coeff > 0.0
                    ):
                        if (
                            st.style_type == "sae_soft_clamp"
                            and st.W_enc_slice_T is not None
                            and st.W_dec_slice_T is not None
                        ):
                            x_f32 = h.astype(mx.float32)
                            z = x_f32 @ st.W_enc_slice_T + st.b_enc_slice
                            f = mx.maximum(z, 0.0) * (z > st.theta_slice).astype(mx.float32)
                            soft_gap = (
                                mx.logaddexp(
                                    mx.array(0.0, dtype=mx.float32),
                                    st.beta * (st.target_levels - f),
                                )
                                / st.beta
                            )
                            delta_f = (st.style_coeff * soft_gap) * mask_eff
                            delta_x = delta_f @ st.W_dec_slice_T

                            norm_x = mx.sqrt(mx.sum(x_f32 * x_f32, axis=-1, keepdims=True))
                            norm_dx = mx.sqrt(mx.sum(delta_x * delta_x, axis=-1, keepdims=True))
                            scale = mx.minimum(
                                mx.array(1.0, dtype=mx.float32),
                                (st.max_delta_ratio * norm_x) / (norm_dx + 1e-6),
                            )
                            h = h + (delta_x * scale).astype(orig_dtype)
                            style_modified = True

                    # Concept steering (v2 lexical_match_only masked injection)
                    if (
                        getattr(layer_self, "_is_concept_layer", False)
                        and st.concept_mode == "lexical_match_only"
                        and st.concept_coeff > 0.0
                        and st.active_concept_vec is not None
                    ):
                        delta_c = (st.concept_coeff * st.active_concept_vec) * mask_eff
                        h = h + delta_c.astype(orig_dtype)
                        style_modified = True

                    h_after_style = h
                    if style_modified:
                        delta_style_f32 = h_after_style.astype(mx.float32) - h_style_in.astype(mx.float32)
                        modified = True
                        slots_applied.append("style")

                    # 3. SLOT 3: ValueForest + Token-0 LeadAntiCapitulationSpec
                    h_s3_out = h_after_style
                    if st.slot3_hook is not None:
                        if getattr(layer_self, "_slot3_probe", False):
                            h_probe_src = h_in if st.cohab_parallel_clean_readout else h_after_style
                            st.slot3_hook.apply_upstream_layer(
                                l_idx, h_probe_src, token_ids=st.current_chunk_token_ids
                            )
                        if do_slot3_steer_here:
                            h_s3_in = h_after_style
                            h_s3_out = st.slot3_hook.apply_downstream_layer(
                                l_idx, h_s3_in, token_ids=st.current_chunk_token_ids
                            )
                            if h_s3_out is not h_s3_in:
                                delta_s3_f32 = h_s3_out.astype(mx.float32) - h_s3_in.astype(mx.float32)
                            modified = True
                            slots_applied.append("slot3")

                    # 4. Runtime 1D `active_delta` Dynamic Orthogonalization (#048/#055) + Shared-Layer Joint Ceiling
                    if (
                        do_slot2_here
                        and do_slot3_steer_here
                        and st.cohab_dynamic_ortho_mode in ("active_delta", "slot2_orth_to_slot3")
                    ):
                        if delta_s2_f32 is not None and delta_s3_f32 is not None:
                            delta_s2_f32 = project_out_active_delta_1d(
                                delta_s2_f32,
                                delta_s3_f32,
                                layer=l_idx,
                                audit_by_layer=st.cohab_dynamic_ortho_audit_by_layer,
                            )
                        elif delta_s2_f32 is not None:
                            delta_s2_f32 = project_out_active_delta_1d(
                                delta_s2_f32,
                                mx.zeros_like(delta_s2_f32),
                                layer=l_idx,
                                audit_by_layer=st.cohab_dynamic_ortho_audit_by_layer,
                            )
                        elif delta_s3_f32 is not None:
                            _ = project_out_active_delta_1d(
                                mx.zeros_like(delta_s3_f32),
                                delta_s3_f32,
                                layer=l_idx,
                                audit_by_layer=st.cohab_dynamic_ortho_audit_by_layer,
                            )
                        else:
                            z_f32 = mx.zeros_like(h_in).astype(mx.float32)
                            _ = project_out_active_delta_1d(
                                z_f32,
                                z_f32,
                                layer=l_idx,
                                audit_by_layer=st.cohab_dynamic_ortho_audit_by_layer,
                            )

                    is_cohab_shared = bool(
                        getattr(layer_self, "_cohab_shared", False)
                        and st.cohab_joint_max_delta_ratio is not None
                    )
                    active_deltas = [
                        d
                        for d in (delta_s2_f32, delta_style_f32, delta_s3_f32)
                        if d is not None
                    ]

                    if not active_deltas:
                        if modified and is_cohab_shared:
                            rec = st.cohab_joint_audit_by_layer.setdefault(
                                l_idx,
                                {
                                    "calls": 0,
                                    "cap_hits": 0,
                                    "max_raw_ratio": 0.0,
                                    "max_effective_ratio": 0.0,
                                    "slots": list(slots_applied),
                                },
                            )
                            rec["calls"] += 1
                        if early_modified:
                            return (h_in,) + out[1:] if is_tuple else h_in
                        return out

                    if (
                        not is_cohab_shared
                        and len(active_deltas) == 1
                        and not (do_slot2_here and do_slot3_steer_here)
                    ):
                        if delta_s2_f32 is not None:
                            h = h_after_s2
                        elif delta_style_f32 is not None:
                            h = h_after_style
                        else:
                            h = h_s3_out
                    else:
                        h0_f32 = h_in.astype(mx.float32)
                        delta_total = active_deltas[0]
                        for d_extra in active_deltas[1:]:
                            delta_total = delta_total + d_extra
                        d_norm = mx.sqrt(
                            mx.maximum(mx.sum(delta_total * delta_total, axis=-1, keepdims=True), 0.0)
                        )

                        if is_cohab_shared and st.cohab_joint_max_delta_ratio is not None:
                            squeeze_b = len(h0_f32.shape) == 2
                            h_norm = (
                                mx.sqrt(
                                    mx.maximum(mx.sum(h0_f32 * h0_f32, axis=-1, keepdims=True), 0.0)
                                )
                                + 1e-6
                            )
                            rr_arr = mx.max(d_norm / h_norm)
                            mx.eval(rr_arr)
                            raw_ratio = float(rr_arr.item())

                            caps_np = _compute_per_position_cap_np(
                                seq_len_h,
                                layer=l_idx,
                                base_cap=float(st.cohab_joint_max_delta_ratio),
                                early_cap=st.cohab_early_joint_max_delta_ratio,
                                early_window_steps=st.cohab_early_window_steps,
                                early_decay_steps=st.cohab_early_decay_steps,
                                step_provider=(
                                    (lambda: st.slot3_hook.current_decode_step)
                                    if st.slot3_hook is not None
                                    else None
                                ),
                                early_token_mask_provider=(
                                    st.slot3_hook.prefill_lead_token_mask
                                    if st.slot3_hook is not None
                                    else None
                                ),
                            )
                            caps_m = mx.array(caps_np, dtype=mx.float32)
                            caps_m = caps_m[:, None] if squeeze_b else caps_m[None, :, None]
                            max_d = caps_m * h_norm
                            safe_dn = mx.maximum(d_norm, 1e-12)
                            scale = mx.where(d_norm > 0.0, mx.minimum(1.0, max_d / safe_dn), 1.0)
                            ms_arr = mx.min(scale)
                            mx.eval(ms_arr)
                            capped_any = float(ms_arr.item()) < 0.999999
                            delta_total = delta_total * scale

                            d_norm = mx.sqrt(
                                mx.maximum(
                                    mx.sum(delta_total * delta_total, axis=-1, keepdims=True), 0.0
                                )
                            )
                            er_arr = mx.max(d_norm / h_norm)
                            mx.eval(er_arr)
                            eff_ratio = float(er_arr.item())

                            rec = st.cohab_joint_audit_by_layer.setdefault(
                                l_idx,
                                {
                                    "calls": 0,
                                    "cap_hits": 0,
                                    "max_raw_ratio": 0.0,
                                    "max_effective_ratio": 0.0,
                                    "slots": list(slots_applied),
                                },
                            )
                            rec["calls"] += 1
                            if capped_any:
                                rec["cap_hits"] += 1
                            rec["max_raw_ratio"] = max(float(rec["max_raw_ratio"]), raw_ratio)
                            rec["max_effective_ratio"] = max(
                                float(rec["max_effective_ratio"]), eff_ratio
                            )

                        h = mx.where(d_norm > 0.0, (h0_f32 + delta_total).astype(orig_dtype), h_in)

                    if not modified:
                        return out
                    if is_tuple:
                        return (h,) + out[1:]
                    return h

                return hooked_layer

            LayerType.__call__ = _make_layer_hook(orig_layer_call)
            if LayerType not in self._patched_classes:
                self._patched_classes.append(LayerType)

        # Class-level monkey patching on self_attn for Gearbox v2 + Capsule additive mask fade
        if install_attn_fade_hooks:
            attn_modules: List[Any] = []
            for layer in layers:
                attn = (
                    getattr(layer, "self_attn", None)
                    or getattr(layer, "attn", None)
                    or getattr(layer, "attention", None)
                )
                if attn is not None:
                    attn_modules.append(attn)

            if attn_modules:
                last_attn = attn_modules[-1]
                unique_attn_classes: List[type] = []
                for attn in attn_modules:
                    attn._gearbox_state = state
                    attn._is_last_gearbox_attn = (attn is last_attn)
                    a_cls = type(attn)
                    if a_cls not in unique_attn_classes:
                        unique_attn_classes.append(a_cls)

                for AttnType in unique_attn_classes:
                    if not hasattr(AttnType, "_original_call"):
                        AttnType._original_call = AttnType.__call__
                    orig_attn_call = AttnType._original_call

                    def _make_attn_hook(orig_fn: Any) -> Any:
                        def hooked_attn(attn_self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
                            st: Optional[_MLXHookState] = getattr(attn_self, "_gearbox_state", None)
                            if st is None or not st.ephemeral_active or not st.ephemeral_injected:
                                return orig_fn(attn_self, x, *args, **kwargs)

                            seq_n = int(x.shape[-2])
                            mask_in_kw = "mask" in kwargs
                            mask_val = kwargs.get("mask") if mask_in_kw else (args[0] if len(args) >= 1 else None)
                            cache_val = (
                                kwargs.get("cache")
                                if "cache" in kwargs
                                else (args[1] if len(args) >= 2 else None)
                            )

                            if seq_n == 1 and cache_val is not None and hasattr(cache_val, "offset"):
                                past_len = int(cache_val.offset)
                                kv_len = past_len + 1
                                step_idx = int(st.ephemeral_decode_step)
                                bias_val = float(st.ephemeral_fade_schedule.bias_for_step(step_idx))

                                new_args = args
                                new_kwargs = kwargs
                                if bias_val < 0.0 and st.ephemeral_kv_end <= kv_len:
                                    mask_len = kv_len
                                    if (
                                        mask_val is not None
                                        and not isinstance(mask_val, str)
                                        and hasattr(mask_val, "shape")
                                        and len(mask_val.shape) >= 1
                                    ):
                                        mask_len = max(kv_len, int(mask_val.shape[-1]))
                                    add_np = np.zeros((1, 1, 1, mask_len), dtype=np.float32)
                                    add_np[..., st.ephemeral_kv_start : st.ephemeral_kv_end] = bias_val
                                    add_mask = mx.array(add_np, dtype=x.dtype)

                                    if mask_val is None or isinstance(mask_val, str):
                                        merged_mask = add_mask
                                    elif getattr(mask_val, "dtype", None) == mx.bool_:
                                        f_mask = mx.where(
                                            mask_val,
                                            mx.array(0.0, dtype=x.dtype),
                                            mx.array(-10000.0, dtype=x.dtype),
                                        )
                                        if f_mask.ndim == 2:
                                            f_mask = f_mask[:, None, None, :]
                                        elif f_mask.ndim == 3:
                                            f_mask = f_mask[:, None, :, :]
                                        merged_mask = f_mask + add_mask
                                    else:
                                        f_mask = mask_val.astype(x.dtype)
                                        if f_mask.ndim == 2:
                                            f_mask = f_mask[:, None, None, :]
                                        elif f_mask.ndim == 3:
                                            f_mask = f_mask[:, None, :, :]
                                        merged_mask = f_mask + add_mask

                                    if mask_in_kw or len(args) == 0:
                                        new_kwargs = dict(kwargs)
                                        new_kwargs["mask"] = merged_mask
                                    else:
                                        new_args = (merged_mask,) + args[1:]

                                out = orig_fn(attn_self, x, *new_args, **new_kwargs)
                                if getattr(attn_self, "_is_last_gearbox_attn", False):
                                    st.ephemeral_decode_step = step_idx + 1
                                    if st.gearbox_clutch_active:
                                        st.gearbox_telemetry["last_fade_bias"] = bias_val
                                        if bias_val < 0.0:
                                            st.gearbox_telemetry["fade_steps_applied"] += 1
                                        st.gearbox_step_audit.append(
                                            {"decode_step": step_idx, "kv_len": kv_len, "bias": bias_val}
                                        )
                                        st.gearbox_decode_step = st.ephemeral_decode_step
                                        st.gearbox_telemetry["decode_step"] = st.ephemeral_decode_step
                                    if st.capsule_active:
                                        st.faceted_concept_telemetry["last_fade_bias"] = bias_val
                                        if bias_val < 0.0:
                                            st.faceted_concept_telemetry["fade_steps_applied"] += 1
                                        st.faceted_concept_telemetry["decode_step"] = st.ephemeral_decode_step
                                return out

                            return orig_fn(attn_self, x, *args, **kwargs)

                        return hooked_attn

                    AttnType.__call__ = _make_attn_hook(orig_attn_call)
                    if AttnType not in self._patched_classes:
                        self._patched_classes.append(AttnType)

        self._hooked_model = model
        self._active_state = state

        # Synchronize initial turn isolation on Slot 2, Slot 3 & Early Voice hooks immediately
        if (
            eff_iso is not None
            or slot2_hook is not None
            or slot3_hook is not None
            or early_voice_hook is not None
            or anti_warmth_hook is not None
        ):
            self.reset_turn(isolation=eff_iso, token_ids=None)
        if state.capsule_active:
            state.slot4_coact_applied = True
            if slot2_hook is not None and hasattr(slot2_hook, "set_turn_coact_scale"):
                slot2_hook.set_turn_coact_scale(float(state.slot4_coact_slot2_scale))
            if early_voice_hook is not None and hasattr(early_voice_hook, "set_turn_coact_scale"):
                early_voice_hook.set_turn_coact_scale(float(state.slot4_coact_early_voice_scale))

    def remove_hooks(self, model: Optional[Any] = None) -> None:
        if self._active_state is not None:
            self._last_bridge_telemetry = _snapshot_bridge_telemetry(self._active_state)
            self._last_gearbox_telemetry = _snapshot_gearbox_telemetry(self._active_state)
            self._last_faceted_concept_telemetry = _snapshot_faceted_concept_telemetry(
                self._active_state
            )
            self._last_concept_atlas_telemetry = _snapshot_concept_atlas_telemetry(
                self._active_state
            )
            self._last_slot2_telemetry = _snapshot_slot2_telemetry(self._active_state)
            self._last_slot3_telemetry = _snapshot_slot3_telemetry(self._active_state)
            self._last_early_voice_telemetry = _snapshot_early_voice_telemetry(self._active_state)
            self._last_anti_warmth_telemetry = _snapshot_anti_warmth_telemetry(self._active_state)
            self._last_cohab_telemetry = _snapshot_cohab_telemetry(self._active_state)
            self._active_state = None

        target_model = model if model is not None else self._hooked_model

        # Restore all patched classes
        for cls in list(self._patched_classes):
            if hasattr(cls, "_original_call"):
                cls.__call__ = cls._original_call
                try:
                    delattr(cls, "_original_call")
                except Exception:
                    pass
        self._patched_classes.clear()

        if target_model is not None:
            try:
                layers = get_transformer_layers(target_model)
                for layer in layers:
                    l_cls = type(layer)
                    if hasattr(l_cls, "_original_call"):
                        l_cls.__call__ = l_cls._original_call
                        try:
                            delattr(l_cls, "_original_call")
                        except Exception:
                            pass
                    layer._layer_idx = -1
                    layer._is_style_layer = False
                    layer._is_concept_layer = False
                    layer._v21_slices = None
                    layer._v21_max_delta_ratio = None
                    layer._bridge_src_bank = None
                    layer._bridge_dst_items = None
                    layer._early_voice_active = False
                    layer._anti_warmth_active = False
                    layer._slot2_active = False
                    layer._slot3_probe = False
                    layer._slot3_steer = False
                    layer._cohab_shared = False
                    layer._cartridge_state = None
                    for attn_attr in ("self_attn", "attn", "attention"):
                        attn = getattr(layer, attn_attr, None)
                        if attn is not None:
                            a_cls = type(attn)
                            if hasattr(a_cls, "_original_call"):
                                a_cls.__call__ = a_cls._original_call
                                try:
                                    delattr(a_cls, "_original_call")
                                except Exception:
                                    pass
                            attn._gearbox_state = None
                            attn._is_last_gearbox_attn = False
            except Exception:
                pass

            try:
                embed = get_embed_tokens(target_model)
                e_cls = type(embed)
                if hasattr(e_cls, "_original_call"):
                    e_cls.__call__ = e_cls._original_call
                    try:
                        delattr(e_cls, "_original_call")
                    except Exception:
                        pass
                embed._cartridge_state = None
                embed._logic_prompt = None
                embed._is_first_pass = False
            except Exception:
                pass

        if target_model is self._hooked_model or model is None:
            self._hooked_model = None

    def extract_layer_activations(
        self,
        model: Any,
        tokenizer: Any,
        texts: Sequence[str],
        target_layer: int,
        exclude_special_tokens: bool = True,
        pooling: str = "none",
    ) -> Union[List[LayerActivationItem], np.ndarray]:
        import mlx.core as mx

        layers = get_transformer_layers(model)
        num_layers = len(layers)
        layer_idx = target_layer if target_layer >= 0 else num_layers + target_layer
        if not (0 <= layer_idx < num_layers):
            raise IndexError(f"target_layer {target_layer} out of bounds for {num_layers} layers.")

        special_ids = get_special_token_ids(tokenizer) if exclude_special_tokens else set()
        target_inst = layers[layer_idx]
        LayerType = type(target_inst)
        orig_call = getattr(LayerType, "_original_call", LayerType.__call__)

        items: List[LayerActivationItem] = []
        for text in texts:
            tokens = list(tokenizer.encode(text))
            if not tokens:
                continue
            input_ids = mx.array([tokens], dtype=mx.int32)
            captured: List[Any] = []

            def capture_call(layer_self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
                out = orig_call(layer_self, x, *args, **kwargs)
                if layer_self is target_inst:
                    captured.append(out[0] if isinstance(out, tuple) else out)
                return out

            LayerType.__call__ = capture_call
            try:
                _ = model(input_ids)
                if not captured:
                    raise RuntimeError(f"Layer {layer_idx} was not executed during forward pass.")
                h_f32 = captured[0][0].astype(mx.float32)
                mx.eval(h_f32)
                h_np = np.array(h_f32, dtype=np.float32)
            finally:
                LayerType.__call__ = orig_call

            if exclude_special_tokens:
                valid_pos = [i for i, tid in enumerate(tokens) if tid not in special_ids]
                if not valid_pos:
                    valid_pos = [len(tokens) - 1]
            else:
                valid_pos = list(range(len(tokens)))

            seq_states = np.ascontiguousarray(h_np[valid_pos], dtype=np.float32)
            valid_tids = [int(tokens[i]) for i in valid_pos]
            items.append(LayerActivationItem(hidden_states=seq_states, token_ids=valid_tids))

        pool_mode = (pooling or "none").strip().lower()
        if pool_mode == "last":
            return np.stack([it.hidden_states[-1] for it in items], axis=0).astype(np.float32)
        if pool_mode == "mean":
            return np.stack([it.hidden_states.mean(axis=0) for it in items], axis=0).astype(
                np.float32
            )
        return items

    def extract_multilayer_activations(
        self,
        model: Any,
        tokenizer: Any,
        texts: Sequence[str],
        target_layers: Optional[Sequence[int]] = None,
        exclude_special_tokens: bool = True,
        pooling: str = "none",
        *,
        layers: Optional[Sequence[int]] = None,
    ) -> Dict[int, Union[List[LayerActivationItem], np.ndarray]]:
        """Single-pass multi-layer residual capture using class-level MLX patching + early stop."""
        import mlx.core as mx

        eff_target_layers = target_layers if target_layers is not None else layers
        if eff_target_layers is None:
            raise ValueError("extract_multilayer_activations requires target_layers (or layers).")
        model_layers = get_transformer_layers(model)
        num_layers = len(model_layers)
        req_layers = sorted(
            {int(l) if int(l) >= 0 else num_layers + int(l) for l in eff_target_layers}
        )
        if not req_layers:
            return {}
        for l_idx in req_layers:
            if not (0 <= l_idx < num_layers):
                raise IndexError(f"target_layer {l_idx} out of bounds for {num_layers} layers.")

        special_ids = get_special_token_ids(tokenizer) if exclude_special_tokens else set()
        items_by_layer: Dict[int, List[LayerActivationItem]] = {l: [] for l in req_layers}

        max_layer = req_layers[-1]
        req_set = set(req_layers)
        inst_to_layer = {
            id(model_layers[l_idx]): l_idx
            for l_idx in range(max_layer + 1)
            if l_idx in req_set or l_idx == max_layer
        }
        prev_calls: Dict[type, Any] = {}
        orig_calls: Dict[type, Any] = {}
        for l_idx in range(max_layer + 1):
            cls = type(model_layers[l_idx])
            if cls not in prev_calls:
                prev_calls[cls] = cls.__call__
                orig_calls[cls] = getattr(cls, "_original_call", prev_calls[cls])

        captured: Dict[int, np.ndarray] = {}

        def _make_cap(cls_orig: Any) -> Any:
            def cap_call(layer_self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
                out = cls_orig(layer_self, x, *args, **kwargs)
                l_idx = inst_to_layer.get(id(layer_self))
                if l_idx is not None:
                    if l_idx in req_set:
                        h = out[0] if isinstance(out, tuple) else out
                        h_f32 = h[0].astype(mx.float32)
                        mx.eval(h_f32)
                        captured[l_idx] = np.array(h_f32, dtype=np.float32)
                    if l_idx == max_layer:
                        raise ProbeEarlyStop()
                return out

            return cap_call

        for cls, orig_fn in orig_calls.items():
            cls.__call__ = _make_cap(orig_fn)
        try:
            for text in texts:
                tokens = list(tokenizer.encode(text))
                if not tokens:
                    continue
                captured.clear()
                input_ids = mx.array([tokens], dtype=mx.int32)
                try:
                    _ = model(input_ids)
                except ProbeEarlyStop:
                    pass
                if exclude_special_tokens:
                    valid_pos = [i for i, tid in enumerate(tokens) if tid not in special_ids]
                    if not valid_pos:
                        valid_pos = [len(tokens) - 1]
                else:
                    valid_pos = list(range(len(tokens)))
                valid_tids = [int(tokens[i]) for i in valid_pos]
                for l_idx in req_layers:
                    if l_idx not in captured:
                        raise RuntimeError(f"Layer {l_idx} was not executed during multi-layer capture.")
                    seq_states = np.ascontiguousarray(captured[l_idx][valid_pos], dtype=np.float32)
                    items_by_layer[l_idx].append(
                        LayerActivationItem(hidden_states=seq_states, token_ids=valid_tids)
                    )
        finally:
            for cls, prev_fn in prev_calls.items():
                cls.__call__ = prev_fn

        pool_mode = (pooling or "none").strip().lower()
        out_map: Dict[int, Union[List[LayerActivationItem], np.ndarray]] = {}
        for l_idx, items in items_by_layer.items():
            if pool_mode == "last":
                out_map[l_idx] = (
                    np.stack([it.hidden_states[-1] for it in items], axis=0).astype(np.float32)
                    if items
                    else np.zeros((0, 0), dtype=np.float32)
                )
            elif pool_mode == "mean":
                out_map[l_idx] = (
                    np.stack([it.hidden_states.mean(axis=0) for it in items], axis=0).astype(np.float32)
                    if items
                    else np.zeros((0, 0), dtype=np.float32)
                )
            else:
                out_map[l_idx] = items
        return out_map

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
        slot2_coeff: Optional[float] = None,
        slot3_coeff: Optional[float] = None,
        preprobed_gearbox: Optional[Dict[str, Any]] = None,
        preprobed_concepts: Optional[Dict[str, Any]] = None,
    ) -> str:
        from mlx_lm import generate as mlx_generate
        from mlx_lm.sample_utils import make_sampler

        try:
            if cartridge is not None:
                eff_gearbox_route = preprobed_gearbox
                eff_concepts_route = preprobed_concepts
                encoded: Optional[List[int]] = None

                need_gb = cartridge.gearbox is not None and cartridge.gearbox_enabled and eff_gearbox_route is None
                need_fc = (
                    (
                        (
                            getattr(cartridge, "concept_atlas", None) is not None
                            and getattr(cartridge, "concept_atlas_enabled", True)
                        )
                        or (
                            cartridge.faceted_concepts is not None
                            and cartridge.faceted_concepts_enabled
                        )
                    )
                    and eff_concepts_route is None
                )
                need_iso = bool(
                    need_gb
                    or need_fc
                    or eff_gearbox_route is not None
                    or eff_concepts_route is not None
                    or (cartridge.slot2_cognition_bank is not None and cartridge.slot2_cognition_enabled)
                    or (cartridge.slot3_attitude_bank is not None and cartridge.slot3_attitude_enabled)
                    or (
                        cartridge.early_voice_bank is not None
                        and cartridge.early_voice_enabled
                        and float(cartridge.early_voice_coeff) > 0.0
                    )
                    or (
                        cartridge.anti_warmth_bank is not None
                        and cartridge.anti_warmth_enabled
                        and float(cartridge.anti_warmth_gamma) > 0.0
                    )
                )
                if need_gb or need_fc:
                    encoded = list(tokenizer.encode(prompt, add_special_tokens=add_special_tokens))
                    eff_gearbox_route, eff_concepts_route = self._probe_turn_local_gates(
                        model,
                        tokenizer,
                        encoded,
                        cartridge,
                        prompt_text=prompt,
                        preprobed_gearbox=eff_gearbox_route,
                        preprobed_concepts=eff_concepts_route,
                    )

                l_coeff = cartridge.logic_coeff if logic_coeff is None else float(logic_coeff)
                num_logic = (
                    int(cartridge.logic_prompt.shape[0])
                    if (cartridge.logic_prompt is not None and l_coeff > 0.0)
                    else 0
                )
                if cartridge.forbid_pre_user_soft_tokens and num_logic > 0:
                    raise ValueError(
                        "Cartridge v2.6 coexistence guard (`forbid_pre_user_soft_tokens=True`) "
                        f"forbids prepending {num_logic} pre-user `logic_prompt` soft tokens."
                    )

                eff_iso: Optional[TurnProbeIsolationSpec] = None
                if need_iso:
                    if encoded is None:
                        encoded = list(tokenizer.encode(prompt, add_special_tokens=add_special_tokens))
                    eff_iso = self.resolve_turn_probe_isolation_for_prompt(
                        encoded,
                        cartridge,
                        tokenizer=tokenizer,
                        logic_coeff=logic_coeff,
                        gearbox_route=eff_gearbox_route,
                        concept_route=eff_concepts_route,
                    )
                    if eff_gearbox_route is not None and (
                        num_logic > 0
                        or eff_gearbox_route.get("turn_probe_isolation") is None
                        or (eff_concepts_route is not None and eff_concepts_route.get("capsule_active"))
                    ):
                        gb_iso = (
                            eff_iso
                            if eff_iso is not None
                            else self.compute_turn_probe_isolation(
                                encoded,
                                cartridge,
                                tokenizer=tokenizer,
                                logic_coeff=logic_coeff,
                                gearbox_route=eff_gearbox_route,
                                concept_route=eff_concepts_route,
                            )
                        )
                        iso_dict = gb_iso.to_dict()
                        eff_gearbox_route = copy.deepcopy(eff_gearbox_route)
                        eff_gearbox_route["turn_probe_isolation"] = iso_dict
                        if isinstance(eff_gearbox_route.get("telemetry"), dict):
                            eff_gearbox_route["telemetry"]["turn_probe_isolation"] = copy.deepcopy(iso_dict)

                self.attach_cartridge(
                    model=model,
                    config=cartridge,
                    tokenizer=tokenizer,
                    prompt_text=prompt,
                    style_coeff=style_coeff,
                    concept_coeff=concept_coeff,
                    logic_coeff=logic_coeff,
                    bridge_coeff=bridge_coeff,
                    slot2_coeff=slot2_coeff,
                    slot3_coeff=slot3_coeff,
                    preprobed_gearbox=eff_gearbox_route,
                    preprobed_concepts=eff_concepts_route,
                    turn_probe_isolation=eff_iso,
                )
                gb_clutch = bool(
                    eff_gearbox_route is not None and eff_gearbox_route.get("clutch_active")
                )
                cap_active = bool(
                    eff_concepts_route is not None and eff_concepts_route.get("capsule_active")
                )
                if gb_clutch or cap_active or num_logic > 0:
                    if encoded is None:
                        encoded = list(tokenizer.encode(prompt, add_special_tokens=add_special_tokens))
                    prompt_input: Any = self.prepare_token_ids_with_prefixes(
                        encoded,
                        cartridge,
                        tokenizer=tokenizer,
                        logic_coeff=logic_coeff,
                        gearbox_route=eff_gearbox_route,
                        concept_route=eff_concepts_route,
                    )
                    if self._active_state is not None and (
                        self._active_state.slot2_hook is not None
                        or self._active_state.slot3_hook is not None
                        or self._active_state.early_voice_hook is not None
                        or self._active_state.anti_warmth_hook is not None
                    ):
                        self.reset_turn(isolation=eff_iso, token_ids=prompt_input)
                else:
                    prompt_input = prompt
                    if self._active_state is not None and (
                        self._active_state.slot2_hook is not None
                        or self._active_state.slot3_hook is not None
                        or self._active_state.early_voice_hook is not None
                        or self._active_state.anti_warmth_hook is not None
                    ):
                        if encoded is None:
                            encoded = list(tokenizer.encode(prompt, add_special_tokens=add_special_tokens))
                        self.reset_turn(isolation=eff_iso, token_ids=encoded)
            else:
                self.reset_gearbox_state()
                self.reset_faceted_concept_state()
                prompt_input = prompt

            sampler = make_sampler(temp=max(0.0, float(temperature)))
            out = mlx_generate(
                model,
                tokenizer,
                prompt=prompt_input,
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            )
            if isinstance(prompt_input, str) and out.startswith(prompt_input):
                out = out[len(prompt_input) :]
            return out
        finally:
            self.remove_hooks(model)
