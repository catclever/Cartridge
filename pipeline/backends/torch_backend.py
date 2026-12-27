"""
PyTorch / CUDA / MPS / CPU Backend for LSA-Cartridge v2.0–v2.6 (`pipeline/backends/torch_backend.py`).

[BUG FIX & PARITY NOTE - Layer Output Hooking, Multimodal Qwen3.5, v2.1–v2.6 Multi-Slot & Decoupled Cohabitation]
1. Problem fixed: Indexing HuggingFace `outputs.hidden_states[layer_idx]` is off-by-one relative to
   `layers[layer_idx]` because `hidden_states[0]` is the input token embedding, and naive
   PyTorch wrappers lacked Logic Soft Prompt prefix injection and multimodal `Qwen3.5` backbone resolution.
2. Method / logic used: `TorchBackend` hooks `layers[layer_idx]` directly via `register_forward_hook`
   for both activation extraction and runtime steering (achieving < 1e-5 numerical parity with
   `MLXBackend`), hooks `embed_tokens` symmetrically for first-pass Logic Soft Prompt injection and
   special-token / attention-sink mask construction, supports adaptive precision (`auto|bf16|fp16|8bit|4bit`) +
   `gradient_checkpointing`, enforces the v2.1–v2.6 4-bit prohibition (including Slot 2 multi-topic
   cognition and Slot 3 ValueForest), executes fixed per-layer hook order `("slot2", "style", "slot3")`
   (`style_before_attitude`) with shared-layer per-position joint L2 norm ceiling (`0.18` steady /
   `0.28` Token-0 & lead window), and resolves independent `TurnProbeIsolationSpec` both with Gearbox
   and with `--no_gearbox`.
3. Caveats: Always invoke `remove_hooks()` in `finally` blocks so forward hook handles never leak.
"""

import copy
import inspect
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

logger = logging.getLogger("cartridge.backends.torch")


@dataclass
class _TorchSliceSpec:
    role: str
    clamp_mode: str
    eff_alpha_pos: float
    eff_alpha_neg: float
    sl_max_delta_ratio: Optional[float] = None
    is_sensitized: bool = False
    W_enc_pos_np: Optional[np.ndarray] = None
    W_dec_pos_T_np: Optional[np.ndarray] = None
    b_enc_pos_np: Optional[np.ndarray] = None
    theta_eff_pos_np: Optional[np.ndarray] = None
    band_width_pos_np: Optional[np.ndarray] = None
    target_levels_pos_np: Optional[np.ndarray] = None
    W_enc_neg_np: Optional[np.ndarray] = None
    W_dec_neg_T_np: Optional[np.ndarray] = None
    b_enc_neg_np: Optional[np.ndarray] = None
    theta_neg_np: Optional[np.ndarray] = None
    band_width_neg_np: Optional[np.ndarray] = None


@dataclass
class _TorchBatchedProbeBankSpec:
    src_layer: int
    W_probe_all_np: np.ndarray     # [K_total, d_model] float32
    b_probe_all_np: np.ndarray     # [K_total] float32
    theta_probe_all_np: np.ndarray # [K_total] float32
    ref_p75_probe_all_np: np.ndarray # [K_total] float32


@dataclass
class _TorchBridgeSpec:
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
    C_b_dec_np: Optional[np.ndarray]
    M_pos_T_np: np.ndarray             # [k_a * k_b, M_pos]
    C_W_enc_pos_np: np.ndarray         # [M_pos, d_model]
    C_b_enc_pos_np: np.ndarray         # [M_pos]
    C_W_dec_pos_T_np: np.ndarray       # [M_pos, d_model]
    C_theta_base_pos_np: np.ndarray    # [M_pos]
    C_sensitivity_G_pos_np: np.ndarray # [M_pos]
    C_band_width_pos_np: np.ndarray    # [M_pos]
    C_target_levels_pos_np: np.ndarray # [M_pos]
    has_neg: bool = False
    C_W_enc_neg_np: Optional[np.ndarray] = None
    C_b_enc_neg_np: Optional[np.ndarray] = None
    C_W_dec_neg_T_np: Optional[np.ndarray] = None
    C_theta_neg_np: Optional[np.ndarray] = None
    C_band_width_neg_np: Optional[np.ndarray] = None
    direct_anchor_k: int = 0
    has_direct_anchor: bool = False
    direct_gate_min: float = 0.50
    direct_floor_scale: float = 0.75
    C_direct_anchor_mask_np: Optional[np.ndarray] = None


@dataclass
class _TorchHookState:
    style_type: str
    style_coeff: float

    # v2.0 legacy SAE Soft Clamping numpy backing + lazy per-device float32 tensor cache
    slice_np: Dict[str, np.ndarray] = field(default_factory=dict)
    beta: float = 4.0
    max_delta_ratio: float = 0.25
    clamp_prefill_mode: str = "non_special"

    # v2.1 flags & per-layer compiled specs
    is_v2_1: bool = False
    skip_prefix_positions: int = 2
    v21_specs_by_layer: Dict[int, List[_TorchSliceSpec]] = field(default_factory=dict)
    v21_max_ratio_by_layer: Dict[int, float] = field(default_factory=dict)
    v21_device_cache: Dict[Tuple[int, str], List[Dict[str, Any]]] = field(default_factory=dict)

    # Concept steering
    concept_mode: str = "lexical_match_only"
    concept_coeff: float = 0.0
    active_concept_np: Optional[np.ndarray] = None
    keyword_patches: Optional[Dict[str, np.ndarray]] = None
    prompt_text_provided: bool = False
    prompt_text_checked: bool = False
    tokenizer: Optional[Any] = None

    # Logic soft prompt
    logic_prompt_scaled_np: Optional[np.ndarray] = None
    is_first_pass: bool = True

    # Special token masking
    special_ids_sorted: List[int] = field(default_factory=list)
    current_clamp_mask: Optional[Any] = None  # torch.Tensor [B, L, 1] or [L, 1] float32
    current_non_spec_mask: Optional[Any] = None  # torch.Tensor [B, L, 1] or [L, 1] float32

    # Per-device cached tensors (handles multi-GPU device_map="auto" transparently)
    device_cache: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # v2.2 Slot 5 Bridges (per_turn_stateless)
    bridge_skip_prefix_positions: int = 2
    bridge_marginal_max_delta_ratio: float = 0.0
    bridge_combined_max_delta_ratio: float = 0.38
    current_bridge_probe_mask: Optional[Any] = None
    bridge_src_banks: Dict[int, _TorchBatchedProbeBankSpec] = field(default_factory=dict)
    bridge_dst_specs: Dict[int, List[_TorchBridgeSpec]] = field(default_factory=dict)
    bridge_src_device_cache: Dict[Tuple[int, str], Dict[str, Any]] = field(default_factory=dict)
    bridge_dst_device_cache: Dict[Tuple[int, str], List[Dict[str, Any]]] = field(default_factory=dict)
    bridge_pending_all: Dict[int, Any] = field(default_factory=dict)
    bridge_ctx_all: Dict[int, Any] = field(default_factory=dict)
    bridge_src_batch_shape: Dict[int, Tuple[int, ...]] = field(default_factory=dict)
    bridge_telemetry: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Gearbox v2 Turn-Local Ephemeral Clutch
    gearbox_active: bool = False
    gearbox_clutch_active: bool = False
    gearbox_p_soft_np: Optional[np.ndarray] = None
    gearbox_clutch_kv_start: int = 0
    gearbox_clutch_kv_end: int = 0
    gearbox_fade_schedule: GearboxFadeSchedule = field(default_factory=GearboxFadeSchedule)
    gearbox_seen_tokens: int = 0
    gearbox_injected: bool = False
    gearbox_decode_step: int = 0
    gearbox_step_audit: List[Dict[str, Any]] = field(default_factory=list)
    _pending_gearbox_step: Optional[Tuple[int, int, float]] = None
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
    _pending_ephemeral_step: Optional[Tuple[int, int, float]] = None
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


def _snapshot_faceted_concept_telemetry(state: Optional[_TorchHookState]) -> Dict[str, Any]:
    if state is None:
        return default_faceted_concept_telemetry(False)
    return copy.deepcopy(state.faceted_concept_telemetry)


def _snapshot_concept_atlas_telemetry(state: Optional[_TorchHookState]) -> Dict[str, Any]:
    if state is None:
        return default_concept_atlas_telemetry(False)
    return copy.deepcopy(state.concept_atlas_telemetry)


def _snapshot_gearbox_telemetry(state: Optional[_TorchHookState]) -> Dict[str, Any]:
    if state is None:
        return default_gearbox_telemetry(False)
    return copy.deepcopy(state.gearbox_telemetry)


def _snapshot_bridge_telemetry(state: Optional[_TorchHookState]) -> Dict[str, Dict[str, Any]]:
    if state is None or not state.bridge_telemetry:
        return {}
    snap: Dict[str, Dict[str, Any]] = {}
    for bid, entry in state.bridge_telemetry.items():
        snap[bid] = {k: copy.deepcopy(v) for k, v in entry.items() if not k.startswith("_")}
    return snap


def _snapshot_early_voice_telemetry(state: Optional[_TorchHookState]) -> Dict[str, Any]:
    if state is None or state.early_voice_hook is None:
        return default_early_voice_telemetry(False)
    return copy.deepcopy(state.early_voice_hook.summarize_turn_audit())


def _snapshot_anti_warmth_telemetry(state: Optional[_TorchHookState]) -> Dict[str, Any]:
    if state is None or state.anti_warmth_hook is None:
        return default_anti_warmth_telemetry(False)
    return copy.deepcopy(state.anti_warmth_hook.summarize_turn_audit())


def _snapshot_slot2_telemetry(state: Optional[_TorchHookState]) -> Dict[str, Any]:
    if state is None or state.slot2_hook is None:
        return {"enabled": False}
    out = state.slot2_hook.summarize_turn_audit()
    out["enabled"] = True
    return copy.deepcopy(out)


def _snapshot_slot3_telemetry(state: Optional[_TorchHookState]) -> Dict[str, Any]:
    if state is None or state.slot3_hook is None:
        return {"enabled": False}
    out = state.slot3_hook.summarize_turn_audit()
    out["enabled"] = True
    out["lead_anti_telemetry"] = state.slot3_hook.lead_anti_telemetry()
    return copy.deepcopy(out)


def _snapshot_cohab_telemetry(state: Optional[_TorchHookState]) -> Dict[str, Any]:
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


def _resolve_joint_cap_for_tensor(
    state: _TorchHookState,
    layer_idx: int,
    h_in: Any,
) -> Any:
    """Resolve per-position float32 joint norm ceiling tensor matching `h_in`'s device and rank."""
    import torch

    seq_len_h = int(h_in.shape[-2])
    caps_np = _compute_per_position_cap_np(
        seq_len_h,
        layer=layer_idx,
        base_cap=float(state.cohab_joint_max_delta_ratio),
        early_cap=state.cohab_early_joint_max_delta_ratio,
        early_window_steps=state.cohab_early_window_steps,
        early_decay_steps=state.cohab_early_decay_steps,
        step_provider=(
            (lambda: state.slot3_hook.current_decode_step)
            if state.slot3_hook is not None
            else None
        ),
        early_token_mask_provider=(
            state.slot3_hook.prefill_lead_token_mask
            if state.slot3_hook is not None
            else None
        ),
    )
    caps_t = torch.from_numpy(caps_np).to(device=h_in.device, dtype=torch.float32)
    if h_in.ndim == 2:
        return caps_t[:, None]
    view_shape = (1,) * (h_in.ndim - 2) + (seq_len_h, 1)
    return caps_t.view(view_shape)


def _apply_joint_ceiling_on_delta_and_audit(
    state: _TorchHookState,
    layer_idx: int,
    h_in: Any,
    delta_total: Any,
    slots_applied: Sequence[str],
) -> Any:
    """
    Apply shared-layer per-position joint L2 norm ceiling (`0.18` non-Token-0, `0.28` Token-0/lead
    window) directly on float32 `delta_total`, preserving `h_in` bit-for-bit on untouched tokens.
    """
    import torch

    orig_dtype = h_in.dtype
    h0_f32 = h_in.to(dtype=torch.float32)

    h_norm = (
        torch.sqrt(torch.clamp(torch.sum(h0_f32 * h0_f32, dim=-1, keepdim=True), min=0.0)) + 1e-6
    )
    d_norm = torch.sqrt(
        torch.clamp(torch.sum(delta_total * delta_total, dim=-1, keepdim=True), min=0.0)
    )
    raw_ratio = float((d_norm / h_norm).max().item()) if d_norm.numel() > 0 else 0.0

    caps_t = _resolve_joint_cap_for_tensor(state, layer_idx, h_in)
    max_d = caps_t * h_norm
    safe_dn = torch.clamp(d_norm, min=1e-12)
    scale = torch.where(
        d_norm > 0.0,
        torch.clamp(max_d / safe_dn, max=1.0),
        torch.ones_like(d_norm),
    )
    capped_any = bool((scale < 0.999999).any().item()) if scale.numel() > 0 else False
    delta_capped = delta_total * scale

    final_dn = torch.sqrt(
        torch.clamp(torch.sum(delta_capped * delta_capped, dim=-1, keepdim=True), min=0.0)
    )
    eff_ratio = float((final_dn / h_norm).max().item()) if final_dn.numel() > 0 else 0.0
    h_final = torch.where(final_dn > 0.0, (h0_f32 + delta_capped).to(dtype=orig_dtype), h_in)

    rec = state.cohab_joint_audit_by_layer.setdefault(
        layer_idx,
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
    rec["max_effective_ratio"] = max(float(rec["max_effective_ratio"]), eff_ratio)
    return h_final


def _apply_joint_ceiling_and_audit(
    state: _TorchHookState,
    layer_idx: int,
    h_in: Any,
    h_out: Any,
    slots_applied: Sequence[str],
) -> Any:
    import torch

    delta_total = h_out.to(dtype=torch.float32) - h_in.to(dtype=torch.float32)
    return _apply_joint_ceiling_on_delta_and_audit(
        state, layer_idx, h_in, delta_total, slots_applied
    )


def _inspect_torch_model_4bit(model: Any) -> Optional[str]:
    """Return descriptive reason if `model` appears to be 4-bit quantized, else None."""
    if getattr(model, "is_loaded_in_4bit", False):
        return "Model reports is_loaded_in_4bit=True."

    for attr in ("name_or_path", "model_path"):
        val = getattr(model, attr, None)
        if val:
            try:
                validate_v2_1_precision(str(val))
            except ValueError as err:
                return str(err)

    cfg = getattr(model, "config", None)
    if cfg is not None:
        if getattr(cfg, "is_loaded_in_4bit", False):
            return "Model config reports is_loaded_in_4bit=True."
        q_cfg = getattr(cfg, "quantization_config", None)
        if q_cfg is not None:
            if isinstance(q_cfg, dict):
                if q_cfg.get("load_in_4bit") or q_cfg.get("bits") == 4:
                    return "Model quantization_config specifies 4-bit."
            else:
                if getattr(q_cfg, "load_in_4bit", False) or getattr(q_cfg, "bits", None) == 4:
                    return "Model quantization_config specifies 4-bit."

    if hasattr(model, "modules") and callable(model.modules):
        try:
            for mod in model.modules():
                cls_name = type(mod).__name__.lower()
                if "4bit" in cls_name or getattr(mod, "bits", None) == 4:
                    return f"4-bit quantized module detected ({type(mod).__name__})."
        except Exception:
            pass
    return None


class TorchBackend(CartridgeBackend):
    """PyTorch / CUDA / MPS / CPU runtime backend implementing v2.0–v2.6 Cartridge engines & decoupled cohabitation."""

    name: str = "torch"

    def __init__(self, precision: str = "auto", device_map: str = "auto", **kwargs: Any):
        super().__init__(precision=precision, **kwargs)
        self.device_map = device_map
        self._hook_handles: List[Any] = []
        self._loaded_precision: str = precision
        self._loaded_model_path: str = ""
        self._loaded_model_config: Optional[Dict[str, Any]] = None
        self._loaded_model_ref_id: Optional[int] = None
        self._active_state: Optional[_TorchHookState] = None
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
        Extract normalized model config on PyTorch/HuggingFace (`model.config.to_dict()`,
        `text_config`, or cached `config.json` when inspecting the loaded model).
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
        """Inspect transformer layer attention types across PyTorch blocks and `model.config.to_dict()`."""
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
        st._pending_gearbox_step = None
        st._pending_ephemeral_step = None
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
            self._active_state._pending_gearbox_step = None
            self._active_state.gearbox_telemetry = default_gearbox_telemetry(
                enabled=self._active_state.gearbox_active
            )
            if not self._active_state.capsule_active:
                self._active_state.ephemeral_injected = False
                self._active_state.ephemeral_decode_step = 0
                self._active_state._pending_ephemeral_step = None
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
            self._active_state._pending_ephemeral_step = None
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
        import torch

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
        dev = self._infer_model_device(model)
        captured: Dict[int, np.ndarray] = {}
        handles: List[Any] = []

        for l_idx in req:
            is_last = (l_idx == max_layer)

            def _make_probe_hook(target_l: int, stop_after: bool) -> Any:
                def probe_hook(module: Any, args: Tuple[Any, ...], output: Any) -> None:
                    h = output[0] if isinstance(output, tuple) else output
                    captured[target_l] = h.detach().to(device="cpu", dtype=torch.float32).numpy()
                    if stop_after:
                        raise ProbeEarlyStop()

                return probe_hook

            handles.append(layers[l_idx].register_forward_hook(_make_probe_hook(l_idx, is_last)))

        try:
            with torch.no_grad():
                input_ids = torch.tensor([[int(t) for t in probe_ids]], dtype=torch.long, device=dev)
                try:
                    _ = model(input_ids)
                except ProbeEarlyStop:
                    pass
        finally:
            for hdl in handles:
                try:
                    hdl.remove()
                except Exception:
                    pass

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

        import torch

        track = probe_ctx["track"]
        layers = get_transformer_layers(model)
        num_layers = len(layers)
        if not (0 <= track.dial_layer < num_layers):
            raise ValueError(
                f"Gearbox dial_layer={track.dial_layer} out of bounds for model with {num_layers} layers."
            )

        dev = self._infer_model_device(model)
        captured: List[np.ndarray] = []

        def probe_hook(module: Any, args: Tuple[Any, ...], output: Any) -> None:
            h = output[0] if isinstance(output, tuple) else output
            captured.append(h.detach().to(device="cpu", dtype=torch.float32).numpy())
            raise ProbeEarlyStop()

        handle = layers[track.dial_layer].register_forward_hook(probe_hook)
        try:
            with torch.no_grad():
                input_ids = torch.tensor([probe_ctx["probe_ids"]], dtype=torch.long, device=dev)
                try:
                    _ = model(input_ids)
                except ProbeEarlyStop:
                    pass
        finally:
            handle.remove()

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

    def _resolve_torch_dtype_and_quant(self, precision: str) -> Tuple[Any, Optional[Any]]:
        import torch

        prec = (precision or "auto").strip().lower()
        if prec == "4bit":
            from transformers import BitsAndBytesConfig

            compute_dtype = (
                torch.bfloat16
                if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                else torch.float16
            )
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            return compute_dtype, qcfg
        if prec == "8bit":
            from transformers import BitsAndBytesConfig

            qcfg = BitsAndBytesConfig(load_in_8bit=True)
            return torch.float16, qcfg
        if prec in ("bf16", "bfloat16"):
            return torch.bfloat16, None
        if prec in ("fp16", "float16", "half"):
            return torch.float16, None
        if prec in ("fp32", "float32", "float"):
            return torch.float32, None

        # Auto detection
        if torch.cuda.is_available():
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16, None
            return torch.float16, None
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.float16, None
        return torch.float32, None

    def load_model_and_tokenizer(
        self,
        model_path: str,
        auto_download: bool = False,
        precision: Optional[str] = None,
        device_map: Optional[str] = None,
        gradient_checkpointing: bool = False,
        v2_1: bool = False,
        trust_remote_code: bool = True,
        **kwargs: Any,
    ) -> Tuple[Any, Any]:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        eff_prec = (precision or self.precision or "auto").strip().lower()
        if v2_1:
            validate_v2_1_precision(eff_prec)
            validate_v2_1_precision(model_path)

        resolved_path = resolve_model_path(model_path, auto_download=auto_download)
        disk_cfg: Optional[Dict[str, Any]] = None
        cfg_file = os.path.join(resolved_path, "config.json")
        if os.path.isfile(cfg_file):
            try:
                with open(cfg_file, "r", encoding="utf-8") as f:
                    loaded_cfg = json.load(f)
                if isinstance(loaded_cfg, dict):
                    disk_cfg = loaded_cfg
            except Exception:
                disk_cfg = None

        if v2_1:
            validate_v2_1_precision(resolved_path)
            if isinstance(disk_cfg, dict):
                q_info = disk_cfg.get("quantization_config") or disk_cfg.get("quantization")
                if isinstance(q_info, dict) and (
                    q_info.get("load_in_4bit") or q_info.get("bits") == 4
                ):
                    raise ValueError(
                        f"4-bit checkpoint '{resolved_path}' is strictly forbidden for Cartridge v2.1!"
                    )

        tokenizer = AutoTokenizer.from_pretrained(
            resolved_path,
            trust_remote_code=trust_remote_code,
            local_files_only=not auto_download,
        )
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        eff_dev_map = device_map if device_map is not None else self.device_map
        torch_dtype, quant_cfg = self._resolve_torch_dtype_and_quant(eff_prec)

        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "device_map": eff_dev_map,
            "local_files_only": not auto_download,
        }
        if quant_cfg is not None:
            load_kwargs["quantization_config"] = quant_cfg
        else:
            load_kwargs["dtype"] = torch_dtype

        try:
            model = AutoModelForCausalLM.from_pretrained(resolved_path, **load_kwargs)
        except TypeError:
            load_kwargs.pop("dtype", None)
            if quant_cfg is None:
                load_kwargs["torch_dtype"] = torch_dtype
            model = AutoModelForCausalLM.from_pretrained(resolved_path, **load_kwargs)
        except ValueError:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(resolved_path, **load_kwargs)

        if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        else:
            model.eval()

        self._loaded_precision = eff_prec
        self._loaded_model_path = resolved_path
        self._loaded_model_config = _merge_config_dicts(disk_cfg, extract_model_config_dict(model))
        self._loaded_model_ref_id = id(model)

        return model, tokenizer

    @staticmethod
    def _get_device_tensors(state: _TorchHookState, device: Any) -> Dict[str, Any]:
        import torch

        dev_key = str(device)
        if dev_key in state.device_cache:
            return state.device_cache[dev_key]

        entry: Dict[str, Any] = {}
        if state.slice_np:
            entry["W_enc_slice"] = torch.from_numpy(state.slice_np["W_enc_slice"]).to(
                device=device, dtype=torch.float32
            )
            entry["W_dec_slice_T"] = torch.from_numpy(
                np.ascontiguousarray(state.slice_np["W_dec_slice"].T)
            ).to(device=device, dtype=torch.float32)
            entry["b_enc_slice"] = torch.from_numpy(state.slice_np["b_enc_slice"]).to(
                device=device, dtype=torch.float32
            )
            entry["theta_slice"] = torch.from_numpy(state.slice_np["theta_slice"]).to(
                device=device, dtype=torch.float32
            )
            entry["target_levels"] = torch.from_numpy(state.slice_np["target_levels"]).to(
                device=device, dtype=torch.float32
            )
        if state.active_concept_np is not None:
            entry["concept_vec"] = torch.from_numpy(state.active_concept_np).to(
                device=device, dtype=torch.float32
            )
        if state.logic_prompt_scaled_np is not None:
            entry["logic_prompt"] = torch.from_numpy(state.logic_prompt_scaled_np).to(
                device=device, dtype=torch.float32
            )
        if state.gearbox_clutch_active and state.gearbox_p_soft_np is not None:
            entry["gearbox_p_soft"] = torch.from_numpy(state.gearbox_p_soft_np).to(
                device=device, dtype=torch.float32
            )
        if state.special_ids_sorted:
            entry["special_ids"] = torch.tensor(
                state.special_ids_sorted, device=device, dtype=torch.long
            )

        state.device_cache[dev_key] = entry
        return entry

    @staticmethod
    def _get_v21_layer_device_slices(
        state: _TorchHookState, layer_idx: int, device: Any
    ) -> List[Dict[str, Any]]:
        import torch

        cache_key = (layer_idx, str(device))
        if cache_key in state.v21_device_cache:
            return state.v21_device_cache[cache_key]

        specs = state.v21_specs_by_layer.get(layer_idx, [])
        compiled: List[Dict[str, Any]] = []
        for sp in specs:
            item: Dict[str, Any] = {
                "role": sp.role,
                "clamp_mode": sp.clamp_mode,
                "eff_alpha_pos": sp.eff_alpha_pos,
                "eff_alpha_neg": sp.eff_alpha_neg,
                "sl_max_delta_ratio": sp.sl_max_delta_ratio,
                "is_sensitized": sp.is_sensitized,
            }
            if sp.W_enc_pos_np is not None:
                item["W_enc_pos"] = torch.from_numpy(sp.W_enc_pos_np).to(
                    device=device, dtype=torch.float32
                )
                item["W_dec_pos_T"] = torch.from_numpy(sp.W_dec_pos_T_np).to(
                    device=device, dtype=torch.float32
                )
                item["b_enc_pos"] = torch.from_numpy(sp.b_enc_pos_np).to(
                    device=device, dtype=torch.float32
                )
                item["theta_eff_pos"] = torch.from_numpy(sp.theta_eff_pos_np).to(
                    device=device, dtype=torch.float32
                )
                item["band_width_pos"] = torch.from_numpy(sp.band_width_pos_np).to(
                    device=device, dtype=torch.float32
                )
                item["target_levels_pos"] = torch.from_numpy(sp.target_levels_pos_np).to(
                    device=device, dtype=torch.float32
                )
            if sp.W_enc_neg_np is not None:
                item["W_enc_neg"] = torch.from_numpy(sp.W_enc_neg_np).to(
                    device=device, dtype=torch.float32
                )
                item["W_dec_neg_T"] = torch.from_numpy(sp.W_dec_neg_T_np).to(
                    device=device, dtype=torch.float32
                )
                item["b_enc_neg"] = torch.from_numpy(sp.b_enc_neg_np).to(
                    device=device, dtype=torch.float32
                )
                item["theta_neg"] = torch.from_numpy(sp.theta_neg_np).to(
                    device=device, dtype=torch.float32
                )
                item["band_width_neg"] = torch.from_numpy(sp.band_width_neg_np).to(
                    device=device, dtype=torch.float32
                )
            compiled.append(item)

        state.v21_device_cache[cache_key] = compiled
        return compiled

    @staticmethod
    def _get_bridge_src_device_bank(
        state: _TorchHookState, src_layer: int, device: Any
    ) -> Optional[Dict[str, Any]]:
        import torch

        bank_spec = state.bridge_src_banks.get(src_layer)
        if bank_spec is None:
            return None
        cache_key = (src_layer, str(device))
        if cache_key in state.bridge_src_device_cache:
            return state.bridge_src_device_cache[cache_key]

        compiled = {
            "src_layer": bank_spec.src_layer,
            "W_probe_all": torch.from_numpy(bank_spec.W_probe_all_np).to(
                device=device, dtype=torch.float32
            ),
            "b_probe_all": torch.from_numpy(bank_spec.b_probe_all_np).to(
                device=device, dtype=torch.float32
            ),
            "theta_probe_all": torch.from_numpy(bank_spec.theta_probe_all_np).to(
                device=device, dtype=torch.float32
            ),
            "ref_p75_probe_all": torch.from_numpy(bank_spec.ref_p75_probe_all_np).to(
                device=device, dtype=torch.float32
            ),
        }
        state.bridge_src_device_cache[cache_key] = compiled
        return compiled

    @staticmethod
    def _get_bridge_dst_device_items(
        state: _TorchHookState, dst_layer: int, device: Any
    ) -> List[Dict[str, Any]]:
        import torch

        specs = state.bridge_dst_specs.get(dst_layer, [])
        if not specs:
            return []
        cache_key = (dst_layer, str(device))
        if cache_key in state.bridge_dst_device_cache:
            return state.bridge_dst_device_cache[cache_key]

        compiled: List[Dict[str, Any]] = []
        for bs in specs:
            item: Dict[str, Any] = {
                "bridge_id": bs.bridge_id,
                "src_layer": bs.src_layer,
                "dst_layer": bs.dst_layer,
                "clamp_mode": bs.clamp_mode,
                "a_start": bs.a_start,
                "a_end": bs.a_end,
                "b_start": bs.b_start,
                "b_end": bs.b_end,
                "k_a": bs.k_a,
                "k_b": bs.k_b,
                "gate_deadzone": bs.gate_deadzone,
                "sensitization_kappa": bs.sensitization_kappa,
                "eff_alpha_pos": bs.eff_alpha_pos,
                "eff_alpha_neg": bs.eff_alpha_neg,
                "max_delta_ratio": bs.max_delta_ratio,
                "apply_b_dec_to_input_C": bs.apply_b_dec_to_input_C,
                "C_b_dec": (
                    torch.from_numpy(bs.C_b_dec_np).to(device=device, dtype=torch.float32)
                    if bs.C_b_dec_np is not None
                    else None
                ),
                "M_pos_T": torch.from_numpy(bs.M_pos_T_np).to(device=device, dtype=torch.float32),
                "C_W_enc_pos": torch.from_numpy(bs.C_W_enc_pos_np).to(
                    device=device, dtype=torch.float32
                ),
                "C_b_enc_pos": torch.from_numpy(bs.C_b_enc_pos_np).to(
                    device=device, dtype=torch.float32
                ),
                "C_W_dec_pos_T": torch.from_numpy(bs.C_W_dec_pos_T_np).to(
                    device=device, dtype=torch.float32
                ),
                "C_theta_base_pos": torch.from_numpy(bs.C_theta_base_pos_np).to(
                    device=device, dtype=torch.float32
                ),
                "C_sensitivity_G_pos": torch.from_numpy(bs.C_sensitivity_G_pos_np).to(
                    device=device, dtype=torch.float32
                ),
                "C_band_width_pos": torch.from_numpy(bs.C_band_width_pos_np).to(
                    device=device, dtype=torch.float32
                ),
                "C_target_levels_pos": torch.from_numpy(bs.C_target_levels_pos_np).to(
                    device=device, dtype=torch.float32
                ),
                "has_neg": bs.has_neg,
                "direct_anchor_k": bs.direct_anchor_k,
                "has_direct_anchor": bs.has_direct_anchor,
                "direct_gate_min": bs.direct_gate_min,
                "direct_floor_scale": bs.direct_floor_scale,
                "C_direct_anchor_mask": (
                    torch.from_numpy(bs.C_direct_anchor_mask_np).to(
                        device=device, dtype=torch.float32
                    )
                    if bs.C_direct_anchor_mask_np is not None
                    else None
                ),
            }
            if bs.has_neg and bs.C_W_enc_neg_np is not None:
                item["C_W_enc_neg"] = torch.from_numpy(bs.C_W_enc_neg_np).to(
                    device=device, dtype=torch.float32
                )
                item["C_b_enc_neg"] = torch.from_numpy(bs.C_b_enc_neg_np).to(
                    device=device, dtype=torch.float32
                )
                item["C_W_dec_neg_T"] = torch.from_numpy(bs.C_W_dec_neg_T_np).to(
                    device=device, dtype=torch.float32
                )
                item["C_theta_neg"] = torch.from_numpy(bs.C_theta_neg_np).to(
                    device=device, dtype=torch.float32
                )
                item["C_band_width_neg"] = torch.from_numpy(bs.C_band_width_neg_np).to(
                    device=device, dtype=torch.float32
                )
            compiled.append(item)

        state.bridge_dst_device_cache[cache_key] = compiled
        return compiled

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
        import torch
        import torch.nn.functional as F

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
            err_4bit = _inspect_torch_model_4bit(model)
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

        active_concept_np = None
        if config.concept_mode == "lexical_match_only" and config.keyword_patches:
            if prompt_text is not None:
                active_concept_np = match_lexical_concept_vector(prompt_text, config.keyword_patches)

        slice_np: Dict[str, np.ndarray] = {}
        if not is_v2_1 and config.style_type == "sae_soft_clamp" and config.W_enc_slice is not None:
            slice_np = {
                "W_enc_slice": np.ascontiguousarray(config.W_enc_slice, dtype=np.float32),
                "W_dec_slice": np.ascontiguousarray(config.W_dec_slice, dtype=np.float32),
                "b_enc_slice": np.ascontiguousarray(config.b_enc_slice, dtype=np.float32),
                "theta_slice": np.ascontiguousarray(config.theta_slice, dtype=np.float32),
                "target_levels": np.ascontiguousarray(config.target_levels, dtype=np.float32),
            }

        logic_np = None
        if config.logic_prompt is not None and l_coeff > 0.0:
            logic_np = np.ascontiguousarray(config.logic_prompt * float(l_coeff), dtype=np.float32)

        # Build v2.1 slice specs per layer
        warmth_s = float(config.warmth_state_s)
        v21_specs_by_layer: Dict[int, List[_TorchSliceSpec]] = {}
        v21_max_ratio_by_layer: Dict[int, float] = {}
        for l_idx, slices_l in effective_layer_slices.items():
            spec_list: List[_TorchSliceSpec] = []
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
                    theta_eff_np = np.ascontiguousarray(
                        sl.theta_pos - warmth_s * sl.sensitivity_G_pos,
                        dtype=np.float32,
                    )
                else:
                    theta_eff_np = np.ascontiguousarray(sl.theta_pos, dtype=np.float32)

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
                sp = _TorchSliceSpec(
                    role=sl.role,
                    clamp_mode=valid_sl_mode,
                    eff_alpha_pos=eff_alpha_pos,
                    eff_alpha_neg=eff_alpha_neg,
                    sl_max_delta_ratio=sl_max_ratio,
                    is_sensitized=is_sensitized,
                )
                if has_pos:
                    sp.W_enc_pos_np = np.ascontiguousarray(sl.W_enc_pos, dtype=np.float32)
                    sp.W_dec_pos_T_np = np.ascontiguousarray(sl.W_dec_pos.T, dtype=np.float32)
                    sp.b_enc_pos_np = np.ascontiguousarray(sl.b_enc_pos, dtype=np.float32)
                    sp.theta_eff_pos_np = theta_eff_np
                    sp.band_width_pos_np = np.ascontiguousarray(sl.band_width_pos, dtype=np.float32)
                    sp.target_levels_pos_np = np.ascontiguousarray(
                        eff_target_levels_pos, dtype=np.float32
                    )
                if has_neg:
                    sp.W_enc_neg_np = np.ascontiguousarray(sl.W_enc_neg, dtype=np.float32)
                    sp.W_dec_neg_T_np = np.ascontiguousarray(sl.W_dec_neg.T, dtype=np.float32)
                    sp.b_enc_neg_np = np.ascontiguousarray(sl.b_enc_neg, dtype=np.float32)
                    sp.theta_neg_np = np.ascontiguousarray(sl.theta_neg, dtype=np.float32)
                    sp.band_width_neg_np = np.ascontiguousarray(sl.band_width_neg, dtype=np.float32)
                spec_list.append(sp)

            if spec_list:
                v21_specs_by_layer[l_idx] = spec_list
                if l_idx in config.max_delta_ratio_by_layer:
                    v21_max_ratio_by_layer[l_idx] = float(config.max_delta_ratio_by_layer[l_idx])
                elif len(spec_list) == 1 and spec_list[0].sl_max_delta_ratio is not None:
                    v21_max_ratio_by_layer[l_idx] = float(spec_list[0].sl_max_delta_ratio)
                elif any(s.max_delta_ratio is not None for s in slices_l):
                    v21_max_ratio_by_layer[l_idx] = min(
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
                    v21_max_ratio_by_layer[l_idx] = float(config.max_delta_ratio)

        # Build same-source BatchedProbeBanks & downstream BridgeSpecs
        bridge_src_banks: Dict[int, _TorchBatchedProbeBankSpec] = {}
        bridge_dst_specs: Dict[int, List[_TorchBridgeSpec]] = {}
        bridge_offsets: Dict[str, Tuple[int, int, int, int]] = {}
        bridge_telemetry: Dict[str, Dict[str, Any]] = {}

        bridges_by_src: Dict[int, List[SynapticBridgeItem]] = {}
        bridges_by_dst: Dict[int, List[SynapticBridgeItem]] = {}
        for b in active_bridges:
            bridges_by_src.setdefault(b.src_layer, []).append(b)
            bridges_by_dst.setdefault(b.dst_layer, []).append(b)
            bridge_telemetry[b.bridge_id] = {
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

            bridge_src_banks[src_l] = _TorchBatchedProbeBankSpec(
                src_layer=src_l,
                W_probe_all_np=np.ascontiguousarray(np.concatenate(w_parts, axis=0), dtype=np.float32),
                b_probe_all_np=np.ascontiguousarray(np.concatenate(b_parts, axis=0), dtype=np.float32),
                theta_probe_all_np=np.ascontiguousarray(np.concatenate(t_parts, axis=0), dtype=np.float32),
                ref_p75_probe_all_np=np.ascontiguousarray(np.concatenate(r_parts, axis=0), dtype=np.float32),
            )

        for dst_l, dst_list in bridges_by_dst.items():
            spec_b_list: List[_TorchBridgeSpec] = []
            for b in dst_list:
                a_start, a_end, b_start, b_end = bridge_offsets[b.bridge_id]
                eff_a_pos = float(b_coeff) * float(b.alpha_pos)
                eff_a_neg = float(b_coeff) * float(b.alpha_neg)
                has_neg = b.num_neg > 0 and eff_a_neg > 0.0
                m_pos = int(b.C_pos_indices.shape[0])
                eff_anchor_k = min(int(b.direct_anchor_k), m_pos)
                has_anchor = eff_anchor_k > 0 and float(b.direct_floor_scale) > 0.0
                anchor_mask_np = None
                if has_anchor:
                    anchor_mask_np = np.zeros((m_pos,), dtype=np.float32)
                    anchor_mask_np[:eff_anchor_k] = 1.0
                bs = _TorchBridgeSpec(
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
                    C_b_dec_np=(
                        np.ascontiguousarray(b.C_b_dec, dtype=np.float32)
                        if (b.apply_b_dec_to_input_C and b.C_b_dec is not None)
                        else None
                    ),
                    M_pos_T_np=np.ascontiguousarray(b.M_pos.T, dtype=np.float32),
                    C_W_enc_pos_np=np.ascontiguousarray(b.C_W_enc_pos, dtype=np.float32),
                    C_b_enc_pos_np=np.ascontiguousarray(b.C_b_enc_pos, dtype=np.float32),
                    C_W_dec_pos_T_np=np.ascontiguousarray(b.C_W_dec_pos.T, dtype=np.float32),
                    C_theta_base_pos_np=np.ascontiguousarray(b.C_theta_base_pos, dtype=np.float32),
                    C_sensitivity_G_pos_np=np.ascontiguousarray(
                        b.C_sensitivity_G_pos, dtype=np.float32
                    ),
                    C_band_width_pos_np=np.ascontiguousarray(b.C_band_width_pos, dtype=np.float32),
                    C_target_levels_pos_np=np.ascontiguousarray(
                        b.C_target_levels_pos, dtype=np.float32
                    ),
                    has_neg=has_neg,
                    direct_anchor_k=eff_anchor_k,
                    has_direct_anchor=has_anchor,
                    direct_gate_min=float(b.direct_gate_min),
                    direct_floor_scale=float(b.direct_floor_scale),
                    C_direct_anchor_mask_np=anchor_mask_np,
                )
                if has_neg:
                    bs.C_W_enc_neg_np = np.ascontiguousarray(b.C_W_enc_neg, dtype=np.float32)
                    bs.C_b_enc_neg_np = np.ascontiguousarray(b.C_b_enc_neg, dtype=np.float32)
                    bs.C_W_dec_neg_T_np = np.ascontiguousarray(b.C_W_dec_neg.T, dtype=np.float32)
                    bs.C_theta_neg_np = np.ascontiguousarray(b.C_theta_neg, dtype=np.float32)
                    bs.C_band_width_neg_np = np.ascontiguousarray(b.C_band_width_neg, dtype=np.float32)
                spec_b_list.append(bs)
            bridge_dst_specs[dst_l] = spec_b_list

            # Layer total L2 cap hierarchy:
            # max_delta_ratio_by_layer[l_idx] > v21_slices cap > single-bridge max_delta_ratio > config.max_delta_ratio
            if dst_l not in v21_max_ratio_by_layer:
                if dst_l in config.max_delta_ratio_by_layer:
                    v21_max_ratio_by_layer[dst_l] = float(config.max_delta_ratio_by_layer[dst_l])
                elif len(dst_list) == 1 and dst_list[0].max_delta_ratio is not None:
                    v21_max_ratio_by_layer[dst_l] = float(dst_list[0].max_delta_ratio)
                else:
                    v21_max_ratio_by_layer[dst_l] = float(config.max_delta_ratio)

        # Configure Gearbox v2 + Slot 4 Faceted Concept Turn-Local Ephemeral Slot
        num_logic = int(logic_np.shape[0]) if logic_np is not None else 0
        gearbox_clutch_active = False
        gearbox_p_soft_np: Optional[np.ndarray] = None
        gearbox_clutch_kv_start = 0
        gearbox_clutch_kv_end = 0
        gearbox_fade_sched = GearboxFadeSchedule()
        gearbox_tel = default_gearbox_telemetry(enabled=gearbox_active)

        if gearbox_active and gearbox_cfg is not None:
            gearbox_fade_sched = (
                config.gearbox_fade_schedule_override
                if config.gearbox_fade_schedule_override is not None
                else gearbox_cfg.fade_schedule
            )
            if isinstance(gb_route, dict) and gb_route.get("telemetry"):
                gearbox_tel = copy.deepcopy(gb_route["telemetry"])
            gearbox_tel["enabled"] = True
            gearbox_tel["fade_start_step"] = gearbox_fade_sched.fade_start_step

            if (
                isinstance(gb_route, dict)
                and bool(gb_route.get("clutch_active"))
                and gb_route.get("target_split_idx") is not None
            ):
                eff_lang = str(gb_route.get("lang", "")).strip().lower()
                gear_entry = gearbox_cfg.resolve_gear(eff_lang)
                gearbox_clutch_kv_start = num_logic + int(gb_route["target_split_idx"])
                gearbox_clutch_kv_end = gearbox_clutch_kv_start + int(gear_entry.k_soft)
                gearbox_p_soft_np = np.ascontiguousarray(gear_entry.p_soft, dtype=np.float32)
                gearbox_clutch_active = True
                gearbox_tel["clutch_active"] = True
                gearbox_tel["clutch_kv_start"] = gearbox_clutch_kv_start
                gearbox_tel["clutch_kv_end"] = gearbox_clutch_kv_end

        num_soft_prefix = num_logic
        capsule_active = False
        capsule_kv_start = 0
        capsule_kv_end = 0
        concept_fade_sched = GearboxFadeSchedule(fade_start_step=None)
        concept_fade_capsule = True
        concepts_tel = default_faceted_concept_telemetry(enabled=faceted_active)
        atlas_tel = default_concept_atlas_telemetry(enabled=atlas_active)
        if atlas_active and atlas_cfg is not None:
            concept_fade_sched = GearboxFadeSchedule(
                fade_start_step=atlas_cfg.fade_schedule.fade_start_step,
                fade_biases=atlas_cfg.fade_schedule.fade_biases,
            )
            concept_fade_capsule = bool(
                fc_route.get("fade_capsule", False) if isinstance(fc_route, dict) else False
            )
            if isinstance(fc_route, dict) and fc_route.get("telemetry"):
                atlas_tel = copy.deepcopy(fc_route["telemetry"])
            atlas_tel["enabled"] = True
            atlas_tel["fade_start_step"] = concept_fade_sched.fade_start_step
            atlas_tel["fade_capsule"] = concept_fade_capsule
            k_cap = int(fc_route.get("k_cap", 0)) if isinstance(fc_route, dict) else 0
            cap_split = fc_route.get("target_split_idx") if isinstance(fc_route, dict) else None
            if (
                isinstance(fc_route, dict)
                and bool(fc_route.get("capsule_active"))
                and cap_split is not None
                and k_cap > 0
            ):
                k_gb_offset = (
                    gearbox_clutch_kv_end - gearbox_clutch_kv_start
                    if gearbox_clutch_active
                    else 0
                )
                capsule_kv_start = num_soft_prefix + int(cap_split) + k_gb_offset
                capsule_kv_end = capsule_kv_start + k_cap
                capsule_active = True
                atlas_tel["capsule_active"] = True
                atlas_tel["capsule_kv_start"] = capsule_kv_start
                atlas_tel["capsule_kv_end"] = capsule_kv_end
            concepts_tel = copy.deepcopy(atlas_tel)
        elif faceted_active and concepts_cfg is not None:
            concept_fade_sched = GearboxFadeSchedule(
                fade_start_step=concepts_cfg.fade_start_step,
                fade_biases=concepts_cfg.fade_biases,
            )
            if isinstance(fc_route, dict) and fc_route.get("telemetry"):
                concepts_tel = copy.deepcopy(fc_route["telemetry"])
            concepts_tel["enabled"] = True
            concepts_tel["fade_start_step"] = concept_fade_sched.fade_start_step
            k_cap = int(fc_route.get("k_cap", 0)) if isinstance(fc_route, dict) else 0
            cap_split = fc_route.get("target_split_idx") if isinstance(fc_route, dict) else None
            if (
                isinstance(fc_route, dict)
                and bool(fc_route.get("capsule_active"))
                and cap_split is not None
                and k_cap > 0
            ):
                k_gb_offset = (
                    gearbox_clutch_kv_end - gearbox_clutch_kv_start
                    if gearbox_clutch_active
                    else 0
                )
                capsule_kv_start = num_soft_prefix + int(cap_split) + k_gb_offset
                capsule_kv_end = capsule_kv_start + k_cap
                capsule_active = True
                concepts_tel["capsule_active"] = True
                concepts_tel["capsule_kv_start"] = capsule_kv_start
                concepts_tel["capsule_kv_end"] = capsule_kv_end
        else:
            concept_fade_capsule = False

        if gearbox_clutch_active and capsule_active:
            ephemeral_active = True
            ephemeral_kv_start = gearbox_clutch_kv_start
            if concept_fade_capsule:
                ephemeral_kv_end = capsule_kv_end
                gb_fs = gearbox_fade_sched.fade_start_step
                cp_fs = concept_fade_sched.fade_start_step
                if gb_fs is not None and cp_fs is not None:
                    eff_fs = min(gb_fs, cp_fs)
                else:
                    eff_fs = gb_fs if gb_fs is not None else cp_fs
                ephemeral_fade_sched = GearboxFadeSchedule(
                    fade_start_step=eff_fs,
                    fade_biases=gearbox_fade_sched.fade_biases,
                )
            else:
                ephemeral_kv_end = gearbox_clutch_kv_end
                ephemeral_fade_sched = gearbox_fade_sched
        elif gearbox_clutch_active:
            ephemeral_active = True
            ephemeral_kv_start = gearbox_clutch_kv_start
            ephemeral_kv_end = gearbox_clutch_kv_end
            ephemeral_fade_sched = gearbox_fade_sched
        elif capsule_active:
            ephemeral_active = True
            ephemeral_kv_start = capsule_kv_start
            ephemeral_kv_end = capsule_kv_end
            ephemeral_fade_sched = (
                concept_fade_sched
                if concept_fade_capsule
                else GearboxFadeSchedule(fade_start_step=None)
            )
        else:
            ephemeral_active = False
            ephemeral_kv_start = 0
            ephemeral_kv_end = 0
            ephemeral_fade_sched = GearboxFadeSchedule(fade_start_step=None)
        ephemeral_track_tokens = bool(
            gearbox_active
            or ephemeral_active
            or slot2_hook is not None
            or slot3_hook is not None
            or early_voice_hook is not None
            or anti_warmth_hook is not None
        )
        install_attn_fade_hooks = bool(
            ephemeral_active
            and ephemeral_kv_end > ephemeral_kv_start
            and ephemeral_fade_sched.fade_start_step is not None
        )
        if gearbox_active and gearbox_cfg is not None:
            gearbox_tel["clutch_objective"] = gearbox_cfg.clutch_objective
            gearbox_tel["attn_fade_hooks_installed"] = bool(
                ephemeral_active
                and ephemeral_fade_sched.fade_start_step is not None
                and gearbox_clutch_active
            )

        # Resolve initial TurnProbeIsolationSpec if provided or embedded in gb_route
        eff_iso = (
            TurnProbeIsolationSpec.from_dict(turn_probe_isolation)
            if isinstance(turn_probe_isolation, Mapping)
            else turn_probe_isolation
        )
        if (
            eff_iso is None
            and isinstance(gb_route, dict)
            and isinstance(gb_route.get("turn_probe_isolation"), dict)
        ):
            try:
                eff_iso = TurnProbeIsolationSpec.from_dict(gb_route["turn_probe_isolation"])
            except Exception:
                eff_iso = None

        state = _TorchHookState(
            style_type=config.style_type,
            style_coeff=s_coeff,
            slice_np=slice_np,
            beta=float(config.beta),
            max_delta_ratio=float(config.max_delta_ratio),
            clamp_prefill_mode=config.clamp_prefill_mode,
            is_v2_1=is_v2_1,
            skip_prefix_positions=int(config.skip_prefix_positions),
            v21_specs_by_layer=v21_specs_by_layer,
            v21_max_ratio_by_layer=v21_max_ratio_by_layer,
            concept_mode=config.concept_mode,
            concept_coeff=c_coeff,
            active_concept_np=active_concept_np,
            keyword_patches=config.keyword_patches,
            prompt_text_provided=(prompt_text is not None),
            tokenizer=tokenizer,
            logic_prompt_scaled_np=logic_np,
            is_first_pass=True,
            special_ids_sorted=sorted(merged_special),
            bridge_skip_prefix_positions=bridge_skip_prefix,
            bridge_marginal_max_delta_ratio=float(config.bridge_marginal_max_delta_ratio),
            bridge_combined_max_delta_ratio=float(config.bridge_combined_max_delta_ratio),
            bridge_src_banks=bridge_src_banks,
            bridge_dst_specs=bridge_dst_specs,
            bridge_telemetry=bridge_telemetry,
            gearbox_active=gearbox_active,
            gearbox_clutch_active=gearbox_clutch_active,
            gearbox_p_soft_np=gearbox_p_soft_np,
            gearbox_clutch_kv_start=gearbox_clutch_kv_start,
            gearbox_clutch_kv_end=gearbox_clutch_kv_end,
            gearbox_fade_schedule=gearbox_fade_sched,
            gearbox_telemetry=gearbox_tel,
            concepts_active=concepts_active,
            capsule_active=capsule_active,
            capsule_kv_start=capsule_kv_start,
            capsule_kv_end=capsule_kv_end,
            ephemeral_active=ephemeral_active,
            ephemeral_track_tokens=ephemeral_track_tokens,
            ephemeral_kv_start=ephemeral_kv_start,
            ephemeral_kv_end=ephemeral_kv_end,
            ephemeral_fade_schedule=ephemeral_fade_sched,
            faceted_concept_telemetry=concepts_tel,
            concept_atlas_telemetry=atlas_tel,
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
            turn_probe_isolation=eff_iso,
        )

        # 1. Register embedding forward hook (Gearbox clutch + Logic prefix replacement + clamp masks)
        def embed_hook(module: Any, args: Tuple[Any, ...], output: Any) -> Any:
            if not args or not isinstance(args[0], torch.Tensor):
                return output
            x = args[0]
            emb = output
            dev_tensors = self._get_device_tensors(state, emb.device)

            is_1d = x.ndim == 1
            x_2d = x.unsqueeze(0) if is_1d else x
            bsz, seq_len = x_2d.shape
            num_soft_replaced = 0

            if state.slot2_hook is not None or state.slot3_hook is not None:
                try:
                    state.current_chunk_token_ids = [
                        int(t) for t in x_2d[0].detach().cpu().tolist()
                    ]
                except Exception:
                    state.current_chunk_token_ids = None

            lp = dev_tensors.get("logic_prompt")
            num_total_soft = int(lp.shape[0]) if lp is not None else 0

            chunk_start = int(state.ephemeral_seen_tokens) if hasattr(state, "ephemeral_seen_tokens") else int(state.gearbox_seen_tokens)
            chunk_end = chunk_start + int(seq_len)

            if num_total_soft > 0 and state.is_first_pass and seq_len >= num_total_soft and lp is not None:
                p_cast = lp.to(dtype=emb.dtype)
                if is_1d:
                    emb = torch.cat([p_cast, emb[num_total_soft:, :]], dim=0)
                else:
                    p_bcast = p_cast.unsqueeze(0).expand(bsz, p_cast.shape[0], p_cast.shape[1])
                    emb = torch.cat([p_bcast, emb[:, num_total_soft:, :]], dim=1)
                state.is_first_pass = False
                num_soft_replaced = num_total_soft

            # 1a. Gearbox v2 chunked-prefill safe turn-local p_soft splice (capsule tokens embed naturally)
            if (
                state.gearbox_clutch_active
                and not state.gearbox_injected
                and "gearbox_p_soft" in dev_tensors
            ):
                ov_s = max(chunk_start, state.gearbox_clutch_kv_start)
                ov_e = min(chunk_end, state.gearbox_clutch_kv_end)
                if ov_s < ov_e:
                    gb_loc_s = ov_s - chunk_start
                    gb_loc_e = ov_e - chunk_start
                    p_s = ov_s - state.gearbox_clutch_kv_start
                    p_e = ov_e - state.gearbox_clutch_kv_start
                    p_slice = dev_tensors["gearbox_p_soft"][p_s:p_e, :].to(dtype=emb.dtype)
                    emb = emb.clone()
                    if is_1d:
                        emb[gb_loc_s:gb_loc_e, :] = p_slice
                    else:
                        emb[:, gb_loc_s:gb_loc_e, :] = p_slice.unsqueeze(0).expand(
                            bsz, p_slice.shape[0], p_slice.shape[1]
                        )
                if chunk_end >= state.gearbox_clutch_kv_end:
                    state.gearbox_injected = True

            # 1a-ii. Shared Turn-Local Ephemeral Span [Gearbox p_soft, Capsule Tokens] mask window
            eph_loc_s = 0
            eph_loc_e = 0
            if state.ephemeral_active and state.ephemeral_kv_end > state.ephemeral_kv_start:
                ov_e_s = max(chunk_start, state.ephemeral_kv_start)
                ov_e_e = min(chunk_end, state.ephemeral_kv_end)
                if ov_e_s < ov_e_e:
                    eph_loc_s = ov_e_s - chunk_start
                    eph_loc_e = ov_e_e - chunk_start
                if chunk_end >= state.ephemeral_kv_end:
                    state.ephemeral_injected = True
            if state.ephemeral_track_tokens:
                state.ephemeral_seen_tokens = chunk_end
                state.gearbox_seen_tokens = chunk_end

            # Automatic lexical match fallback if prompt_text was not explicitly passed
            if (
                state.concept_mode == "lexical_match_only"
                and not state.prompt_text_provided
                and not state.prompt_text_checked
                and state.tokenizer is not None
                and state.keyword_patches
            ):
                state.prompt_text_checked = True
                try:
                    raw_ids = x_2d[0, num_soft_replaced:].detach().cpu().tolist()
                    decoded = state.tokenizer.decode(raw_ids, skip_special_tokens=True)
                    matched_np = match_lexical_concept_vector(decoded, state.keyword_patches)
                    if matched_np is not None:
                        state.active_concept_np = matched_np
                        state.device_cache.clear()
                        dev_tensors = self._get_device_tensors(state, emb.device)
                except Exception:
                    pass

            # Build special control token & prefill mode mask: (B, L, 1) or (L, 1)
            if "special_ids" in dev_tensors:
                spec_ids = dev_tensors["special_ids"].to(device=x_2d.device)
                is_spec = (x_2d.unsqueeze(-1) == spec_ids).any(dim=-1)
                base_non_spec_mask = (~is_spec).to(device=emb.device, dtype=torch.float32).unsqueeze(-1)
            else:
                base_non_spec_mask = torch.ones((bsz, seq_len, 1), device=emb.device, dtype=torch.float32)
            if eph_loc_s < eph_loc_e:
                base_non_spec_mask = base_non_spec_mask.clone()
                base_non_spec_mask[:, eph_loc_s:eph_loc_e, :] = 0.0
            state.current_non_spec_mask = base_non_spec_mask[0] if is_1d else base_non_spec_mask

            if state.clamp_prefill_mode == "all":
                mask = torch.ones((bsz, seq_len, 1), device=emb.device, dtype=torch.float32)
                if eph_loc_s < eph_loc_e:
                    mask[:, eph_loc_s:eph_loc_e, :] = 0.0
            else:
                mask = base_non_spec_mask

            if num_soft_replaced > 0:
                mask = mask.clone()
                mask[:, :num_soft_replaced, :] = 0.0

            # v2.1 Attention Sink protection: mask skip_prefix_positions AFTER num_soft_replaced
            if (
                state.is_v2_1
                and state.skip_prefix_positions > 0
                and (not state.ephemeral_track_tokens or chunk_start == 0)
                and seq_len > (num_soft_replaced + state.skip_prefix_positions)
            ):
                n_skip = min(num_soft_replaced + state.skip_prefix_positions, seq_len)
                mask = mask.clone()
                mask[:, :n_skip, :] = 0.0

            if seq_len > 1 and state.clamp_prefill_mode == "decode_or_last":
                mask = mask.clone()
                mask[:, :-1, :] = 0.0

            state.current_clamp_mask = mask[0] if is_1d else mask

            # Dedicated bridge probe mask (never zeroes [:, :-1, :] under decode_or_last,
            # and protects attention sinks AFTER num_soft_replaced)
            b_mask = base_non_spec_mask.clone()
            if num_soft_replaced > 0:
                b_mask[:, :num_soft_replaced, :] = 0.0
            if (
                state.bridge_skip_prefix_positions > 0
                and seq_len > 1
                and (not state.ephemeral_track_tokens or chunk_start == 0)
                and seq_len > (num_soft_replaced + state.bridge_skip_prefix_positions)
            ):
                b_mask[:, : (num_soft_replaced + state.bridge_skip_prefix_positions), :] = 0.0
            state.current_bridge_probe_mask = b_mask[0] if is_1d else b_mask

            return emb

        self._hook_handles.append(embed.register_forward_hook(embed_hook))

        def _build_fallback_bridge_mask(h_tensor: Any, n_skip: int) -> Any:
            seq_len = int(h_tensor.shape[-2])
            mask_fb = torch.ones((*h_tensor.shape[:-1], 1), device=h_tensor.device, dtype=torch.float32)
            if n_skip > 0 and seq_len > 1 and seq_len > n_skip:
                mask_fb[..., :n_skip, :] = 0.0
            return mask_fb

        # 2. Register unified layer forward hooks on target layers (union of ALL active slots!)
        # Fixed layer execution order: ("slot2", "style", "slot3") + shared-layer joint norm ceiling
        style_set = set(config.style_layers)
        concept_set = set(config.concept_layers)
        slice_set = set(v21_specs_by_layer.keys())
        bridge_src_set = set(bridge_src_banks.keys())
        bridge_dst_set = set(bridge_dst_specs.keys())
        target_indices = sorted(
            idx
            for idx in (
                style_set
                | concept_set
                | slice_set
                | bridge_src_set
                | bridge_dst_set
                | ev_layer_set
                | aw_layer_set
                | s2_layer_set
                | s3_probe_set
                | s3_steer_set
                | cohab_shared_layers
            )
            if 0 <= idx < num_layers
        )

        for idx in target_indices:
            is_style = idx in style_set
            is_concept = idx in concept_set
            has_v21 = idx in slice_set
            is_bridge_src = idx in bridge_src_set
            is_bridge_dst = idx in bridge_dst_set
            is_ev = idx in ev_layer_set
            is_aw = idx in aw_layer_set
            is_slot2 = idx in s2_layer_set
            is_slot3_probe = idx in s3_probe_set
            is_slot3_steer = idx in s3_steer_set
            is_cohab_shared = idx in cohab_shared_layers

            def _make_layer_hook(
                layer_idx: int,
                do_style: bool,
                do_concept: bool,
                do_v21: bool,
                do_b_src: bool,
                do_b_dst: bool,
                do_ev: bool,
                do_aw: bool,
                do_slot2: bool,
                do_slot3_probe: bool,
                do_slot3_steer: bool,
                do_cohab_shared: bool,
            ) -> Any:
                def layer_hook(module: Any, args: Tuple[Any, ...], output: Any) -> Any:
                    is_tuple = isinstance(output, tuple)
                    h = output[0] if is_tuple else output
                    h_in = h
                    orig_dtype = h.dtype
                    seq_len_h = int(h.shape[-2])
                    dev_tensors = self._get_device_tensors(state, h.device)

                    # 0. Upstream Bridge Probe Observation (read-only on raw h_in BEFORE any layer steering!)
                    bridge_probe_mask_cached: Optional[Any] = None
                    if do_b_src:
                        src_bank = self._get_bridge_src_device_bank(state, layer_idx, h_in.device)
                        if src_bank is not None:
                            b_mask = state.current_bridge_probe_mask
                            if b_mask is None or int(b_mask.shape[-2]) != seq_len_h:
                                bridge_probe_mask_cached = _build_fallback_bridge_mask(
                                    h_in, state.bridge_skip_prefix_positions
                                )
                            else:
                                bridge_probe_mask_cached = b_mask.to(
                                    device=h_in.device, dtype=torch.float32
                                )

                            x_raw_f32 = h_in.to(torch.float32)
                            pre_all = F.linear(
                                x_raw_f32, src_bank["W_probe_all"], src_bank["b_probe_all"]
                            )
                            f_all = (
                                F.relu(pre_all)
                                * (pre_all > src_bank["theta_probe_all"]).to(torch.float32)
                                * bridge_probe_mask_cached
                            )
                            norm_all = torch.clamp(
                                f_all / torch.clamp(src_bank["ref_p75_probe_all"], min=1e-4),
                                0.0,
                                3.0,
                            )
                            batch_shape = tuple(int(d) for d in h_in.shape[:-2])
                            if seq_len_h > 1:
                                causal_all = torch.cummax(norm_all, dim=-2).values
                                state.bridge_pending_all[layer_idx] = causal_all
                                state.bridge_ctx_all[layer_idx] = causal_all[..., -1:, :]
                                state.bridge_src_batch_shape[layer_idx] = batch_shape
                            else:
                                prev_ctx = state.bridge_ctx_all.get(layer_idx)
                                if (
                                    prev_ctx is not None
                                    and state.bridge_src_batch_shape.get(layer_idx) == batch_shape
                                ):
                                    latched = torch.maximum(
                                        prev_ctx.to(device=h_in.device, dtype=torch.float32),
                                        norm_all,
                                    )
                                else:
                                    latched = norm_all
                                    state.bridge_src_batch_shape[layer_idx] = batch_shape
                                state.bridge_ctx_all[layer_idx] = latched
                                state.bridge_pending_all[layer_idx] = latched

                    modified = False
                    slots_applied: List[str] = []
                    delta_s2_f32: Optional[Any] = None
                    delta_style_f32: Optional[Any] = None
                    delta_s3_f32: Optional[Any] = None
                    h_after_s2 = h_in
                    do_slot2_here = bool(do_slot2 and state.slot2_hook is not None)
                    do_slot3_steer_here = bool(do_slot3_steer and state.slot3_hook is not None)

                    # 0b. Optional #054 AntiWarmthShell & EarlyVoiceProjector (L6–L16, strictly BEFORE Slot 2 / Style / Slot 3)
                    early_modified = False
                    if do_aw and state.anti_warmth_hook is not None:
                        h_aw_out = state.anti_warmth_hook.apply_layer(layer_idx, h_in)
                        if h_aw_out is not h_in:
                            h_in = h_aw_out
                            early_modified = True
                            modified = True
                            slots_applied.append("anti_warmth")
                    if do_ev and state.early_voice_hook is not None:
                        h_ev_out = state.early_voice_hook.apply_layer(layer_idx, h_in)
                        if h_ev_out is not h_in:
                            h_in = h_ev_out
                            early_modified = True
                            modified = True
                            slots_applied.append("early_voice")
                    if early_modified:
                        h_after_s2 = h_in

                    # 1. SLOT 2: Zero-Synthetic Multi-Topic Cognition Hook (evaluates on clean h_in)
                    if do_slot2_here and state.slot2_hook is not None:
                        h_s2_out = state.slot2_hook.apply_layer(layer_idx, h_in)
                        h_after_s2 = h_s2_out
                        if h_s2_out is not h_in:
                            delta_s2_f32 = h_s2_out.to(dtype=torch.float32) - h_in.to(dtype=torch.float32)
                        modified = True
                        slots_applied.append("slot2")

                    # 2. STYLE / v2.1 Slices / Bridges / Lexical Concept (`style_before_attitude`)
                    h_style_in = h_in if state.cohab_parallel_clean_readout else h_after_s2
                    h = h_style_in
                    style_modified = False
                    mask = state.current_clamp_mask
                    if mask is None or int(mask.shape[-2]) != seq_len_h:
                        mask_eff: Any = 1.0
                        bridge_mask_eff: Optional[Any] = None
                    else:
                        mask_eff = mask.to(device=h.device, dtype=torch.float32)
                        bridge_mask_eff = mask_eff

                    if do_v21 or do_b_dst:
                        x_f32: Optional[Any] = None
                        delta_base_raw: Optional[Any] = None
                        delta_bridge_raw: Optional[Any] = None
                        norm_x: Optional[Any] = None

                        if do_v21:
                            v21_slices = self._get_v21_layer_device_slices(
                                state, layer_idx, h.device
                            )
                            if v21_slices:
                                x_f32 = h.to(torch.float32)
                                for sl in v21_slices:
                                    d_slice: Optional[Any] = None
                                    if "W_enc_pos" in sl and sl["eff_alpha_pos"] > 0.0:
                                        pre_pos = F.linear(
                                            x_f32, sl["W_enc_pos"], sl["b_enc_pos"]
                                        )
                                        theta_eff = sl["theta_eff_pos"]
                                        if sl["is_sensitized"]:
                                            active_pos = pre_pos > theta_eff
                                        else:
                                            active_pos = (pre_pos > theta_eff) & (pre_pos > 0.0)
                                        boost = sl["eff_alpha_pos"] * sl["target_levels_pos"]

                                        if sl["clamp_mode"] == "group_a_active_only":
                                            delta_f_pos = torch.where(
                                                active_pos, boost, torch.zeros_like(pre_pos)
                                            )
                                        else:
                                            bw = torch.clamp(sl["band_width_pos"], min=1e-6)
                                            in_band = (
                                                (~active_pos)
                                                & (pre_pos >= (theta_eff - bw))
                                                & (pre_pos <= theta_eff)
                                            )
                                            band_pos = torch.clamp(
                                                (pre_pos - (theta_eff - bw)) / bw, 0.0, 1.0
                                            )
                                            soft_floor = boost * (0.25 + 0.75 * band_pos)
                                            delta_f_pos = torch.where(
                                                active_pos,
                                                boost,
                                                torch.where(
                                                    in_band, soft_floor, torch.zeros_like(pre_pos)
                                                ),
                                            )

                                        d_pos = (delta_f_pos * mask_eff) @ sl["W_dec_pos_T"]
                                        d_slice = d_pos

                                    if "W_enc_neg" in sl and sl["eff_alpha_neg"] > 0.0:
                                        pre_neg = F.linear(
                                            x_f32, sl["W_enc_neg"], sl["b_enc_neg"]
                                        )
                                        theta_neg = sl["theta_neg"]
                                        f_neg = F.relu(pre_neg) * (pre_neg > theta_neg).to(
                                            torch.float32
                                        )
                                        active_neg = f_neg > 0.0
                                        eff_a_neg = sl["eff_alpha_neg"]

                                        if eff_a_neg <= 1.0:
                                            delta_f_neg = torch.where(
                                                active_neg,
                                                -eff_a_neg * f_neg,
                                                torch.zeros_like(pre_neg),
                                            )
                                        else:
                                            bw_neg = torch.clamp(sl["band_width_neg"], min=1e-6)
                                            in_band_neg = (
                                                (~active_neg)
                                                & (pre_neg >= (theta_neg - bw_neg))
                                                & (pre_neg <= theta_neg)
                                            )
                                            band_coef = min(eff_a_neg - 1.0, 1.0)
                                            band_atten = -band_coef * F.relu(pre_neg)
                                            delta_f_neg = torch.where(
                                                active_neg,
                                                -1.0 * f_neg,
                                                torch.where(
                                                    in_band_neg,
                                                    band_atten,
                                                    torch.zeros_like(pre_neg),
                                                ),
                                            )

                                        d_neg = (delta_f_neg * mask_eff) @ sl["W_dec_neg_T"]
                                        d_slice = d_neg if d_slice is None else (d_slice + d_neg)

                                    if d_slice is not None:
                                        sl_cap = sl["sl_max_delta_ratio"]
                                        if sl_cap is not None:
                                            if norm_x is None:
                                                norm_x = torch.linalg.vector_norm(
                                                    x_f32, ord=2, dim=-1, keepdim=True
                                                )
                                            norm_ds = torch.linalg.vector_norm(
                                                d_slice, ord=2, dim=-1, keepdim=True
                                            )
                                            s_scale = torch.where(
                                                norm_ds > sl_cap * norm_x,
                                                (sl_cap * norm_x) / torch.clamp(norm_ds, min=1e-12),
                                                torch.ones_like(norm_ds),
                                            )
                                            d_slice = d_slice * s_scale
                                        delta_base_raw = (
                                            d_slice
                                            if delta_base_raw is None
                                            else (delta_base_raw + d_slice)
                                        )

                        if do_b_dst:
                            dst_bridges = self._get_bridge_dst_device_items(
                                state, layer_idx, h.device
                            )
                            if dst_bridges:
                                if bridge_mask_eff is None:
                                    if bridge_probe_mask_cached is not None:
                                        bridge_mask_eff = bridge_probe_mask_cached
                                    else:
                                        b_mask = state.current_bridge_probe_mask
                                        if b_mask is None or int(b_mask.shape[-2]) != seq_len_h:
                                            bridge_mask_eff = _build_fallback_bridge_mask(
                                                h, state.bridge_skip_prefix_positions
                                            )
                                        else:
                                            bridge_mask_eff = b_mask.to(
                                                device=h.device, dtype=torch.float32
                                            )

                                for pb in dst_bridges:
                                    tel = state.bridge_telemetry[pb["bridge_id"]]
                                    src_tensor = state.bridge_pending_all.get(pb["src_layer"])
                                    if src_tensor is None:
                                        src_tensor = state.bridge_ctx_all.get(pb["src_layer"])
                                    if src_tensor is None:
                                        tel["dormant_steps"] += 1
                                        continue

                                    a_t = src_tensor[..., pb["a_start"] : pb["a_end"]].to(
                                        device=h.device, dtype=torch.float32
                                    )
                                    b_t = src_tensor[..., pb["b_start"] : pb["b_end"]].to(
                                        device=h.device, dtype=torch.float32
                                    )
                                    if int(a_t.shape[-2]) == 1 and seq_len_h > 1:
                                        a_t = a_t.expand(*h.shape[:-1], pb["k_a"])
                                        b_t = b_t.expand(*h.shape[:-1], pb["k_b"])

                                    prefix_shape = a_t.shape[:-1]
                                    phi_t = (a_t.unsqueeze(-1) * b_t.unsqueeze(-2)).reshape(
                                        *prefix_shape, pb["k_a"] * pb["k_b"]
                                    )
                                    u_t = phi_t @ pb["M_pos_T"]
                                    s_raw = torch.tanh(
                                        u_t / (pb["C_target_levels_pos"] + 1e-6)
                                    )
                                    s_bridge = torch.where(
                                        s_raw > pb["gate_deadzone"],
                                        s_raw,
                                        torch.zeros_like(s_raw),
                                    )

                                    max_s_val = float(s_bridge.max().item())
                                    if max_s_val <= 0.0:
                                        tel["dormant_steps"] += 1
                                        continue

                                    tel["triggered"] = True
                                    tel["active_steps"] += 1
                                    if max_s_val > tel["max_gate_s"]:
                                        tel["max_gate_s"] = max_s_val
                                    tel["_sum_mean_gate_s"] += float(s_bridge.mean().item())
                                    tel["mean_gate_s"] = (
                                        tel["_sum_mean_gate_s"] / tel["active_steps"]
                                    )

                                    if x_f32 is None:
                                        x_f32 = h.to(torch.float32)
                                    x_in = (
                                        (x_f32 - pb["C_b_dec"])
                                        if (
                                            pb["apply_b_dec_to_input_C"]
                                            and pb["C_b_dec"] is not None
                                        )
                                        else x_f32
                                    )

                                    d_bridge: Optional[Any] = None
                                    if pb["eff_alpha_pos"] > 0.0:
                                        pre_pos = F.linear(
                                            x_in, pb["C_W_enc_pos"], pb["C_b_enc_pos"]
                                        )
                                        theta_eff = (
                                            pb["C_theta_base_pos"]
                                            - pb["sensitization_kappa"]
                                            * s_bridge
                                            * pb["C_sensitivity_G_pos"]
                                        )
                                        sensitized_active_pos = pre_pos > theta_eff
                                        active_pos = torch.where(
                                            s_bridge > 0.0,
                                            sensitized_active_pos,
                                            (pre_pos > pb["C_theta_base_pos"]) & (pre_pos > 0.0),
                                        )
                                        boost = (
                                            pb["eff_alpha_pos"]
                                            * s_bridge
                                            * pb["C_target_levels_pos"]
                                        )
                                        if pb["clamp_mode"] == "group_a_active_only":
                                            delta_f_pos = torch.where(
                                                active_pos, boost, torch.zeros_like(pre_pos)
                                            )
                                        else:
                                            bw = torch.clamp(pb["C_band_width_pos"], min=1e-6)
                                            in_band = (
                                                (~active_pos)
                                                & (pre_pos >= (theta_eff - bw))
                                                & (pre_pos <= theta_eff)
                                            )
                                            band_pos = torch.clamp(
                                                (pre_pos - (theta_eff - bw)) / bw, 0.0, 1.0
                                            )
                                            soft_floor = boost * (0.25 + 0.75 * band_pos)
                                            delta_f_pos = torch.where(
                                                active_pos,
                                                boost,
                                                torch.where(
                                                    in_band, soft_floor, torch.zeros_like(pre_pos)
                                                ),
                                            )
                                        if (
                                            pb["has_direct_anchor"]
                                            and pb["C_direct_anchor_mask"] is not None
                                        ):
                                            high_conf_gate = (
                                                s_bridge >= pb["direct_gate_min"]
                                            ).to(torch.float32)
                                            direct_drive = (
                                                (pb["direct_floor_scale"] * boost)
                                                * pb["C_direct_anchor_mask"]
                                                * high_conf_gate
                                            )
                                            delta_f_pos = torch.maximum(delta_f_pos, direct_drive)
                                        d_bridge = (delta_f_pos * bridge_mask_eff) @ pb[
                                            "C_W_dec_pos_T"
                                        ]

                                    if pb["has_neg"] and pb["eff_alpha_neg"] > 0.0:
                                        pre_neg = F.linear(
                                            x_in, pb["C_W_enc_neg"], pb["C_b_enc_neg"]
                                        )
                                        f_neg = F.relu(pre_neg) * (
                                            pre_neg > pb["C_theta_neg"]
                                        ).to(torch.float32)
                                        eff_a_neg_t = torch.clamp(
                                            pb["eff_alpha_neg"]
                                            * s_bridge.mean(dim=-1, keepdim=True),
                                            max=1.0,
                                        )
                                        delta_f_neg = (
                                            torch.where(
                                                f_neg > 0.0,
                                                -eff_a_neg_t * f_neg,
                                                torch.zeros_like(f_neg),
                                            )
                                            * bridge_mask_eff
                                        )
                                        d_neg = delta_f_neg @ pb["C_W_dec_neg_T"]
                                        d_bridge = (
                                            d_neg if d_bridge is None else (d_bridge + d_neg)
                                        )

                                    if d_bridge is not None:
                                        if norm_x is None:
                                            norm_x = torch.linalg.vector_norm(
                                                x_f32, ord=2, dim=-1, keepdim=True
                                            )
                                        norm_db = torch.linalg.vector_norm(
                                            d_bridge, ord=2, dim=-1, keepdim=True
                                        )
                                        b_cap = pb["max_delta_ratio"]
                                        if b_cap is not None:
                                            b_scale = torch.where(
                                                norm_db > b_cap * norm_x,
                                                (b_cap * norm_x) / torch.clamp(norm_db, min=1e-12),
                                                torch.ones_like(norm_db),
                                            )
                                            d_bridge = d_bridge * b_scale
                                            norm_db_eff = norm_db * b_scale
                                        else:
                                            norm_db_eff = norm_db

                                        ratio_t = torch.where(
                                            norm_x > 1e-12,
                                            norm_db_eff / torch.clamp(norm_x, min=1e-12),
                                            torch.zeros_like(norm_x),
                                        )
                                        max_r = float(ratio_t.max().item())
                                        if max_r > tel["max_delta_norm_ratio"]:
                                            tel["max_delta_norm_ratio"] = max_r

                                        delta_bridge_raw = (
                                            d_bridge
                                            if delta_bridge_raw is None
                                            else (delta_bridge_raw + d_bridge)
                                        )

                        if delta_base_raw is not None or delta_bridge_raw is not None:
                            layer_max_ratio = state.v21_max_ratio_by_layer.get(
                                layer_idx, state.max_delta_ratio
                            )
                            if norm_x is None:
                                norm_x = torch.linalg.vector_norm(
                                    x_f32, ord=2, dim=-1, keepdim=True
                                )
                            if (
                                state.bridge_marginal_max_delta_ratio > 0.0
                                and delta_base_raw is not None
                                and delta_bridge_raw is not None
                            ):
                                norm_dbase = torch.linalg.vector_norm(
                                    delta_base_raw, ord=2, dim=-1, keepdim=True
                                )
                                base_scale = torch.where(
                                    norm_dbase > layer_max_ratio * norm_x,
                                    (layer_max_ratio * norm_x)
                                    / torch.clamp(norm_dbase, min=1e-12),
                                    torch.ones_like(norm_dbase),
                                )
                                delta_base_capped = delta_base_raw * base_scale

                                marg_cap = float(state.bridge_marginal_max_delta_ratio)
                                norm_dbridge = torch.linalg.vector_norm(
                                    delta_bridge_raw, ord=2, dim=-1, keepdim=True
                                )
                                bridge_scale = torch.where(
                                    norm_dbridge > marg_cap * norm_x,
                                    (marg_cap * norm_x) / torch.clamp(norm_dbridge, min=1e-12),
                                    torch.ones_like(norm_dbridge),
                                )
                                delta_bridge_capped = delta_bridge_raw * bridge_scale

                                delta_sum = delta_base_capped + delta_bridge_capped
                                combined_cap = max(
                                    layer_max_ratio, float(state.bridge_combined_max_delta_ratio)
                                )
                                norm_sum = torch.linalg.vector_norm(
                                    delta_sum, ord=2, dim=-1, keepdim=True
                                )
                                comb_scale = torch.where(
                                    norm_sum > combined_cap * norm_x,
                                    (combined_cap * norm_x) / torch.clamp(norm_sum, min=1e-12),
                                    torch.ones_like(norm_sum),
                                )
                                h = h + (delta_sum * comb_scale).to(orig_dtype)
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
                                norm_dx = torch.linalg.vector_norm(
                                    delta_x_raw, ord=2, dim=-1, keepdim=True
                                )
                                scale = torch.where(
                                    norm_dx > layer_max_ratio * norm_x,
                                    (layer_max_ratio * norm_x) / torch.clamp(norm_dx, min=1e-12),
                                    torch.ones_like(norm_dx),
                                )
                                h = h + (delta_x_raw * scale).to(orig_dtype)
                            style_modified = True
                    elif not state.is_v2_1 and do_style and state.style_coeff > 0.0:
                        if state.style_type == "sae_soft_clamp" and "W_enc_slice" in dev_tensors:
                            x_f32 = h.to(torch.float32)
                            z = F.linear(
                                x_f32, dev_tensors["W_enc_slice"], dev_tensors["b_enc_slice"]
                            )
                            f = F.relu(z) * (z > dev_tensors["theta_slice"]).to(torch.float32)
                            soft_gap = F.softplus(
                                dev_tensors["target_levels"] - f, beta=state.beta
                            )
                            delta_f = (state.style_coeff * soft_gap) * mask_eff
                            delta_x = delta_f @ dev_tensors["W_dec_slice_T"]

                            norm_x = torch.linalg.vector_norm(x_f32, ord=2, dim=-1, keepdim=True)
                            norm_dx = torch.linalg.vector_norm(delta_x, ord=2, dim=-1, keepdim=True)
                            scale = torch.clamp(
                                (state.max_delta_ratio * norm_x) / (norm_dx + 1e-6), max=1.0
                            )
                            h = h + (delta_x * scale).to(orig_dtype)
                            style_modified = True

                    if (
                        do_concept
                        and state.concept_mode == "lexical_match_only"
                        and state.concept_coeff > 0.0
                        and "concept_vec" in dev_tensors
                    ):
                        delta_c = (state.concept_coeff * dev_tensors["concept_vec"]) * mask_eff
                        h = h + delta_c.to(orig_dtype)
                        style_modified = True

                    h_after_style = h
                    if style_modified:
                        delta_style_f32 = h_after_style.to(dtype=torch.float32) - h_style_in.to(
                            dtype=torch.float32
                        )
                        modified = True
                        slots_applied.append("style")

                    # 3. SLOT 3: ValueForest + Token-0 LeadAntiCapitulationSpec
                    h_s3_out = h_after_style
                    if state.slot3_hook is not None:
                        if do_slot3_probe:
                            h_probe_src = h_in if state.cohab_parallel_clean_readout else h_after_style
                            state.slot3_hook.apply_upstream_layer(
                                layer_idx, h_probe_src, token_ids=state.current_chunk_token_ids
                            )
                        if do_slot3_steer_here:
                            h_s3_in = h_after_style
                            h_s3_out = state.slot3_hook.apply_downstream_layer(
                                layer_idx, h_s3_in, token_ids=state.current_chunk_token_ids
                            )
                            if h_s3_out is not h_s3_in:
                                delta_s3_f32 = h_s3_out.to(dtype=torch.float32) - h_s3_in.to(
                                    dtype=torch.float32
                                )
                            modified = True
                            slots_applied.append("slot3")

                    # 4. Runtime 1D `active_delta` Dynamic Orthogonalization (#048/#055) + Shared-Layer Joint Ceiling
                    if (
                        do_slot2_here
                        and do_slot3_steer_here
                        and state.cohab_dynamic_ortho_mode in ("active_delta", "slot2_orth_to_slot3")
                    ):
                        if delta_s2_f32 is not None and delta_s3_f32 is not None:
                            delta_s2_f32 = project_out_active_delta_1d(
                                delta_s2_f32,
                                delta_s3_f32,
                                layer=layer_idx,
                                audit_by_layer=state.cohab_dynamic_ortho_audit_by_layer,
                            )
                        elif delta_s2_f32 is not None:
                            delta_s2_f32 = project_out_active_delta_1d(
                                delta_s2_f32,
                                torch.zeros_like(delta_s2_f32),
                                layer=layer_idx,
                                audit_by_layer=state.cohab_dynamic_ortho_audit_by_layer,
                            )
                        elif delta_s3_f32 is not None:
                            _ = project_out_active_delta_1d(
                                torch.zeros_like(delta_s3_f32),
                                delta_s3_f32,
                                layer=layer_idx,
                                audit_by_layer=state.cohab_dynamic_ortho_audit_by_layer,
                            )
                        else:
                            z_f32 = torch.zeros_like(h_in, dtype=torch.float32)
                            _ = project_out_active_delta_1d(
                                z_f32,
                                z_f32,
                                layer=layer_idx,
                                audit_by_layer=state.cohab_dynamic_ortho_audit_by_layer,
                            )

                    is_cohab_shared_cap = bool(
                        do_cohab_shared and state.cohab_joint_max_delta_ratio is not None
                    )
                    active_deltas = [
                        d
                        for d in (delta_s2_f32, delta_style_f32, delta_s3_f32)
                        if d is not None
                    ]

                    if not active_deltas:
                        if modified and is_cohab_shared_cap:
                            rec = state.cohab_joint_audit_by_layer.setdefault(
                                layer_idx,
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
                            return (h_in,) + output[1:] if is_tuple else h_in
                        return output

                    if (
                        not is_cohab_shared_cap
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
                        delta_total = active_deltas[0]
                        for d_extra in active_deltas[1:]:
                            delta_total = delta_total + d_extra
                        if is_cohab_shared_cap:
                            h = _apply_joint_ceiling_on_delta_and_audit(
                                state, layer_idx, h_in, delta_total, slots_applied
                            )
                        else:
                            h0_f32 = h_in.to(dtype=torch.float32)
                            d_norm = torch.sqrt(
                                torch.clamp(
                                    torch.sum(delta_total * delta_total, dim=-1, keepdim=True),
                                    min=0.0,
                                )
                            )
                            h = torch.where(
                                d_norm > 0.0, (h0_f32 + delta_total).to(dtype=orig_dtype), h_in
                            )

                    if not modified:
                        return output
                    if is_tuple:
                        return (h,) + output[1:]
                    return h

                return layer_hook

            handle = layers[idx].register_forward_hook(
                _make_layer_hook(
                    idx,
                    is_style,
                    is_concept,
                    has_v21,
                    is_bridge_src,
                    is_bridge_dst,
                    is_ev,
                    is_aw,
                    is_slot2,
                    is_slot3_probe,
                    is_slot3_steer,
                    is_cohab_shared,
                )
            )
            self._hook_handles.append(handle)

        # 3. Register self_attn-only additive mask fade pre/post hooks for Gearbox v2 + Capsule
        # Fast-path: skip ALL self_attn hook registration when fade_start_step is None!
        if install_attn_fade_hooks:
            attn_entries: List[Tuple[int, Any]] = []
            for l_idx, layer in enumerate(layers):
                attn = (
                    getattr(layer, "self_attn", None)
                    or getattr(layer, "attn", None)
                    or getattr(layer, "attention", None)
                )
                if attn is not None:
                    attn_entries.append((l_idx, attn))

            if attn_entries:
                last_attn_idx, last_attn_mod = attn_entries[-1]

                def _resolve_attn_sig(attn_mod: Any) -> Tuple[Optional[int], Optional[int], bool]:
                    try:
                        sig = inspect.signature(attn_mod.forward)
                        params = list(sig.parameters.values())
                    except Exception:
                        return None, None, True
                    mask_idx_p: Optional[int] = None
                    cache_idx_p: Optional[int] = None
                    accepts_kw = False
                    for idx_p, p in enumerate(params):
                        if p.kind == inspect.Parameter.VAR_KEYWORD:
                            accepts_kw = True
                        if p.name == "attention_mask":
                            mask_idx_p = idx_p
                            if p.kind in (
                                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                inspect.Parameter.KEYWORD_ONLY,
                            ):
                                accepts_kw = True
                        elif p.name in ("past_key_values", "past_key_value", "cache") and cache_idx_p is None:
                            cache_idx_p = idx_p
                    return mask_idx_p, cache_idx_p, accepts_kw

                def _extract_past_len(pkv: Any, l_idx: int) -> Optional[int]:
                    if pkv is None:
                        return None
                    if hasattr(pkv, "get_seq_length") and callable(pkv.get_seq_length):
                        try:
                            return int(pkv.get_seq_length(l_idx))
                        except TypeError:
                            try:
                                return int(pkv.get_seq_length())
                            except Exception:
                                return None
                        except Exception:
                            return None
                    if hasattr(pkv, "offset"):
                        try:
                            return int(pkv.offset)
                        except Exception:
                            return None
                    if isinstance(pkv, (tuple, list)) and len(pkv) > 0:
                        first = pkv[0]
                        if isinstance(first, torch.Tensor) and first.ndim >= 2:
                            return int(first.shape[-2])
                        if (
                            isinstance(first, (tuple, list))
                            and len(first) > 0
                            and isinstance(first[0], torch.Tensor)
                        ):
                            return int(first[0].shape[-2])
                    return None

                for l_idx, attn_mod in attn_entries:
                    m_idx, c_idx, acc_kw = _resolve_attn_sig(attn_mod)
                    is_last_a = (attn_mod is last_attn_mod and l_idx == last_attn_idx)

                    def _make_attn_pre_hook(
                        attn_layer_idx: int,
                        mask_pos_idx: Optional[int],
                        cache_pos_idx: Optional[int],
                        accepts_mask_kw: bool,
                        is_last: bool,
                    ) -> Any:
                        def attn_pre_hook(
                            module: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
                        ) -> Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]]:
                            if not state.ephemeral_active or not state.ephemeral_injected:
                                return None
                            hidden_states = (
                                kwargs.get("hidden_states")
                                if "hidden_states" in kwargs
                                else (args[0] if args and isinstance(args[0], torch.Tensor) else None)
                            )
                            if hidden_states is None or hidden_states.ndim < 2:
                                return None
                            seq_len = int(hidden_states.shape[-2])
                            if seq_len != 1:
                                return None

                            pkv = None
                            for k_name in ("past_key_values", "past_key_value", "cache"):
                                if k_name in kwargs:
                                    pkv = kwargs[k_name]
                                    break
                            if pkv is None and cache_pos_idx is not None and cache_pos_idx < len(args):
                                pkv = args[cache_pos_idx]
                            past_len = _extract_past_len(pkv, attn_layer_idx)
                            if past_len is None:
                                return None

                            kv_len = int(past_len) + 1
                            step_idx = int(state.ephemeral_decode_step)
                            bias_val = float(state.ephemeral_fade_schedule.bias_for_step(step_idx))
                            if is_last:
                                state._pending_ephemeral_step = (step_idx, kv_len, bias_val)

                            if bias_val >= 0.0 or state.ephemeral_kv_end > kv_len:
                                return None

                            mask_in_kw = "attention_mask" in kwargs
                            attn_mask = (
                                kwargs["attention_mask"]
                                if mask_in_kw
                                else (
                                    args[mask_pos_idx]
                                    if (mask_pos_idx is not None and mask_pos_idx < len(args))
                                    else None
                                )
                            )
                            mask_len = (
                                max(kv_len, int(attn_mask.shape[-1]))
                                if (isinstance(attn_mask, torch.Tensor) and attn_mask.ndim >= 1)
                                else kv_len
                            )
                            add_mask = torch.zeros(
                                (1, 1, 1, mask_len),
                                device=hidden_states.device,
                                dtype=hidden_states.dtype,
                            )
                            add_mask[..., state.ephemeral_kv_start : state.ephemeral_kv_end] = bias_val

                            if attn_mask is None:
                                merged_mask = add_mask
                            elif isinstance(attn_mask, torch.Tensor):
                                am = attn_mask
                                if am.ndim == 2:
                                    am = am[:, None, None, :]
                                elif am.ndim == 3:
                                    am = am[:, None, :, :]
                                if am.dtype == torch.bool:
                                    merged_mask = (
                                        torch.where(am, 0.0, -10000.0).to(
                                            device=hidden_states.device, dtype=hidden_states.dtype
                                        )
                                        + add_mask
                                    )
                                else:
                                    merged_mask = (
                                        am.to(device=hidden_states.device, dtype=hidden_states.dtype)
                                        + add_mask
                                    )
                            else:
                                merged_mask = add_mask

                            if mask_in_kw:
                                new_kwargs = dict(kwargs)
                                new_kwargs["attention_mask"] = merged_mask
                                return args, new_kwargs
                            if mask_pos_idx is not None and mask_pos_idx < len(args):
                                new_args = list(args)
                                new_args[mask_pos_idx] = merged_mask
                                return tuple(new_args), kwargs
                            if accepts_mask_kw:
                                new_kwargs = dict(kwargs)
                                new_kwargs["attention_mask"] = merged_mask
                                return args, new_kwargs
                            return None

                        return attn_pre_hook

                    self._hook_handles.append(
                        attn_mod.register_forward_pre_hook(
                            _make_attn_pre_hook(l_idx, m_idx, c_idx, acc_kw, is_last_a),
                            with_kwargs=True,
                        )
                    )

                def last_attn_post_hook(module: Any, args: Tuple[Any, ...], output: Any) -> None:
                    if state._pending_ephemeral_step is None:
                        return
                    step_idx, kv_len, bias_val = state._pending_ephemeral_step
                    state._pending_ephemeral_step = None
                    state.ephemeral_decode_step = step_idx + 1
                    if state.gearbox_clutch_active:
                        state.gearbox_telemetry["last_fade_bias"] = bias_val
                        if bias_val < 0.0:
                            state.gearbox_telemetry["fade_steps_applied"] += 1
                        state.gearbox_step_audit.append(
                            {"decode_step": step_idx, "kv_len": kv_len, "bias": bias_val}
                        )
                        state.gearbox_decode_step = state.ephemeral_decode_step
                        state.gearbox_telemetry["decode_step"] = state.ephemeral_decode_step
                    if state.capsule_active:
                        state.faceted_concept_telemetry["last_fade_bias"] = bias_val
                        if bias_val < 0.0:
                            state.faceted_concept_telemetry["fade_steps_applied"] += 1
                        state.faceted_concept_telemetry["decode_step"] = state.ephemeral_decode_step

                self._hook_handles.append(last_attn_mod.register_forward_hook(last_attn_post_hook))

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
        for handle in self._hook_handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._hook_handles.clear()

    @staticmethod
    def _infer_model_device(model: Any) -> Any:
        import torch

        if hasattr(model, "device"):
            return model.device
        try:
            return next(model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def extract_layer_activations(
        self,
        model: Any,
        tokenizer: Any,
        texts: Sequence[str],
        target_layer: int,
        exclude_special_tokens: bool = True,
        pooling: str = "none",
    ) -> Union[List[LayerActivationItem], np.ndarray]:
        import torch

        layers = get_transformer_layers(model)
        num_layers = len(layers)
        layer_idx = target_layer if target_layer >= 0 else num_layers + target_layer
        if not (0 <= layer_idx < num_layers):
            raise IndexError(f"target_layer {target_layer} out of bounds for {num_layers} layers.")

        special_ids = get_special_token_ids(tokenizer) if exclude_special_tokens else set()
        dev = self._infer_model_device(model)
        captured: List[torch.Tensor] = []

        def capture_hook(module: Any, args: Tuple[Any, ...], output: Any) -> None:
            h = output[0] if isinstance(output, tuple) else output
            captured.append(h.detach().to(device="cpu", dtype=torch.float32))

        handle = layers[layer_idx].register_forward_hook(capture_hook)
        items: List[LayerActivationItem] = []
        try:
            with torch.no_grad():
                for text in texts:
                    tokens = list(tokenizer.encode(text))
                    if not tokens:
                        continue
                    captured.clear()
                    input_ids = torch.tensor([tokens], dtype=torch.long, device=dev)
                    _ = model(input_ids)
                    if not captured:
                        raise RuntimeError(f"Layer {layer_idx} was not executed during forward pass.")
                    h_np = captured[0][0].numpy()

                    if exclude_special_tokens:
                        valid_pos = [i for i, tid in enumerate(tokens) if tid not in special_ids]
                        if not valid_pos:
                            valid_pos = [len(tokens) - 1]
                    else:
                        valid_pos = list(range(len(tokens)))

                    seq_states = np.ascontiguousarray(h_np[valid_pos], dtype=np.float32)
                    valid_tids = [int(tokens[i]) for i in valid_pos]
                    items.append(LayerActivationItem(hidden_states=seq_states, token_ids=valid_tids))
        finally:
            handle.remove()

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
        """Single-pass multi-layer residual capture using PyTorch forward hooks + early stop."""
        import torch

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
        dev = self._infer_model_device(model)
        items_by_layer: Dict[int, List[LayerActivationItem]] = {l: [] for l in req_layers}

        max_layer = req_layers[-1]
        captured: Dict[int, np.ndarray] = {}
        handles: List[Any] = []

        def _make_cap_hook(target_l: int, stop_after: bool) -> Any:
            def cap_hook(module: Any, args: Tuple[Any, ...], output: Any) -> None:
                h = output[0] if isinstance(output, tuple) else output
                captured[target_l] = h[0].detach().to(device="cpu", dtype=torch.float32).numpy()
                if stop_after:
                    raise ProbeEarlyStop()

            return cap_hook

        for l_idx in req_layers:
            handles.append(
                model_layers[l_idx].register_forward_hook(
                    _make_cap_hook(l_idx, stop_after=(l_idx == max_layer))
                )
            )
        try:
            with torch.no_grad():
                for text in texts:
                    tokens = list(tokenizer.encode(text))
                    if not tokens:
                        continue
                    captured.clear()
                    input_ids = torch.tensor([tokens], dtype=torch.long, device=dev)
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
                            raise RuntimeError(
                                f"Layer {l_idx} was not executed during multi-layer capture."
                            )
                        seq_states = np.ascontiguousarray(captured[l_idx][valid_pos], dtype=np.float32)
                        items_by_layer[l_idx].append(
                            LayerActivationItem(hidden_states=seq_states, token_ids=valid_tids)
                        )
        finally:
            for hdl in handles:
                try:
                    hdl.remove()
                except Exception:
                    pass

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
                    np.stack([it.hidden_states.mean(axis=0) for it in items], axis=0).astype(
                        np.float32
                    )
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
        import torch

        dev = self._infer_model_device(model)
        try:
            raw_ids = list(tokenizer.encode(prompt, add_special_tokens=add_special_tokens))
            if cartridge is not None:
                eff_gearbox_route = preprobed_gearbox
                eff_concepts_route = preprobed_concepts
                need_gb = (
                    cartridge.gearbox is not None
                    and cartridge.gearbox_enabled
                    and eff_gearbox_route is None
                )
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
                    eff_gearbox_route, eff_concepts_route = self._probe_turn_local_gates(
                        model,
                        tokenizer,
                        raw_ids,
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
                eff_forbid_pre_user = bool(
                    cartridge.forbid_pre_user_soft_tokens
                    or cartridge.slot2_cognition_bank is not None
                    or cartridge.slot3_attitude_bank is not None
                )
                if eff_forbid_pre_user and num_logic > 0:
                    raise ValueError(
                        "Cartridge v2.6 coexistence guard (`forbid_pre_user_soft_tokens=True`) "
                        f"forbids prepending {num_logic} pre-user `logic_prompt` soft tokens."
                    )

                eff_iso: Optional[TurnProbeIsolationSpec] = None
                if need_iso:
                    eff_iso = self.resolve_turn_probe_isolation_for_prompt(
                        raw_ids,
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
                                raw_ids,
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
                full_ids = self.prepare_token_ids_with_prefixes(
                    raw_ids,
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
                    self.reset_turn(isolation=eff_iso, token_ids=full_ids)
            else:
                self.reset_gearbox_state()
                self.reset_faceted_concept_state()
                full_ids = raw_ids

            input_ids = torch.tensor([full_ids], dtype=torch.long, device=dev)
            attention_mask = torch.ones_like(input_ids)
            pad_id = getattr(tokenizer, "pad_token_id", None)
            if pad_id is None:
                pad_id = getattr(tokenizer, "eos_token_id", 0)

            gen_kwargs: Dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": max_tokens,
                "pad_token_id": pad_id,
            }
            if temperature and temperature > 0.0:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = float(temperature)
            else:
                gen_kwargs["do_sample"] = False

            with torch.no_grad():
                outputs = model.generate(**gen_kwargs)

            new_tokens = outputs[0][input_ids.shape[1] :]
            return tokenizer.decode(new_tokens, skip_special_tokens=True)
        finally:
            self.remove_hooks(model)
