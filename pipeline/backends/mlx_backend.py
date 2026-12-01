"""
Apple Silicon MLX Backend for LSA-Cartridge v2, v2.1 & v2.2 (`pipeline/backends/mlx_backend.py`).

[IMPORTANT - MLX Class-Level Monkey Patching Mandate]
1. Problem addressed: Replacing `__call__` on an `mx.nn.Module` instance (`layer.__call__ = ...`)
   silently fails or raises `IndexError` during `mlx_lm.generate()` / `@mx.compile` tree traversal.
2. Method / logic used: Always patch `__call__` on the layer/embedding CLASS (`LayerType.__call__`,
   `EmbedType.__call__`), storing `_original_call` once on the class, filtering via instance-level
   attributes (`_is_style_layer`, `_is_concept_layer`, `_cartridge_state`, `_v21_slices`,
   `_bridge_src_bank`, `_bridge_dst_items`), and restoring the exact original `__call__` method
   in `remove_hooks()`.
3. Caveats: Supports heterogeneous layer classes (e.g., `Qwen3.5` hybrid GatedDeltaNet + Attention
   layers), multimodal wrappers (`model.language_model.model.layers`), 8-bit affine g64 in-memory
   quantization, v2.1 zero-softplus bidirectional multi-layer threshold-band clamping, False Free
   Will v2 negative-`q85_neutral` dynamic threshold sensitization (`theta_t`), and v2.2 Slot 5
   pure conjunctive dual-factor dormant synaptic bridges (`A ⊗ B -> C`, `per_turn_stateless`)
   with O(1) dormant short-circuiting. Always invoke `remove_hooks()` inside a `finally` block.
"""

import copy
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from pipeline.backends.base import (
    LEGAL_BRIDGE_STATE_MODES,
    LEGAL_V2_1_CLAMP_MODES,
    AlidadeConsoleSlice,
    AlidadeProbeStop,
    AlidadeRuntimeConfig,
    CartridgeBackend,
    CartridgeRuntimeConfig,
    GearboxFadeSchedule,
    GearboxRuntimeConfig,
    LayerActivationItem,
    LayerSaeSlice,
    SynapticBridgeItem,
    _make_faceted_concept_route_dict,
    compute_alidade_opening_weight,
    compute_alidade_prefix_layout,
    default_alidade_telemetry,
    default_faceted_concept_telemetry,
    default_gearbox_telemetry,
    extract_latest_user_probe_ids,
    finalize_faceted_concept_route,
    finalize_gearbox_probe_route,
    get_embed_tokens,
    get_special_token_ids,
    get_transformer_layers,
    has_chat_turn_marker,
    match_lexical_concept_vector,
    prepare_faceted_concept_probe_context,
    prepare_gearbox_probe_context,
    resolve_alidade_runtime_flags,
    resolve_chat_role_token_ids,
    resolve_model_path,
    validate_clamp_mode,
    validate_v2_1_precision,
)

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
class _MLXPreparedAlidadeConsole:
    layer: int
    clamp_mode: str
    num_pos: int
    num_neg: int
    apply_b_dec_to_input: bool
    b_dec: Optional[Any]
    opening_anti_shell_dir: Any  # [d_model] float32
    opening_dir_scale: float
    has_opening_dir: bool
    W_enc_pos_T: Optional[Any] = None
    b_enc_pos: Optional[Any] = None
    W_dec_pos_T: Optional[Any] = None
    theta_pos: Optional[Any] = None
    band_width_pos: Optional[Any] = None
    target_levels_pos: Optional[Any] = None
    sensitivity_G_pos: Optional[Any] = None
    W_enc_neg_T: Optional[Any] = None
    b_enc_neg: Optional[Any] = None
    W_dec_neg_T: Optional[Any] = None
    theta_neg: Optional[Any] = None
    band_width_neg: Optional[Any] = None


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

    # Alidade Console BIOS Prose Clutch
    alidade_active: bool = False
    alidade_cfg: Optional[AlidadeRuntimeConfig] = None
    alidade_require_chat_turn: bool = True
    alidade_role_ids: Optional[Dict[str, Any]] = None
    alidade_special_ids: Set[int] = field(default_factory=set)
    alidade_gate_latched: bool = True
    alidade_gate_g: float = 0.0
    alidade_clutch_active: bool = False
    alidade_clutch_p_soft: Optional[Any] = None  # [K_soft, d_model] float32
    alidade_console_active: bool = False
    alidade_console_scale: float = 0.0
    alidade_eff_g: float = 0.0
    alidade_decode_step: int = 0
    alidade_max_console_layer: int = -1
    alidade_last_token_ids: Optional[List[int]] = None
    alidade_long_prefill_decode_only: bool = False
    explicit_max_delta_ratio_layers: Set[int] = field(default_factory=set)
    alidade_telemetry: Dict[str, Any] = field(default_factory=lambda: default_alidade_telemetry(False))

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


def _snapshot_faceted_concept_telemetry(state: Optional[_MLXHookState]) -> Dict[str, Any]:
    if state is None:
        return default_faceted_concept_telemetry(False)
    return copy.deepcopy(state.faceted_concept_telemetry)


def _snapshot_gearbox_telemetry(state: Optional[_MLXHookState]) -> Dict[str, Any]:
    if state is None:
        return default_gearbox_telemetry(False)
    return copy.deepcopy(state.gearbox_telemetry)


def _snapshot_alidade_telemetry(state: Optional[_MLXHookState]) -> Dict[str, Any]:
    if state is None:
        return default_alidade_telemetry(False)
    return copy.deepcopy(state.alidade_telemetry)


def _snapshot_bridge_telemetry(state: Optional[_MLXHookState]) -> Dict[str, Dict[str, Any]]:
    if state is None or not state.bridge_telemetry:
        return {}
    snap: Dict[str, Dict[str, Any]] = {}
    for bid, entry in state.bridge_telemetry.items():
        snap[bid] = {k: copy.deepcopy(v) for k, v in entry.items() if not k.startswith("_")}
    return snap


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
    """Apple Metal MLX runtime backend implementing v2.0 Soft Clamping, v2.1 Sensitized Threshold-Band Clamping, and v2.2 Synaptic Bridges."""

    name: str = "mlx"

    def __init__(self, precision: str = "auto", **kwargs: Any):
        super().__init__(precision=precision, **kwargs)
        self._patched_classes: List[type] = []
        self._hooked_model: Optional[Any] = None
        self._loaded_precision: str = precision
        self._loaded_model_path: str = ""
        self._active_state: Optional[_MLXHookState] = None
        self._last_bridge_telemetry: Dict[str, Dict[str, Any]] = {}
        self._last_alidade_telemetry: Dict[str, Any] = default_alidade_telemetry(False)
        self._last_probe_alidade_meta: Optional[Dict[str, Any]] = None
        self._last_gearbox_telemetry: Dict[str, Any] = default_gearbox_telemetry(False)
        self._last_probe_gearbox_meta: Optional[Dict[str, Any]] = None
        self._last_faceted_concept_telemetry: Dict[str, Any] = default_faceted_concept_telemetry(False)
        self._last_probe_concepts_meta: Optional[Dict[str, Any]] = None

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

    def reset_alidade_state(self) -> None:
        self._last_probe_alidade_meta = None
        if self._active_state is not None:
            self._active_state.alidade_gate_g = 0.0
            self._active_state.alidade_eff_g = 0.0
            self._active_state.alidade_decode_step = 0
            self._active_state.alidade_last_token_ids = None
            self._active_state.alidade_gate_latched = not self._active_state.alidade_active
            self._active_state.alidade_telemetry = default_alidade_telemetry(
                enabled=self._active_state.alidade_active
            )
        else:
            self._last_alidade_telemetry = default_alidade_telemetry(False)

    def get_last_alidade_telemetry(self) -> Dict[str, Any]:
        if self._active_state is not None:
            return _snapshot_alidade_telemetry(self._active_state)
        return copy.deepcopy(self._last_alidade_telemetry)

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

    def reset_faceted_concept_state(self) -> None:
        self._last_probe_concepts_meta = None
        if self._active_state is not None:
            self._active_state.capsule_active = False
            self._active_state.capsule_kv_start = 0
            self._active_state.capsule_kv_end = 0
            self._active_state.ephemeral_injected = False
            self._active_state.ephemeral_decode_step = 0
            self._active_state.faceted_concept_telemetry = default_faceted_concept_telemetry(
                enabled=self._active_state.concepts_active
            )
        else:
            self._last_faceted_concept_telemetry = default_faceted_concept_telemetry(False)

    def get_last_faceted_concept_telemetry(self) -> Dict[str, Any]:
        if self._active_state is not None:
            return _snapshot_faceted_concept_telemetry(self._active_state)
        return copy.deepcopy(self._last_faceted_concept_telemetry)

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
                        raise AlidadeProbeStop()
                return out

            return probe_call

        input_ids = mx.array([[int(t) for t in probe_ids]], dtype=mx.int32)
        for cls, orig_fn in orig_calls.items():
            cls.__call__ = _make_probe_call(orig_fn)
        try:
            try:
                _ = model(input_ids)
            except AlidadeProbeStop:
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
        if (
            probe_concepts
            and fc_route is None
            and config.faceted_concepts is not None
            and config.faceted_concepts_enabled
        ):
            fc_ctx, fc_short = prepare_faceted_concept_probe_context(
                tokenizer, token_ids, config, prompt_text=prompt_text
            )
            if fc_ctx is None:
                fc_route = fc_short

        if gb_ctx is not None and fc_ctx is not None:
            if gb_ctx["probe_ids"] == fc_ctx["probe_ids"]:
                needed = sorted(
                    {int(gb_ctx["track"].dial_layer)} | {int(l) for l in fc_ctx["required_layers"]}
                )
                hidden_map = self._capture_layers_partial_pass(model, gb_ctx["probe_ids"], needed)
                gb_route = finalize_gearbox_probe_route(
                    gb_ctx, hidden_map[int(gb_ctx["track"].dial_layer)], config
                )
                fc_route = finalize_faceted_concept_route(
                    fc_ctx, hidden_map, config, tokenizer=tokenizer
                )
            else:
                gb_hidden = self._capture_layers_partial_pass(
                    model, gb_ctx["probe_ids"], [int(gb_ctx["track"].dial_layer)]
                )
                gb_route = finalize_gearbox_probe_route(
                    gb_ctx, gb_hidden[int(gb_ctx["track"].dial_layer)], config
                )
                fc_hidden = self._capture_layers_partial_pass(
                    model, fc_ctx["probe_ids"], fc_ctx["required_layers"]
                )
                fc_route = finalize_faceted_concept_route(
                    fc_ctx, fc_hidden, config, tokenizer=tokenizer
                )
        elif gb_ctx is not None:
            gb_hidden = self._capture_layers_partial_pass(
                model, gb_ctx["probe_ids"], [int(gb_ctx["track"].dial_layer)]
            )
            gb_route = finalize_gearbox_probe_route(
                gb_ctx, gb_hidden[int(gb_ctx["track"].dial_layer)], config
            )
        elif fc_ctx is not None:
            fc_hidden = self._capture_layers_partial_pass(
                model, fc_ctx["probe_ids"], fc_ctx["required_layers"]
            )
            fc_route = finalize_faceted_concept_route(
                fc_ctx, fc_hidden, config, tokenizer=tokenizer
            )

        if probe_gearbox and gb_route is not None:
            self._last_probe_gearbox_meta = copy.deepcopy(gb_route)
            self._last_gearbox_telemetry = copy.deepcopy(gb_route["telemetry"])
        if probe_concepts and fc_route is not None:
            self._last_probe_concepts_meta = copy.deepcopy(fc_route)
            self._last_faceted_concept_telemetry = copy.deepcopy(fc_route["telemetry"])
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
            fc_route = _make_faceted_concept_route_dict(
                enabled=bool(config.faceted_concepts is not None and config.faceted_concepts_enabled),
                short_circuited=True,
                short_circuit_reason="concepts_disabled",
            )
            self._last_probe_concepts_meta = copy.deepcopy(fc_route)
            self._last_faceted_concept_telemetry = copy.deepcopy(fc_route["telemetry"])
        return fc_route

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
                raise AlidadeProbeStop()
            return out

        input_ids = mx.array([probe_ctx["probe_ids"]], dtype=mx.int32)
        LayerType.__call__ = probe_call
        try:
            try:
                _ = model(input_ids)
            except AlidadeProbeStop:
                pass
        finally:
            LayerType.__call__ = prev_call

        if not captured:
            raise RuntimeError(
                f"Gearbox dial_layer={track.dial_layer} was not executed during probe pass."
            )

        route = finalize_gearbox_probe_route(probe_ctx, captured[0], config)
        self._last_probe_gearbox_meta = copy.deepcopy(route)
        self._last_gearbox_telemetry = copy.deepcopy(route["telemetry"])
        return route

    def probe_alidade_gate(
        self,
        model: Any,
        tokenizer: Optional[Any],
        token_ids: Sequence[int],
        config: CartridgeRuntimeConfig,
    ) -> Tuple[float, Dict[str, Any]]:
        alidade = config.alidade
        if alidade is None or not config.alidade_enabled:
            tel = default_alidade_telemetry(enabled=False)
            self._last_probe_alidade_meta = tel
            return 0.0, tel

        ids_list = [int(t) for t in token_ids]
        role_ids = resolve_chat_role_token_ids(tokenizer)
        chat_detected = has_chat_turn_marker(ids_list, role_ids)
        tel = default_alidade_telemetry(enabled=True)
        tel["chat_turn_detected"] = bool(chat_detected)

        if len(ids_list) <= 1:
            self._last_probe_alidade_meta = tel
            return 0.0, tel

        if (
            config.alidade_require_chat_turn
            and role_ids.get("turn_start_ids")
            and not chat_detected
        ):
            tel["short_circuited"] = True
            self._last_probe_alidade_meta = tel
            return 0.0, tel

        import mlx.core as mx

        layers = get_transformer_layers(model)
        num_layers = len(layers)
        if not (0 <= alidade.dial_layer < num_layers):
            raise ValueError(
                f"Alidade dial_layer={alidade.dial_layer} out of bounds for model with {num_layers} layers."
            )

        probe_ids = extract_latest_user_probe_ids(ids_list, role_ids)
        if not probe_ids:
            probe_ids = ids_list

        target_inst = layers[alidade.dial_layer]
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
                raise AlidadeProbeStop()
            return out

        input_ids = mx.array([probe_ids], dtype=mx.int32)
        LayerType.__call__ = probe_call
        try:
            try:
                _ = model(input_ids)
            except AlidadeProbeStop:
                pass
        finally:
            LayerType.__call__ = prev_call

        if not captured:
            raise RuntimeError(
                f"Alidade dial_layer={alidade.dial_layer} was not executed during probe pass."
            )

        merged_special: Set[int] = set(config.special_token_ids)
        merged_special.update(role_ids.get("special_ids") or set())
        gate_g = float(
            alidade.compute_gate(
                captured[0],
                token_ids=probe_ids,
                role_ids=role_ids,
                special_token_ids=merged_special,
            )
        )
        tel["gate_g"] = gate_g
        self._last_probe_alidade_meta = tel
        return gate_g, copy.deepcopy(tel)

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
        special_token_ids: Optional[Iterable[int]] = None,
        preprobed_alidade_gate: Optional[float] = None,
        preprobed_gearbox: Optional[Dict[str, Any]] = None,
        preprobed_concepts: Optional[Dict[str, Any]] = None,
    ) -> None:
        import mlx.core as mx

        probe_meta = self._last_probe_alidade_meta
        self._last_probe_alidade_meta = None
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

        # Validate clamp_mode, bridge state_mode, and 4-bit prohibition for v2.1/v2.2/v2.3 cartridges
        validate_clamp_mode(config.clamp_mode, allow_legacy_v2_0=True)
        state_mode = str(config.bridges_state_mode or "per_turn_stateless").strip().lower()
        if state_mode not in LEGAL_BRIDGE_STATE_MODES:
            raise ValueError(
                f"Unsupported bridges_state_mode '{config.bridges_state_mode}'. "
                f"Phase 1 strictly requires one of {LEGAL_BRIDGE_STATE_MODES}."
            )

        gearbox_cfg = config.gearbox
        gearbox_active = bool(gearbox_cfg is not None and config.gearbox_enabled)
        concepts_cfg = config.faceted_concepts
        concepts_active = bool(concepts_cfg is not None and config.faceted_concepts_enabled)
        alidade_cfg = config.alidade
        alidade_active = bool(
            alidade_cfg is not None and config.alidade_enabled and not gearbox_active
        )

        is_v2_1 = (
            bool(config.layer_slices)
            or bool(config.bridges)
            or alidade_active
            or gearbox_active
            or concepts_active
            or (config.clamp_mode in LEGAL_V2_1_CLAMP_MODES)
        )
        if is_v2_1:
            validate_v2_1_precision(self.precision)
            validate_v2_1_precision(self._loaded_precision)
            validate_v2_1_precision(self._loaded_model_path)
            err_4bit = _inspect_mlx_model_4bit(model)
            if err_4bit is not None:
                raise ValueError(
                    f"4-bit quantized model is strictly forbidden for Cartridge v2.1: {err_4bit}"
                )

        layers = get_transformer_layers(model)
        embed = get_embed_tokens(model)
        num_layers = len(layers)

        s_coeff = config.style_coeff if style_coeff is None else float(style_coeff)
        c_coeff = config.concept_coeff if concept_coeff is None else float(concept_coeff)
        l_coeff = config.logic_coeff if logic_coeff is None else float(logic_coeff)
        b_coeff = config.bridge_coeff if bridge_coeff is None else float(bridge_coeff)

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
                    eff_alpha_neg = float(config.alpha_neg_by_layer.get(l_idx, sl.alpha_neg))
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

                sl_max_ratio: Optional[float] = (
                    None
                    if (l_idx in config.max_delta_ratio_by_layer or sl.max_delta_ratio is None)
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

            # Layer total L2 cap hierarchy:
            # max_delta_ratio_by_layer[l_idx] > v21_slices cap > single-bridge max_delta_ratio > config.max_delta_ratio
            if dst_l not in max_ratio_by_layer:
                if dst_l in config.max_delta_ratio_by_layer:
                    max_ratio_by_layer[dst_l] = float(config.max_delta_ratio_by_layer[dst_l])
                elif len(dst_list) == 1 and dst_list[0].max_delta_ratio is not None:
                    max_ratio_by_layer[dst_l] = float(dst_list[0].max_delta_ratio)
                else:
                    max_ratio_by_layer[dst_l] = float(config.max_delta_ratio)

        # Configure Alidade Console BIOS Prose Clutch
        alidade_role_ids = resolve_chat_role_token_ids(tokenizer) if alidade_active else None
        alidade_flags = resolve_alidade_runtime_flags(
            config,
            preprobed_alidade_gate,
            chat_detected=bool(probe_meta.get("chat_turn_detected", False)) if probe_meta else False,
            short_circuited=bool(probe_meta.get("short_circuited", False)) if probe_meta else False,
        )
        alidade_console_by_layer: Dict[int, _MLXPreparedAlidadeConsole] = {}
        alidade_dial_layer: Optional[int] = None
        alidade_max_console_layer = -1
        alidade_clutch_p_soft = None
        alidade_special_ids: Set[int] = set(merged_special)

        if alidade_active and alidade_cfg is not None:
            if not (0 <= alidade_cfg.dial_layer < num_layers):
                raise ValueError(
                    f"Alidade dial_layer={alidade_cfg.dial_layer} invalid for model with {num_layers} layers."
                )
            alidade_dial_layer = int(alidade_cfg.dial_layer)
            if alidade_role_ids:
                alidade_special_ids.update(alidade_role_ids.get("special_ids") or set())

            if alidade_flags["clutch_active"] and alidade_cfg.p_clutch is not None:
                alidade_clutch_p_soft = mx.array(alidade_cfg.p_clutch, dtype=mx.float32)

            for l_idx, cs in sorted(alidade_cfg.console_slices.items()):
                if not (0 <= l_idx < num_layers):
                    raise ValueError(
                        f"Alidade console layer={l_idx} invalid for model with {num_layers} layers."
                    )
                if l_idx > alidade_max_console_layer:
                    alidade_max_console_layer = int(l_idx)
                has_pos_c = cs.num_pos > 0
                has_neg_c = cs.num_neg > 0
                alidade_console_by_layer[l_idx] = _MLXPreparedAlidadeConsole(
                    layer=int(l_idx),
                    clamp_mode=alidade_cfg.clamp_mode,
                    num_pos=cs.num_pos,
                    num_neg=cs.num_neg,
                    apply_b_dec_to_input=bool(cs.apply_b_dec_to_input),
                    b_dec=(
                        mx.array(cs.b_dec, dtype=mx.float32)
                        if (cs.apply_b_dec_to_input and cs.b_dec is not None)
                        else None
                    ),
                    opening_anti_shell_dir=mx.array(cs.opening_anti_shell_dir, dtype=mx.float32),
                    opening_dir_scale=float(cs.opening_dir_scale),
                    has_opening_dir=bool(np.any(cs.opening_anti_shell_dir != 0.0)),
                    W_enc_pos_T=(
                        mx.array(np.ascontiguousarray(cs.W_enc_pos.T), dtype=mx.float32)
                        if has_pos_c
                        else None
                    ),
                    b_enc_pos=mx.array(cs.b_enc_pos, dtype=mx.float32) if has_pos_c else None,
                    W_dec_pos_T=(
                        mx.array(np.ascontiguousarray(cs.W_dec_pos.T), dtype=mx.float32)
                        if has_pos_c
                        else None
                    ),
                    theta_pos=mx.array(cs.theta_pos, dtype=mx.float32) if has_pos_c else None,
                    band_width_pos=mx.array(cs.band_width_pos, dtype=mx.float32) if has_pos_c else None,
                    target_levels_pos=(
                        mx.array(cs.target_levels_pos, dtype=mx.float32) if has_pos_c else None
                    ),
                    sensitivity_G_pos=(
                        mx.array(cs.sensitivity_G_pos, dtype=mx.float32) if has_pos_c else None
                    ),
                    W_enc_neg_T=(
                        mx.array(np.ascontiguousarray(cs.W_enc_neg.T), dtype=mx.float32)
                        if has_neg_c
                        else None
                    ),
                    b_enc_neg=mx.array(cs.b_enc_neg, dtype=mx.float32) if has_neg_c else None,
                    W_dec_neg_T=(
                        mx.array(np.ascontiguousarray(cs.W_dec_neg.T), dtype=mx.float32)
                        if has_neg_c
                        else None
                    ),
                    theta_neg=mx.array(cs.theta_neg, dtype=mx.float32) if has_neg_c else None,
                    band_width_neg=mx.array(cs.band_width_neg, dtype=mx.float32) if has_neg_c else None,
                )

        # Configure Gearbox v2 + Slot 4 Faceted Concept Turn-Local Ephemeral Slot
        num_logic = (
            int(state.logic_prompt_scaled.shape[0])
            if state.logic_prompt_scaled is not None
            else 0
        )
        num_alidade_clutch = 0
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
            alidade_flags = resolve_alidade_runtime_flags(
                CartridgeRuntimeConfig(), None
            )
        else:
            state.gearbox_active = False
            state.gearbox_clutch_active = False
            state.gearbox_telemetry = default_gearbox_telemetry(enabled=False)
            if bool(alidade_flags["clutch_active"]) and alidade_clutch_p_soft is not None:
                num_alidade_clutch = int(alidade_clutch_p_soft.shape[0])

        num_soft_prefix = num_alidade_clutch + num_logic
        state.concepts_active = concepts_active
        if concepts_active and concepts_cfg is not None:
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
        else:
            concept_fade = GearboxFadeSchedule()
            state.capsule_active = False
            state.faceted_concept_telemetry = default_faceted_concept_telemetry(enabled=False)

        # Unify Turn-Local Ephemeral Span [Gearbox p_soft, Capsule Tokens]
        if state.gearbox_clutch_active and state.capsule_active:
            state.ephemeral_active = True
            state.ephemeral_kv_start = state.gearbox_clutch_kv_start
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
        elif state.gearbox_clutch_active:
            state.ephemeral_active = True
            state.ephemeral_kv_start = state.gearbox_clutch_kv_start
            state.ephemeral_kv_end = state.gearbox_clutch_kv_end
            state.ephemeral_fade_schedule = state.gearbox_fade_schedule
        elif state.capsule_active:
            state.ephemeral_active = True
            state.ephemeral_kv_start = state.capsule_kv_start
            state.ephemeral_kv_end = state.capsule_kv_end
            state.ephemeral_fade_schedule = concept_fade
        else:
            state.ephemeral_active = False
            state.ephemeral_kv_start = 0
            state.ephemeral_kv_end = 0
        state.ephemeral_track_tokens = bool(state.gearbox_active or state.ephemeral_active)

        state.alidade_active = alidade_active
        state.alidade_cfg = alidade_cfg
        state.alidade_require_chat_turn = bool(config.alidade_require_chat_turn)
        state.alidade_role_ids = alidade_role_ids
        state.alidade_special_ids = alidade_special_ids
        state.alidade_gate_latched = bool(alidade_flags["gate_latched"])
        state.alidade_gate_g = float(alidade_flags["gate_g"])
        state.alidade_clutch_active = bool(alidade_flags["clutch_active"])
        state.alidade_clutch_p_soft = alidade_clutch_p_soft
        state.alidade_console_active = bool(alidade_flags["console_active"])
        state.alidade_console_scale = float(alidade_flags["console_scale"])
        state.alidade_eff_g = float(alidade_flags["eff_g"])
        state.alidade_decode_step = 0
        state.alidade_max_console_layer = alidade_max_console_layer
        state.explicit_max_delta_ratio_layers = set(config.max_delta_ratio_by_layer.keys())
        state.alidade_telemetry = alidade_flags["telemetry"]

        # Configure instance attributes on embedding and target layers
        style_set = set(config.style_layers)
        concept_set = set(config.concept_layers)
        slice_set = set(prepared_by_layer.keys())
        bridge_src_set = set(bridge_src_banks.keys())
        bridge_dst_set = set(bridge_dst_items_by_layer.keys())
        alidade_console_set = set(alidade_console_by_layer.keys())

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
            is_a_dial = (alidade_dial_layer is not None) and (idx == alidade_dial_layer)
            is_a_console = idx in alidade_console_set
            layer._is_style_layer = is_s
            layer._is_concept_layer = is_c
            layer._v21_slices = prepared_by_layer.get(idx)
            layer._v21_max_delta_ratio = max_ratio_by_layer.get(idx, float(config.max_delta_ratio))
            layer._bridge_src_bank = bridge_src_banks.get(idx)
            layer._bridge_dst_items = bridge_dst_items_by_layer.get(idx)
            layer._alidade_dial_observer = is_a_dial
            layer._alidade_console_slice = alidade_console_by_layer.get(idx)
            layer._cartridge_state = (
                state
                if (is_s or is_c or has_v21 or is_b_src or is_b_dst or is_a_dial or is_a_console)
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

            # 1. Alidade clutch_p_soft & Logic Soft Prompt prefix replacement on first pass
            lp = st.logic_prompt_scaled
            if lp is None:
                lp = getattr(embed_self, "_logic_prompt", None)
            clutch_p = st.alidade_clutch_p_soft if st.alidade_clutch_active else None
            num_clutch = int(clutch_p.shape[0]) if clutch_p is not None else 0
            num_logic = int(lp.shape[0]) if lp is not None else 0
            num_total_soft = num_clutch + num_logic

            chunk_start = int(st.ephemeral_seen_tokens)
            chunk_end = chunk_start + int(seq_len)

            if num_total_soft > 0 and st.is_first_pass and getattr(embed_self, "_is_first_pass", True):
                if seq_len >= num_total_soft:
                    prefix_parts: List[Any] = []
                    for p_arr in (clutch_p, lp):
                        if p_arr is None:
                            continue
                        p_cast = p_arr.astype(emb.dtype)
                        if is_1d:
                            prefix_parts.append(p_cast)
                        else:
                            prefix_parts.append(
                                mx.broadcast_to(p_cast, (bsz, int(p_arr.shape[0]), int(p_arr.shape[1])))
                            )
                    if is_1d:
                        emb = mx.concatenate(prefix_parts + [emb[num_total_soft:, :]], axis=0)
                    else:
                        emb = mx.concatenate(prefix_parts + [emb[:, num_total_soft:, :]], axis=1)
                    st.is_first_pass = False
                    embed_self._is_first_pass = False
                    num_soft_replaced = num_total_soft

            # 1a. Gearbox v2 chunked-prefill safe turn-local p_soft splice (capsule tokens embed naturally)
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

            # 1b. Direct attach_cartridge Alidade fallback (when preprobed_alidade_gate was None)
            if st.alidade_active and not st.alidade_gate_latched and seq_len > 1:
                raw_ids = [int(t) for t in x_2d[0, num_soft_replaced:].tolist()]
                st.alidade_last_token_ids = raw_ids
                chat_det = has_chat_turn_marker(raw_ids, st.alidade_role_ids)
                st.alidade_telemetry["chat_turn_detected"] = bool(chat_det)
                if (
                    st.alidade_require_chat_turn
                    and st.alidade_role_ids
                    and st.alidade_role_ids.get("turn_start_ids")
                    and not chat_det
                ):
                    st.alidade_gate_g = 0.0
                    st.alidade_gate_latched = True
                    st.alidade_console_active = False
                    st.alidade_console_scale = 0.0
                    st.alidade_eff_g = 0.0
                    st.alidade_telemetry["gate_g"] = 0.0
                    st.alidade_telemetry["short_circuited"] = True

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

            eff_real_len = max(0, int(seq_len) - int(num_soft_replaced))
            if (
                seq_len > 1
                and st.alidade_clutch_active
                and st.clamp_prefill_mode == "non_special"
                and eff_real_len > 128
            ):
                st.alidade_long_prefill_decode_only = True

            if seq_len > 1 and (
                st.clamp_prefill_mode == "decode_or_last"
                or (
                    st.alidade_clutch_active
                    and st.clamp_prefill_mode == "non_special"
                    and (eff_real_len > 128 or st.alidade_long_prefill_decode_only)
                )
            ):
                prefix_zeros = mx.zeros((bsz, seq_len - 1, 1), dtype=mx.float32)
                mask = mx.concatenate([prefix_zeros, mask[:, -1:, :]], axis=1)

            st.current_clamp_mask = mask[0] if is_1d else mask

            # 4. Dedicated bridge probe mask (never zeroes [:, :-1, :] under decode_or_last,
            #    and protects attention sinks AFTER num_soft_replaced)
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
                    orig_dtype = h.dtype
                    seq_len_h = int(h.shape[-2])

                    # 0a. Alidade Read-Only Dial Observer (direct attach fallback when not preprobed)
                    if (
                        getattr(layer_self, "_alidade_dial_observer", False)
                        and st.alidade_active
                        and not st.alidade_gate_latched
                        and st.alidade_cfg is not None
                    ):
                        h_obs_f32 = h.astype(mx.float32)
                        mx.eval(h_obs_f32)
                        h_obs_np = np.array(h_obs_f32, dtype=np.float32)
                        g_obs = float(
                            st.alidade_cfg.compute_gate(
                                h_obs_np,
                                token_ids=st.alidade_last_token_ids,
                                role_ids=st.alidade_role_ids,
                                special_token_ids=st.alidade_special_ids,
                            )
                        )
                        st.alidade_gate_g = g_obs
                        st.alidade_gate_latched = True
                        st.alidade_console_active = g_obs > 0.0
                        st.alidade_console_scale = 1.0 if g_obs > 0.0 else 0.0
                        st.alidade_eff_g = g_obs
                        st.alidade_telemetry["gate_g"] = g_obs
                        st.alidade_telemetry["console_active"] = st.alidade_console_active
                        st.alidade_telemetry["console_scale"] = st.alidade_console_scale

                    # 0b. Upstream Bridge Probe Observation (read-only on raw h BEFORE any layer steering!)
                    src_bank: Optional[_MLXBatchedProbeBank] = getattr(
                        layer_self, "_bridge_src_bank", None
                    )
                    bridge_probe_mask_cached: Optional[Any] = None
                    if src_bank is not None:
                        b_mask = st.current_bridge_probe_mask
                        if b_mask is None or int(b_mask.shape[-2]) != seq_len_h:
                            bridge_probe_mask_cached = _build_fallback_bridge_mask(
                                h, st.bridge_skip_prefix_positions
                            )
                        else:
                            bridge_probe_mask_cached = b_mask

                        x_raw_f32 = h.astype(mx.float32)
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
                        batch_shape = tuple(int(d) for d in h.shape[:-2])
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
                    alidade_cs: Optional[_MLXPreparedAlidadeConsole] = getattr(
                        layer_self, "_alidade_console_slice", None
                    )
                    alidade_console_run = bool(
                        alidade_cs is not None
                        and st.alidade_active
                        and st.alidade_console_active
                        and st.alidade_eff_g > 0.0
                        and st.alidade_cfg is not None
                    )
                    modified = False

                    if v21_slices or bridge_dst_items or alidade_console_run:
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

                        alidade_applied = False
                        if alidade_console_run and alidade_cs is not None and st.alidade_cfg is not None:
                            if x_f32 is None:
                                x_f32 = h.astype(mx.float32)
                            x_last = x_f32[..., -1:, :]
                            x_in_last = (
                                (x_last - alidade_cs.b_dec)
                                if (alidade_cs.apply_b_dec_to_input and alidade_cs.b_dec is not None)
                                else x_last
                            )
                            a_cfg = st.alidade_cfg
                            eff_g = float(st.alidade_eff_g)
                            cur_step = 0 if seq_len_h > 1 else int(st.alidade_decode_step)

                            d_console: Optional[Any] = None
                            eff_alpha_neg = float(a_cfg.alpha_neg) * eff_g
                            if alidade_cs.num_neg > 0 and eff_alpha_neg > 0.0 and alidade_cs.W_enc_neg_T is not None:
                                pre_neg = x_in_last @ alidade_cs.W_enc_neg_T + alidade_cs.b_enc_neg
                                f_neg = mx.maximum(pre_neg, 0.0) * (
                                    pre_neg > alidade_cs.theta_neg
                                ).astype(mx.float32)
                                active_neg = f_neg > 0.0
                                active_scale = min(eff_alpha_neg, 1.0)
                                if alidade_cs.clamp_mode == "group_a_active_only" or eff_alpha_neg <= 1.0:
                                    delta_f_neg = mx.where(active_neg, -active_scale * f_neg, 0.0)
                                else:
                                    bw_neg = mx.maximum(alidade_cs.band_width_neg, 1e-6)
                                    in_band_neg = (
                                        (~active_neg)
                                        & (pre_neg >= (alidade_cs.theta_neg - bw_neg))
                                        & (pre_neg <= alidade_cs.theta_neg)
                                    )
                                    band_coef = min(max(eff_alpha_neg - 1.0, 0.0), 1.0)
                                    band_atten = -band_coef * mx.maximum(pre_neg, 0.0)
                                    delta_f_neg = mx.where(
                                        active_neg,
                                        -1.0 * f_neg,
                                        mx.where(in_band_neg, band_atten, 0.0),
                                    )
                                d_console = delta_f_neg @ alidade_cs.W_dec_neg_T

                            eff_alpha_pos = float(a_cfg.alpha_pos) * eff_g
                            if alidade_cs.num_pos > 0 and eff_alpha_pos > 0.0 and alidade_cs.W_enc_pos_T is not None:
                                pre_pos = x_in_last @ alidade_cs.W_enc_pos_T + alidade_cs.b_enc_pos
                                theta_eff = (
                                    alidade_cs.theta_pos
                                    - float(a_cfg.sensitization_kappa) * eff_g * alidade_cs.sensitivity_G_pos
                                )
                                sensitized_active = pre_pos > theta_eff
                                boost = eff_alpha_pos * alidade_cs.target_levels_pos
                                if alidade_cs.clamp_mode == "group_a_active_only":
                                    delta_f_pos = mx.where(sensitized_active, boost, 0.0)
                                else:
                                    bw_pos = mx.maximum(alidade_cs.band_width_pos, 1e-6)
                                    in_band_pos = (
                                        (~sensitized_active)
                                        & (pre_pos >= (theta_eff - bw_pos))
                                        & (pre_pos <= theta_eff)
                                    )
                                    band_pos = mx.clip((pre_pos - (theta_eff - bw_pos)) / bw_pos, 0.0, 1.0)
                                    soft_floor = boost * (0.25 + 0.75 * band_pos)
                                    delta_f_pos = mx.where(
                                        sensitized_active,
                                        boost,
                                        mx.where(in_band_pos, soft_floor, 0.0),
                                    )
                                d_pos = delta_f_pos @ alidade_cs.W_dec_pos_T
                                d_console = d_pos if d_console is None else (d_console + d_pos)

                            w_open = compute_alidade_opening_weight(
                                cur_step, a_cfg.opening_window_steps, a_cfg.steady_register_floor
                            )
                            eff_open_gain = (
                                float(a_cfg.opening_dir_gain) * alidade_cs.opening_dir_scale * w_open
                            )
                            if eff_open_gain > 0.0 and alidade_cs.has_opening_dir:
                                d_open = eff_open_gain * alidade_cs.opening_anti_shell_dir
                                d_console = d_open if d_console is None else (d_console + d_open)

                            if d_console is not None:
                                non_spec = st.current_non_spec_mask
                                if non_spec is not None and int(non_spec.shape[-2]) == seq_len_h:
                                    d_console = d_console * non_spec[..., -1:, :]
                                norm_x_last = mx.sqrt(
                                    mx.sum(x_last * x_last, axis=-1, keepdims=True)
                                )
                                norm_dc = mx.sqrt(
                                    mx.sum(d_console * d_console, axis=-1, keepdims=True)
                                )
                                c_cap = float(a_cfg.max_delta_ratio)
                                c_scale = mx.where(
                                    norm_dc > c_cap * norm_x_last,
                                    (c_cap * norm_x_last) / mx.maximum(norm_dc, 1e-12),
                                    1.0,
                                )
                                d_console = d_console * c_scale

                                if delta_base_raw is None:
                                    if seq_len_h == 1:
                                        delta_base_raw = d_console
                                    else:
                                        pad_zeros = mx.zeros(
                                            (*x_f32.shape[:-2], seq_len_h - 1, x_f32.shape[-1]),
                                            dtype=mx.float32,
                                        )
                                        delta_base_raw = mx.concatenate([pad_zeros, d_console], axis=-2)
                                else:
                                    if seq_len_h == 1:
                                        delta_base_raw = delta_base_raw + d_console
                                    else:
                                        delta_base_raw = mx.concatenate(
                                            [
                                                delta_base_raw[..., :-1, :],
                                                delta_base_raw[..., -1:, :] + d_console,
                                            ],
                                            axis=-2,
                                        )
                                alidade_applied = True

                            if alidade_cs.layer == st.alidade_max_console_layer:
                                st.alidade_decode_step = 1 if seq_len_h > 1 else (cur_step + 1)
                                st.alidade_telemetry["decode_step"] = int(st.alidade_decode_step)
                                st.alidade_telemetry["console_steps"] += 1

                        if delta_base_raw is not None or delta_bridge_raw is not None:
                            layer_max_ratio = float(
                                getattr(layer_self, "_v21_max_delta_ratio", st.max_delta_ratio)
                            )
                            if (
                                alidade_applied
                                and alidade_cs is not None
                                and st.alidade_cfg is not None
                                and alidade_cs.layer not in st.explicit_max_delta_ratio_layers
                            ):
                                if v21_slices or bridge_dst_items:
                                    layer_max_ratio = max(
                                        layer_max_ratio, float(st.alidade_cfg.max_delta_ratio)
                                    )
                                else:
                                    layer_max_ratio = float(st.alidade_cfg.max_delta_ratio)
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
                            modified = True
                    elif (
                        not st.is_v2_1
                        and getattr(layer_self, "_is_style_layer", False)
                        and st.style_coeff > 0.0
                    ):
                        # v2.0 Soft Clamping (preserved for v2.0 compatibility)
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
                            modified = True

                    # Concept steering (v2 lexical_match_only masked injection)
                    if (
                        getattr(layer_self, "_is_concept_layer", False)
                        and st.concept_mode == "lexical_match_only"
                        and st.concept_coeff > 0.0
                        and st.active_concept_vec is not None
                    ):
                        delta_c = (st.concept_coeff * st.active_concept_vec) * mask_eff
                        h = h + delta_c.astype(orig_dtype)
                        modified = True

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
        if state.ephemeral_active and state.ephemeral_kv_end > state.ephemeral_kv_start:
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

    def remove_hooks(self, model: Optional[Any] = None) -> None:
        if self._active_state is not None:
            self._last_bridge_telemetry = _snapshot_bridge_telemetry(self._active_state)
            self._last_alidade_telemetry = _snapshot_alidade_telemetry(self._active_state)
            self._last_gearbox_telemetry = _snapshot_gearbox_telemetry(self._active_state)
            self._last_faceted_concept_telemetry = _snapshot_faceted_concept_telemetry(
                self._active_state
            )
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
                    layer._is_style_layer = False
                    layer._is_concept_layer = False
                    layer._v21_slices = None
                    layer._v21_max_delta_ratio = None
                    layer._bridge_src_bank = None
                    layer._bridge_dst_items = None
                    layer._alidade_dial_observer = False
                    layer._alidade_console_slice = None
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
        from mlx_lm import generate as mlx_generate
        from mlx_lm.sample_utils import make_sampler

        try:
            if cartridge is not None:
                eff_gearbox_route = preprobed_gearbox
                eff_concepts_route = preprobed_concepts
                eff_alidade_gate = preprobed_alidade_gate
                encoded: Optional[List[int]] = None

                need_gb = cartridge.gearbox is not None and cartridge.gearbox_enabled and eff_gearbox_route is None
                need_fc = (
                    cartridge.faceted_concepts is not None
                    and cartridge.faceted_concepts_enabled
                    and eff_concepts_route is None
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
                if not (cartridge.gearbox is not None and cartridge.gearbox_enabled):
                    if cartridge.alidade is not None and cartridge.alidade_enabled:
                        if encoded is None:
                            encoded = list(
                                tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
                            )
                        if eff_alidade_gate is None:
                            eff_alidade_gate, _ = self.probe_alidade_gate(
                                model, tokenizer, encoded, cartridge
                            )

                self.attach_cartridge(
                    model=model,
                    config=cartridge,
                    tokenizer=tokenizer,
                    prompt_text=prompt,
                    style_coeff=style_coeff,
                    concept_coeff=concept_coeff,
                    logic_coeff=logic_coeff,
                    bridge_coeff=bridge_coeff,
                    preprobed_alidade_gate=eff_alidade_gate,
                    preprobed_gearbox=eff_gearbox_route,
                    preprobed_concepts=eff_concepts_route,
                )
                gb_clutch = bool(
                    eff_gearbox_route is not None and eff_gearbox_route.get("clutch_active")
                )
                cap_active = bool(
                    eff_concepts_route is not None and eff_concepts_route.get("capsule_active")
                )
                num_clutch, num_logic = compute_alidade_prefix_layout(
                    cartridge, logic_coeff=logic_coeff, alidade_gate_g=eff_alidade_gate
                )
                eff_num_clutch = (
                    0
                    if (cartridge.gearbox is not None and cartridge.gearbox_enabled)
                    else num_clutch
                )
                if gb_clutch or cap_active or (eff_num_clutch + num_logic) > 0:
                    if encoded is None:
                        encoded = list(tokenizer.encode(prompt, add_special_tokens=add_special_tokens))
                    prompt_input: Any = self.prepare_token_ids_with_prefixes(
                        encoded,
                        cartridge,
                        tokenizer=tokenizer,
                        logic_coeff=logic_coeff,
                        alidade_gate_g=eff_alidade_gate,
                        gearbox_route=eff_gearbox_route,
                        concept_route=eff_concepts_route,
                    )
                else:
                    prompt_input = prompt
            else:
                self.reset_gearbox_state()
                self.reset_faceted_concept_state()
                self.reset_alidade_state()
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
