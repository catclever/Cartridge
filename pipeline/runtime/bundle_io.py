"""
Cartridge v2.x Runtime Configuration, Universal Bundle Loader, Cartridge Composer,
and Canonical Manifest / Bundle Serialization (`bundle_io`).

Centralizes manifest schema construction (`build_cartridge_manifest_dict`,
`build_bridge_manifest_section`, `build_slot2_cognition_manifest_section`,
`build_attitude_manifest_section`) and disk bundle serialization
(`write_cartridge_bundle_files`, `write_synaptic_bridge_files`) across v2.0–v2.6
(including Slot 2 Zero-Synthetic Multi-Topic Cognition, Slot 3 ValueForest +
Token-0 LeadAntiCapitulationSpec, and Mode A / Mode B Decoupled Cohabitation).
"""

import copy
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from safetensors.numpy import load_file as load_safetensors_numpy
from safetensors.numpy import save_file as save_safetensors_numpy

from pipeline.libs.hf_resolver import (
    default_hf_cache_roots,
    normalize_model_stem,
    pick_hf_snapshot_dir,
    resolve_model_path,
    validate_v2_1_precision,
)
from pipeline.libs.sae_loader import load_sae_slice_safetensors, save_sae_slice_safetensors
from pipeline.miners.attitude.schema import (
    ATTITUDE_PACK_FORMAT_ID,
    AttitudeSceneReplyPack,
    SceneReplyPair,
    load_attitude_pack,
    save_attitude_pack,
)
from pipeline.miners.capsules.schema import (
    CONCEPT_CAPSULE_PACK_FORMAT_ID,
    LEGAL_SOURCE_PACKS,
    AtomicCapsuleSpec,
    ConceptCapsulePack,
    load_capsule_pack,
    save_capsule_pack,
)
from pipeline.miners.faceted_concepts import (
    FACETED_CONCEPTS_FORMAT_ID,
    VALID_FACET_TYPES,
    ConceptEntityCore,
    ConceptFacetItem,
    FacetedConceptConfig,
    load_faceted_concepts_safetensors,
    save_faceted_concepts_safetensors,
)
from pipeline.runtime.book_activator import (
    CARTRIDGE_BOOK_ACTIVATOR_FORMAT_ID,
    SUPPORTED_BOOK_ACTIVATOR_FORMAT_IDS,
    UPSTREAM_BOOK_ACTIVATOR_FORMAT_ID,
    BookActivatorSlot2Bank,
)
from pipeline.runtime.chat_window import get_special_token_ids
from pipeline.runtime.cohab_decoupling import (
    LEGAL_COHAB_MODES,
    LEGAL_DYNAMIC_ORTHO_MODES,
    LEGAL_ORTHO_STRATEGIES,
    apply_cohab_mode_to_banks,
    validate_cohab_contract,
)
from pipeline.runtime.concept_atlas_v2 import (
    CONCEPT_ATLAS_V2_FORMAT_ID,
    LEGAL_CONCEPT_V2_ONE_HOP_MODES,
    LEGAL_CONCEPT_V2_ROUTER_MODES,
    ConceptAtlasV2Config,
    export_concept_atlas_v2_manifest_section,
    load_concept_atlas_v2_safetensors,
    save_concept_atlas_v2_safetensors,
)
from pipeline.runtime.early_voice import (
    DEFAULT_ANTI_WARMTH_GAMMA,
    DEFAULT_LEAD_BOOST,
    DEFAULT_LEAD_WINDOW_TOKENS,
    DEFAULT_MASK_MODE,
    DEFAULT_MAX_DELTA_RATIO_LEAD,
    DEFAULT_MAX_DELTA_RATIO_STEADY,
    DEFAULT_STEADY_SCALE,
    LEGAL_EARLY_MASK_MODES,
    AntiWarmthShellBank,
    EarlyVoiceProjectorBank,
)
from pipeline.runtime.gearbox import (
    GEARBOX_CLUTCH_FORMAT_ID,
    GearboxFadeSchedule,
    GearboxRuntimeConfig,
    load_gearbox_v2_safetensors,
    save_gearbox_v2_safetensors,
)
from pipeline.runtime.slices import (
    LEGAL_BRIDGE_BANK_TYPES,
    LEGAL_BRIDGE_STATE_MODES,
    LEGAL_V2_1_CLAMP_MODES,
    SAE_SECTION_TYPES,
    LayerSaeSlice,
    SynapticBridgeItem,
    _parse_layer_float_map,
    _pick_first_non_none,
    load_synaptic_bridge_safetensors,
    save_synaptic_bridge_safetensors,
    validate_clamp_mode,
)
from pipeline.runtime.slot2_cognition import (
    CARTRIDGE_SLOT2_COGNITION_FORMAT_ID,
    LEGAL_CHAT_GATE_MODES,
    Slot2CognitionBank,
)
from pipeline.runtime.slot3_attitude import (
    CARTRIDGE_ATTITUDE_V2_6_SCHEMA_VERSION,
    CARTRIDGE_MULTILAYER_VALUE_TREE_FORMAT_ID,
    LeadAntiCapitulationSpec,
    MultiLayerValueTreeBank,
    export_cartridge_v2_6_attitude_coexistence_spec,
    validate_attitude_v2_6_contract,
)

_default_model_cache_roots = default_hf_cache_roots
_pick_snapshot_dir = pick_hf_snapshot_dir
_normalize_mixer_model_stem = normalize_model_stem

_SLOT_ROLES: Dict[str, Set[str]] = {
    "style": {"style", "thought"},
    "cognition": {"cognition", "worldview", "mood"},
    "concept": {"concept"},
    "logic": {"logic"},
}

_FORBIDDEN_SOFTPLUS_MODES = frozenset(
    {"softplus", "softplus_floor", "deprecated_softplus", "baseline_deprecated_softplus"}
)


def _version_tuple(ver: str) -> Tuple[int, ...]:
    parts: List[int] = []
    for tok in str(ver or "2.0").strip().split("."):
        try:
            parts.append(int(tok))
        except ValueError:
            parts.append(0)
    return tuple(parts)


@dataclass
class CartridgeRuntimeConfig:
    """Framework-agnostic runtime representation of a v2.0–v2.6 Cartridge bundle."""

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

    # Gearbox v2 Turn-Local Ephemeral Clutch (Declarative Upstream invoker #021 / #036 / #037 / #040)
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

    # Cartridge v2.4 Slot 4: Atomic Concept Capsule Pack & Compiled Concept Atlas v2 (Concepts v2)
    capsule_pack: Optional[ConceptCapsulePack] = None
    capsule_pack_enabled: bool = True
    concept_atlas: Optional[ConceptAtlasV2Config] = None
    concept_atlas_enabled: bool = True
    concept_persona: Optional[str] = None
    concept_router_mode: Optional[str] = None
    concept_1hop_mode: Optional[str] = None
    concept_max_active: Optional[int] = None
    concept_max_tokens: Optional[int] = None

    # Cartridge v2.6 Slot 3: Attitude Scene-Reply Pack (Route 1 data layer) & Metadata Stub
    attitude_pack: Optional[AttitudeSceneReplyPack] = None
    attitude_pack_enabled: bool = True
    attitude_meta: Optional[Dict[str, Any]] = None

    # Cartridge v2.6 / v2.7 Slot 2: Zero-Synthetic Multi-Topic OR Zero-Summary BookActivator Bank
    slot2_cognition_bank: Optional[Union[Slot2CognitionBank, BookActivatorSlot2Bank]] = None
    slot2_cognition_enabled: bool = True
    slot2_coeff: float = 1.0

    # Cartridge v2.6 Slot 3: Compiled ValueForest Bank (#049) + Token-0 LeadAntiCapitulationSpec (#050 v2)
    slot3_attitude_bank: Optional[MultiLayerValueTreeBank] = None
    slot3_lead_anti_spec: Optional[LeadAntiCapitulationSpec] = None
    slot3_attitude_enabled: bool = True
    slot3_coeff: float = 1.0

    # Cartridge v2.6 / v2.7 Decoupled Cohabitation Contract (#044 + #050 v2 + #055)
    cohab_contract: Optional[Dict[str, Any]] = None

    # Cartridge #054 Optional Early-to-Mid Layer Voice Projector & Anti-Warmth Shell
    early_voice_bank: Optional[EarlyVoiceProjectorBank] = None
    early_voice_enabled: bool = True
    early_voice_coeff: float = 1.0
    early_voice_mask_mode: str = DEFAULT_MASK_MODE
    early_voice_lead_window_tokens: int = DEFAULT_LEAD_WINDOW_TOKENS
    early_voice_lead_boost: float = DEFAULT_LEAD_BOOST
    early_voice_steady_scale: float = DEFAULT_STEADY_SCALE
    early_voice_max_delta_ratio_lead: float = DEFAULT_MAX_DELTA_RATIO_LEAD
    early_voice_max_delta_ratio_steady: float = DEFAULT_MAX_DELTA_RATIO_STEADY
    early_voice_steady_decay_end_token: Optional[int] = None
    slot4_coact_slot2_scale: float = 0.55
    slot4_coact_early_voice_scale: float = 0.60
    anti_warmth_bank: Optional[AntiWarmthShellBank] = None
    anti_warmth_enabled: bool = False
    anti_warmth_gamma: float = DEFAULT_ANTI_WARMTH_GAMMA
    early_voice_gate_override: Optional[float] = None

    # Cartridge v2.6 / v2.7 Soft-Token Coexistence Guard (#036):
    # Default False preserves legacy v2.0 `logic_prompt` tests; True rejects pre-user soft tokens.
    forbid_pre_user_soft_tokens: bool = False

    def __post_init__(self) -> None:
        self.forbid_pre_user_soft_tokens = bool(self.forbid_pre_user_soft_tokens)
        self.early_voice_enabled = bool(self.early_voice_enabled)
        self.early_voice_coeff = float(self.early_voice_coeff)
        if not (math.isfinite(self.early_voice_coeff) and self.early_voice_coeff >= 0.0):
            raise ValueError(
                f"early_voice_coeff must be finite and >= 0.0, got {self.early_voice_coeff}."
            )
        ev_mm = str(self.early_voice_mask_mode or DEFAULT_MASK_MODE).strip().lower()
        if ev_mm not in LEGAL_EARLY_MASK_MODES:
            raise ValueError(
                f"Illegal early_voice_mask_mode='{self.early_voice_mask_mode}'; "
                f"expected one of {LEGAL_EARLY_MASK_MODES}."
            )
        self.early_voice_mask_mode = ev_mm
        if self.early_voice_steady_decay_end_token is not None:
            sde = int(self.early_voice_steady_decay_end_token)
            if sde < int(self.early_voice_lead_window_tokens):
                raise ValueError(
                    f"early_voice_steady_decay_end_token ({sde}) must be >= "
                    f"early_voice_lead_window_tokens ({self.early_voice_lead_window_tokens})."
                )
            self.early_voice_steady_decay_end_token = sde
        self.slot4_coact_slot2_scale = float(self.slot4_coact_slot2_scale)
        if not (math.isfinite(self.slot4_coact_slot2_scale) and self.slot4_coact_slot2_scale >= 0.0):
            raise ValueError(
                f"slot4_coact_slot2_scale must be finite and >= 0.0, got {self.slot4_coact_slot2_scale}."
            )
        self.slot4_coact_early_voice_scale = float(self.slot4_coact_early_voice_scale)
        if not (
            math.isfinite(self.slot4_coact_early_voice_scale)
            and self.slot4_coact_early_voice_scale >= 0.0
        ):
            raise ValueError(
                "slot4_coact_early_voice_scale must be finite and >= 0.0, "
                f"got {self.slot4_coact_early_voice_scale}."
            )
        self.anti_warmth_enabled = bool(self.anti_warmth_enabled)
        self.anti_warmth_gamma = float(self.anti_warmth_gamma)
        if not (math.isfinite(self.anti_warmth_gamma) and self.anti_warmth_gamma >= 0.0):
            raise ValueError(
                f"anti_warmth_gamma must be finite and >= 0.0, got {self.anti_warmth_gamma}."
            )
        if self.early_voice_gate_override is not None:
            g_ov = float(self.early_voice_gate_override)
            if not math.isfinite(g_ov):
                raise ValueError(
                    f"early_voice_gate_override must be finite, got {self.early_voice_gate_override}."
                )
            self.early_voice_gate_override = g_ov
        self.slot2_cognition_enabled = bool(self.slot2_cognition_enabled)
        self.slot2_coeff = float(self.slot2_coeff)
        if not (math.isfinite(self.slot2_coeff) and self.slot2_coeff >= 0.0):
            raise ValueError(f"slot2_coeff must be finite and >= 0.0, got {self.slot2_coeff}.")
        self.slot3_attitude_enabled = bool(self.slot3_attitude_enabled)
        self.slot3_coeff = float(self.slot3_coeff)
        if not (math.isfinite(self.slot3_coeff) and self.slot3_coeff >= 0.0):
            raise ValueError(f"slot3_coeff must be finite and >= 0.0, got {self.slot3_coeff}.")

        if (
            self.slot3_lead_anti_spec is None
            and self.slot3_attitude_bank is not None
            and self.slot3_attitude_bank.lead_anti_spec is not None
        ):
            self.slot3_lead_anti_spec = self.slot3_attitude_bank.lead_anti_spec
        elif (
            self.slot3_lead_anti_spec is not None
            and self.slot3_attitude_bank is not None
            and self.slot3_attitude_bank.lead_anti_spec is None
        ):
            self.slot3_attitude_bank.lead_anti_spec = self.slot3_lead_anti_spec

        if self.slot2_cognition_bank is not None or self.slot3_attitude_bank is not None:
            self.forbid_pre_user_soft_tokens = True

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
            min_allowed = (
                1
                if (
                    self.faceted_concepts is not None
                    and self.capsule_pack is None
                    and self.concept_atlas is None
                )
                else 0
            )
            if self.concept_stage < min_allowed:
                raise ValueError(f"concept_stage must be >= {min_allowed}, got {self.concept_stage}.")
        if self.concept_top_k_override is not None:
            self.concept_top_k_override = int(self.concept_top_k_override)
            if self.concept_top_k_override < 1:
                raise ValueError(
                    f"concept_top_k_override must be >= 1, got {self.concept_top_k_override}."
                )
        self.concept_atlas_enabled = bool(self.concept_atlas_enabled)
        if self.concept_persona is not None:
            cp = str(self.concept_persona).strip()
            self.concept_persona = cp or None
        if self.concept_router_mode is not None:
            rm = str(self.concept_router_mode).strip()
            if rm and rm not in LEGAL_CONCEPT_V2_ROUTER_MODES:
                raise ValueError(
                    f"Illegal concept_router_mode='{rm}'; expected one of {LEGAL_CONCEPT_V2_ROUTER_MODES}."
                )
            self.concept_router_mode = rm or None
        if self.concept_1hop_mode is not None:
            hm = str(self.concept_1hop_mode).strip()
            if hm and hm not in LEGAL_CONCEPT_V2_ONE_HOP_MODES:
                raise ValueError(
                    f"Illegal concept_1hop_mode='{hm}'; expected one of {LEGAL_CONCEPT_V2_ONE_HOP_MODES}."
                )
            self.concept_1hop_mode = hm or None
        if self.concept_max_active is not None:
            self.concept_max_active = int(self.concept_max_active)
            if self.concept_max_active < 1:
                raise ValueError(
                    f"concept_max_active must be >= 1, got {self.concept_max_active}."
                )
        if self.concept_max_tokens is not None:
            self.concept_max_tokens = int(self.concept_max_tokens)
            if self.concept_max_tokens < 24:
                raise ValueError(
                    f"concept_max_tokens must be >= 24, got {self.concept_max_tokens}."
                )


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
            # [BUG FIX - Per-Slice max_delta_ratio Shadowing Prevention (#042)]
            # 1. Problem fixed: Top-level `manifest["max_delta_ratio_by_layer"][24] = 0.22`
            #    previously overwrote section-level `style.max_delta_ratio_by_layer` /
            #    `style.max_delta_ratio` (`0.11`) during bundle loading.
            # 2. Resolution: Populate `sl_max_ratio` from the section's own per-layer/scalar
            #    `max_delta_ratio` first, falling back to `cfg.max_delta_ratio_by_layer` only
            #    when the section omits it; top-level `cfg.max_delta_ratio_by_layer` remains
            #    intact as the combined layer envelope in the runtime backends.
            # 3. Caveat: Runtime backends (`mlx_backend`, `torch_backend`) clamp each slice to
            #    `min(sl.max_delta_ratio, layer_cap)` so tighter top-level overrides still apply.
            sec_sl_max_ratio = sec_max_ratio_map.get(l_idx, sec_max_ratio)
            sl_max_ratio = (
                sec_sl_max_ratio
                if sec_sl_max_ratio is not None
                else cfg.max_delta_ratio_by_layer.get(l_idx)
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
                sec_sl_max_ratio = sec_max_ratio_map.get(l_idx, sec_max_ratio)
                sl_max_ratio = (
                    sec_sl_max_ratio
                    if sec_sl_max_ratio is not None
                    else cfg.max_delta_ratio_by_layer.get(l_idx)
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


def _is_book_activator_section(cognition_meta: Mapping[str, Any]) -> bool:
    fmt = str(cognition_meta.get("format") or "").strip()
    sec_type = str(cognition_meta.get("type") or "").strip().lower()
    return sec_type == "book_activator_slot2" or fmt in SUPPORTED_BOOK_ACTIVATOR_FORMAT_IDS


def _is_slot2_multitopic_section(cognition_meta: Mapping[str, Any]) -> bool:
    if _is_book_activator_section(cognition_meta):
        return False
    fmt = str(cognition_meta.get("format") or "").strip()
    sec_type = str(cognition_meta.get("type") or "").strip().lower()
    if fmt == CARTRIDGE_SLOT2_COGNITION_FORMAT_ID or sec_type == "slot2_multitopic_cognition":
        return True
    w_ref = cognition_meta.get("weights_path")
    return isinstance(w_ref, str) and bool(w_ref.strip())


def _is_compiled_slot3_section(attitude_meta: Mapping[str, Any]) -> bool:
    fmt = str(attitude_meta.get("format") or "").strip()
    if attitude_meta.get("compiled") is True:
        return True
    if fmt == CARTRIDGE_MULTILAYER_VALUE_TREE_FORMAT_ID:
        return True
    w_ref = attitude_meta.get("weights_path")
    return isinstance(w_ref, str) and bool(w_ref.strip())


def load_cartridge_bundle(cartridge_dir: str) -> CartridgeRuntimeConfig:
    """
    Universal Cartridge v2.x loader supporting:
      - **v2.0** cartridges (`version: "2.0"`, `style.type == "sae_soft_clamp"`,
        `style_sae_slice.safetensors`, `concept.mode == "lexical_match_only"`, `logic_prompt.safetensors`)
      - **v2.1** multi-layer Invoker/Mother-Furnace & False Free Will v2 cartridges
      - **v2.2–v2.4** Slot 5 `"bridges"`, Gearbox v2 Clutch, Slot 4 Faceted/Capsule Concepts
      - **v2.6** Slot 2 Zero-Synthetic Multi-Topic Cognition (`Slot2CognitionBank`),
        Slot 3 Compiled ValueForest + Token-0 (`MultiLayerValueTreeBank` + `LeadAntiCapitulationSpec`),
        and `cohab_contract` (Mode A / Mode B decoupled cohabitation).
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

    # Top-level optional v2.6 pre-user soft-token coexistence guard
    if manifest.get("forbid_pre_user_soft_tokens") is not None:
        cfg.forbid_pre_user_soft_tokens = bool(manifest["forbid_pre_user_soft_tokens"])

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

    # --- 2. Optional Cognition Section: v2.7 BookActivator, v2.6 Multi-Topic Bank, OR Legacy Static SAE Slices ---
    cognition_meta = manifest.get("cognition")
    if isinstance(cognition_meta, dict) and cognition_meta:
        if _is_book_activator_section(cognition_meta):
            eff_prec = _pick_first_non_none(cognition_meta.get("precision"), manifest.get("precision"))
            if eff_prec is not None:
                validate_v2_1_precision(str(eff_prec))
            sf = cognition_meta.get("softplus_floor", 0.0)
            if sf is not None and float(sf) > 0.0:
                raise ValueError(
                    f"Slot 2 BookActivator strictly forbids softplus_floor > 0 (got {sf})."
                )
            cm = str(cognition_meta.get("clamp_mode") or "").strip().lower()
            if cm in _FORBIDDEN_SOFTPLUS_MODES:
                raise ValueError(
                    f"Slot 2 BookActivator strictly forbids clamp_mode='{cm}'."
                )
            if bool(cognition_meta.get("apply_b_dec_to_input", False)):
                raise ValueError(
                    "Slot 2 BookActivator requires apply_b_dec_to_input=False."
                )
            if cognition_meta.get("forbid_pre_user_soft_tokens") is False:
                raise ValueError(
                    "Slot 2 BookActivator requires forbid_pre_user_soft_tokens=True."
                )
            raw_cgm = cognition_meta.get("chat_gate_mode")
            norm_cgm: Optional[str] = None
            if raw_cgm is not None:
                norm_cgm = str(raw_cgm).strip().lower()
                if norm_cgm not in LEGAL_CHAT_GATE_MODES:
                    raise ValueError(
                        f"Unsupported cognition.chat_gate_mode='{raw_cgm}'. "
                        f"Expected one of {LEGAL_CHAT_GATE_MODES}."
                    )
            w_ref = _pick_first_non_none(
                cognition_meta.get("weights_path"),
                cognition_meta.get("file"),
                cognition_meta.get("path"),
            )
            if not w_ref:
                raise ValueError("manifest['cognition'] book_activator_slot2 section must specify 'weights_path'.")
            w_path = str(w_ref) if os.path.isabs(str(w_ref)) else os.path.join(cartridge_dir, str(w_ref))
            cfg.slot2_cognition_bank = BookActivatorSlot2Bank.load_safetensors(w_path)
            if norm_cgm is not None:
                cfg.slot2_cognition_bank.chat_gate_mode = norm_cgm
            if cognition_meta.get("enabled") is not None:
                cfg.slot2_cognition_enabled = bool(cognition_meta["enabled"])
            if cognition_meta.get("default_coeff") is not None or cognition_meta.get("coeff") is not None:
                cfg.slot2_coeff = float(
                    _pick_first_non_none(cognition_meta.get("default_coeff"), cognition_meta.get("coeff"))
                )
            cfg.forbid_pre_user_soft_tokens = True
        elif _is_slot2_multitopic_section(cognition_meta):
            eff_prec = _pick_first_non_none(cognition_meta.get("precision"), manifest.get("precision"))
            if eff_prec is not None:
                validate_v2_1_precision(str(eff_prec))
            sf = cognition_meta.get("softplus_floor", 0.0)
            if sf is not None and float(sf) > 0.0:
                raise ValueError(
                    f"Slot 2 multi-topic cognition strictly forbids softplus_floor > 0 (got {sf})."
                )
            cm = str(cognition_meta.get("clamp_mode") or "").strip().lower()
            if cm in _FORBIDDEN_SOFTPLUS_MODES:
                raise ValueError(
                    f"Slot 2 multi-topic cognition strictly forbids clamp_mode='{cm}'."
                )
            if bool(cognition_meta.get("apply_b_dec_to_input", False)):
                raise ValueError(
                    "Slot 2 multi-topic cognition requires apply_b_dec_to_input=False."
                )
            if cognition_meta.get("forbid_pre_user_soft_tokens") is False:
                raise ValueError(
                    "Slot 2 multi-topic cognition requires forbid_pre_user_soft_tokens=True."
                )
            raw_cgm = cognition_meta.get("chat_gate_mode")
            norm_cgm: Optional[str] = None
            if raw_cgm is not None:
                norm_cgm = str(raw_cgm).strip().lower()
                if norm_cgm not in LEGAL_CHAT_GATE_MODES:
                    raise ValueError(
                        f"Unsupported cognition.chat_gate_mode='{raw_cgm}'. "
                        f"Expected one of {LEGAL_CHAT_GATE_MODES}."
                    )
            w_ref = _pick_first_non_none(
                cognition_meta.get("weights_path"),
                cognition_meta.get("file"),
                cognition_meta.get("path"),
            )
            if not w_ref:
                raise ValueError("manifest['cognition'] multi-topic section must specify 'weights_path'.")
            w_path = str(w_ref) if os.path.isabs(str(w_ref)) else os.path.join(cartridge_dir, str(w_ref))
            cfg.slot2_cognition_bank = Slot2CognitionBank.load_safetensors(w_path)
            if norm_cgm is not None:
                cfg.slot2_cognition_bank.chat_gate_mode = norm_cgm
            if cognition_meta.get("enabled") is not None:
                cfg.slot2_cognition_enabled = bool(cognition_meta["enabled"])
            if cognition_meta.get("default_coeff") is not None or cognition_meta.get("coeff") is not None:
                cfg.slot2_coeff = float(
                    _pick_first_non_none(cognition_meta.get("default_coeff"), cognition_meta.get("coeff"))
                )
            cfg.forbid_pre_user_soft_tokens = True
        else:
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

    # --- 6. Optional Gearbox v2 Turn-Local Ephemeral Clutch ---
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
        if gearbox_meta.get("forbid_pre_user_soft_tokens") is not None:
            cfg.forbid_pre_user_soft_tokens = bool(gearbox_meta["forbid_pre_user_soft_tokens"])
        fade_ov = gearbox_meta.get("fade_schedule")
        if isinstance(fade_ov, dict) and fade_ov:
            raw_fs = fade_ov.get("fade_start_step")
            raw_fb = fade_ov.get("fade_biases", (-2.0, -5.0, -10.0, -10000.0))
            cfg.gearbox_fade_schedule_override = GearboxFadeSchedule(
                fade_start_step=int(raw_fs) if raw_fs is not None else None,
                fade_biases=tuple(float(b) for b in raw_fb),
            )

    # --- 8. Optional Slot 4: Concept Atlas v2 (v2.4), Concept Capsule Pack (v2.4), or Legacy Faceted Pack (v2.3) ---
    concepts_meta = manifest.get("concepts")
    if isinstance(concepts_meta, dict) and concepts_meta:
        c_fmt = str(concepts_meta.get("format", "")).strip()
        c_type = str(concepts_meta.get("type", "")).strip().lower()
        if not c_type:
            c_type = (
                CONCEPT_ATLAS_V2_FORMAT_ID
                if c_fmt == CONCEPT_ATLAS_V2_FORMAT_ID
                else "faceted_concept_pack"
            )
        if c_fmt == CONCEPT_ATLAS_V2_FORMAT_ID or c_type in (
            CONCEPT_ATLAS_V2_FORMAT_ID,
            "concept_atlas",
        ):
            if bool(concepts_meta.get("apply_b_dec_to_input", False)):
                raise ValueError(
                    "Slot 4 Concepts v2 Charter violation: manifest['concepts']['apply_b_dec_to_input'] must be False."
                )
            w_ref = _pick_first_non_none(
                concepts_meta.get("weights_path"),
                concepts_meta.get("atlas_weights_path"),
                concepts_meta.get("file"),
                concepts_meta.get("path"),
                concepts_meta.get("dir"),
            )
            if w_ref:
                w_path = (
                    str(w_ref)
                    if os.path.isabs(str(w_ref))
                    else os.path.join(cartridge_dir, str(w_ref))
                )
                cfg.concept_atlas = load_concept_atlas_v2_safetensors(w_path)
            if concepts_meta.get("enabled") is not None:
                cfg.concept_atlas_enabled = bool(concepts_meta["enabled"])
            if concepts_meta.get("stage") is not None:
                cfg.concept_stage = int(concepts_meta["stage"])
            if concepts_meta.get("persona") is not None:
                cfg.concept_persona = str(concepts_meta["persona"]).strip() or None
            if concepts_meta.get("router_mode") is not None:
                cfg.concept_router_mode = str(concepts_meta["router_mode"]).strip() or None
            if concepts_meta.get("one_hop_mode") is not None:
                cfg.concept_1hop_mode = str(concepts_meta["one_hop_mode"]).strip() or None
            if concepts_meta.get("max_active") is not None:
                cfg.concept_max_active = int(concepts_meta["max_active"])
            if concepts_meta.get("max_tokens") is not None:
                cfg.concept_max_tokens = int(concepts_meta["max_tokens"])
            # Optionally load coexisting raw capsule_pack if present on disk
            raw_pack_ref = _pick_first_non_none(
                concepts_meta.get("manifest_file"),
                concepts_meta.get("capsules_file"),
            )
            if raw_pack_ref:
                raw_pack_path = (
                    str(raw_pack_ref)
                    if os.path.isabs(str(raw_pack_ref))
                    else os.path.join(cartridge_dir, str(raw_pack_ref))
                )
                if os.path.exists(raw_pack_path):
                    cfg.capsule_pack = load_capsule_pack(raw_pack_path)
                    if concepts_meta.get("enabled") is not None:
                        cfg.capsule_pack_enabled = bool(concepts_meta["enabled"])
            cfg.__post_init__()
        elif c_type == "faceted_concept_pack":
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
        elif c_type == "concept_capsule_pack":
            c_ref = _pick_first_non_none(
                concepts_meta.get("manifest_file"),
                concepts_meta.get("file"),
                concepts_meta.get("dir"),
                concepts_meta.get("path"),
            )
            if c_ref:
                c_path = (
                    str(c_ref)
                    if os.path.isabs(str(c_ref))
                    else os.path.join(cartridge_dir, str(c_ref))
                )
                cfg.capsule_pack = load_capsule_pack(c_path)
            if concepts_meta.get("enabled") is not None:
                cfg.capsule_pack_enabled = bool(concepts_meta["enabled"])
            if concepts_meta.get("stage") is not None:
                cfg.concept_stage = int(concepts_meta["stage"])
            elif cfg.capsule_pack is not None and cfg.capsule_pack.default_stage is not None:
                cfg.concept_stage = int(cfg.capsule_pack.default_stage)
            if concepts_meta.get("top_k") is not None:
                cfg.concept_top_k_override = int(concepts_meta["top_k"])
            if concepts_meta.get("persona") is not None:
                cfg.concept_persona = str(concepts_meta["persona"]).strip() or None
            # Auto-load compiled ConceptAtlasV2Config if `weights_path` is also declared
            w_ref = _pick_first_non_none(
                concepts_meta.get("weights_path"),
                concepts_meta.get("atlas_weights_path"),
            )
            if w_ref:
                w_path = (
                    str(w_ref)
                    if os.path.isabs(str(w_ref))
                    else os.path.join(cartridge_dir, str(w_ref))
                )
                if os.path.exists(w_path):
                    cfg.concept_atlas = load_concept_atlas_v2_safetensors(w_path)
                    if concepts_meta.get("enabled") is not None:
                        cfg.concept_atlas_enabled = bool(concepts_meta["enabled"])
            cfg.__post_init__()
        else:
            raise ValueError(
                f"Unsupported manifest['concepts']['type']='{c_type}'. "
                "Expected 'concept_atlas_v2_4', 'concept_capsule_pack', or 'faceted_concept_pack'."
            )

    # --- 9. Optional Slot 3: Compiled ValueForest Bank (v2.6) AND/OR Attitude Scene-Reply Pack ---
    attitude_meta = manifest.get("attitude")
    if isinstance(attitude_meta, dict):
        cfg.attitude_meta = dict(attitude_meta)
        att_type = str(attitude_meta.get("type", "")).strip().lower()

        if _is_compiled_slot3_section(attitude_meta):
            eff_prec = _pick_first_non_none(attitude_meta.get("precision"), manifest.get("precision"))
            validate_attitude_v2_6_contract(
                attitude_meta,
                precision=str(eff_prec) if eff_prec is not None else None,
            )
            if manifest.get("forbid_pre_user_soft_tokens") is False:
                raise ValueError(
                    "Attitude v2.6 contract violation: top-level manifest.forbid_pre_user_soft_tokens cannot be False."
                )

            w_ref = _pick_first_non_none(attitude_meta.get("weights_path"), attitude_meta.get("path"))
            if not w_ref:
                raise ValueError(
                    "Compiled manifest['attitude'] v2.6 section must specify 'weights_path' or 'path'."
                )
            w_path = str(w_ref) if os.path.isabs(str(w_ref)) else os.path.join(cartridge_dir, str(w_ref))

            # Optional companion LeadAntiCapitulationSpec
            la_sec = attitude_meta.get("lead_anti_capitulation")
            lead_ref = _pick_first_non_none(
                attitude_meta.get("lead_anti_weights_path"),
                la_sec.get("path") if isinstance(la_sec, dict) else None,
            )
            lead_path: Optional[str] = None
            if lead_ref:
                cand_lp = (
                    str(lead_ref)
                    if os.path.isabs(str(lead_ref))
                    else os.path.join(cartridge_dir, str(lead_ref))
                )
                if os.path.isfile(cand_lp):
                    lead_path = cand_lp
            if lead_path is None:
                stem_w = (
                    w_path[: -len(".safetensors")]
                    if w_path.lower().endswith(".safetensors")
                    else w_path
                )
                auto_lp = f"{stem_w}_lead_anti.safetensors"
                if os.path.isfile(auto_lp):
                    lead_path = auto_lp

            bank_s3 = MultiLayerValueTreeBank.load_safetensors(w_path, lead_anti_path=lead_path)
            cfg.slot3_attitude_bank = bank_s3
            cfg.slot3_lead_anti_spec = bank_s3.lead_anti_spec
            if attitude_meta.get("enabled") is not None:
                cfg.slot3_attitude_enabled = bool(attitude_meta["enabled"])
            if attitude_meta.get("default_coeff") is not None or attitude_meta.get("coeff") is not None:
                cfg.slot3_coeff = float(
                    _pick_first_non_none(attitude_meta.get("default_coeff"), attitude_meta.get("coeff"))
                )
            cfg.forbid_pre_user_soft_tokens = True

            # Also load coexisting Route 1 data pack if files exist
            pack_ref = _pick_first_non_none(
                attitude_meta.get("manifest_file"),
                attitude_meta.get("file"),
                attitude_meta.get("dir"),
            )
            if pack_ref:
                pack_path = (
                    str(pack_ref)
                    if os.path.isabs(str(pack_ref))
                    else os.path.join(cartridge_dir, str(pack_ref))
                )
                if os.path.exists(pack_path):
                    cfg.attitude_pack = load_attitude_pack(pack_path)
                    if attitude_meta.get("enabled") is not None:
                        cfg.attitude_pack_enabled = bool(attitude_meta["enabled"])
        elif att_type == "attitude_scene_reply_pack":
            a_ref = _pick_first_non_none(
                attitude_meta.get("manifest_file"),
                attitude_meta.get("file"),
                attitude_meta.get("dir"),
                attitude_meta.get("path"),
            )
            if a_ref:
                a_path = (
                    str(a_ref)
                    if os.path.isabs(str(a_ref))
                    else os.path.join(cartridge_dir, str(a_ref))
                )
                cfg.attitude_pack = load_attitude_pack(a_path)
            if attitude_meta.get("enabled") is not None:
                cfg.attitude_pack_enabled = bool(attitude_meta["enabled"])

    # --- 10. Optional Slot 2 × Slot 3 Decoupled Cohabitation Contract (v2.6) ---
    cohab_meta = manifest.get("cohab_contract")
    if cohab_meta is not None:
        if not isinstance(cohab_meta, dict):
            raise ValueError("manifest['cohab_contract'] must be a JSON object when provided.")
        if cohab_meta:
            validate_cohab_contract(cohab_meta)
            cfg.cohab_contract = copy.deepcopy(cohab_meta)

    # --- 11. Optional Early-to-Mid Layer Voice Projector (#054) ---
    ev_meta = manifest.get("early_voice")
    if isinstance(ev_meta, dict) and ev_meta:
        if ev_meta.get("enabled") is not None:
            cfg.early_voice_enabled = bool(ev_meta["enabled"])
        w_ref = _pick_first_non_none(
            ev_meta.get("weights_path"),
            ev_meta.get("path"),
            ev_meta.get("file"),
        )
        if w_ref:
            w_path = (
                str(w_ref)
                if os.path.isabs(str(w_ref))
                else os.path.join(cartridge_dir, str(w_ref))
            )
            cfg.early_voice_bank = EarlyVoiceProjectorBank.load_safetensors(w_path)
        if ev_meta.get("mask_mode") is not None:
            cfg.early_voice_mask_mode = str(ev_meta["mask_mode"]).strip().lower()
        if ev_meta.get("coeff") is not None:
            cfg.early_voice_coeff = float(ev_meta["coeff"])
        if ev_meta.get("lead_window_tokens") is not None:
            cfg.early_voice_lead_window_tokens = int(ev_meta["lead_window_tokens"])
        if ev_meta.get("lead_boost") is not None:
            cfg.early_voice_lead_boost = float(ev_meta["lead_boost"])
        if ev_meta.get("steady_scale") is not None:
            cfg.early_voice_steady_scale = float(ev_meta["steady_scale"])
        if ev_meta.get("max_delta_ratio_lead") is not None:
            cfg.early_voice_max_delta_ratio_lead = float(ev_meta["max_delta_ratio_lead"])
        if ev_meta.get("max_delta_ratio_steady") is not None:
            cfg.early_voice_max_delta_ratio_steady = float(ev_meta["max_delta_ratio_steady"])
        if ev_meta.get("steady_decay_end_token") is not None:
            cfg.early_voice_steady_decay_end_token = int(ev_meta["steady_decay_end_token"])

    cfg.__post_init__()
    return cfg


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


def build_bridge_item_manifest_entry(
    bridge: SynapticBridgeItem,
    rel_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the canonical manifest `bridges.items[i]` dictionary for one `SynapticBridgeItem`."""
    entry: Dict[str, Any] = {
        "id": bridge.bridge_id,
        "file": rel_file or f"bridges/{bridge.bridge_id}.safetensors",
        "src_layer": int(bridge.src_layer),
        "dst_layer": int(bridge.dst_layer),
        "rule_name": bridge.rule_name,
        "enabled": bool(bridge.enabled),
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
    }
    if bridge.d_content_guard is not None:
        entry["d_content_guard"] = int(bridge.d_content_guard)
    return entry


def build_bridge_manifest_section(
    bridges: Sequence[SynapticBridgeItem],
    *,
    bridge_files: Optional[Mapping[str, str]] = None,
    state_mode: str = "per_turn_stateless",
    enabled: bool = True,
    default_coeff: float = 1.0,
    default_gate_deadzone: Optional[float] = None,
    default_sensitization_kappa: Optional[float] = None,
    marginal_max_delta_ratio: float = 0.0,
    combined_max_delta_ratio: float = 0.38,
    include_marginal_when_zero: bool = False,
) -> Dict[str, Any]:
    """Build the canonical `manifest['bridges']` dictionary shared across runtime, assembler, and bridge packer."""
    b_files = bridge_files or {}
    items_meta = [
        build_bridge_item_manifest_entry(
            b,
            rel_file=b_files.get(b.bridge_id, f"bridges/{b.bridge_id}.safetensors"),
        )
        for b in bridges
    ]
    section: Dict[str, Any] = {
        "type": "synaptic_bridge_bank",
        "state_mode": str(state_mode or "per_turn_stateless").strip().lower(),
        "enabled": bool(enabled),
        "default_coeff": float(default_coeff),
    }
    if default_gate_deadzone is not None:
        section["default_gate_deadzone"] = float(default_gate_deadzone)
    if default_sensitization_kappa is not None:
        section["default_sensitization_kappa"] = float(default_sensitization_kappa)
    if include_marginal_when_zero or float(marginal_max_delta_ratio) > 0.0:
        section["marginal_max_delta_ratio"] = float(marginal_max_delta_ratio)
    section["combined_max_delta_ratio"] = float(combined_max_delta_ratio)
    section["items"] = items_meta
    return section


def write_synaptic_bridge_files(
    output_dir: str,
    bridges: Sequence[SynapticBridgeItem],
    *,
    caller_name: str = "cartridge bundle writer",
) -> Dict[str, str]:
    """Validate duplicate IDs/types and write `bridges/<bridge_id>.safetensors` files under `output_dir`."""
    bridges_dir = os.path.join(output_dir, "bridges")
    os.makedirs(bridges_dir, exist_ok=True)
    bridge_files: Dict[str, str] = {}
    seen_ids: Set[str] = set()
    for b in bridges:
        if not isinstance(b, SynapticBridgeItem):
            raise TypeError(f"Expected SynapticBridgeItem, got {type(b).__name__}.")
        if b.bridge_id in seen_ids:
            raise ValueError(f"Duplicate bridge_id '{b.bridge_id}' in {caller_name}.")
        seen_ids.add(b.bridge_id)
        rel_file = f"bridges/{b.bridge_id}.safetensors"
        save_synaptic_bridge_safetensors(os.path.join(output_dir, rel_file), b)
        bridge_files[b.bridge_id] = rel_file
    return bridge_files


def build_slot2_cognition_manifest_section(
    bank: Union[Slot2CognitionBank, BookActivatorSlot2Bank],
    *,
    weights_path: Optional[str] = None,
    config_path: Optional[str] = None,
    enabled: bool = True,
    default_coeff: float = 1.0,
    cohab_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the canonical Manifest v2.6/v2.7 `manifest['cognition']` section for Slot 2."""
    if isinstance(bank, BookActivatorSlot2Bank):
        eff_mode = str(
            cohab_mode
            or bank.metadata.get("cohab_mode")
            or ("mode_b" if set(bank.layers).isdisjoint({20, 22, 24}) else "mode_a")
        ).strip().lower()
        eff_w = str(weights_path or "cognition/slot2_book_activator.safetensors")
        eff_c = str(config_path or "cognition/slot2_book_activator_config.json")
        sec: Dict[str, Any] = {
            "type": "book_activator_slot2",
            "format": bank.format_id,
            "persona_id": bank.persona_id,
            "book_id": bank.book_id,
            "weights_path": eff_w,
            "config_path": eff_c,
            "layers": [int(l) for l in bank.layers],
            "alpha_by_layer": {str(l): float(bank.alpha_by_layer[l]) for l in bank.layers},
            "max_delta_ratio": float(bank.max_delta_ratio),
            "cohab_mode": eff_mode,
            "source_kind": "book_activator_zero_summary",
            "filter_mode": bank.filter_mode,
            "score_mode": bank.score_mode,
            "gate_mode": bank.gate_mode,
            "chat_gate_mode": bank.chat_gate_mode,
            "dual_center_zeroing": True,
            "router_mode": bank.router_mode,
            "router_ema_rho": float(bank.router_ema_rho),
            "num_clusters": int(bank.num_clusters),
            "forbid_pre_user_soft_tokens": True,
            "apply_b_dec_to_input": False,
            "softplus_floor": 0.0,
            "enabled": bool(enabled),
            "default_coeff": float(default_coeff),
        }
        raw_pa = bank.pruning_audit if isinstance(bank.pruning_audit, Mapping) else {}
        if raw_pa:
            pruned_map = (
                raw_pa.get("rule3_pruned")
                if isinstance(raw_pa.get("rule3_pruned"), Mapping)
                else {}
            )
            plot_list = list(raw_pa.get("plot_or_local_facets") or ())
            sel_list = [int(i) for i in (raw_pa.get("selected_unit_ids") or ())]
            sec["pruning_audit"] = {
                "filter_mode": str(raw_pa.get("filter_mode", bank.filter_mode)),
                "k_total": int(
                    raw_pa.get(
                        "k_total",
                        bank.metadata.get("num_units_raw", len(sel_list) + len(plot_list)),
                    )
                ),
                "selected_unit_ids": sel_list,
                "num_selected": len(sel_list),
                "num_plot_or_local_facets": len(plot_list),
                "plot_or_local_unit_ids": [
                    int(row["unit_id"])
                    for row in plot_list
                    if isinstance(row, Mapping) and "unit_id" in row
                ],
                "rule3_pruned_counts": {
                    "dead": len(pruned_map.get("dead") or ()),
                    "local": len(pruned_map.get("local") or ()),
                    "duplicate": len(pruned_map.get("duplicate") or ()),
                },
            }
        return sec

    eff_mode = str(
        cohab_mode
        or bank.metadata.get("cohab_mode")
        or ("mode_b" if set(bank.layers).isdisjoint({20, 22, 24}) else "mode_a")
    ).strip().lower()
    return {
        "type": "slot2_multitopic_cognition",
        "format": CARTRIDGE_SLOT2_COGNITION_FORMAT_ID,
        "persona_id": bank.persona_id,
        "weights_path": str(weights_path or "cognition/slot2_cognition.safetensors"),
        "config_path": str(config_path or "cognition/slot2_cognition_config.json"),
        "layers": [int(l) for l in bank.layers],
        "cohab_mode": eff_mode,
        "score_mode": bank.score_mode,
        "gate_mode": bank.gate_mode,
        "chat_gate_mode": bank.chat_gate_mode,
        "dual_center_zeroing": True,
        "router_mode": bank.router_mode,
        "router_ema_rho": float(bank.router_ema_rho),
        "num_clusters": int(bank.num_clusters),
        "forbid_pre_user_soft_tokens": True,
        "apply_b_dec_to_input": False,
        "softplus_floor": 0.0,
        "enabled": bool(enabled),
        "default_coeff": float(default_coeff),
    }


def build_concepts_manifest_section(
    *,
    faceted_concepts: Optional[FacetedConceptConfig] = None,
    capsule_pack: Optional[ConceptCapsulePack] = None,
    concept_atlas: Optional[ConceptAtlasV2Config] = None,
    concepts_file: Optional[str] = None,
    concept_atlas_weights_path: Optional[str] = None,
    faceted_enabled: bool = True,
    capsule_enabled: bool = True,
    concept_atlas_enabled: bool = True,
    concept_stage: Optional[int] = None,
    concept_top_k: Optional[int] = None,
    concept_persona: Optional[str] = None,
    compiled: bool = False,
) -> Optional[Dict[str, Any]]:
    """Build the canonical `manifest['concepts']` metadata for v2.4 Concept Atlas, capsule packs, or v2.3 faceted packs."""
    if concept_atlas is not None:
        w_rel = str(concept_atlas_weights_path or "concepts/concept_atlas_v2.safetensors")
        atlas_sec = export_concept_atlas_v2_manifest_section(
            concept_atlas,
            rel_weights_path=w_rel,
            enabled=bool(concept_atlas_enabled),
            concept_stage=concept_stage,
            concept_persona=concept_persona,
        )
        if capsule_pack is not None:
            base_rel = concepts_file or "concepts"
            if base_rel.endswith(".jsonl"):
                jsonl_rel = base_rel
                parent_rel = os.path.dirname(jsonl_rel)
                manifest_rel = (
                    f"{parent_rel}/capsule_pack_manifest.json"
                    if parent_rel
                    else "capsule_pack_manifest.json"
                )
            else:
                prefix = base_rel.rstrip("/")
                jsonl_rel = f"{prefix}/capsules.jsonl"
                manifest_rel = f"{prefix}/capsule_pack_manifest.json"
            atlas_sec["pack_id"] = capsule_pack.pack_id
            atlas_sec["capsules_file"] = jsonl_rel
            atlas_sec["manifest_file"] = manifest_rel
        return atlas_sec

    if faceted_concepts is not None:
        fc_sec: Dict[str, Any] = {
            "type": "faceted_concept_pack",
            "format": FACETED_CONCEPTS_FORMAT_ID,
            "pack_id": faceted_concepts.pack_id,
            "file": concepts_file or f"concepts/{faceted_concepts.pack_id}.safetensors",
            "enabled": bool(faceted_enabled),
        }
        if concept_stage is not None:
            fc_sec["stage"] = int(concept_stage)
        if concept_top_k is not None:
            fc_sec["top_k"] = int(concept_top_k)
        return fc_sec

    if capsule_pack is not None:
        base_rel = concepts_file or "concepts"
        if base_rel.endswith(".jsonl"):
            jsonl_rel = base_rel
            parent_rel = os.path.dirname(jsonl_rel)
            manifest_rel = (
                f"{parent_rel}/capsule_pack_manifest.json"
                if parent_rel
                else "capsule_pack_manifest.json"
            )
        else:
            prefix = base_rel.rstrip("/")
            jsonl_rel = f"{prefix}/capsules.jsonl"
            manifest_rel = f"{prefix}/capsule_pack_manifest.json"

        cp_sec: Dict[str, Any] = {
            "type": "concept_capsule_pack",
            "format": capsule_pack.format_id,
            "pack_id": capsule_pack.pack_id,
            "world_id": capsule_pack.world_id,
            "file": jsonl_rel,
            "manifest_file": manifest_rel,
            "num_capsules": len(capsule_pack.capsules),
            "source_pack_counts": capsule_pack.source_pack_counts(),
            "compiled": bool(compiled),
            "enabled": bool(capsule_enabled),
        }
        if concept_stage is not None:
            cp_sec["stage"] = int(concept_stage)
        elif capsule_pack.default_stage is not None:
            cp_sec["stage"] = int(capsule_pack.default_stage)
        if concept_top_k is not None:
            cp_sec["top_k"] = int(concept_top_k)
        return cp_sec

    return None


def build_attitude_manifest_section(
    *,
    attitude_pack: Optional[AttitudeSceneReplyPack] = None,
    attitude_meta: Optional[Mapping[str, Any]] = None,
    attitude_file: Optional[str] = None,
    attitude_enabled: bool = True,
    compiled: Optional[bool] = None,
    slot3_attitude_bank: Optional[MultiLayerValueTreeBank] = None,
    slot3_lead_anti_spec: Optional[LeadAntiCapitulationSpec] = None,
    weights_path: Optional[str] = None,
    config_path: Optional[str] = None,
    lead_anti_weights_path: Optional[str] = None,
    default_coeff: float = 1.0,
) -> Optional[Dict[str, Any]]:
    """
    Build the canonical `manifest['attitude']` section for:
      - Compiled v2.6 Slot 3 ValueForest (+ optional Token-0 `LeadAntiCapitulationSpec`)
      - Route 1 data pack (`attitude_scene_reply_pack`)
      - Legacy metadata stub.
    """
    if slot3_attitude_bank is not None:
        w_rel = str(weights_path or "attitude/value_forest.safetensors")
        c_rel = str(config_path or "attitude/value_forest_config.json")
        eff_lead = (
            slot3_lead_anti_spec
            if slot3_lead_anti_spec is not None
            else slot3_attitude_bank.lead_anti_spec
        )
        lead_rel = (
            str(lead_anti_weights_path or "attitude/value_forest_lead_anti.safetensors")
            if eff_lead is not None
            else None
        )
        spec = export_cartridge_v2_6_attitude_coexistence_spec(
            slot3_attitude_bank,
            rel_safetensors_path=w_rel,
            lead_anti_rel_path=lead_rel,
            preferred_layer_hook_order="style_before_attitude",
        )
        spec["compiled"] = True
        spec["weights_path"] = w_rel
        spec["config_path"] = c_rel
        spec["enabled"] = bool(attitude_enabled)
        spec["default_coeff"] = float(default_coeff)
        bank_meta = (
            slot3_attitude_bank.metadata
            if isinstance(slot3_attitude_bank.metadata, Mapping)
            else {}
        )
        if bank_meta.get("shell_mode"):
            spec["shell_mode"] = str(bank_meta["shell_mode"]).strip().lower()
        else:
            has_shell = any(
                int(arr.shape[1]) > 0
                for arr in slot3_attitude_bank.shell_basis_probe_by_layer.values()
                if arr is not None and arr.ndim == 2
            )
            spec["shell_mode"] = "c1_c2a" if has_shell else "c2a"
        if bank_meta.get("auto_layer_discovery") is not None:
            spec["auto_layer_discovery"] = copy.deepcopy(bank_meta["auto_layer_discovery"])
        if lead_rel is not None:
            spec["lead_anti_weights_path"] = lead_rel
            lead_stem = (
                lead_rel[: -len(".safetensors")]
                if lead_rel.lower().endswith(".safetensors")
                else lead_rel
            )
            spec["lead_anti_config_path"] = f"{lead_stem}_config.json"
        if attitude_pack is not None:
            base_rel = attitude_file or "attitude"
            if base_rel.endswith(".jsonl"):
                jsonl_rel = base_rel
                parent_rel = os.path.dirname(jsonl_rel)
                manifest_rel = (
                    f"{parent_rel}/attitude_pack_manifest.json"
                    if parent_rel
                    else "attitude_pack_manifest.json"
                )
            else:
                prefix = base_rel.rstrip("/")
                jsonl_rel = f"{prefix}/scene_reply_pairs.jsonl"
                manifest_rel = f"{prefix}/attitude_pack_manifest.json"
            pack_fields: Dict[str, Any] = {
                "pack_id": attitude_pack.pack_id,
                "book_title": attitude_pack.book_title,
                "language": attitude_pack.language,
                "file": jsonl_rel,
                "manifest_file": manifest_rel,
                "num_pairs": len(attitude_pack.pairs),
                "polarity_counts": attitude_pack.polarity_counts(),
                "evidence_form_counts": attitude_pack.evidence_form_counts(),
                "d_off_bank_ref": attitude_pack.d_off_bank_ref,
            }
            for k, v in pack_fields.items():
                if k not in spec:
                    spec[k] = v
        return spec

    if attitude_pack is not None:
        base_rel = attitude_file or "attitude"
        if base_rel.endswith(".jsonl"):
            jsonl_rel = base_rel
            parent_rel = os.path.dirname(jsonl_rel)
            manifest_rel = (
                f"{parent_rel}/attitude_pack_manifest.json"
                if parent_rel
                else "attitude_pack_manifest.json"
            )
        else:
            prefix = base_rel.rstrip("/")
            jsonl_rel = f"{prefix}/scene_reply_pairs.jsonl"
            manifest_rel = f"{prefix}/attitude_pack_manifest.json"

        att_sec: Dict[str, Any] = {
            "type": "attitude_scene_reply_pack",
            "format": attitude_pack.format_id,
            "pack_id": attitude_pack.pack_id,
            "book_title": attitude_pack.book_title,
            "language": attitude_pack.language,
            "file": jsonl_rel,
            "manifest_file": manifest_rel,
            "num_pairs": len(attitude_pack.pairs),
            "polarity_counts": attitude_pack.polarity_counts(),
            "evidence_form_counts": attitude_pack.evidence_form_counts(),
            "d_off_bank_ref": attitude_pack.d_off_bank_ref,
            "compiled": bool(attitude_pack.compiled if compiled is None else compiled),
            "enabled": bool(attitude_enabled),
        }
        if isinstance(attitude_meta, Mapping):
            for k, v in attitude_meta.items():
                if k not in att_sec:
                    att_sec[k] = v
        return att_sec

    if attitude_meta is not None:
        return dict(attitude_meta)

    return None


def build_cartridge_manifest_dict(
    composed: CartridgeRuntimeConfig,
    section_files: Optional[Dict[str, Dict[int, str]]] = None,
    *,
    bridge_files: Optional[Dict[str, str]] = None,
    gearbox_file: Optional[str] = None,
    concepts_file: Optional[str] = None,
    concept_atlas_weights_path: Optional[str] = None,
    attitude_file: Optional[str] = None,
    slot2_weights_path: Optional[str] = None,
    slot2_config_path: Optional[str] = None,
    slot3_weights_path: Optional[str] = None,
    slot3_config_path: Optional[str] = None,
    slot3_lead_anti_weights_path: Optional[str] = None,
    force_static_plasticity: bool = False,
    raw_section_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Build the canonical `manifest.json` dictionary from a `CartridgeRuntimeConfig`
    (with optional raw section metadata overrides used by Mother-Furnace soul assembly).
    Auto-upgrades `version` to `"2.6"` whenever `slot2_cognition_bank` or
    `slot3_attitude_bank` is present, while preserving explicit legacy versions (`"2.0"`–`"2.4"`).
    """
    files_map = section_files or {}
    overrides = raw_section_overrides or {}

    has_v2_7_slots = isinstance(composed.slot2_cognition_bank, BookActivatorSlot2Bank)
    has_v2_6_slots = (
        composed.slot2_cognition_bank is not None
        or composed.slot3_attitude_bank is not None
    )
    eff_version = str(composed.version or "2.0")
    if has_v2_7_slots and _version_tuple(eff_version) < (2, 7):
        eff_version = "2.7"
    elif has_v2_6_slots and _version_tuple(eff_version) < (2, 6):
        eff_version = CARTRIDGE_ATTITUDE_V2_6_SCHEMA_VERSION

    manifest: Dict[str, Any] = {
        "version": eff_version,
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
            mr = (
                sl.max_delta_ratio
                if sl.max_delta_ratio is not None
                else composed.max_delta_ratio_by_layer.get(l_idx)
            )
            if mr is not None:
                max_ratios[str(l_idx)] = float(mr)
        if max_ratios:
            meta["max_delta_ratio_by_layer"] = max_ratios
        return meta

    # 1. Style section
    if "style" in overrides:
        manifest["style"] = dict(overrides["style"])
    else:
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

    # 2. Cognition section (v2.6 multi-topic takes precedence when present)
    if "cognition" in overrides:
        manifest["cognition"] = dict(overrides["cognition"])
    elif composed.slot2_cognition_bank is not None:
        cohab_m = (
            str(composed.cohab_contract.get("cohab_mode"))
            if isinstance(composed.cohab_contract, dict) and composed.cohab_contract.get("cohab_mode")
            else None
        )
        manifest["cognition"] = build_slot2_cognition_manifest_section(
            composed.slot2_cognition_bank,
            weights_path=slot2_weights_path,
            config_path=slot2_config_path,
            enabled=bool(composed.slot2_cognition_enabled),
            default_coeff=float(composed.slot2_coeff),
            cohab_mode=cohab_m,
        )
    else:
        cog_items = _collect_section_slices(composed, _SLOT_ROLES["cognition"])
        if cog_items:
            manifest["cognition"] = _populate_sae_meta(cog_items, files_map.get("cognition", {}))

    # 3. Concept section
    if "concept" in overrides:
        manifest["concept"] = dict(overrides["concept"])
    else:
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
    if "logic" in overrides:
        manifest["logic"] = dict(overrides["logic"])
    else:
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
    if "bridges" in overrides:
        manifest["bridges"] = dict(overrides["bridges"])
    elif composed.bridges:
        manifest["bridges"] = build_bridge_manifest_section(
            composed.bridges,
            bridge_files=bridge_files,
            state_mode=composed.bridges_state_mode,
            enabled=bool(composed.bridges_enabled),
            default_coeff=float(composed.bridge_coeff),
            marginal_max_delta_ratio=float(composed.bridge_marginal_max_delta_ratio),
            combined_max_delta_ratio=float(composed.bridge_combined_max_delta_ratio),
            include_marginal_when_zero=False,
        )

    # 6. Optional Gearbox v2 section (omitted when gearbox is None for 100% backward compatibility)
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

    # 8. Optional Slot 4 Compound Concept Prism Pack or Concept Capsule Pack
    prev_concepts = (
        composed.manifest.get("concepts")
        if isinstance(composed.manifest, dict) and isinstance(composed.manifest.get("concepts"), dict)
        else {}
    )
    concepts_sec = build_concepts_manifest_section(
        faceted_concepts=composed.faceted_concepts,
        capsule_pack=composed.capsule_pack,
        concept_atlas=composed.concept_atlas,
        concepts_file=concepts_file,
        concept_atlas_weights_path=concept_atlas_weights_path,
        faceted_enabled=bool(composed.faceted_concepts_enabled),
        capsule_enabled=bool(composed.capsule_pack_enabled),
        concept_atlas_enabled=bool(composed.concept_atlas_enabled),
        concept_stage=composed.concept_stage,
        concept_top_k=composed.concept_top_k_override,
        concept_persona=composed.concept_persona,
        compiled=bool(composed.concept_atlas is not None or prev_concepts.get("compiled", False)),
    )
    if concepts_sec is not None:
        manifest["concepts"] = concepts_sec

    # 9. Optional Slot 3 Compiled ValueForest (v2.6) AND/OR Attitude Scene-Reply Pack / Metadata Stub
    if "attitude" in overrides:
        manifest["attitude"] = dict(overrides["attitude"])
    else:
        prev_attitude = (
            composed.manifest.get("attitude")
            if isinstance(composed.manifest, dict) and isinstance(composed.manifest.get("attitude"), dict)
            else {}
        )
        compiled_flag: Optional[bool] = None
        if composed.slot3_attitude_bank is not None:
            compiled_flag = True
        elif composed.attitude_pack is not None:
            compiled_flag = bool(
                composed.attitude_pack.compiled or prev_attitude.get("compiled", False)
            )
        attitude_sec = build_attitude_manifest_section(
            attitude_pack=composed.attitude_pack,
            attitude_meta=composed.attitude_meta,
            attitude_file=attitude_file,
            attitude_enabled=(
                bool(composed.slot3_attitude_enabled)
                if composed.slot3_attitude_bank is not None
                else bool(composed.attitude_pack_enabled)
            ),
            compiled=compiled_flag,
            slot3_attitude_bank=composed.slot3_attitude_bank,
            slot3_lead_anti_spec=composed.slot3_lead_anti_spec,
            weights_path=slot3_weights_path,
            config_path=slot3_config_path,
            lead_anti_weights_path=slot3_lead_anti_weights_path,
            default_coeff=float(composed.slot3_coeff),
        )
        if attitude_sec is not None:
            manifest["attitude"] = attitude_sec

    # 10. Optional Slot 2 × Slot 3 Decoupled Cohabitation Contract
    if composed.cohab_contract is not None:
        manifest["cohab_contract"] = copy.deepcopy(composed.cohab_contract)

    if composed.forbid_pre_user_soft_tokens or has_v2_6_slots:
        manifest["forbid_pre_user_soft_tokens"] = True

    return manifest


_build_manifest_dict = build_cartridge_manifest_dict


def write_cartridge_bundle_files(
    output_dir: str,
    cfg: CartridgeRuntimeConfig,
    *,
    force_static_plasticity: bool = True,
    faceted_concepts_rel_path: Optional[str] = None,
    bridge_caller_name: str = "cartridge bundle writer",
    raw_section_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    raw_tensor_sections: Optional[Dict[str, Tuple[Mapping[int, Mapping[str, np.ndarray]], Optional[Mapping[int, str]]]]] = None,
    bridge_manifest_kwargs: Optional[Dict[str, Any]] = None,
    verify_reload: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Canonical Cartridge bundle writer shared by `export_composed_cartridge` and
    `pipeline.miners.soul_assembler.assemble_v2_1_soul_cartridge`.

    Writes SAE slice `.safetensors`, Slot 2 multi-topic `cognition/slot2_cognition.safetensors`,
    Slot 3 compiled `attitude/value_forest.safetensors` (+ optional `value_forest_lead_anti.safetensors`),
    Slot 4 `concepts/*`, Slot 5 `bridges/*.safetensors`, Gearbox v2 `gearbox/*.safetensors`,
    and `manifest.json`, then verifies reloadability via `load_cartridge_bundle(output_dir)`.
    """
    os.makedirs(output_dir, exist_ok=True)
    used_filenames: Set[str] = set()
    section_files: Dict[str, Dict[int, str]] = {
        "style": {},
        "cognition": {},
        "concept": {},
        "logic": {},
    }
    saved_summary: Dict[str, Any] = {}

    if raw_tensor_sections is not None:
        for sec_name, (slices_map, role_lookup) in raw_tensor_sections.items():
            sec_summary: Dict[str, str] = {}
            r_map = role_lookup or {}
            default_r = sec_name
            for l_idx in sorted(slices_map.keys()):
                role_l = str(r_map.get(l_idx, default_r)).strip().lower()
                fname = f"{role_l}_L{int(l_idx)}_sae_slice.safetensors"
                save_sae_slice_safetensors(os.path.join(output_dir, fname), dict(slices_map[l_idx]))
                section_files.setdefault(sec_name, {})[int(l_idx)] = fname
                sec_summary[str(int(l_idx))] = fname
            if sec_summary:
                saved_summary[sec_name] = sec_summary
    else:
        role_to_section: Dict[str, str] = {}
        for sec_name, roles_set in _SLOT_ROLES.items():
            for r in roles_set:
                role_to_section[r] = sec_name

        for l_idx in sorted(cfg.layer_slices.keys()):
            for sl in cfg.layer_slices[l_idx]:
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

    # Save optional Slot 2 Zero-Summary BookActivator (v2.7) OR Zero-Synthetic Multi-Topic Cognition Bank (v2.6)
    slot2_weights_rel: Optional[str] = None
    slot2_config_rel: Optional[str] = None
    if cfg.slot2_cognition_bank is not None:
        cog_dir = os.path.join(output_dir, "cognition")
        os.makedirs(cog_dir, exist_ok=True)
        if isinstance(cfg.slot2_cognition_bank, BookActivatorSlot2Bank):
            slot2_weights_rel = "cognition/slot2_book_activator.safetensors"
            slot2_config_rel = "cognition/slot2_book_activator_config.json"
        else:
            slot2_weights_rel = "cognition/slot2_cognition.safetensors"
            slot2_config_rel = "cognition/slot2_cognition_config.json"
        cfg.slot2_cognition_bank.save_safetensors(os.path.join(output_dir, slot2_weights_rel))
        saved_summary["cognition"] = {
            "weights_path": slot2_weights_rel,
            "config_path": slot2_config_rel,
            "layers": list(cfg.slot2_cognition_bank.layers),
        }

    # Save optional scalar / v2.0 tensors if present
    if (
        raw_tensor_sections is None
        and cfg.style_type == "sae_soft_clamp"
        and not section_files["style"]
        and cfg.W_enc_slice is not None
    ):
        legacy_dict: Dict[str, np.ndarray] = {
            "W_enc_slice": np.ascontiguousarray(cfg.W_enc_slice, dtype=np.float32),
            "W_dec_slice": np.ascontiguousarray(cfg.W_dec_slice, dtype=np.float32),
            "b_enc_slice": np.ascontiguousarray(cfg.b_enc_slice, dtype=np.float32),
            "theta_slice": np.ascontiguousarray(cfg.theta_slice, dtype=np.float32),
            "target_levels": np.ascontiguousarray(cfg.target_levels, dtype=np.float32),
            "feature_indices": np.ascontiguousarray(
                cfg.feature_indices
                if cfg.feature_indices is not None
                else np.arange(cfg.W_enc_slice.shape[0], dtype=np.int32),
                dtype=np.int32,
            ),
        }
        save_sae_slice_safetensors(os.path.join(output_dir, "style_sae_slice.safetensors"), legacy_dict)

    if cfg.concept_mode == "lexical_match_only" and cfg.keyword_patches:
        kp_tensors = {
            str(k): np.ascontiguousarray(v, dtype=np.float32)
            for k, v in cfg.keyword_patches.items()
        }
        save_safetensors_numpy(kp_tensors, os.path.join(output_dir, "keyword_patch.safetensors"))

    if cfg.logic_prompt is not None:
        save_safetensors_numpy(
            {"logic_prompt": np.ascontiguousarray(cfg.logic_prompt, dtype=np.float32)},
            os.path.join(output_dir, "logic_prompt.safetensors"),
        )

    # Save optional Slot 5 bridges
    bridge_files: Dict[str, str] = {}
    if cfg.bridges:
        bridge_files = write_synaptic_bridge_files(
            output_dir,
            cfg.bridges,
            caller_name=bridge_caller_name,
        )
        saved_summary["bridges"] = dict(bridge_files)

    # Save optional Gearbox v2 asset
    gearbox_file_rel: Optional[str] = None
    if cfg.gearbox is not None:
        gearbox_dir = os.path.join(output_dir, "gearbox")
        os.makedirs(gearbox_dir, exist_ok=True)
        gearbox_file_rel = f"gearbox/{cfg.gearbox.gearbox_id}.safetensors"
        save_gearbox_v2_safetensors(os.path.join(output_dir, gearbox_file_rel), cfg.gearbox)

    # Save optional Slot 4 Concept Atlas v2, Faceted Concept Pack, and/or Concept Capsule Pack asset
    concepts_file_rel: Optional[str] = None
    concept_atlas_weights_rel: Optional[str] = None
    concepts_summary: Dict[str, Any] = {}
    if cfg.concept_atlas is not None:
        concepts_dir = os.path.join(output_dir, "concepts")
        os.makedirs(concepts_dir, exist_ok=True)
        concept_atlas_weights_rel = "concepts/concept_atlas_v2.safetensors"
        save_concept_atlas_v2_safetensors(
            os.path.join(output_dir, concept_atlas_weights_rel), cfg.concept_atlas
        )
        concepts_summary["weights_path"] = concept_atlas_weights_rel
        concepts_summary["config_path"] = "concepts/concept_atlas_v2_config.json"
        if cfg.capsule_pack is not None:
            save_capsule_pack(concepts_dir, cfg.capsule_pack)
            concepts_file_rel = "concepts"
            concepts_summary["file"] = "concepts/capsules.jsonl"
            concepts_summary["manifest_file"] = "concepts/capsule_pack_manifest.json"
        saved_summary["concepts"] = concepts_summary
    elif cfg.faceted_concepts is not None:
        concepts_dir = os.path.join(output_dir, "concepts")
        os.makedirs(concepts_dir, exist_ok=True)
        concepts_file_rel = (
            faceted_concepts_rel_path
            if faceted_concepts_rel_path
            else f"concepts/{cfg.faceted_concepts.pack_id}.safetensors"
        )
        save_faceted_concepts_safetensors(
            os.path.join(output_dir, concepts_file_rel), cfg.faceted_concepts
        )
        saved_summary["concepts"] = {"pack": concepts_file_rel}
    elif cfg.capsule_pack is not None:
        concepts_dir = os.path.join(output_dir, "concepts")
        save_capsule_pack(concepts_dir, cfg.capsule_pack)
        concepts_file_rel = "concepts"
        saved_summary["concepts"] = {
            "file": "concepts/capsules.jsonl",
            "manifest_file": "concepts/capsule_pack_manifest.json",
        }

    # Save optional Slot 3 Attitude Scene-Reply Pack AND/OR Compiled ValueForest + Token-0 LeadAnti
    attitude_file_rel: Optional[str] = None
    slot3_weights_rel: Optional[str] = None
    slot3_config_rel: Optional[str] = None
    slot3_lead_anti_rel: Optional[str] = None
    att_summary: Dict[str, Any] = {}

    if cfg.attitude_pack is not None:
        attitude_dir = os.path.join(output_dir, "attitude")
        save_attitude_pack(cfg.attitude_pack, attitude_dir)
        attitude_file_rel = "attitude"
        att_summary["file"] = "attitude/scene_reply_pairs.jsonl"
        att_summary["manifest_file"] = "attitude/attitude_pack_manifest.json"

    if cfg.slot3_attitude_bank is not None:
        attitude_dir = os.path.join(output_dir, "attitude")
        os.makedirs(attitude_dir, exist_ok=True)
        slot3_weights_rel = "attitude/value_forest.safetensors"
        slot3_config_rel = "attitude/value_forest_config.json"
        cfg.slot3_attitude_bank.save_safetensors(os.path.join(output_dir, slot3_weights_rel))
        att_summary["weights_path"] = slot3_weights_rel
        att_summary["config_path"] = slot3_config_rel
        eff_lead = (
            cfg.slot3_lead_anti_spec
            if cfg.slot3_lead_anti_spec is not None
            else cfg.slot3_attitude_bank.lead_anti_spec
        )
        if eff_lead is not None:
            slot3_lead_anti_rel = "attitude/value_forest_lead_anti.safetensors"
            eff_lead.save_safetensors(os.path.join(output_dir, slot3_lead_anti_rel))
            att_summary["lead_anti_weights_path"] = slot3_lead_anti_rel
            att_summary["lead_anti_config_path"] = "attitude/value_forest_lead_anti_config.json"

    if att_summary:
        saved_summary["attitude"] = att_summary

    eff_overrides = dict(raw_section_overrides or {})
    if cfg.bridges and bridge_manifest_kwargs is not None and "bridges" not in eff_overrides:
        eff_overrides["bridges"] = build_bridge_manifest_section(
            cfg.bridges,
            bridge_files=bridge_files,
            **bridge_manifest_kwargs,
        )

    manifest = build_cartridge_manifest_dict(
        cfg,
        section_files=section_files,
        bridge_files=bridge_files,
        gearbox_file=gearbox_file_rel,
        concepts_file=concepts_file_rel,
        concept_atlas_weights_path=concept_atlas_weights_rel,
        attitude_file=attitude_file_rel,
        slot2_weights_path=slot2_weights_rel,
        slot2_config_path=slot2_config_rel,
        slot3_weights_path=slot3_weights_rel,
        slot3_config_path=slot3_config_rel,
        slot3_lead_anti_weights_path=slot3_lead_anti_rel,
        force_static_plasticity=force_static_plasticity,
        raw_section_overrides=eff_overrides,
    )
    with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    if verify_reload:
        load_cartridge_bundle(output_dir)

    return manifest, saved_summary


def compose_cartridges(
    base_cartridge: Union[str, CartridgeRuntimeConfig],
    *,
    style_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    cognition_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    concept_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    logic_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    bridges_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    faceted_concepts_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    capsule_pack_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    concept_atlas_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    attitude_pack_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    attitude_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    attitude_cfg: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    extra_bridges: Optional[Sequence[Union[str, SynapticBridgeItem]]] = None,
    name: Optional[str] = None,
    max_delta_ratio_by_layer: Optional[Dict[int, float]] = None,
    cohab_mode: Optional[str] = None,
) -> CartridgeRuntimeConfig:
    """
    Compose a multi-slot Cartridge v2.1–v2.6 runtime configuration by selectively hot-swapping
    `style`, `cognition` (including Slot 2 multi-topic bank), `attitude` (Slot 3 compiled
    ValueForest + Token-0 LeadAnti + data pack), `concept`, `logic`, `bridges`, and/or `concepts`
    slots from donor cartridges onto `base_cartridge`.

    When both `slot2_cognition_bank` and `slot3_attitude_bank` are present:
      - If they share layers (`L20/L22`) or `cohab_mode="mode_a"`, automatically applies
        `apply_cohab_mode_to_banks(..., cohab_mode="mode_a")` (without double-scaling Slot 3
        if `cohab_res_scale` is already recorded in Slot 3 metadata).
      - If zero shared layers (Mode B `L15/18` hot-plug), preserves both banks untouched and
        emits a Mode B `cohab_contract`.
    """
    base_cfg = _resolve_cartridge_cfg(base_cartridge)
    composed = copy.deepcopy(base_cfg)
    forbid_pre_user = bool(composed.forbid_pre_user_soft_tokens)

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
        forbid_pre_user = forbid_pre_user or bool(donor.forbid_pre_user_soft_tokens)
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
                    donor_mr = (
                        sl.max_delta_ratio
                        if sl.max_delta_ratio is not None
                        else donor.max_delta_ratio_by_layer.get(l_idx)
                    )
                    new_sl.max_delta_ratio = float(donor_mr) if donor_mr is not None else None
                    composed.layer_slices.setdefault(l_idx, []).append(new_sl)
                    copied_layers.add(l_idx)

        if composed.clamp_mode == "legacy_v2_0_softplus" and copied_layers:
            if donor.clamp_mode in LEGAL_V2_1_CLAMP_MODES:
                composed.clamp_mode = donor.clamp_mode
            else:
                first_l = min(copied_layers)
                composed.clamp_mode = composed.layer_slices[first_l][0].clamp_mode

        # Copy slot-specific scalar & v2.0/v2.6 payload fields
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
        elif slot_name == "cognition":
            composed.slot2_cognition_bank = copy.deepcopy(donor.slot2_cognition_bank)
            composed.slot2_cognition_enabled = bool(donor.slot2_cognition_enabled)
            composed.slot2_coeff = float(donor.slot2_coeff)
        elif slot_name == "concept":
            composed.concept_mode = donor.concept_mode
            composed.concept_layers = (
                list(donor.concept_layers) if donor.concept_layers else sorted(copied_layers)
            )
            composed.concept_coeff = float(donor.concept_coeff)
            composed.keyword_patches = copy.deepcopy(donor.keyword_patches)
            if (
                faceted_concepts_from is None
                and capsule_pack_from is None
                and concept_atlas_from is None
            ):
                if donor.concept_atlas is not None:
                    composed.concept_atlas = copy.deepcopy(donor.concept_atlas)
                    composed.concept_atlas_enabled = bool(donor.concept_atlas_enabled)
                    composed.capsule_pack = copy.deepcopy(donor.capsule_pack)
                    composed.capsule_pack_enabled = bool(donor.capsule_pack_enabled)
                    composed.faceted_concepts = None
                    composed.concept_stage = donor.concept_stage
                    composed.concept_persona = donor.concept_persona
                    composed.concept_router_mode = donor.concept_router_mode
                    composed.concept_1hop_mode = donor.concept_1hop_mode
                    composed.concept_max_active = donor.concept_max_active
                    composed.concept_max_tokens = donor.concept_max_tokens
                elif donor.faceted_concepts is not None:
                    composed.faceted_concepts = copy.deepcopy(donor.faceted_concepts)
                    composed.faceted_concepts_enabled = bool(donor.faceted_concepts_enabled)
                    composed.capsule_pack = None
                    composed.concept_atlas = None
                    composed.concept_stage = donor.concept_stage
                    composed.concept_top_k_override = donor.concept_top_k_override
                elif donor.capsule_pack is not None:
                    composed.capsule_pack = copy.deepcopy(donor.capsule_pack)
                    composed.capsule_pack_enabled = bool(donor.capsule_pack_enabled)
                    composed.faceted_concepts = None
                    composed.concept_atlas = None
                    composed.concept_stage = donor.concept_stage
                    composed.concept_top_k_override = donor.concept_top_k_override
        elif slot_name == "logic":
            composed.logic_prompt = copy.deepcopy(donor.logic_prompt)
            composed.logic_coeff = float(donor.logic_coeff)

    if bridges_from is not None:
        donor_b = _resolve_cartridge_cfg(bridges_from)
        forbid_pre_user = forbid_pre_user or bool(donor_b.forbid_pre_user_soft_tokens)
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
        forbid_pre_user = forbid_pre_user or bool(donor_fc.forbid_pre_user_soft_tokens)
        _validate_donor_base_model(composed.base_model, donor_fc.base_model, "concepts")
        if not composed.base_model and donor_fc.base_model:
            composed.base_model = donor_fc.base_model
        composed.faceted_concepts = copy.deepcopy(donor_fc.faceted_concepts)
        composed.faceted_concepts_enabled = bool(donor_fc.faceted_concepts_enabled)
        composed.capsule_pack = None
        composed.concept_atlas = None
        composed.concept_stage = donor_fc.concept_stage
        composed.concept_top_k_override = donor_fc.concept_top_k_override

    if capsule_pack_from is not None:
        donor_cp = _resolve_cartridge_cfg(capsule_pack_from)
        forbid_pre_user = forbid_pre_user or bool(donor_cp.forbid_pre_user_soft_tokens)
        _validate_donor_base_model(composed.base_model, donor_cp.base_model, "concepts")
        if not composed.base_model and donor_cp.base_model:
            composed.base_model = donor_cp.base_model
        composed.capsule_pack = copy.deepcopy(donor_cp.capsule_pack)
        composed.capsule_pack_enabled = bool(donor_cp.capsule_pack_enabled)
        if concept_atlas_from is None and donor_cp.concept_atlas is not None:
            composed.concept_atlas = copy.deepcopy(donor_cp.concept_atlas)
            composed.concept_atlas_enabled = bool(donor_cp.concept_atlas_enabled)
        elif concept_atlas_from is None:
            composed.concept_atlas = None
        composed.faceted_concepts = None
        composed.concept_stage = donor_cp.concept_stage
        composed.concept_top_k_override = donor_cp.concept_top_k_override

    if concept_atlas_from is not None:
        donor_ca = _resolve_cartridge_cfg(concept_atlas_from)
        forbid_pre_user = forbid_pre_user or bool(donor_ca.forbid_pre_user_soft_tokens)
        _validate_donor_base_model(composed.base_model, donor_ca.base_model, "concepts")
        if not composed.base_model and donor_ca.base_model:
            composed.base_model = donor_ca.base_model
        composed.concept_atlas = copy.deepcopy(donor_ca.concept_atlas)
        composed.concept_atlas_enabled = bool(donor_ca.concept_atlas_enabled)
        if capsule_pack_from is None and donor_ca.capsule_pack is not None:
            composed.capsule_pack = copy.deepcopy(donor_ca.capsule_pack)
            composed.capsule_pack_enabled = bool(donor_ca.capsule_pack_enabled)
        composed.faceted_concepts = None
        composed.concept_stage = donor_ca.concept_stage
        composed.concept_persona = donor_ca.concept_persona
        composed.concept_router_mode = donor_ca.concept_router_mode
        composed.concept_1hop_mode = donor_ca.concept_1hop_mode
        composed.concept_max_active = donor_ca.concept_max_active
        composed.concept_max_tokens = donor_ca.concept_max_tokens

    eff_attitude_donor = attitude_cfg if attitude_cfg is not None else attitude_from
    if eff_attitude_donor is not None:
        donor_att = _resolve_cartridge_cfg(eff_attitude_donor)
        forbid_pre_user = forbid_pre_user or bool(donor_att.forbid_pre_user_soft_tokens)
        _validate_donor_base_model(composed.base_model, donor_att.base_model, "attitude")
        if not composed.base_model and donor_att.base_model:
            composed.base_model = donor_att.base_model
        composed.slot3_attitude_bank = copy.deepcopy(donor_att.slot3_attitude_bank)
        composed.slot3_lead_anti_spec = copy.deepcopy(donor_att.slot3_lead_anti_spec)
        if (
            composed.slot3_attitude_bank is not None
            and composed.slot3_lead_anti_spec is not None
            and composed.slot3_attitude_bank.lead_anti_spec is None
        ):
            composed.slot3_attitude_bank.lead_anti_spec = composed.slot3_lead_anti_spec
        composed.slot3_attitude_enabled = bool(donor_att.slot3_attitude_enabled)
        composed.slot3_coeff = float(donor_att.slot3_coeff)
        if attitude_pack_from is None:
            composed.attitude_pack = copy.deepcopy(donor_att.attitude_pack)
            composed.attitude_pack_enabled = bool(donor_att.attitude_pack_enabled)
            composed.attitude_meta = copy.deepcopy(donor_att.attitude_meta)

    if attitude_pack_from is not None:
        donor_ap = _resolve_cartridge_cfg(attitude_pack_from)
        forbid_pre_user = forbid_pre_user or bool(donor_ap.forbid_pre_user_soft_tokens)
        _validate_donor_base_model(composed.base_model, donor_ap.base_model, "attitude")
        if not composed.base_model and donor_ap.base_model:
            composed.base_model = donor_ap.base_model
        composed.attitude_pack = copy.deepcopy(donor_ap.attitude_pack)
        composed.attitude_pack_enabled = bool(donor_ap.attitude_pack_enabled)
        composed.attitude_meta = copy.deepcopy(donor_ap.attitude_meta)
        if eff_attitude_donor is None and donor_ap.slot3_attitude_bank is not None:
            composed.slot3_attitude_bank = copy.deepcopy(donor_ap.slot3_attitude_bank)
            composed.slot3_lead_anti_spec = copy.deepcopy(donor_ap.slot3_lead_anti_spec)
            composed.slot3_attitude_enabled = bool(donor_ap.slot3_attitude_enabled)
            composed.slot3_coeff = float(donor_ap.slot3_coeff)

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

    # Auto-reconcile Slot 2 × Slot 3 Decoupled Cohabitation (Mode A vs Mode B)
    if composed.slot2_cognition_bank is not None and composed.slot3_attitude_bank is not None:
        s2_layers = set(composed.slot2_cognition_bank.layers)
        s3_layers = set(composed.slot3_attitude_bank.probe_layers) | set(
            composed.slot3_attitude_bank.steer_layers
        )
        shared_layers = sorted(s2_layers & s3_layers)
        if cohab_mode is not None:
            eff_cohab_mode = str(cohab_mode).strip().lower()
            if eff_cohab_mode not in LEGAL_COHAB_MODES:
                raise ValueError(
                    f"Unsupported cohab_mode='{cohab_mode}'. Expected one of {LEGAL_COHAB_MODES}."
                )
        else:
            eff_cohab_mode = "mode_a" if shared_layers else "mode_b"

        if eff_cohab_mode == "mode_a":
            prev_scale_raw = composed.slot3_attitude_bank.metadata.get("cohab_res_scale")
            already_scaled = prev_scale_raw is not None
            prev_res_scale = float(prev_scale_raw) if already_scaled else 0.75
            eff_res_scale = 1.0 if already_scaled else 0.75
            s2_out, s3_out, contract = apply_cohab_mode_to_banks(
                composed.slot2_cognition_bank,
                composed.slot3_attitude_bank,
                cohab_mode="mode_a",
                slot3_res_scale=eff_res_scale,
            )
            composed.slot2_cognition_bank = s2_out
            composed.slot3_attitude_bank = s3_out
            if composed.slot3_attitude_bank.lead_anti_spec is not None:
                composed.slot3_lead_anti_spec = composed.slot3_attitude_bank.lead_anti_spec
            elif composed.slot3_lead_anti_spec is not None:
                composed.slot3_attitude_bank.lead_anti_spec = composed.slot3_lead_anti_spec
            if already_scaled:
                composed.slot3_attitude_bank.metadata["cohab_res_scale"] = prev_res_scale
                contract["slot3_res_scale"] = prev_res_scale
            composed.cohab_contract = contract
        else:
            s2_out, s3_out, contract = apply_cohab_mode_to_banks(
                composed.slot2_cognition_bank,
                composed.slot3_attitude_bank,
                cohab_mode="mode_b",
            )
            composed.slot2_cognition_bank = s2_out
            composed.slot3_attitude_bank = s3_out
            composed.cohab_contract = contract
        forbid_pre_user = True
    elif composed.slot2_cognition_bank is not None or composed.slot3_attitude_bank is not None:
        forbid_pre_user = True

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

    if isinstance(composed.slot2_cognition_bank, BookActivatorSlot2Bank):
        if _version_tuple(composed.version) < (2, 7):
            composed.version = "2.7"
    elif composed.slot2_cognition_bank is not None or composed.slot3_attitude_bank is not None:
        if _version_tuple(composed.version) < (2, 6):
            composed.version = CARTRIDGE_ATTITUDE_V2_6_SCHEMA_VERSION

    composed.forbid_pre_user_soft_tokens = bool(forbid_pre_user)
    composed.__post_init__()
    composed.manifest = build_cartridge_manifest_dict(composed, force_static_plasticity=False)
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
    capsule_pack_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    concept_atlas_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    attitude_pack_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    attitude_from: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    attitude_cfg: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    extra_bridges: Optional[Sequence[Union[str, SynapticBridgeItem]]] = None,
    name: Optional[str] = None,
    max_delta_ratio_by_layer: Optional[Dict[int, float]] = None,
    cohab_mode: Optional[str] = None,
) -> str:
    """
    Compose and serialize a self-contained v2.1–v2.6 Cartridge bundle to `output_dir`,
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
        capsule_pack_from=capsule_pack_from,
        concept_atlas_from=concept_atlas_from,
        attitude_pack_from=attitude_pack_from,
        attitude_from=attitude_from,
        attitude_cfg=attitude_cfg,
        extra_bridges=extra_bridges,
        name=name,
        max_delta_ratio_by_layer=max_delta_ratio_by_layer,
        cohab_mode=cohab_mode,
    )
    write_cartridge_bundle_files(
        output_dir,
        composed,
        force_static_plasticity=True,
        verify_reload=True,
    )
    return output_dir


__all__ = [
    "ATTITUDE_PACK_FORMAT_ID",
    "CARTRIDGE_ATTITUDE_V2_6_SCHEMA_VERSION",
    "CARTRIDGE_BOOK_ACTIVATOR_FORMAT_ID",
    "CARTRIDGE_MULTILAYER_VALUE_TREE_FORMAT_ID",
    "CARTRIDGE_SLOT2_COGNITION_FORMAT_ID",
    "CONCEPT_ATLAS_V2_FORMAT_ID",
    "CONCEPT_CAPSULE_PACK_FORMAT_ID",
    "FACETED_CONCEPTS_FORMAT_ID",
    "LEGAL_DYNAMIC_ORTHO_MODES",
    "LEGAL_ORTHO_STRATEGIES",
    "LEGAL_SOURCE_PACKS",
    "UPSTREAM_BOOK_ACTIVATOR_FORMAT_ID",
    "VALID_FACET_TYPES",
    "AtomicCapsuleSpec",
    "AttitudeSceneReplyPack",
    "BookActivatorSlot2Bank",
    "CartridgeRuntimeConfig",
    "ConceptAtlasV2Config",
    "ConceptCapsulePack",
    "ConceptEntityCore",
    "ConceptFacetItem",
    "FacetedConceptConfig",
    "LeadAntiCapitulationSpec",
    "MultiLayerValueTreeBank",
    "SceneReplyPair",
    "Slot2CognitionBank",
    "_SLOT_ROLES",
    "_build_manifest_dict",
    "_collect_section_slices",
    "_default_model_cache_roots",
    "_layer_slice_to_tensors",
    "_load_sae_slice_section",
    "_load_safetensors_dict",
    "_normalize_layer_list",
    "_normalize_mixer_model_stem",
    "_pick_snapshot_dir",
    "_resolve_cartridge_cfg",
    "_validate_donor_base_model",
    "build_attitude_manifest_section",
    "build_bridge_item_manifest_entry",
    "build_bridge_manifest_section",
    "build_cartridge_manifest_dict",
    "build_concepts_manifest_section",
    "build_slot2_cognition_manifest_section",
    "compose_cartridges",
    "default_hf_cache_roots",
    "export_composed_cartridge",
    "get_special_token_ids",
    "load_attitude_pack",
    "load_capsule_pack",
    "load_cartridge_bundle",
    "load_concept_atlas_v2_safetensors",
    "load_faceted_concepts_safetensors",
    "load_sae_slice_safetensors",
    "match_lexical_concept_vector",
    "normalize_model_stem",
    "parse_layers",
    "pick_hf_snapshot_dir",
    "resolve_model_path",
    "save_attitude_pack",
    "save_capsule_pack",
    "save_concept_atlas_v2_safetensors",
    "save_faceted_concepts_safetensors",
    "save_sae_slice_safetensors",
    "validate_cohab_contract",
    "validate_v2_1_precision",
    "write_cartridge_bundle_files",
    "write_synaptic_bridge_files",
]
