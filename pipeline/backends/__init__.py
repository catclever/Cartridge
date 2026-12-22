"""
Symmetric Dual-Backend Public API (`pipeline/backends`).

Exports lazy backend resolution (`resolve_backend_name`, `create_backend`), model structural
helpers (`get_transformer_layers`, `get_embed_tokens`, `set_embed_tokens`), universal
Cartridge v2.0/v2.1/v2.2/v2.3/v2.4 runtime loaders (`CartridgeRuntimeConfig`, `LayerSaeSlice`,
`SynapticBridgeItem`, `GearboxDialSlice`, `GearboxRuntimeConfig`, `FacetedConceptConfig`,
`ConceptCapsulePack`, `load_cartridge_bundle`), and False Free Will v2 plasticity controllers
(`DynamicThresholdPlasticityController`, `LegacyWaterLevelController`).

Concrete runtime abstractions live under `pipeline.runtime.*`.
"""

from typing import TYPE_CHECKING, Any

from pipeline.libs.hf_resolver import resolve_model_path, validate_v2_1_precision
from pipeline.libs.text_utils import match_entity_aliases
from pipeline.miners.capsules.schema import (
    CONCEPT_CAPSULE_PACK_FORMAT_ID,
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
from pipeline.runtime.backend_abc import (
    CartridgeBackend,
    create_backend,
    get_embed_tokens,
    get_transformer_layers,
    resolve_backend_name,
    set_embed_tokens,
)
from pipeline.runtime.bundle_io import (
    CartridgeRuntimeConfig,
    compose_cartridges,
    export_composed_cartridge,
    load_cartridge_bundle,
    match_lexical_concept_vector,
    parse_layers,
)
from pipeline.runtime.chat_window import (
    detect_turn_language,
    extract_latest_user_probe_ids,
    extract_latest_user_text,
    find_assistant_header_index,
    get_special_token_ids,
    has_chat_turn_marker,
    locate_latest_user_window,
    resolve_chat_role_token_ids,
)
from pipeline.runtime.concept_atlas_v2 import (
    CONCEPT_ATLAS_V2_FORMAT_ID,
    ConceptAtlasV2Config,
    ConceptAtlasV2Router,
    default_concept_atlas_telemetry,
    export_concept_atlas_v2_manifest_section,
    load_concept_atlas_v2_safetensors,
    merge_concept_atlas_v2_configs,
    save_concept_atlas_v2_safetensors,
)
from pipeline.runtime.faceted_probe import (
    default_faceted_concept_telemetry,
    finalize_faceted_concept_route,
    prepare_faceted_concept_probe_context,
)
from pipeline.runtime.gearbox import (
    CANONICAL_CLUTCH_OBJECTIVE,
    CANONICAL_GEARBOX_CLUTCH_NAME,
    DELTA_CLUTCH_OBJECTIVE,
    DIALOGUE_1P_CLUTCH_OBJECTIVE,
    DIRECT_2P_CLUTCH_OBJECTIVE,
    EMBODIED_CLUTCH_OBJECTIVE,
    GEARBOX_CLUTCH_FORMAT_ID,
    GEARBOX_FORMAT_IDS,
    GEARBOX_PERSON_PRESETS,
    GEARBOX_STAGE1_FORMAT_ID,
    LEGAL_CLUTCH_OBJECTIVES,
    NARRATOR_3P_CLUTCH_OBJECTIVE,
    SUPPORTED_GEARBOX_LANGS,
    GearboxDialSlice,
    GearboxFadeSchedule,
    GearboxGearEntry,
    GearboxRuntimeConfig,
    GearboxTrackConfig,
    ProbeEarlyStop,
    TurnProbeIsolationSpec,
    build_turn_probe_isolation_for_routes,
    compute_latest_user_probe_isolation,
    default_gearbox_telemetry,
    load_gearbox_v2_safetensors,
    save_gearbox_v2_safetensors,
)
from pipeline.runtime.plasticity import (
    DynamicThresholdPlasticityController,
    LegacyWaterLevelController,
)
from pipeline.runtime.slices import (
    LEGAL_BRIDGE_STATE_MODES,
    LayerActivationItem,
    LayerSaeSlice,
    SynapticBridgeItem,
    load_synaptic_bridge_safetensors,
    save_synaptic_bridge_safetensors,
)

if TYPE_CHECKING:
    from pipeline.backends.mlx_backend import MLXBackend
    from pipeline.backends.torch_backend import TorchBackend


def __getattr__(name: str) -> Any:
    if name == "MLXBackend":
        from pipeline.backends.mlx_backend import MLXBackend

        return MLXBackend
    if name == "TorchBackend":
        from pipeline.backends.torch_backend import TorchBackend

        return TorchBackend
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


__all__ = [
    "AtomicCapsuleSpec",
    "CANONICAL_CLUTCH_OBJECTIVE",
    "CANONICAL_GEARBOX_CLUTCH_NAME",
    "CONCEPT_ATLAS_V2_FORMAT_ID",
    "CONCEPT_CAPSULE_PACK_FORMAT_ID",
    "CartridgeBackend",
    "CartridgeRuntimeConfig",
    "ConceptAtlasV2Config",
    "ConceptAtlasV2Router",
    "ConceptCapsulePack",
    "ConceptEntityCore",
    "ConceptFacetItem",
    "DELTA_CLUTCH_OBJECTIVE",
    "DIALOGUE_1P_CLUTCH_OBJECTIVE",
    "DIRECT_2P_CLUTCH_OBJECTIVE",
    "DynamicThresholdPlasticityController",
    "EMBODIED_CLUTCH_OBJECTIVE",
    "FACETED_CONCEPTS_FORMAT_ID",
    "FacetedConceptConfig",
    "GEARBOX_CLUTCH_FORMAT_ID",
    "GEARBOX_FORMAT_IDS",
    "GEARBOX_PERSON_PRESETS",
    "GEARBOX_STAGE1_FORMAT_ID",
    "GearboxDialSlice",
    "GearboxFadeSchedule",
    "GearboxGearEntry",
    "GearboxRuntimeConfig",
    "GearboxTrackConfig",
    "LEGAL_BRIDGE_STATE_MODES",
    "LEGAL_CLUTCH_OBJECTIVES",
    "LayerActivationItem",
    "LayerSaeSlice",
    "LegacyWaterLevelController",
    "MLXBackend",
    "NARRATOR_3P_CLUTCH_OBJECTIVE",
    "ProbeEarlyStop",
    "SUPPORTED_GEARBOX_LANGS",
    "SynapticBridgeItem",
    "TorchBackend",
    "TurnProbeIsolationSpec",
    "VALID_FACET_TYPES",
    "build_turn_probe_isolation_for_routes",
    "compose_cartridges",
    "compute_latest_user_probe_isolation",
    "create_backend",
    "default_concept_atlas_telemetry",
    "default_faceted_concept_telemetry",
    "default_gearbox_telemetry",
    "detect_turn_language",
    "export_composed_cartridge",
    "export_concept_atlas_v2_manifest_section",
    "extract_latest_user_probe_ids",
    "extract_latest_user_text",
    "finalize_faceted_concept_route",
    "find_assistant_header_index",
    "get_embed_tokens",
    "get_special_token_ids",
    "get_transformer_layers",
    "has_chat_turn_marker",
    "load_capsule_pack",
    "load_cartridge_bundle",
    "load_concept_atlas_v2_safetensors",
    "load_faceted_concepts_safetensors",
    "load_gearbox_v2_safetensors",
    "load_synaptic_bridge_safetensors",
    "locate_latest_user_window",
    "match_entity_aliases",
    "match_lexical_concept_vector",
    "merge_concept_atlas_v2_configs",
    "parse_layers",
    "prepare_faceted_concept_probe_context",
    "resolve_backend_name",
    "resolve_chat_role_token_ids",
    "resolve_model_path",
    "save_capsule_pack",
    "save_concept_atlas_v2_safetensors",
    "save_faceted_concepts_safetensors",
    "save_gearbox_v2_safetensors",
    "save_synaptic_bridge_safetensors",
    "set_embed_tokens",
    "validate_v2_1_precision",
]
