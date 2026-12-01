"""
Symmetric Dual-Backend Public API (`pipeline/backends`).

Exports lazy backend resolution (`resolve_backend_name`, `create_backend`), model structural
helpers (`get_transformer_layers`, `get_embed_tokens`, `set_embed_tokens`), universal
Cartridge v2.0/v2.1/v2.2 runtime loaders (`CartridgeRuntimeConfig`, `LayerSaeSlice`,
`SynapticBridgeItem`, `load_cartridge_bundle`, `load_synaptic_bridge_safetensors`,
`save_synaptic_bridge_safetensors`), and False Free Will v2 plasticity controllers
(`DynamicThresholdPlasticityController`, `LegacyWaterLevelController`).
"""

from typing import TYPE_CHECKING, Any

from pipeline.backends.base import (
    ALIDADE_FORMAT_ID,
    CANONICAL_GEARBOX_CLUTCH_NAME,
    FACETED_CONCEPTS_FORMAT_ID,
    GEARBOX_CLUTCH_FORMAT_ID,
    GEARBOX_FORMAT_IDS,
    GEARBOX_STAGE1_FORMAT_ID,
    LEGAL_BRIDGE_STATE_MODES,
    SUPPORTED_GEARBOX_LANGS,
    VALID_FACET_TYPES,
    AlidadeConsoleSlice,
    AlidadeDialSlice,
    AlidadeRuntimeConfig,
    CartridgeBackend,
    CartridgeRuntimeConfig,
    ConceptEntityCore,
    ConceptFacetItem,
    DynamicThresholdPlasticityController,
    FacetedConceptConfig,
    GearboxFadeSchedule,
    GearboxGearEntry,
    GearboxRuntimeConfig,
    GearboxTrackConfig,
    LayerActivationItem,
    LayerSaeSlice,
    LegacyWaterLevelController,
    SynapticBridgeItem,
    compose_cartridges,
    compute_alidade_console_delta_np,
    compute_alidade_opening_weight,
    compute_alidade_prefix_layout,
    create_backend,
    default_alidade_telemetry,
    default_faceted_concept_telemetry,
    default_gearbox_telemetry,
    detect_turn_language,
    export_composed_cartridge,
    extract_latest_user_probe_ids,
    extract_latest_user_text,
    finalize_faceted_concept_route,
    find_assistant_header_index,
    get_embed_tokens,
    get_special_token_ids,
    get_transformer_layers,
    has_chat_turn_marker,
    load_alidade_furnace_safetensors,
    load_cartridge_bundle,
    load_faceted_concepts_safetensors,
    load_gearbox_v2_safetensors,
    load_synaptic_bridge_safetensors,
    locate_latest_user_window,
    match_entity_aliases,
    match_lexical_concept_vector,
    parse_layers,
    prepare_faceted_concept_probe_context,
    resolve_backend_name,
    resolve_chat_role_token_ids,
    resolve_model_path,
    save_alidade_furnace_safetensors,
    save_faceted_concepts_safetensors,
    save_gearbox_v2_safetensors,
    save_synaptic_bridge_safetensors,
    set_embed_tokens,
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
    "ALIDADE_FORMAT_ID",
    "AlidadeConsoleSlice",
    "AlidadeDialSlice",
    "AlidadeRuntimeConfig",
    "CANONICAL_GEARBOX_CLUTCH_NAME",
    "CartridgeBackend",
    "CartridgeRuntimeConfig",
    "ConceptEntityCore",
    "ConceptFacetItem",
    "DynamicThresholdPlasticityController",
    "FACETED_CONCEPTS_FORMAT_ID",
    "FacetedConceptConfig",
    "GEARBOX_CLUTCH_FORMAT_ID",
    "GEARBOX_FORMAT_IDS",
    "GEARBOX_STAGE1_FORMAT_ID",
    "GearboxFadeSchedule",
    "GearboxGearEntry",
    "GearboxRuntimeConfig",
    "GearboxTrackConfig",
    "LEGAL_BRIDGE_STATE_MODES",
    "LayerActivationItem",
    "LayerSaeSlice",
    "LegacyWaterLevelController",
    "MLXBackend",
    "SUPPORTED_GEARBOX_LANGS",
    "SynapticBridgeItem",
    "TorchBackend",
    "VALID_FACET_TYPES",
    "compose_cartridges",
    "compute_alidade_console_delta_np",
    "compute_alidade_opening_weight",
    "compute_alidade_prefix_layout",
    "create_backend",
    "default_alidade_telemetry",
    "default_faceted_concept_telemetry",
    "default_gearbox_telemetry",
    "detect_turn_language",
    "export_composed_cartridge",
    "extract_latest_user_probe_ids",
    "extract_latest_user_text",
    "finalize_faceted_concept_route",
    "find_assistant_header_index",
    "get_embed_tokens",
    "get_special_token_ids",
    "get_transformer_layers",
    "has_chat_turn_marker",
    "load_alidade_furnace_safetensors",
    "load_cartridge_bundle",
    "load_faceted_concepts_safetensors",
    "load_gearbox_v2_safetensors",
    "load_synaptic_bridge_safetensors",
    "locate_latest_user_window",
    "match_entity_aliases",
    "match_lexical_concept_vector",
    "parse_layers",
    "prepare_faceted_concept_probe_context",
    "resolve_backend_name",
    "resolve_chat_role_token_ids",
    "resolve_model_path",
    "save_alidade_furnace_safetensors",
    "save_faceted_concepts_safetensors",
    "save_gearbox_v2_safetensors",
    "save_synaptic_bridge_safetensors",
    "set_embed_tokens",
]
