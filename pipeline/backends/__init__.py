"""
Symmetric Dual-Backend Public API (`pipeline/backends`).

Exports lazy backend resolution (`resolve_backend_name`, `create_backend`), model structural
helpers (`get_transformer_layers`, `get_embed_tokens`, `set_embed_tokens`), universal
Cartridge v1/v2.0/v2.1/v2.2 runtime loaders (`CartridgeRuntimeConfig`, `LayerSaeSlice`,
`SynapticBridgeItem`, `load_cartridge_bundle`, `load_synaptic_bridge_safetensors`,
`save_synaptic_bridge_safetensors`), and False Free Will v2 plasticity controllers
(`DynamicThresholdPlasticityController`, `LegacyWaterLevelController`).
"""

from typing import TYPE_CHECKING, Any

from pipeline.backends.base import (
    ALIDADE_FORMAT_ID,
    LEGAL_BRIDGE_STATE_MODES,
    AlidadeConsoleSlice,
    AlidadeDialSlice,
    AlidadeRuntimeConfig,
    CartridgeBackend,
    CartridgeRuntimeConfig,
    DynamicThresholdPlasticityController,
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
    export_composed_cartridge,
    extract_latest_user_probe_ids,
    get_embed_tokens,
    get_special_token_ids,
    get_transformer_layers,
    has_chat_turn_marker,
    load_alidade_furnace_safetensors,
    load_cartridge_bundle,
    load_synaptic_bridge_safetensors,
    locate_latest_user_window,
    match_lexical_concept_vector,
    parse_layers,
    resolve_backend_name,
    resolve_chat_role_token_ids,
    resolve_model_path,
    save_alidade_furnace_safetensors,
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
    "CartridgeBackend",
    "CartridgeRuntimeConfig",
    "DynamicThresholdPlasticityController",
    "LEGAL_BRIDGE_STATE_MODES",
    "LayerActivationItem",
    "LayerSaeSlice",
    "LegacyWaterLevelController",
    "MLXBackend",
    "SynapticBridgeItem",
    "TorchBackend",
    "compose_cartridges",
    "compute_alidade_console_delta_np",
    "compute_alidade_opening_weight",
    "compute_alidade_prefix_layout",
    "create_backend",
    "default_alidade_telemetry",
    "export_composed_cartridge",
    "extract_latest_user_probe_ids",
    "get_embed_tokens",
    "get_special_token_ids",
    "get_transformer_layers",
    "has_chat_turn_marker",
    "load_alidade_furnace_safetensors",
    "load_cartridge_bundle",
    "load_synaptic_bridge_safetensors",
    "locate_latest_user_window",
    "match_lexical_concept_vector",
    "parse_layers",
    "resolve_backend_name",
    "resolve_chat_role_token_ids",
    "resolve_model_path",
    "save_alidade_furnace_safetensors",
    "save_synaptic_bridge_safetensors",
    "set_embed_tokens",
]
