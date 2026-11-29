"""
Symmetric Dual-Backend Public API (`pipeline/backends`).

Exports lazy backend resolution (`resolve_backend_name`, `create_backend`), model structural
helpers (`get_transformer_layers`, `get_embed_tokens`, `set_embed_tokens`), universal
Cartridge v1/v2.0/v2.1 runtime loaders (`CartridgeRuntimeConfig`, `LayerSaeSlice`,
`load_cartridge_bundle`), and False Free Will v2 plasticity controllers
(`DynamicThresholdPlasticityController`, `LegacyWaterLevelController`).
"""

from typing import TYPE_CHECKING, Any

from pipeline.backends.base import (
    CartridgeBackend,
    CartridgeRuntimeConfig,
    DynamicThresholdPlasticityController,
    LayerActivationItem,
    LayerSaeSlice,
    LegacyWaterLevelController,
    compose_cartridges,
    create_backend,
    export_composed_cartridge,
    get_embed_tokens,
    get_special_token_ids,
    get_transformer_layers,
    load_cartridge_bundle,
    match_lexical_concept_vector,
    parse_layers,
    resolve_backend_name,
    resolve_model_path,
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
    "CartridgeBackend",
    "CartridgeRuntimeConfig",
    "DynamicThresholdPlasticityController",
    "LayerActivationItem",
    "LayerSaeSlice",
    "LegacyWaterLevelController",
    "MLXBackend",
    "TorchBackend",
    "compose_cartridges",
    "create_backend",
    "export_composed_cartridge",
    "get_embed_tokens",
    "get_special_token_ids",
    "get_transformer_layers",
    "load_cartridge_bundle",
    "match_lexical_concept_vector",
    "parse_layers",
    "resolve_backend_name",
    "resolve_model_path",
    "set_embed_tokens",
]
