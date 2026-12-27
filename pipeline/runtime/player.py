"""
Cartridge Runtime Player & Chassis Engine (`pipeline.runtime.player`).

Provides `CartridgePlayer`, `CHAT_TEMPLATES`, `Colors`, chassis Gearbox v2 auto-resolution,
and model/precision guards without coupling library callers (`pipeline/forge.py`,
`pipeline/evaluate.py`, `compare.py`) to root CLI `play.py`.
"""

import copy
from dataclasses import replace
import inspect
import json
import os
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from pipeline.libs.config_loader import load_pipeline_config
from pipeline.libs.hf_resolver import (
    extract_model_identifier as _extract_model_identifier,
    find_cached_model_path,
    normalize_model_stem as _normalize_base_model_stem,
    resolve_model_path,
    validate_v2_1_precision,
)
from pipeline.miners.faceted_concepts import FacetedConceptConfig, load_faceted_concepts_safetensors
from pipeline.runtime.backend_abc import CartridgeBackend, create_backend, get_transformer_layers
from pipeline.runtime.bundle_io import (
    CartridgeRuntimeConfig,
    compose_cartridges,
    load_cartridge_bundle,
    parse_layers,
)
from pipeline.runtime.chat_window import format_messages_for_tokenizer
from pipeline.runtime.cohab_decoupling import LEGAL_COHAB_MODES
from pipeline.runtime.concept_atlas_v2 import (
    CONCEPT_ATLAS_V2_FORMAT_ID,
    LEGAL_CONCEPT_V2_ONE_HOP_MODES,
    LEGAL_CONCEPT_V2_ROUTER_MODES,
    ConceptAtlasV2Config,
    default_concept_atlas_telemetry,
    load_concept_atlas_v2_safetensors,
    merge_concept_atlas_v2_configs,
)
from pipeline.runtime.early_voice import (
    DEFAULT_ANTI_WARMTH_GAMMA,
    AntiWarmthShellBank,
    EarlyVoiceProjectorBank,
    default_anti_warmth_telemetry,
    default_early_voice_telemetry,
)
from pipeline.runtime.gearbox import (
    GEARBOX_PERSON_PRESETS,
    SUPPORTED_GEARBOX_LANGS,
    GearboxFadeSchedule,
    GearboxRuntimeConfig,
    TurnProbeIsolationSpec,
    load_gearbox_v2_safetensors,
)
from pipeline.runtime.plasticity import DynamicThresholdPlasticityController
from pipeline.runtime.slices import (
    LEGAL_BRIDGE_STATE_MODES,
    LEGAL_V2_1_CLAMP_MODES,
    SAE_SECTION_TYPES,
    LayerSaeSlice,
    SynapticBridgeItem,
    load_synaptic_bridge_safetensors,
)


class Colors:
    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    WARNING = "\033[93m"
    FAIL = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"


CHAT_TEMPLATES: Dict[str, str] = {
    "chatml": (
        "{% for message in messages %}"
        "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n'}}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
    ),
    "llama3": (
        "{% set loop_messages = messages %}"
        "{% for message in loop_messages %}"
        "{% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n'"
        " + message['content'] | trim + '<|eot_id|>' %}"
        "{% if loop.index0 == 0 %}{% set content = (bos_token or '') + content %}{% endif %}"
        "{{ content }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}{% endif %}"
    ),
    "llama2": (
        "{% for message in messages %}"
        "{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}"
        "{% elif message['role'] == 'assistant' %}{{ message['content'] + ' </s><s>' }}"
        "{% else %}{{ '<<SYS>>\\n' + message['content'] + '\\n<</SYS>>\\n\\n' }}"
        "{% endif %}"
        "{% endfor %}"
    ),
    "default": (
        "{% for message in messages %}"
        "{{ message['role'].title() + ': ' + message['content'] + '\\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ 'Assistant: ' }}{% endif %}"
    ),
}

def _resolve_pipeline_config_path(
    config_path: str = "pipeline/config.yaml",
) -> Tuple[str, str]:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    resolved_cfg_path = config_path
    if not os.path.isfile(resolved_cfg_path) and config_path == "pipeline/config.yaml":
        candidate = os.path.join(repo_root, "pipeline", "config.yaml")
        if os.path.isfile(candidate):
            resolved_cfg_path = candidate
    return repo_root, resolved_cfg_path


def _match_model_stem_in_mapping(
    model_hint: str,
    mapping: Mapping[str, Any],
) -> Optional[Tuple[str, Any]]:
    if not model_hint or not isinstance(mapping, Mapping) or not mapping:
        return None

    hint_stem = _normalize_base_model_stem(_extract_model_identifier(model_hint))
    if not hint_stem:
        hint_stem = _normalize_base_model_stem(model_hint)
    if not hint_stem:
        return None

    for raw_key, raw_val in mapping.items():
        if raw_val is None:
            continue
        key_stem = _normalize_base_model_stem(str(raw_key))
        if key_stem and (
            key_stem == hint_stem
            or key_stem in hint_stem
            or hint_stem in key_stem
        ):
            return str(raw_key), raw_val
    return None


def _resolve_chassis_asset_path(raw_rel: str, repo_root: str, config_path: str) -> str:
    cleaned = str(raw_rel).strip()
    if os.path.isabs(cleaned):
        return cleaned
    repo_cand = os.path.join(repo_root, cleaned)
    if os.path.isfile(repo_cand):
        return repo_cand
    cfg_dir = os.path.dirname(os.path.abspath(config_path))
    cfg_cand = os.path.join(cfg_dir, cleaned)
    if os.path.isfile(cfg_cand):
        return cfg_cand
    return repo_cand


def _infer_default_model_hint_from_config(config_path: str = "pipeline/config.yaml") -> str:
    if not config_path:
        return ""
    _repo_root, resolved_cfg_path = _resolve_pipeline_config_path(config_path)
    if not os.path.isfile(resolved_cfg_path):
        return ""
    try:
        cfg = load_pipeline_config(resolved_cfg_path)
    except Exception:
        return ""
    if not isinstance(cfg, Mapping):
        return ""
    forge_cfg = cfg.get("forge")
    if isinstance(forge_cfg, Mapping):
        default_model = str(forge_cfg.get("default_model") or "").strip()
        if default_model:
            return default_model
    chassis_cfg = cfg.get("chassis")
    if isinstance(chassis_cfg, Mapping):
        presets_by_model = chassis_cfg.get("gearbox_presets_by_model")
        if isinstance(presets_by_model, Mapping) and len(presets_by_model) == 1:
            sole_key = next(iter(presets_by_model.keys()))
            return str(sole_key).strip()
    return ""


def _resolve_chassis_default_gearbox_path(
    model_hint: str,
    config_path: str = "pipeline/config.yaml",
) -> Optional[str]:
    """
    Resolve default chassis Gearbox v2 path for `model_hint` from `chassis.default_gearbox_by_model`
    in `config_path`. Returns an existing file path or `None`.
    """
    if not model_hint or not config_path:
        return None

    repo_root, resolved_cfg_path = _resolve_pipeline_config_path(config_path)
    if not os.path.isfile(resolved_cfg_path):
        return None

    try:
        cfg = load_pipeline_config(resolved_cfg_path)
    except Exception:
        return None

    chassis_cfg = cfg.get("chassis") if isinstance(cfg, dict) else None
    if not isinstance(chassis_cfg, dict):
        return None
    gb_map = chassis_cfg.get("default_gearbox_by_model")
    if not isinstance(gb_map, dict) or not gb_map:
        return None

    matched = _match_model_stem_in_mapping(model_hint, gb_map)
    if matched is None or not matched[1]:
        return None

    resolved_gb = _resolve_chassis_asset_path(str(matched[1]), repo_root, resolved_cfg_path)
    if os.path.isfile(resolved_gb):
        return resolved_gb
    return None


def _resolve_chassis_gearbox_preset_path(
    model_hint: str,
    preset_name: str,
    config_path: str = "pipeline/config.yaml",
) -> str:
    """
    Resolve a named Gearbox v2 person preset (`0p_format`, `1p_embodied`, `3p_narrator`,
    `2p_direct`) for `model_hint` from `chassis.gearbox_presets_by_model` in `config_path`.
    Raises clear `ValueError` or `FileNotFoundError` on missing config, model, preset, or file.
    """
    preset_norm = str(preset_name or "").strip().lower()
    if not preset_norm:
        raise ValueError(
            f"Gearbox preset name must be non-empty; available presets: {list(GEARBOX_PERSON_PRESETS)}."
        )
    if not model_hint or not str(model_hint).strip():
        raise ValueError("model_hint must be non-empty to resolve Gearbox preset.")
    if not config_path:
        raise FileNotFoundError("Pipeline config path must be non-empty.")

    repo_root, resolved_cfg_path = _resolve_pipeline_config_path(config_path)
    if not os.path.isfile(resolved_cfg_path):
        raise FileNotFoundError(f"Pipeline config file not found: '{config_path}'.")

    cfg = load_pipeline_config(resolved_cfg_path)
    chassis_cfg = cfg.get("chassis") if isinstance(cfg, Mapping) else None
    presets_by_model = (
        chassis_cfg.get("gearbox_presets_by_model")
        if isinstance(chassis_cfg, Mapping)
        else None
    )
    if not isinstance(presets_by_model, Mapping) or not presets_by_model:
        raise ValueError(
            f"No 'chassis.gearbox_presets_by_model' registry found in '{resolved_cfg_path}'."
        )

    matched = _match_model_stem_in_mapping(model_hint, presets_by_model)
    if matched is None or not isinstance(matched[1], Mapping) or not matched[1]:
        available_models = sorted(str(k) for k in presets_by_model.keys())
        raise ValueError(
            f"No Gearbox person presets registered for model '{model_hint}' in "
            f"'{resolved_cfg_path}'. Available models: {available_models}."
        )

    preset_map = {
        str(k).strip().lower(): str(v).strip()
        for k, v in matched[1].items()
        if v is not None and str(v).strip()
    }
    if preset_norm not in preset_map:
        raise ValueError(
            f"Unknown Gearbox preset '{preset_name}' for model '{model_hint}'. "
            f"Available presets: {list(preset_map.keys())}."
        )

    resolved_preset = _resolve_chassis_asset_path(
        preset_map[preset_norm], repo_root, resolved_cfg_path
    )
    if not os.path.isfile(resolved_preset):
        raise FileNotFoundError(
            f"Gearbox preset '{preset_norm}' asset file not found: '{resolved_preset}'."
        )
    return resolved_preset


def _resolve_chassis_anti_warmth_path(
    model_hint: str,
    config_path: str = "pipeline/config.yaml",
) -> str:
    """
    Resolve default chassis AntiWarmthShell asset path for `model_hint` from
    `chassis.anti_warmth_by_model` in `config_path`.
    """
    if not model_hint or not str(model_hint).strip():
        raise ValueError("model_hint must be non-empty to resolve AntiWarmthShell asset.")
    if not config_path:
        raise FileNotFoundError("Pipeline config path must be non-empty.")

    repo_root, resolved_cfg_path = _resolve_pipeline_config_path(config_path)
    if not os.path.isfile(resolved_cfg_path):
        raise FileNotFoundError(f"Pipeline config file not found: '{config_path}'.")

    cfg = load_pipeline_config(resolved_cfg_path)
    chassis_cfg = cfg.get("chassis") if isinstance(cfg, Mapping) else None
    aw_by_model = (
        chassis_cfg.get("anti_warmth_by_model")
        if isinstance(chassis_cfg, Mapping)
        else None
    )
    if not isinstance(aw_by_model, Mapping) or not aw_by_model:
        raise ValueError(
            f"No 'chassis.anti_warmth_by_model' registry found in '{resolved_cfg_path}'."
        )

    matched = _match_model_stem_in_mapping(model_hint, aw_by_model)
    if matched is None or not matched[1]:
        available_models = sorted(str(k) for k in aw_by_model.keys())
        raise ValueError(
            f"No AntiWarmthShell asset registered for model '{model_hint}' in "
            f"'{resolved_cfg_path}'. Available models: {available_models}."
        )

    resolved_aw = _resolve_chassis_asset_path(str(matched[1]), repo_root, resolved_cfg_path)
    if not os.path.isfile(resolved_aw):
        raise FileNotFoundError(f"AntiWarmthShell asset file not found: '{resolved_aw}'.")
    return resolved_aw


def _infer_loaded_model_hidden_size(model: Any) -> Optional[int]:
    """Safely inspect loaded MLX/PyTorch model hidden dimension (`d_model`), or `None`."""
    if model is None:
        return None

    for chain in (
        ("args", "hidden_size"),
        ("config", "hidden_size"),
        ("config", "text_config", "hidden_size"),
    ):
        cur = model
        try:
            for attr in chain:
                cur = getattr(cur, attr)
            if isinstance(cur, (int, np.integer)) and int(cur) > 0:
                return int(cur)
        except Exception:
            pass

    for chain in (
        ("model", "embed_tokens", "weight"),
        ("language_model", "model", "embed_tokens", "weight"),
        ("embed_tokens", "weight"),
    ):
        cur = model
        try:
            for attr in chain:
                cur = getattr(cur, attr)
            shape = getattr(cur, "shape", None)
            if shape is not None and len(shape) >= 2 and int(shape[-1]) > 0:
                return int(shape[-1])
        except Exception:
            pass

    return None


def find_model_from_cache(
    model_name_or_path: str,
    search_roots: Optional[Sequence[str]] = None,
    quiet: bool = False,
) -> Optional[str]:
    """
    Locate a model from a local path or HuggingFace Hub cache directories
    via `pipeline.libs.hf_resolver.find_cached_model_path`.
    """
    if not model_name_or_path:
        return None

    cand_input = os.path.expanduser(model_name_or_path.strip())
    if os.path.exists(cand_input):
        resolved_local = resolve_model_path(cand_input, auto_download=False)
        if os.path.exists(resolved_local):
            return resolved_local

    if not quiet:
        print(
            f"{Colors.BLUE}Searching for model '{model_name_or_path}' in local HF cache...{Colors.ENDC}",
            flush=True,
        )

    resolved = find_cached_model_path(model_name_or_path, search_roots=search_roots)
    if resolved is not None and not quiet:
        print(f"{Colors.BLUE}Found cached model: {resolved}{Colors.ENDC}", flush=True)
    return resolved


def infer_model_path_from_cartridge(
    cartridge_dir: str,
    search_roots: Optional[Sequence[str]] = None,
    quiet: bool = False,
) -> Optional[str]:
    """Read `base_model` from `<cartridge_dir>/manifest.json` and resolve it from cache."""
    manifest_path = os.path.join(cartridge_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        return None
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        return None

    base_model = str(meta.get("base_model", "")).strip()
    if not base_model:
        return None
    if not quiet:
        print(
            f"{Colors.BLUE}Cartridge manifest specifies base_model='{base_model}'. Resolving...{Colors.ENDC}",
            flush=True,
        )
    return find_model_from_cache(base_model, search_roots=search_roots, quiet=quiet)


def _load_and_merge_concept_atlases(
    path_or_paths: Union[
        str,
        os.PathLike,
        ConceptAtlasV2Config,
        Sequence[Union[str, os.PathLike, ConceptAtlasV2Config]],
    ],
) -> ConceptAtlasV2Config:
    """
    Load one or more Slot 4 ConceptAtlasV2Config assets (single path, comma-separated paths,
    or list/tuple of paths/configs) and merge them cleanly via `merge_concept_atlas_v2_configs`.
    """
    if isinstance(path_or_paths, ConceptAtlasV2Config):
        return copy.deepcopy(path_or_paths)

    raw_items: List[Union[str, os.PathLike, ConceptAtlasV2Config]] = []
    if isinstance(path_or_paths, (str, os.PathLike)):
        s = os.fspath(path_or_paths).strip()
        if not s:
            raise ValueError("concept_atlas_path must be non-empty.")
        if "," in s and not os.path.exists(s):
            raw_items.extend([p.strip() for p in s.split(",") if p.strip()])
        else:
            raw_items.append(s)
    else:
        for item in path_or_paths:
            if isinstance(item, ConceptAtlasV2Config):
                raw_items.append(item)
            else:
                s = os.fspath(item).strip()
                if not s:
                    continue
                if "," in s and not os.path.exists(s):
                    raw_items.extend([p.strip() for p in s.split(",") if p.strip()])
                else:
                    raw_items.append(s)

    if not raw_items:
        raise ValueError("concept_atlas_path must provide at least one valid path or ConceptAtlasV2Config.")

    loaded: List[ConceptAtlasV2Config] = []
    for item in raw_items:
        if isinstance(item, ConceptAtlasV2Config):
            loaded.append(copy.deepcopy(item))
        else:
            loaded.append(load_concept_atlas_v2_safetensors(str(item)))

    if len(loaded) == 1:
        return loaded[0]
    return merge_concept_atlas_v2_configs(loaded)


def _is_v2_1_cartridge(cfg: CartridgeRuntimeConfig) -> bool:
    return (
        (cfg.clamp_mode in LEGAL_V2_1_CLAMP_MODES)
        or bool(cfg.bridges)
        or (cfg.gearbox is not None and cfg.gearbox_enabled)
        or (cfg.faceted_concepts is not None and cfg.faceted_concepts_enabled)
        or (cfg.concept_atlas is not None and cfg.concept_atlas_enabled)
        or (cfg.slot2_cognition_bank is not None and cfg.slot2_cognition_enabled)
        or (cfg.slot3_attitude_bank is not None and cfg.slot3_attitude_enabled)
        or (cfg.early_voice_bank is not None and cfg.early_voice_enabled)
        or (cfg.anti_warmth_bank is not None and cfg.anti_warmth_enabled)
        or any(
            sl.clamp_mode in LEGAL_V2_1_CLAMP_MODES
            for slices in cfg.layer_slices.values()
            for sl in slices
        )
    )


def _manifest_is_v2_1(manifest: Dict[str, Any]) -> bool:
    style = manifest.get("style") if isinstance(manifest.get("style"), dict) else {}
    cog = manifest.get("cognition") if isinstance(manifest.get("cognition"), dict) else {}
    concept = manifest.get("concept") if isinstance(manifest.get("concept"), dict) else {}
    logic = manifest.get("logic") if isinstance(manifest.get("logic"), dict) else {}
    bridges = manifest.get("bridges") if isinstance(manifest.get("bridges"), dict) else {}
    gearbox = manifest.get("gearbox") if isinstance(manifest.get("gearbox"), dict) else {}
    concepts = manifest.get("concepts") if isinstance(manifest.get("concepts"), dict) else {}
    attitude = manifest.get("attitude") if isinstance(manifest.get("attitude"), dict) else {}
    if isinstance(style.get("files"), dict) and style["files"]:
        return True
    if str(style.get("clamp_mode", "")).strip().lower() in LEGAL_V2_1_CLAMP_MODES:
        return True
    if cog and (
        "files" in cog
        or "file" in cog
        or "weights_path" in cog
        or str(cog.get("type", "")).strip().lower() == "slot2_multitopic_cognition"
    ):
        return True
    if attitude and (
        "weights_path" in attitude
        or bool(attitude.get("compiled", False))
    ):
        return True
    if isinstance(concept.get("files"), dict) and concept["files"]:
        return True
    if str(concept.get("clamp_mode", "")).strip().lower() in LEGAL_V2_1_CLAMP_MODES:
        return True
    if str(concept.get("type", "")).strip().lower() in SAE_SECTION_TYPES:
        return True
    if isinstance(logic.get("files"), dict) and logic["files"]:
        return True
    if str(logic.get("clamp_mode", "")).strip().lower() in LEGAL_V2_1_CLAMP_MODES:
        return True
    if isinstance(bridges.get("items"), list) and len(bridges["items"]) > 0:
        return True
    if gearbox and gearbox.get("enabled", True):
        return True
    if concepts and concepts.get("enabled", True):
        return True
    return False


def _check_loaded_model_not_4bit(model: Any) -> None:
    if model is None:
        return
    if getattr(model, "is_loaded_in_4bit", False):
        raise ValueError("4-bit quantized model is strictly forbidden for Cartridge v2.1!")
    for cfg_attr in ("config", "args"):
        cfg_obj = getattr(model, cfg_attr, None)
        if cfg_obj is None:
            continue
        if isinstance(cfg_obj, dict):
            q_info = cfg_obj.get("quantization") or cfg_obj.get("quantization_config")
            if isinstance(q_info, dict) and (q_info.get("bits") == 4 or q_info.get("load_in_4bit")):
                raise ValueError("4-bit quantized model is strictly forbidden for Cartridge v2.1!")
        else:
            q_info = getattr(cfg_obj, "quantization", None) or getattr(
                cfg_obj, "quantization_config", None
            )
            if isinstance(q_info, dict) and (q_info.get("bits") == 4 or q_info.get("load_in_4bit")):
                raise ValueError("4-bit quantized model is strictly forbidden for Cartridge v2.1!")
            if getattr(q_info, "load_in_4bit", False) or getattr(q_info, "bits", None) == 4:
                raise ValueError("4-bit quantized model is strictly forbidden for Cartridge v2.1!")
    if hasattr(model, "modules") and callable(model.modules):
        try:
            for mod in model.modules():
                if getattr(mod, "bits", None) == 4 or "4bit" in type(mod).__name__.lower():
                    raise ValueError(
                        f"4-bit quantized layer ({type(mod).__name__}) is strictly forbidden for Cartridge v2.1!"
                    )
        except ValueError:
            raise
        except Exception:
            pass


class CartridgePlayer:
    """
    Unified Dual-Backend (`auto | mlx | torch`) Cartridge Runtime Player.

    Supports both programmatic generation (`player.generate(...)`) and interactive terminal
    sessions (`player.chat_loop()`), cleanly handling Cartridge v2.0
    (`sae_soft_clamp` + `lexical_match_only` + `logic_prompt`), v2.1 (Mother-Furnace
    multi-layer bidirectional threshold-band clamping & False Free Will v2 threshold plasticity),
    and v2.2 (Slot 5 pure conjunctive dual-factor dormant synaptic bridges `per_turn_stateless`).
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        cartridge: Optional[Union[str, CartridgeRuntimeConfig]] = None,
        backend: Union[str, CartridgeBackend] = "auto",
        precision: str = "auto",
        device_map: str = "auto",
        instruct_mode: Union[str, bool] = "auto",
        template: Optional[str] = None,
        style_coeff: Optional[float] = None,
        concept_coeff: Optional[float] = None,
        logic_coeff: Optional[float] = None,
        max_tokens: int = 256,
        temperature: float = 0.7,
        auto_download: bool = False,
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        quiet: bool = False,
        warmth: Optional[float] = None,
        warmth_gamma: Optional[float] = None,
        no_auto_warmth: bool = False,
        style_card: Optional[Union[str, CartridgeRuntimeConfig]] = None,
        cognition_card: Optional[Union[str, CartridgeRuntimeConfig]] = None,
        attitude_card: Optional[Union[str, CartridgeRuntimeConfig]] = None,
        concept_card: Optional[Union[str, CartridgeRuntimeConfig]] = None,
        logic_card: Optional[Union[str, CartridgeRuntimeConfig]] = None,
        cohab_mode: Optional[str] = None,
        slot2_coeff: Optional[float] = None,
        slot3_coeff: Optional[float] = None,
        no_slot2: bool = False,
        no_slot3: bool = False,
        slot2_enabled: Optional[bool] = None,
        slot3_enabled: Optional[bool] = None,
        bridge_files: Optional[Sequence[Union[str, SynapticBridgeItem]]] = None,
        bridge_coeff: Optional[float] = None,
        no_bridges: bool = False,
        gearbox_path: Optional[Union[str, GearboxRuntimeConfig]] = None,
        gearbox_preset: Optional[str] = None,
        no_gearbox: bool = False,
        gearbox_lang: Optional[str] = None,
        gearbox_fade_start: Optional[int] = None,
        faceted_concepts_path: Optional[Union[str, FacetedConceptConfig]] = None,
        no_faceted_concepts: bool = False,
        concept_atlas_path: Optional[
            Union[
                str,
                os.PathLike,
                ConceptAtlasV2Config,
                Sequence[Union[str, os.PathLike, ConceptAtlasV2Config]],
            ]
        ] = None,
        concept_persona: Optional[str] = None,
        concept_router_mode: Optional[str] = None,
        concept_1hop_mode: Optional[str] = None,
        no_concepts: bool = False,
        concept_stage: Optional[int] = None,
        concept_top_k: Optional[int] = None,
        early_voice_path: Optional[Union[str, EarlyVoiceProjectorBank]] = None,
        no_early_voice: bool = False,
        early_voice_coeff: Optional[float] = None,
        early_voice_steady_decay_end_token: Optional[int] = None,
        slot4_coact_slot2_scale: Optional[float] = None,
        slot4_coact_early_voice_scale: Optional[float] = None,
        anti_warmth: bool = False,
        anti_warmth_path: Optional[Union[str, AntiWarmthShellBank]] = None,
        anti_warmth_gamma: Optional[float] = None,
        no_anti_warmth: bool = False,
        config_path: str = "pipeline/config.yaml",
        auto_chassis_gearbox: bool = True,
    ):
        self.quiet = quiet
        self.precision = precision
        self.device_map = device_map
        self.max_tokens = int(max_tokens)
        self.temp = float(temperature)

        # Preserve explicit CLI/constructor overrides across cartridge loads
        self._style_coeff_override = float(style_coeff) if style_coeff is not None else None
        self._concept_coeff_override = float(concept_coeff) if concept_coeff is not None else None
        self._logic_coeff_override = float(logic_coeff) if logic_coeff is not None else None
        self._warmth_override = float(warmth) if warmth is not None else None
        self._warmth_gamma_override = float(warmth_gamma) if warmth_gamma is not None else None
        self._no_auto_warmth_override = bool(no_auto_warmth)
        self._bridge_coeff_override = float(bridge_coeff) if bridge_coeff is not None else None
        self._no_bridges_override = bool(no_bridges)
        self._slot2_coeff_override = float(slot2_coeff) if slot2_coeff is not None else None
        self._slot3_coeff_override = float(slot3_coeff) if slot3_coeff is not None else None
        self._no_slot2_override = bool(no_slot2) or (slot2_enabled is False)
        self._no_slot3_override = bool(no_slot3) or (slot3_enabled is False)
        self._slot2_enabled_override: Optional[bool] = (
            False if self._no_slot2_override else (True if slot2_enabled is True else None)
        )
        self._slot3_enabled_override: Optional[bool] = (
            False if self._no_slot3_override else (True if slot3_enabled is True else None)
        )
        norm_cohab_mode: Optional[str] = (
            str(cohab_mode).strip().lower()
            if cohab_mode is not None and str(cohab_mode).strip()
            else None
        )
        if norm_cohab_mode is not None and norm_cohab_mode not in LEGAL_COHAB_MODES:
            raise ValueError(
                f"Unsupported cohab_mode '{cohab_mode}'. Expected one of {LEGAL_COHAB_MODES}."
            )
        self.cohab_mode: Optional[str] = norm_cohab_mode
        self._attitude_card_override: Optional[Union[str, CartridgeRuntimeConfig]] = attitude_card
        self._config_path: str = config_path
        norm_gearbox_preset: Optional[str] = (
            str(gearbox_preset).strip().lower()
            if gearbox_preset is not None and str(gearbox_preset).strip()
            else None
        )
        if gearbox_path is not None and norm_gearbox_preset is not None:
            raise ValueError(
                "Cannot specify both --gearbox (gearbox_path) and --gearbox_preset; "
                "Gearbox v2 enforces a single active clutch."
            )
        self._no_gearbox_override = bool(no_gearbox)
        self._no_early_voice_override = bool(no_early_voice)
        self._early_voice_coeff_override: Optional[float] = (
            float(early_voice_coeff) if early_voice_coeff is not None else None
        )
        self._early_voice_steady_decay_end_token_override: Optional[int] = (
            int(early_voice_steady_decay_end_token)
            if early_voice_steady_decay_end_token is not None
            else None
        )
        self._slot4_coact_slot2_scale_override: Optional[float] = (
            float(slot4_coact_slot2_scale) if slot4_coact_slot2_scale is not None else None
        )
        self._slot4_coact_early_voice_scale_override: Optional[float] = (
            float(slot4_coact_early_voice_scale)
            if slot4_coact_early_voice_scale is not None
            else None
        )
        self._no_anti_warmth_override = bool(no_anti_warmth)
        self._anti_warmth_gamma_override: Optional[float] = (
            float(anti_warmth_gamma) if anti_warmth_gamma is not None else None
        )
        self._anti_warmth_flag = bool(anti_warmth)
        self._gearbox_lang_override = (
            str(gearbox_lang).strip().lower() if gearbox_lang is not None else None
        )
        self._gearbox_fade_overridden = gearbox_fade_start is not None
        if gearbox_fade_start is not None:
            fs_int = int(gearbox_fade_start)
            self._gearbox_fade_start_override: Optional[int] = None if fs_int < 0 else fs_int
        else:
            self._gearbox_fade_start_override = None
        self._no_concepts_override = bool(no_concepts)
        self._no_faceted_concepts_override = bool(no_faceted_concepts) or bool(no_concepts)
        if concept_persona is not None:
            cp_clean = str(concept_persona).strip()
            self._concept_persona_override: Optional[str] = (
                None if (not cp_clean or cp_clean.lower() in ("none", "off", "default")) else cp_clean
            )
        else:
            self._concept_persona_override = None
        if concept_router_mode is not None:
            rm_clean = str(concept_router_mode).strip()
            if rm_clean and rm_clean.lower() not in ("default", "auto", "none"):
                if rm_clean not in LEGAL_CONCEPT_V2_ROUTER_MODES:
                    raise ValueError(
                        f"Illegal concept_router_mode '{rm_clean}'; expected one of {LEGAL_CONCEPT_V2_ROUTER_MODES}."
                    )
                self._concept_router_mode_override: Optional[str] = rm_clean
            else:
                self._concept_router_mode_override = None
        else:
            self._concept_router_mode_override = None
        if concept_1hop_mode is not None:
            hm_clean = str(concept_1hop_mode).strip()
            if hm_clean and hm_clean.lower() not in ("default", "auto", "none"):
                if hm_clean not in LEGAL_CONCEPT_V2_ONE_HOP_MODES:
                    raise ValueError(
                        f"Illegal concept_1hop_mode '{hm_clean}'; expected one of {LEGAL_CONCEPT_V2_ONE_HOP_MODES}."
                    )
                self._concept_1hop_mode_override: Optional[str] = hm_clean
            else:
                self._concept_1hop_mode_override = None
        else:
            self._concept_1hop_mode_override = None
        if concept_stage is not None:
            cs_int = int(concept_stage)
            min_init_stage = (
                1
                if (
                    faceted_concepts_path is not None
                    and concept_atlas_path is None
                    and cartridge is None
                )
                else 0
            )
            if cs_int < min_init_stage:
                raise ValueError(
                    f"concept_stage must be >= {min_init_stage}, got {concept_stage}."
                )
            self._concept_stage_override: Optional[int] = cs_int
        else:
            self._concept_stage_override = None
        if concept_top_k is not None:
            ck_int = int(concept_top_k)
            if ck_int < 1:
                raise ValueError(f"concept_top_k must be >= 1, got {concept_top_k}.")
            self._concept_top_k_override: Optional[int] = ck_int
        else:
            self._concept_top_k_override = None

        if isinstance(backend, CartridgeBackend):
            self.backend: CartridgeBackend = backend
        else:
            backend_kwargs: Dict[str, Any] = {}
            if str(backend).strip().lower() in ("torch", "pt", "pytorch", "cuda"):
                backend_kwargs["device_map"] = device_map
            self.backend = create_backend(backend, precision=precision, **backend_kwargs)

        # Resolve model_path and detect v2.1/v2.2/v2.3 constraints prior to loading weights
        base_model_hint = ""
        precheck_v2_1 = (
            bool(bridge_files)
            or (gearbox_path is not None and not no_gearbox)
            or (norm_gearbox_preset is not None and not no_gearbox)
            or (faceted_concepts_path is not None and not self._no_faceted_concepts_override)
            or (concept_atlas_path is not None and not self._no_concepts_override)
            or (early_voice_path is not None and not self._no_early_voice_override)
            or ((anti_warmth or anti_warmth_path is not None) and not self._no_anti_warmth_override)
        )
        for cand_card in (cartridge, style_card, cognition_card, attitude_card, concept_card, logic_card):
            if cand_card is None:
                continue
            if isinstance(cand_card, CartridgeRuntimeConfig):
                if not base_model_hint:
                    base_model_hint = cand_card.base_model
                if _is_v2_1_cartridge(cand_card):
                    precheck_v2_1 = True
            elif isinstance(cand_card, str) and os.path.isfile(os.path.join(cand_card, "manifest.json")):
                try:
                    with open(os.path.join(cand_card, "manifest.json"), "r", encoding="utf-8") as f:
                        raw_manifest = json.load(f)
                    if not base_model_hint:
                        base_model_hint = str(raw_manifest.get("base_model", ""))
                    if _manifest_is_v2_1(raw_manifest):
                        precheck_v2_1 = True
                except Exception:
                    pass

        if precheck_v2_1:
            validate_v2_1_precision(self.precision)

        if not base_model_hint and gearbox_path is not None:
            if isinstance(gearbox_path, GearboxRuntimeConfig):
                base_model_hint = gearbox_path.model_repo
            elif isinstance(gearbox_path, str) and os.path.exists(gearbox_path):
                try:
                    loaded_g_hint = load_gearbox_v2_safetensors(gearbox_path)
                    base_model_hint = loaded_g_hint.model_repo
                except Exception:
                    pass

        pre_loaded_preset_cfg: Optional[GearboxRuntimeConfig] = None
        if norm_gearbox_preset is not None:
            preset_model_hint = (
                base_model_hint
                or (model_path or "")
                or _infer_default_model_hint_from_config(config_path)
            )
            preset_asset_path = _resolve_chassis_gearbox_preset_path(
                preset_model_hint,
                norm_gearbox_preset,
                config_path=config_path,
            )
            pre_loaded_preset_cfg = load_gearbox_v2_safetensors(preset_asset_path)
            if not base_model_hint:
                base_model_hint = pre_loaded_preset_cfg.model_repo

        if not base_model_hint and faceted_concepts_path is not None:
            if isinstance(faceted_concepts_path, FacetedConceptConfig):
                base_model_hint = faceted_concepts_path.model_repo
            elif isinstance(faceted_concepts_path, str) and os.path.exists(faceted_concepts_path):
                try:
                    loaded_fc_hint = load_faceted_concepts_safetensors(faceted_concepts_path)
                    base_model_hint = loaded_fc_hint.model_repo
                except Exception:
                    pass

        if not base_model_hint and concept_atlas_path is not None:
            try:
                loaded_ca_hint = _load_and_merge_concept_atlases(concept_atlas_path)
                base_model_hint = loaded_ca_hint.model_repo
            except Exception:
                pass

        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
            self.model_path = model_path or base_model_hint or "in-memory-model"
            if precheck_v2_1:
                validate_v2_1_precision(self.model_path)
                _check_loaded_model_not_4bit(self.model)
        else:
            resolved_path = model_path
            if not resolved_path and isinstance(cartridge, str):
                resolved_path = infer_model_path_from_cartridge(cartridge, quiet=quiet)
            elif not resolved_path and base_model_hint:
                resolved_path = find_model_from_cache(base_model_hint, quiet=quiet)

            if not resolved_path:
                raise ValueError(
                    "Could not determine base model path. Provide --model_path or ensure "
                    "cartridge manifest.json specifies a cached 'base_model'."
                )

            cached = find_model_from_cache(resolved_path, quiet=True)
            self.model_path = cached if cached is not None else resolved_path

            if precheck_v2_1:
                validate_v2_1_precision(self.model_path)

            if not self.quiet:
                print(
                    f"{Colors.BLUE}Loading Base Model [{self.backend.name.upper()} | precision={self.precision}]: "
                    f"{self.model_path}...{Colors.ENDC}",
                    flush=True,
                )
            self.model, self.tokenizer = self.backend.load_model_and_tokenizer(
                self.model_path,
                auto_download=auto_download,
                precision=self.precision,
            )

        self._base_model_hint: str = base_model_hint
        self.is_instruct = self._configure_instruct_and_template(
            instruct_mode=instruct_mode,
            template=template,
            base_model_hint=base_model_hint,
        )
        if not self.quiet:
            print(
                f"{Colors.GREEN}Instruct Mode: {'ON' if self.is_instruct else 'OFF'} "
                f"(Backend: {self.backend.name}){Colors.ENDC}",
                flush=True,
            )

        # Runtime cartridge & plasticity state
        self.cartridge: Optional[CartridgeRuntimeConfig] = None
        self.metadata: Dict[str, Any] = {}
        self.style_layers: List[int] = []
        self.concept_layers: List[int] = []
        self.style_coeff: float = (
            self._style_coeff_override if self._style_coeff_override is not None else 1.0
        )
        self.concept_coeff: float = (
            self._concept_coeff_override if self._concept_coeff_override is not None else 0.5
        )
        self.logic_coeff: float = (
            self._logic_coeff_override if self._logic_coeff_override is not None else 1.0
        )
        self.bridge_coeff: float = (
            self._bridge_coeff_override if self._bridge_coeff_override is not None else 1.0
        )
        self.bridges_enabled: bool = not self._no_bridges_override
        self.slot2_coeff: float = (
            self._slot2_coeff_override if self._slot2_coeff_override is not None else 1.0
        )
        self.slot3_coeff: float = (
            self._slot3_coeff_override if self._slot3_coeff_override is not None else 1.0
        )
        self.slot2_enabled: bool = not self._no_slot2_override
        self.slot3_enabled: bool = not self._no_slot3_override
        self._gearbox_cfg: Optional[GearboxRuntimeConfig] = None
        self.gearbox_preset: Optional[str] = None
        self.gearbox_enabled: bool = not self._no_gearbox_override
        self.gearbox_lang: Optional[str] = self._gearbox_lang_override
        self.gearbox_fade_start: Optional[int] = self._gearbox_fade_start_override
        self.gearbox_require_chat_turn: Optional[bool] = None
        self._faceted_concepts_cfg: Optional[FacetedConceptConfig] = None
        self.faceted_concepts_enabled: bool = not self._no_faceted_concepts_override
        self._concept_atlas_cfg: Optional[ConceptAtlasV2Config] = None
        self.concept_atlas_enabled: bool = not self._no_concepts_override
        self.concept_persona: Optional[str] = self._concept_persona_override
        self.concept_router_mode: Optional[str] = self._concept_router_mode_override
        self.concept_1hop_mode: Optional[str] = self._concept_1hop_mode_override
        self.concept_max_active: Optional[int] = None
        self.concept_max_tokens: Optional[int] = None
        self.concept_stage: Optional[int] = self._concept_stage_override
        self.concept_top_k: Optional[int] = self._concept_top_k_override
        self._early_voice_bank: Optional[EarlyVoiceProjectorBank] = None
        self.early_voice_enabled: bool = not self._no_early_voice_override
        self.early_voice_coeff: float = (
            self._early_voice_coeff_override
            if self._early_voice_coeff_override is not None
            else 1.0
        )
        self.early_voice_steady_decay_end_token: Optional[int] = (
            self._early_voice_steady_decay_end_token_override
        )
        self.slot4_coact_slot2_scale: Optional[float] = self._slot4_coact_slot2_scale_override
        self.slot4_coact_early_voice_scale: Optional[float] = (
            self._slot4_coact_early_voice_scale_override
        )
        self._anti_warmth_bank: Optional[AntiWarmthShellBank] = None
        self.anti_warmth_enabled: bool = False
        self.anti_warmth_gamma: float = (
            self._anti_warmth_gamma_override
            if self._anti_warmth_gamma_override is not None
            else DEFAULT_ANTI_WARMTH_GAMMA
        )
        self.step_mode: bool = False
        self._step_mode_user_toggled: bool = False

        # Player-held conversation history & False Free Will v2 dynamic threshold plasticity controller
        self.messages: List[Dict[str, str]] = []
        self.raw_context: str = ""
        self.plasticity = DynamicThresholdPlasticityController(
            s_0=self._warmth_override if self._warmth_override is not None else 0.0,
            gamma=self._warmth_gamma_override if self._warmth_gamma_override is not None else 0.70,
            auto_trigger=not self._no_auto_warmth_override,
        )

        if cartridge is not None:
            if any(
                x is not None
                for x in (style_card, cognition_card, attitude_card, concept_card, logic_card)
            ):
                composed = compose_cartridges(
                    cartridge,
                    style_from=style_card,
                    cognition_from=cognition_card,
                    attitude_from=attitude_card,
                    concept_from=concept_card,
                    logic_from=logic_card,
                    cohab_mode=self.cohab_mode,
                )
                self.load_cartridge(composed)
            else:
                self.load_cartridge(cartridge)
        elif attitude_card is not None:
            self.load_cartridge(attitude_card)

        if bridge_files:
            for bf in bridge_files:
                self.add_bridge(bf)

        if gearbox_path is not None:
            self.mount_gearbox(gearbox_path)
            if self._gearbox_lang_override is not None:
                self.set_gearbox_lang(self._gearbox_lang_override)
        elif pre_loaded_preset_cfg is not None:
            self.mount_gearbox(pre_loaded_preset_cfg)
            self.gearbox_preset = norm_gearbox_preset
            if self._gearbox_lang_override is not None:
                self.set_gearbox_lang(self._gearbox_lang_override)
            self._warn_if_valuetree_ab7_with_1p_preset()
        elif (
            auto_chassis_gearbox
            and not self._no_gearbox_override
            and self._gearbox_cfg is None
        ):
            model_hint = (
                self.model_path
                if (self.model_path and self.model_path != "in-memory-model")
                else (base_model_hint or (self.cartridge.base_model if self.cartridge else ""))
            )
            default_gb_path = _resolve_chassis_default_gearbox_path(
                model_hint,
                config_path=config_path,
            )
            if default_gb_path is not None:
                try:
                    candidate_cfg = load_gearbox_v2_safetensors(default_gb_path)
                    loaded_d_model = _infer_loaded_model_hidden_size(self.model)
                    if loaded_d_model is None or int(loaded_d_model) == int(candidate_cfg.d_model):
                        self.mount_gearbox(candidate_cfg)
                        if self._gearbox_lang_override is not None:
                            self.set_gearbox_lang(self._gearbox_lang_override)
                except Exception:
                    pass

        if faceted_concepts_path is not None:
            self.mount_faceted_concepts(faceted_concepts_path)
        if concept_atlas_path is not None:
            self.mount_concept_atlas(concept_atlas_path)
        if early_voice_path is not None:
            self.mount_early_voice(early_voice_path)
        if not self._no_anti_warmth_override:
            if anti_warmth_path is not None:
                self.mount_anti_warmth(anti_warmth_path)
            elif self._anti_warmth_flag:
                aw_hint = self._resolve_active_model_hint(config_path)
                aw_resolved = _resolve_chassis_anti_warmth_path(aw_hint, config_path=config_path)
                self.mount_anti_warmth(aw_resolved)

    def _configure_instruct_and_template(
        self,
        instruct_mode: Union[str, bool],
        template: Optional[str],
        base_model_hint: str = "",
    ) -> bool:
        if template:
            if template not in CHAT_TEMPLATES:
                raise ValueError(
                    f"Unsupported template '{template}'. Expected one of {list(CHAT_TEMPLATES.keys())}."
                )
            self.tokenizer.chat_template = CHAT_TEMPLATES[template]
            if not self.quiet:
                print(f"{Colors.WARNING}Forced Chat Template: {template}{Colors.ENDC}", flush=True)
            return True

        if isinstance(instruct_mode, bool):
            return instruct_mode

        mode = str(instruct_mode or "auto").strip().lower()
        if mode == "true":
            return True
        if mode == "false":
            return False

        id_str = f"{_extract_model_identifier(self.model_path)} {_extract_model_identifier(base_model_hint)}".strip()
        if "instruct" in id_str or "chat" in id_str:
            return True
        has_chat_tmpl = bool(getattr(self.tokenizer, "chat_template", None))
        if has_chat_tmpl and "base" not in id_str:
            return True
        return False

    def has_sensitizable_slices(self) -> bool:
        """Return True if the active Cartridge carries any `LayerSaeSlice` with positive `sensitivity_G_pos`."""
        if self.cartridge is None or not self.cartridge.layer_slices:
            return False
        for slices_l in self.cartridge.layer_slices.values():
            for sl in slices_l:
                if sl.sensitivity_G_pos is not None and np.any(sl.sensitivity_G_pos > 0.0):
                    return True
        return False

    def _mean_theta_shift(self) -> float:
        if self.cartridge is None or self.plasticity.s_t <= 0.0:
            return 0.0
        g_arrays = [
            sl.sensitivity_G_pos
            for slices_l in self.cartridge.layer_slices.values()
            for sl in slices_l
            if sl.sensitivity_G_pos is not None and sl.sensitivity_G_pos.size > 0
        ]
        if not g_arrays:
            return 0.0
        all_g = np.concatenate(g_arrays, axis=0)
        return float(self.plasticity.s_t * float(np.mean(all_g)))

    def set_warmth(self, s: float) -> float:
        """Explicitly set False Free Will v2 warmth state `s_t in [0.0, 1.0]`."""
        return self.plasticity.set_warmth(s)

    def trigger_warmth(self, delta_s: float = 1.0) -> float:
        """Apply an exogenous warmth shock `s_t = clip(s_t + delta_s, 0.0, 1.0)`."""
        return self.plasticity.apply_shock(delta_s)

    def step_warmth_decay(self, steps: int = 1) -> float:
        """Advance exponential warmth decay `s_t <- s_t * (gamma ** steps)`."""
        return self.plasticity.step_decay(steps)

    def reset_warmth(self) -> None:
        """Reset warmth state `s_t` to `0.0`."""
        self.plasticity.reset()

    def induce_amnesia(self) -> float:
        """
        Wipe explicit conversation context (`self.messages` and `self.raw_context`) while
        strictly preserving subconscious dynamic threshold warmth `self.plasticity.s_t`.
        """
        self.messages.clear()
        self.raw_context = ""
        return float(self.plasticity.s_t)

    def observe_prompt_warmth(self, user_text: str, decay_first: bool = True) -> float:
        """
        Measure endogenous prompt resonance across all sensitizable Cartridge layers and update `s_t`.
        """
        if not self.has_sensitizable_slices() or self.cartridge is None:
            if decay_first:
                self.plasticity.step_decay(1)
            return float(self.plasticity.s_t)

        if not user_text or not user_text.strip():
            if decay_first:
                self.plasticity.step_decay(1)
            return float(self.plasticity.s_t)

        self.remove_hooks()
        skip_k = max(0, int(self.cartridge.skip_prefix_positions))
        max_res = 0.0

        for l_idx in sorted(self.cartridge.layer_slices.keys()):
            sens_slices = [
                sl
                for sl in self.cartridge.layer_slices[l_idx]
                if sl.sensitivity_G_pos is not None and np.any(sl.sensitivity_G_pos > 0.0)
            ]
            if not sens_slices:
                continue

            acts = self.backend.extract_layer_activations(
                self.model,
                self.tokenizer,
                [user_text],
                target_layer=l_idx,
                exclude_special_tokens=True,
                pooling="none",
            )
            if not acts:
                continue
            h_seq = acts[0].hidden_states
            h_valid = h_seq[skip_k:] if (skip_k > 0 and h_seq.shape[0] > skip_k) else h_seq
            layer_res = self.plasticity.score_prompt_resonance(h_valid, sens_slices)
            if layer_res > max_res:
                max_res = layer_res

        return self.plasticity.observe_and_update(max_res, decay_first=decay_first)

    def load_cartridge(
        self,
        cartridge_or_dir: Union[str, CartridgeRuntimeConfig],
        use_cartridge_defaults: bool = True,
        *,
        attitude_card: Optional[Union[str, CartridgeRuntimeConfig]] = None,
        cohab_mode: Optional[str] = None,
    ) -> CartridgeRuntimeConfig:
        """Load a v2.0–v2.6 Cartridge directory (or bind an in-memory `CartridgeRuntimeConfig`)."""
        if isinstance(cartridge_or_dir, CartridgeRuntimeConfig):
            cfg = cartridge_or_dir
        else:
            cfg = load_cartridge_bundle(cartridge_or_dir)

        eff_cohab_mode = (
            str(cohab_mode).strip().lower()
            if cohab_mode is not None and str(cohab_mode).strip()
            else self.cohab_mode
        )
        if eff_cohab_mode is not None and eff_cohab_mode not in LEGAL_COHAB_MODES:
            raise ValueError(
                f"Unsupported cohab_mode '{eff_cohab_mode}'. Expected one of {LEGAL_COHAB_MODES}."
            )

        if attitude_card is not None:
            cfg = compose_cartridges(
                cfg,
                attitude_from=attitude_card,
                cohab_mode=eff_cohab_mode,
            )
        elif cfg.slot2_cognition_bank is not None and cfg.slot3_attitude_bank is not None:
            s2_layers = set(cfg.slot2_cognition_bank.layers)
            s3_layers = set(cfg.slot3_attitude_bank.probe_layers) | set(
                cfg.slot3_attitude_bank.steer_layers
            )
            if cfg.slot3_attitude_bank.lead_anti_spec is not None:
                s3_layers |= set(cfg.slot3_attitude_bank.lead_anti_spec.layers)
            shared_layers = sorted(s2_layers & s3_layers)
            has_shared = bool(shared_layers)
            cur_mode = (
                str(cfg.cohab_contract.get("cohab_mode", "")).strip().lower()
                if isinstance(cfg.cohab_contract, Mapping)
                else ""
            )
            contract_covers_shared = (
                isinstance(cfg.cohab_contract, Mapping)
                and cur_mode == "mode_a"
                and sorted(int(x) for x in (cfg.cohab_contract.get("shared_layers") or ()))
                == shared_layers
            )
            needs_reconcile = (
                (has_shared and not contract_covers_shared)
                or (not has_shared and cur_mode not in ("mode_a", "mode_b"))
                or (eff_cohab_mode is not None and eff_cohab_mode != cur_mode)
                or (cfg.cohab_contract is None)
            )
            if needs_reconcile:
                cfg = compose_cartridges(cfg, cohab_mode=eff_cohab_mode)

        state_mode = str(cfg.bridges_state_mode or "per_turn_stateless").strip().lower()
        if state_mode not in LEGAL_BRIDGE_STATE_MODES:
            raise ValueError(
                f"Unsupported bridges_state_mode '{cfg.bridges_state_mode}'. "
                f"Phase 1 strictly requires one of {LEGAL_BRIDGE_STATE_MODES}."
            )

        if _is_v2_1_cartridge(cfg):
            validate_v2_1_precision(self.precision)
            if self.model_path and self.model_path != "in-memory-model":
                validate_v2_1_precision(self.model_path)
            _check_loaded_model_not_4bit(self.model)

        # Warn gently if cartridge base_model clearly mismatches loaded model_path
        if (
            cfg.base_model
            and self.model_path
            and self.model_path != "in-memory-model"
        ):
            expected_stem = _normalize_base_model_stem(cfg.base_model)
            actual_stem = _normalize_base_model_stem(_extract_model_identifier(self.model_path))
            if expected_stem and actual_stem and expected_stem not in actual_stem and actual_stem not in expected_stem:
                if not self.quiet:
                    print(
                        f"{Colors.WARNING}Warning: Cartridge targets base_model='{cfg.base_model}', "
                        f"while loaded model is '{os.path.basename(self.model_path.rstrip('/'))}'.{Colors.ENDC}",
                        flush=True,
                    )

        self.cartridge = cfg
        self.metadata = dict(cfg.manifest)
        self.style_layers = list(cfg.style_layers)
        self.concept_layers = list(cfg.concept_layers)
        if hasattr(self.backend, "reset_concept_atlas_state"):
            self.backend.reset_concept_atlas_state()

        if use_cartridge_defaults:
            self.style_coeff = (
                self._style_coeff_override
                if self._style_coeff_override is not None
                else float(cfg.style_coeff)
            )
            self.concept_coeff = (
                self._concept_coeff_override
                if self._concept_coeff_override is not None
                else float(cfg.concept_coeff)
            )
            self.logic_coeff = (
                self._logic_coeff_override
                if self._logic_coeff_override is not None
                else float(cfg.logic_coeff)
            )
            self.bridge_coeff = (
                self._bridge_coeff_override
                if self._bridge_coeff_override is not None
                else float(cfg.bridge_coeff)
            )
            self.bridges_enabled = (
                False if self._no_bridges_override else bool(cfg.bridges_enabled)
            )
            self.slot2_coeff = (
                self._slot2_coeff_override
                if self._slot2_coeff_override is not None
                else float(cfg.slot2_coeff)
            )
            self.slot3_coeff = (
                self._slot3_coeff_override
                if self._slot3_coeff_override is not None
                else float(cfg.slot3_coeff)
            )
            self.slot2_enabled = (
                self._slot2_enabled_override
                if self._slot2_enabled_override is not None
                else bool(cfg.slot2_cognition_enabled)
            )
            self.slot3_enabled = (
                self._slot3_enabled_override
                if self._slot3_enabled_override is not None
                else bool(cfg.slot3_attitude_enabled)
            )
            if cfg.early_voice_bank is not None:
                self._early_voice_bank = copy.deepcopy(cfg.early_voice_bank)
                self.early_voice_enabled = (
                    False if self._no_early_voice_override else bool(cfg.early_voice_enabled)
                )
                self.early_voice_coeff = (
                    self._early_voice_coeff_override
                    if self._early_voice_coeff_override is not None
                    else float(cfg.early_voice_coeff)
                )
                self.early_voice_steady_decay_end_token = (
                    self._early_voice_steady_decay_end_token_override
                    if self._early_voice_steady_decay_end_token_override is not None
                    else cfg.early_voice_steady_decay_end_token
                )
            self.slot4_coact_slot2_scale = (
                self._slot4_coact_slot2_scale_override
                if self._slot4_coact_slot2_scale_override is not None
                else float(cfg.slot4_coact_slot2_scale)
            )
            self.slot4_coact_early_voice_scale = (
                self._slot4_coact_early_voice_scale_override
                if self._slot4_coact_early_voice_scale_override is not None
                else float(cfg.slot4_coact_early_voice_scale)
            )
            if cfg.anti_warmth_bank is not None:
                self._anti_warmth_bank = copy.deepcopy(cfg.anti_warmth_bank)
                self.anti_warmth_enabled = (
                    False if self._no_anti_warmth_override else bool(cfg.anti_warmth_enabled)
                )
                self.anti_warmth_gamma = (
                    self._anti_warmth_gamma_override
                    if self._anti_warmth_gamma_override is not None
                    else float(cfg.anti_warmth_gamma)
                )
            if cfg.gearbox is not None:
                self._gearbox_cfg = copy.deepcopy(cfg.gearbox)
                self.gearbox_preset = None
                self.gearbox_enabled = (
                    False if self._no_gearbox_override else bool(cfg.gearbox_enabled)
                )
                self.gearbox_lang = (
                    self._gearbox_lang_override
                    if self._gearbox_lang_override is not None
                    else cfg.gearbox_lang_override
                )
                if not self._gearbox_fade_overridden and cfg.gearbox_fade_schedule_override is not None:
                    self.gearbox_fade_start = cfg.gearbox_fade_schedule_override.fade_start_step
                    self._gearbox_fade_overridden = True
                self.gearbox_require_chat_turn = cfg.gearbox_require_chat_turn
            if cfg.concept_atlas is not None:
                self._concept_atlas_cfg = copy.deepcopy(cfg.concept_atlas)
                self.concept_atlas_enabled = (
                    False if self._no_concepts_override else bool(cfg.concept_atlas_enabled)
                )
                self.concept_stage = (
                    self._concept_stage_override
                    if self._concept_stage_override is not None
                    else cfg.concept_stage
                )
                self.concept_persona = (
                    self._concept_persona_override
                    if self._concept_persona_override is not None
                    else cfg.concept_persona
                )
                self.concept_router_mode = (
                    self._concept_router_mode_override
                    if self._concept_router_mode_override is not None
                    else cfg.concept_router_mode
                )
                self.concept_1hop_mode = (
                    self._concept_1hop_mode_override
                    if self._concept_1hop_mode_override is not None
                    else cfg.concept_1hop_mode
                )
                self.concept_max_active = cfg.concept_max_active
                self.concept_max_tokens = cfg.concept_max_tokens
            if cfg.faceted_concepts is not None:
                self._faceted_concepts_cfg = copy.deepcopy(cfg.faceted_concepts)
                self.faceted_concepts_enabled = (
                    False
                    if self._no_faceted_concepts_override
                    else bool(cfg.faceted_concepts_enabled)
                )
                if cfg.concept_atlas is None:
                    self.concept_stage = (
                        self._concept_stage_override
                        if self._concept_stage_override is not None
                        else cfg.concept_stage
                    )
                self.concept_top_k = (
                    self._concept_top_k_override
                    if self._concept_top_k_override is not None
                    else cfg.concept_top_k_override
                )
            elif cfg.concept_atlas is None and cfg.capsule_pack is not None:
                self.concept_stage = (
                    self._concept_stage_override
                    if self._concept_stage_override is not None
                    else cfg.concept_stage
                )
                self.concept_persona = (
                    self._concept_persona_override
                    if self._concept_persona_override is not None
                    else cfg.concept_persona
                )
            eff_s0 = (
                self._warmth_override
                if self._warmth_override is not None
                else float(cfg.warmth_state_s)
            )
            eff_gamma = (
                self._warmth_gamma_override
                if self._warmth_gamma_override is not None
                else float(cfg.warmth_gamma)
            )
            eff_auto = (
                False
                if self._no_auto_warmth_override
                else bool(cfg.warmth_auto_trigger)
            )
            self.plasticity = DynamicThresholdPlasticityController(
                s_0=eff_s0,
                gamma=eff_gamma,
                auto_trigger=eff_auto,
                trigger_threshold=float(cfg.warmth_trigger_threshold),
                shock_gain=float(cfg.warmth_shock_gain),
            )

        # Default to smooth full-response output on v2.0/v2.1/v2.2 (prevents repetition collapse)
        if not self._step_mode_user_toggled:
            self.step_mode = False

        if not self.quiet:
            print(self.format_cartridge_info(), flush=True)

        self._warn_if_valuetree_ab7_with_1p_preset()

        return cfg

    def add_bridge(self, bridge_or_path: Union[str, SynapticBridgeItem]) -> SynapticBridgeItem:
        """Mount (or replace by `bridge_id`) a Slot 5 `SynapticBridgeItem` onto the active Cartridge."""
        validate_v2_1_precision(self.precision)
        if self.model_path and self.model_path != "in-memory-model":
            validate_v2_1_precision(self.model_path)
        _check_loaded_model_not_4bit(self.model)

        if isinstance(bridge_or_path, SynapticBridgeItem):
            item = copy.deepcopy(bridge_or_path)
        else:
            item = load_synaptic_bridge_safetensors(str(bridge_or_path))

        if self.cartridge is None:
            base_cfg = CartridgeRuntimeConfig(
                name="BridgeOnly",
                version="2.0",
                base_model=self.model_path if self.model_path != "in-memory-model" else "",
                clamp_mode="group_b_threshold_band",
                bridges=[item],
                bridges_enabled=self.bridges_enabled,
                bridge_coeff=self.bridge_coeff,
            )
            self.load_cartridge(base_cfg, use_cartridge_defaults=False)
            return item

        for i, existing in enumerate(self.cartridge.bridges):
            if existing.bridge_id == item.bridge_id:
                self.cartridge.bridges[i] = item
                return item
        self.cartridge.bridges.append(item)
        return item

    def remove_bridge(self, bridge_id: str) -> bool:
        """Remove a mounted bridge by `bridge_id`. Returns True if found and removed."""
        if self.cartridge is None:
            return False
        target = str(bridge_id).strip()
        for i, b in enumerate(self.cartridge.bridges):
            if b.bridge_id == target:
                self.cartridge.bridges.pop(i)
                return True
        return False

    def set_bridge_enabled(
        self, bridge_id: Optional[str] = None, enabled: bool = True
    ) -> None:
        """Enable or disable all bridges (`bridge_id=None`) or a specific bridge by ID."""
        if bridge_id is None:
            self.bridges_enabled = bool(enabled)
            return
        if self.cartridge is None:
            raise ValueError("Cannot toggle specific bridge when no Cartridge is loaded.")
        target = str(bridge_id).strip()
        for b in self.cartridge.bridges:
            if b.bridge_id == target:
                b.enabled = bool(enabled)
                return
        raise KeyError(f"Bridge '{target}' not found in active Cartridge.")

    def reset_bridge_state(self) -> None:
        """Reset transient per-turn bridge state and telemetry on the backend."""
        self.backend.reset_bridge_state()

    def get_last_bridge_telemetry(self) -> Dict[str, Dict[str, Any]]:
        """Return bridge telemetry from the most recent generation or active session."""
        return self.backend.get_last_bridge_telemetry()

    def mount_gearbox(
        self, path_or_cfg: Union[str, GearboxRuntimeConfig]
    ) -> GearboxRuntimeConfig:
        """Mount (or replace) the Gearbox v2 Turn-Local Ephemeral Clutch from file/dir or config."""
        validate_v2_1_precision(self.precision)
        if self.model_path and self.model_path != "in-memory-model":
            validate_v2_1_precision(self.model_path)
        _check_loaded_model_not_4bit(self.model)

        if isinstance(path_or_cfg, GearboxRuntimeConfig):
            cfg = copy.deepcopy(path_or_cfg)
        else:
            cfg = load_gearbox_v2_safetensors(str(path_or_cfg))
        self._gearbox_cfg = cfg
        self.gearbox_preset = None
        return cfg

    def unmount_gearbox(self) -> None:
        """Unmount the Gearbox v2 Turn-Local Ephemeral Clutch."""
        self._gearbox_cfg = None
        self.gearbox_preset = None
        if self.cartridge is not None:
            self.cartridge.gearbox = None
        self.backend.reset_gearbox_state()

    def _resolve_active_model_hint(self, config_path: Optional[str] = None) -> str:
        eff_cfg = config_path or self._config_path
        if self.model_path and self.model_path != "in-memory-model":
            return self.model_path
        if self._base_model_hint:
            return self._base_model_hint
        if self.cartridge is not None and self.cartridge.base_model:
            return self.cartridge.base_model
        if self._gearbox_cfg is not None and self._gearbox_cfg.model_repo:
            return self._gearbox_cfg.model_repo
        return _infer_default_model_hint_from_config(eff_cfg)

    def _list_available_gearbox_presets(self, config_path: Optional[str] = None) -> List[str]:
        eff_cfg = config_path or self._config_path
        _repo_root, resolved_cfg_path = _resolve_pipeline_config_path(eff_cfg)
        if os.path.isfile(resolved_cfg_path):
            try:
                cfg = load_pipeline_config(resolved_cfg_path)
                chassis_cfg = cfg.get("chassis") if isinstance(cfg, Mapping) else None
                presets_by_model = (
                    chassis_cfg.get("gearbox_presets_by_model")
                    if isinstance(chassis_cfg, Mapping)
                    else None
                )
                if isinstance(presets_by_model, Mapping) and presets_by_model:
                    model_hint = self._resolve_active_model_hint(eff_cfg)
                    matched = _match_model_stem_in_mapping(model_hint, presets_by_model)
                    if matched is not None and isinstance(matched[1], Mapping):
                        return [str(k).strip().lower() for k in matched[1].keys()]
            except Exception:
                pass
        return list(GEARBOX_PERSON_PRESETS)

    def _cartridge_has_active_valuetree_ab7(self) -> bool:
        if self.cartridge is None:
            return False
        if self.cartridge.slot3_attitude_bank is not None and self.slot3_enabled:
            return True
        if not self.cartridge.attitude_pack_enabled:
            return False

        manifest_att = (
            self.cartridge.manifest.get("attitude")
            if isinstance(self.cartridge.manifest, Mapping)
            and isinstance(self.cartridge.manifest.get("attitude"), Mapping)
            else None
        )
        for att_dict in (self.cartridge.attitude_meta, manifest_att):
            if isinstance(att_dict, Mapping) and att_dict.get("enabled") is False:
                return False

        att_pack = self.cartridge.attitude_pack
        if att_pack is not None and getattr(att_pack, "compiled", False):
            return True

        _ab7_keys = (
            "mode",
            "type",
            "variant",
            "preset",
            "profile",
            "recipe",
            "steering_mode",
        )
        for att_dict in (self.cartridge.attitude_meta, manifest_att):
            if not isinstance(att_dict, Mapping):
                continue
            for key in _ab7_keys:
                raw_val = att_dict.get(key)
                if raw_val is None:
                    continue
                norm_val = str(raw_val).strip().lower()
                if "ab7" in norm_val or "valuetree" in norm_val or "value_tree" in norm_val:
                    return True
        return False

    def _warn_if_valuetree_ab7_with_1p_preset(self) -> None:
        if not self.gearbox_preset or not self.gearbox_preset.startswith("1p_"):
            return
        if not self._cartridge_has_active_valuetree_ab7():
            return
        print(
            f"{Colors.WARNING}Warning: Gearbox preset '{self.gearbox_preset}' is mounted alongside an active "
            f"ValueTree ab7 Slot 3 attitude cartridge; default '0p_format' is recommended for "
            f"moral-stance cohabitation.{Colors.ENDC}",
            flush=True,
        )

    def select_gearbox_preset(
        self,
        preset_name: str,
        config_path: Optional[str] = None,
    ) -> GearboxRuntimeConfig:
        """
        Hot-swap the single active Gearbox v2 clutch to a named person preset from
        `chassis.gearbox_presets_by_model`, unloading prior weights and resetting backend state.
        """
        eff_cfg_path = config_path or self._config_path
        model_hint = self._resolve_active_model_hint(eff_cfg_path)
        preset_path = _resolve_chassis_gearbox_preset_path(
            model_hint,
            preset_name,
            config_path=eff_cfg_path,
        )
        new_cfg = load_gearbox_v2_safetensors(preset_path)
        self.unmount_gearbox()
        mounted = self.mount_gearbox(new_cfg)
        self.gearbox_preset = str(preset_name).strip().lower()
        self._warn_if_valuetree_ab7_with_1p_preset()
        return mounted

    def set_gearbox_enabled(self, enabled: bool) -> None:
        """Enable or disable Gearbox v2 Turn-Local Ephemeral Clutch."""
        self.gearbox_enabled = bool(enabled)
        if not self.gearbox_enabled:
            self.backend.reset_gearbox_state()

    def set_gearbox_lang(self, lang: Optional[str]) -> None:
        """Override (`zh | en | ja | fr`) or reset to auto (`None`) Gearbox v2 language routing."""
        if lang is None or not str(lang).strip() or str(lang).strip().lower() == "auto":
            self.gearbox_lang = None
            return
        l_norm = str(lang).strip().lower()
        gb = self._gearbox_cfg or (self.cartridge.gearbox if self.cartridge is not None else None)
        valid_langs = set(gb.langs) if gb is not None else set(SUPPORTED_GEARBOX_LANGS)
        if l_norm not in valid_langs:
            raise ValueError(
                f"Unsupported Gearbox language '{l_norm}'; expected one of {sorted(valid_langs)}."
            )
        self.gearbox_lang = l_norm

    def set_gearbox_fade_start(self, fade_start_step: Optional[int]) -> None:
        """Override decode step at which additive mask fade begins (`None` disables fade)."""
        if fade_start_step is not None:
            fs = int(fade_start_step)
            if fs < 0:
                raise ValueError(f"gearbox_fade_start must be >= 0 or None, got {fade_start_step}.")
            self.gearbox_fade_start = fs
        else:
            self.gearbox_fade_start = None
        self._gearbox_fade_overridden = True

    def reset_gearbox_fade_start(self) -> None:
        """Restore Gearbox v2 fade schedule to the mounted artifact's default."""
        self.gearbox_fade_start = None
        self._gearbox_fade_overridden = False

    def get_last_gearbox_telemetry(self) -> Dict[str, Any]:
        """Return Gearbox v2 telemetry from the most recent generation or active session."""
        return self.backend.get_last_gearbox_telemetry()

    def mount_early_voice(
        self, path_or_bank: Union[str, EarlyVoiceProjectorBank]
    ) -> EarlyVoiceProjectorBank:
        """Mount (or replace) an optional #054 EarlyVoiceProjectorBank."""
        validate_v2_1_precision(self.precision)
        if self.model_path and self.model_path != "in-memory-model":
            validate_v2_1_precision(self.model_path)
        _check_loaded_model_not_4bit(self.model)

        if isinstance(path_or_bank, EarlyVoiceProjectorBank):
            bank = copy.deepcopy(path_or_bank)
        else:
            bank = EarlyVoiceProjectorBank.load_safetensors(str(path_or_bank))
        self._early_voice_bank = bank
        self.early_voice_enabled = not self._no_early_voice_override
        return bank

    def unmount_early_voice(self) -> None:
        """Unmount the EarlyVoiceProjectorBank."""
        self._early_voice_bank = None
        self.early_voice_enabled = False
        if self.cartridge is not None:
            self.cartridge.early_voice_bank = None

    def mount_anti_warmth(
        self, path_or_bank: Union[str, AntiWarmthShellBank]
    ) -> AntiWarmthShellBank:
        """Mount (or replace) an optional #054 AntiWarmthShellBank."""
        validate_v2_1_precision(self.precision)
        if self.model_path and self.model_path != "in-memory-model":
            validate_v2_1_precision(self.model_path)
        _check_loaded_model_not_4bit(self.model)

        if isinstance(path_or_bank, AntiWarmthShellBank):
            bank = copy.deepcopy(path_or_bank)
        else:
            bank = AntiWarmthShellBank.load_safetensors(str(path_or_bank))
        self._anti_warmth_bank = bank
        self.anti_warmth_enabled = not self._no_anti_warmth_override
        return bank

    def unmount_anti_warmth(self) -> None:
        """Unmount the AntiWarmthShellBank."""
        self._anti_warmth_bank = None
        self.anti_warmth_enabled = False
        if self.cartridge is not None:
            self.cartridge.anti_warmth_bank = None

    def get_last_early_voice_telemetry(self) -> Dict[str, Any]:
        """Return EarlyVoiceProjectorHook telemetry from the most recent generation."""
        if hasattr(self.backend, "get_last_early_voice_telemetry"):
            return self.backend.get_last_early_voice_telemetry()
        return default_early_voice_telemetry(enabled=False)

    def get_last_anti_warmth_telemetry(self) -> Dict[str, Any]:
        """Return AntiWarmthShellHook telemetry from the most recent generation."""
        if hasattr(self.backend, "get_last_anti_warmth_telemetry"):
            return self.backend.get_last_anti_warmth_telemetry()
        return default_anti_warmth_telemetry(enabled=False)

    def gearbox_active(self) -> bool:
        """Return True if a Gearbox v2 clutch is mounted and enabled."""
        gb_cfg = self._gearbox_cfg or (self.cartridge.gearbox if self.cartridge is not None else None)
        return bool(gb_cfg is not None and self.gearbox_enabled)

    def _active_concept_atlas(self) -> Optional[ConceptAtlasV2Config]:
        if self._concept_atlas_cfg is not None:
            return self._concept_atlas_cfg
        if self.cartridge is not None and self.cartridge.concept_atlas is not None:
            return self.cartridge.concept_atlas
        return None

    def _active_faceted_concepts(self) -> Optional[FacetedConceptConfig]:
        if self._faceted_concepts_cfg is not None:
            return self._faceted_concepts_cfg
        if self.cartridge is not None and self.cartridge.faceted_concepts is not None:
            return self.cartridge.faceted_concepts
        return None

    def mount_concept_atlas(
        self,
        path_or_paths: Union[
            str,
            os.PathLike,
            ConceptAtlasV2Config,
            Sequence[Union[str, os.PathLike, ConceptAtlasV2Config]],
        ],
    ) -> ConceptAtlasV2Config:
        """Mount (or merge & replace) one or more Slot 4 ConceptAtlasV2Config assets."""
        validate_v2_1_precision(self.precision)
        if self.model_path and self.model_path != "in-memory-model":
            validate_v2_1_precision(self.model_path)
        _check_loaded_model_not_4bit(self.model)

        cfg = _load_and_merge_concept_atlases(path_or_paths)
        self._concept_atlas_cfg = cfg
        if hasattr(self.backend, "reset_concept_atlas_state"):
            self.backend.reset_concept_atlas_state()
        return cfg

    def unmount_concept_atlas(self) -> None:
        """Unmount the Slot 4 ConceptAtlas v2 engine and clear focus state."""
        self._concept_atlas_cfg = None
        if self.cartridge is not None:
            self.cartridge.concept_atlas = None
        if hasattr(self.backend, "reset_concept_atlas_state"):
            self.backend.reset_concept_atlas_state()

    def set_concepts_enabled(self, enabled: bool) -> None:
        """Unified toggle enabling or disabling Slot 4 Concepts (Atlas v2 and legacy Faceted)."""
        flag = bool(enabled)
        self.concept_atlas_enabled = flag
        self.faceted_concepts_enabled = flag
        if not flag:
            if hasattr(self.backend, "reset_concept_atlas_state"):
                self.backend.reset_concept_atlas_state()
            else:
                self.backend.reset_faceted_concept_state()

    def set_concept_persona(self, persona_id: Optional[str]) -> None:
        """Set active Slot 4 subjective perspective persona (`str`) or `None` (objective only)."""
        if persona_id is None:
            self.concept_persona = None
            return
        cleaned = str(persona_id).strip()
        if not cleaned or cleaned.lower() in ("none", "off", "default"):
            self.concept_persona = None
            return
        self.concept_persona = cleaned

    def set_concept_router(self, mode: Optional[str]) -> None:
        """Override Slot 4 Concepts v2 router mode or reset to atlas default (`None`)."""
        if mode is None:
            self.concept_router_mode = None
            return
        cleaned = str(mode).strip()
        if not cleaned or cleaned.lower() in ("default", "auto", "none"):
            self.concept_router_mode = None
            return
        if cleaned not in LEGAL_CONCEPT_V2_ROUTER_MODES:
            raise ValueError(
                f"Illegal concept_router_mode '{cleaned}'; expected one of {LEGAL_CONCEPT_V2_ROUTER_MODES}."
            )
        self.concept_router_mode = cleaned

    def set_concept_1hop(self, mode: Optional[str]) -> None:
        """Override Slot 4 Concepts v2 1-hop mode or reset to atlas default (`None`)."""
        if mode is None:
            self.concept_1hop_mode = None
            return
        cleaned = str(mode).strip()
        if not cleaned or cleaned.lower() in ("default", "auto", "none"):
            self.concept_1hop_mode = None
            return
        if cleaned not in LEGAL_CONCEPT_V2_ONE_HOP_MODES:
            raise ValueError(
                f"Illegal concept_1hop_mode '{cleaned}'; expected one of {LEGAL_CONCEPT_V2_ONE_HOP_MODES}."
            )
        self.concept_1hop_mode = cleaned

    def get_last_concept_atlas_telemetry(self) -> Dict[str, Any]:
        """Return Slot 4 ConceptAtlas v2 telemetry from the most recent generation or active session."""
        if hasattr(self.backend, "get_last_concept_atlas_telemetry"):
            return self.backend.get_last_concept_atlas_telemetry()
        return default_concept_atlas_telemetry(enabled=False)

    def format_concept_explain_panel(
        self, telemetry: Optional[Mapping[str, Any]] = None
    ) -> str:
        """Format live provenance panel for `/concepts explain` from the latest ConceptAtlas v2 turn."""
        raw = telemetry if telemetry is not None else self.get_last_concept_atlas_telemetry()
        tel: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        nested_tel = tel.get("telemetry") if isinstance(tel.get("telemetry"), Mapping) else {}
        explain_map = tel.get("explain") if isinstance(tel.get("explain"), Mapping) else {}
        abs_audit = (
            tel.get("absorption_audit")
            if isinstance(tel.get("absorption_audit"), Mapping)
            else (
                explain_map.get("absorption_audit")
                if isinstance(explain_map.get("absorption_audit"), Mapping)
                else {}
            )
        )
        focus_audit = (
            tel.get("focus_audit")
            if isinstance(tel.get("focus_audit"), Mapping)
            else (
                explain_map.get("focus_audit")
                if isinstance(explain_map.get("focus_audit"), Mapping)
                else {}
            )
        )

        def _pick(key: str, default: Any) -> Any:
            for src in (tel, nested_tel, explain_map):
                if key in src and src[key] is not None:
                    return src[key]
            return default

        atlas_cfg = self._active_concept_atlas()
        default_max_tok = (
            self.concept_max_tokens
            if self.concept_max_tokens is not None
            else (
                int(atlas_cfg.absorption_policy.max_total_capsule_tokens)
                if atlas_cfg is not None
                else 240
            )
        )
        world_prob = float(_pick("world_prob", 0.0))
        sim_deadzone = float(_pick("sim_deadzone", 0.0))
        router_mode = str(
            _pick(
                "router_mode",
                self.concept_router_mode
                or (atlas_cfg.default_router_mode if atlas_cfg is not None else "dual_mood_centered"),
            )
            or "dual_mood_centered"
        )
        one_hop_mode = str(
            _pick(
                "one_hop_mode",
                self.concept_1hop_mode
                or (atlas_cfg.one_hop_policy.mode if atlas_cfg is not None else "semantic_gated_1hop"),
            )
            or "semantic_gated_1hop"
        )
        matched_terms = list(_pick("matched_terms", []))
        pool_ids = list(_pick("pool_ids", []))
        co_pulled_ids = list(_pick("co_pulled_ids", []))
        title_boosted_ids = list(_pick("title_exact_boosted_ids", []))
        idf_boosted_ids = list(_pick("idf_boosted_ids", []))
        overridden_obj = list(
            _pick("overridden_objective_ids", abs_audit.get("overridden_objective_ids", []))
        )
        suppressed_ov = list(
            _pick("suppressed_overview_ids", abs_audit.get("suppressed_overview_ids", []))
        )
        absorbed_child = list(
            _pick("absorbed_child_ids", abs_audit.get("absorbed_child_ids", []))
        )
        absorbed_dup = list(
            _pick("absorbed_duplicate_ids", abs_audit.get("absorbed_duplicate_ids", []))
        )
        mmr_coverage_exempt_ids = list(
            _pick("mmr_coverage_exempt_ids", abs_audit.get("mmr_coverage_exempt_ids", []))
        )
        primary_ids = list(_pick("selected_primary_ids", []))
        followed_1hop = list(_pick("followed_1hop_ids", []))
        final_ids = list(_pick("final_capsule_ids", []))
        focus_slots = _pick("focus_slots", focus_audit.get("slot_salience", {}))
        focus_action = str(_pick("focus_action", focus_audit.get("action", "idle")))
        cap_tokens = int(_pick("capsule_num_tokens", _pick("capsule_tokens", 0)))
        max_tokens = int(_pick("max_total_capsule_tokens", default_max_tok))
        latency_ms = float(_pick("latency_ms", 0.0))
        capsule_active = bool(_pick("capsule_active", False))
        short_circuited = bool(_pick("short_circuited", not capsule_active))
        short_reason = str(_pick("short_circuit_reason", ""))
        cap_text = str(_pick("capsule_text", ""))

        lines = [
            f"[ConceptAtlas v2.4 Provenance | router={router_mode} | 1hop={one_hop_mode}]",
            f"  - Gate       : world_prob={world_prob:.4f} | sim_deadzone={sim_deadzone:.4f} | latency_ms={latency_ms:.3f}",
            f"  - Retrieval  : matched_terms={matched_terms} | pool_ids={pool_ids}",
            (
                f"  - Boost/Pull : co_pulled_ids={co_pulled_ids} | "
                f"title_exact_boosted_ids={title_boosted_ids} | "
                f"idf_boosted_ids={idf_boosted_ids}"
            ),
            (
                f"  - Absorption : overridden_objective_ids={overridden_obj} | "
                f"suppressed_overview_ids={suppressed_ov} | "
                f"absorbed_child_ids={absorbed_child} | "
                f"absorbed_duplicate_ids={absorbed_dup} | "
                f"mmr_coverage_exempt_ids={mmr_coverage_exempt_ids}"
            ),
            f"  - Selection  : primary_ids={primary_ids} | followed_1hop_ids={followed_1hop} | final_ids={final_ids}",
            f"  - Focus/Tok  : focus_slots={focus_slots} (action={focus_action}) | tokens={cap_tokens}/{max_tokens}",
        ]
        if not capsule_active or short_circuited:
            lines.append(
                f"  - Status     : DORMANT (short_circuit_reason={short_reason or 'no_active_capsules'})"
            )
        else:
            lines.append(f"  - Status     : ACTIVE | capsule_text={cap_text!r}")
        return "\n".join(lines)

    def mount_faceted_concepts(
        self, path_or_cfg: Union[str, FacetedConceptConfig]
    ) -> FacetedConceptConfig:
        """Mount (or replace) a Slot 4 Compound Concept Prism Pack from file/dir or config."""
        validate_v2_1_precision(self.precision)
        if self.model_path and self.model_path != "in-memory-model":
            validate_v2_1_precision(self.model_path)
        _check_loaded_model_not_4bit(self.model)

        if isinstance(path_or_cfg, FacetedConceptConfig):
            cfg = copy.deepcopy(path_or_cfg)
        else:
            cfg = load_faceted_concepts_safetensors(str(path_or_cfg))
        self._faceted_concepts_cfg = cfg
        return cfg

    def unmount_faceted_concepts(self) -> None:
        """Unmount the Slot 4 Compound Concept Prism Pack."""
        self._faceted_concepts_cfg = None
        if self.cartridge is not None:
            self.cartridge.faceted_concepts = None
        self.backend.reset_faceted_concept_state()

    def set_faceted_concepts_enabled(self, enabled: bool) -> None:
        """Enable or disable Slot 4 Compound Concept Prism & Micro-Capsules."""
        self.faceted_concepts_enabled = bool(enabled)
        if not self.faceted_concepts_enabled:
            self.backend.reset_faceted_concept_state()

    def set_concept_stage(self, stage: Optional[int]) -> None:
        """Set timeline stage filter (`int >= 0` for Concepts v2, `int >= 1` for legacy faceted-only) or `None`."""
        if stage is not None:
            s = int(stage)
            exclusively_legacy = (
                self._active_faceted_concepts() is not None
                and self._active_concept_atlas() is None
                and (self.cartridge is None or self.cartridge.capsule_pack is None)
            )
            min_allowed = 1 if exclusively_legacy else 0
            if s < min_allowed:
                raise ValueError(
                    f"concept_stage must be >= {min_allowed} or None, got {stage}."
                )
            self.concept_stage = s
        else:
            self.concept_stage = None

    def set_concept_top_k(self, top_k: Optional[int]) -> None:
        """Override Slot 4 winning facet `top_k` (`int >= 1`) or `None` (pack default)."""
        if top_k is not None:
            k = int(top_k)
            if k < 1:
                raise ValueError(f"concept_top_k must be >= 1 or None, got {top_k}.")
            self.concept_top_k = k
        else:
            self.concept_top_k = None

    def get_last_faceted_concept_telemetry(self) -> Dict[str, Any]:
        """Return Slot 4 Faceted Concept telemetry from the most recent generation or active session."""
        return self.backend.get_last_faceted_concept_telemetry()

    def reset_turn(
        self,
        *,
        isolation: Optional[TurnProbeIsolationSpec] = None,
        token_ids: Optional[Sequence[int]] = None,
    ) -> None:
        """Synchronously reset per-turn Slot 2, Slot 3, cohabitation, and bridge states on the backend."""
        if hasattr(self.backend, "reset_turn"):
            self.backend.reset_turn(isolation=isolation, token_ids=token_ids)

    def get_last_slot2_telemetry(self) -> Dict[str, Any]:
        """Return Slot 2 multi-topic cognition telemetry from the most recent generation or active session."""
        if hasattr(self.backend, "get_last_slot2_telemetry"):
            return self.backend.get_last_slot2_telemetry()
        return {"enabled": False}

    def get_last_slot3_telemetry(self) -> Dict[str, Any]:
        """Return Slot 3 ValueForest + Token-0 telemetry from the most recent generation or active session."""
        if hasattr(self.backend, "get_last_slot3_telemetry"):
            return self.backend.get_last_slot3_telemetry()
        return {"enabled": False}

    def get_last_cohab_telemetry(self) -> Dict[str, Any]:
        """Return Slot 2 × Slot 3 cohabitation telemetry (slot2, slot3, joint_delta, dynamic_ortho)."""
        if hasattr(self.backend, "get_last_cohab_telemetry"):
            return self.backend.get_last_cohab_telemetry()
        return {
            "enabled": False,
            "shared_layers": [],
            "parallel_clean_readout": False,
            "dynamic_ortho_mode": None,
            "slot2": self.get_last_slot2_telemetry(),
            "slot3": self.get_last_slot3_telemetry(),
            "joint_delta": {
                "total_calls": 0,
                "total_cap_hits": 0,
                "max_raw_ratio": 0.0,
                "max_effective_ratio": 0.0,
                "per_layer": {},
            },
            "dynamic_ortho": {
                "total_calls": 0,
                "s2_active_tokens": 0,
                "coactive_tokens": 0,
                "dormant_s3_tokens": 0,
                "max_abs_cos_before": 0.0,
                "max_abs_cos_after": 0.0,
                "min_retention_ratio": 1.0,
                "mean_retention_ratio": 1.0,
                "per_layer": {},
            },
        }

    def set_slot2_enabled(self, enabled: bool) -> None:
        """Enable or disable Slot 2 multi-topic cognition at runtime."""
        self.slot2_enabled = bool(enabled)

    def set_slot3_enabled(self, enabled: bool) -> None:
        """Enable or disable Slot 3 ValueForest attitude at runtime."""
        self.slot3_enabled = bool(enabled)

    def set_slot2_coeff(self, coeff: float) -> None:
        """Override Slot 2 multi-topic cognition scaling coefficient."""
        self.slot2_coeff = float(coeff)

    def set_slot3_coeff(self, coeff: float) -> None:
        """Override Slot 3 ValueForest attitude scaling coefficient."""
        self.slot3_coeff = float(coeff)

    def set_cohab_mode(self, mode: str) -> Optional[CartridgeRuntimeConfig]:
        """Set Slot 2 × Slot 3 cohabitation mode (`mode_a` | `mode_b`) and reconcile active banks."""
        mode_norm = str(mode or "").strip().lower()
        if mode_norm not in LEGAL_COHAB_MODES:
            raise ValueError(
                f"Unsupported cohab_mode '{mode}'. Expected one of {LEGAL_COHAB_MODES}."
            )
        self.cohab_mode = mode_norm
        if (
            self.cartridge is not None
            and self.cartridge.slot2_cognition_bank is not None
            and self.cartridge.slot3_attitude_bank is not None
        ):
            composed = compose_cartridges(self.cartridge, cohab_mode=mode_norm)
            return self.load_cartridge(composed, use_cartridge_defaults=False)
        return self.cartridge

    def swap_slot(
        self,
        slot: str,
        donor_cartridge_dir: Union[str, CartridgeRuntimeConfig],
    ) -> CartridgeRuntimeConfig:
        """
        Hot-swap a single Cartridge slot (`style`, `cognition`, `attitude`, `concept`,
        `logic`, or `bridges`) at runtime. Automatically applies Mode A orthogonalization
        when mixing Slot 2 (`Slot2CognitionBank`) and Slot 3 (`MultiLayerValueTreeBank`)
        with shared layers.
        """
        if self.cartridge is None:
            raise ValueError("Cannot swap_slot when no base cartridge is loaded.")
        slot_norm = (slot or "").strip().lower()
        valid_slots = ("style", "cognition", "attitude", "concept", "logic", "bridges")
        if slot_norm not in valid_slots:
            raise ValueError(
                f"Unsupported slot '{slot}'. Expected one of {valid_slots}."
            )
        composed = compose_cartridges(
            self.cartridge,
            cohab_mode=self.cohab_mode,
            **{f"{slot_norm}_from": donor_cartridge_dir},
        )
        return self.load_cartridge(composed)

    def _format_gearbox_line(self) -> str:
        gb_cfg = self._gearbox_cfg or (self.cartridge.gearbox if self.cartridge is not None else None)
        if gb_cfg is None:
            return "  - Gearbox v2        : None"
        fade_step = (
            self.gearbox_fade_start
            if self._gearbox_fade_overridden
            else gb_cfg.fade_schedule.fade_start_step
        )
        lang_str = self.gearbox_lang or "auto"
        preset_part = f"preset={self.gearbox_preset}, " if self.gearbox_preset else ""
        return (
            f"  - Gearbox v2        : {gb_cfg.gearbox_id} ({gb_cfg.format_id}, "
            f"{preset_part}"
            f"objective={gb_cfg.clutch_objective}, "
            f"langs={gb_cfg.langs}, clutch={gb_cfg.available_gears()[0]}, "
            f"enabled={self.gearbox_enabled}, lang={lang_str}, fade_start={fade_step})"
        )

    def _format_slot2_line(self) -> Optional[str]:
        if self.cartridge is None or self.cartridge.slot2_cognition_bank is None:
            return None
        b = self.cartridge.slot2_cognition_bank
        cg_mode = getattr(b, "chat_gate_mode", "user_span_causal_mean_latch")
        return (
            f"  - Slot 2 Cognition  : multi-topic ({b.persona_id}, layers={list(b.layers)}, "
            f"clusters={int(b.num_clusters)}, router={b.router_mode}, gate={b.gate_mode}, "
            f"chat_gate={cg_mode}, enabled={self.slot2_enabled}, coeff={self.slot2_coeff})"
        )

    def _format_slot3_line(self) -> Optional[str]:
        if self.cartridge is None:
            return None
        if self.cartridge.slot3_attitude_bank is not None:
            b = self.cartridge.slot3_attitude_bank
            eff_lead = (
                self.cartridge.slot3_lead_anti_spec
                if self.cartridge.slot3_lead_anti_spec is not None
                else b.lead_anti_spec
            )
            if eff_lead is not None:
                t0 = "ON" if bool(eff_lead.include_prefill_last_token) else "OFF"
                lead_str = f"ON(Token-0={t0}, k={int(eff_lead.lead_window_tokens)})"
            else:
                lead_str = "OFF(Token-0=OFF)"
            return (
                f"  - Slot 3 Attitude   : ValueForest ({b.persona_id}, "
                f"probe_layers={list(b.probe_layers)}, steer_layers={list(b.steer_layers)}, "
                f"clusters={int(b.num_clusters)}, lead_anti={lead_str}, "
                f"enabled={self.slot3_enabled}, coeff={self.slot3_coeff})"
            )
        if self.cartridge.attitude_pack is not None:
            ap = self.cartridge.attitude_pack
            return (
                f"  - Slot 3 Attitude   : data_pack ({ap.pack_id}, "
                f"pairs={len(ap.pairs)}, compiled={bool(ap.compiled)})"
            )
        return None

    def _format_cohab_line(self) -> Optional[str]:
        if self.cartridge is None or not isinstance(self.cartridge.cohab_contract, Mapping):
            return None
        cc = self.cartridge.cohab_contract
        o_diag = cc.get("ortho_diag") if isinstance(cc.get("ortho_diag"), Mapping) else {}
        strat = cc.get("ortho_strategy") or o_diag.get("strategy") or (
            "none" if cc.get("cohab_mode") == "mode_b" else "static_union"
        )
        dyn_m = cc.get("dynamic_ortho_mode") or (
            "active_delta" if strat == "dynamic_active_delta" else "none"
        )
        pcr = bool(cc.get("parallel_clean_readout", strat == "dynamic_active_delta"))
        return (
            f"  - Cohabitation      : mode={cc.get('cohab_mode', 'mode_a')}, "
            f"strategy={strat}, dyn_ortho={dyn_m}, parallel_clean={pcr}, "
            f"shared_layers={cc.get('shared_layers', [])}, "
            f"slot3_res_scale={cc.get('slot3_res_scale', 1.0)}, "
            f"joint_cap={cc.get('joint_max_delta_ratio', 0.18)}, "
            f"early_cap={cc.get('early_joint_max_delta_ratio')}"
        )

    def _format_concepts_line(self) -> str:
        ca_cfg = self._active_concept_atlas()
        if ca_cfg is not None:
            st_str = str(self.concept_stage) if self.concept_stage is not None else "all"
            p_str = self.concept_persona or "none"
            eff_router = self.concept_router_mode or ca_cfg.default_router_mode
            eff_1hop = self.concept_1hop_mode or ca_cfg.one_hop_policy.mode
            return (
                f"  - ConceptAtlas v2.4 : {ca_cfg.world_id} (capsules={ca_cfg.num_capsules}, "
                f"packs={ca_cfg.source_pack_counts()}, enabled={self.concept_atlas_enabled}, "
                f"stage={st_str}, persona={p_str}, router={eff_router}, 1hop={eff_1hop}, "
                f"fade_start={ca_cfg.fade_schedule.fade_start_step})"
            )
        fc_cfg = self._active_faceted_concepts()
        if fc_cfg is None:
            return "  - Faceted Concepts  : None"
        eff_top_k = self.concept_top_k if self.concept_top_k is not None else fc_cfg.top_k
        st_str = str(self.concept_stage) if self.concept_stage is not None else "all"
        return (
            f"  - Faceted Concepts  : {fc_cfg.pack_id} (entities={len(fc_cfg.entities)}, "
            f"facets={len(fc_cfg.facets)}, enabled={self.faceted_concepts_enabled}, "
            f"stage={st_str}, top_k={eff_top_k}, fade_start={fc_cfg.fade_start_step})"
        )

    def format_cartridge_info(self) -> str:
        """Build human-readable multi-line summary of the active Cartridge & runtime parameters."""
        if self.cartridge is None:
            if (
                self._gearbox_cfg is not None
                or self._concept_atlas_cfg is not None
                or self._faceted_concepts_cfg is not None
            ):
                if self._gearbox_cfg is not None:
                    title = "Gearbox v2"
                elif self._concept_atlas_cfg is not None:
                    title = "ConceptAtlas v2.4"
                else:
                    title = "Faceted Concepts v2.3"
                header = f"{Colors.GREEN}✔ {title} Standalone Active on [{self.backend.name.upper()}]{Colors.ENDC}"
                lines_sa = [header]
                if self._gearbox_cfg is not None:
                    lines_sa.append(self._format_gearbox_line())
                if self._concept_atlas_cfg is not None or self._faceted_concepts_cfg is not None:
                    lines_sa.append(self._format_concepts_line())
                lines_sa.append(
                    f"  - Generation        : max_tokens={self.max_tokens}, temp={self.temp}, "
                    f"output={'Step-by-step' if self.step_mode else 'Full smooth'}"
                )
                return "\n".join(lines_sa)
            return f"{Colors.WARNING}No Cartridge currently loaded (Base Model only).{Colors.ENDC}"

        c = self.cartridge
        lines = [
            f"{Colors.GREEN}✔ Cartridge '{c.name}' (v{c.version}) Loaded on [{self.backend.name.upper()}]{Colors.ENDC}",
            f"  - Base Model Target : {c.base_model or 'unspecified'}",
        ]

        if c.layer_slices:
            slot_descs: List[str] = []
            for l_idx in sorted(c.layer_slices.keys()):
                for sl in c.layer_slices[l_idx]:
                    a_pos = c.alpha_pos_by_layer.get(l_idx, sl.alpha_pos)
                    a_neg = c.alpha_neg_by_layer.get(l_idx, sl.alpha_neg)
                    max_r = c.max_delta_ratio_by_layer.get(
                        l_idx, sl.max_delta_ratio if sl.max_delta_ratio is not None else c.max_delta_ratio
                    )
                    slot_descs.append(
                        f"L{l_idx}({sl.role}:+{len(sl.pos_indices)}/-{len(sl.neg_indices)}, "
                        f"{sl.clamp_mode}, a+={a_pos}, a-={a_neg}, cap={max_r})"
                    )
            lines.append(
                f"  - v2.1 SAE Slices   : {'; '.join(slot_descs)} "
                f"[style_coeff={self.style_coeff}, skip_prefix={c.skip_prefix_positions}]"
            )
        elif c.style_type == "sae_soft_clamp" and c.W_enc_slice is not None:
            m_feats = int(c.W_enc_slice.shape[0])
            lines.append(
                f"  - Style Steering    : sae_soft_clamp ({m_feats} SAE features @ layers {self.style_layers}, "
                f"alpha={self.style_coeff}, beta={c.beta}, max_delta_ratio={c.max_delta_ratio}, "
                f"prefill={c.clamp_prefill_mode}, mode={c.clamp_mode})"
            )
        else:
            lines.append("  - Style Steering    : none")

        if c.concept_mode in ("sae_sensitized", "sae_slice"):
            c_slice_layers = sorted(
                l_idx
                for l_idx, sls in c.layer_slices.items()
                for sl in sls
                if sl.role == "concept"
            )
            n_c_pos = sum(
                len(sl.pos_indices)
                for sls in c.layer_slices.values()
                for sl in sls
                if sl.role == "concept"
            )
            lines.append(
                f"  - Concept Steering  : {c.concept_mode} ({n_c_pos} SAE features @ layers "
                f"{c_slice_layers or self.concept_layers}, coeff={self.concept_coeff})"
            )
        elif c.concept_mode == "lexical_match_only":
            lines.append(
                f"  - Concept Steering  : lexical_match_only ({len(c.keyword_patches)} terms @ layers "
                f"{self.concept_layers}, coeff={self.concept_coeff})"
            )
        else:
            lines.append(f"  - Concept Steering  : {c.concept_mode}")

        if self.has_sensitizable_slices() or self.plasticity.s_t > 0.0:
            mean_shift = self._mean_theta_shift()
            lines.append(
                f"  - Plasticity (FFW-v2) : s_t={self.plasticity.s_t:.4f}, "
                f"gamma={self.plasticity.gamma:.2f}, auto_trigger={self.plasticity.auto_trigger}, "
                f"mean_theta_shift=-{mean_shift:.4f}"
            )

        logic_slice_layers = sorted(
            l_idx
            for l_idx, sls in c.layer_slices.items()
            for sl in sls
            if sl.role == "logic"
        )
        if logic_slice_layers:
            n_l_pos = sum(
                len(sl.pos_indices)
                for sls in c.layer_slices.values()
                for sl in sls
                if sl.role == "logic"
            )
            n_l_neg = sum(
                len(sl.neg_indices)
                for sls in c.layer_slices.values()
                for sl in sls
                if sl.role == "logic"
            )
            lines.append(
                f"  - Logic Steering    : sae_slice (+{n_l_pos}/-{n_l_neg} SAE features @ layers "
                f"{logic_slice_layers}, coeff={self.logic_coeff})"
            )

        if c.logic_prompt is not None:
            n_soft = int(c.logic_prompt.shape[0])
            lines.append(
                f"  - Logic Soft Prompt : Active ({n_soft} prefix tokens, coeff={self.logic_coeff})"
            )
        elif not logic_slice_layers:
            lines.append("  - Logic Soft Prompt : None")

        if c.bridges:
            b_descs = [
                f"{b.bridge_id}(L{b.src_layer}->L{b.dst_layer}, "
                f"{'ON' if b.enabled else 'OFF'}, "
                f"k={b.k_a}x{b.k_b}->+{b.num_pos}/-{b.num_neg}, "
                f"dz={b.gate_deadzone:.2f}, kappa={b.sensitization_kappa:.2f})"
                for b in c.bridges
            ]
            lines.append(
                f"  - Synaptic Bridges  : {'; '.join(b_descs)} "
                f"[enabled={self.bridges_enabled}, coeff={self.bridge_coeff}, mode={c.bridges_state_mode}]"
            )
        else:
            lines.append("  - Synaptic Bridges  : None")

        lines.append(self._format_gearbox_line())
        lines.append(self._format_concepts_line())
        s2_line = self._format_slot2_line()
        if s2_line is not None:
            lines.append(s2_line)
        s3_line = self._format_slot3_line()
        if s3_line is not None:
            lines.append(s3_line)
        cohab_line = self._format_cohab_line()
        if cohab_line is not None:
            lines.append(cohab_line)

        lines.append(
            f"  - Generation        : max_tokens={self.max_tokens}, temp={self.temp}, "
            f"output={'Step-by-step' if self.step_mode else 'Full smooth'}"
        )
        return "\n".join(lines)

    def _format_instruct_messages(self, messages: List[Dict[str, str]]) -> str:
        return format_messages_for_tokenizer(
            self.tokenizer,
            messages,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def _build_effective_cartridge(self, concept_text: Optional[str]) -> Optional[CartridgeRuntimeConfig]:
        eff_gearbox = (
            self._gearbox_cfg
            if self._gearbox_cfg is not None
            else (self.cartridge.gearbox if self.cartridge is not None else None)
        )
        eff_early_voice = (
            self._early_voice_bank
            if self._early_voice_bank is not None
            else (self.cartridge.early_voice_bank if self.cartridge is not None else None)
        )
        eff_anti_warmth = (
            self._anti_warmth_bank
            if self._anti_warmth_bank is not None
            else (self.cartridge.anti_warmth_bank if self.cartridge is not None else None)
        )
        eff_atlas = self._active_concept_atlas()
        eff_concepts = self._active_faceted_concepts()
        eff_fade_override: Optional[GearboxFadeSchedule] = None
        if eff_gearbox is not None and self._gearbox_fade_overridden:
            eff_fade_override = GearboxFadeSchedule(
                fade_start_step=self.gearbox_fade_start,
                fade_biases=eff_gearbox.fade_schedule.fade_biases,
            )
        elif self.cartridge is not None:
            eff_fade_override = self.cartridge.gearbox_fade_schedule_override

        if self.cartridge is None:
            has_gearbox = eff_gearbox is not None and self.gearbox_enabled
            has_atlas = eff_atlas is not None and self.concept_atlas_enabled
            has_concepts = eff_concepts is not None and self.faceted_concepts_enabled
            has_ev = eff_early_voice is not None and self.early_voice_enabled
            has_aw = eff_anti_warmth is not None and self.anti_warmth_enabled
            if not has_gearbox and not has_atlas and not has_concepts and not has_ev and not has_aw:
                return None
            return CartridgeRuntimeConfig(
                name=(
                    "GearboxOnly"
                    if has_gearbox
                    else (
                        "ConceptAtlasOnly"
                        if has_atlas
                        else (
                            "FacetedConceptsOnly"
                            if has_concepts
                            else "EarlyVoiceOnly"
                        )
                    )
                ),
                version="2.4" if has_atlas else ("2.3" if has_concepts else "2.2"),
                base_model=self.model_path if self.model_path != "in-memory-model" else "",
                clamp_mode="group_b_threshold_band",
                gearbox=eff_gearbox,
                gearbox_enabled=bool(self.gearbox_enabled),
                gearbox_lang_override=self.gearbox_lang,
                gearbox_fade_schedule_override=eff_fade_override,
                gearbox_require_chat_turn=self.gearbox_require_chat_turn,
                faceted_concepts=eff_concepts,
                faceted_concepts_enabled=bool(self.faceted_concepts_enabled),
                concept_atlas=eff_atlas,
                concept_atlas_enabled=bool(self.concept_atlas_enabled),
                concept_stage=self.concept_stage,
                concept_top_k_override=self.concept_top_k,
                concept_persona=self.concept_persona,
                concept_router_mode=self.concept_router_mode,
                concept_1hop_mode=self.concept_1hop_mode,
                concept_max_active=self.concept_max_active,
                concept_max_tokens=self.concept_max_tokens,
                early_voice_bank=eff_early_voice,
                early_voice_enabled=bool(self.early_voice_enabled),
                early_voice_coeff=float(self.early_voice_coeff),
                early_voice_steady_decay_end_token=self.early_voice_steady_decay_end_token,
                slot4_coact_slot2_scale=(
                    float(self.slot4_coact_slot2_scale)
                    if self.slot4_coact_slot2_scale is not None
                    else 0.55
                ),
                slot4_coact_early_voice_scale=(
                    float(self.slot4_coact_early_voice_scale)
                    if self.slot4_coact_early_voice_scale is not None
                    else 0.60
                ),
                anti_warmth_bank=eff_anti_warmth,
                anti_warmth_enabled=bool(self.anti_warmth_enabled),
                anti_warmth_gamma=float(self.anti_warmth_gamma),
            )

        layer_slices_copy = {
            l_idx: list(slices) for l_idx, slices in self.cartridge.layer_slices.items()
        }
        bridges_copy = [copy.copy(b) for b in self.cartridge.bridges]
        warmth_s = float(self.plasticity.s_t)

        if self.cartridge.concept_mode == "lexical_match_only":
            matched_patches = (
                {
                    term: vec
                    for term, vec in self.cartridge.keyword_patches.items()
                    if term and concept_text and term in concept_text
                }
                if self.cartridge.keyword_patches
                else {}
            )
            return replace(
                self.cartridge,
                style_layers=list(self.style_layers),
                concept_layers=list(self.concept_layers),
                keyword_patches=matched_patches,
                layer_slices=layer_slices_copy,
                warmth_state_s=warmth_s,
                bridges=bridges_copy,
                bridges_enabled=bool(self.bridges_enabled),
                bridge_coeff=float(self.bridge_coeff),
                gearbox=eff_gearbox,
                gearbox_enabled=bool(self.gearbox_enabled),
                gearbox_lang_override=self.gearbox_lang,
                gearbox_fade_schedule_override=eff_fade_override,
                gearbox_require_chat_turn=self.gearbox_require_chat_turn,
                faceted_concepts=eff_concepts,
                faceted_concepts_enabled=bool(self.faceted_concepts_enabled),
                concept_atlas=eff_atlas,
                concept_atlas_enabled=bool(self.concept_atlas_enabled),
                concept_stage=self.concept_stage,
                concept_top_k_override=self.concept_top_k,
                concept_persona=self.concept_persona,
                concept_router_mode=self.concept_router_mode,
                concept_1hop_mode=self.concept_1hop_mode,
                concept_max_active=self.concept_max_active,
                concept_max_tokens=self.concept_max_tokens,
                slot2_cognition_enabled=bool(self.slot2_enabled),
                slot2_coeff=float(self.slot2_coeff),
                slot3_attitude_enabled=bool(self.slot3_enabled),
                slot3_coeff=float(self.slot3_coeff),
                early_voice_bank=eff_early_voice,
                early_voice_enabled=bool(self.early_voice_enabled),
                early_voice_coeff=float(self.early_voice_coeff),
                early_voice_steady_decay_end_token=(
                    self.early_voice_steady_decay_end_token
                    if self.early_voice_steady_decay_end_token is not None
                    else self.cartridge.early_voice_steady_decay_end_token
                ),
                slot4_coact_slot2_scale=(
                    float(self.slot4_coact_slot2_scale)
                    if self.slot4_coact_slot2_scale is not None
                    else float(self.cartridge.slot4_coact_slot2_scale)
                ),
                slot4_coact_early_voice_scale=(
                    float(self.slot4_coact_early_voice_scale)
                    if self.slot4_coact_early_voice_scale is not None
                    else float(self.cartridge.slot4_coact_early_voice_scale)
                ),
                anti_warmth_bank=eff_anti_warmth,
                anti_warmth_enabled=bool(self.anti_warmth_enabled),
                anti_warmth_gamma=float(self.anti_warmth_gamma),
            )

        return replace(
            self.cartridge,
            style_layers=list(self.style_layers),
            concept_layers=list(self.concept_layers),
            layer_slices=layer_slices_copy,
            warmth_state_s=warmth_s,
            bridges=bridges_copy,
            bridges_enabled=bool(self.bridges_enabled),
            bridge_coeff=float(self.bridge_coeff),
            gearbox=eff_gearbox,
            gearbox_enabled=bool(self.gearbox_enabled),
            gearbox_lang_override=self.gearbox_lang,
            gearbox_fade_schedule_override=eff_fade_override,
            gearbox_require_chat_turn=self.gearbox_require_chat_turn,
            faceted_concepts=eff_concepts,
            faceted_concepts_enabled=bool(self.faceted_concepts_enabled),
            concept_atlas=eff_atlas,
            concept_atlas_enabled=bool(self.concept_atlas_enabled),
            concept_stage=self.concept_stage,
            concept_top_k_override=self.concept_top_k,
            concept_persona=self.concept_persona,
            concept_router_mode=self.concept_router_mode,
            concept_1hop_mode=self.concept_1hop_mode,
            concept_max_active=self.concept_max_active,
            concept_max_tokens=self.concept_max_tokens,
            slot2_cognition_enabled=bool(self.slot2_enabled),
            slot2_coeff=float(self.slot2_coeff),
            slot3_attitude_enabled=bool(self.slot3_enabled),
            slot3_coeff=float(self.slot3_coeff),
            early_voice_bank=eff_early_voice,
            early_voice_enabled=bool(self.early_voice_enabled),
            early_voice_coeff=float(self.early_voice_coeff),
            early_voice_steady_decay_end_token=(
                self.early_voice_steady_decay_end_token
                if self.early_voice_steady_decay_end_token is not None
                else self.cartridge.early_voice_steady_decay_end_token
            ),
            slot4_coact_slot2_scale=(
                float(self.slot4_coact_slot2_scale)
                if self.slot4_coact_slot2_scale is not None
                else float(self.cartridge.slot4_coact_slot2_scale)
            ),
            slot4_coact_early_voice_scale=(
                float(self.slot4_coact_early_voice_scale)
                if self.slot4_coact_early_voice_scale is not None
                else float(self.cartridge.slot4_coact_early_voice_scale)
            ),
            anti_warmth_bank=eff_anti_warmth,
            anti_warmth_enabled=bool(self.anti_warmth_enabled),
            anti_warmth_gamma=float(self.anti_warmth_gamma),
        )

    def generate(
        self,
        user_input: str,
        hooks: bool = True,
        max_tokens: Optional[int] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        *,
        temp: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
        raw_prompt: bool = False,
        concept_text: Optional[str] = None,
        advance_warmth: bool = False,
    ) -> str:
        """
        Generate a response with (`hooks=True`) or without (`hooks=False`) Cartridge steering.

        - Formats `prompt_string` via `tokenizer.apply_chat_template` when `self.is_instruct` is True
          (unless `raw_prompt=True`), or passes plain context when `self.is_instruct` is False.
        - Scopes `lexical_match_only` Concept matching strictly to `concept_text` / `user_input`
          so chat template boilerplate or prior multi-turn messages never trigger false concept patches.
        - When `advance_warmth=True` and sensitizable slices exist, observes endogenous prompt
          resonance (with per-turn decay) prior to compiling runtime `theta_t` hooks.
        - Slot 5 `bridges` run strictly in `per_turn_stateless` mode (Phase 1): `s_bridge` is NOT
          fed into `self.plasticity`.
        """
        eff_max_tokens = (
            int(max_tokens)
            if max_tokens is not None
            else (int(max_new_tokens) if max_new_tokens is not None else self.max_tokens)
        )
        eff_temp = self.temp if temp is None else float(temp)

        eff_concept_text = concept_text if concept_text is not None else user_input
        if not eff_concept_text and messages:
            for msg in reversed(messages):
                if msg.get("role") == "user" and msg.get("content"):
                    eff_concept_text = msg["content"]
                    break

        if raw_prompt:
            prompt_string = user_input
        elif self.is_instruct:
            msgs = (
                list(messages)
                if messages is not None
                else [{"role": "user", "content": user_input}]
            )
            prompt_string = self._format_instruct_messages(msgs)
        else:
            prompt_string = user_input

        add_special_tokens = not self.is_instruct

        if hooks and self.cartridge is not None and advance_warmth and self.has_sensitizable_slices():
            self.observe_prompt_warmth(eff_concept_text or user_input, decay_first=True)

        effective_cartridge = self._build_effective_cartridge(eff_concept_text) if hooks else None
        if effective_cartridge is None:
            return self.backend.generate(
                self.model,
                self.tokenizer,
                prompt=prompt_string,
                cartridge=None,
                max_tokens=eff_max_tokens,
                temperature=eff_temp,
                add_special_tokens=add_special_tokens,
            )

        gen_kwargs: Dict[str, Any] = {
            "prompt": prompt_string,
            "cartridge": effective_cartridge,
            "max_tokens": eff_max_tokens,
            "temperature": eff_temp,
            "add_special_tokens": add_special_tokens,
            "style_coeff": self.style_coeff,
            "concept_coeff": self.concept_coeff,
            "logic_coeff": self.logic_coeff,
            "bridge_coeff": self.bridge_coeff,
        }
        try:
            gen_sig = inspect.signature(self.backend.generate)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in gen_sig.parameters.values()
            )
            if has_var_kw or "slot2_coeff" in gen_sig.parameters:
                gen_kwargs["slot2_coeff"] = self.slot2_coeff
            if has_var_kw or "slot3_coeff" in gen_sig.parameters:
                gen_kwargs["slot3_coeff"] = self.slot3_coeff
        except (TypeError, ValueError):
            pass
        return self.backend.generate(
            self.model,
            self.tokenizer,
            **gen_kwargs,
        )

    def remove_hooks(self) -> None:
        """Delegate hook cleanup to the underlying backend."""
        self.backend.remove_hooks(self.model)

    def _print_bridges_status(self) -> None:
        if self.cartridge is None or not self.cartridge.bridges:
            print(f"{Colors.WARNING}No Synaptic Bridges mounted.{Colors.ENDC}")
            return
        tel = self.get_last_bridge_telemetry()
        print(
            f"{Colors.WARNING}Synaptic Bridges (enabled={self.bridges_enabled}, "
            f"coeff={self.bridge_coeff}, mode={self.cartridge.bridges_state_mode}):{Colors.ENDC}"
        )
        for b in self.cartridge.bridges:
            bt = tel.get(b.bridge_id, {})
            trig = bt.get("triggered", False)
            max_s = bt.get("max_gate_s", 0.0)
            act = bt.get("active_steps", 0)
            dorm = bt.get("dormant_steps", 0)
            print(
                f"  - {b.bridge_id}: L{b.src_layer}->L{b.dst_layer} | "
                f"{'ON' if b.enabled else 'OFF'} | triggered={trig} | "
                f"max_s={max_s:.4f} | active={act}/dormant={dorm}"
            )

    def _print_early_voice_status(self) -> None:
        bank = self._early_voice_bank or (
            self.cartridge.early_voice_bank if self.cartridge is not None else None
        )
        if bank is None:
            print(f"{Colors.WARNING}No EarlyVoiceProjectorBank mounted.{Colors.ENDC}")
            return
        tel = self.get_last_early_voice_telemetry()
        print(
            f"{Colors.WARNING}EarlyVoiceProjector ({bank.book_name}, layers={list(bank.layers)}, "
            f"enabled={self.early_voice_enabled}, coeff={self.early_voice_coeff}):{Colors.ENDC}"
        )
        print(
            f"  - gate_g={float(tel.get('gate_g', 0.0)):.4f} | "
            f"active_tokens={tel.get('active_tokens', 0)} | "
            f"lead_tokens={tel.get('lead_tokens_steered', 0)} | "
            f"short_circuit={tel.get('short_circuit_calls', 0)} | "
            f"max_ratio={float(tel.get('max_delta_ratio_seen', 0.0)):.4f} | "
            f"user_max={float(tel.get('user_span_delta_max', 0.0)):.2e} | "
            f"splice_max={float(tel.get('spliced_span_delta_max', 0.0)):.2e}"
        )

    def _print_anti_warmth_status(self) -> None:
        bank = self._anti_warmth_bank or (
            self.cartridge.anti_warmth_bank if self.cartridge is not None else None
        )
        if bank is None:
            print(f"{Colors.WARNING}No AntiWarmthShellBank mounted.{Colors.ENDC}")
            return
        tel = self.get_last_anti_warmth_telemetry()
        print(
            f"{Colors.WARNING}AntiWarmthShell (layers={list(bank.layers)}, "
            f"enabled={self.anti_warmth_enabled}, gamma={self.anti_warmth_gamma}):{Colors.ENDC}"
        )
        print(
            f"  - gate_g={float(tel.get('gate_g', 0.0)):.4f} | "
            f"active_tokens={tel.get('active_tokens', 0)} | "
            f"deadzone_zero={tel.get('deadzone_zero_calls', 0)} | "
            f"short_circuit={tel.get('short_circuit_calls', 0)} | "
            f"max_excess={float(tel.get('max_excess_seen', 0.0)):.4f} | "
            f"max_ratio={float(tel.get('max_delta_ratio_seen', 0.0)):.4f} | "
            f"user_max={float(tel.get('user_span_delta_max', 0.0)):.2e} | "
            f"splice_max={float(tel.get('spliced_span_delta_max', 0.0)):.2e}"
        )

    def _print_gearbox_presets(self) -> None:
        avail = self._list_available_gearbox_presets()
        active_str = self.gearbox_preset or "none"
        print(
            f"{Colors.WARNING}Available Gearbox presets: {', '.join(avail)} "
            f"(active={active_str}){Colors.ENDC}"
        )
        print("Usage: /gearbox preset <name>  (or /gearbox_preset <name>)")

    def _print_gearbox_status(self) -> None:
        gb_cfg = self._gearbox_cfg or (self.cartridge.gearbox if self.cartridge is not None else None)
        if gb_cfg is None:
            print(f"{Colors.WARNING}No Gearbox v2 Turn-Local Ephemeral Clutch mounted.{Colors.ENDC}")
            return
        tel = self.get_last_gearbox_telemetry()
        fade_step = (
            self.gearbox_fade_start
            if self._gearbox_fade_overridden
            else gb_cfg.fade_schedule.fade_start_step
        )
        preset_part = f"preset={self.gearbox_preset}, " if self.gearbox_preset else ""
        print(
            f"{Colors.WARNING}Gearbox v2 ({gb_cfg.gearbox_id}, {preset_part}objective={gb_cfg.clutch_objective}, "
            f"enabled={self.gearbox_enabled}, lang={self.gearbox_lang or 'auto'}, fade_start={fade_step}):{Colors.ENDC}"
        )
        print(
            f"  - langs={gb_cfg.langs} | clutch={gb_cfg.available_gears()} | "
            f"last_lang={tel.get('lang') or '-'} | "
            f"gate_g={tel.get('gate_g', 0.0):.4f} | clutch_active={tel.get('clutch_active', False)} | "
            f"kv=[{tel.get('clutch_kv_start')}:{tel.get('clutch_kv_end')}] | "
            f"attn_fade_hooks={tel.get('attn_fade_hooks_installed', False)} | "
            f"fade_steps={tel.get('fade_steps_applied', 0)} | "
            f"decode_step={tel.get('decode_step', 0)} | "
            f"last_bias={tel.get('last_fade_bias', 0.0)} | "
            f"short_circuited={tel.get('short_circuited', False)} ({tel.get('short_circuit_reason', '')})"
        )

    def _print_concepts_status(self, explain: bool = False) -> None:
        ca_cfg = self._active_concept_atlas()
        if ca_cfg is not None:
            tel = self.get_last_concept_atlas_telemetry()
            st_str = str(self.concept_stage) if self.concept_stage is not None else "all"
            p_str = self.concept_persona or "none"
            eff_router = self.concept_router_mode or ca_cfg.default_router_mode
            eff_1hop = self.concept_1hop_mode or ca_cfg.one_hop_policy.mode
            print(
                f"{Colors.WARNING}Slot 4 Concepts [{CONCEPT_ATLAS_V2_FORMAT_ID}] "
                f"(world={ca_cfg.world_id}, capsules={ca_cfg.num_capsules}, "
                f"source_packs={ca_cfg.source_pack_counts()}, enabled={self.concept_atlas_enabled}, "
                f"stage={st_str}, persona={p_str}, router={eff_router}, 1hop={eff_1hop}):{Colors.ENDC}"
            )
            print(
                f"  - active={tel.get('capsule_active', False)} | "
                f"final_ids={tel.get('final_capsule_ids', [])} | "
                f"focus_slots={tel.get('focus_slots', {})} | "
                f"world_prob={float(tel.get('world_prob', 0.0)):.4f} | "
                f"tokens={tel.get('capsule_num_tokens', 0)}/{tel.get('max_total_capsule_tokens', ca_cfg.absorption_policy.max_total_capsule_tokens)} | "
                f"short_circuited={tel.get('short_circuited', False)} ({tel.get('short_circuit_reason', '')})"
            )
            if explain:
                print(self.format_concept_explain_panel(tel))
            return

        fc_cfg = self._active_faceted_concepts()
        if fc_cfg is None:
            print(f"{Colors.WARNING}No Slot 4 Concept Atlas or Faceted Concept Pack mounted.{Colors.ENDC}")
            return
        tel = self.get_last_faceted_concept_telemetry()
        eff_top_k = self.concept_top_k if self.concept_top_k is not None else fc_cfg.top_k
        st_str = str(self.concept_stage) if self.concept_stage is not None else "all"
        print(
            f"{Colors.WARNING}Faceted Concepts [faceted_concept_pack_v1] ({fc_cfg.pack_id}, "
            f"enabled={self.faceted_concepts_enabled}, stage={st_str}, top_k={eff_top_k}):{Colors.ENDC}"
        )
        print(
            f"  - entities={list(fc_cfg.entities.keys())} | facets={len(fc_cfg.facets)} | "
            f"matched={tel.get('matched_entities', [])} | winners={tel.get('winning_facets', [])} | "
            f"type_ee={tel.get('type_ee_hits', [])} | capsule_active={tel.get('capsule_active', False)} | "
            f"kv=[{tel.get('capsule_kv_start')}:{tel.get('capsule_kv_end')}] | "
            f"fade_steps={tel.get('fade_steps_applied', 0)} | "
            f"short_circuited={tel.get('short_circuited', False)} ({tel.get('short_circuit_reason', '')})"
        )
        if explain:
            print(
                f"  - type_ef_scores={tel.get('type_ef_scores', {})} | "
                f"stage_blocked={tel.get('stage_blocked_facets', [])} | "
                f"shield={tel.get('stage_shield_applied', False)} | "
                f"capsule_text={tel.get('capsule_text', '')!r}"
            )

    def _print_slot2_status(self) -> None:
        if self.cartridge is None or self.cartridge.slot2_cognition_bank is None:
            print(f"{Colors.WARNING}No Slot 2 multi-topic cognition bank loaded.{Colors.ENDC}")
            return
        b = self.cartridge.slot2_cognition_bank
        tel = self.get_last_slot2_telemetry()
        cg_mode = getattr(b, "chat_gate_mode", "user_span_causal_mean_latch")
        print(
            f"{Colors.WARNING}Slot 2 Cognition ({b.persona_id}, layers={list(b.layers)}, "
            f"clusters={int(b.num_clusters)}, router={b.router_mode}, chat_gate={cg_mode}, "
            f"enabled={self.slot2_enabled}, coeff={self.slot2_coeff}):{Colors.ENDC}"
        )
        print(
            f"  - calls={tel.get('total_calls', 0)} | tokens_fired={tel.get('tokens_fired', tel.get('active_tokens', 0))} | "
            f"sc_rate={float(tel.get('short_circuit_rate', 0.0)):.3f} | "
            f"decode_sc_rate={float(tel.get('decode_short_circuit_rate', 0.0)):.3f} | "
            f"latched_gate={float(tel.get('latched_max_gate', 0.0)):.4f} | "
            f"max_gate={float(tel.get('max_gate', 0.0)):.4f} | "
            f"max_delta_ratio={float(tel.get('max_delta_ratio', tel.get('max_effective_delta_ratio', 0.0))):.4f}"
        )

    def _print_slot3_status(self) -> None:
        if self.cartridge is None or self.cartridge.slot3_attitude_bank is None:
            print(f"{Colors.WARNING}No Slot 3 compiled ValueForest attitude bank loaded.{Colors.ENDC}")
            return
        b = self.cartridge.slot3_attitude_bank
        eff_lead = (
            self.cartridge.slot3_lead_anti_spec
            if self.cartridge.slot3_lead_anti_spec is not None
            else b.lead_anti_spec
        )
        tel = self.get_last_slot3_telemetry()
        t0_str = (
            f"ON(prefill_last={bool(eff_lead.include_prefill_last_token)}, k={int(eff_lead.lead_window_tokens)})"
            if eff_lead is not None
            else "OFF"
        )
        print(
            f"{Colors.WARNING}Slot 3 Attitude ValueForest ({b.persona_id}, "
            f"probe={list(b.probe_layers)}, steer={list(b.steer_layers)}, "
            f"clusters={int(b.num_clusters)}, lead_anti={t0_str}, "
            f"enabled={self.slot3_enabled}, coeff={self.slot3_coeff}):{Colors.ENDC}"
        )
        print(
            f"  - calls={tel.get('total_calls', 0)} | fired={tel.get('fired', False)} | "
            f"dormant_short_circuit={tel.get('dormant_short_circuit', False)} | "
            f"token0_fired={tel.get('token0_fired', False)} | "
            f"lead_anti_steps={tel.get('lead_anti_steps', 0)} | "
            f"winning_cluster={tel.get('winning_cluster_id')}"
        )

    def _print_cohab_status(self) -> None:
        cc = self.cartridge.cohab_contract if self.cartridge is not None else None
        tel = self.get_last_cohab_telemetry()
        jd = tel.get("joint_delta", {}) if isinstance(tel, Mapping) else {}
        do_tel = tel.get("dynamic_ortho", {}) if isinstance(tel, Mapping) else {}
        if cc is None:
            print(
                f"{Colors.WARNING}Cohabitation: no contract active (override={self.cohab_mode or 'auto'}).{Colors.ENDC}"
            )
        else:
            o_diag = cc.get("ortho_diag") if isinstance(cc.get("ortho_diag"), Mapping) else {}
            strat = cc.get("ortho_strategy") or o_diag.get("strategy") or (
                "none" if cc.get("cohab_mode") == "mode_b" else "static_union"
            )
            dyn_m = cc.get("dynamic_ortho_mode") or tel.get("dynamic_ortho_mode") or (
                "active_delta" if strat == "dynamic_active_delta" else "none"
            )
            pcr = bool(
                cc.get(
                    "parallel_clean_readout",
                    tel.get("parallel_clean_readout", strat == "dynamic_active_delta"),
                )
            )
            print(
                f"{Colors.WARNING}Cohabitation (mode={cc.get('cohab_mode')}, "
                f"strategy={strat}, dyn_ortho={dyn_m}, parallel_clean={pcr}, "
                f"shared_layers={cc.get('shared_layers', [])}, "
                f"slot3_res_scale={cc.get('slot3_res_scale')}, "
                f"joint_cap={cc.get('joint_max_delta_ratio')}, "
                f"early_cap={cc.get('early_joint_max_delta_ratio')}):{Colors.ENDC}"
            )
            if strat == "static_union" and o_diag:
                print(
                    f"  - static_ortho_diag: max_cos_before={float(o_diag.get('max_cos_before', 0.0)):.4f} | "
                    f"max_cos_after={float(o_diag.get('max_cos_after', 0.0)):.2e}"
                )
        print(
            f"  - joint_calls={jd.get('total_calls', 0)} | cap_hits={jd.get('total_cap_hits', 0)} | "
            f"max_raw_ratio={float(jd.get('max_raw_ratio', 0.0)):.4f} | "
            f"max_eff_ratio={float(jd.get('max_effective_ratio', 0.0)):.4f}"
        )
        print(
            f"  - dyn_ortho_calls={do_tel.get('total_calls', 0)} | "
            f"coactive_tokens={do_tel.get('coactive_tokens', 0)} | "
            f"dormant_s3_tokens={do_tel.get('dormant_s3_tokens', 0)} | "
            f"mean_retention={float(do_tel.get('mean_retention_ratio', 1.0)):.4f} | "
            f"min_retention={float(do_tel.get('min_retention_ratio', 1.0)):.4f} | "
            f"max_cos_after={float(do_tel.get('max_abs_cos_after', 0.0)):.2e}"
        )

    def chat_loop(self) -> None:
        """Interactive terminal REPL supporting dynamic steering controls, `/warmth`, `/amnesia`, `/bridges`, `/gearbox`, and `/concepts`."""
        ver_str = f"v{self.cartridge.version}" if self.cartridge is not None else "Base"
        print(
            f"\n{Colors.BOLD}--- Cartridge Player Ready [{self.backend.name.upper()} | {ver_str}] ---{Colors.ENDC}"
        )
        print(
            "Commands: /style <alpha>, /concept <val>, /logic <val>, /temp <val>, "
            "/swap_style <dir>, /warmth [val|gamma <g>|auto|reset], /amnesia, "
            "/slot2 [on|off|coeff <v>|swap <dir>|stats], "
            "/slot3 [on|off|coeff <v>|swap <dir>|stats], "
            "/cohab [mode_a|mode_b|stats], "
            "/bridges [on|off|coeff <v>|add <p>|remove <id>|reset|stats|<id> on|off], "
            "/gearbox [on|off|preset <name>|lang <auto|zh|en|ja|fr>|fade <step|off|default>|mount <p>|unmount|stats], "
            "/gearbox_preset <name>, "
            "/early_voice [on|off|coeff <v>|stats], "
            "/anti_warmth [on|off|gamma <v>|stats], "
            "/concepts [on|off|stage <n|all>|persona <id|none>|router <mode|default>|1hop <mode|default>|topk <k>|mount <p>|unmount|stats|explain], "
            "/info, /mode, /step, /clear, /exit"
        )
        print(
            f"Current Config -> Style: {self.style_coeff}, Concept: {self.concept_coeff}, "
            f"Logic: {self.logic_coeff}, Bridge: {self.bridge_coeff} "
            f"({'ON' if self.bridges_enabled else 'OFF'}), Warmth(s_t): {self.plasticity.s_t:.4f}, "
            f"Temp: {self.temp}, MaxTokens: {self.max_tokens}"
        )

        self.raw_context = ""
        self.messages.clear()
        continuous_mode = False
        print(
            f"{Colors.WARNING}Mode: Single-turn | Output: "
            f"{'Step-by-step' if self.step_mode else 'Full smooth'} "
            f"(use /mode and /step to toggle){Colors.ENDC}"
        )

        while True:
            try:
                user_input = input(f"\n{Colors.CYAN}User > {Colors.ENDC}").strip()
                if not user_input:
                    continue

                cmd_lower = user_input.lower()
                if cmd_lower in ("/exit", "/quit"):
                    break
                if cmd_lower == "/clear":
                    self.raw_context = ""
                    self.messages.clear()
                    self.reset_warmth()
                    self.reset_bridge_state()
                    self.reset_turn()
                    self.backend.reset_gearbox_state()
                    if hasattr(self.backend, "reset_concept_atlas_state"):
                        self.backend.reset_concept_atlas_state()
                    else:
                        self.backend.reset_faceted_concept_state()
                    print(
                        f"{Colors.WARNING}Context and warmth cleared "
                        f"(s_t={self.plasticity.s_t:.4f}, bridge, slot2/3, gearbox & concepts state reset).{Colors.ENDC}"
                    )
                    continue
                if cmd_lower == "/slot2" or cmd_lower.startswith("/slot2 "):
                    parts = user_input.split()
                    if len(parts) == 1 or parts[1].lower() in ("stats", "status", "telemetry"):
                        self._print_slot2_status()
                    elif parts[1].lower() in ("on", "off"):
                        self.set_slot2_enabled(parts[1].lower() == "on")
                        print(
                            f"{Colors.WARNING}Slot 2 Cognition set to "
                            f"{'ON' if self.slot2_enabled else 'OFF'}.{Colors.ENDC}"
                        )
                    elif parts[1].lower() == "coeff":
                        try:
                            self.set_slot2_coeff(float(parts[2]))
                            print(f"{Colors.WARNING}Slot 2 Coeff set to {self.slot2_coeff}{Colors.ENDC}")
                        except (IndexError, ValueError):
                            print("Usage: /slot2 coeff <val>")
                    elif parts[1].lower() == "swap":
                        if len(parts) < 3:
                            print("Usage: /slot2 swap <cartridge_dir>")
                        else:
                            try:
                                self.swap_slot("cognition", " ".join(parts[2:]))
                            except Exception as s2_err:
                                print(f"{Colors.FAIL}Slot 2 swap failed: {s2_err}{Colors.ENDC}")
                    else:
                        try:
                            self.set_slot2_coeff(float(parts[1]))
                            print(f"{Colors.WARNING}Slot 2 Coeff set to {self.slot2_coeff}{Colors.ENDC}")
                        except ValueError:
                            print("Usage: /slot2 [on|off|coeff <val>|swap <dir>|stats]")
                    continue
                if cmd_lower == "/slot3" or cmd_lower.startswith("/slot3 "):
                    parts = user_input.split()
                    if len(parts) == 1 or parts[1].lower() in ("stats", "status", "telemetry"):
                        self._print_slot3_status()
                    elif parts[1].lower() in ("on", "off"):
                        self.set_slot3_enabled(parts[1].lower() == "on")
                        print(
                            f"{Colors.WARNING}Slot 3 Attitude set to "
                            f"{'ON' if self.slot3_enabled else 'OFF'}.{Colors.ENDC}"
                        )
                    elif parts[1].lower() == "coeff":
                        try:
                            self.set_slot3_coeff(float(parts[2]))
                            print(f"{Colors.WARNING}Slot 3 Coeff set to {self.slot3_coeff}{Colors.ENDC}")
                        except (IndexError, ValueError):
                            print("Usage: /slot3 coeff <val>")
                    elif parts[1].lower() == "swap":
                        if len(parts) < 3:
                            print("Usage: /slot3 swap <cartridge_dir>")
                        else:
                            try:
                                self.swap_slot("attitude", " ".join(parts[2:]))
                            except Exception as s3_err:
                                print(f"{Colors.FAIL}Slot 3 swap failed: {s3_err}{Colors.ENDC}")
                    else:
                        try:
                            self.set_slot3_coeff(float(parts[1]))
                            print(f"{Colors.WARNING}Slot 3 Coeff set to {self.slot3_coeff}{Colors.ENDC}")
                        except ValueError:
                            print("Usage: /slot3 [on|off|coeff <val>|swap <dir>|stats]")
                    continue
                if cmd_lower == "/cohab" or cmd_lower.startswith("/cohab "):
                    parts = user_input.split()
                    if len(parts) == 1 or parts[1].lower() in ("stats", "status", "telemetry"):
                        self._print_cohab_status()
                    elif parts[1].lower() in LEGAL_COHAB_MODES:
                        try:
                            self.set_cohab_mode(parts[1].lower())
                            print(
                                f"{Colors.WARNING}Cohabitation mode set to '{self.cohab_mode}'.{Colors.ENDC}"
                            )
                        except Exception as c_err:
                            print(f"{Colors.FAIL}Failed to set cohab mode: {c_err}{Colors.ENDC}")
                    else:
                        print("Usage: /cohab [mode_a|mode_b|stats]")
                    continue
                if cmd_lower == "/amnesia":
                    rem_s = self.induce_amnesia()
                    print(
                        f"{Colors.WARNING}Amnesia induced: explicit context wiped, subconscious "
                        f"warmth preserved (s_t={rem_s:.4f}, mean_theta_shift=-{self._mean_theta_shift():.4f}).{Colors.ENDC}"
                    )
                    continue
                if cmd_lower == "/bridges" or cmd_lower.startswith("/bridges "):
                    parts = user_input.split()
                    if len(parts) == 1 or parts[1].lower() in ("list", "stats", "telemetry"):
                        self._print_bridges_status()
                    elif parts[1].lower() in ("on", "off"):
                        self.set_bridge_enabled(None, parts[1].lower() == "on")
                        print(
                            f"{Colors.WARNING}Bridges globally set to "
                            f"{'ON' if self.bridges_enabled else 'OFF'}.{Colors.ENDC}"
                        )
                    elif parts[1].lower() == "reset":
                        self.reset_bridge_state()
                        print(f"{Colors.WARNING}Bridge state and telemetry reset.{Colors.ENDC}")
                    elif parts[1].lower() == "coeff":
                        try:
                            self.bridge_coeff = float(parts[2])
                            print(
                                f"{Colors.WARNING}Bridge Coeff set to {self.bridge_coeff}{Colors.ENDC}"
                            )
                        except (IndexError, ValueError):
                            print("Usage: /bridges coeff <val>")
                    elif parts[1].lower() == "add":
                        if len(parts) < 3:
                            print("Usage: /bridges add <path_to_safetensors>")
                        else:
                            try:
                                added = self.add_bridge(" ".join(parts[2:]))
                                print(
                                    f"{Colors.GREEN}Mounted bridge '{added.bridge_id}' "
                                    f"(L{added.src_layer}->L{added.dst_layer}).{Colors.ENDC}"
                                )
                            except Exception as b_err:
                                print(f"{Colors.FAIL}Failed to add bridge: {b_err}{Colors.ENDC}")
                    elif parts[1].lower() == "remove":
                        if len(parts) < 3:
                            print("Usage: /bridges remove <bridge_id>")
                        else:
                            removed = self.remove_bridge(parts[2])
                            print(
                                f"{Colors.WARNING}Bridge '{parts[2]}' "
                                f"{'removed' if removed else 'not found'}.{Colors.ENDC}"
                            )
                    elif len(parts) >= 3 and parts[2].lower() in ("on", "off"):
                        try:
                            flag = parts[2].lower() == "on"
                            self.set_bridge_enabled(parts[1], flag)
                            print(
                                f"{Colors.WARNING}Bridge '{parts[1]}' set to "
                                f"{'ON' if flag else 'OFF'}.{Colors.ENDC}"
                            )
                        except KeyError as k_err:
                            print(f"{Colors.FAIL}{k_err}{Colors.ENDC}")
                    else:
                        print(
                            "Usage: /bridges [on|off|coeff <val>|add <path>|remove <id>|reset|stats|<id> on|off]"
                        )
                    continue
                if cmd_lower == "/early_voice" or cmd_lower.startswith("/early_voice "):
                    parts = user_input.split()
                    if len(parts) == 1 or parts[1].lower() in ("stats", "status", "telemetry"):
                        self._print_early_voice_status()
                    elif parts[1].lower() in ("on", "off"):
                        self.early_voice_enabled = parts[1].lower() == "on"
                        print(
                            f"{Colors.WARNING}EarlyVoiceProjector set to "
                            f"{'ON' if self.early_voice_enabled else 'OFF'}.{Colors.ENDC}"
                        )
                    elif parts[1].lower() == "coeff":
                        try:
                            self.early_voice_coeff = float(parts[2])
                            print(
                                f"{Colors.WARNING}EarlyVoiceProjector coeff set to {self.early_voice_coeff}{Colors.ENDC}"
                            )
                        except (IndexError, ValueError):
                            print("Usage: /early_voice coeff <val>")
                    else:
                        print("Usage: /early_voice [on|off|coeff <v>|stats]")
                    continue
                if cmd_lower == "/anti_warmth" or cmd_lower.startswith("/anti_warmth "):
                    parts = user_input.split()
                    if len(parts) == 1 or parts[1].lower() in ("stats", "status", "telemetry"):
                        self._print_anti_warmth_status()
                    elif parts[1].lower() in ("on", "off"):
                        self.anti_warmth_enabled = parts[1].lower() == "on"
                        print(
                            f"{Colors.WARNING}AntiWarmthShell set to "
                            f"{'ON' if self.anti_warmth_enabled else 'OFF'}.{Colors.ENDC}"
                        )
                    elif parts[1].lower() == "gamma":
                        try:
                            self.anti_warmth_gamma = float(parts[2])
                            print(
                                f"{Colors.WARNING}AntiWarmthShell gamma set to {self.anti_warmth_gamma}{Colors.ENDC}"
                            )
                        except (IndexError, ValueError):
                            print("Usage: /anti_warmth gamma <val>")
                    else:
                        print("Usage: /anti_warmth [on|off|gamma <v>|stats]")
                    continue
                if cmd_lower == "/gearbox_preset" or cmd_lower.startswith("/gearbox_preset "):
                    parts = user_input.split()
                    if len(parts) < 2:
                        self._print_gearbox_presets()
                    else:
                        try:
                            mounted = self.select_gearbox_preset(parts[1])
                            print(
                                f"{Colors.GREEN}Switched Gearbox v2 preset to '{self.gearbox_preset}' "
                                f"('{mounted.gearbox_id}', objective={mounted.clutch_objective}, "
                                f"langs={mounted.langs}).{Colors.ENDC}"
                            )
                        except Exception as gb_err:
                            print(f"{Colors.FAIL}Failed to switch Gearbox v2 preset: {gb_err}{Colors.ENDC}")
                    continue
                if cmd_lower == "/gearbox" or cmd_lower.startswith("/gearbox "):
                    parts = user_input.split()
                    if len(parts) == 1 or parts[1].lower() in ("stats", "status", "telemetry"):
                        self._print_gearbox_status()
                    elif parts[1].lower() == "preset":
                        if len(parts) < 3:
                            self._print_gearbox_presets()
                        else:
                            try:
                                mounted = self.select_gearbox_preset(parts[2])
                                print(
                                    f"{Colors.GREEN}Switched Gearbox v2 preset to '{self.gearbox_preset}' "
                                    f"('{mounted.gearbox_id}', objective={mounted.clutch_objective}, "
                                    f"langs={mounted.langs}).{Colors.ENDC}"
                                )
                            except Exception as gb_err:
                                print(
                                    f"{Colors.FAIL}Failed to switch Gearbox v2 preset: {gb_err}{Colors.ENDC}"
                                )
                    elif parts[1].lower() in ("on", "off"):
                        self.set_gearbox_enabled(parts[1].lower() == "on")
                        print(
                            f"{Colors.WARNING}Gearbox v2 set to "
                            f"{'ON' if self.gearbox_enabled else 'OFF'}.{Colors.ENDC}"
                        )
                    elif parts[1].lower() == "lang":
                        if len(parts) < 3:
                            print("Usage: /gearbox lang <auto|zh|en|ja|fr>")
                        else:
                            try:
                                self.set_gearbox_lang(parts[2])
                                print(
                                    f"{Colors.WARNING}Gearbox v2 lang set to "
                                    f"{self.gearbox_lang or 'auto'}.{Colors.ENDC}"
                                )
                            except Exception as l_err:
                                print(f"{Colors.FAIL}Invalid lang: {l_err}{Colors.ENDC}")
                    elif parts[1].lower() == "fade":
                        if len(parts) < 3:
                            print("Usage: /gearbox fade <step|off|default>")
                        else:
                            f_arg = parts[2].lower()
                            try:
                                if f_arg in ("off", "none", "disable"):
                                    self.set_gearbox_fade_start(None)
                                    print(f"{Colors.WARNING}Gearbox v2 fade disabled (fade_start=None).{Colors.ENDC}")
                                elif f_arg == "default":
                                    self.reset_gearbox_fade_start()
                                    print(f"{Colors.WARNING}Gearbox v2 fade reset to artifact default.{Colors.ENDC}")
                                else:
                                    self.set_gearbox_fade_start(int(f_arg))
                                    print(
                                        f"{Colors.WARNING}Gearbox v2 fade_start set to {self.gearbox_fade_start}.{Colors.ENDC}"
                                    )
                            except Exception as f_err:
                                print(f"{Colors.FAIL}Invalid fade step: {f_err}{Colors.ENDC}")
                    elif parts[1].lower() == "mount":
                        if len(parts) < 3:
                            print("Usage: /gearbox mount <path_or_dir>")
                        else:
                            try:
                                mounted = self.mount_gearbox(" ".join(parts[2:]))
                                print(
                                    f"{Colors.GREEN}Mounted Gearbox v2 '{mounted.gearbox_id}' "
                                    f"(langs={mounted.langs}).{Colors.ENDC}"
                                )
                            except Exception as gb_err:
                                print(f"{Colors.FAIL}Failed to mount Gearbox v2: {gb_err}{Colors.ENDC}")
                    elif parts[1].lower() == "unmount":
                        self.unmount_gearbox()
                        print(f"{Colors.WARNING}Gearbox v2 unmounted.{Colors.ENDC}")
                    else:
                        print(
                            "Usage: /gearbox [on|off|preset <name>|lang <auto|zh|en|ja|fr>|fade <step|off|default>|mount <p>|unmount|stats]"
                        )
                    continue
                if cmd_lower == "/concepts" or cmd_lower.startswith("/concepts "):
                    parts = user_input.split()
                    if len(parts) == 1 or parts[1].lower() in ("stats", "status", "telemetry"):
                        self._print_concepts_status(explain=False)
                    elif parts[1].lower() == "explain":
                        self._print_concepts_status(explain=True)
                    elif parts[1].lower() in ("on", "off"):
                        flag = parts[1].lower() == "on"
                        if self._active_concept_atlas() is not None:
                            self.set_concepts_enabled(flag)
                            print(
                                f"{Colors.WARNING}ConceptAtlas v2.4 set to "
                                f"{'ON' if self.concept_atlas_enabled else 'OFF'}.{Colors.ENDC}"
                            )
                        else:
                            self.set_faceted_concepts_enabled(flag)
                            print(
                                f"{Colors.WARNING}Faceted Concepts set to "
                                f"{'ON' if self.faceted_concepts_enabled else 'OFF'}.{Colors.ENDC}"
                            )
                    elif parts[1].lower() == "stage":
                        if len(parts) < 3:
                            print("Usage: /concepts stage <n|all>")
                        else:
                            s_arg = parts[2].lower()
                            try:
                                if s_arg in ("all", "none", "off"):
                                    self.set_concept_stage(None)
                                else:
                                    self.set_concept_stage(int(s_arg))
                                print(
                                    f"{Colors.WARNING}Concept stage set to "
                                    f"{self.concept_stage if self.concept_stage is not None else 'all'}.{Colors.ENDC}"
                                )
                            except Exception as s_err:
                                print(f"{Colors.FAIL}Invalid stage: {s_err}{Colors.ENDC}")
                    elif parts[1].lower() == "persona":
                        if len(parts) < 3:
                            print("Usage: /concepts persona <id|none>")
                        else:
                            p_arg = " ".join(parts[2:]).strip()
                            self.set_concept_persona(p_arg)
                            print(
                                f"{Colors.WARNING}Concept persona set to "
                                f"{self.concept_persona or 'none'}.{Colors.ENDC}"
                            )
                    elif parts[1].lower() == "router":
                        if len(parts) < 3:
                            print(
                                f"Usage: /concepts router <{'|'.join(LEGAL_CONCEPT_V2_ROUTER_MODES)}|default>"
                            )
                        else:
                            try:
                                self.set_concept_router(parts[2])
                                print(
                                    f"{Colors.WARNING}Concept router set to "
                                    f"{self.concept_router_mode or 'default'}.{Colors.ENDC}"
                                )
                            except Exception as r_err:
                                print(f"{Colors.FAIL}Invalid router mode: {r_err}{Colors.ENDC}")
                    elif parts[1].lower() in ("1hop", "one_hop", "onehop"):
                        if len(parts) < 3:
                            print(
                                f"Usage: /concepts 1hop <{'|'.join(LEGAL_CONCEPT_V2_ONE_HOP_MODES)}|default>"
                            )
                        else:
                            try:
                                self.set_concept_1hop(parts[2])
                                print(
                                    f"{Colors.WARNING}Concept 1hop mode set to "
                                    f"{self.concept_1hop_mode or 'default'}.{Colors.ENDC}"
                                )
                            except Exception as h_err:
                                print(f"{Colors.FAIL}Invalid 1hop mode: {h_err}{Colors.ENDC}")
                    elif parts[1].lower() == "topk":
                        if len(parts) < 3:
                            print("Usage: /concepts topk <k|default>")
                        else:
                            k_arg = parts[2].lower()
                            try:
                                if k_arg in ("default", "auto", "none"):
                                    self.set_concept_top_k(None)
                                else:
                                    self.set_concept_top_k(int(k_arg))
                                print(
                                    f"{Colors.WARNING}Concept top_k set to "
                                    f"{self.concept_top_k if self.concept_top_k is not None else 'default'}.{Colors.ENDC}"
                                )
                            except Exception as k_err:
                                print(f"{Colors.FAIL}Invalid topk: {k_err}{Colors.ENDC}")
                    elif parts[1].lower() == "mount":
                        if len(parts) < 3:
                            print("Usage: /concepts mount <path_or_dir[,path2,...]>")
                        else:
                            mount_spec = " ".join(parts[2:]).strip()
                            try:
                                mounted_ca = self.mount_concept_atlas(mount_spec)
                                print(
                                    f"{Colors.GREEN}Mounted ConceptAtlas v2.4 '{mounted_ca.world_id}' "
                                    f"(capsules={mounted_ca.num_capsules}, packs={mounted_ca.source_pack_counts()}).{Colors.ENDC}"
                                )
                            except Exception as ca_err:
                                try:
                                    mounted_fc = self.mount_faceted_concepts(mount_spec)
                                    print(
                                        f"{Colors.GREEN}Mounted Faceted Concepts '{mounted_fc.pack_id}' "
                                        f"(entities={len(mounted_fc.entities)}, facets={len(mounted_fc.facets)}).{Colors.ENDC}"
                                    )
                                except Exception:
                                    print(
                                        f"{Colors.FAIL}Failed to mount Slot 4 Concepts: {ca_err}{Colors.ENDC}"
                                    )
                    elif parts[1].lower() == "unmount":
                        had_atlas = self._active_concept_atlas() is not None
                        had_fc = self._active_faceted_concepts() is not None
                        if had_atlas:
                            self.unmount_concept_atlas()
                        if had_fc:
                            self.unmount_faceted_concepts()
                        if had_atlas and not had_fc:
                            print(f"{Colors.WARNING}ConceptAtlas v2.4 unmounted.{Colors.ENDC}")
                        elif had_fc and not had_atlas:
                            print(f"{Colors.WARNING}Faceted Concepts unmounted.{Colors.ENDC}")
                        else:
                            print(f"{Colors.WARNING}Slot 4 Concepts unmounted.{Colors.ENDC}")
                    else:
                        print(
                            "Usage: /concepts [on|off|stage <n|all>|persona <id|none>|router <mode|default>|1hop <mode|default>|topk <k>|mount <p>|unmount|stats|explain]"
                        )
                    continue
                if cmd_lower == "/warmth" or cmd_lower.startswith("/warmth "):
                    parts = user_input.split()
                    if len(parts) == 1:
                        print(
                            f"{Colors.WARNING}Plasticity (FFW-v2) -> s_t={self.plasticity.s_t:.4f}, "
                            f"gamma={self.plasticity.gamma:.2f}, auto_trigger={self.plasticity.auto_trigger}, "
                            f"mean_theta_shift=-{self._mean_theta_shift():.4f}{Colors.ENDC}"
                        )
                    elif parts[1].lower() == "reset":
                        self.reset_warmth()
                        print(f"{Colors.WARNING}Warmth reset to s_t=0.0000{Colors.ENDC}")
                    elif parts[1].lower() == "auto":
                        if len(parts) >= 3 and parts[2].lower() in ("on", "true", "1", "off", "false", "0"):
                            self.plasticity.auto_trigger = parts[2].lower() in ("on", "true", "1")
                        else:
                            self.plasticity.auto_trigger = not self.plasticity.auto_trigger
                        print(
                            f"{Colors.WARNING}Auto warmth trigger set to {self.plasticity.auto_trigger}{Colors.ENDC}"
                        )
                    elif parts[1].lower() == "gamma":
                        try:
                            self.plasticity.gamma = float(parts[2])
                            print(
                                f"{Colors.WARNING}Warmth decay gamma set to {self.plasticity.gamma:.2f}{Colors.ENDC}"
                            )
                        except (IndexError, ValueError) as g_err:
                            print(f"Usage: /warmth gamma <0..1> ({g_err})")
                    else:
                        try:
                            new_s = self.set_warmth(float(parts[1]))
                            print(
                                f"{Colors.WARNING}Warmth s_t set to {new_s:.4f} "
                                f"(mean_theta_shift=-{self._mean_theta_shift():.4f}){Colors.ENDC}"
                            )
                        except ValueError:
                            print(
                                "Usage: /warmth | /warmth <0..1> | /warmth gamma <0..1> | /warmth auto | /warmth reset"
                            )
                    continue
                if cmd_lower == "/info":
                    print(self.format_cartridge_info())
                    continue
                if cmd_lower == "/mode":
                    continuous_mode = not continuous_mode
                    mode_str = "Continuous" if continuous_mode else "Single-turn"
                    print(f"{Colors.WARNING}Mode switched to: {mode_str}{Colors.ENDC}")
                    continue
                if cmd_lower == "/step":
                    self.step_mode = not self.step_mode
                    self._step_mode_user_toggled = True
                    step_str = "Step-by-step line pause" if self.step_mode else "Full smooth output"
                    print(f"{Colors.WARNING}Output mode switched to: {step_str}{Colors.ENDC}")
                    continue

                if cmd_lower.startswith("/swap_style"):
                    parts = user_input.split(maxsplit=1)
                    if len(parts) < 2 or not parts[1].strip():
                        print("Usage: /swap_style <cartridge_dir>")
                    else:
                        try:
                            self.swap_slot("style", parts[1].strip())
                        except Exception as swap_err:
                            print(f"{Colors.FAIL}Swap failed: {swap_err}{Colors.ENDC}")
                    continue
                if cmd_lower.startswith("/style"):
                    try:
                        self.style_coeff = float(user_input.split()[1])
                        print(f"{Colors.WARNING}Style Coeff (alpha) set to {self.style_coeff}{Colors.ENDC}")
                    except (IndexError, ValueError):
                        print("Usage: /style <alpha>  (e.g. /style 1.0)")
                    continue
                if cmd_lower.startswith("/concept"):
                    try:
                        self.concept_coeff = float(user_input.split()[1])
                        print(f"{Colors.WARNING}Concept Coeff set to {self.concept_coeff}{Colors.ENDC}")
                    except (IndexError, ValueError):
                        print("Usage: /concept <val>  (e.g. /concept 0.5)")
                    continue
                if cmd_lower.startswith("/logic"):
                    try:
                        self.logic_coeff = float(user_input.split()[1])
                        print(f"{Colors.WARNING}Logic Coeff set to {self.logic_coeff}{Colors.ENDC}")
                    except (IndexError, ValueError):
                        print("Usage: /logic <val>  (e.g. /logic 1.0)")
                    continue
                if cmd_lower.startswith("/temp"):
                    try:
                        self.temp = float(user_input.split()[1])
                        print(f"{Colors.WARNING}Temperature set to {self.temp}{Colors.ENDC}")
                    except (IndexError, ValueError):
                        print("Usage: /temp <val>  (e.g. /temp 0.7)")
                    continue
                if cmd_lower.startswith("/layer"):
                    try:
                        max_l = len(get_transformer_layers(self.model))
                        self.style_layers = parse_layers(user_input.split()[1], max_l)
                        print(f"{Colors.WARNING}Style Layers set to {self.style_layers}{Colors.ENDC}")
                    except Exception:
                        print("Usage: /layer 15, /layer 15-20, /layer 20+")
                    continue
                if cmd_lower.startswith("/clayer"):
                    try:
                        max_l = len(get_transformer_layers(self.model))
                        self.concept_layers = parse_layers(user_input.split()[1], max_l)
                        print(f"{Colors.WARNING}Concept Layers set to {self.concept_layers}{Colors.ENDC}")
                    except Exception:
                        print("Usage: /clayer 10, /clayer 5-10")
                    continue

                print(
                    f"{Colors.BLUE}AI (S:{self.style_coeff} C:{self.concept_coeff} "
                    f"L:{self.logic_coeff} B:{self.bridge_coeff} W:{self.plasticity.s_t:.2f} T:{self.temp})...{Colors.ENDC}",
                    end="",
                    flush=True,
                )

                if self.is_instruct:
                    if continuous_mode:
                        self.messages.append({"role": "user", "content": user_input})
                        resp = self.generate(
                            user_input,
                            hooks=True,
                            messages=self.messages,
                            concept_text=user_input,
                            advance_warmth=True,
                        )
                    else:
                        resp = self.generate(
                            user_input,
                            hooks=True,
                            advance_warmth=True,
                        )
                else:
                    if continuous_mode:
                        self.raw_context += f'"{user_input}"\n'
                    else:
                        self.raw_context = f'"{user_input}"\n'
                    resp = self.generate(
                        self.raw_context,
                        hooks=True,
                        raw_prompt=True,
                        concept_text=user_input,
                        advance_warmth=True,
                    )

                clean_response = resp.strip("\r\n")
                print("\r" + " " * 72 + "\r", end="")

                if not self.step_mode:
                    accepted_text = clean_response
                    print(f"{Colors.GREEN}AI > {accepted_text}{Colors.ENDC}")
                else:
                    lines = clean_response.split("\n")
                    accepted_lines: List[str] = []
                    non_empty_lines = [ln.strip() for ln in lines if ln.strip()]
                    for i, line_clean in enumerate(non_empty_lines):
                        print(f"{Colors.GREEN}AI > {line_clean}{Colors.ENDC}")
                        accepted_lines.append(line_clean)

                        if i < len(non_empty_lines) - 1:
                            cont = input(
                                f"{Colors.CYAN}(Press Enter for next line, or type anything to stop){Colors.ENDC}"
                            )
                            if cont.strip():
                                break
                    accepted_text = "\n".join(accepted_lines)

                if continuous_mode and accepted_text.strip():
                    if self.is_instruct:
                        self.messages.append({"role": "assistant", "content": accepted_text.strip()})
                    else:
                        self.raw_context += accepted_text.rstrip("\n") + "\n"

            except KeyboardInterrupt:
                print()
                break
            except Exception as e:
                print(f"\n{Colors.FAIL}Error: {e}{Colors.ENDC}")
                self.remove_hooks()


__all__ = [
    "CHAT_TEMPLATES",
    "CartridgePlayer",
    "Colors",
    "GEARBOX_PERSON_PRESETS",
    "_check_loaded_model_not_4bit",
    "_infer_loaded_model_hidden_size",
    "_is_v2_1_cartridge",
    "_manifest_is_v2_1",
    "_resolve_chassis_default_gearbox_path",
    "_resolve_chassis_gearbox_preset_path",
    "find_model_from_cache",
    "infer_model_path_from_cartridge",
    "parse_layers",
    "resolve_model_path",
]
