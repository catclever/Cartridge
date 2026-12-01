"""
Unified Dual-Backend Interactive Cartridge Player (`play.py`).

Supports both Apple Silicon MLX (`mlx`) and PyTorch/CUDA/MPS/CPU (`torch`) backends via
`pipeline.backends`, and runs v2.0 (`sae_soft_clamp` + `lexical_match_only` + `logic_prompt`),
v2.1 (Mother-Furnace multi-layer bidirectional `group_b_threshold_band` / `group_a_active_only`
with per-layer envelopes, attention-sink protection, and False Free Will v2 dynamic threshold
sensitization `theta_t = theta_base - s_t * G` + post-amnesia warmth persistence), and v2.2
(Slot 5 `bridges`: pure conjunctive dual-factor `A ⊗ B -> C` conditional dormant synaptic bridges,
`per_turn_stateless`) cartridges from a single `CartridgePlayer` interface.
"""

import argparse
import copy
from dataclasses import replace
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

try:
    import readline  # noqa: F401
except ImportError:
    pass

from pipeline.backends import (
    LEGAL_BRIDGE_STATE_MODES,
    SUPPORTED_GEARBOX_LANGS,
    AlidadeRuntimeConfig,
    CartridgeBackend,
    CartridgeRuntimeConfig,
    DynamicThresholdPlasticityController,
    FacetedConceptConfig,
    GearboxFadeSchedule,
    GearboxRuntimeConfig,
    LayerSaeSlice,
    SynapticBridgeItem,
    compose_cartridges,
    create_backend,
    get_transformer_layers,
    load_alidade_furnace_safetensors,
    load_cartridge_bundle,
    load_faceted_concepts_safetensors,
    load_gearbox_v2_safetensors,
    load_synaptic_bridge_safetensors,
    parse_layers,
    resolve_model_path,
)
from pipeline.backends.base import (
    LEGAL_V2_1_CLAMP_MODES,
    SAE_SECTION_TYPES,
    validate_v2_1_precision,
)
from pipeline.libs.config_loader import load_pipeline_config

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass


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

_QUANT_SUFFIX_RE = re.compile(
    r"[-_](?:4bit|8bit|awq|gptq|1m-4bit|int4|int8|bnb|fp16|bf16|mlx).*$",
    flags=re.IGNORECASE,
)


def _normalize_base_model_stem(model_id: str) -> str:
    if not model_id:
        return ""
    leaf = model_id.strip().rstrip("/\\").split("/")[-1]
    if leaf.startswith("models--"):
        parts = leaf.split("--")
        leaf = parts[-1] if parts else leaf
    return _QUANT_SUFFIX_RE.sub("", leaf).lower()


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

    repo_root = os.path.dirname(os.path.abspath(__file__))
    resolved_cfg_path = config_path
    if not os.path.isfile(resolved_cfg_path) and config_path == "pipeline/config.yaml":
        candidate = os.path.join(repo_root, "pipeline", "config.yaml")
        if os.path.isfile(candidate):
            resolved_cfg_path = candidate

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

    hint_stem = _normalize_base_model_stem(_extract_model_identifier(model_hint))
    if not hint_stem:
        hint_stem = _normalize_base_model_stem(model_hint)
    if not hint_stem:
        return None

    matched_rel: Optional[str] = None
    for raw_key, raw_path in gb_map.items():
        if not raw_path:
            continue
        key_stem = _normalize_base_model_stem(str(raw_key))
        if key_stem and (
            key_stem == hint_stem
            or key_stem in hint_stem
            or hint_stem in key_stem
        ):
            matched_rel = str(raw_path).strip()
            break

    if not matched_rel:
        return None

    resolved_gb = (
        matched_rel
        if os.path.isabs(matched_rel)
        else os.path.join(repo_root, matched_rel)
    )
    if os.path.isfile(resolved_gb):
        return resolved_gb
    return None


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


def _extract_model_identifier(model_path: str) -> str:
    """
    Extract the model identifier segment(s) from a repo ID, HF cache snapshot path,
    or local model folder without false-matching parent directory names (e.g. 'codebase').
    """
    if not model_path:
        return ""
    cleaned = model_path.strip().rstrip("/\\")
    if not os.path.isabs(cleaned):
        return cleaned.lower()

    parts = [p for p in cleaned.replace("\\", "/").split("/") if p]
    tokens: List[str] = []
    for i, part in enumerate(parts):
        if part.startswith("models--"):
            tokens.append(part)
        if part == "snapshots" and i > 0:
            tokens.append(parts[i - 1])
    if parts and parts[-1] != "snapshots" and (len(parts) < 2 or parts[-2] != "snapshots"):
        tokens.append(parts[-1])
    return " ".join(tokens).lower() if tokens else os.path.basename(cleaned).lower()


def find_model_from_cache(
    model_name_or_path: str,
    search_roots: Optional[Sequence[str]] = None,
    quiet: bool = False,
) -> Optional[str]:
    """
    Locate a model from a local path or HuggingFace Hub cache directories
    (`/Users/kael/Library/XDG/data/ai-models/HF/hub`, `/Users/kael/workbench/HF/hub`,
     `$HF_HUB_CACHE`, `~/.cache/huggingface/hub`).
    """
    if not model_name_or_path:
        return None

    cand_input = os.path.expanduser(model_name_or_path.strip())
    if os.path.exists(cand_input):
        resolved_local = resolve_model_path(cand_input, auto_download=False)
        if os.path.exists(resolved_local):
            return resolved_local

    roots: List[str] = []
    if search_roots is not None:
        roots.extend(os.path.expanduser(r) for r in search_roots if r)
    else:
        for env_key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
            env_val = os.environ.get(env_key)
            if env_val:
                roots.append(os.path.expanduser(env_val))
        hf_home = os.environ.get("HF_HOME")
        if hf_home:
            roots.append(os.path.join(os.path.expanduser(hf_home), "hub"))
        roots.extend(
            [
                "/Users/kael/Library/XDG/data/ai-models/HF/hub",
                "/Users/kael/Library/XDG/data/ai-models/HF",
                "/Users/kael/workbench/HF/hub",
                os.path.expanduser("~/.cache/huggingface/hub"),
            ]
        )

    if not quiet:
        print(
            f"{Colors.BLUE}Searching for model '{model_name_or_path}' in local HF cache...{Colors.ENDC}",
            flush=True,
        )

    raw_lower = model_name_or_path.strip().lower()
    repo_leaf = raw_lower.split("/")[-1]
    exact_hf_dir = (
        f"models--{raw_lower.replace('/', '--')}" if "/" in raw_lower else None
    )

    seen_roots = set()
    for root in roots:
        norm_root = os.path.abspath(root)
        if norm_root in seen_roots or not os.path.isdir(norm_root):
            continue
        seen_roots.add(norm_root)

        ranked_matches: List[tuple] = []
        try:
            entries = sorted(os.listdir(norm_root))
        except OSError:
            continue

        for dirname in entries:
            full_dir = os.path.join(norm_root, dirname)
            if not os.path.isdir(full_dir):
                continue
            dl = dirname.lower()
            if exact_hf_dir and dl == exact_hf_dir:
                ranked_matches.append((0, dirname, full_dir))
            elif dl == repo_leaf:
                ranked_matches.append((0, dirname, full_dir))
            elif dl.startswith("models--") and dl.endswith(f"--{repo_leaf}"):
                ranked_matches.append((1, dirname, full_dir))
            elif repo_leaf in dl or raw_lower in dl:
                ranked_matches.append((2, dirname, full_dir))

        ranked_matches.sort(key=lambda item: (item[0], len(item[1]), item[1]))
        for _, _, candidate_dir in ranked_matches:
            resolved = resolve_model_path(candidate_dir, auto_download=False)
            if os.path.isfile(os.path.join(resolved, "config.json")):
                if not quiet:
                    print(f"{Colors.BLUE}Found cached model: {resolved}{Colors.ENDC}", flush=True)
                return resolved

    # Final offline fallback via huggingface_hub local cache resolver
    if search_roots is None:
        try:
            resolved = resolve_model_path(model_name_or_path, auto_download=False)
            if resolved and os.path.isdir(resolved):
                return resolved
        except Exception:
            pass

    return None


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


def _is_v2_1_cartridge(cfg: CartridgeRuntimeConfig) -> bool:
    return (
        (cfg.clamp_mode in LEGAL_V2_1_CLAMP_MODES)
        or bool(cfg.bridges)
        or (cfg.alidade is not None and cfg.alidade_enabled)
        or (cfg.gearbox is not None and cfg.gearbox_enabled)
        or (cfg.faceted_concepts is not None and cfg.faceted_concepts_enabled)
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
    alidade = manifest.get("alidade") if isinstance(manifest.get("alidade"), dict) else {}
    gearbox = manifest.get("gearbox") if isinstance(manifest.get("gearbox"), dict) else {}
    concepts = manifest.get("concepts") if isinstance(manifest.get("concepts"), dict) else {}
    if isinstance(style.get("files"), dict) and style["files"]:
        return True
    if str(style.get("clamp_mode", "")).strip().lower() in LEGAL_V2_1_CLAMP_MODES:
        return True
    if cog and ("files" in cog or "file" in cog):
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
    if alidade and alidade.get("enabled", True):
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
        concept_card: Optional[Union[str, CartridgeRuntimeConfig]] = None,
        logic_card: Optional[Union[str, CartridgeRuntimeConfig]] = None,
        bridge_files: Optional[Sequence[Union[str, SynapticBridgeItem]]] = None,
        bridge_coeff: Optional[float] = None,
        no_bridges: bool = False,
        alidade_path: Optional[Union[str, AlidadeRuntimeConfig]] = None,
        no_alidade: bool = False,
        alidade_no_clutch: bool = False,
        alidade_console_scale: Optional[float] = None,
        gearbox_path: Optional[Union[str, GearboxRuntimeConfig]] = None,
        no_gearbox: bool = False,
        gearbox_lang: Optional[str] = None,
        gearbox_fade_start: Optional[int] = None,
        faceted_concepts_path: Optional[Union[str, FacetedConceptConfig]] = None,
        no_faceted_concepts: bool = False,
        concept_stage: Optional[int] = None,
        concept_top_k: Optional[int] = None,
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
        self._no_alidade_override = bool(no_alidade)
        self._alidade_no_clutch_override = bool(alidade_no_clutch)
        self._alidade_console_scale_override = (
            float(alidade_console_scale) if alidade_console_scale is not None else None
        )
        self._no_gearbox_override = bool(no_gearbox)
        self._gearbox_lang_override = (
            str(gearbox_lang).strip().lower() if gearbox_lang is not None else None
        )
        self._gearbox_fade_overridden = gearbox_fade_start is not None
        if gearbox_fade_start is not None:
            fs_int = int(gearbox_fade_start)
            self._gearbox_fade_start_override: Optional[int] = None if fs_int < 0 else fs_int
        else:
            self._gearbox_fade_start_override = None
        self._no_faceted_concepts_override = bool(no_faceted_concepts)
        if concept_stage is not None:
            cs_int = int(concept_stage)
            if cs_int < 1:
                raise ValueError(f"concept_stage must be >= 1, got {concept_stage}.")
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
            or (alidade_path is not None and not no_alidade)
            or (gearbox_path is not None and not no_gearbox)
            or (faceted_concepts_path is not None and not no_faceted_concepts)
        )
        for cand_card in (cartridge, style_card, cognition_card, concept_card, logic_card):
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

        if not base_model_hint and alidade_path is not None:
            if isinstance(alidade_path, AlidadeRuntimeConfig):
                base_model_hint = alidade_path.model_repo
            elif isinstance(alidade_path, str) and os.path.exists(alidade_path):
                try:
                    loaded_a_hint = load_alidade_furnace_safetensors(alidade_path)
                    base_model_hint = loaded_a_hint.model_repo
                except Exception:
                    pass

        if not base_model_hint and gearbox_path is not None:
            if isinstance(gearbox_path, GearboxRuntimeConfig):
                base_model_hint = gearbox_path.model_repo
            elif isinstance(gearbox_path, str) and os.path.exists(gearbox_path):
                try:
                    loaded_g_hint = load_gearbox_v2_safetensors(gearbox_path)
                    base_model_hint = loaded_g_hint.model_repo
                except Exception:
                    pass

        if not base_model_hint and faceted_concepts_path is not None:
            if isinstance(faceted_concepts_path, FacetedConceptConfig):
                base_model_hint = faceted_concepts_path.model_repo
            elif isinstance(faceted_concepts_path, str) and os.path.exists(faceted_concepts_path):
                try:
                    loaded_fc_hint = load_faceted_concepts_safetensors(faceted_concepts_path)
                    base_model_hint = loaded_fc_hint.model_repo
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
        self._alidade_cfg: Optional[AlidadeRuntimeConfig] = None
        self.alidade_enabled: bool = not self._no_alidade_override
        self.alidade_enable_clutch: bool = not self._alidade_no_clutch_override
        self.alidade_console_scale: float = (
            self._alidade_console_scale_override
            if self._alidade_console_scale_override is not None
            else 0.0
        )
        self.alidade_require_chat_turn: bool = True
        self._gearbox_cfg: Optional[GearboxRuntimeConfig] = None
        self.gearbox_enabled: bool = not self._no_gearbox_override
        self.gearbox_lang: Optional[str] = self._gearbox_lang_override
        self.gearbox_fade_start: Optional[int] = self._gearbox_fade_start_override
        self.gearbox_require_chat_turn: Optional[bool] = None
        self._faceted_concepts_cfg: Optional[FacetedConceptConfig] = None
        self.faceted_concepts_enabled: bool = not self._no_faceted_concepts_override
        self.concept_stage: Optional[int] = self._concept_stage_override
        self.concept_top_k: Optional[int] = self._concept_top_k_override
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
            if any(x is not None for x in (style_card, cognition_card, concept_card, logic_card)):
                composed = compose_cartridges(
                    cartridge,
                    style_from=style_card,
                    cognition_from=cognition_card,
                    concept_from=concept_card,
                    logic_from=logic_card,
                )
                self.load_cartridge(composed)
            else:
                self.load_cartridge(cartridge)

        if bridge_files:
            for bf in bridge_files:
                self.add_bridge(bf)

        if alidade_path is not None:
            self.mount_alidade(alidade_path)

        if gearbox_path is not None:
            self.mount_gearbox(gearbox_path)
            if self._gearbox_lang_override is not None:
                self.set_gearbox_lang(self._gearbox_lang_override)
        elif (
            auto_chassis_gearbox
            and not self._no_gearbox_override
            and self._gearbox_cfg is None
            and self._alidade_cfg is None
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
    ) -> CartridgeRuntimeConfig:
        """Load a v1, v2.0, v2.1, or v2.2 Cartridge directory (or bind an in-memory `CartridgeRuntimeConfig`)."""
        if isinstance(cartridge_or_dir, CartridgeRuntimeConfig):
            cfg = cartridge_or_dir
        else:
            cfg = load_cartridge_bundle(cartridge_or_dir)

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
            if cfg.alidade is not None:
                self._alidade_cfg = copy.deepcopy(cfg.alidade)
                self.alidade_enabled = (
                    False if self._no_alidade_override else bool(cfg.alidade_enabled)
                )
                self.alidade_enable_clutch = (
                    False if self._alidade_no_clutch_override else bool(cfg.alidade_enable_clutch)
                )
                self.alidade_console_scale = (
                    self._alidade_console_scale_override
                    if self._alidade_console_scale_override is not None
                    else float(cfg.alidade_clutch_console_scale)
                )
                self.alidade_require_chat_turn = bool(cfg.alidade_require_chat_turn)
            if cfg.gearbox is not None:
                self._gearbox_cfg = copy.deepcopy(cfg.gearbox)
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
            if cfg.faceted_concepts is not None:
                self._faceted_concepts_cfg = copy.deepcopy(cfg.faceted_concepts)
                self.faceted_concepts_enabled = (
                    False
                    if self._no_faceted_concepts_override
                    else bool(cfg.faceted_concepts_enabled)
                )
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

    def mount_alidade(
        self, path_or_cfg: Union[str, AlidadeRuntimeConfig]
    ) -> AlidadeRuntimeConfig:
        """Mount (or replace) the Console BIOS Alidade Prose Clutch from file/dir or config."""
        validate_v2_1_precision(self.precision)
        if self.model_path and self.model_path != "in-memory-model":
            validate_v2_1_precision(self.model_path)
        _check_loaded_model_not_4bit(self.model)

        if isinstance(path_or_cfg, AlidadeRuntimeConfig):
            cfg = copy.deepcopy(path_or_cfg)
        else:
            cfg = load_alidade_furnace_safetensors(str(path_or_cfg))
        self._alidade_cfg = cfg
        return cfg

    def unmount_alidade(self) -> None:
        """Unmount the Console BIOS Alidade Prose Clutch."""
        self._alidade_cfg = None
        if self.cartridge is not None:
            self.cartridge.alidade = None
        self.backend.reset_alidade_state()

    def set_alidade_enabled(self, enabled: bool) -> None:
        """Enable or disable the mounted Alidade BIOS Prose Clutch."""
        self.alidade_enabled = bool(enabled)
        if not self.alidade_enabled:
            self.backend.reset_alidade_state()

    def set_alidade_clutch(
        self, enabled: bool, console_scale: Optional[float] = None
    ) -> None:
        """Toggle L0 `clutch_p_soft` and optionally update `alidade_console_scale`."""
        self.alidade_enable_clutch = bool(enabled)
        if console_scale is not None:
            self.alidade_console_scale = float(console_scale)

    def get_last_alidade_telemetry(self) -> Dict[str, Any]:
        """Return Alidade BIOS telemetry from the most recent generation or active session."""
        return self.backend.get_last_alidade_telemetry()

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
        return cfg

    def unmount_gearbox(self) -> None:
        """Unmount the Gearbox v2 Turn-Local Ephemeral Clutch."""
        self._gearbox_cfg = None
        if self.cartridge is not None:
            self.cartridge.gearbox = None
        self.backend.reset_gearbox_state()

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

    def gearbox_active(self) -> bool:
        """Return True if a Gearbox v2 clutch is mounted and enabled."""
        gb_cfg = self._gearbox_cfg or (self.cartridge.gearbox if self.cartridge is not None else None)
        return bool(gb_cfg is not None and self.gearbox_enabled)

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
        """Set timeline stage filter (`int >= 1`) or `None` (unrestricted)."""
        if stage is not None:
            s = int(stage)
            if s < 1:
                raise ValueError(f"concept_stage must be >= 1 or None, got {stage}.")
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

    def swap_slot(
        self,
        slot: str,
        donor_cartridge_dir: Union[str, CartridgeRuntimeConfig],
    ) -> CartridgeRuntimeConfig:
        """Hot-swap a single Cartridge slot (`style`, `cognition`, `concept`, `logic`, or `bridges`) at runtime."""
        if self.cartridge is None:
            raise ValueError("Cannot swap_slot when no base cartridge is loaded.")
        slot_norm = (slot or "").strip().lower()
        if slot_norm not in ("style", "cognition", "concept", "logic", "bridges"):
            raise ValueError(
                f"Unsupported slot '{slot}'. Expected one of ('style', 'cognition', 'concept', 'logic', 'bridges')."
            )
        composed = compose_cartridges(
            self.cartridge,
            **{f"{slot_norm}_from": donor_cartridge_dir},
        )
        return self.load_cartridge(composed)

    def _format_alidade_line(self) -> str:
        a_cfg = self._alidade_cfg or (self.cartridge.alidade if self.cartridge is not None else None)
        if a_cfg is None:
            return "  - Alidade BIOS      : None"
        c_layers = sorted(a_cfg.console_slices.keys())
        clutch_str = (
            f"ON({int(a_cfg.p_clutch.shape[0])}tok)"
            if (self.alidade_enable_clutch and a_cfg.p_clutch is not None)
            else "OFF"
        )
        return (
            f"  - Alidade BIOS      : {a_cfg.alidade_id} (L{a_cfg.dial_layer}->L{c_layers}, "
            f"enabled={self.alidade_enabled}, clutch={clutch_str}, "
            f"console_scale={self.alidade_console_scale:.2f}, dz={a_cfg.gate_deadzone:.2f})"
        )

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
        return (
            f"  - Gearbox v2        : {gb_cfg.gearbox_id} ({gb_cfg.format_id}, "
            f"langs={gb_cfg.langs}, clutch={gb_cfg.available_gears()[0]}, "
            f"enabled={self.gearbox_enabled}, lang={lang_str}, fade_start={fade_step})"
        )

    def _format_concepts_line(self) -> str:
        fc_cfg = self._faceted_concepts_cfg or (
            self.cartridge.faceted_concepts if self.cartridge is not None else None
        )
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
                or self._alidade_cfg is not None
                or self._faceted_concepts_cfg is not None
            ):
                if self._gearbox_cfg is not None:
                    title = "Gearbox v2"
                elif self._faceted_concepts_cfg is not None:
                    title = "Faceted Concepts v2.3"
                else:
                    title = "Alidade BIOS"
                header = f"{Colors.GREEN}✔ {title} Standalone Active on [{self.backend.name.upper()}]{Colors.ENDC}"
                lines_sa = [header]
                if self._gearbox_cfg is not None:
                    lines_sa.append(self._format_gearbox_line())
                if self._faceted_concepts_cfg is not None:
                    lines_sa.append(self._format_concepts_line())
                if self._alidade_cfg is not None:
                    lines_sa.append(self._format_alidade_line())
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

        lines.append(self._format_alidade_line())
        lines.append(self._format_gearbox_line())
        lines.append(self._format_concepts_line())

        lines.append(
            f"  - Generation        : max_tokens={self.max_tokens}, temp={self.temp}, "
            f"output={'Step-by-step' if self.step_mode else 'Full smooth'}"
        )
        return "\n".join(lines)

    def _format_instruct_messages(self, messages: List[Dict[str, str]]) -> str:
        if getattr(self.tokenizer, "chat_template", None) and hasattr(
            self.tokenizer, "apply_chat_template"
        ):
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                try:
                    return self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                except TypeError:
                    return self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                    )
        rendered = "".join(
            f"{m.get('role', 'user').title()}: {m.get('content', '')}\n" for m in messages
        )
        return rendered + "Assistant: "

    def _build_effective_cartridge(self, concept_text: Optional[str]) -> Optional[CartridgeRuntimeConfig]:
        eff_alidade = (
            self._alidade_cfg
            if self._alidade_cfg is not None
            else (self.cartridge.alidade if self.cartridge is not None else None)
        )
        eff_gearbox = (
            self._gearbox_cfg
            if self._gearbox_cfg is not None
            else (self.cartridge.gearbox if self.cartridge is not None else None)
        )
        eff_concepts = (
            self._faceted_concepts_cfg
            if self._faceted_concepts_cfg is not None
            else (self.cartridge.faceted_concepts if self.cartridge is not None else None)
        )
        eff_fade_override: Optional[GearboxFadeSchedule] = None
        if eff_gearbox is not None and self._gearbox_fade_overridden:
            eff_fade_override = GearboxFadeSchedule(
                fade_start_step=self.gearbox_fade_start,
                fade_biases=eff_gearbox.fade_schedule.fade_biases,
            )
        elif self.cartridge is not None:
            eff_fade_override = self.cartridge.gearbox_fade_schedule_override

        if self.cartridge is None:
            has_alidade = eff_alidade is not None and self.alidade_enabled
            has_gearbox = eff_gearbox is not None and self.gearbox_enabled
            has_concepts = eff_concepts is not None and self.faceted_concepts_enabled
            if not has_alidade and not has_gearbox and not has_concepts:
                return None
            return CartridgeRuntimeConfig(
                name=(
                    "GearboxOnly"
                    if has_gearbox
                    else ("FacetedConceptsOnly" if has_concepts else "AlidadeOnly")
                ),
                version="2.3" if has_concepts else "2.2",
                base_model=self.model_path if self.model_path != "in-memory-model" else "",
                clamp_mode=(
                    "group_b_threshold_band"
                    if (has_gearbox or has_concepts)
                    else eff_alidade.clamp_mode
                ),
                alidade=eff_alidade,
                alidade_enabled=bool(self.alidade_enabled),
                alidade_enable_clutch=bool(self.alidade_enable_clutch),
                alidade_clutch_console_scale=float(self.alidade_console_scale),
                alidade_require_chat_turn=bool(self.alidade_require_chat_turn),
                gearbox=eff_gearbox,
                gearbox_enabled=bool(self.gearbox_enabled),
                gearbox_lang_override=self.gearbox_lang,
                gearbox_fade_schedule_override=eff_fade_override,
                gearbox_require_chat_turn=self.gearbox_require_chat_turn,
                faceted_concepts=eff_concepts,
                faceted_concepts_enabled=bool(self.faceted_concepts_enabled),
                concept_stage=self.concept_stage,
                concept_top_k_override=self.concept_top_k,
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
                alidade=eff_alidade,
                alidade_enabled=bool(self.alidade_enabled),
                alidade_enable_clutch=bool(self.alidade_enable_clutch),
                alidade_clutch_console_scale=float(self.alidade_console_scale),
                alidade_require_chat_turn=bool(self.alidade_require_chat_turn),
                gearbox=eff_gearbox,
                gearbox_enabled=bool(self.gearbox_enabled),
                gearbox_lang_override=self.gearbox_lang,
                gearbox_fade_schedule_override=eff_fade_override,
                gearbox_require_chat_turn=self.gearbox_require_chat_turn,
                faceted_concepts=eff_concepts,
                faceted_concepts_enabled=bool(self.faceted_concepts_enabled),
                concept_stage=self.concept_stage,
                concept_top_k_override=self.concept_top_k,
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
            alidade=eff_alidade,
            alidade_enabled=bool(self.alidade_enabled),
            alidade_enable_clutch=bool(self.alidade_enable_clutch),
            alidade_clutch_console_scale=float(self.alidade_console_scale),
            alidade_require_chat_turn=bool(self.alidade_require_chat_turn),
            gearbox=eff_gearbox,
            gearbox_enabled=bool(self.gearbox_enabled),
            gearbox_lang_override=self.gearbox_lang,
            gearbox_fade_schedule_override=eff_fade_override,
            gearbox_require_chat_turn=self.gearbox_require_chat_turn,
            faceted_concepts=eff_concepts,
            faceted_concepts_enabled=bool(self.faceted_concepts_enabled),
            concept_stage=self.concept_stage,
            concept_top_k_override=self.concept_top_k,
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

        return self.backend.generate(
            self.model,
            self.tokenizer,
            prompt=prompt_string,
            cartridge=effective_cartridge,
            max_tokens=eff_max_tokens,
            temperature=eff_temp,
            add_special_tokens=add_special_tokens,
            style_coeff=self.style_coeff,
            concept_coeff=self.concept_coeff,
            logic_coeff=self.logic_coeff,
            bridge_coeff=self.bridge_coeff,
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

    def _print_alidade_status(self) -> None:
        a_cfg = self._alidade_cfg or (self.cartridge.alidade if self.cartridge is not None else None)
        if a_cfg is None:
            print(f"{Colors.WARNING}No Alidade BIOS Prose Clutch mounted.{Colors.ENDC}")
            return
        tel = self.get_last_alidade_telemetry()
        print(
            f"{Colors.WARNING}Alidade BIOS ({a_cfg.alidade_id}, enabled={self.alidade_enabled}, "
            f"clutch={self.alidade_enable_clutch}, console_scale={self.alidade_console_scale:.2f}):{Colors.ENDC}"
        )
        print(
            f"  - L{a_cfg.dial_layer}->L{sorted(a_cfg.console_slices.keys())} | "
            f"gate_g={tel.get('gate_g', 0.0):.4f} | chat_turn={tel.get('chat_turn_detected', False)} | "
            f"clutch_attached={tel.get('clutch_attached', False)} | "
            f"console_active={tel.get('console_active', False)} | "
            f"short_circuited={tel.get('short_circuited', False)} | "
            f"steps={tel.get('console_steps', 0)}"
        )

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
        print(
            f"{Colors.WARNING}Gearbox v2 ({gb_cfg.gearbox_id}, enabled={self.gearbox_enabled}, "
            f"lang={self.gearbox_lang or 'auto'}, fade_start={fade_step}):{Colors.ENDC}"
        )
        print(
            f"  - langs={gb_cfg.langs} | clutch={gb_cfg.available_gears()} | "
            f"last_lang={tel.get('lang') or '-'} | "
            f"gate_g={tel.get('gate_g', 0.0):.4f} | clutch_active={tel.get('clutch_active', False)} | "
            f"kv=[{tel.get('clutch_kv_start')}:{tel.get('clutch_kv_end')}] | "
            f"fade_steps={tel.get('fade_steps_applied', 0)} | "
            f"decode_step={tel.get('decode_step', 0)} | "
            f"last_bias={tel.get('last_fade_bias', 0.0)} | "
            f"short_circuited={tel.get('short_circuited', False)} ({tel.get('short_circuit_reason', '')})"
        )

    def _print_concepts_status(self, explain: bool = False) -> None:
        fc_cfg = self._faceted_concepts_cfg or (
            self.cartridge.faceted_concepts if self.cartridge is not None else None
        )
        if fc_cfg is None:
            print(f"{Colors.WARNING}No Slot 4 Faceted Concept Pack mounted.{Colors.ENDC}")
            return
        tel = self.get_last_faceted_concept_telemetry()
        eff_top_k = self.concept_top_k if self.concept_top_k is not None else fc_cfg.top_k
        st_str = str(self.concept_stage) if self.concept_stage is not None else "all"
        print(
            f"{Colors.WARNING}Faceted Concepts ({fc_cfg.pack_id}, enabled={self.faceted_concepts_enabled}, "
            f"stage={st_str}, top_k={eff_top_k}):{Colors.ENDC}"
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

    def chat_loop(self) -> None:
        """Interactive terminal REPL supporting dynamic steering controls, `/warmth`, `/amnesia`, `/bridges`, `/alidade`, `/gearbox`, and `/concepts`."""
        ver_str = f"v{self.cartridge.version}" if self.cartridge is not None else "Base"
        print(
            f"\n{Colors.BOLD}--- Cartridge Player Ready [{self.backend.name.upper()} | {ver_str}] ---{Colors.ENDC}"
        )
        print(
            "Commands: /style <alpha>, /concept <val>, /logic <val>, /temp <val>, "
            "/swap_style <dir>, /warmth [val|gamma <g>|auto|reset], /amnesia, "
            "/bridges [on|off|coeff <v>|add <p>|remove <id>|reset|stats|<id> on|off], "
            "/alidade [on|off|clutch on|off|scale <v>|mount <p>|unmount|stats], "
            "/gearbox [on|off|lang <auto|zh|en|ja|fr>|fade <step|off|default>|mount <p>|unmount|stats], "
            "/concepts [on|off|stage <n|all>|topk <k>|mount <p>|unmount|stats|explain], "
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
                    self.backend.reset_gearbox_state()
                    self.backend.reset_faceted_concept_state()
                    print(
                        f"{Colors.WARNING}Context and warmth cleared "
                        f"(s_t={self.plasticity.s_t:.4f}, bridge, gearbox & concepts state reset).{Colors.ENDC}"
                    )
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
                if cmd_lower == "/alidade" or cmd_lower.startswith("/alidade "):
                    parts = user_input.split()
                    if len(parts) == 1 or parts[1].lower() in ("stats", "status", "telemetry"):
                        self._print_alidade_status()
                    elif parts[1].lower() in ("on", "off"):
                        self.set_alidade_enabled(parts[1].lower() == "on")
                        print(
                            f"{Colors.WARNING}Alidade BIOS set to "
                            f"{'ON' if self.alidade_enabled else 'OFF'}.{Colors.ENDC}"
                        )
                    elif parts[1].lower() == "clutch" and len(parts) >= 3 and parts[2].lower() in ("on", "off"):
                        self.set_alidade_clutch(parts[2].lower() == "on")
                        print(
                            f"{Colors.WARNING}Alidade L0 clutch set to "
                            f"{'ON' if self.alidade_enable_clutch else 'OFF'}.{Colors.ENDC}"
                        )
                    elif parts[1].lower() == "scale":
                        try:
                            self.set_alidade_clutch(
                                self.alidade_enable_clutch, console_scale=float(parts[2])
                            )
                            print(
                                f"{Colors.WARNING}Alidade console_scale set to "
                                f"{self.alidade_console_scale:.4f}{Colors.ENDC}"
                            )
                        except (IndexError, ValueError):
                            print("Usage: /alidade scale <val>")
                    elif parts[1].lower() == "mount":
                        if len(parts) < 3:
                            print("Usage: /alidade mount <path_or_dir>")
                        else:
                            try:
                                mounted = self.mount_alidade(" ".join(parts[2:]))
                                print(
                                    f"{Colors.GREEN}Mounted Alidade BIOS '{mounted.alidade_id}' "
                                    f"(L{mounted.dial_layer}->L{sorted(mounted.console_slices.keys())}).{Colors.ENDC}"
                                )
                            except Exception as a_err:
                                print(f"{Colors.FAIL}Failed to mount Alidade: {a_err}{Colors.ENDC}")
                    elif parts[1].lower() == "unmount":
                        self.unmount_alidade()
                        print(f"{Colors.WARNING}Alidade BIOS unmounted.{Colors.ENDC}")
                    else:
                        print(
                            "Usage: /alidade [on|off|clutch on|off|scale <v>|mount <p>|unmount|stats]"
                        )
                    continue
                if cmd_lower == "/gearbox" or cmd_lower.startswith("/gearbox "):
                    parts = user_input.split()
                    if len(parts) == 1 or parts[1].lower() in ("stats", "status", "telemetry"):
                        self._print_gearbox_status()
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
                            "Usage: /gearbox [on|off|lang <auto|zh|en|ja|fr>|fade <step|off|default>|mount <p>|unmount|stats]"
                        )
                    continue
                if cmd_lower == "/concepts" or cmd_lower.startswith("/concepts "):
                    parts = user_input.split()
                    if len(parts) == 1 or parts[1].lower() in ("stats", "status", "telemetry"):
                        self._print_concepts_status(explain=False)
                    elif parts[1].lower() == "explain":
                        self._print_concepts_status(explain=True)
                    elif parts[1].lower() in ("on", "off"):
                        self.set_faceted_concepts_enabled(parts[1].lower() == "on")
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
                            print("Usage: /concepts mount <path_or_dir>")
                        else:
                            try:
                                mounted = self.mount_faceted_concepts(" ".join(parts[2:]))
                                print(
                                    f"{Colors.GREEN}Mounted Faceted Concepts '{mounted.pack_id}' "
                                    f"(entities={len(mounted.entities)}, facets={len(mounted.facets)}).{Colors.ENDC}"
                                )
                            except Exception as fc_err:
                                print(f"{Colors.FAIL}Failed to mount Faceted Concepts: {fc_err}{Colors.ENDC}")
                    elif parts[1].lower() == "unmount":
                        self.unmount_faceted_concepts()
                        print(f"{Colors.WARNING}Faceted Concepts unmounted.{Colors.ENDC}")
                    else:
                        print(
                            "Usage: /concepts [on|off|stage <n|all>|topk <k>|mount <p>|unmount|stats|explain]"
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


def build_arg_parser(default_backend: str = "auto") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified Dual-Backend (MLX / PyTorch) Cartridge Player"
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "mlx", "torch"],
        default=default_backend,
        help="Execution backend ('auto' resolves CUDA -> Apple MLX -> CPU PyTorch)",
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=["auto", "bf16", "fp16", "8bit", "4bit"],
        default="auto",
        help="Model loading precision (used by PyTorch/CUDA and MLX 8bit in-memory quantization)",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path or HF repo ID of base model (optional if resolvable from cartridge manifest.json)",
    )
    parser.add_argument(
        "--cartridge",
        type=str,
        required=False,
        default=None,
        help="Path to Cartridge directory containing manifest.json",
    )
    parser.add_argument(
        "--style_card",
        type=str,
        default=None,
        help="Optional donor Cartridge directory to supply the Style/Thought slot",
    )
    parser.add_argument(
        "--cognition_card",
        type=str,
        default=None,
        help="Optional donor Cartridge directory to supply the Cognition slot",
    )
    parser.add_argument(
        "--concept_card",
        type=str,
        default=None,
        help="Optional donor Cartridge directory to supply the Concept slot",
    )
    parser.add_argument(
        "--logic_card",
        type=str,
        default=None,
        help="Optional donor Cartridge directory to supply the Logic slot",
    )
    parser.add_argument(
        "--bridge",
        action="append",
        default=None,
        help="Mount a Slot 5 Synaptic Bridge .safetensors file (can be passed multiple times)",
    )
    parser.add_argument(
        "--bridge_coeff",
        type=float,
        default=None,
        help="Global scaling coefficient for Slot 5 Synaptic Bridges",
    )
    parser.add_argument(
        "--no_bridges",
        action="store_true",
        help="Disable all Slot 5 Synaptic Bridges even if present in manifest",
    )
    parser.add_argument(
        "--alidade",
        type=str,
        default=None,
        help="Path to Alidade Console BIOS Prose Clutch .safetensors file or directory",
    )
    parser.add_argument(
        "--no_alidade",
        action="store_true",
        help="Disable Alidade Console BIOS Prose Clutch even if mounted or in manifest",
    )
    parser.add_argument(
        "--alidade_no_clutch",
        action="store_true",
        help="Disable L0 clutch_p_soft and fall back to Alidade console slices",
    )
    parser.add_argument(
        "--alidade_console_scale",
        type=float,
        default=None,
        help="Residual console scale when L0 Alidade clutch is active (default: 0.0)",
    )
    parser.add_argument(
        "--gearbox",
        type=str,
        default=None,
        help="Path to Gearbox v2 Turn-Local Ephemeral Clutch .safetensors file or directory",
    )
    parser.add_argument(
        "--no_gearbox",
        action="store_true",
        help="Disable Gearbox v2 Turn-Local Ephemeral Clutch even if mounted or in manifest",
    )
    parser.add_argument(
        "--gearbox_lang",
        type=str,
        choices=["zh", "en", "ja", "fr"],
        default=None,
        help="Override Gearbox v2 deterministic language router",
    )
    parser.add_argument(
        "--gearbox_fade_start",
        type=int,
        default=None,
        help="Override decode step at which Gearbox v2 additive mask fade starts (use -1 for no fade)",
    )
    parser.add_argument(
        "--faceted_concepts",
        type=str,
        default=None,
        help="Path to Slot 4 Faceted Concept Pack .safetensors file or directory",
    )
    parser.add_argument(
        "--concept_stage",
        type=int,
        default=None,
        help="Timeline stage lock (int >= 1) for Slot 4 Faceted Concepts",
    )
    parser.add_argument(
        "--concept_top_k",
        type=int,
        default=None,
        help="Override Slot 4 Faceted Concepts winning facet top_k (int >= 1)",
    )
    parser.add_argument(
        "--no_faceted_concepts",
        action="store_true",
        help="Disable Slot 4 Faceted Concepts even if mounted or in manifest",
    )
    parser.add_argument(
        "--instruct",
        type=str,
        choices=["true", "false", "auto"],
        default="auto",
        help="Use instruct chat template ('auto' checks model name and tokenizer.chat_template)",
    )
    parser.add_argument(
        "--template",
        type=str,
        choices=["chatml", "llama2", "llama3", "default"],
        default=None,
        help="Force a specific chat template",
    )
    parser.add_argument(
        "--style_coeff",
        type=float,
        default=None,
        help="Override style coefficient / alpha (defaults to cartridge manifest, typically 1.0)",
    )
    parser.add_argument(
        "--concept_coeff",
        type=float,
        default=None,
        help="Override concept steering coefficient",
    )
    parser.add_argument(
        "--logic_coeff",
        type=float,
        default=None,
        help="Override logic soft prompt scaling coefficient",
    )
    parser.add_argument(
        "--warmth",
        type=float,
        default=None,
        help="Initial False Free Will v2 warmth s_0 in [0.0, 1.0]",
    )
    parser.add_argument(
        "--warmth_gamma",
        type=float,
        default=None,
        help="Per-turn exponential warmth decay gamma in (0.0, 1.0)",
    )
    parser.add_argument(
        "--no_auto_warmth",
        action="store_true",
        help="Disable automatic endogenous prompt resonance warmth triggering",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate per turn (default: 256)",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7; use 0.0 for greedy)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="pipeline/config.yaml",
        help="Path to pipeline YAML config for chassis defaults (default: pipeline/config.yaml)",
    )
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    default_backend: str = "auto",
) -> None:
    parser = build_arg_parser(default_backend=default_backend)
    args = parser.parse_args(argv)

    if (
        not args.cartridge
        and not args.bridge
        and not args.alidade
        and not args.gearbox
        and not args.faceted_concepts
    ):
        parser.error("Provide --cartridge, --bridge, --alidade, --gearbox, and/or --faceted_concepts.")

    try:
        player = CartridgePlayer(
            model_path=args.model_path,
            cartridge=args.cartridge,
            backend=args.backend,
            precision=args.precision,
            instruct_mode=args.instruct,
            template=args.template,
            style_coeff=args.style_coeff,
            concept_coeff=args.concept_coeff,
            logic_coeff=args.logic_coeff,
            max_tokens=args.max_tokens,
            temperature=args.temp,
            warmth=args.warmth,
            warmth_gamma=args.warmth_gamma,
            no_auto_warmth=args.no_auto_warmth,
            style_card=args.style_card,
            cognition_card=args.cognition_card,
            concept_card=args.concept_card,
            logic_card=args.logic_card,
            bridge_files=args.bridge,
            bridge_coeff=args.bridge_coeff,
            no_bridges=args.no_bridges,
            alidade_path=args.alidade,
            no_alidade=args.no_alidade,
            alidade_no_clutch=args.alidade_no_clutch,
            alidade_console_scale=args.alidade_console_scale,
            gearbox_path=args.gearbox,
            no_gearbox=args.no_gearbox,
            gearbox_lang=args.gearbox_lang,
            gearbox_fade_start=args.gearbox_fade_start,
            faceted_concepts_path=args.faceted_concepts,
            no_faceted_concepts=args.no_faceted_concepts,
            concept_stage=args.concept_stage,
            concept_top_k=args.concept_top_k,
            config_path=args.config,
        )
    except ValueError as err:
        print(f"{Colors.FAIL}✘ {err}{Colors.ENDC}")
        return

    player.chat_loop()


__all__ = [
    "CHAT_TEMPLATES",
    "CartridgePlayer",
    "Colors",
    "build_arg_parser",
    "find_model_from_cache",
    "infer_model_path_from_cartridge",
    "main",
    "parse_layers",
    "resolve_model_path",
]


if __name__ == "__main__":
    main()
