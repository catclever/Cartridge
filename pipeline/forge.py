"""
Unified Cartridge v2.3 Card Forge CLI & Orchestrator (`pipeline/forge.py`).

Orchestrates book-to-cartridge forging for the Cartridge v2.3「Two-Engine Chassis × Four-Slot」
architecture (`manifest.json` `"version": "2.3"`):
  - Optional Canonical `BookSoulLedger` (`--book_ledger`) implementing the
    "Read Book Once, Fill Both Slots" protocol: derives Slot 3 `AttitudeSceneReplyPack`
    and exports `<work_dir>/slot2_projected_quotes.jsonl` for Slot 2 `#033` downstream
    readiness without re-reading or re-mining the book.
  - Slot 1 (`style`): `StyleMiner` (`mine_style_pairs_from_book` + `mine_style_slices_from_pairs`)
    strictly on `PP-MSAE B_delta` (or full-partition `Qwen-Scope` when `d_content == 0`).
  - Slot 2 (`cognition`): `cognition_miner` (`extract_cognition_pairs_from_book` +
    `mine_cognition_slices_from_pairs`) strictly on `Qwen-Scope W64K` / `B_content`.
  - Slot 3 (`attitude`): Native Route 1 Whole-Book Dual-Pole `AttitudeSceneReplyPack` data
    layer (`_work/attitude/`, `compiled: false` ready for upstream `invoker ValueTree` / `#028`),
    OR derived from `--book_ledger`, OR pluggable `BaseAttitudeAssembler` plugin seam.
  - Slot 4 (`concepts`): Decoupled v2.4 `ConceptCapsulePack` (Step 1 whole-book `world_base`
    cached under `_work/capsules/world_base/` + optional Step 2 per-persona `character_private`
    epistemic overlays cached under `_work/capsules/overlays/<persona>/`), or legacy
    `FacetedConceptConfig` bundled via `--concepts_pack`.
  - ZERO legacy static `logic` or pseudo-`concept` slices (`concept_slices=None`, `logic_slices=None`).
  - Post-assembly factory gates (`compute_topic_leakage_rate`, `compute_4gram_repetition_rate`,
    and optional `compute_perplexity_gate`) recorded directly into `assembly_report.json`.
"""

import argparse
import copy
import json
import logging
import os
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

if not __package__:
    _REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from pipeline.evaluate import (
    DEFAULT_MODERN_TRANSFER_PROMPTS,
    _read_prompts_from_path,
    compute_4gram_repetition_rate,
    compute_perplexity_gate,
    compute_pre_assistant_perplexity_gate,
    compute_topic_leakage_rate,
)
from pipeline.libs.config_loader import is_placeholder_secret, load_pipeline_config
from pipeline.libs.hf_resolver import normalize_model_stem, validate_v2_1_precision
from pipeline.libs.llm_client import LLMClient
from pipeline.libs.sae_loader import PretrainedSAE
from pipeline.libs.text_utils import (
    dedup_terms,
    detect_book_language,
    resolve_book_path,
)
from pipeline.miners.attitude import (
    AttitudeLintReport,
    AttitudeSceneReplyPack,
    BaseAttitudeAssembler,
    generate_blind_base_replies,
    lint_attitude_pack,
    load_attitude_pack,
    mine_attitude_pairs_from_book,
    save_attitude_pack,
)
from pipeline.miners.attitude.layer_finder import (
    LEGAL_ATTENTION_POLICIES,
)
from pipeline.miners.attitude.value_forest_compiler import (
    LEGAL_SHELL_MODES,
    ValueForestAttitudeAssembler,
)
from pipeline.miners.book_soul_ledger import (
    BookSoulLedger,
    load_book_soul_ledger,
)
from pipeline.miners.capsules import (
    CapsuleLintReport,
    ConceptCapsulePack,
    lint_capsule_pack,
    load_capsule_pack,
    merge_capsule_packs,
    mine_capsules_from_book,
    mine_persona_overlay,
    save_capsule_pack,
)
from pipeline.miners.capsules.atlas_assembler import compile_concept_atlas_v2
from pipeline.miners.cognition_miner import (
    _parse_sae_map_spec,
    extract_cognition_pairs_from_book,
    filter_cognition_pairs,
    load_cognition_pairs_json,
    mine_cognition_slices_from_pairs,
    save_cognition_pairs_json,
)
from pipeline.miners.cognition_book_activator import mine_book_activator_slot2_bank
from pipeline.miners.cognition_multitopic import (
    mine_slot2_multitopic_bank,
)
from pipeline.miners.faceted_concepts import (
    FacetedConceptConfig,
    load_faceted_concepts_safetensors,
)
from pipeline.miners.soul_assembler import assemble_v2_1_soul_cartridge
from pipeline.miners.style_miner import (
    get_default_cliche_register_texts,
    get_default_plain_neg_texts,
    mine_style_pairs_from_book,
    mine_style_slices_from_pairs,
)
from pipeline.runtime.backend_abc import CartridgeBackend, create_backend, get_transformer_layers
from pipeline.runtime.bundle_io import (
    CartridgeRuntimeConfig,
    _layer_slice_to_tensors,
    load_cartridge_bundle,
)
from pipeline.runtime.slices import validate_clamp_mode
from pipeline.runtime.cohab_decoupling import (
    LEGAL_COHAB_MODES,
    apply_cohab_mode_to_banks,
    scale_value_tree_bank_doses,
)
from pipeline.runtime.concept_atlas_v2 import (
    DEFAULT_CONCEPT_V2_FUSION_LAYERS,
    DEFAULT_CONCEPT_V2_PROBE_LAYERS,
    LEGAL_CONCEPT_V2_ONE_HOP_MODES,
    LEGAL_CONCEPT_V2_ROUTER_MODES,
    AutoTermIndex,
    ConceptAtlasV2Config,
    DynamicAbsorptionPolicy,
    OneHopFollowPolicy,
)
from pipeline.runtime.gearbox import GearboxFadeSchedule
from pipeline.runtime.player import CartridgePlayer
from pipeline.runtime.book_activator import (
    DEFAULT_BOOK_ACTIVATOR_ALPHAS,
    DEFAULT_BOOK_ACTIVATOR_LAYERS,
    DEFAULT_BOOK_ACTIVATOR_MAX_DELTA_RATIO,
    BookActivatorSlot2Bank,
)
from pipeline.runtime.slot2_cognition import Slot2CognitionBank
from pipeline.runtime.slot3_attitude import (
    LEGAL_CROSS_TREE_MODES,
    LeadAntiCapitulationSpec,
    MultiLayerValueTreeBank,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("cartridge.forge")

ALLOWED_FORGE_SLOTS: Tuple[str, ...] = ("style", "cognition", "attitude", "concepts")
DEFAULT_MAX_DELTA_RATIO_BY_LAYER: Dict[int, float] = {15: 0.22, 18: 0.25, 24: 0.22}
DEFAULT_TIER_A_WIKI_GZ: str = os.environ.get("CARTRIDGE_TIER_A_WIKI_GZ", "")
DEFAULT_TIER_A_LIT_GZ: str = os.environ.get("CARTRIDGE_TIER_A_LIT_GZ", "")


def _expand_env_placeholder_str(value: Any) -> Any:
    """Expand `${VAR}` or `${VAR:-default}` placeholders in config strings."""
    if not isinstance(value, str):
        return value
    s = value.strip()
    m = re.match(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}$", s)
    if m:
        var_name, fallback = m.group(1), m.group(2)
        env_val = os.environ.get(var_name, "")
        return env_val if env_val else (fallback or "")
    return value


def _parse_int_layers_arg(raw: Optional[Union[str, Sequence[int]]]) -> Optional[List[int]]:
    """Parse optional CSV string (e.g. `'15,20,22'`) or integer sequence into sorted unique layers."""
    if raw is None:
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        return sorted({int(tok.strip()) for tok in re.split(r"[,\s]+", s) if tok.strip()})
    vals = [int(x) for x in raw]
    return sorted(set(vals)) if vals else None


def _is_qwen3_8b_model(model_path: str) -> bool:
    """Return True iff `model_path` normalizes to Qwen3-8B (where [20]/[20,22,24] defaults apply)."""
    stem = normalize_model_stem(model_path).replace("_", "-")
    return stem == "qwen3-8b" or stem.startswith("qwen3-8b-")


def _resolve_slot3_auto_layers_flag(
    *,
    explicit_flag: Optional[bool],
    config_setting: Any,
    has_explicit_layers: bool,
    model_path: str,
) -> bool:
    """
    Resolve effective `auto_layers` boolean for Slot 3 ValueForest compilation:
      1. Explicit `--slot3_probe_layers` / `--slot3_steer_layers` ALWAYS take precedence
         and disable auto layer discovery (`False`).
      2. Explicit `slot3_auto_layers` (`True` / `False`) takes precedence over config.
      3. Config `auto_layer_finder` supports `false`, `true`, or `"auto"` (which enables
         auto discovery automatically when `model_path` is not Qwen3-8B).
    """
    if has_explicit_layers:
        return False
    if explicit_flag is not None:
        return bool(explicit_flag)
    if isinstance(config_setting, bool):
        return config_setting
    raw = str(config_setting or "false").strip().lower()
    if raw in ("true", "1", "yes", "on"):
        return True
    if raw == "auto":
        return not _is_qwen3_8b_model(model_path)
    return False


def _resolve_optional_tier_a_path(
    explicit_path: Optional[str],
    default_path: str,
) -> Optional[str]:
    """Use explicit Tier-A path if passed, else auto-detect `default_path` if present on disk."""
    if explicit_path is not None:
        cleaned = str(explicit_path).strip()
        return cleaned if cleaned else None
    return default_path if os.path.isfile(default_path) else None


def _resolve_effective_language(
    book_text: str,
    *,
    language: str = "auto",
    style_payload: Optional[Mapping[str, Any]] = None,
    cognition_payload: Optional[Mapping[str, Any]] = None,
) -> str:
    """Resolve `'zh'` or `'en'` from explicit flag, extracted payloads, or book text."""
    lang_norm = str(language or "auto").strip().lower()
    if lang_norm in ("zh", "en"):
        return lang_norm

    for payload in (style_payload, cognition_payload):
        if isinstance(payload, Mapping):
            cand = str(payload.get("language") or "").strip().lower()
            if cand in ("zh", "en"):
                return cand

    return detect_book_language(book_text, default="en")


def _resolve_forge_defaults(config_path: str, resolved_language: str) -> Dict[str, Any]:
    """
    Read `forge:` default mother-furnace SAE maps and style layer roles from `config_path`.
    Safely returns empty dicts when `config_path` is missing or lacks a `forge:` section.
    """
    empty: Dict[str, Any] = {
        "default_model": None,
        "style_sae_map": {},
        "cognition_sae_map": {},
        "style_layer_roles": {},
        "slot1_style": {},
        "slot2_cognition": {},
        "slot3_attitude": {},
        "slot4_concepts": {},
    }
    if not config_path:
        return empty

    resolved_cfg_path = config_path
    if not os.path.isfile(resolved_cfg_path) and config_path == "pipeline/config.yaml":
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        candidate = os.path.join(repo_root, "pipeline", "config.yaml")
        if os.path.isfile(candidate):
            resolved_cfg_path = candidate

    if not os.path.isfile(resolved_cfg_path):
        return empty

    try:
        cfg = load_pipeline_config(resolved_cfg_path)
    except Exception as exc:
        logger.warning(f"Could not load forge defaults from '{resolved_cfg_path}': {exc}")
        return empty

    forge_cfg = cfg.get("forge") if isinstance(cfg, Mapping) else None
    if not isinstance(forge_cfg, Mapping):
        return empty

    default_maps = forge_cfg.get("default_sae_maps")
    style_map: Dict[int, Any] = {}
    cognition_map: Dict[int, Any] = {}
    if isinstance(default_maps, Mapping):
        style_key = "style_zh" if str(resolved_language).strip().lower() == "zh" else "style_en"
        raw_style = default_maps.get(style_key)
        if isinstance(raw_style, Mapping):
            style_map = {
                int(k): _expand_env_placeholder_str(v)
                for k, v in raw_style.items()
                if v is not None
            }
        raw_cog = default_maps.get("cognition")
        if isinstance(raw_cog, Mapping):
            cognition_map = {
                int(k): _expand_env_placeholder_str(v)
                for k, v in raw_cog.items()
                if v is not None
            }

    raw_roles = forge_cfg.get("default_style_layer_roles")
    style_roles: Dict[int, str] = {}
    if isinstance(raw_roles, Mapping):
        style_roles = {
            int(k): str(v).strip().lower()
            for k, v in raw_roles.items()
            if str(v or "").strip()
        }

    raw_s1 = forge_cfg.get("slot1_style")
    slot1_cfg: Dict[str, Any] = dict(raw_s1) if isinstance(raw_s1, Mapping) else {}
    raw_s2 = forge_cfg.get("slot2_cognition")
    slot2_cfg: Dict[str, Any] = dict(raw_s2) if isinstance(raw_s2, Mapping) else {}
    raw_s3 = forge_cfg.get("slot3_attitude")
    slot3_cfg: Dict[str, Any] = dict(raw_s3) if isinstance(raw_s3, Mapping) else {}
    raw_s4 = forge_cfg.get("slot4_concepts")
    slot4_cfg: Dict[str, Any] = dict(raw_s4) if isinstance(raw_s4, Mapping) else {}

    default_model = forge_cfg.get("default_model")
    return {
        "default_model": str(default_model).strip() if default_model else None,
        "style_sae_map": style_map,
        "cognition_sae_map": cognition_map,
        "style_layer_roles": style_roles,
        "slot1_style": slot1_cfg,
        "slot2_cognition": slot2_cfg,
        "slot3_attitude": slot3_cfg,
        "slot4_concepts": slot4_cfg,
    }


_dedup_terms = dedup_terms


def _parse_slots(slots: Union[str, Sequence[str]]) -> List[str]:
    if isinstance(slots, str):
        raw_items = [p.strip().lower() for p in re.split(r"[,\s]+", slots) if p.strip()]
    else:
        raw_items = [str(p).strip().lower() for p in slots if str(p).strip()]
    if not raw_items:
        raise ValueError("At least one slot must be specified in --slots.")

    parsed: List[str] = []
    seen: Set[str] = set()
    for slot in raw_items:
        if slot not in ALLOWED_FORGE_SLOTS:
            raise ValueError(
                f"Unsupported slot '{slot}'. Allowed slots: {ALLOWED_FORGE_SLOTS}."
            )
        if slot not in seen:
            seen.add(slot)
            parsed.append(slot)
    return parsed


_resolve_book_path = resolve_book_path


def _parse_entity_terms_arg(entity_terms: Optional[Union[str, Sequence[str]]]) -> List[str]:
    if not entity_terms:
        return []
    if isinstance(entity_terms, (list, tuple, set)):
        return _dedup_terms(list(entity_terms))
    raw = str(entity_terms).strip()
    if not raw:
        return []
    if os.path.isfile(raw):
        ext = os.path.splitext(raw)[1].lower()
        if ext == ".json":
            with open(raw, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return _dedup_terms(data)
            if isinstance(data, dict):
                return _dedup_terms(data.get("entity_terms") or data.get("entities") or [])
            return []
        return _dedup_terms(_read_prompts_from_path(raw))
    return _dedup_terms(re.split(r"[,，\n]+", raw))


def _parse_concept_stages_arg(
    concept_stages: Optional[Union[str, Sequence[Any]]],
) -> Optional[Union[str, List[Any]]]:
    if concept_stages is None:
        return None
    if isinstance(concept_stages, str):
        raw = concept_stages.strip()
        if not raw:
            return None
        if raw.startswith("[") or raw.startswith("{"):
            parsed = json.loads(raw)
            if isinstance(parsed, Mapping) and "stages" in parsed:
                return list(parsed["stages"])
            if isinstance(parsed, list):
                return parsed
            raise ValueError("Invalid JSON for concept_stages; expected list or {'stages': [...]}.")
        return raw
    return list(concept_stages)


def _persona_cache_slug(persona_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.\-\u4e00-\u9fff]+", "_", str(persona_id or "").strip()).strip("_")
    return slug or "persona"


def _stages_cache_signature(parsed_stages: Any) -> Optional[str]:
    if parsed_stages is None:
        return None
    if isinstance(parsed_stages, str):
        return f"file:{os.path.abspath(parsed_stages)}"
    return json.dumps(parsed_stages, ensure_ascii=False, sort_keys=True)


def _resolve_llm_client(
    llm_client: Optional[Any],
    config_path: str,
) -> LLMClient:
    if llm_client is not None:
        return llm_client
    cfg = load_pipeline_config(config_path)
    client = LLMClient(cfg.get("llm") or {})
    if is_placeholder_secret(client.api_key):
        raise ValueError(
            "CARTRIDGE_LLM_API_KEY is not configured (and no cached extraction pairs were found in work_dir)."
        )
    return client


def _load_cached_style_pairs(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
    pairs = raw.get("data") if isinstance(raw.get("data"), list) else raw.get("pairs", [])
    if not pairs:
        return None
    return {
        "pairs": list(pairs),
        "entity_terms": list(meta.get("entity_terms") or raw.get("entity_terms") or []),
        "language": str(meta.get("language") or raw.get("language") or "auto"),
    }


_GENERIC_AUTO_ENTITY_STOPWORDS: Set[str] = {
    "narrator",
    "author",
    "unknown",
    "other",
    "system",
    "user",
    "assistant",
    "none",
    "null",
    "book",
    "en_book",
    "zh_book",
    "test",
    "sample",
    "novel",
    "text",
    "input",
    "tmp",
    "unnamed",
    "旁白",
    "叙述者",
    "作者",
    "无",
    "未知",
    "其他",
    "大人",
    "大人们",
    "人们",
    "人类",
    "孩子",
    "孩子们",
    "地球人",
    "先生",
    "同伴",
    "归期",
    "归程",
}

_AUTO_ENTITY_SPLIT_RE = re.compile(r"[,，/·•・\-—:：()（）【】\[\]《》\s]+")


def _is_valid_auto_entity_term(term: str) -> bool:
    t = str(term or "").strip()
    if not t:
        return False
    low = t.lower()
    if low in _GENERIC_AUTO_ENTITY_STOPWORDS:
        return False
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in t)
    if has_cjk:
        return len(t) >= 2
    if any(ch.isdigit() for ch in t):
        return len(t) >= 2
    return len(t) >= 3


def _extract_clean_entity_terms_from_title(raw_title: str) -> List[str]:
    """Extract deduplicated clean entity/title terms from a book or capsule title."""
    cleaned = str(raw_title or "").strip()
    if not cleaned:
        return []
    raw_terms: List[str] = [cleaned]
    try:
        raw_terms.extend(AutoTermIndex._extract_title_terms(cleaned))
    except Exception:
        pass
    for seg in _AUTO_ENTITY_SPLIT_RE.split(cleaned):
        if seg.strip():
            raw_terms.append(seg.strip())
    return _dedup_terms([t for t in raw_terms if _is_valid_auto_entity_term(t)])


def _collect_metadata_entity_terms(meta: Optional[Mapping[str, Any]]) -> List[str]:
    if not isinstance(meta, Mapping):
        return []
    collected: List[str] = []
    for key in ("entity_terms", "entities", "aliases", "characters", "personas"):
        val = meta.get(key)
        if isinstance(val, (list, tuple, set)):
            for item in val:
                s = str(item or "").strip()
                if _is_valid_auto_entity_term(s):
                    collected.append(s)
        elif isinstance(val, str) and val.strip():
            for seg in re.split(r"[,，\n]+", val):
                if _is_valid_auto_entity_term(seg):
                    collected.append(seg.strip())
    return _dedup_terms(collected)


def _collect_ledger_entity_terms(ledger_obj: Optional[BookSoulLedger]) -> List[str]:
    """Extract book/character entity terms from a `BookSoulLedger` so entity blacklisting is never skipped."""
    if ledger_obj is None:
        return []
    terms: List[str] = []
    if ledger_obj.book_title:
        terms.extend(_extract_clean_entity_terms_from_title(ledger_obj.book_title))
    if ledger_obj.source_book:
        stem = os.path.splitext(os.path.basename(str(ledger_obj.source_book)))[0]
        if _is_valid_auto_entity_term(stem):
            terms.extend(_extract_clean_entity_terms_from_title(stem))
    terms.extend(_collect_metadata_entity_terms(ledger_obj.metadata))
    for entry in ledger_obj.entries:
        vs = str(entry.voice_source or "").strip()
        if _is_valid_auto_entity_term(vs):
            terms.append(vs)
        terms.extend(_collect_metadata_entity_terms(entry.metadata))
    return _dedup_terms(terms)


def _resolve_base_card_dir(
    base_card: Optional[Union[str, CartridgeRuntimeConfig]],
    base_cfg: Optional[CartridgeRuntimeConfig],
) -> Optional[str]:
    if isinstance(base_card, str) and os.path.isdir(base_card):
        return base_card
    if base_cfg is not None and base_cfg.cartridge_dir and os.path.isdir(base_cfg.cartridge_dir):
        return base_cfg.cartridge_dir
    return None


def _collect_auto_entity_terms(
    *,
    book_title_hint: Optional[str] = None,
    ledger_obj: Optional[BookSoulLedger] = None,
    attitude_pack_obj: Optional[AttitudeSceneReplyPack] = None,
    capsule_pack_obj: Optional[ConceptCapsulePack] = None,
    concepts_cfg: Optional[FacetedConceptConfig] = None,
    base_card: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    base_cfg: Optional[CartridgeRuntimeConfig] = None,
) -> List[str]:
    """
    [BUG FIX - Auto-Populate entity_terms Across Book/Ledger/Capsule/BaseCard (#042)]
    1. Problem fixed: Zero-LLM ledger forging previously returned `entity_terms=[]`, silently
       skipping `find_entity_contaminated_features` and leaking topic/entity-tinted features.
    2. Resolution: Collect and deduplicate entity terms from book/ledger metadata, attitude
       voice sources, capsule titles/aliases (`ConceptCapsulePack`, `ConceptAtlasV2Config`,
       `FacetedConceptConfig`), and `base_card` disk files (`concept_atlas_v2_config.json`,
       `capsules.jsonl`, `scene_reply_pairs.jsonl`, `assembly_report.json`).
    3. Caveat: Generic non-entity roles/filenames (`narrator`, `大人`, `book`, etc.) and
       1-char CJK tokens are filtered out to prevent false-positive substring matches.
    """
    terms: List[str] = []

    if book_title_hint and _is_valid_auto_entity_term(book_title_hint):
        terms.extend(_extract_clean_entity_terms_from_title(book_title_hint))

    terms.extend(_collect_ledger_entity_terms(ledger_obj))

    if attitude_pack_obj is not None:
        if attitude_pack_obj.book_title:
            terms.extend(_extract_clean_entity_terms_from_title(attitude_pack_obj.book_title))
        terms.extend(_collect_metadata_entity_terms(attitude_pack_obj.metadata))
        for pair in attitude_pack_obj.pairs:
            vs = str(pair.voice_source or "").strip()
            if _is_valid_auto_entity_term(vs):
                terms.append(vs)

    def _collect_from_capsule_pack(pack: Optional[ConceptCapsulePack]) -> None:
        if pack is None:
            return
        for p in pack.personas or ():
            if _is_valid_auto_entity_term(p):
                terms.append(str(p).strip())
        terms.extend(_collect_metadata_entity_terms(pack.metadata))
        for cap in pack.capsules or ():
            terms.extend(_extract_clean_entity_terms_from_title(cap.title))

    def _collect_from_faceted(fc: Optional[FacetedConceptConfig]) -> None:
        if fc is None:
            return
        # [BUG FIX - FacetedConceptConfig.entities Mapping Schema (#042)]
        # 1. Problem fixed: `FacetedConceptConfig.entities` is a `Dict[str, ConceptEntityCore]`
        #    whose values expose `entity_id` and `anchor_aliases` (not a list of objects with
        #    `canonical_name`/`aliases`), causing `AttributeError` when forging with `--concepts_pack`.
        # 2. Resolution: Iterate `.values()` when `fc.entities` is a Mapping and collect
        #    `anchor_aliases`, `aliases`, `canonical_name`, and `entity_id` safely.
        # 3. Caveat: Keep `exclude_aliases` excluded from positive entity terms.
        raw_ents = fc.entities.values() if isinstance(fc.entities, Mapping) else (fc.entities or ())
        for ent in raw_ents:
            if isinstance(ent, str):
                if _is_valid_auto_entity_term(ent):
                    terms.append(ent)
                continue
            for attr_name in ("canonical_name", "entity_id"):
                val = getattr(ent, attr_name, None)
                if isinstance(val, str) and _is_valid_auto_entity_term(val):
                    terms.append(val)
            for list_attr in ("anchor_aliases", "aliases"):
                vals = getattr(ent, list_attr, None) or ()
                for al in vals:
                    if isinstance(al, str) and _is_valid_auto_entity_term(al):
                        terms.append(al)

    _collect_from_capsule_pack(capsule_pack_obj)
    _collect_from_faceted(concepts_cfg)

    if base_cfg is not None:
        if base_cfg.name and _is_valid_auto_entity_term(base_cfg.name):
            terms.extend(_extract_clean_entity_terms_from_title(base_cfg.name))
        _collect_from_capsule_pack(base_cfg.capsule_pack)
        _collect_from_faceted(base_cfg.faceted_concepts)
        if base_cfg.concept_atlas is not None:
            terms.extend(_collect_metadata_entity_terms(base_cfg.concept_atlas.metadata))
            for entry in base_cfg.concept_atlas.entries or ():
                terms.extend(_extract_clean_entity_terms_from_title(entry.capsule.title))
        if base_cfg.attitude_pack is not None:
            if base_cfg.attitude_pack.book_title:
                terms.extend(_extract_clean_entity_terms_from_title(base_cfg.attitude_pack.book_title))
            for pair in base_cfg.attitude_pack.pairs:
                vs = str(pair.voice_source or "").strip()
                if _is_valid_auto_entity_term(vs):
                    terms.append(vs)

    base_dir = _resolve_base_card_dir(base_card, base_cfg)
    if base_dir is not None:
        atlas_cfg_path = os.path.join(base_dir, "concepts", "concept_atlas_v2_config.json")
        if os.path.isfile(atlas_cfg_path):
            try:
                with open(atlas_cfg_path, "r", encoding="utf-8") as f:
                    atlas_json = json.load(f)
                if isinstance(atlas_json, Mapping):
                    terms.extend(_collect_metadata_entity_terms(atlas_json.get("metadata")))
                    for item in atlas_json.get("entries") or ():
                        if not isinstance(item, Mapping):
                            continue
                        cap_dict = item.get("capsule") if isinstance(item.get("capsule"), Mapping) else item
                        if isinstance(cap_dict, Mapping):
                            if cap_dict.get("title"):
                                terms.extend(_extract_clean_entity_terms_from_title(str(cap_dict["title"])))
                            terms.extend(_collect_metadata_entity_terms(cap_dict))
                        terms.extend(_collect_metadata_entity_terms(item))
            except Exception as exc:
                logger.warning(f"Could not read base_card atlas config '{atlas_cfg_path}': {exc}")

        capsules_jsonl_path = os.path.join(base_dir, "concepts", "capsules.jsonl")
        if os.path.isfile(capsules_jsonl_path):
            try:
                with open(capsules_jsonl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        s = line.strip()
                        if not s:
                            continue
                        rec = json.loads(s)
                        if isinstance(rec, Mapping):
                            if rec.get("title"):
                                terms.extend(_extract_clean_entity_terms_from_title(str(rec["title"])))
                            terms.extend(_collect_metadata_entity_terms(rec))
            except Exception as exc:
                logger.warning(f"Could not read base_card capsules '{capsules_jsonl_path}': {exc}")

        att_jsonl_path = os.path.join(base_dir, "attitude", "scene_reply_pairs.jsonl")
        if os.path.isfile(att_jsonl_path):
            try:
                with open(att_jsonl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        s = line.strip()
                        if not s:
                            continue
                        rec = json.loads(s)
                        if isinstance(rec, Mapping):
                            vs = str(rec.get("voice_source") or "").strip()
                            if _is_valid_auto_entity_term(vs):
                                terms.append(vs)
            except Exception as exc:
                logger.warning(f"Could not read base_card attitude pairs '{att_jsonl_path}': {exc}")

        asm_rep_path = os.path.join(base_dir, "assembly_report.json")
        if os.path.isfile(asm_rep_path):
            try:
                with open(asm_rep_path, "r", encoding="utf-8") as f:
                    asm_json = json.load(f)
                if isinstance(asm_json, Mapping):
                    extra_sec = asm_json.get("extra")
                    if isinstance(extra_sec, Mapping):
                        terms.extend(_collect_metadata_entity_terms(extra_sec))
            except Exception as exc:
                logger.warning(f"Could not read base_card assembly_report '{asm_rep_path}': {exc}")

    return _dedup_terms(terms)


def _collect_base_reply_negatives(
    *,
    ledger_obj: Optional[BookSoulLedger] = None,
    attitude_pack_obj: Optional[AttitudeSceneReplyPack] = None,
    base_card: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    base_cfg: Optional[CartridgeRuntimeConfig] = None,
    max_base_replies: int = 60,
    exclude_texts: Optional[Set[str]] = None,
) -> List[str]:
    """
    Harvest up to `max_base_replies` unique non-empty `base_reply` strings from `ledger_obj`,
    `attitude_pack_obj`, `base_cfg.attitude_pack`, or `<base_card>/attitude/scene_reply_pairs.jsonl`
    for anti-cliché & bidirectional Style negative-suppression mining.
    """
    limit = max(0, int(max_base_replies))
    if limit == 0:
        return []
    seen: Set[str] = set(exclude_texts or ())
    harvested: List[str] = []

    def _add_reply(raw: Any) -> bool:
        br = str(raw or "").strip()
        if br and br not in seen:
            seen.add(br)
            harvested.append(br)
            return len(harvested) >= limit
        return False

    if ledger_obj is not None:
        for entry in ledger_obj.entries:
            if _add_reply(entry.base_reply):
                return harvested

    if attitude_pack_obj is not None:
        for pair in attitude_pack_obj.pairs:
            if _add_reply(pair.base_reply):
                return harvested

    if base_cfg is not None and base_cfg.attitude_pack is not None:
        for pair in base_cfg.attitude_pack.pairs:
            if _add_reply(pair.base_reply):
                return harvested

    base_dir = _resolve_base_card_dir(base_card, base_cfg)
    if base_dir is not None:
        att_jsonl_path = os.path.join(base_dir, "attitude", "scene_reply_pairs.jsonl")
        if os.path.isfile(att_jsonl_path):
            try:
                with open(att_jsonl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        s = line.strip()
                        if not s:
                            continue
                        rec = json.loads(s)
                        if isinstance(rec, Mapping) and _add_reply(rec.get("base_reply")):
                            return harvested
            except Exception as exc:
                logger.warning(f"Could not harvest base_reply from '{att_jsonl_path}': {exc}")

    return harvested


def _build_ledger_style_pairs(
    ledger_obj: BookSoulLedger,
    *,
    language: str,
    max_pairs: int = 120,
    extra_entity_terms: Optional[Sequence[str]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Build zero-LLM, polarity-agnostic contrastive `(raw_quote, plain_neg)` style pairs directly
    from all verified `BookSoulLedger` entries (`len >= 12`, preserving book-wide prose rhythm
    across positive, neutral, and negative quotes) paired cyclically against neutral factual text,
    while auto-populating `entity_terms` from ledger metadata and voice sources.
    """
    quotes: List[str] = []
    seen_all: Set[str] = set()
    for entry in ledger_obj.entries:
        if not entry.quote_verified:
            continue
        q = str(entry.raw_quote or "").strip()
        if not q or len(q) < 12:
            continue
        if q not in seen_all:
            seen_all.add(q)
            quotes.append(q)

    if not quotes:
        return None
    if max_pairs is not None and int(max_pairs) > 0:
        quotes = quotes[: int(max_pairs)]

    plain_negs = get_default_plain_neg_texts(language)
    pairs = [
        {
            "positive": q,
            "negative": plain_negs[idx % len(plain_negs)],
            "reason": "ledger_verified_quote_vs_plain_neg",
        }
        for idx, q in enumerate(quotes)
    ]
    ledger_entities = _collect_ledger_entity_terms(ledger_obj)
    if extra_entity_terms:
        ledger_entities = _dedup_terms(list(ledger_entities) + list(extra_entity_terms))
    return {
        "pairs": pairs,
        "entity_terms": ledger_entities,
        "language": language,
        "stats": {
            "source": "book_soul_ledger",
            "ledger_id": ledger_obj.ledger_id,
            "num_pairs": len(pairs),
            "num_entity_terms": len(ledger_entities),
        },
    }


def _save_cached_style_pairs(path: str, payload: Mapping[str, Any], source: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    out = {
        "meta": {
            "source": source,
            "language": str(payload.get("language", "auto")),
            "count": len(payload.get("pairs") or ()),
            "entity_terms": list(payload.get("entity_terms") or ()),
            "stats": dict(payload.get("stats") or {}),
        },
        "data": list(payload.get("pairs") or ()),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


ALLOWED_SLOT2_SOURCES = ("auto", "book_ledger", "book_activator", "legacy_sae")


def _parse_layer_alpha_csv(
    raw: Optional[Union[str, Mapping[Any, Any]]],
) -> Optional[Dict[int, float]]:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        return {int(k): float(v) for k, v in raw.items()}
    s = str(raw).strip()
    if not s:
        return None
    if s.startswith("{"):
        parsed = json.loads(s)
        return {int(k): float(v) for k, v in parsed.items()}
    out: Dict[int, float] = {}
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        sep = ":" if ":" in tok else "="
        if sep not in tok:
            raise ValueError(
                f"Invalid --book_activator_alpha_by_layer entry '{tok}'; expected 'layer:alpha' (e.g. '18:0.14,20:0.16,22:0.16')."
            )
        k_s, v_s = tok.split(sep, 1)
        out[int(k_s.strip())] = float(v_s.strip())
    return out or None


def forge_cartridge(
    *,
    book: str,
    output_dir: str,
    name: Optional[str] = None,
    slots: Union[str, Sequence[str]] = "style,cognition",
    language: str = "auto",
    backend: Union[str, CartridgeBackend] = "auto",
    model_path: str = "Qwen/Qwen3-8B",
    precision: str = "auto",
    style_sae_map: Optional[Union[str, Mapping[int, Any]]] = None,
    cognition_sae_map: Optional[Union[str, Mapping[int, Any]]] = None,
    attitude_sae_map: Optional[Union[str, Mapping[int, Any]]] = None,
    attitude_pack: Optional[Union[str, AttitudeSceneReplyPack]] = None,
    book_ledger: Optional[Union[str, BookSoulLedger]] = None,
    book_ledger_slot2_profile: str = "all",
    quotes_jsonl: Optional[str] = None,
    cohab_mode: str = "mode_a",
    slot2_layers: Optional[Union[str, Sequence[int]]] = None,
    slot2_beta_neg: float = 0.0,
    slot2_source: str = "auto",
    book_activator_k: int = 32,
    book_activator_cog_keep_ratio: float = 0.55,
    book_activator_window_tokens: int = 1024,
    book_activator_min_left_tokens: int = 256,
    book_activator_alpha_by_layer: Optional[Union[str, Mapping[Any, Any]]] = None,
    slot3_res_scale: Optional[float] = None,
    slot3_probe_layers: Optional[Union[str, Sequence[int]]] = None,
    slot3_steer_layers: Optional[Union[str, Sequence[int]]] = None,
    slot3_auto_layers: Optional[bool] = None,
    slot3_layer_cache_dir: Optional[str] = None,
    slot3_attention_policy: Optional[str] = None,
    slot3_shell_mode: Optional[str] = None,
    slot3_cross_tree_mode: Optional[str] = None,
    blind_base_replies_path: Optional[str] = None,
    disable_lead_anti: bool = False,
    tier_a_wiki_gz: Optional[str] = None,
    tier_a_lit_gz: Optional[str] = None,
    legacy_sae_cognition: bool = False,
    skip_attitude_compile: bool = False,
    strict_attitude_lint: bool = False,
    generate_attitude_base_replies: bool = False,
    attitude_max_positive: int = 65,
    attitude_max_negative: int = 25,
    attitude_max_neutral: int = 12,
    concepts_pack: Optional[Union[str, FacetedConceptConfig]] = None,
    capsule_pack: Optional[Union[str, ConceptCapsulePack]] = None,
    known_ip: bool = False,
    concept_personas: Optional[Union[str, Sequence[str]]] = None,
    concept_stages: Optional[Union[str, Sequence[Any]]] = None,
    strict_capsule_lint: bool = False,
    skip_concept_compile: bool = False,
    concept_router: Optional[str] = None,
    concept_1hop: Optional[str] = None,
    concept_probe_layers: Optional[Union[str, Sequence[int]]] = None,
    concept_fusion_layers: Optional[Union[str, Sequence[int]]] = None,
    base_card: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    work_dir: Optional[str] = None,
    config_path: str = "pipeline/config.yaml",
    extract_only: bool = False,
    skip_gate: bool = False,
    ppl_texts_file: Optional[str] = None,
    ppl_texts: Optional[Sequence[str]] = None,
    max_ppl_ratio: float = 1.25,
    max_rep4: float = 0.02,
    entity_terms: Optional[Union[str, Sequence[str]]] = None,
    max_chunks: Optional[int] = None,
    max_pairs: int = 100,
    chunk_chars: int = 4500,
    chunk_overlap: int = 250,
    auto_download: bool = False,
    style_layer_roles: Optional[Mapping[int, str]] = None,
    style_alpha: Optional[float] = None,
    style_alpha_neg: Optional[float] = None,
    style_max_ratio: Optional[float] = None,
    style_clamp_mode: Optional[str] = None,
    style_num_features: Optional[int] = None,
    style_num_neg_features: Optional[int] = None,
    style_max_pos_rate: Optional[float] = None,
    style_cliche_filter: Optional[bool] = None,
    style_cliche_texts: Optional[Sequence[str]] = None,
    cognition_alpha_pos: float = 2.8,
    cognition_alpha_neg: float = 1.3,
    cognition_max_ratio: float = 0.18,
    max_delta_ratio_by_layer: Optional[Mapping[int, float]] = None,
    attitude_assembler: Optional[BaseAttitudeAssembler] = None,
    llm_client: Optional[Any] = None,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    gate_prompts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Unified Cartridge v2.3 Forge entrypoint (`forge_cartridge`).
    """
    validate_v2_1_precision(precision)
    validate_v2_1_precision(model_path)

    eff_cohab_mode = str(cohab_mode or "mode_a").strip().lower()
    if eff_cohab_mode not in LEGAL_COHAB_MODES:
        raise ValueError(
            f"Unsupported cohab_mode '{cohab_mode}'. Expected one of {LEGAL_COHAB_MODES}."
        )
    if slot3_res_scale is not None:
        s3_scale_chk = float(slot3_res_scale)
        if not np.isfinite(s3_scale_chk) or s3_scale_chk < 0.0:
            raise ValueError(f"slot3_res_scale must be finite and >= 0, got {slot3_res_scale}.")
    if slot3_attention_policy is not None:
        ap_norm = str(slot3_attention_policy).strip()
        if ap_norm not in LEGAL_ATTENTION_POLICIES:
            raise ValueError(
                f"Unsupported slot3_attention_policy '{slot3_attention_policy}'. "
                f"Expected one of {LEGAL_ATTENTION_POLICIES}."
            )
    if slot3_shell_mode is not None:
        sm_norm = str(slot3_shell_mode).strip().lower()
        if sm_norm not in LEGAL_SHELL_MODES:
            raise ValueError(
                f"Unsupported slot3_shell_mode '{slot3_shell_mode}'. "
                f"Expected one of {LEGAL_SHELL_MODES}."
            )
    if slot3_cross_tree_mode is not None:
        ctm_norm = str(slot3_cross_tree_mode).strip().lower()
        if ctm_norm not in LEGAL_CROSS_TREE_MODES:
            raise ValueError(
                f"Unsupported slot3_cross_tree_mode '{slot3_cross_tree_mode}'. "
                f"Expected one of {LEGAL_CROSS_TREE_MODES}."
            )
    if concept_router is not None:
        cr_norm = str(concept_router).strip()
        if cr_norm and cr_norm not in LEGAL_CONCEPT_V2_ROUTER_MODES:
            raise ValueError(
                f"Illegal concept_router '{concept_router}'; expected one of {LEGAL_CONCEPT_V2_ROUTER_MODES}."
            )
    if concept_1hop is not None:
        ch_norm = str(concept_1hop).strip()
        if ch_norm and ch_norm not in LEGAL_CONCEPT_V2_ONE_HOP_MODES:
            raise ValueError(
                f"Illegal concept_1hop '{concept_1hop}'; expected one of {LEGAL_CONCEPT_V2_ONE_HOP_MODES}."
            )
    if style_clamp_mode is not None:
        validate_clamp_mode(style_clamp_mode, allow_legacy_v2_0=False)

    requested_slots = _parse_slots(slots)
    if attitude_assembler is not None and not isinstance(attitude_assembler, BaseAttitudeAssembler):
        raise TypeError(
            f"attitude_assembler must be an instance of BaseAttitudeAssembler, "
            f"got {type(attitude_assembler).__name__}."
        )

    book_path = _resolve_book_path(book)
    with open(book_path, "r", encoding="utf-8") as f:
        book_text = f.read()

    card_name = str(name).strip() if name else os.path.splitext(os.path.basename(book_path))[0]
    eff_work_dir = work_dir or os.path.join(output_dir, "_work")
    os.makedirs(eff_work_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    base_cfg: Optional[CartridgeRuntimeConfig] = None
    if base_card is not None:
        base_cfg = (
            base_card
            if isinstance(base_card, CartridgeRuntimeConfig)
            else load_cartridge_bundle(str(base_card))
        )

    explicit_entities = _parse_entity_terms_arg(entity_terms)
    discovered_entities: List[str] = list(explicit_entities)

    active_llm: Optional[Any] = llm_client

    def _get_llm() -> Any:
        nonlocal active_llm
        active_llm = _resolve_llm_client(active_llm, config_path)
        return active_llm

    # --- Phase 1: Text Extraction / Cache Loading / BookSoulLedger Projection ---
    ledger_obj: Optional[BookSoulLedger] = None
    slot2_projected_quotes_path: Optional[str] = None
    slot2_projected_quotes_count: int = 0
    if book_ledger is not None:
        ledger_obj = (
            book_ledger
            if isinstance(book_ledger, BookSoulLedger)
            else load_book_soul_ledger(str(book_ledger))
        )
        projected_slot2 = ledger_obj.project_slot2_quotes(profile=book_ledger_slot2_profile)
        slot2_projected_quotes_count = len(projected_slot2)
        slot2_projected_quotes_path = os.path.join(eff_work_dir, "slot2_projected_quotes.jsonl")
        with open(slot2_projected_quotes_path, "w", encoding="utf-8") as f:
            for sq in projected_slot2:
                f.write(json.dumps(sq.to_dict(), ensure_ascii=False) + "\n")

    style_pairs_payload: Optional[Dict[str, Any]] = None
    if "style" in requested_slots:
        style_cache_path = os.path.join(eff_work_dir, "style_data.json")
        style_pairs_payload = _load_cached_style_pairs(style_cache_path)
        if style_pairs_payload is None and llm_client is None and ledger_obj is not None:
            ledger_lang = (
                str(language).strip().lower()
                if str(language or "auto").strip().lower() in ("zh", "en")
                else (
                    ledger_obj.language
                    if ledger_obj.language in ("zh", "en")
                    else detect_book_language(book_text, default="en")
                )
            )
            style_pairs_payload = _build_ledger_style_pairs(
                ledger_obj,
                language=ledger_lang,
                max_pairs=max(int(max_pairs), 120),
            )
            if style_pairs_payload is not None:
                _save_cached_style_pairs(style_cache_path, style_pairs_payload, source=book_path)
        if style_pairs_payload is None:
            style_pairs_payload = mine_style_pairs_from_book(
                book_text,
                _get_llm(),
                language=language,
                chunk_chars=chunk_chars,
                chunk_overlap=chunk_overlap,
                max_chunks=max_chunks,
                max_pairs=max_pairs,
            )
            _save_cached_style_pairs(style_cache_path, style_pairs_payload, source=book_path)
        discovered_entities.extend(style_pairs_payload.get("entity_terms") or ())

    norm_slot2_source = str(slot2_source or "auto").strip().lower()
    if norm_slot2_source not in ALLOWED_SLOT2_SOURCES:
        raise ValueError(
            f"Unsupported slot2_source='{slot2_source}'. Expected one of {ALLOWED_SLOT2_SOURCES}."
        )
    has_slot2_quotes_source = (ledger_obj is not None) or bool(quotes_jsonl)
    if norm_slot2_source == "book_activator":
        use_book_activator_slot2 = ("cognition" in requested_slots) and (not bool(legacy_sae_cognition))
        use_multitopic_slot2 = False
    elif norm_slot2_source == "book_ledger":
        use_book_activator_slot2 = False
        use_multitopic_slot2 = ("cognition" in requested_slots) and (not bool(legacy_sae_cognition))
        if use_multitopic_slot2 and not has_slot2_quotes_source:
            raise ValueError(
                "slot2_source='book_ledger' requires --book_ledger or --quotes_jsonl."
            )
    elif norm_slot2_source == "legacy_sae":
        use_book_activator_slot2 = False
        use_multitopic_slot2 = False
    else:
        use_book_activator_slot2 = False
        use_multitopic_slot2 = (
            ("cognition" in requested_slots)
            and (not bool(legacy_sae_cognition))
            and has_slot2_quotes_source
        )
    use_compiled_slot2 = use_multitopic_slot2 or use_book_activator_slot2

    cognition_pairs_payload: Optional[Dict[str, Any]] = None
    if "cognition" in requested_slots and not use_compiled_slot2:
        cog_cache_path = os.path.join(eff_work_dir, "cognition_pairs.json")
        if os.path.isfile(cog_cache_path):
            loaded_cog = load_cognition_pairs_json(cog_cache_path)
            if loaded_cog.get("pairs"):
                cognition_pairs_payload = loaded_cog
        if cognition_pairs_payload is None:
            cognition_pairs_payload = extract_cognition_pairs_from_book(
                book_text,
                _get_llm(),
                language=language,
                chunk_chars=chunk_chars,
                chunk_overlap=chunk_overlap,
                max_chunks=max_chunks,
                max_pairs=max_pairs,
                entity_terms=explicit_entities,
            )
            save_cognition_pairs_json(cog_cache_path, cognition_pairs_payload, source=book_path)
        discovered_entities.extend(cognition_pairs_payload.get("entity_terms") or ())

    merged_entities = _dedup_terms(discovered_entities)
    if cognition_pairs_payload is not None and merged_entities:
        clean_cog_pairs, _ = filter_cognition_pairs(
            cognition_pairs_payload["pairs"],
            entity_terms=merged_entities,
        )
        cognition_pairs_payload["pairs"] = clean_cog_pairs

    if concepts_pack is not None and capsule_pack is not None:
        raise ValueError("Cannot specify both legacy --concepts_pack and --capsule_pack.")

    attitude_recipes: Optional[List[Any]] = None
    attitude_pack_obj: Optional[AttitudeSceneReplyPack] = None
    attitude_mining_report: Optional[Dict[str, Any]] = None
    attitude_lint_report: Optional[AttitudeLintReport] = None
    attitude_pack_dir: Optional[str] = None
    attitude_cache_hit: Optional[bool] = None
    attitude_from_book: bool = False

    if "attitude" in requested_slots and attitude_assembler is not None:
        attitude_recipes = attitude_assembler.extract_recipes(
            book_text,
            _get_llm(),
            language=language,
            max_chunks=max_chunks,
            entity_terms=merged_entities,
        )
    elif attitude_pack is not None:
        if isinstance(attitude_pack, AttitudeSceneReplyPack):
            attitude_pack_obj = attitude_pack
        else:
            attitude_pack_dir = str(attitude_pack)
            attitude_pack_obj = load_attitude_pack(attitude_pack_dir)
    elif "attitude" in requested_slots and ledger_obj is not None:
        attitude_pack_obj = ledger_obj.project_slot3_attitude_pack(require_scene=True)
        if not attitude_pack_obj.pairs:
            raise ValueError(
                f"BookSoulLedger '{ledger_obj.ledger_id}' yielded 0 Slot 3 pairs with populated scene/persona_reply."
            )
        att_cache_dir = os.path.join(eff_work_dir, "attitude")
        attitude_pack_dir = att_cache_dir
        attitude_cache_hit = True
        attitude_from_book = True
        save_attitude_pack(attitude_pack_obj, att_cache_dir)
    elif "attitude" in requested_slots:
        att_cache_dir = os.path.join(eff_work_dir, "attitude")
        att_manifest_path = os.path.join(att_cache_dir, "attitude_pack_manifest.json")
        attitude_pack_dir = att_cache_dir
        attitude_cache_hit = False
        attitude_from_book = True

        if os.path.isfile(att_manifest_path):
            try:
                cand_att = load_attitude_pack(att_cache_dir)
                if len(cand_att.pairs) > 0:
                    attitude_pack_obj = cand_att
                    attitude_cache_hit = True
            except Exception as exc:
                logger.warning(f"Ignoring invalid cached attitude pack at '{att_cache_dir}': {exc}")

        if attitude_pack_obj is None:
            attitude_pack_obj, attitude_mining_report = mine_attitude_pairs_from_book(
                book_text,
                _get_llm(),
                book_title=card_name,
                pack_id=f"{card_name}_attitude",
                language=language,
                chunk_chars=int(chunk_chars),
                chunk_overlap=int(chunk_overlap),
                max_chunks=max_chunks,
                max_positive=int(attitude_max_positive),
                max_negative=int(attitude_max_negative),
                max_neutral=int(attitude_max_neutral),
                strict_lint=bool(strict_attitude_lint),
            )
            save_attitude_pack(
                attitude_pack_obj,
                att_cache_dir,
                linter_report=attitude_mining_report.get("linter_report"),
            )
            with open(
                os.path.join(att_cache_dir, "attitude_mining_report.json"),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(attitude_mining_report, f, ensure_ascii=False, indent=2)
    elif base_cfg is not None:
        attitude_pack_obj = base_cfg.attitude_pack

    if attitude_pack_obj is not None:
        attitude_lint_report = lint_attitude_pack(
            attitude_pack_obj,
            book_text=book_text if attitude_from_book else None,
            strict=bool(strict_attitude_lint),
        )
        if not attitude_lint_report.passed:
            att_issues = (
                list(attitude_lint_report.errors)
                + (list(attitude_lint_report.warnings) if strict_attitude_lint else [])
            )
            raise ValueError(
                f"Slot 'attitude' AttitudeDataLinter failed (strict={bool(strict_attitude_lint)}): {att_issues}"
            )

    # Resolve / Mine Slot 4 Concepts (legacy FacetedConceptConfig or v2.4 Decoupled ConceptCapsulePack)
    concepts_cfg: Optional[FacetedConceptConfig] = None
    capsule_pack_obj: Optional[ConceptCapsulePack] = None
    capsule_mining_report: Optional[Dict[str, Any]] = None
    capsule_lint_report: Optional[CapsuleLintReport] = None
    concepts_pack_dir: Optional[str] = None
    world_base_pack_dir: Optional[str] = None
    persona_overlay_dirs: Dict[str, str] = {}
    world_base_cache_hit: Optional[bool] = None

    parsed_personas = _parse_entity_terms_arg(concept_personas)
    parsed_stages = _parse_concept_stages_arg(concept_stages)
    stages_sig = _stages_cache_signature(parsed_stages)
    fresh_mining_requested = bool(
        parsed_stages is not None or parsed_personas or known_ip
    )

    if concepts_pack is not None:
        if isinstance(concepts_pack, FacetedConceptConfig):
            concepts_cfg = concepts_pack
        else:
            concepts_cfg = load_faceted_concepts_safetensors(str(concepts_pack))
    elif capsule_pack is not None:
        if isinstance(capsule_pack, ConceptCapsulePack):
            capsule_pack_obj = capsule_pack
        else:
            concepts_pack_dir = str(capsule_pack)
            capsule_pack_obj = load_capsule_pack(concepts_pack_dir)
    elif "concepts" in requested_slots:
        if (
            base_cfg is not None
            and (base_cfg.faceted_concepts is not None or base_cfg.capsule_pack is not None)
            and not fresh_mining_requested
        ):
            concepts_cfg = base_cfg.faceted_concepts
            capsule_pack_obj = base_cfg.capsule_pack
        else:
            capsules_cache_dir = os.path.join(eff_work_dir, "capsules")
            world_base_dir = os.path.join(capsules_cache_dir, "world_base")
            world_base_manifest = os.path.join(world_base_dir, "capsule_pack_manifest.json")
            overlays_root_dir = os.path.join(capsules_cache_dir, "overlays")
            world_base_pack_dir = world_base_dir

            # Step 1: Always load or mine pure whole-book `world_base` cache under _work/capsules/world_base/
            world_base_pack: Optional[ConceptCapsulePack] = None
            wb_mining_report: Optional[Dict[str, Any]] = None
            world_base_cache_hit = False

            if os.path.isfile(world_base_manifest):
                try:
                    cand_wb = load_capsule_pack(world_base_dir)
                    cache_valid = (
                        len(cand_wb.capsules) > 0
                        and cand_wb.source_pack_counts().get("character_private", 0) == 0
                        and (not known_ip or cand_wb.domain_kind == "known_ip")
                        and (stages_sig is None or cand_wb.metadata.get("stages_signature") == stages_sig)
                    )
                    if cache_valid:
                        world_base_pack = cand_wb
                        world_base_cache_hit = True
                except Exception as exc:
                    logger.warning(f"Ignoring invalid cached world_base at '{world_base_dir}': {exc}")

            if world_base_pack is None:
                world_base_pack, wb_mining_report = mine_capsules_from_book(
                    book_text,
                    _get_llm(),
                    world_id=card_name,
                    pack_id=f"{card_name}_world_base",
                    language=language,
                    known_ip=bool(known_ip),
                    personas=None,
                    stages=parsed_stages,
                    focus_entities=explicit_entities,
                    chunk_chars=chunk_chars,
                    chunk_overlap=chunk_overlap,
                    max_chunks=max_chunks,
                    tokenizer=tokenizer,
                    strict_lint=bool(strict_capsule_lint),
                    overlay_mode="decoupled",
                )
                if stages_sig is not None:
                    world_base_pack.metadata["stages_signature"] = stages_sig
                save_capsule_pack(
                    world_base_dir,
                    world_base_pack,
                    linter_report=wb_mining_report.get("linter_report"),
                )
                with open(
                    os.path.join(world_base_dir, "capsule_mining_report.json"),
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump(wb_mining_report, f, ensure_ascii=False, indent=2)

            # Step 2: Optional decoupled per-persona `character_private` overlays under _work/capsules/overlays/<persona>/
            overlay_reports: Dict[str, Any] = {}
            if not parsed_personas:
                capsule_pack_obj = world_base_pack
                concepts_pack_dir = world_base_dir
            else:
                overlay_packs: List[ConceptCapsulePack] = []
                working_wb_pack = world_base_pack
                for persona_id in parsed_personas:
                    p_dir = os.path.join(overlays_root_dir, _persona_cache_slug(persona_id))
                    p_manifest = os.path.join(p_dir, "capsule_pack_manifest.json")
                    persona_overlay_dirs[persona_id] = p_dir

                    cached_ov: Optional[ConceptCapsulePack] = None
                    if world_base_cache_hit and os.path.isfile(p_manifest):
                        try:
                            cand_ov = load_capsule_pack(p_dir)
                            if (
                                cand_ov.world_id == world_base_pack.world_id
                                and cand_ov.metadata.get("pack_role") == "persona_overlay"
                                and cand_ov.metadata.get("source_world_base_pack_id")
                                in (None, world_base_pack.pack_id)
                            ):
                                cached_ov = cand_ov
                        except Exception as exc:
                            logger.warning(
                                f"Ignoring invalid cached persona overlay at '{p_dir}': {exc}"
                            )

                    if cached_ov is not None:
                        overlay_packs.append(cached_ov)
                        overlay_reports[persona_id] = {
                            "persona_id": persona_id,
                            "overlay_pack_id": cached_ov.pack_id,
                            "num_overrides": len(cached_ov.capsules),
                            "cache_hit": True,
                        }
                    else:
                        ov_pack, working_wb_pack, ov_rep = mine_persona_overlay(
                            working_wb_pack,
                            persona_id,
                            _get_llm(),
                            book_text=book_text,
                            stages=parsed_stages,
                            language=language,
                            tokenizer=tokenizer,
                            strict_lint=bool(strict_capsule_lint),
                            pack_id=f"{card_name}__{_persona_cache_slug(persona_id)}_overlay",
                        )
                        save_capsule_pack(
                            p_dir,
                            ov_pack,
                            linter_report=ov_rep.get("merged_linter_report"),
                        )
                        with open(
                            os.path.join(p_dir, "persona_overlay_report.json"),
                            "w",
                            encoding="utf-8",
                        ) as f:
                            json.dump(ov_rep, f, ensure_ascii=False, indent=2)
                        overlay_packs.append(ov_pack)
                        overlay_reports[persona_id] = {**ov_rep, "cache_hit": False}

                capsule_pack_obj = merge_capsule_packs(
                    [working_wb_pack] + overlay_packs,
                    pack_id=f"{card_name}_capsules",
                    world_id=world_base_pack.world_id,
                    domain_kind=world_base_pack.domain_kind,
                    on_id_conflict="namespace",
                )
                capsule_pack_obj.personas = list(
                    dict.fromkeys([*capsule_pack_obj.personas, *parsed_personas])
                )
                concepts_pack_dir = capsules_cache_dir

            resolved_snapshot_lint = lint_capsule_pack(
                capsule_pack_obj,
                tokenizer=tokenizer,
                strict=bool(strict_capsule_lint),
            )
            save_capsule_pack(
                capsules_cache_dir,
                capsule_pack_obj,
                linter_report=resolved_snapshot_lint,
            )
            capsule_mining_report = {
                "world_base_cache_hit": bool(world_base_cache_hit),
                "world_base_dir": world_base_dir,
                "world_base_mining_report": wb_mining_report,
                "persona_overlay_dirs": dict(persona_overlay_dirs),
                "overlay_reports": overlay_reports,
                "num_capsules": len(capsule_pack_obj.capsules),
                "source_pack_counts": capsule_pack_obj.source_pack_counts(),
                "linter_report": resolved_snapshot_lint.to_dict(),
            }
            with open(
                os.path.join(capsules_cache_dir, "capsule_mining_report.json"),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(capsule_mining_report, f, ensure_ascii=False, indent=2)
    elif base_cfg is not None:
        concepts_cfg = base_cfg.faceted_concepts
        capsule_pack_obj = base_cfg.capsule_pack

    if capsule_pack_obj is not None:
        capsule_lint_report = lint_capsule_pack(
            capsule_pack_obj,
            tokenizer=tokenizer,
            strict=bool(strict_capsule_lint),
        )
        if not capsule_lint_report.passed:
            issues = (
                list(capsule_lint_report.errors)
                + (list(capsule_lint_report.hard_warnings) + list(capsule_lint_report.warnings) if strict_capsule_lint else [])
            )
            raise ValueError(
                f"Slot 'concepts' CapsuleDataLinter failed (strict={bool(strict_capsule_lint)}): {issues}"
            )

    # Merge auto-populated entity terms from book/ledger/attitude/capsules/base_card (#042)
    auto_entities = _collect_auto_entity_terms(
        book_title_hint=card_name,
        ledger_obj=ledger_obj,
        attitude_pack_obj=attitude_pack_obj,
        capsule_pack_obj=capsule_pack_obj,
        concepts_cfg=concepts_cfg,
        base_card=base_card,
        base_cfg=base_cfg,
    )
    if auto_entities:
        merged_entities = _dedup_terms(list(merged_entities) + list(auto_entities))

    if extract_only:
        summary_path = os.path.join(eff_work_dir, "extraction_summary.json")
        summary = {
            "status": "extract_only",
            "book": book_path,
            "work_dir": eff_work_dir,
            "slots": requested_slots,
            "entity_terms": merged_entities,
            "book_ledger_id": ledger_obj.ledger_id if ledger_obj is not None else None,
            "book_ledger_entries_count": len(ledger_obj.entries) if ledger_obj is not None else 0,
            "quotes_jsonl": quotes_jsonl,
            "use_multitopic_slot2": bool(use_multitopic_slot2),
            "use_book_activator_slot2": bool(use_book_activator_slot2),
            "slot2_source": norm_slot2_source,
            "cohab_mode": eff_cohab_mode,
            "slot2_projected_quotes_path": slot2_projected_quotes_path,
            "slot2_projected_quotes_count": slot2_projected_quotes_count,
            "style_pairs_count": len((style_pairs_payload or {}).get("pairs") or ()),
            "cognition_pairs_count": len((cognition_pairs_payload or {}).get("pairs") or ()),
            "attitude_recipes_count": len(attitude_recipes or ()),
            "attitude_pairs_count": len(attitude_pack_obj.pairs) if attitude_pack_obj is not None else 0,
            "attitude_polarity_counts": (
                attitude_pack_obj.polarity_counts() if attitude_pack_obj is not None else {}
            ),
            "attitude_lint_passed": (
                bool(attitude_lint_report.passed) if attitude_lint_report is not None else None
            ),
            "attitude_pack_dir": attitude_pack_dir,
            "concepts_capsules_count": len(capsule_pack_obj.capsules) if capsule_pack_obj is not None else 0,
            "concepts_lint_passed": (
                bool(capsule_lint_report.passed) if capsule_lint_report is not None else None
            ),
            "concepts_pack_dir": concepts_pack_dir,
            "world_base_pack_dir": world_base_pack_dir,
            "world_base_cache_hit": world_base_cache_hit,
            "persona_overlay_dirs": dict(persona_overlay_dirs),
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        return summary

    # --- Phase 2: Resolve SAEs ---
    effective_lang = _resolve_effective_language(
        book_text,
        language=language,
        style_payload=style_pairs_payload,
        cognition_payload=cognition_pairs_payload,
    )
    forge_defaults = _resolve_forge_defaults(config_path, effective_lang)

    eff_style_sae_spec: Optional[Union[str, Mapping[int, Any]]] = style_sae_map
    if (
        eff_style_sae_spec is None
        and "style" in requested_slots
        and forge_defaults.get("style_sae_map")
    ):
        eff_style_sae_spec = forge_defaults["style_sae_map"]

    eff_cog_sae_spec: Optional[Union[str, Mapping[int, Any]]] = (
        cognition_sae_map if not use_compiled_slot2 else None
    )
    if (
        eff_cog_sae_spec is None
        and "cognition" in requested_slots
        and not use_compiled_slot2
        and forge_defaults.get("cognition_sae_map")
    ):
        eff_cog_sae_spec = forge_defaults["cognition_sae_map"]

    style_sae_by_layer = _parse_sae_map_spec(eff_style_sae_spec, auto_download=auto_download)
    cog_sae_by_layer = (
        _parse_sae_map_spec(eff_cog_sae_spec, auto_download=auto_download)
        if not use_compiled_slot2
        else {}
    )
    att_sae_by_layer = _parse_sae_map_spec(attitude_sae_map, auto_download=auto_download)

    if "style" in requested_slots and not style_sae_by_layer:
        raise ValueError("Slot 'style' requested, but --style_sae_map was not provided.")
    if "cognition" in requested_slots and not use_compiled_slot2 and not cog_sae_by_layer:
        raise ValueError("Slot 'cognition' requested, but --cognition_sae_map was not provided.")

    # Determine whether Slot 3 should run default ValueForest compilation (#049 + #050 v2):
    # - Requires >= 3 positive/neutral pairs so small unit-test packs with skip_gate=True
    #   (test_attitude_route1_v2_6.py & test_book_soul_ledger_v2.py) keep zero-model data-pack export.
    att_pos_neu_count = (
        len(attitude_pack_obj.positive_and_neutral_pairs())
        if attitude_pack_obj is not None
        else 0
    )
    att_has_ready_base_replies = (
        attitude_pack_obj is not None
        and att_pos_neu_count >= 3
        and all(
            bool(p.base_reply and p.base_reply.strip())
            for p in attitude_pack_obj.positive_and_neutral_pairs()
        )
    )
    should_compile_slot3_vf = (
        "attitude" in requested_slots
        and attitude_assembler is None
        and not extract_only
        and not bool(skip_attitude_compile)
        and attitude_pack_obj is not None
        and att_pos_neu_count >= 3
        and (
            ledger_obj is not None
            or attitude_pack is not None
            or att_has_ready_base_replies
            or bool(generate_attitude_base_replies)
            or (model is not None and tokenizer is not None)
            or not skip_gate
        )
    )

    s4_defaults = forge_defaults.get("slot4_concepts") or {}
    compile_concept_atlas_enabled = (
        bool(s4_defaults.get("compile_atlas", True))
        and not bool(skip_concept_compile)
    )
    explicit_concept_compile_opts = bool(
        concept_probe_layers is not None
        or concept_fusion_layers is not None
        or concept_router is not None
        or concept_1hop is not None
    )

    # --- Phase 3: Load Backend + Backbone (only when tensor mining, compilation, blind base replies, or gate is needed) ---
    needs_model = (
        "style" in requested_slots
        or "cognition" in requested_slots
        or should_compile_slot3_vf
        or ("attitude" in requested_slots and attitude_assembler is not None)
        or (bool(generate_attitude_base_replies) and attitude_pack_obj is not None)
        or (
            capsule_pack_obj is not None
            and compile_concept_atlas_enabled
            and (
                (model is not None and tokenizer is not None)
                or explicit_concept_compile_opts
            )
        )
        or not skip_gate
    )
    active_backend: Optional[CartridgeBackend] = None
    active_model: Optional[Any] = model
    active_tokenizer: Optional[Any] = tokenizer
    attitude_blind_base_report: Optional[Dict[str, Any]] = None
    if needs_model:
        active_backend = (
            backend if isinstance(backend, CartridgeBackend) else create_backend(backend, precision=precision)
        )
        if use_compiled_slot2 or should_compile_slot3_vf:
            validate_v2_1_precision(str(getattr(active_backend, "precision", precision)))
        if active_model is None or active_tokenizer is None:
            active_model, active_tokenizer = active_backend.load_model_and_tokenizer(
                model_path, auto_download=auto_download
            )
        if generate_attitude_base_replies and attitude_pack_obj is not None:
            attitude_blind_base_report = generate_blind_base_replies(
                attitude_pack_obj,
                active_backend,
                active_model,
                active_tokenizer,
            )
            attitude_lint_report = lint_attitude_pack(
                attitude_pack_obj,
                book_text=book_text if attitude_from_book else None,
                strict=bool(strict_attitude_lint),
            )
            if not attitude_lint_report.passed:
                att_issues = (
                    list(attitude_lint_report.errors)
                    + (list(attitude_lint_report.warnings) if strict_attitude_lint else [])
                )
                raise ValueError(
                    f"Slot 'attitude' AttitudeDataLinter failed after base_reply generation "
                    f"(strict={bool(strict_attitude_lint)}): {att_issues}"
                )
            if attitude_pack_dir is not None and attitude_from_book:
                save_attitude_pack(
                    attitude_pack_obj,
                    attitude_pack_dir,
                    linter_report=attitude_lint_report,
                )
        if capsule_pack_obj is not None and tokenizer is None and active_tokenizer is not None:
            capsule_lint_report = lint_capsule_pack(
                capsule_pack_obj,
                tokenizer=active_tokenizer,
                strict=bool(strict_capsule_lint),
            )
            if not capsule_lint_report.passed:
                issues = (
                    list(capsule_lint_report.errors)
                    + (list(capsule_lint_report.hard_warnings) + list(capsule_lint_report.warnings) if strict_capsule_lint else [])
                )
                raise ValueError(
                    f"Slot 'concepts' CapsuleDataLinter failed with tokenizer (strict={bool(strict_capsule_lint)}): {issues}"
                )

    # --- Phase 4: Mine Slot Tensors ---
    style_slices: Optional[Dict[int, Dict[str, np.ndarray]]] = None
    if style_layer_roles is not None:
        eff_style_roles: Optional[Dict[int, str]] = {
            int(k): str(v).strip().lower() for k, v in style_layer_roles.items()
        }
    else:
        default_roles = forge_defaults.get("style_layer_roles") or {}
        matched_roles = {
            int(l_idx): str(default_roles[int(l_idx)]).strip().lower()
            for l_idx in style_sae_by_layer.keys()
            if int(l_idx) in default_roles
        }
        eff_style_roles = matched_roles or None
    cognition_slices: Optional[Dict[int, Dict[str, np.ndarray]]] = None
    slot2_cognition_bank: Optional[Union[Slot2CognitionBank, BookActivatorSlot2Bank]] = None
    slot3_attitude_bank: Optional[MultiLayerValueTreeBank] = None
    slot3_lead_anti_spec: Optional[LeadAntiCapitulationSpec] = None
    cohab_contract: Optional[Dict[str, Any]] = None
    apply_b_dec_by_section: Dict[str, bool] = {}
    mining_reports: Dict[str, Any] = {}

    s1_defaults = forge_defaults.get("slot1_style") or {}
    eff_style_clamp_mode = validate_clamp_mode(
        str(
            style_clamp_mode
            if style_clamp_mode is not None
            else s1_defaults.get("clamp_mode", "group_a_active_only")
        ),
        allow_legacy_v2_0=False,
    )
    eff_style_alpha = float(
        style_alpha if style_alpha is not None else s1_defaults.get("alpha_pos", 0.85)
    )
    eff_style_alpha_neg = float(
        style_alpha_neg if style_alpha_neg is not None else s1_defaults.get("alpha_neg", 0.75)
    )
    eff_style_max_ratio = float(
        style_max_ratio if style_max_ratio is not None else s1_defaults.get("max_delta_ratio", 0.11)
    )
    eff_style_num_features = int(
        style_num_features
        if style_num_features is not None
        else s1_defaults.get("num_features", 12)
    )
    eff_style_num_neg_features = int(
        style_num_neg_features
        if style_num_neg_features is not None
        else s1_defaults.get("num_neg_features", 12)
    )
    eff_style_cliche_filter = bool(
        style_cliche_filter
        if style_cliche_filter is not None
        else s1_defaults.get("cliche_filter_enabled", True)
    )
    eff_style_band_sigma = float(s1_defaults.get("band_sigma", 0.50))
    eff_style_max_band_theta_ratio = float(s1_defaults.get("max_band_theta_ratio", 0.45))
    eff_style_max_target_median_ratio = float(s1_defaults.get("max_target_median_ratio", 1.65))
    eff_style_max_target_theta_ratio = float(s1_defaults.get("max_target_theta_ratio", 3.5))
    eff_style_target_quantile = float(s1_defaults.get("target_quantile", 0.65))
    eff_style_max_pos_rate = float(
        style_max_pos_rate
        if style_max_pos_rate is not None
        else s1_defaults.get("max_pos_rate", 0.12)
    )
    eff_style_max_punct_hit_ratio = float(s1_defaults.get("max_punct_hit_ratio", 0.45))
    eff_style_max_cliche_rate = float(s1_defaults.get("max_cliche_rate", 0.035))
    eff_style_max_cliche_ratio = float(s1_defaults.get("max_cliche_ratio", 0.40))
    eff_style_cliche_penalty = float(s1_defaults.get("cliche_penalty", 3.0))
    eff_style_max_neg_off_rate = float(s1_defaults.get("max_neg_off_rate", 0.02))
    eff_style_max_neg_plain_rate = float(s1_defaults.get("max_neg_plain_rate", 0.03))
    eff_style_min_neg_cliche_rate = float(s1_defaults.get("min_neg_cliche_rate", 0.02))
    eff_style_neg_selectivity_min = float(s1_defaults.get("neg_selectivity_min", 2.5))

    if "style" in requested_slots and style_pairs_payload is not None:
        eff_cliche_texts: Optional[List[str]] = None
        if eff_style_cliche_filter:
            if style_cliche_texts is not None:
                eff_cliche_texts = [
                    str(t).strip() for t in style_cliche_texts if str(t or "").strip()
                ]
            else:
                eff_cliche_texts = list(get_default_cliche_register_texts(effective_lang))
                base_replies = _collect_base_reply_negatives(
                    ledger_obj=ledger_obj,
                    attitude_pack_obj=attitude_pack_obj,
                    base_card=base_card,
                    base_cfg=base_cfg,
                    max_base_replies=60,
                    exclude_texts=set(eff_cliche_texts),
                )
                eff_cliche_texts.extend(base_replies)

        style_slices, style_rep = mine_style_slices_from_pairs(
            active_backend,
            active_model,
            active_tokenizer,
            style_pairs_payload["pairs"],
            style_sae_by_layer,
            entity_terms=merged_entities,
            layer_roles=eff_style_roles,
            num_features=eff_style_num_features,
            num_neg_features=eff_style_num_neg_features,
            alpha_neg=eff_style_alpha_neg,
            band_sigma=eff_style_band_sigma,
            max_pos_rate=eff_style_max_pos_rate,
            max_punct_hit_ratio=eff_style_max_punct_hit_ratio,
            language=effective_lang,
            cliche_texts=eff_cliche_texts,
            cliche_filter_enabled=eff_style_cliche_filter,
            max_cliche_rate=eff_style_max_cliche_rate,
            max_cliche_ratio=eff_style_max_cliche_ratio,
            cliche_penalty=eff_style_cliche_penalty,
            max_neg_off_rate=eff_style_max_neg_off_rate,
            max_neg_plain_rate=eff_style_max_neg_plain_rate,
            min_neg_cliche_rate=eff_style_min_neg_cliche_rate,
            neg_selectivity_min=eff_style_neg_selectivity_min,
            target_quantile=eff_style_target_quantile,
            max_target_median_ratio=eff_style_max_target_median_ratio,
            max_target_theta_ratio=eff_style_max_target_theta_ratio,
            max_band_theta_ratio=eff_style_max_band_theta_ratio,
        )
        apply_b_dec_by_section["style"] = any(
            bool(sae.apply_b_dec_to_input) for sae in style_sae_by_layer.values()
        )
        mining_reports["style"] = style_rep
    elif base_cfg is not None:
        inherited_style: Dict[int, Dict[str, np.ndarray]] = {}
        inherited_roles: Dict[int, str] = {}
        inherited_b_dec = False
        inherited_style_clamp_mode: Optional[str] = None
        inherited_style_alpha: Optional[float] = None
        inherited_style_alpha_neg: Optional[float] = None
        inherited_style_max_ratio: Optional[float] = None
        for l_idx, sls in sorted(base_cfg.layer_slices.items()):
            for sl in sls:
                if sl.role.strip().lower() in ("style", "thought"):
                    inherited_style[int(l_idx)] = _layer_slice_to_tensors(sl)
                    inherited_roles[int(l_idx)] = sl.role.strip().lower()
                    inherited_b_dec = inherited_b_dec or bool(sl.apply_b_dec_to_input)
                    if inherited_style_clamp_mode is None and sl.clamp_mode:
                        inherited_style_clamp_mode = sl.clamp_mode
                    if inherited_style_alpha is None:
                        inherited_style_alpha = float(sl.alpha_pos)
                    if inherited_style_alpha_neg is None:
                        inherited_style_alpha_neg = float(sl.alpha_neg)
                    if inherited_style_max_ratio is None and sl.max_delta_ratio is not None:
                        inherited_style_max_ratio = float(sl.max_delta_ratio)
        if inherited_style:
            style_slices = inherited_style
            eff_style_roles = inherited_roles
            apply_b_dec_by_section["style"] = inherited_b_dec
            if style_clamp_mode is None and inherited_style_clamp_mode is not None:
                try:
                    eff_style_clamp_mode = validate_clamp_mode(
                        inherited_style_clamp_mode, allow_legacy_v2_0=False
                    )
                except ValueError:
                    pass
            if style_alpha is None and inherited_style_alpha is not None:
                eff_style_alpha = inherited_style_alpha
            if style_alpha_neg is None and inherited_style_alpha_neg is not None:
                eff_style_alpha_neg = inherited_style_alpha_neg
            if style_max_ratio is None and inherited_style_max_ratio is not None:
                eff_style_max_ratio = inherited_style_max_ratio

    s2_defaults = forge_defaults.get("slot2_cognition") or {}
    s3_defaults = forge_defaults.get("slot3_attitude") or {}

    if use_book_activator_slot2:
        eff_ba_layers = _parse_int_layers_arg(slot2_layers)
        if eff_ba_layers is None:
            if isinstance(s2_defaults.get("layers_book_activator"), (list, tuple)) and s2_defaults["layers_book_activator"]:
                eff_ba_layers = [int(l) for l in s2_defaults["layers_book_activator"]]
            else:
                eff_ba_layers = list(DEFAULT_BOOK_ACTIVATOR_LAYERS)
        eff_ba_alphas = _parse_layer_alpha_csv(book_activator_alpha_by_layer)
        if eff_ba_alphas is None:
            raw_ba_a = s2_defaults.get("alpha_by_layer_book_activator")
            if isinstance(raw_ba_a, Mapping) and raw_ba_a:
                eff_ba_alphas = {int(k): float(v) for k, v in raw_ba_a.items()}
            else:
                eff_ba_alphas = dict(DEFAULT_BOOK_ACTIVATOR_ALPHAS)
        eff_ba_max_ratio = float(
            s2_defaults.get("max_delta_ratio_book_activator", DEFAULT_BOOK_ACTIVATOR_MAX_DELTA_RATIO)
        )
        eff_tier_a_wiki = _resolve_optional_tier_a_path(tier_a_wiki_gz, DEFAULT_TIER_A_WIKI_GZ)
        eff_tier_a_lit = _resolve_optional_tier_a_path(tier_a_lit_gz, DEFAULT_TIER_A_LIT_GZ)
        slot2_cognition_bank, slot2_rep = mine_book_activator_slot2_bank(
            active_backend,
            active_model,
            active_tokenizer,
            book_text=book_text,
            book_id=card_name,
            layers=eff_ba_layers,
            k=int(book_activator_k),
            cog_keep_ratio=float(book_activator_cog_keep_ratio),
            window_tokens=int(book_activator_window_tokens),
            min_left_tokens=int(book_activator_min_left_tokens),
            tier_a_wiki_gz=eff_tier_a_wiki,
            tier_a_lit_gz=eff_tier_a_lit,
            entity_terms=merged_entities or None,
            alpha_by_layer=eff_ba_alphas,
            max_delta_ratio=eff_ba_max_ratio,
            lang=effective_lang,
            model_repo=model_path,
            precision=precision,
        )
        mining_reports["cognition"] = slot2_rep
        s2_report_path = os.path.join(eff_work_dir, "slot2_book_activator_report.json")
        with open(s2_report_path, "w", encoding="utf-8") as f:
            json.dump(slot2_rep, f, ensure_ascii=False, indent=2)
    elif use_multitopic_slot2:
        eff_slot2_layers = _parse_int_layers_arg(slot2_layers)
        if eff_slot2_layers is None:
            cfg_key = "layers_mode_a" if eff_cohab_mode == "mode_a" else "layers_mode_b"
            if isinstance(s2_defaults.get(cfg_key), (list, tuple)) and s2_defaults[cfg_key]:
                eff_slot2_layers = [int(l) for l in s2_defaults[cfg_key]]
        eff_tier_a_wiki = _resolve_optional_tier_a_path(tier_a_wiki_gz, DEFAULT_TIER_A_WIKI_GZ)
        eff_tier_a_lit = _resolve_optional_tier_a_path(tier_a_lit_gz, DEFAULT_TIER_A_LIT_GZ)
        eff_s2_max_ratio = float(s2_defaults.get("joint_max_delta_ratio", cognition_max_ratio))
        slot2_cognition_bank, slot2_rep = mine_slot2_multitopic_bank(
            active_backend,
            active_model,
            active_tokenizer,
            persona_id=card_name,
            book_ledger=ledger_obj if ledger_obj is not None else None,
            quotes_jsonl=quotes_jsonl if ledger_obj is None else None,
            slot2_profile=book_ledger_slot2_profile,
            cohab_mode=eff_cohab_mode,
            layers=eff_slot2_layers,
            beta_neg=float(slot2_beta_neg),
            lang=effective_lang,
            model_repo=model_path,
            precision=precision,
            tier_a_wiki_gz=eff_tier_a_wiki,
            tier_a_lit_gz=eff_tier_a_lit,
            bipolar_shrinkage=float(s2_defaults.get("bipolar_shrinkage", 6.0)),
            max_delta_ratio=eff_s2_max_ratio,
        )
        mining_reports["cognition"] = slot2_rep
        s2_report_path = os.path.join(eff_work_dir, "slot2_cognition_report.json")
        with open(s2_report_path, "w", encoding="utf-8") as f:
            json.dump(slot2_rep, f, ensure_ascii=False, indent=2)
    elif "cognition" in requested_slots and cognition_pairs_payload is not None:
        cognition_slices, cog_rep = mine_cognition_slices_from_pairs(
            active_backend,
            active_model,
            active_tokenizer,
            cognition_pairs_payload["pairs"],
            cog_sae_by_layer,
            entity_terms=merged_entities,
        )
        apply_b_dec_by_section["cognition"] = any(
            bool(sae.apply_b_dec_to_input) for sae in cog_sae_by_layer.values()
        )
        mining_reports["cognition"] = cog_rep
        cog_report_path = os.path.join(eff_work_dir, "cognition_mining_report.json")
        with open(cog_report_path, "w", encoding="utf-8") as f:
            json.dump(cog_rep, f, ensure_ascii=False, indent=2)
    elif base_cfg is not None:
        if base_cfg.slot2_cognition_bank is not None:
            slot2_cognition_bank = copy.deepcopy(base_cfg.slot2_cognition_bank)
        else:
            inherited_cog: Dict[int, Dict[str, np.ndarray]] = {}
            inherited_b_dec_cog = False
            for l_idx, sls in sorted(base_cfg.layer_slices.items()):
                for sl in sls:
                    if sl.role.strip().lower() in ("cognition", "worldview", "mood"):
                        inherited_cog[int(l_idx)] = _layer_slice_to_tensors(sl)
                        inherited_b_dec_cog = inherited_b_dec_cog or bool(sl.apply_b_dec_to_input)
            if inherited_cog:
                cognition_slices = inherited_cog
                apply_b_dec_by_section["cognition"] = inherited_b_dec_cog

    bridges = list(base_cfg.bridges) if (base_cfg is not None and base_cfg.bridges) else None
    attitude_meta: Optional[Dict[str, Any]] = (
        dict(base_cfg.attitude_meta)
        if (
            base_cfg is not None
            and base_cfg.attitude_meta is not None
            and "attitude" not in requested_slots
            and attitude_pack is None
        )
        else None
    )
    if (
        base_cfg is not None
        and "attitude" not in requested_slots
        and attitude_pack is None
        and base_cfg.slot3_attitude_bank is not None
    ):
        slot3_attitude_bank = copy.deepcopy(base_cfg.slot3_attitude_bank)
        slot3_lead_anti_spec = (
            copy.deepcopy(base_cfg.slot3_lead_anti_spec)
            if base_cfg.slot3_lead_anti_spec is not None
            else copy.deepcopy(slot3_attitude_bank.lead_anti_spec)
        )

    if "attitude" in requested_slots and attitude_assembler is not None:
        att_sae_pool = att_sae_by_layer or cog_sae_by_layer or style_sae_by_layer
        compiled_att = attitude_assembler.compile_attitude_slot(
            attitude_recipes or (),
            active_backend,
            active_model,
            active_tokenizer,
            att_sae_pool,
            entity_terms=merged_entities,
        )
        if isinstance(compiled_att, Mapping):
            if isinstance(compiled_att.get("bank"), MultiLayerValueTreeBank):
                slot3_attitude_bank = compiled_att["bank"]
                if isinstance(compiled_att.get("lead_anti_spec"), LeadAntiCapitulationSpec):
                    slot3_lead_anti_spec = compiled_att["lead_anti_spec"]
                elif slot3_attitude_bank.lead_anti_spec is not None:
                    slot3_lead_anti_spec = slot3_attitude_bank.lead_anti_spec
            if compiled_att.get("bridges") is not None:
                bridges = list(compiled_att["bridges"])
            attitude_meta = dict(
                compiled_att.get("attitude_meta")
                or {"mode": "active", "assembler": type(attitude_assembler).__name__}
            )
            if compiled_att.get("report") is not None:
                mining_reports["attitude"] = compiled_att["report"]
            elif compiled_att.get("compile_report") is not None:
                mining_reports["attitude"] = compiled_att["compile_report"]
    elif should_compile_slot3_vf and attitude_pack_obj is not None:
        explicit_s3_probe = _parse_int_layers_arg(slot3_probe_layers)
        explicit_s3_steer = _parse_int_layers_arg(slot3_steer_layers)
        has_explicit_s3_layers = (
            explicit_s3_probe is not None or explicit_s3_steer is not None
        )

        eff_s3_probe = explicit_s3_probe
        if eff_s3_probe is None:
            raw_pl = s3_defaults.get("probe_layers")
            eff_s3_probe = [int(l) for l in raw_pl] if isinstance(raw_pl, (list, tuple)) and raw_pl else [20]
        eff_s3_steer = explicit_s3_steer
        if eff_s3_steer is None:
            raw_sl = s3_defaults.get("steer_layers")
            eff_s3_steer = [int(l) for l in raw_sl] if isinstance(raw_sl, (list, tuple)) and raw_sl else [20, 22, 24]

        eff_s3_auto_layers = _resolve_slot3_auto_layers_flag(
            explicit_flag=slot3_auto_layers,
            config_setting=s3_defaults.get("auto_layer_finder", False),
            has_explicit_layers=has_explicit_s3_layers,
            model_path=model_path,
        )
        if slot3_layer_cache_dir is not None and str(slot3_layer_cache_dir).strip():
            eff_s3_layer_cache_dir: Optional[str] = str(slot3_layer_cache_dir).strip()
        elif eff_s3_auto_layers:
            eff_s3_layer_cache_dir = os.path.join(eff_work_dir, "slot3_layer_finder_cache")
        else:
            eff_s3_layer_cache_dir = None

        eff_s3_attention_policy = str(
            slot3_attention_policy
            if slot3_attention_policy is not None
            else s3_defaults.get("attention_policy", "full_attention_only")
        ).strip()
        if eff_s3_attention_policy not in LEGAL_ATTENTION_POLICIES:
            raise ValueError(
                f"Unsupported slot3 attention_policy '{eff_s3_attention_policy}'. "
                f"Expected one of {LEGAL_ATTENTION_POLICIES}."
            )
        eff_s3_shell_mode = str(
            slot3_shell_mode
            if slot3_shell_mode is not None
            else s3_defaults.get("shell_mode", "c2a")
        ).strip().lower()
        if eff_s3_shell_mode not in LEGAL_SHELL_MODES:
            raise ValueError(
                f"Unsupported slot3 shell_mode '{eff_s3_shell_mode}'. "
                f"Expected one of {LEGAL_SHELL_MODES}."
            )
        eff_s3_cross_tree_mode = str(
            slot3_cross_tree_mode
            if slot3_cross_tree_mode is not None
            else s3_defaults.get("cross_tree_mode", "winner_take_most")
        ).strip().lower()
        if eff_s3_cross_tree_mode not in LEGAL_CROSS_TREE_MODES:
            raise ValueError(
                f"Unsupported slot3 cross_tree_mode '{eff_s3_cross_tree_mode}'. "
                f"Expected one of {LEGAL_CROSS_TREE_MODES}."
            )
        eff_s3_max_active_trees = int(s3_defaults.get("max_active_trees", 2))
        eff_s3_outlier_multiplier = float(s3_defaults.get("outlier_multiplier", 5.0))
        raw_s3_early_cap = s3_defaults.get("early_max_delta_ratio", 0.32)
        eff_s3_early_max_delta_ratio: Optional[float] = (
            None if raw_s3_early_cap is None else float(raw_s3_early_cap)
        )

        vf_assembler = ValueForestAttitudeAssembler(
            probe_layers=eff_s3_probe,
            steer_layers=eff_s3_steer,
            auto_layers=eff_s3_auto_layers,
            layer_cache_dir=eff_s3_layer_cache_dir,
            attention_policy=eff_s3_attention_policy,
            shell_mode=eff_s3_shell_mode,
            cross_tree_mode=eff_s3_cross_tree_mode,
            max_active_trees=eff_s3_max_active_trees,
            outlier_multiplier=eff_s3_outlier_multiplier,
            early_max_delta_ratio=eff_s3_early_max_delta_ratio,
        )
        vf_res = vf_assembler.compile_attitude_slot(
            recipes=(),
            backend=active_backend,
            model=active_model,
            tokenizer=active_tokenizer,
            sae_by_layer=None,
            persona_id=card_name,
            attitude_pack=attitude_pack_obj,
            blind_base_replies_path=blind_base_replies_path,
            lang=effective_lang,
            model_repo=model_path,
            precision=precision,
            enable_tap_a=True,
            enable_lead_anti=not bool(disable_lead_anti),
        )
        slot3_attitude_bank = vf_res["bank"]
        slot3_lead_anti_spec = vf_res.get("lead_anti_spec")
        if slot3_lead_anti_spec is None and slot3_attitude_bank is not None:
            slot3_lead_anti_spec = slot3_attitude_bank.lead_anti_spec

        vf_compile_report = dict(vf_res.get("compile_report") or {})
        vf_compile_report.setdefault("shell_mode", eff_s3_shell_mode)
        vf_compile_report.setdefault("cross_tree_mode", eff_s3_cross_tree_mode)
        vf_compile_report.setdefault("max_active_trees", eff_s3_max_active_trees)
        vf_compile_report.setdefault("outlier_multiplier", eff_s3_outlier_multiplier)
        vf_compile_report.setdefault("early_max_delta_ratio", eff_s3_early_max_delta_ratio)
        vf_compile_report.setdefault("auto_layers_enabled", bool(eff_s3_auto_layers))
        vf_compile_report.setdefault("layer_cache_dir", eff_s3_layer_cache_dir)
        vf_compile_report.setdefault("attention_policy", eff_s3_attention_policy)

        vf_report_path = os.path.join(eff_work_dir, "slot3_value_forest_report.json")
        with open(vf_report_path, "w", encoding="utf-8") as f:
            json.dump(vf_compile_report, f, ensure_ascii=False, indent=2)
        mining_reports["attitude"] = {
            "compiled": True,
            "pack_id": attitude_pack_obj.pack_id,
            "book_title": attitude_pack_obj.book_title,
            "language": attitude_pack_obj.language,
            "num_pairs": len(attitude_pack_obj.pairs),
            "polarity_counts": attitude_pack_obj.polarity_counts(),
            "evidence_form_counts": attitude_pack_obj.evidence_form_counts(),
            "attitude_pack_dir": attitude_pack_dir,
            "attitude_cache_hit": attitude_cache_hit,
            "book_ledger_id": ledger_obj.ledger_id if ledger_obj is not None else None,
            "book_ledger_entries_count": len(ledger_obj.entries) if ledger_obj is not None else 0,
            "linter_summary": attitude_lint_report.summary() if attitude_lint_report is not None else None,
            "mining_report": attitude_mining_report,
            "blind_base_reply_report": attitude_blind_base_report,
            "probe_layers": (
                list(slot3_attitude_bank.probe_layers)
                if slot3_attitude_bank is not None
                else list(eff_s3_probe)
            ),
            "steer_layers": (
                list(slot3_attitude_bank.steer_layers)
                if slot3_attitude_bank is not None
                else list(eff_s3_steer)
            ),
            "auto_layers": bool(eff_s3_auto_layers),
            "attention_policy": eff_s3_attention_policy,
            "shell_mode": eff_s3_shell_mode,
            "cross_tree_mode": eff_s3_cross_tree_mode,
            "max_active_trees": eff_s3_max_active_trees,
            "outlier_multiplier": eff_s3_outlier_multiplier,
            "early_max_delta_ratio": eff_s3_early_max_delta_ratio,
            "auto_layer_discovery": vf_compile_report.get("auto_layer_discovery"),
            "value_forest_compile_report": vf_compile_report,
        }
    elif attitude_pack_obj is not None:
        if ledger_obj is not None and "attitude" in requested_slots and attitude_meta is None:
            attitude_meta = {
                "book_ledger_id": ledger_obj.ledger_id,
                "book_ledger_entries_count": len(ledger_obj.entries),
            }
        mining_reports["attitude"] = {
            "pack_id": attitude_pack_obj.pack_id,
            "book_title": attitude_pack_obj.book_title,
            "language": attitude_pack_obj.language,
            "num_pairs": len(attitude_pack_obj.pairs),
            "polarity_counts": attitude_pack_obj.polarity_counts(),
            "evidence_form_counts": attitude_pack_obj.evidence_form_counts(),
            "attitude_pack_dir": attitude_pack_dir,
            "attitude_cache_hit": attitude_cache_hit,
            "book_ledger_id": ledger_obj.ledger_id if ledger_obj is not None else None,
            "book_ledger_entries_count": len(ledger_obj.entries) if ledger_obj is not None else 0,
            "linter_summary": attitude_lint_report.summary() if attitude_lint_report is not None else None,
            "mining_report": attitude_mining_report,
            "blind_base_reply_report": attitude_blind_base_report,
        }

    # --- Phase 4b: Slot 2 × Slot 3 Decoupled Cohabitation Assembly (#044 + #050 v2) ---
    base_cohab_contract = (
        base_cfg.manifest.get("cohab_contract")
        if (base_cfg is not None and isinstance(base_cfg.manifest, Mapping))
        else None
    )
    inherited_cohab_intact = (
        base_cfg is not None
        and "cognition" not in requested_slots
        and "attitude" not in requested_slots
        and isinstance(base_cohab_contract, Mapping)
        and str(base_cohab_contract.get("cohab_mode", "")).strip().lower() == eff_cohab_mode
        and slot3_res_scale is None
    )
    if slot2_cognition_bank is not None and slot3_attitude_bank is not None:
        if inherited_cohab_intact:
            cohab_contract = copy.deepcopy(dict(base_cohab_contract))
        else:
            eff_joint_cap = float(s2_defaults.get("joint_max_delta_ratio", 0.18))
            eff_early_cap = float(s2_defaults.get("early_joint_max_delta_ratio", 0.28))
            eff_res_scale = (
                float(slot3_res_scale)
                if slot3_res_scale is not None
                else (
                    float(s3_defaults.get("res_scale_mode_a", 0.75))
                    if eff_cohab_mode == "mode_a"
                    else float(s3_defaults.get("res_scale_mode_b", 1.0))
                )
            )
            slot2_cognition_bank, slot3_attitude_bank, cohab_contract = apply_cohab_mode_to_banks(
                slot2_cognition_bank,
                slot3_attitude_bank,
                cohab_mode=eff_cohab_mode,
                slot3_res_scale=eff_res_scale,
                joint_max_delta_ratio=eff_joint_cap,
                early_joint_max_delta_ratio=(eff_joint_cap if disable_lead_anti else eff_early_cap),
            )
            if disable_lead_anti:
                cohab_contract["early_joint_max_delta_ratio"] = None
            if slot3_attitude_bank.lead_anti_spec is not None:
                slot3_lead_anti_spec = slot3_attitude_bank.lead_anti_spec
    elif slot3_attitude_bank is not None and slot3_res_scale is not None:
        eff_solo_scale = float(slot3_res_scale)
        if eff_solo_scale != 1.0:
            slot3_attitude_bank = scale_value_tree_bank_doses(
                slot3_attitude_bank,
                res_scale=eff_solo_scale,
            )
            if slot3_attitude_bank.lead_anti_spec is not None:
                slot3_lead_anti_spec = slot3_attitude_bank.lead_anti_spec

    concept_atlas_obj: Optional[ConceptAtlasV2Config] = None
    if (
        base_cfg is not None
        and "concepts" not in requested_slots
        and concepts_cfg is None
        and base_cfg.concept_atlas is not None
        and not explicit_concept_compile_opts
    ):
        concept_atlas_obj = copy.deepcopy(base_cfg.concept_atlas)
    elif (
        capsule_pack_obj is not None
        and compile_concept_atlas_enabled
        and active_backend is not None
        and active_model is not None
        and active_tokenizer is not None
    ):
        raw_probe_layers = _parse_int_layers_arg(concept_probe_layers)
        if raw_probe_layers is None:
            cfg_pl = s4_defaults.get("probe_layers")
            raw_probe_layers = (
                [int(l) for l in cfg_pl]
                if isinstance(cfg_pl, (list, tuple)) and cfg_pl
                else list(DEFAULT_CONCEPT_V2_PROBE_LAYERS)
            )

        num_model_layers: Optional[int] = None
        try:
            num_model_layers = len(get_transformer_layers(active_model))
        except Exception:
            num_model_layers = None

        eff_probe_layers = list(raw_probe_layers)
        if num_model_layers is not None:
            in_bounds = [l for l in raw_probe_layers if 0 <= int(l) < num_model_layers]
            if concept_probe_layers is not None and len(in_bounds) != len(raw_probe_layers):
                raise ValueError(
                    f"--concept_probe_layers={raw_probe_layers} exceeds model layer count ({num_model_layers})."
                )
            eff_probe_layers = in_bounds

        if not eff_probe_layers:
            logger.warning(
                "Skipping ConceptAtlas v2 compilation: model has %s layers, none match configured probe_layers=%s.",
                num_model_layers,
                raw_probe_layers,
            )
        else:
            raw_fusion_layers = _parse_int_layers_arg(concept_fusion_layers)
            if raw_fusion_layers is None:
                cfg_fl = s4_defaults.get("fusion_layers")
                raw_fusion_layers = (
                    [int(l) for l in cfg_fl]
                    if isinstance(cfg_fl, (list, tuple)) and cfg_fl
                    else list(DEFAULT_CONCEPT_V2_FUSION_LAYERS)
                )
            eff_fusion_layers = [l for l in raw_fusion_layers if l in eff_probe_layers]
            if not eff_fusion_layers:
                eff_fusion_layers = eff_probe_layers[-min(2, len(eff_probe_layers)) :]

            eff_router_mode = str(
                concept_router
                or s4_defaults.get("router_mode")
                or "dual_mood_centered"
            ).strip()
            eff_1hop_mode = str(
                concept_1hop
                or s4_defaults.get("one_hop_mode")
                or "semantic_gated_1hop"
            ).strip()
            eff_max_active = int(s4_defaults.get("max_active_capsules", 3))
            eff_max_tokens = int(s4_defaults.get("max_total_capsule_tokens", 240))
            raw_fade_start = s4_defaults.get("fade_start_step", None)
            eff_fade_start = int(raw_fade_start) if raw_fade_start is not None else None

            concept_atlas_obj = compile_concept_atlas_v2(
                active_backend,
                active_model,
                active_tokenizer,
                capsule_pack_obj,
                model_repo=model_path,
                world_id=capsule_pack_obj.world_id,
                probe_layers=eff_probe_layers,
                default_fusion_layers=eff_fusion_layers,
                default_router_mode=eff_router_mode,
                absorption_policy=DynamicAbsorptionPolicy(
                    max_active_capsules=eff_max_active,
                    max_total_capsule_tokens=eff_max_tokens,
                ),
                one_hop_policy=OneHopFollowPolicy(mode=eff_1hop_mode),
                fade_schedule=GearboxFadeSchedule(fade_start_step=eff_fade_start),
            )

    if capsule_pack_obj is not None:
        mining_reports["concepts"] = {
            "pack_id": capsule_pack_obj.pack_id,
            "world_id": capsule_pack_obj.world_id,
            "num_capsules": len(capsule_pack_obj.capsules),
            "source_pack_counts": capsule_pack_obj.source_pack_counts(),
            "world_base_pack_dir": world_base_pack_dir,
            "world_base_cache_hit": world_base_cache_hit,
            "persona_overlay_dirs": dict(persona_overlay_dirs),
            "linter_summary": capsule_lint_report.summary() if capsule_lint_report is not None else None,
            "mining_report": capsule_mining_report,
            "atlas_compiled": concept_atlas_obj is not None,
        }
        if concept_atlas_obj is not None:
            mining_reports["concepts"]["atlas"] = {
                "world_id": concept_atlas_obj.world_id,
                "num_capsules": concept_atlas_obj.num_capsules,
                "probe_layers": list(concept_atlas_obj.probe_layers),
                "default_fusion_layers": list(concept_atlas_obj.default_fusion_layers),
                "default_router_mode": concept_atlas_obj.default_router_mode,
                "one_hop_mode": concept_atlas_obj.one_hop_policy.mode,
                "max_active_capsules": concept_atlas_obj.absorption_policy.max_active_capsules,
                "max_total_capsule_tokens": concept_atlas_obj.absorption_policy.max_total_capsule_tokens,
            }

    # --- Phase 5: Assemble v2.3 Cartridge (Strictly NO legacy static logic or pseudo-concept) ---
    active_layers: Set[int] = set()
    if style_slices:
        active_layers.update(int(k) for k in style_slices.keys())
    if cognition_slices:
        active_layers.update(int(k) for k in cognition_slices.keys())

    if max_delta_ratio_by_layer is not None:
        eff_max_delta_by_layer: Optional[Dict[int, float]] = {
            int(k): float(v) for k, v in max_delta_ratio_by_layer.items()
        }
    elif active_layers:
        eff_max_delta_by_layer = {
            l_idx: float(DEFAULT_MAX_DELTA_RATIO_BY_LAYER.get(l_idx, 0.22))
            for l_idx in sorted(active_layers)
        }
    else:
        eff_max_delta_by_layer = None

    eff_manifest_version = (
        "2.7"
        if isinstance(slot2_cognition_bank, BookActivatorSlot2Bank)
        else (
            "2.6"
            if (slot2_cognition_bank is not None or slot3_attitude_bank is not None)
            else ("2.4" if concept_atlas_obj is not None else "2.3")
        )
    )
    extra_report = {
        "forge_version": eff_manifest_version,
        "book": book_path,
        "language": effective_lang,
        "slots": requested_slots,
        "cohab_mode": eff_cohab_mode,
        "entity_terms": merged_entities,
        "book_ledger_id": ledger_obj.ledger_id if ledger_obj is not None else None,
        "book_ledger_entries_count": len(ledger_obj.entries) if ledger_obj is not None else 0,
        "quotes_jsonl": quotes_jsonl,
        "slot2_projected_quotes_path": slot2_projected_quotes_path,
        "slot2_projected_quotes_count": slot2_projected_quotes_count,
        "slot1_style": {
            "clamp_mode": eff_style_clamp_mode,
            "alpha_pos": float(eff_style_alpha),
            "alpha_neg": float(eff_style_alpha_neg),
            "max_delta_ratio": float(eff_style_max_ratio),
            "num_features": int(eff_style_num_features),
            "num_neg_features": int(eff_style_num_neg_features),
            "max_pos_rate": float(eff_style_max_pos_rate),
            "max_neg_off_rate": float(eff_style_max_neg_off_rate),
            "max_neg_plain_rate": float(eff_style_max_neg_plain_rate),
            "neg_selectivity_min": float(eff_style_neg_selectivity_min),
            "cliche_filter_enabled": bool(eff_style_cliche_filter),
        },
        "mining_reports": mining_reports,
    }
    assemble_v2_1_soul_cartridge(
        output_dir,
        name=card_name,
        base_model=model_path,
        manifest_version=eff_manifest_version,
        style_slices=style_slices,
        style_layer_roles=eff_style_roles,
        cognition_slices=cognition_slices,
        concept_slices=None,
        logic_slices=None,
        concepts_config=concepts_cfg,
        capsule_pack=capsule_pack_obj,
        concept_atlas=concept_atlas_obj,
        attitude_pack=attitude_pack_obj,
        attitude_meta=attitude_meta,
        slot2_cognition_bank=slot2_cognition_bank,
        slot3_attitude_bank=slot3_attitude_bank,
        slot3_lead_anti_spec=slot3_lead_anti_spec,
        cohab_contract=cohab_contract,
        apply_b_dec_by_section=apply_b_dec_by_section,
        clamp_mode="group_b_threshold_band",
        style_clamp_mode=eff_style_clamp_mode,
        style_alpha=float(eff_style_alpha),
        style_alpha_neg=float(eff_style_alpha_neg),
        style_max_ratio=float(eff_style_max_ratio),
        cognition_alpha_pos=float(cognition_alpha_pos),
        cognition_alpha_neg=float(cognition_alpha_neg),
        cognition_max_ratio=float(cognition_max_ratio),
        max_delta_ratio_by_layer=eff_max_delta_by_layer,
        extra_report=extra_report,
        bridges=bridges,
    )

    # --- Phase 6: Optional Factory Gates ---
    factory_gate: Optional[Dict[str, Any]] = None
    report_path = os.path.join(output_dir, "assembly_report.json")
    if not skip_gate:
        loaded_cfg = load_cartridge_bundle(output_dir)
        used_prompts = (
            [str(p).strip() for p in gate_prompts if str(p).strip()]
            if gate_prompts is not None
            else list(DEFAULT_MODERN_TRANSFER_PROMPTS[:4])
        )
        player = CartridgePlayer(
            model_path=model_path,
            cartridge=loaded_cfg,
            backend=active_backend,
            precision=precision,
            model=active_model,
            tokenizer=active_tokenizer,
            quiet=True,
        )
        try:
            responses = [
                player.generate(prompt_txt, hooks=True, max_tokens=64, temp=0.0)
                for prompt_txt in used_prompts
            ]
        finally:
            player.remove_hooks()

        leak_metrics = compute_topic_leakage_rate(
            responses,
            merged_entities,
            prompts=used_prompts,
        )
        rep4_metrics = compute_4gram_repetition_rate(
            responses,
            tokenizer=active_tokenizer,
        )

        resolved_ppl_texts: Optional[List[str]] = None
        if ppl_texts is not None:
            resolved_ppl_texts = [str(t).strip() for t in ppl_texts if str(t).strip()]
        elif ppl_texts_file:
            if not os.path.isfile(ppl_texts_file):
                raise FileNotFoundError(f"Perplexity gate texts file not found: {ppl_texts_file}")
            resolved_ppl_texts = _read_prompts_from_path(ppl_texts_file)

        ppl_gate: Optional[Dict[str, Any]] = None
        pre_assistant_ppl_gate: Optional[Dict[str, Any]] = None
        if resolved_ppl_texts:
            ppl_gate = compute_perplexity_gate(
                active_backend,
                active_model,
                active_tokenizer,
                resolved_ppl_texts,
                cartridge=loaded_cfg,
                max_ppl_ratio=float(max_ppl_ratio),
            )
            if isinstance(ppl_gate, dict) and isinstance(
                ppl_gate.get("pre_assistant_concept_gate"), dict
            ):
                pre_assistant_ppl_gate = ppl_gate["pre_assistant_concept_gate"]

        if (
            pre_assistant_ppl_gate is None
            and loaded_cfg.concept_atlas is not None
            and loaded_cfg.concept_atlas_enabled
        ):
            pre_texts = resolved_ppl_texts if resolved_ppl_texts else used_prompts
            pre_assistant_ppl_gate = compute_pre_assistant_perplexity_gate(
                active_backend,
                active_model,
                active_tokenizer,
                pre_texts,
                cartridge=loaded_cfg,
                max_ppl_ratio=float(max_ppl_ratio),
            )

        leak_passed = leak_metrics["response_leakage_rate"] <= 0.0
        rep4_passed = rep4_metrics["repetition_rate"] <= float(max_rep4)
        pre_ppl_passed = (
            bool(pre_assistant_ppl_gate["passed_gate"])
            if pre_assistant_ppl_gate is not None
            else True
        )
        ppl_passed = (
            (bool(ppl_gate["passed_gate"]) if ppl_gate is not None else True)
            and pre_ppl_passed
        )

        factory_gate = {
            "passed": bool(leak_passed and rep4_passed and ppl_passed),
            "leak_passed": bool(leak_passed),
            "rep4_passed": bool(rep4_passed),
            "ppl_passed": bool(ppl_passed),
            "num_prompts": len(used_prompts),
            "max_rep4": float(max_rep4),
            "max_ppl_ratio": float(max_ppl_ratio),
            "topic_leakage": leak_metrics,
            "repetition_4gram": rep4_metrics,
            "perplexity_gate": ppl_gate,
            "pre_assistant_concept_gate": pre_assistant_ppl_gate,
        }

        with open(report_path, "r", encoding="utf-8") as f:
            assembly_report = json.load(f)
        assembly_report["factory_gate"] = factory_gate
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(assembly_report, f, ensure_ascii=False, indent=2)

    return {
        "status": "forged",
        "output_dir": output_dir,
        "manifest_version": eff_manifest_version,
        "name": card_name,
        "slots": requested_slots,
        "cohab_mode": eff_cohab_mode,
        "slot2_compiled": slot2_cognition_bank is not None,
        "slot3_compiled": slot3_attitude_bank is not None,
        "concepts_atlas_compiled": concept_atlas_obj is not None,
        "cohab_contract": cohab_contract,
        "work_dir": eff_work_dir,
        "assembly_report_path": report_path,
        "factory_gate": factory_gate,
        "book_ledger_id": ledger_obj.ledger_id if ledger_obj is not None else None,
        "book_ledger_entries_count": len(ledger_obj.entries) if ledger_obj is not None else 0,
        "slot2_projected_quotes_path": slot2_projected_quotes_path,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified Cartridge v2.3 Card Forge CLI (Two-Engine Chassis x Four-Slot)"
    )
    parser.add_argument("--book", required=True, help="Book file path or filename under pipeline/input/")
    parser.add_argument("--name", default=None, help="Cartridge name (default: derived from book filename)")
    parser.add_argument("--output_dir", required=True, help="Target Cartridge output directory")
    parser.add_argument(
        "--slots",
        default="style,cognition",
        help="Comma-separated slots to forge from {style,cognition,attitude,concepts} (default: style,cognition)",
    )
    parser.add_argument(
        "--language",
        choices=["auto", "zh", "en"],
        default="auto",
        help="Book language ('auto' | 'zh' | 'en', default: auto)",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "mlx", "torch"],
        default="auto",
        help="Execution backend (default: auto)",
    )
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Base model repo ID or local path")
    parser.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp16", "8bit", "4bit"],
        default="auto",
        help="Precision (4bit strictly rejected for v2.3)",
    )
    parser.add_argument("--style_sae_map", default=None, help="Style layer->SAE mapping ('24=...' or JSON)")
    parser.add_argument("--cognition_sae_map", default=None, help="Cognition layer->SAE mapping ('15=...,18=...' or JSON)")
    parser.add_argument("--attitude_pack", default=None, help="Optional Slot 3 AttitudeSceneReplyPack directory or scene_reply_pairs.jsonl")
    parser.add_argument(
        "--book_ledger",
        default=None,
        help="Optional canonical BookSoulLedger directory, ledger_manifest.json, or book_soul_ledger.jsonl",
    )
    parser.add_argument(
        "--book_ledger_slot2_profile",
        choices=["all", "high_density"],
        default="all",
        help="Slot 2 projection profile when exporting from --book_ledger (default: all)",
    )
    parser.add_argument(
        "--quotes_jsonl",
        default=None,
        help="Optional Branch-A verbatim quotes JSONL for zero-synthetic Slot 2 compilation",
    )
    parser.add_argument(
        "--cohab_mode",
        choices=["mode_a", "mode_b"],
        default="mode_a",
        help="Slot 2 x Slot 3 cohabitation mode: 'mode_a' (shared-layer ortho) or 'mode_b' (layer-separated) (default: mode_a)",
    )
    parser.add_argument(
        "--slot2_layers",
        default=None,
        help="Optional comma-separated Slot 2 layers (e.g. '15,20,22' for mode_a or '15,18' for mode_b)",
    )
    parser.add_argument(
        "--slot2_beta_neg",
        type=float,
        default=0.0,
        help="Slot 2 negative foil suppression weight beta_neg (default: 0.0)",
    )
    parser.add_argument(
        "--slot2_source",
        choices=list(ALLOWED_SLOT2_SOURCES),
        default="auto",
        help="Slot 2 source compiler: auto | book_ledger | book_activator | legacy_sae (default: auto)",
    )
    parser.add_argument(
        "--book_activator_k",
        type=int,
        default=32,
        help="Raw bipolar dictionary atom count K for --slot2_source book_activator (default: 32)",
    )
    parser.add_argument(
        "--book_activator_cog_keep_ratio",
        type=float,
        default=0.55,
        help="Cognitive-vs-plot keep ratio for --slot2_source book_activator (default: 0.55)",
    )
    parser.add_argument(
        "--book_activator_window_tokens",
        type=int,
        default=1024,
        help="Chapter sliding window size (tokens) for --slot2_source book_activator (default: 1024)",
    )
    parser.add_argument(
        "--book_activator_min_left_tokens",
        type=int,
        default=256,
        help="Minimum left chapter context tokens for --slot2_source book_activator (default: 256)",
    )
    parser.add_argument(
        "--book_activator_alpha_by_layer",
        default=None,
        help="Optional per-layer alpha CSV for BookActivator (e.g. '18:0.14,20:0.16,22:0.16')",
    )
    parser.add_argument(
        "--slot3_res_scale",
        type=float,
        default=None,
        help="Optional Slot 3 residual dose scale (defaults to 0.75 in mode_a cohab, 1.0 in mode_b or solo)",
    )
    parser.add_argument(
        "--slot3_probe_layers",
        default=None,
        help="Optional comma-separated Slot 3 ValueForest probe layers (default: config/20)",
    )
    parser.add_argument(
        "--slot3_steer_layers",
        default=None,
        help="Optional comma-separated Slot 3 ValueForest steer layers (default: config/20,22,24)",
    )
    parser.add_argument(
        "--slot3_auto_layers",
        action="store_true",
        default=None,
        help="Auto-discover Slot 3 golden probe/steer layers via generation-free V3 Layer Finder (explicit --slot3_probe_layers/--slot3_steer_layers always take precedence)",
    )
    parser.add_argument(
        "--slot3_layer_cache_dir",
        default=None,
        help="Optional disk cache directory for Slot 3 Auto Golden Layer Finder (defaults to <work_dir>/slot3_layer_finder_cache when auto_layers is active)",
    )
    parser.add_argument(
        "--slot3_attention_policy",
        choices=list(LEGAL_ATTENTION_POLICIES),
        default=None,
        help="Slot 3 Auto Golden Layer Finder attention policy ('full_attention_only' | 'non_linear'; linear_attention is always rejected)",
    )
    parser.add_argument(
        "--slot3_shell_mode",
        choices=list(LEGAL_SHELL_MODES),
        default=None,
        help="Slot 3 scene shell mode ('c2a' default | 'c1_c2a' opt-in Rank-2 V_shell)",
    )
    parser.add_argument(
        "--slot3_cross_tree_mode",
        choices=["winner_take_most", "winner_take_most_peak", "unweighted"],
        default=None,
        help="Slot 3 ValueForest cross-tree competition mode ('winner_take_most' [WTM-sum default] | 'winner_take_most_peak' | 'unweighted')",
    )
    parser.add_argument(
        "--blind_base_replies_path",
        default=None,
        help="Optional blind_base_replies.json cache path for Slot 3 ValueForest compilation",
    )
    parser.add_argument(
        "--disable_lead_anti",
        action="store_true",
        help="Disable Slot 3 Token-0 LeadAntiCapitulationSpec compilation",
    )
    parser.add_argument(
        "--tier_a_wiki_gz",
        default=None,
        help="Optional Tier-A Wikipedia off-domain corpus .jsonl.gz path (auto-detected if present)",
    )
    parser.add_argument(
        "--tier_a_lit_gz",
        default=None,
        help="Optional Tier-A modern literary corpus .jsonl.gz path for literary shell stripping (auto-detected if present)",
    )
    parser.add_argument(
        "--legacy_sae_cognition",
        action="store_true",
        help="Force legacy Qwen-Scope SAE Slot 2 cognition miner instead of zero-synthetic multi-topic Slot 2",
    )
    parser.add_argument(
        "--skip_attitude_compile",
        action="store_true",
        help="Skip Slot 3 ValueForest compilation and emit data pack only (compiled=false)",
    )
    parser.add_argument("--strict_attitude_lint", action="store_true", help="Fail forge if AttitudeDataLinter emits any warning")
    parser.add_argument(
        "--generate_attitude_base_replies",
        action="store_true",
        help="Populate blind prose base_reply baselines on AttitudeSceneReplyPack using frozen backbone",
    )
    parser.add_argument("--attitude_max_positive", type=int, default=65, help="Max positive pairs for Route 1 attitude mining (default: 65)")
    parser.add_argument("--attitude_max_negative", type=int, default=25, help="Max negative foil pairs for Route 1 attitude mining (default: 25)")
    parser.add_argument("--attitude_max_neutral", type=int, default=12, help="Max neutral_anchor pairs for Route 1 attitude mining (default: 12)")
    parser.add_argument("--concepts_pack", default=None, help="Optional legacy FacetedConceptConfig .safetensors path/dir")
    parser.add_argument("--capsule_pack", default=None, help="Optional ConceptCapsulePack directory or capsules.jsonl")
    parser.add_argument("--known_ip", action="store_true", help="Enable Known-IP SVO locking during capsule mining")
    parser.add_argument(
        "--concept_personas",
        default=None,
        help="Comma-separated persona IDs for decoupled Step 2 character_private epistemic overlays",
    )
    parser.add_argument("--concept_stages", default=None, help="Optional JSON stages file or inline JSON stages array")
    parser.add_argument("--strict_capsule_lint", action="store_true", help="Fail forge if capsule linter emits any warning")
    parser.add_argument(
        "--skip_concept_compile",
        action="store_true",
        help="Skip Slot 4 ConceptAtlas v2 compilation and emit ConceptCapsulePack JSONL only",
    )
    parser.add_argument(
        "--concept_router",
        choices=list(LEGAL_CONCEPT_V2_ROUTER_MODES),
        default=None,
        help="Override default Slot 4 ConceptAtlas v2 router mode (default: config/dual_mood_centered)",
    )
    parser.add_argument(
        "--concept_1hop",
        choices=list(LEGAL_CONCEPT_V2_ONE_HOP_MODES),
        default=None,
        help="Override default Slot 4 ConceptAtlas v2 1-hop mode (default: config/semantic_gated_1hop)",
    )
    parser.add_argument(
        "--concept_probe_layers",
        default=None,
        help="Optional comma-separated Slot 4 ConceptAtlas v2 probe layers (default: config/12,15,18,20,22,24)",
    )
    parser.add_argument("--base_card", default=None, help="Optional base cartridge directory to inherit un-forged slots")
    parser.add_argument("--work_dir", default=None, help="Optional working directory for cached extraction pairs")
    parser.add_argument("--config", default="pipeline/config.yaml", help="Pipeline YAML config path")
    parser.add_argument("--extract_only", action="store_true", help="Stop after LLM text extraction without loading backbone")
    parser.add_argument("--skip_gate", action="store_true", help="Skip post-assembly factory quality gates")
    parser.add_argument("--ppl_texts_file", default=None, help="Optional .txt/.json file for perplexity gate")
    parser.add_argument("--max_ppl_ratio", type=float, default=1.25, help="Max steered/clean PPL ratio (default: 1.25)")
    parser.add_argument("--max_rep4", type=float, default=0.02, help="Max 4-gram repetition rate (default: 0.02)")
    parser.add_argument("--entity_terms", default=None, help="Optional comma-separated or file path entity terms")
    parser.add_argument("--max_chunks", type=int, default=None, help="Optional cap on number of book chunks")
    parser.add_argument("--style_alpha", type=float, default=None, help="Style slot positive alpha gain (default: config/0.85)")
    parser.add_argument("--style_alpha_neg", type=float, default=None, help="Style slot negative suppression alpha gain (default: config/0.75)")
    parser.add_argument("--style_max_ratio", type=float, default=None, help="Style slot max_delta_ratio cap (default: config/0.11)")
    parser.add_argument(
        "--style_clamp_mode",
        choices=["group_a_active_only", "group_b_threshold_band"],
        default=None,
        help="Optional Style slot clamp_mode override (default: config/group_a_active_only)",
    )
    parser.add_argument(
        "--style_num_features",
        type=int,
        default=None,
        help="Optional Style slot positive SAE feature count per layer (default: config/12)",
    )
    parser.add_argument(
        "--style_num_neg_features",
        type=int,
        default=None,
        help="Optional Style slot negative suppression SAE feature count per layer (default: config/12)",
    )
    parser.add_argument(
        "--style_max_pos_rate",
        type=float,
        default=None,
        help="Optional Style slot max positive firing rate guard (default: config/0.12)",
    )
    parser.add_argument(
        "--no_style_cliche_filter",
        action="store_true",
        help="Disable anti-cliché negative-register filtering during Slot 1 Style mining",
    )
    parser.add_argument("--cognition_alpha_pos", type=float, default=2.8, help="Cognition slot positive alpha gain (default: 2.8)")
    parser.add_argument("--cognition_alpha_neg", type=float, default=1.3, help="Cognition slot negative suppression gain (default: 1.3)")
    parser.add_argument("--cognition_max_ratio", type=float, default=0.18, help="Cognition slot max_delta_ratio cap (default: 0.18)")
    parser.add_argument("--auto_download", action="store_true", help="Allow HF Hub downloads if uncached")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return forge_cartridge(
        book=args.book,
        name=args.name,
        output_dir=args.output_dir,
        slots=args.slots,
        language=args.language,
        backend=args.backend,
        model_path=args.model,
        precision=args.precision,
        style_sae_map=args.style_sae_map,
        cognition_sae_map=args.cognition_sae_map,
        attitude_pack=args.attitude_pack,
        book_ledger=args.book_ledger,
        book_ledger_slot2_profile=args.book_ledger_slot2_profile,
        quotes_jsonl=args.quotes_jsonl,
        cohab_mode=args.cohab_mode,
        slot2_layers=args.slot2_layers,
        slot2_beta_neg=args.slot2_beta_neg,
        slot2_source=args.slot2_source,
        book_activator_k=args.book_activator_k,
        book_activator_cog_keep_ratio=args.book_activator_cog_keep_ratio,
        book_activator_window_tokens=args.book_activator_window_tokens,
        book_activator_min_left_tokens=args.book_activator_min_left_tokens,
        book_activator_alpha_by_layer=args.book_activator_alpha_by_layer,
        slot3_res_scale=args.slot3_res_scale,
        slot3_probe_layers=args.slot3_probe_layers,
        slot3_steer_layers=args.slot3_steer_layers,
        slot3_auto_layers=args.slot3_auto_layers,
        slot3_layer_cache_dir=args.slot3_layer_cache_dir,
        slot3_attention_policy=args.slot3_attention_policy,
        slot3_shell_mode=args.slot3_shell_mode,
        slot3_cross_tree_mode=args.slot3_cross_tree_mode,
        blind_base_replies_path=args.blind_base_replies_path,
        disable_lead_anti=args.disable_lead_anti,
        tier_a_wiki_gz=args.tier_a_wiki_gz,
        tier_a_lit_gz=args.tier_a_lit_gz,
        legacy_sae_cognition=args.legacy_sae_cognition,
        skip_attitude_compile=args.skip_attitude_compile,
        strict_attitude_lint=args.strict_attitude_lint,
        generate_attitude_base_replies=args.generate_attitude_base_replies,
        attitude_max_positive=args.attitude_max_positive,
        attitude_max_negative=args.attitude_max_negative,
        attitude_max_neutral=args.attitude_max_neutral,
        concepts_pack=args.concepts_pack,
        capsule_pack=args.capsule_pack,
        known_ip=args.known_ip,
        concept_personas=args.concept_personas,
        concept_stages=args.concept_stages,
        strict_capsule_lint=args.strict_capsule_lint,
        skip_concept_compile=args.skip_concept_compile,
        concept_router=args.concept_router,
        concept_1hop=args.concept_1hop,
        concept_probe_layers=args.concept_probe_layers,
        base_card=args.base_card,
        work_dir=args.work_dir,
        config_path=args.config,
        extract_only=args.extract_only,
        skip_gate=args.skip_gate,
        ppl_texts_file=args.ppl_texts_file,
        max_ppl_ratio=args.max_ppl_ratio,
        max_rep4=args.max_rep4,
        entity_terms=args.entity_terms,
        max_chunks=args.max_chunks,
        style_alpha=args.style_alpha,
        style_alpha_neg=args.style_alpha_neg,
        style_max_ratio=args.style_max_ratio,
        style_clamp_mode=args.style_clamp_mode,
        style_num_features=args.style_num_features,
        style_num_neg_features=args.style_num_neg_features,
        style_max_pos_rate=args.style_max_pos_rate,
        style_cliche_filter=(False if args.no_style_cliche_filter else None),
        cognition_alpha_pos=args.cognition_alpha_pos,
        cognition_alpha_neg=args.cognition_alpha_neg,
        cognition_max_ratio=args.cognition_max_ratio,
        auto_download=args.auto_download,
    )


__all__ = [
    "ALLOWED_FORGE_SLOTS",
    "build_arg_parser",
    "forge_cartridge",
    "main",
]

if __name__ == "__main__":
    main()
