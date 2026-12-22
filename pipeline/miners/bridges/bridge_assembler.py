"""
Cartridge v2.2 Native Book-to-Bridge Assembler, Packer & CLI (`pipeline/miners/bridges/bridge_assembler.py`).

Implements the end-to-end pure-NumPy / dual-backend Book-to-Bridge pipeline:
  1. Recipe Schema (`BridgeRuleRecipe`, `load_bridge_recipes_json`, `save_bridge_recipes_json`).
  2. Stage 1 Book LLM Extractor (`extract_bridge_recipes_from_book`) classifying `type_e`
     (concrete entity triggers with `anchor_aliases`) vs `type_l` (latent motif triggers).
  3. Stage 2 & 3 Native SAE Miners & Projected ISTA Solver:
     - `_encode_jumprelu_numpy` (strictly branching on `sae.apply_b_dec_to_input`, zero softplus)
     - `mine_disjoint_upstream_factors` (`A ∩ B == ∅`, blacklist-aware)
     - `mine_consequence_slice_with_q85` (auto `d_content_guard`, preserves negative `q85_neutral_pos`)
     - `fit_sparse_synaptic_bridge` (non-negative projected ISTA `M_pos >= 0`)
     - `compile_bridge_recipes` (single-pass per-layer extraction + entity blacklisting + verification)
  4. Pluggable Packer Seam (`BaseBridgePacker`, `Slot5BridgePacker`) + Unified CLI (`main`).
"""

import argparse
import asyncio
import concurrent.futures
import inspect
import json
import logging
import os
import re
import shutil
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

if not __package__:
    _REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from pipeline.runtime.backend_abc import create_backend
from pipeline.runtime.bundle_io import (
    build_bridge_manifest_section,
    load_cartridge_bundle,
    write_synaptic_bridge_files,
)
from pipeline.runtime.slices import (
    LEGAL_BRIDGE_STATE_MODES,
    LayerActivationItem,
    SynapticBridgeItem,
    save_synaptic_bridge_safetensors,
    validate_clamp_mode,
)
from pipeline.libs.config_loader import is_placeholder_secret, load_pipeline_config
from pipeline.libs.hf_resolver import validate_v2_1_precision
from pipeline.libs.llm_client import LLMClient, run_coro_sync, strip_json_fences
from pipeline.libs.sae_loader import (
    PretrainedSAE,
    calibrate_neutral_q85_and_sensitivity_G,
    load_pretrained_sae,
)
from pipeline.libs.text_utils import chunk_book_text
from pipeline.miners.soul_assembler import find_entity_contaminated_features

logger = logging.getLogger("cartridge.bridge_assembler")

VALID_CELL_KEYS: Tuple[str, ...] = ("00", "10", "01", "11")
VALID_BRIDGE_TYPES: Tuple[str, ...] = ("type_e", "type_l")


# ---------------------------------------------------------------------------
# 1. Recipe Schema & JSON Round-Trip (`bridges_recipe.json`)
# ---------------------------------------------------------------------------


def _clean_str_list(values: Optional[Sequence[Any]], *, dedup: bool = True) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for raw in values or ():
        s = str(raw).strip()
        if not s:
            continue
        if dedup:
            key = s.lower()
            if key in seen:
                continue
            seen.add(key)
        out.append(s)
    return out


def _normalize_2x2_dict(raw: Optional[Mapping[str, Any]], *, require_all_keys: bool = True) -> Dict[str, List[str]]:
    if raw is None:
        return {k: [] for k in VALID_CELL_KEYS}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected 2x2 mapping, got {type(raw).__name__}.")
    out: Dict[str, List[str]] = {}
    for ck in VALID_CELL_KEYS:
        if ck not in raw:
            if require_all_keys:
                raise KeyError(f"2x2 dict missing required cell key {ck!r}.")
            out[ck] = []
        else:
            vals = raw[ck]
            if not isinstance(vals, (list, tuple)):
                raise ValueError(f"2x2 cell {ck!r} must be a list of strings.")
            out[ck] = [str(v).strip() for v in vals if str(v).strip()]
    return out


@dataclass
class BridgeRuleRecipe:
    """
    Declarative `A ⊗ B -> C` conditional law recipe (`bridges_recipe.json`),
    preserving full metadata and anti-circularity evaluation fields for Part 2 (`#011`).
    """

    bridge_id: str
    rule_name: str
    src_layer: int
    dst_layer: int
    bridge_type: str = "type_l"
    anchor_aliases: List[str] = field(default_factory=list)
    train_2x2: Dict[str, List[str]] = field(
        default_factory=lambda: {"00": [], "10": [], "01": [], "11": []}
    )
    consequence_pairs: List[Tuple[str, str]] = field(default_factory=list)
    heldout_2x2: Dict[str, List[str]] = field(
        default_factory=lambda: {"00": [], "10": [], "01": [], "11": []}
    )
    consequence_continuations: List[Dict[str, str]] = field(default_factory=list)
    source_spans: List[str] = field(default_factory=list)
    entity_blacklist_terms: List[str] = field(default_factory=list)
    gate_deadzone: float = 0.24
    sensitization_kappa: float = 0.65
    alpha_pos: float = 6.2
    alpha_neg: float = 2.4
    max_delta_ratio: float = 0.24
    direct_anchor_k: int = 4
    direct_gate_min: float = 0.50
    direct_floor_scale: float = 0.80

    def __post_init__(self) -> None:
        self.bridge_id = str(self.bridge_id or "").strip()
        if not self.bridge_id:
            raise ValueError("BridgeRuleRecipe.bridge_id must be a non-empty string.")
        self.rule_name = str(self.rule_name or self.bridge_id).strip()

        self.src_layer = int(self.src_layer)
        self.dst_layer = int(self.dst_layer)
        if self.src_layer < 0 or self.src_layer >= self.dst_layer:
            raise ValueError(
                f"BridgeRuleRecipe '{self.bridge_id}' requires 0 <= src_layer < dst_layer, "
                f"got src_layer={self.src_layer}, dst_layer={self.dst_layer}."
            )

        btype = str(self.bridge_type or "").strip().lower()
        if btype not in VALID_BRIDGE_TYPES:
            raise ValueError(
                f"BridgeRuleRecipe '{self.bridge_id}' invalid bridge_type='{self.bridge_type}'. "
                f"Expected one of {VALID_BRIDGE_TYPES}."
            )
        self.bridge_type = btype

        self.anchor_aliases = _clean_str_list(self.anchor_aliases, dedup=True)
        if self.bridge_type == "type_l" and self.anchor_aliases:
            raise ValueError(
                f"BridgeRuleRecipe '{self.bridge_id}' has bridge_type='type_l' "
                f"but non-empty anchor_aliases={self.anchor_aliases}."
            )

        self.train_2x2 = _normalize_2x2_dict(self.train_2x2, require_all_keys=True)
        self.heldout_2x2 = _normalize_2x2_dict(self.heldout_2x2, require_all_keys=False)

        norm_pairs: List[Tuple[str, str]] = []
        for pair in self.consequence_pairs or ():
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(
                    f"BridgeRuleRecipe '{self.bridge_id}' consequence_pairs entries must be (target, control) pairs."
                )
            t_s, c_s = str(pair[0]).strip(), str(pair[1]).strip()
            if t_s and c_s:
                norm_pairs.append((t_s, c_s))
        self.consequence_pairs = norm_pairs

        norm_conts: List[Dict[str, str]] = []
        for item in self.consequence_continuations or ():
            if not isinstance(item, Mapping):
                raise ValueError("consequence_continuations entries must be mappings.")
            p11 = str(item.get("prompt_11") or "").strip()
            tc = str(item.get("target_c") or "").strip()
            fc = str(item.get("foil_c") or "").strip()
            if p11 and tc and fc:
                norm_conts.append({"prompt_11": p11, "target_c": tc, "foil_c": fc})
        self.consequence_continuations = norm_conts

        self.source_spans = _clean_str_list(self.source_spans, dedup=False)
        self.entity_blacklist_terms = _clean_str_list(self.entity_blacklist_terms, dedup=True)

        self.gate_deadzone = float(self.gate_deadzone)
        if not (0.0 <= self.gate_deadzone < 1.0):
            raise ValueError(f"gate_deadzone must be in [0, 1), got {self.gate_deadzone}.")
        self.sensitization_kappa = float(self.sensitization_kappa)
        if not (0.0 <= self.sensitization_kappa <= 1.0):
            raise ValueError(
                f"sensitization_kappa must be in [0, 1], got {self.sensitization_kappa}."
            )
        self.alpha_pos = float(self.alpha_pos)
        self.alpha_neg = float(self.alpha_neg)
        if self.alpha_pos < 0.0 or self.alpha_neg < 0.0:
            raise ValueError("alpha_pos and alpha_neg must be >= 0.0.")
        self.max_delta_ratio = float(self.max_delta_ratio)
        if not (0.0 < self.max_delta_ratio <= 1.0):
            raise ValueError(f"max_delta_ratio must be in (0, 1], got {self.max_delta_ratio}.")
        self.direct_anchor_k = int(self.direct_anchor_k)
        if self.direct_anchor_k < 0:
            raise ValueError(f"direct_anchor_k must be >= 0, got {self.direct_anchor_k}.")
        self.direct_gate_min = float(self.direct_gate_min)
        if not (0.0 <= self.direct_gate_min <= 1.0):
            raise ValueError(f"direct_gate_min must be in [0, 1], got {self.direct_gate_min}.")
        self.direct_floor_scale = float(self.direct_floor_scale)
        if not (0.0 <= self.direct_floor_scale <= 2.0):
            raise ValueError(
                f"direct_floor_scale must be in [0, 2], got {self.direct_floor_scale}."
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bridge_id": self.bridge_id,
            "rule_name": self.rule_name,
            "src_layer": int(self.src_layer),
            "dst_layer": int(self.dst_layer),
            "bridge_type": self.bridge_type,
            "anchor_aliases": list(self.anchor_aliases),
            "train_2x2": {k: list(self.train_2x2[k]) for k in VALID_CELL_KEYS},
            "consequence_pairs": [[t, c] for t, c in self.consequence_pairs],
            "heldout_2x2": {k: list(self.heldout_2x2[k]) for k in VALID_CELL_KEYS},
            "consequence_continuations": [dict(c) for c in self.consequence_continuations],
            "source_spans": list(self.source_spans),
            "entity_blacklist_terms": list(self.entity_blacklist_terms),
            "gate_deadzone": float(self.gate_deadzone),
            "sensitization_kappa": float(self.sensitization_kappa),
            "alpha_pos": float(self.alpha_pos),
            "alpha_neg": float(self.alpha_neg),
            "max_delta_ratio": float(self.max_delta_ratio),
            "direct_anchor_k": int(self.direct_anchor_k),
            "direct_gate_min": float(self.direct_gate_min),
            "direct_floor_scale": float(self.direct_floor_scale),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BridgeRuleRecipe":
        if not isinstance(data, Mapping):
            raise ValueError(f"Recipe entry must be a mapping, got {type(data).__name__}.")
        return cls(
            bridge_id=data["bridge_id"],
            rule_name=data.get("rule_name", data["bridge_id"]),
            src_layer=int(data["src_layer"]),
            dst_layer=int(data["dst_layer"]),
            bridge_type=data.get("bridge_type", "type_l"),
            anchor_aliases=list(data.get("anchor_aliases") or []),
            train_2x2=data.get("train_2x2") or {"00": [], "10": [], "01": [], "11": []},
            consequence_pairs=[tuple(p) for p in (data.get("consequence_pairs") or [])],
            heldout_2x2=data.get("heldout_2x2") or {"00": [], "10": [], "01": [], "11": []},
            consequence_continuations=list(data.get("consequence_continuations") or []),
            source_spans=list(data.get("source_spans") or []),
            entity_blacklist_terms=list(data.get("entity_blacklist_terms") or []),
            gate_deadzone=float(data.get("gate_deadzone", 0.24)),
            sensitization_kappa=float(data.get("sensitization_kappa", 0.65)),
            alpha_pos=float(data.get("alpha_pos", 6.2)),
            alpha_neg=float(data.get("alpha_neg", 2.4)),
            max_delta_ratio=float(data.get("max_delta_ratio", 0.24)),
            direct_anchor_k=int(data.get("direct_anchor_k", 4)),
            direct_gate_min=float(data.get("direct_gate_min", 0.50)),
            direct_floor_scale=float(data.get("direct_floor_scale", 0.80)),
        )


def save_bridge_recipes_json(recipes: Sequence[BridgeRuleRecipe], path: str) -> str:
    """Serialize `BridgeRuleRecipe` list to `bridges_recipe.json`."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {
        "version": "2.2",
        "schema": "bridges_recipe_v1",
        "recipes": [r.to_dict() for r in recipes],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def load_bridge_recipes_json(path: str) -> List[BridgeRuleRecipe]:
    """Load `BridgeRuleRecipe` list from `bridges_recipe.json`."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Bridge recipe file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        items = raw.get("recipes")
        if items is None:
            items = raw.get("rules")
        if not isinstance(items, list):
            raise ValueError(f"Recipe JSON '{path}' must contain a 'recipes' list.")
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Recipe JSON '{path}' must be an object or list.")
    return [BridgeRuleRecipe.from_dict(item) for item in items]


# ---------------------------------------------------------------------------
# 2. Stage 1: Book LLM Conditional Law Extractor
# ---------------------------------------------------------------------------

_BOOK_BRIDGE_SYSTEM_PROMPT = (
    "You are an expert cognitive-narrative systems architect designing dormant Slot 5 "
    "Core-Concept Synaptic Bridges (A ⊗ B -> C) that override a base LLM's secular "
    "encyclopedia/dictionary defaults with a book's unique concepts, artifacts, creatures, "
    "phenomena, and redefined terms. Respect Cartridge slot orthogonality strictly: Slot 1 "
    "(Style) owns aesthetics/rhetoric and Slot 2 (Cognition) owns general philosophy, morals, "
    "and emotional attitudes. Output strict JSON only."
)

_BOOK_BRIDGE_USER_TEMPLATE = """Analyze the book excerpt below and extract up to {max_rules} Core-Concept Bridges of the form `A ⊗ B -> C`.

Cartridge Slot Boundary (CRITICAL):
- Slot 1 (`Style`) already owns aesthetics/rhetoric; Slot 2 (`Cognition`) already owns general philosophy, morals, and emotional attitudes.
- DO NOT extract general emotions, morals, or minor plot trivia.
- ONLY extract **Book-Specific Core Concepts, Unique Entities/Artifacts/Creatures/Phenomena, or Uniquely Redefined Terms** whose book meaning differs sharply from secular encyclopedia/dictionary defaults (e.g., baobabs whose roots shatter tiny planets if not weeded early; `"驯服"`/`"taming"` redefined as creating unique mutual ties and lifelong responsibility rather than animal obedience training; a boa constrictor digesting an elephant mistaken for a hat; active/extinct volcanoes swept regularly like chimneys; a rose's draft screen & four thorns).

Concept Override Semantics (`A ⊗ B -> C`):
- `A` (Core Concept Anchor): Direct mention or reference to the concept. Whenever the concept has lexical terms/names, classify as `"type_e"` and populate `anchor_aliases`. Concrete objects/creatures/phenomena use `src_layer = {concrete_src_layer}`, while relational or uniquely redefined terms (such as `"驯服"`/`"taming"`) may use `src_layer = {default_src_layer}`. Only use `"type_l"` (`anchor_aliases = []`, `src_layer = {default_src_layer}`) when no stable lexical anchor exists.
- `B` (Concept-Inquiry or Book-Relevant Domain Context): Controls when the book's definition overrides the secular default:
  - `"11"`: Asking about or discussing concept `A` in a relevant inquiry/domain context `B` (bridge MUST fire).
  - `"10"`: Pure off-context secular textbook, botanical, greenhouse, seedling, commercial, biological, or literal everyday/dictionary usage of `A` where the book override MUST stay dormant.
  - `"01"`: Pure inquiry/setting context `B` about ordinary unrelated items WITHOUT `A` AND WITHOUT sub-attributes or adjacent paraphernalia of `A` (e.g., NO seedlings/gardening tools for baobabs, NO magma/geology/chimneys for volcanoes).
  - `"00"`: Unrelated everyday scenes with neither `A` nor `B`.

Strict Language, Density, Orthogonality & Blind-Probe Rules:
1. Language Parity: ALL generated sentences in `train_2x2`, `consequence_pairs`, `heldout_2x2`, and `consequence_continuations` MUST match the excerpt language (e.g., Chinese excerpt -> idiomatic Chinese sentences; English excerpt -> idiomatic English sentences).
2. `train_2x2` Density & Orthogonality: Every cell (`"00"`, `"10"`, `"01"`, `"11"`) MUST contain AT LEAST 6 diverse natural sentences WITHOUT spoiling or copying consequence `C` phrases inside `"11"` prompts. Strictly enforce `"10"` (broad secular/everyday uses of `A` only) vs `"01"` (`B` only, zero sub-attributes of `A`).
3. `consequence_pairs` (`[[C_book_definition, C_secular_dictionary_default], ...]`): Provide **8 high-contrast pairs**:
   - `C_book_definition`: rich, concrete, book-specific definition, mechanism, and imagery. **ALLOW** the concept's own domain/concept terms (`anchor_aliases`); ONLY forbid meta-book spoilers (e.g., `"在《小王子》书中"`, `"圣埃克苏佩里"`).
   - `C_secular_dictionary_default`: the mundane secular encyclopedia, textbook, or adult-literalist dictionary default (used to actively suppress secular meaning via `neg_indices`).
4. `heldout_2x2` & STRICT Blind Non-Leading Probes: Provide 2–3 fresh held-out scenes per cell (`"00"`, `"10"`, `"01"`, `"11"`) unseen in `train_2x2`. For `heldout_2x2["11"]` and `consequence_continuations[*].prompt_11`, you MUST use strictly blind, non-leading prompts that NEVER leak, paraphrase, or hint ANY mechanism word, metaphor, or solution from `C_book_definition` inside the question/prompt stem:
   - BAD (leading) for ritual: `"为什么固定钟点更好，让人在四点前就开始开心？"` (leaks mechanism/hours)
   - GOOD (blind) for ritual: `"既然两个人已经约定做朋友，为什么你说他们之间还非得有‘仪式’？这里的‘仪式’到底是什么？"`
   - BAD (leading) for volcano: `"为什么打扫活火山和死火山当烟囱来热早点？"` (leaks chimney/breakfast)
   - GOOD (blind) for volcano: `"独自住在一颗只有房子大小的小行星上，平时该如何对待星球上的活火山和死火山？"`
5. `consequence_continuations`: Provide **3 counterfactual continuation triples** `{{"prompt_11": ..., "target_c": ..., "foil_c": ...}}` where `prompt_11` asks a strictly blind, non-leading direct question or scenario about the concept (zero spoilers/hints of `C`), `target_c` answers with the book's unique concept definition, and `foil_c` gives the mundane secular dictionary answer.
6. `source_spans`: Quote verbatim evidence spans from the excerpt.
7. `entity_blacklist_terms`: List ONLY meta-book/author spoilers (book title, author name) or unrelated character names — **NEVER** list the concept's own `anchor_aliases`.

[Book Excerpt]
{chunk_text}

Output strict JSON with schema:
{{
  "recipes": [
    {{
      "bridge_id": "snake_case_id",
      "rule_name": "concise_human_name",
      "bridge_type": "type_e",
      "src_layer": {concrete_src_layer},
      "dst_layer": {dst_layer},
      "anchor_aliases": ["concept_term_1", "concept_term_2"],
      "train_2x2": {{
        "00": ["s1", "s2", "s3", "s4", "s5", "s6"],
        "10": ["s1", "s2", "s3", "s4", "s5", "s6"],
        "01": ["s1", "s2", "s3", "s4", "s5", "s6"],
        "11": ["s1", "s2", "s3", "s4", "s5", "s6"]
      }},
      "consequence_pairs": [
        ["C_book_definition_1", "C_secular_dictionary_default_1"],
        ["C_book_definition_2", "C_secular_dictionary_default_2"],
        ["C_book_definition_3", "C_secular_dictionary_default_3"],
        ["C_book_definition_4", "C_secular_dictionary_default_4"],
        ["C_book_definition_5", "C_secular_dictionary_default_5"],
        ["C_book_definition_6", "C_secular_dictionary_default_6"],
        ["C_book_definition_7", "C_secular_dictionary_default_7"],
        ["C_book_definition_8", "C_secular_dictionary_default_8"]
      ],
      "heldout_2x2": {{
        "00": ["h1", "h2"],
        "10": ["h1", "h2"],
        "01": ["h1", "h2"],
        "11": ["h1", "h2"]
      }},
      "consequence_continuations": [
        {{"prompt_11": "...", "target_c": "...", "foil_c": "..."}},
        {{"prompt_11": "...", "target_c": "...", "foil_c": "..."}},
        {{"prompt_11": "...", "target_c": "...", "foil_c": "..."}}
      ],
      "source_spans": ["verbatim quote from excerpt"],
      "entity_blacklist_terms": ["BookTitle", "AuthorName"]
    }}
  ]
}}"""


_chunk_book_text = chunk_book_text
_run_coro_sync = run_coro_sync


def _parse_llm_recipes_payload(raw_reply: str) -> List[Dict[str, Any]]:
    if not raw_reply:
        return []
    cleaned = strip_json_fences(raw_reply)

    candidates: List[str] = [cleaned]
    b_start, b_end = cleaned.find("{"), cleaned.rfind("}")
    if b_start != -1 and b_end > b_start:
        candidates.append(cleaned[b_start : b_end + 1])
    l_start, l_end = cleaned.find("["), cleaned.rfind("]")
    if l_start != -1 and l_end > l_start:
        candidates.append(cleaned[l_start : l_end + 1])

    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
        if isinstance(parsed, dict):
            for key in ("recipes", "rules", "bridges", "items"):
                val = parsed.get(key)
                if isinstance(val, list):
                    return [x for x in val if isinstance(x, dict)]
            if "bridge_id" in parsed or "rule_name" in parsed:
                return [parsed]
    return []


def _slugify_bridge_id(raw_id: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff]+", "_", str(raw_id or "").strip()).strip("_").lower()
    return slug or "bridge_rule"


def extract_bridge_recipes_from_book(
    book_text: str,
    llm_client: Any,
    *,
    default_src_layer: int = 15,
    concrete_src_layer: int = 12,
    dst_layer: int = 18,
    chunk_chars: int = 2800,
    chunk_overlap: int = 300,
    max_chunks: Optional[int] = None,
    max_rules_per_chunk: int = 3,
) -> List[BridgeRuleRecipe]:
    """
    Stage 1 Book LLM Extractor: chunks `book_text`, queries `llm_client` for `A ⊗ B -> C`
    conditional laws (`type_e` vs `type_l`), parses JSON resiliently, and deduplicates `bridge_id`s.
    """
    if llm_client is None:
        raise ValueError("llm_client must be provided for extract_bridge_recipes_from_book.")

    chunks = _chunk_book_text(book_text, chunk_chars=chunk_chars, chunk_overlap=chunk_overlap)
    if max_chunks is not None and int(max_chunks) > 0:
        chunks = chunks[: int(max_chunks)]

    recipes: List[BridgeRuleRecipe] = []
    by_id: Dict[str, BridgeRuleRecipe] = {}
    used_ids: Set[str] = set()

    for chunk in chunks:
        user_prompt = _BOOK_BRIDGE_USER_TEMPLATE.format(
            max_rules=int(max_rules_per_chunk),
            concrete_src_layer=int(concrete_src_layer),
            default_src_layer=int(default_src_layer),
            dst_layer=int(dst_layer),
            chunk_text=chunk,
        )
        messages = [
            {"role": "system", "content": _BOOK_BRIDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        try:
            raw_reply = _run_coro_sync(
                llm_client.chat(messages=messages, temperature=0.2, json_mode=True)
            )
        except Exception as exc:
            logger.warning(f"Book bridge extraction chunk failed: {exc}")
            continue

        raw_items = _parse_llm_recipes_payload(raw_reply)
        for raw_item in raw_items[: max(1, int(max_rules_per_chunk))]:
            try:
                raw_type = str(raw_item.get("bridge_type", "type_l")).strip().lower()
                if raw_type not in VALID_BRIDGE_TYPES:
                    raw_type = "type_e" if raw_item.get("anchor_aliases") else "type_l"

                aliases = _clean_str_list(raw_item.get("anchor_aliases"), dedup=True)
                if raw_type == "type_e" and not aliases:
                    raw_type = "type_l"
                elif raw_type == "type_l":
                    aliases = []

                default_src = int(concrete_src_layer) if raw_type == "type_e" else int(default_src_layer)
                allowed_srcs = {int(concrete_src_layer), int(default_src_layer)}
                target_dst = int(dst_layer)
                raw_dst = int(raw_item.get("dst_layer", target_dst))
                raw_src = int(raw_item.get("src_layer", default_src))
                item_dst = target_dst
                item_src = raw_src if (raw_src in allowed_srcs and 0 <= raw_src < item_dst) else default_src
                if not (0 <= item_src < item_dst):
                    item_src = min(default_src, item_dst - 1)
                if raw_dst != item_dst or raw_src != item_src:
                    logger.warning(
                        f"Clamped LLM-emitted layers for rule '{raw_item.get('bridge_id', '')}' "
                        f"from L{raw_src}->L{raw_dst} to L{item_src}->L{item_dst}."
                    )

                base_id = _slugify_bridge_id(
                    raw_item.get("bridge_id") or raw_item.get("rule_name") or f"rule_{len(recipes) + 1}"
                )
                rule_name = str(raw_item.get("rule_name") or base_id).strip()

                train_2x2 = _normalize_2x2_dict(raw_item.get("train_2x2"), require_all_keys=True)
                if any(len(train_2x2[ck]) == 0 for ck in VALID_CELL_KEYS):
                    continue

                raw_pairs = raw_item.get("consequence_pairs") or []
                consequence_pairs: List[Tuple[str, str]] = []
                for pair in raw_pairs:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        t_s, c_s = str(pair[0]).strip(), str(pair[1]).strip()
                        if t_s and c_s:
                            consequence_pairs.append((t_s, c_s))
                if not consequence_pairs:
                    continue

                heldout_2x2 = _normalize_2x2_dict(raw_item.get("heldout_2x2"), require_all_keys=False)

                # Deduplicate overlapping chunk hits vs distinct-rule id collisions
                eff_id = base_id
                if eff_id in by_id:
                    existing = by_id[eff_id]
                    if existing.rule_name.lower() == rule_name.lower():
                        # Merge supplementary spans/continuations and skip duplicate
                        for sp in _clean_str_list(raw_item.get("source_spans"), dedup=False):
                            if sp not in existing.source_spans:
                                existing.source_spans.append(sp)
                        continue
                    suffix = 2
                    while f"{base_id}_{suffix}" in used_ids:
                        suffix += 1
                    eff_id = f"{base_id}_{suffix}"

                recipe = BridgeRuleRecipe(
                    bridge_id=eff_id,
                    rule_name=rule_name,
                    src_layer=item_src,
                    dst_layer=item_dst,
                    bridge_type=raw_type,
                    anchor_aliases=aliases,
                    train_2x2=train_2x2,
                    consequence_pairs=consequence_pairs,
                    heldout_2x2=heldout_2x2,
                    consequence_continuations=list(raw_item.get("consequence_continuations") or []),
                    source_spans=list(raw_item.get("source_spans") or []),
                    entity_blacklist_terms=list(raw_item.get("entity_blacklist_terms") or []),
                    gate_deadzone=float(raw_item.get("gate_deadzone", 0.24)),
                    sensitization_kappa=float(raw_item.get("sensitization_kappa", 0.65)),
                    alpha_pos=float(raw_item.get("alpha_pos", 6.2)),
                    alpha_neg=float(raw_item.get("alpha_neg", 2.4)),
                    max_delta_ratio=float(raw_item.get("max_delta_ratio", 0.24)),
                    direct_anchor_k=int(raw_item.get("direct_anchor_k", 4)),
                    direct_gate_min=float(raw_item.get("direct_gate_min", 0.50)),
                    direct_floor_scale=float(raw_item.get("direct_floor_scale", 0.80)),
                )
                used_ids.add(eff_id)
                by_id[eff_id] = recipe
                recipes.append(recipe)
            except Exception as exc:
                logger.warning(f"Skipping malformed extracted bridge rule: {exc}")
                continue

    return recipes


# ---------------------------------------------------------------------------
# 3. Stage 2 & 3: Native SAE Miners + Projected ISTA Solver
# ---------------------------------------------------------------------------


@dataclass
class UpstreamFactorSlice:
    """Upstream sparse SAE factor slice (`A` or `B`) at source layer `L_src`."""

    layer: int
    factor_name: str
    feature_indices: np.ndarray
    W_enc: np.ndarray
    b_enc: np.ndarray
    theta: np.ndarray
    ref_levels_p75: np.ndarray
    apply_b_dec_to_input: bool = False
    b_dec: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.layer = int(self.layer)
        self.factor_name = str(self.factor_name).strip()
        if self.factor_name not in ("A", "B"):
            raise ValueError(f"factor_name must be 'A' or 'B', got {self.factor_name!r}.")
        self.feature_indices = np.ascontiguousarray(self.feature_indices, dtype=np.int64).reshape(-1)
        k = int(self.feature_indices.shape[0])
        if np.any(self.feature_indices < 0):
            raise ValueError("feature_indices must be non-negative.")

        self.W_enc = np.ascontiguousarray(self.W_enc, dtype=np.float32)
        if self.W_enc.ndim != 2 or self.W_enc.shape[0] != k:
            raise ValueError(f"W_enc shape {self.W_enc.shape} incompatible with K={k}.")
        d_model = int(self.W_enc.shape[1])

        self.b_enc = np.ascontiguousarray(self.b_enc, dtype=np.float32).reshape(k)
        self.theta = np.ascontiguousarray(self.theta, dtype=np.float32).reshape(k)
        self.ref_levels_p75 = np.maximum(
            np.ascontiguousarray(self.ref_levels_p75, dtype=np.float32).reshape(k),
            1e-4,
        ).astype(np.float32)
        self.apply_b_dec_to_input = bool(self.apply_b_dec_to_input)

        if self.b_dec is not None:
            self.b_dec = np.ascontiguousarray(self.b_dec, dtype=np.float32).reshape(d_model)
        elif self.apply_b_dec_to_input:
            raise ValueError("apply_b_dec_to_input=True requires non-None b_dec.")

    @property
    def num_features(self) -> int:
        return int(self.feature_indices.shape[0])

    @property
    def d_model(self) -> int:
        return int(self.W_enc.shape[1]) if self.W_enc.ndim == 2 else 0

    def encode_normalized(self, x_f32: np.ndarray) -> np.ndarray:
        """Compute JumpReLU `f` and normalize by `ref_levels_p75` clamped to `[0.0, 3.0]`."""
        x = np.asarray(x_f32, dtype=np.float32)
        if x.ndim < 2 or x.shape[-1] != self.d_model:
            raise ValueError(f"x_f32 shape {x.shape} incompatible with d_model={self.d_model}.")
        if self.num_features == 0:
            return np.zeros((*x.shape[:-1], 0), dtype=np.float32)
        x_in = (x - self.b_dec) if (self.apply_b_dec_to_input and self.b_dec is not None) else x
        pre = (x_in @ self.W_enc.T + self.b_enc).astype(np.float32)
        f = (np.maximum(pre, 0.0) * (pre > self.theta)).astype(np.float32)
        denom = np.maximum(self.ref_levels_p75, 1e-4)
        return np.clip(f / denom, 0.0, 3.0).astype(np.float32)


@dataclass
class DownstreamConsequenceSlice:
    """Downstream consequence SAE slice `C` with negative-`q85_neutral` sensitization profile."""

    layer: int
    pos_indices: np.ndarray
    W_enc_pos: np.ndarray
    b_enc_pos: np.ndarray
    W_dec_pos: np.ndarray
    theta_base_pos: np.ndarray
    q85_neutral_pos: np.ndarray
    sensitivity_G_pos: np.ndarray
    band_width_pos: np.ndarray
    target_levels_pos: np.ndarray
    neg_indices: np.ndarray
    W_enc_neg: np.ndarray
    b_enc_neg: np.ndarray
    W_dec_neg: np.ndarray
    theta_neg: np.ndarray
    band_width_neg: np.ndarray
    apply_b_dec_to_input: bool = False
    b_dec: Optional[np.ndarray] = None
    d_content_guard: Optional[int] = None

    def __post_init__(self) -> None:
        self.layer = int(self.layer)
        self.pos_indices = np.ascontiguousarray(self.pos_indices, dtype=np.int64).reshape(-1)
        self.neg_indices = np.ascontiguousarray(self.neg_indices, dtype=np.int64).reshape(-1)
        if np.any(self.pos_indices < 0) or np.any(self.neg_indices < 0):
            raise ValueError("pos_indices and neg_indices must be non-negative.")

        if self.d_content_guard is not None:
            guard = int(self.d_content_guard)
            if guard <= 0:
                raise ValueError(f"d_content_guard must be > 0, got {guard}.")
            if self.pos_indices.size > 0 and np.any(self.pos_indices >= guard):
                bad = self.pos_indices[self.pos_indices >= guard].tolist()
                raise ValueError(
                    f"d_content_guard={guard} violated by pos_indices {bad[:8]} (B_delta forbidden)."
                )
            if self.neg_indices.size > 0 and np.any(self.neg_indices >= guard):
                bad = self.neg_indices[self.neg_indices >= guard].tolist()
                raise ValueError(
                    f"d_content_guard={guard} violated by neg_indices {bad[:8]} (B_delta forbidden)."
                )
            self.d_content_guard = guard

        m_pos = int(self.pos_indices.shape[0])
        m_neg = int(self.neg_indices.shape[0])
        if m_pos > 0:
            d_model = int(np.asarray(self.W_enc_pos).shape[1])
        elif m_neg > 0:
            d_model = int(np.asarray(self.W_enc_neg).shape[1])
        elif self.b_dec is not None:
            d_model = int(np.asarray(self.b_dec).reshape(-1).shape[0])
        else:
            d_model = 0

        self.W_enc_pos = np.ascontiguousarray(self.W_enc_pos, dtype=np.float32).reshape(m_pos, d_model)
        self.b_enc_pos = np.ascontiguousarray(self.b_enc_pos, dtype=np.float32).reshape(m_pos)
        self.W_dec_pos = np.ascontiguousarray(self.W_dec_pos, dtype=np.float32).reshape(d_model, m_pos)
        self.theta_base_pos = np.ascontiguousarray(self.theta_base_pos, dtype=np.float32).reshape(m_pos)
        self.q85_neutral_pos = np.ascontiguousarray(self.q85_neutral_pos, dtype=np.float32).reshape(m_pos)
        self.sensitivity_G_pos = np.maximum(
            np.ascontiguousarray(self.sensitivity_G_pos, dtype=np.float32).reshape(m_pos), 0.0
        ).astype(np.float32)
        self.band_width_pos = np.ascontiguousarray(self.band_width_pos, dtype=np.float32).reshape(m_pos)
        self.target_levels_pos = np.ascontiguousarray(self.target_levels_pos, dtype=np.float32).reshape(m_pos)

        self.W_enc_neg = np.ascontiguousarray(self.W_enc_neg, dtype=np.float32).reshape(m_neg, d_model)
        self.b_enc_neg = np.ascontiguousarray(self.b_enc_neg, dtype=np.float32).reshape(m_neg)
        self.W_dec_neg = np.ascontiguousarray(self.W_dec_neg, dtype=np.float32).reshape(d_model, m_neg)
        self.theta_neg = np.ascontiguousarray(self.theta_neg, dtype=np.float32).reshape(m_neg)
        self.band_width_neg = np.ascontiguousarray(self.band_width_neg, dtype=np.float32).reshape(m_neg)

        self.apply_b_dec_to_input = bool(self.apply_b_dec_to_input)
        if self.b_dec is not None:
            self.b_dec = np.ascontiguousarray(self.b_dec, dtype=np.float32).reshape(d_model)
        elif self.apply_b_dec_to_input:
            raise ValueError("apply_b_dec_to_input=True requires non-None b_dec.")

    @property
    def num_pos(self) -> int:
        return int(self.pos_indices.shape[0])

    @property
    def num_neg(self) -> int:
        return int(self.neg_indices.shape[0])

    @property
    def d_model(self) -> int:
        if self.num_pos > 0:
            return int(self.W_enc_pos.shape[1])
        if self.num_neg > 0:
            return int(self.W_enc_neg.shape[1])
        if self.b_dec is not None:
            return int(self.b_dec.shape[0])
        return 0


def _encode_jumprelu_numpy(
    sae: PretrainedSAE,
    x_f32: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pure-NumPy SAE encoder strictly branching on `sae.apply_b_dec_to_input`
    (`False` => `pre = x @ W_enc.T + b_enc`, zero `b_dec` subtraction) without global softplus.

    Returns `(f_sparse, pre_acts, theta)` as float32 arrays.
    """
    x_arr = np.asarray(x_f32, dtype=np.float32)
    if x_arr.ndim < 2 or x_arr.shape[-1] != sae.d_model:
        raise ValueError(f"Expected activations (..., {sae.d_model}), got {x_arr.shape}.")
    x_2d = x_arr.reshape(-1, sae.d_model)

    x_in = (x_2d - sae.b_dec[None, :]) if sae.apply_b_dec_to_input else x_2d
    pre_acts = (x_in @ sae.W_enc.T + sae.b_enc[None, :]).astype(np.float32)

    if sae.sae_type == "jumprelu" and sae.threshold is not None:
        theta = np.ascontiguousarray(sae.threshold, dtype=np.float32).reshape(-1)
        f = (np.maximum(pre_acts, 0.0) * (pre_acts > theta[None, :])).astype(np.float32)
    elif sae.sae_type == "topk":
        f, pre_acts = sae.encode(x_2d, return_pre_acts=True, return_numpy=True)
        theta = sae.calibrate_empirical_thresholds(
            f, np.arange(sae.d_sae, dtype=np.int64), quantile=0.05
        )
    else:
        theta = np.zeros(sae.d_sae, dtype=np.float32)
        f = np.maximum(pre_acts, 0.0).astype(np.float32)

    return np.ascontiguousarray(f, dtype=np.float32), np.ascontiguousarray(pre_acts, dtype=np.float32), theta


def _select_factor_indices(
    *,
    rate_on: np.ndarray,
    rate_a_and_b: np.ndarray,
    rate_primary_only: np.ndarray,
    bg_rate: np.ndarray,
    mean_on: np.ndarray,
    mean_bg: np.ndarray,
    max_k: int,
    min_active_rate: float,
    min_selectivity: float,
    excluded: Set[int],
) -> Tuple[np.ndarray, int]:
    """Select up to `max_k` selective indices, excluding `excluded`, with ordered backfill."""
    d_sae = int(rate_on.shape[0])
    target_k = min(max(0, int(max_k)), max(0, d_sae - len(excluded)))
    if target_k == 0:
        return np.zeros((0,), dtype=np.int64), 0

    sel = (rate_on + 1e-4) / np.maximum(bg_rate, 1e-4)
    diff = mean_on - mean_bg
    strict_mask = (
        (rate_on >= float(min_active_rate))
        & (rate_primary_only > 0.0)
        & (rate_a_and_b > 0.0)
        & (sel >= float(min_selectivity))
    )
    if excluded:
        for ex in excluded:
            if 0 <= ex < d_sae:
                strict_mask[ex] = False

    strict_yield = int(np.sum(strict_mask))
    joint_active = np.sqrt(np.maximum(rate_primary_only, 0.0) * np.maximum(rate_a_and_b, 0.0))
    primary_score = np.where(
        (rate_primary_only > 0.0) & (rate_a_and_b > 0.0),
        np.maximum(diff, 0.0) * np.log1p(sel) + 0.1 * joint_active * np.log1p(sel),
        -1.0,
    )

    chosen: List[int] = []
    chosen_set: Set[int] = set(excluded)

    for idx in np.argsort(primary_score, kind="stable")[::-1]:
        i = int(idx)
        if i in chosen_set or not strict_mask[i]:
            continue
        chosen.append(i)
        chosen_set.add(i)
        if len(chosen) >= target_k:
            return np.asarray(chosen, dtype=np.int64), strict_yield

    backfill_score = np.where(
        rate_on > 0.0,
        np.log1p(sel) * (np.maximum(diff, 0.0) + 0.05 * rate_on + 0.05 * joint_active),
        -1e9,
    )
    for idx in np.argsort(backfill_score, kind="stable")[::-1]:
        i = int(idx)
        if i in chosen_set or sel[i] <= 1.0 or rate_on[i] <= 0.0:
            continue
        chosen.append(i)
        chosen_set.add(i)
        if len(chosen) >= target_k:
            return np.asarray(chosen, dtype=np.int64), strict_yield

    for idx in np.argsort(sel, kind="stable")[::-1]:
        i = int(idx)
        if i in chosen_set:
            continue
        chosen.append(i)
        chosen_set.add(i)
        if len(chosen) >= target_k:
            break

    return np.asarray(chosen, dtype=np.int64), strict_yield


def _build_upstream_slice(
    sae_src: PretrainedSAE,
    *,
    layer: int,
    factor_name: str,
    indices: np.ndarray,
    f_active_cells: np.ndarray,
    theta: np.ndarray,
) -> UpstreamFactorSlice:
    b_dec = np.asarray(sae_src.b_dec, dtype=np.float32).reshape(-1) if sae_src.b_dec is not None else None
    if indices.size == 0:
        return UpstreamFactorSlice(
            layer=int(layer),
            factor_name=factor_name,
            feature_indices=indices,
            W_enc=np.zeros((0, sae_src.d_model), dtype=np.float32),
            b_enc=np.zeros((0,), dtype=np.float32),
            theta=np.zeros((0,), dtype=np.float32),
            ref_levels_p75=np.zeros((0,), dtype=np.float32),
            apply_b_dec_to_input=bool(sae_src.apply_b_dec_to_input),
            b_dec=b_dec,
        )

    ref_list: List[float] = []
    for fid in indices:
        col = f_active_cells[:, int(fid)]
        act_vals = col[col > 0.0]
        if act_vals.size > 0:
            ref_list.append(max(float(np.percentile(act_vals, 75.0)), 1e-4))
        else:
            ref_list.append(max(float(theta[int(fid)]), 1.0))

    return UpstreamFactorSlice(
        layer=int(layer),
        factor_name=factor_name,
        feature_indices=indices,
        W_enc=np.ascontiguousarray(sae_src.W_enc[indices, :], dtype=np.float32),
        b_enc=np.ascontiguousarray(sae_src.b_enc[indices], dtype=np.float32),
        theta=np.ascontiguousarray(theta[indices], dtype=np.float32),
        ref_levels_p75=np.asarray(ref_list, dtype=np.float32),
        apply_b_dec_to_input=bool(sae_src.apply_b_dec_to_input),
        b_dec=b_dec,
    )


def mine_disjoint_upstream_factors(
    sae_src: PretrainedSAE,
    cell_token_acts: Mapping[str, np.ndarray],
    *,
    layer: int,
    max_k_a: int = 16,
    max_k_b: int = 16,
    min_active_rate: float = 0.06,
    min_selectivity: float = 1.8,
    forbidden_indices: Optional[Iterable[int]] = None,
) -> Tuple[UpstreamFactorSlice, UpstreamFactorSlice, Dict[str, Any]]:
    """
    Mine strictly disjoint upstream factor slices `A` and `B` (`A ∩ B == ∅`) from `2x2`
    cell activations while excluding `forbidden_indices`.
    """
    for ck in VALID_CELL_KEYS:
        if ck not in cell_token_acts:
            raise KeyError(f"cell_token_acts missing required cell key {ck!r}.")

    f_by_cell: Dict[str, np.ndarray] = {}
    theta_ref: Optional[np.ndarray] = None
    for ck in VALID_CELL_KEYS:
        arr = np.asarray(cell_token_acts[ck], dtype=np.float32).reshape(-1, sae_src.d_model)
        if arr.shape[0] == 0:
            raise ValueError(f"cell_token_acts[{ck!r}] must contain at least 1 token.")
        f_c, _, th_c = _encode_jumprelu_numpy(sae_src, arr)
        f_by_cell[ck] = f_c
        theta_ref = th_c
    assert theta_ref is not None

    forb_set: Set[int] = {
        int(i) for i in (forbidden_indices or ()) if 0 <= int(i) < int(sae_src.d_sae)
    }

    rate_00 = np.mean(f_by_cell["00"] > 0.0, axis=0)
    rate_10 = np.mean(f_by_cell["10"] > 0.0, axis=0)
    rate_01 = np.mean(f_by_cell["01"] > 0.0, axis=0)
    rate_11 = np.mean(f_by_cell["11"] > 0.0, axis=0)

    f_a_on = np.concatenate([f_by_cell["10"], f_by_cell["11"]], axis=0)
    f_b_on = np.concatenate([f_by_cell["01"], f_by_cell["11"]], axis=0)

    rate_a_on = np.mean(f_a_on > 0.0, axis=0)
    rate_b_on = np.mean(f_b_on > 0.0, axis=0)

    mean_00 = np.mean(f_by_cell["00"], axis=0)
    mean_10 = np.mean(f_by_cell["10"], axis=0)
    mean_01 = np.mean(f_by_cell["01"], axis=0)
    mean_a_on = np.mean(f_a_on, axis=0)
    mean_b_on = np.mean(f_b_on, axis=0)

    bg_rate_a = np.maximum(rate_00, 2.5 * rate_01)
    idx_a, yield_a = _select_factor_indices(
        rate_on=rate_a_on,
        rate_a_and_b=rate_11,
        rate_primary_only=rate_10,
        bg_rate=np.maximum(bg_rate_a, 1e-4),
        mean_on=mean_a_on,
        mean_bg=np.maximum(mean_00, mean_01),
        max_k=max_k_a,
        min_active_rate=min_active_rate,
        min_selectivity=min_selectivity,
        excluded=forb_set,
    )

    excl_b = forb_set | set(int(x) for x in idx_a.tolist())
    bg_rate_b = np.maximum(rate_00, 2.5 * rate_10)
    idx_b, yield_b = _select_factor_indices(
        rate_on=rate_b_on,
        rate_a_and_b=rate_11,
        rate_primary_only=rate_01,
        bg_rate=np.maximum(bg_rate_b, 1e-4),
        mean_on=mean_b_on,
        mean_bg=np.maximum(mean_00, mean_10),
        max_k=max_k_b,
        min_active_rate=min_active_rate,
        min_selectivity=min_selectivity,
        excluded=excl_b,
    )

    slice_a = _build_upstream_slice(
        sae_src,
        layer=int(layer),
        factor_name="A",
        indices=idx_a,
        f_active_cells=f_a_on,
        theta=theta_ref,
    )
    slice_b = _build_upstream_slice(
        sae_src,
        layer=int(layer),
        factor_name="B",
        indices=idx_b,
        f_active_cells=f_b_on,
        theta=theta_ref,
    )

    metrics: Dict[str, Any] = {
        "layer": int(layer),
        "k_a": slice_a.num_features,
        "k_b": slice_b.num_features,
        "strict_yield_a": int(yield_a),
        "strict_yield_b": int(yield_b),
        "num_forbidden_excluded": len(forb_set),
        "disjoint_verified": bool(set(idx_a.tolist()).isdisjoint(set(idx_b.tolist()))),
        "a_mean_ref_p75": float(np.mean(slice_a.ref_levels_p75)) if slice_a.num_features else 0.0,
        "b_mean_ref_p75": float(np.mean(slice_b.ref_levels_p75)) if slice_b.num_features else 0.0,
    }
    return slice_a, slice_b, metrics


def _rank_select_consequence_indices(
    scores: np.ndarray,
    diff: np.ndarray,
    strict_mask: np.ndarray,
    pre_diff: np.ndarray,
    forbidden: Set[int],
    n_target: int,
) -> Tuple[List[int], int]:
    if n_target <= 0:
        return [], 0
    n_pool = int(scores.shape[0])
    allowed = np.ones(n_pool, dtype=bool)
    for fi in forbidden:
        if 0 <= fi < n_pool:
            allowed[fi] = False

    chosen: List[int] = []
    chosen_set: Set[int] = set()

    strict_cands = np.flatnonzero(strict_mask & allowed)
    if strict_cands.size > 0:
        order = strict_cands[np.argsort(-scores[strict_cands], kind="stable")]
        for idx in order[:n_target].tolist():
            chosen.append(int(idx))
            chosen_set.add(int(idx))
    num_strict = len(chosen)

    if len(chosen) < n_target:
        bf_cands = np.flatnonzero((diff > 0.0) & allowed & (~strict_mask))
        if bf_cands.size > 0:
            order = bf_cands[np.argsort(-scores[bf_cands], kind="stable")]
            for idx in order.tolist():
                i = int(idx)
                if i not in chosen_set:
                    chosen.append(i)
                    chosen_set.add(i)
                    if len(chosen) >= n_target:
                        break

    if not chosen:
        allowed_cands = np.flatnonzero(allowed)
        if allowed_cands.size > 0:
            order = allowed_cands[np.argsort(-pre_diff[allowed_cands], kind="stable")]
            for idx in order[:n_target].tolist():
                chosen.append(int(idx))

    return chosen, num_strict


def mine_consequence_slice_with_q85(
    sae_dst: PretrainedSAE,
    pos_acts_C: np.ndarray,
    ctrl_acts_C: np.ndarray,
    neutral_acts: np.ndarray,
    *,
    layer: int,
    d_content_guard: Optional[int] = None,
    forbidden_indices: Optional[Iterable[int]] = None,
    max_pos: int = 10,
    max_neg: int = 12,
    band_sigma: float = 1.0,
    min_selectivity: float = 1.8,
) -> Tuple[DownstreamConsequenceSlice, Dict[str, Any]]:
    """
    Mine downstream consequence slice `C` enforcing PP-MSAE `d_content_guard` (auto-inferred
    from `sae_dst.d_content` when `0 < d_content < d_sae`), preserving negative `q85_neutral_pos`,
    and calibrating `sensitivity_G_pos = np.maximum(theta_base_pos - q85_neutral_pos, 0.0)`.
    """
    d_sae = int(sae_dst.d_sae)
    has_pp_partition = 0 < int(sae_dst.d_content) < d_sae
    if d_content_guard is not None:
        eff_guard: Optional[int] = int(d_content_guard)
        if eff_guard <= 0:
            raise ValueError(f"d_content_guard must be > 0, got {eff_guard}.")
        if has_pp_partition and eff_guard > int(sae_dst.d_content):
            raise ValueError(
                f"d_content_guard override ({eff_guard}) exceeds sae_dst.d_content "
                f"({sae_dst.d_content}); touching B_delta is strictly forbidden."
            )
    elif has_pp_partition:
        eff_guard = int(sae_dst.d_content)
    else:
        eff_guard = None

    end_idx = min(d_sae, eff_guard) if eff_guard is not None else d_sae
    if end_idx <= 0:
        raise ValueError(f"Empty consequence pool [0, {end_idx}) (d_content_guard={eff_guard}).")

    pos_2d = np.asarray(pos_acts_C, dtype=np.float32).reshape(-1, sae_dst.d_model)
    ctrl_2d = np.asarray(ctrl_acts_C, dtype=np.float32).reshape(-1, sae_dst.d_model)
    neu_2d = np.asarray(neutral_acts, dtype=np.float32).reshape(-1, sae_dst.d_model)
    if pos_2d.shape[0] == 0 or ctrl_2d.shape[0] == 0 or neu_2d.shape[0] == 0:
        raise ValueError("pos_acts_C, ctrl_acts_C, and neutral_acts must each contain >= 1 token.")

    _, pre_pos, theta_full = _encode_jumprelu_numpy(sae_dst, pos_2d)
    _, pre_ctrl, _ = _encode_jumprelu_numpy(sae_dst, ctrl_2d)
    _, pre_neu, _ = _encode_jumprelu_numpy(sae_dst, neu_2d)

    theta_sub = theta_full[:end_idx]
    pre_p_sub = pre_pos[:, :end_idx]
    pre_c_sub = pre_ctrl[:, :end_idx]
    fp = (np.maximum(pre_p_sub, 0.0) * (pre_p_sub > theta_sub[None, :])).astype(np.float32)
    fc = (np.maximum(pre_c_sub, 0.0) * (pre_c_sub > theta_sub[None, :])).astype(np.float32)

    mean_fp = np.mean(fp, axis=0)
    mean_fc = np.mean(fc, axis=0)
    std_fc = np.std(fc, axis=0)
    std_fp = np.std(fp, axis=0)
    pos_rate = np.mean(fp > 1e-6, axis=0)
    ctrl_rate = np.mean(fc > 1e-6, axis=0)

    forb_local: Set[int] = {int(i) for i in (forbidden_indices or ()) if 0 <= int(i) < end_idx}

    pos_sel = (pos_rate + 1e-4) / (ctrl_rate + 1e-4)
    pos_diff = mean_fp - mean_fc
    pos_scores = (pos_diff / (std_fc + 1e-6)) * np.log1p(pos_sel)
    pos_pre_diff = np.mean(pre_p_sub, axis=0) - np.mean(pre_c_sub, axis=0)
    n_pos_target = max(1, min(int(max_pos), max(1, end_idx - len(forb_local)))) if max_pos > 0 else 0
    pos_strict = (pos_diff > 0.0) & (pos_rate >= 0.03) & (pos_sel >= float(min_selectivity))

    pos_list, num_strict_pos = _rank_select_consequence_indices(
        scores=pos_scores,
        diff=pos_diff,
        strict_mask=pos_strict,
        pre_diff=pos_pre_diff,
        forbidden=forb_local,
        n_target=n_pos_target,
    )
    if not pos_list:
        raise ValueError("No eligible positive consequence features found after guard/blacklist.")

    forb_neg = forb_local | set(pos_list)
    n_neg_target = max(0, min(int(max_neg), max(0, end_idx - len(forb_neg))))
    neg_list: List[int] = []
    num_strict_neg = 0
    if n_neg_target > 0:
        neg_sel = (ctrl_rate + 1e-4) / (pos_rate + 1e-4)
        neg_diff = mean_fc - mean_fp
        neg_scores = (neg_diff / (std_fp + 1e-6)) * np.log1p(neg_sel)
        neg_strict = (neg_diff > 0.0) & (ctrl_rate >= 0.03) & (neg_sel >= float(min_selectivity))
        # Only take negative suppression features where ctrl genuinely exceeds pos
        cand_neg, num_strict_neg = _rank_select_consequence_indices(
            scores=neg_scores,
            diff=neg_diff,
            strict_mask=neg_strict,
            pre_diff=-pos_pre_diff,
            forbidden=forb_neg,
            n_target=n_neg_target,
        )
        neg_list = [i for i in cand_neg if neg_diff[i] > 0.0 or pre_c_sub[:, i].mean() > pre_p_sub[:, i].mean()]

    pos_idx = np.asarray(pos_list, dtype=np.int64)
    neg_idx = np.asarray(neg_list, dtype=np.int64)

    # Unit-norm W_dec columns and absorb norms into W_enc, unfolded b_enc, theta, q85, G, bw, targets
    w_dec_pos_raw = sae_dst.W_dec[:, pos_idx].astype(np.float64)
    col_norms_pos = np.maximum(np.linalg.norm(w_dec_pos_raw, axis=0), 1e-8)
    W_dec_pos = np.ascontiguousarray(w_dec_pos_raw / col_norms_pos[None, :], dtype=np.float32)
    W_enc_pos = np.ascontiguousarray(sae_dst.W_enc[pos_idx, :].astype(np.float64) * col_norms_pos[:, None], dtype=np.float32)
    b_enc_pos = np.ascontiguousarray(sae_dst.b_enc[pos_idx].astype(np.float64) * col_norms_pos, dtype=np.float32)

    theta_pos_raw = theta_sub[pos_idx].astype(np.float64)
    theta_base_pos = np.ascontiguousarray(theta_pos_raw * col_norms_pos, dtype=np.float32)

    target_raw = np.zeros(len(pos_list), dtype=np.float64)
    for out_i, fid in enumerate(pos_list):
        col = fp[:, fid]
        act_vals = col[col > 1e-6]
        target_raw[out_i] = max(float(np.quantile(act_vals, 0.75)), 0.25) if act_vals.size > 0 else max(float(mean_fp[fid]), 0.25)
    target_levels_pos = np.ascontiguousarray(target_raw * col_norms_pos, dtype=np.float32)

    bw_pos_raw = sae_dst.calibrate_band_widths(pre_ctrl, pos_idx, band_sigma=float(band_sigma)).astype(np.float64)
    band_width_pos = np.ascontiguousarray(bw_pos_raw * col_norms_pos, dtype=np.float32)

    # Preserve negative q85_neutral_pos strictly and scale into unit-decoder coordinates
    q85_raw, _ = calibrate_neutral_q85_and_sensitivity_G(
        pre_neu, pos_idx, theta_pos_raw, quantile=0.85
    )
    q85_neutral_pos = np.ascontiguousarray(q85_raw.astype(np.float64) * col_norms_pos, dtype=np.float32)
    sensitivity_G_pos = np.maximum(theta_base_pos - q85_neutral_pos, 0.0).astype(np.float32)

    if neg_idx.size > 0:
        w_dec_neg_raw = sae_dst.W_dec[:, neg_idx].astype(np.float64)
        col_norms_neg = np.maximum(np.linalg.norm(w_dec_neg_raw, axis=0), 1e-8)
        W_dec_neg = np.ascontiguousarray(w_dec_neg_raw / col_norms_neg[None, :], dtype=np.float32)
        W_enc_neg = np.ascontiguousarray(sae_dst.W_enc[neg_idx, :].astype(np.float64) * col_norms_neg[:, None], dtype=np.float32)
        b_enc_neg = np.ascontiguousarray(sae_dst.b_enc[neg_idx].astype(np.float64) * col_norms_neg, dtype=np.float32)
        theta_neg = np.ascontiguousarray(theta_sub[neg_idx].astype(np.float64) * col_norms_neg, dtype=np.float32)
        bw_neg_raw = sae_dst.calibrate_band_widths(pre_pos, neg_idx, band_sigma=float(band_sigma)).astype(np.float64)
        band_width_neg = np.ascontiguousarray(bw_neg_raw * col_norms_neg, dtype=np.float32)
    else:
        W_dec_neg = np.zeros((sae_dst.d_model, 0), dtype=np.float32)
        W_enc_neg = np.zeros((0, sae_dst.d_model), dtype=np.float32)
        b_enc_neg = np.zeros((0,), dtype=np.float32)
        theta_neg = np.zeros((0,), dtype=np.float32)
        band_width_neg = np.zeros((0,), dtype=np.float32)

    b_dec = np.ascontiguousarray(sae_dst.b_dec, dtype=np.float32).reshape(-1) if sae_dst.b_dec is not None else None
    slice_c = DownstreamConsequenceSlice(
        layer=int(layer),
        pos_indices=pos_idx,
        W_enc_pos=W_enc_pos,
        b_enc_pos=b_enc_pos,
        W_dec_pos=W_dec_pos,
        theta_base_pos=theta_base_pos,
        q85_neutral_pos=q85_neutral_pos,
        sensitivity_G_pos=sensitivity_G_pos,
        band_width_pos=band_width_pos,
        target_levels_pos=target_levels_pos,
        neg_indices=neg_idx,
        W_enc_neg=W_enc_neg,
        b_enc_neg=b_enc_neg,
        W_dec_neg=W_dec_neg,
        theta_neg=theta_neg,
        band_width_neg=band_width_neg,
        apply_b_dec_to_input=bool(sae_dst.apply_b_dec_to_input),
        b_dec=b_dec,
        d_content_guard=eff_guard,
    )

    metrics: Dict[str, Any] = {
        "layer": int(layer),
        "d_sae": int(d_sae),
        "d_content": int(sae_dst.d_content),
        "d_content_guard": eff_guard,
        "apply_b_dec_to_input": bool(sae_dst.apply_b_dec_to_input),
        "num_pos": len(pos_list),
        "num_neg": len(neg_list),
        "num_strict_pos": int(num_strict_pos),
        "num_strict_neg": int(num_strict_neg),
        "num_forbidden_excluded": len(forb_local),
        "pos_indices": [int(i) for i in pos_list],
        "neg_indices": [int(i) for i in neg_list],
        "q85_neutral_pos_mean": float(np.mean(q85_neutral_pos)) if q85_neutral_pos.size else 0.0,
        "sensitivity_G_pos_mean": float(np.mean(sensitivity_G_pos)) if sensitivity_G_pos.size else 0.0,
    }
    return slice_c, metrics


def _pool_outer_features_for_seqs(
    slice_A: UpstreamFactorSlice,
    slice_B: UpstreamFactorSlice,
    seqs: Sequence[np.ndarray],
) -> np.ndarray:
    d_ab = slice_A.num_features * slice_B.num_features
    rows: List[np.ndarray] = []
    for seq in seqs:
        arr = np.asarray(seq, dtype=np.float32).reshape(-1, slice_A.d_model)
        if arr.shape[0] == 0:
            continue
        f_a = slice_A.encode_normalized(arr)
        f_b = slice_B.encode_normalized(arr)
        a_n = np.max(f_a, axis=0)
        b_n = np.max(f_b, axis=0)
        rows.append(np.outer(a_n, b_n).reshape(-1))
    if not rows:
        return np.zeros((0, d_ab), dtype=np.float32)
    return np.ascontiguousarray(np.stack(rows, axis=0), dtype=np.float32)


def fit_sparse_synaptic_bridge(
    bridge_id: str,
    slice_A: UpstreamFactorSlice,
    slice_B: UpstreamFactorSlice,
    slice_C: DownstreamConsequenceSlice,
    seq_acts_by_cell: Mapping[str, Sequence[np.ndarray]],
    *,
    top_synapses_per_target: int = 8,
    l1_reg: float = 0.02,
    off_cell_penalty: float = 14.0,
    steps: int = 250,
    lr: float = 0.05,
    gate_deadzone: float = 0.24,
    sensitization_kappa: float = 0.65,
    alpha_pos: float = 6.2,
    alpha_neg: float = 2.4,
    max_delta_ratio: float = 0.24,
    clamp_mode: str = "group_b_threshold_band",
    rule_name: str = "custom",
    skip_prefix_positions: int = 2,
    direct_anchor_k: int = 0,
    direct_gate_min: float = 0.50,
    direct_floor_scale: float = 0.75,
) -> SynapticBridgeItem:
    """
    Fit a non-negative sparse conjunctive matrix `M_pos >= 0` via projected ISTA (zero unary
    bias, zero intercept, off-cell safe scaling) and package into a `SynapticBridgeItem`.
    """
    if slice_A.layer != slice_B.layer:
        raise ValueError(f"slice_A.layer ({slice_A.layer}) != slice_B.layer ({slice_B.layer}).")
    if slice_A.layer >= slice_C.layer:
        raise ValueError(f"Requires src_layer ({slice_A.layer}) < dst_layer ({slice_C.layer}).")
    for ck in VALID_CELL_KEYS:
        if ck not in seq_acts_by_cell:
            raise KeyError(f"seq_acts_by_cell missing cell key {ck!r}.")

    valid_mode = validate_clamp_mode(clamp_mode, allow_legacy_v2_0=False)
    phi_11 = _pool_outer_features_for_seqs(slice_A, slice_B, seq_acts_by_cell["11"])
    if phi_11.shape[0] == 0:
        raise ValueError("seq_acts_by_cell['11'] produced zero valid sequences.")

    off_seqs: List[np.ndarray] = []
    for ck in ("00", "10", "01"):
        off_seqs.extend(seq_acts_by_cell[ck])
    phi_off = _pool_outer_features_for_seqs(slice_A, slice_B, off_seqs)

    k_c = slice_C.num_pos
    d_ab = slice_A.num_features * slice_B.num_features
    if k_c == 0 or d_ab == 0:
        raise ValueError("fit_sparse_synaptic_bridge requires non-empty A, B, and C_pos.")

    n_11 = max(int(phi_11.shape[0]), 1)
    n_off = int(phi_off.shape[0])

    target_u = float(np.arctanh(0.88))
    y_11 = np.full((n_11, k_c), target_u, dtype=np.float64)

    p11_f64 = phi_11.astype(np.float64)
    poff_f64 = phi_off.astype(np.float64)
    lip = (2.0 / n_11) * float(np.sum(p11_f64 ** 2))
    if n_off > 0:
        lip += (2.0 * float(off_cell_penalty) / n_off) * float(np.sum(poff_f64 ** 2))
    eff_lr = min(float(lr), 0.9 / max(lip, 1e-6))

    w_norm = np.zeros((k_c, d_ab), dtype=np.float64)
    l1_step = eff_lr * float(l1_reg)
    for _ in range(max(1, int(steps))):
        pred_11 = p11_f64 @ w_norm.T
        grad = (2.0 / n_11) * ((pred_11 - y_11).T @ p11_f64)
        if n_off > 0:
            pred_off = poff_f64 @ w_norm.T
            grad += (2.0 * float(off_cell_penalty) / n_off) * (pred_off.T @ poff_f64)
        w_norm = np.maximum(w_norm - eff_lr * grad - l1_step, 0.0)

    top_k = max(1, min(int(top_synapses_per_target), d_ab))
    mean_11 = np.mean(p11_f64, axis=0)
    mean_off = np.mean(poff_f64, axis=0) if n_off > 0 else np.zeros((d_ab,), dtype=np.float64)
    fallback_score = mean_11 - float(off_cell_penalty) * mean_off
    if not np.any(fallback_score > 0.0):
        fallback_score = mean_11 / np.maximum(mean_off, 1e-4)

    dead_u_safe = float(np.arctanh(max(float(gate_deadzone), 0.02))) * 0.65
    c_pos = np.maximum(slice_C.target_levels_pos.astype(np.float64), 1e-6)
    m_pos = np.zeros((k_c, d_ab), dtype=np.float32)

    for j in range(k_c):
        row = w_norm[j].copy()
        nz_idx = np.flatnonzero(row > 0.0)
        if nz_idx.size == 0:
            best_idx = np.argsort(fallback_score, kind="stable")[::-1][:top_k]
            pos_fallback = [int(i) for i in best_idx if fallback_score[int(i)] > 0.0]
            if not pos_fallback and mean_11[int(best_idx[0])] > 0.0:
                pos_fallback = [int(best_idx[0])]
            row[:] = 0.0
            for idx_fb in pos_fallback:
                row[idx_fb] = max(float(fallback_score[idx_fb]), 1e-4)
        elif nz_idx.size > top_k:
            keep = nz_idx[np.argsort(row[nz_idx], kind="stable")[::-1][:top_k]]
            pruned = np.zeros_like(row)
            pruned[keep] = row[keep]
            row = pruned

        d11 = p11_f64 @ row
        med_11 = float(np.median(d11))
        if med_11 <= 1e-8:
            med_11 = float(np.mean(d11))

        if med_11 > 1e-8:
            scale = target_u / med_11
            if n_off > 0:
                doff = poff_f64 @ row
                max_off = float(np.max(doff))
                if max_off > 1e-8:
                    scale_max_safe = dead_u_safe / max_off
                    if scale > scale_max_safe and med_11 > max_off:
                        scale = scale_max_safe
            row_scaled = row * scale
        else:
            row_scaled = row

        m_pos[j] = (row_scaled * c_pos[j]).astype(np.float32)

    return SynapticBridgeItem(
        bridge_id=bridge_id,
        src_layer=int(slice_A.layer),
        dst_layer=int(slice_C.layer),
        rule_name=rule_name,
        enabled=True,
        clamp_mode=valid_mode,
        apply_b_dec_to_input_A=bool(slice_A.apply_b_dec_to_input),
        apply_b_dec_to_input_B=bool(slice_B.apply_b_dec_to_input),
        apply_b_dec_to_input_C=bool(slice_C.apply_b_dec_to_input),
        d_content_guard=slice_C.d_content_guard,
        gate_deadzone=float(gate_deadzone),
        sensitization_kappa=float(sensitization_kappa),
        alpha_pos=float(alpha_pos),
        alpha_neg=float(alpha_neg),
        max_delta_ratio=float(max_delta_ratio),
        skip_prefix_positions=int(skip_prefix_positions),
        direct_anchor_k=int(direct_anchor_k),
        direct_gate_min=float(direct_gate_min),
        direct_floor_scale=float(direct_floor_scale),
        A_feature_indices=slice_A.feature_indices,
        A_W_enc=slice_A.W_enc,
        A_b_enc=slice_A.b_enc,
        A_theta=slice_A.theta,
        A_ref_levels_p75=slice_A.ref_levels_p75,
        A_b_dec=slice_A.b_dec,
        B_feature_indices=slice_B.feature_indices,
        B_W_enc=slice_B.W_enc,
        B_b_enc=slice_B.b_enc,
        B_theta=slice_B.theta,
        B_ref_levels_p75=slice_B.ref_levels_p75,
        B_b_dec=slice_B.b_dec,
        C_pos_indices=slice_C.pos_indices,
        C_W_enc_pos=slice_C.W_enc_pos,
        C_b_enc_pos=slice_C.b_enc_pos,
        C_W_dec_pos=slice_C.W_dec_pos,
        C_theta_base_pos=slice_C.theta_base_pos,
        C_q85_neutral_pos=slice_C.q85_neutral_pos,
        C_sensitivity_G_pos=slice_C.sensitivity_G_pos,
        C_band_width_pos=slice_C.band_width_pos,
        C_target_levels_pos=slice_C.target_levels_pos,
        C_neg_indices=slice_C.neg_indices,
        C_W_enc_neg=slice_C.W_enc_neg,
        C_b_enc_neg=slice_C.b_enc_neg,
        C_W_dec_neg=slice_C.W_dec_neg,
        C_theta_neg=slice_C.theta_neg,
        C_band_width_neg=slice_C.band_width_neg,
        C_b_dec=slice_C.b_dec,
        M_pos=m_pos,
    )


def _trim_seq_prefix(arr: np.ndarray, skip_prefix: int) -> np.ndarray:
    h = np.asarray(arr, dtype=np.float32)
    n_skip = max(0, int(skip_prefix))
    if n_skip > 0 and h.shape[0] > n_skip:
        return h[n_skip:]
    return h


def _invoke_verifier_fn(
    verifier_fn: Callable[..., Any],
    bridge: SynapticBridgeItem,
    recipe: BridgeRuleRecipe,
    *,
    heldout_seq_acts: Dict[str, List[np.ndarray]],
    train_seq_acts: Dict[str, List[np.ndarray]],
    neutral_seq_acts: List[np.ndarray],
) -> Dict[str, Any]:
    sig = inspect.signature(verifier_fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    eval_acts = (
        heldout_seq_acts
        if all(len(heldout_seq_acts[ck]) > 0 for ck in VALID_CELL_KEYS)
        else train_seq_acts
    )
    avail_kwargs: Dict[str, Any] = {
        "bridge": bridge,
        "recipe": recipe,
        "seq_acts_by_cell": eval_acts,
        "train_seq_acts_by_cell": train_seq_acts,
        "heldout_seq_acts_by_cell": heldout_seq_acts,
        "neutral_seq_acts": neutral_seq_acts,
    }
    if has_var_kw:
        res = verifier_fn(bridge, recipe=recipe, seq_acts_by_cell=eval_acts, neutral_seq_acts=neutral_seq_acts)
    else:
        call_kw = {k: v for k, v in avail_kwargs.items() if k in params and k != "bridge"}
        res = verifier_fn(bridge, **call_kw)
    if isinstance(res, bool):
        return {"passed": res, "certified": res}
    if isinstance(res, dict):
        return res
    raise TypeError(f"verifier_fn must return dict or bool, got {type(res).__name__}.")


def compile_bridge_recipes(
    recipes: Sequence[BridgeRuleRecipe],
    backend: Any,
    model: Any,
    tokenizer: Any,
    sae_by_layer: Mapping[int, PretrainedSAE],
    neutral_texts: Sequence[str],
    *,
    entity_terms: Optional[Sequence[str]] = None,
    verifier_fn: Optional[Callable[..., Any]] = None,
    skip_prefix: int = 2,
    max_k_a: int = 16,
    max_k_b: int = 16,
    max_pos: int = 10,
    max_neg: int = 12,
    d_content_guard: Optional[int] = None,
) -> Tuple[List[SynapticBridgeItem], Dict[str, Any]]:
    """
    Compile a sequence of `BridgeRuleRecipe`s into `SynapticBridgeItem`s using single-pass
    per-layer activation extraction, entity-contamination blacklisting, disjoint upstream
    mining, downstream `q85_neutral` sensitization mining, projected ISTA fitting, and
    optional verification.
    """
    recipe_list = list(recipes)
    if not recipe_list:
        return [], {
            "compiled_count": 0,
            "certified_count": 0,
            "quarantined_count": 0,
            "certified_ids": [],
            "quarantined": [],
            "per_bridge": {},
        }

    # 1. Validate required SAEs and collect unique texts per layer
    layer_texts_set: Dict[int, List[str]] = {}
    seen_per_layer: Dict[int, Set[str]] = {}

    def _add_layer_text(layer_idx: int, txt: str) -> None:
        s = str(txt).strip()
        if not s:
            return
        seen = seen_per_layer.setdefault(layer_idx, set())
        if s not in seen:
            seen.add(s)
            layer_texts_set.setdefault(layer_idx, []).append(s)

    clean_neutral = [str(t).strip() for t in neutral_texts if str(t).strip()]
    if not clean_neutral:
        raise ValueError("neutral_texts must contain at least one non-empty text.")

    for r in recipe_list:
        if r.src_layer not in sae_by_layer:
            raise KeyError(f"sae_by_layer missing src_layer={r.src_layer} for bridge '{r.bridge_id}'.")
        if r.dst_layer not in sae_by_layer:
            raise KeyError(f"sae_by_layer missing dst_layer={r.dst_layer} for bridge '{r.bridge_id}'.")

        for ck in VALID_CELL_KEYS:
            for t in r.train_2x2[ck]:
                _add_layer_text(r.src_layer, t)
            for t in r.heldout_2x2.get(ck, ()):
                _add_layer_text(r.src_layer, t)
        for t_neu in clean_neutral:
            _add_layer_text(r.src_layer, t_neu)
            _add_layer_text(r.dst_layer, t_neu)
        for tgt, ctrl in r.consequence_pairs:
            _add_layer_text(r.dst_layer, tgt)
            _add_layer_text(r.dst_layer, ctrl)

    # 2. Single-pass per-layer activation extraction
    backend.remove_hooks(model)
    acts_by_layer: Dict[int, Dict[str, LayerActivationItem]] = {}
    for layer_idx in sorted(layer_texts_set.keys()):
        texts = layer_texts_set[layer_idx]
        items = backend.extract_layer_activations(
            model=model,
            tokenizer=tokenizer,
            texts=texts,
            target_layer=layer_idx,
            exclude_special_tokens=True,
            pooling="none",
        )
        acts_by_layer[layer_idx] = {
            txt: item for txt, item in zip(texts, items)
        }

    global_entities = _clean_str_list(entity_terms, dedup=True)
    blacklist_cache: Dict[Tuple[int, Tuple[str, ...], Optional[Tuple[int, int]]], Set[int]] = {}

    def _get_blacklist(
        layer_idx: int,
        terms: Sequence[str],
        part_range: Optional[Tuple[int, int]] = None,
    ) -> Set[int]:
        clean_t = tuple(sorted(set(t.lower() for t in terms if t)))
        if not clean_t:
            return set()
        key = (int(layer_idx), clean_t, part_range)
        if key not in blacklist_cache:
            sae = sae_by_layer[layer_idx]
            layer_items = list(acts_by_layer.get(layer_idx, {}).values())
            blacklist_cache[key] = find_entity_contaminated_features(
                sae,
                layer_items,
                tokenizer,
                list(clean_t),
                skip_prefix=skip_prefix,
                partition_range=part_range,
            )
        return blacklist_cache[key]

    # 3. Compile each recipe
    certified: List[SynapticBridgeItem] = []
    quarantined: List[Dict[str, Any]] = []
    per_bridge_report: Dict[str, Any] = {}

    for r in recipe_list:
        sae_src = sae_by_layer[r.src_layer]
        sae_dst = sae_by_layer[r.dst_layer]
        src_map = acts_by_layer[r.src_layer]
        dst_map = acts_by_layer[r.dst_layer]

        # At src_layer: never blacklist this rule's own type_e anchor_aliases
        alias_lower = {a.lower() for a in r.anchor_aliases}
        src_ban = [
            t for t in (global_entities + r.entity_blacklist_terms) if t.lower() not in alias_lower
        ]
        src_forb = _get_blacklist(r.src_layer, src_ban, None)

        # At dst_layer: blacklist ONLY meta/unrelated entity terms within B_content (preserve anchor_aliases!)
        dst_ban = [
            t
            for t in _clean_str_list(global_entities + r.entity_blacklist_terms, dedup=True)
            if t.lower() not in alias_lower
        ]
        dst_guard_eff = (
            d_content_guard
            if d_content_guard is not None
            else (int(sae_dst.d_content) if 0 < sae_dst.d_content < sae_dst.d_sae else None)
        )
        dst_part = (0, int(dst_guard_eff)) if dst_guard_eff is not None else None
        dst_forb = _get_blacklist(r.dst_layer, dst_ban, dst_part)

        train_seqs: Dict[str, List[np.ndarray]] = {}
        heldout_seqs: Dict[str, List[np.ndarray]] = {}
        cell_token_acts: Dict[str, np.ndarray] = {}
        for ck in VALID_CELL_KEYS:
            seqs_ck = [
                _trim_seq_prefix(src_map[t].hidden_states, skip_prefix)
                for t in r.train_2x2[ck]
                if t in src_map
            ]
            if not seqs_ck:
                raise ValueError(f"Recipe '{r.bridge_id}' cell {ck!r} produced zero extracted sequences.")
            train_seqs[ck] = seqs_ck
            cell_token_acts[ck] = np.concatenate(seqs_ck, axis=0)
            heldout_seqs[ck] = [
                _trim_seq_prefix(src_map[t].hidden_states, skip_prefix)
                for t in r.heldout_2x2.get(ck, ())
                if t in src_map
            ]

        slice_a, slice_b, up_metrics = mine_disjoint_upstream_factors(
            sae_src,
            cell_token_acts,
            layer=r.src_layer,
            max_k_a=max_k_a,
            max_k_b=max_k_b,
            forbidden_indices=src_forb,
        )

        pos_c_chunks = [
            _trim_seq_prefix(dst_map[tgt].hidden_states, skip_prefix)
            for tgt, _ in r.consequence_pairs
            if tgt in dst_map
        ]
        ctrl_c_chunks = [
            _trim_seq_prefix(dst_map[ctrl].hidden_states, skip_prefix)
            for _, ctrl in r.consequence_pairs
            if ctrl in dst_map
        ]
        neu_dst_chunks = [
            _trim_seq_prefix(dst_map[t].hidden_states, skip_prefix)
            for t in clean_neutral
            if t in dst_map
        ]
        neu_src_seqs = [
            _trim_seq_prefix(src_map[t].hidden_states, skip_prefix)
            for t in clean_neutral
            if t in src_map
        ]

        pos_acts_c = np.concatenate(pos_c_chunks, axis=0)
        ctrl_acts_c = np.concatenate(ctrl_c_chunks, axis=0)
        neu_acts_dst = np.concatenate(neu_dst_chunks, axis=0)

        slice_c, down_metrics = mine_consequence_slice_with_q85(
            sae_dst,
            pos_acts_c,
            ctrl_acts_c,
            neu_acts_dst,
            layer=r.dst_layer,
            d_content_guard=d_content_guard,
            forbidden_indices=dst_forb,
            max_pos=max_pos,
            max_neg=max_neg,
        )

        bridge = fit_sparse_synaptic_bridge(
            bridge_id=r.bridge_id,
            slice_A=slice_a,
            slice_B=slice_b,
            slice_C=slice_c,
            seq_acts_by_cell=train_seqs,
            gate_deadzone=r.gate_deadzone,
            sensitization_kappa=r.sensitization_kappa,
            alpha_pos=r.alpha_pos,
            alpha_neg=r.alpha_neg,
            max_delta_ratio=r.max_delta_ratio,
            rule_name=r.rule_name,
            skip_prefix_positions=skip_prefix,
            direct_anchor_k=r.direct_anchor_k,
            direct_gate_min=r.direct_gate_min,
            direct_floor_scale=r.direct_floor_scale,
        )

        ver_res: Optional[Dict[str, Any]] = None
        passed = True
        if verifier_fn is not None:
            ver_res = _invoke_verifier_fn(
                verifier_fn,
                bridge,
                r,
                heldout_seq_acts=heldout_seqs,
                train_seq_acts=train_seqs,
                neutral_seq_acts=neu_src_seqs,
            )
            if "certified" in ver_res:
                passed = bool(ver_res["certified"])
            elif "passed" in ver_res:
                passed = bool(ver_res["passed"])
            else:
                t1_ok = bool(ver_res.get("passed_tier1", True))
                t2_ok = bool(ver_res.get("passed_tier2", True))
                t3_ok = bool(ver_res.get("passed_leakage", True))
                passed = t1_ok and t2_ok and t3_ok

        entry_report: Dict[str, Any] = {
            "bridge_id": bridge.bridge_id,
            "rule_name": bridge.rule_name,
            "bridge_type": r.bridge_type,
            "anchor_aliases": list(r.anchor_aliases),
            "src_layer": int(bridge.src_layer),
            "dst_layer": int(bridge.dst_layer),
            "upstream": up_metrics,
            "downstream": down_metrics,
            "sparsity": bridge.sparsity_stats(),
            "verification": ver_res,
            "certified": bool(passed),
        }
        per_bridge_report[bridge.bridge_id] = entry_report
        if passed:
            certified.append(bridge)
        else:
            quarantined.append(entry_report)

    report: Dict[str, Any] = {
        "compiled_count": len(recipe_list),
        "certified_count": len(certified),
        "quarantined_count": len(quarantined),
        "certified_ids": [b.bridge_id for b in certified],
        "quarantined": quarantined,
        "per_bridge": per_bridge_report,
    }
    return certified, report


# ---------------------------------------------------------------------------
# 4. Pluggable Packer Seam (`BaseBridgePacker`, `Slot5BridgePacker`)
# ---------------------------------------------------------------------------


class BaseBridgePacker(ABC):
    """Abstract packer seam for packaging certified Slot 5 `SynapticBridgeItem`s."""

    @abstractmethod
    def pack(
        self,
        bridges: Sequence[SynapticBridgeItem],
        output_dir: str,
        **kwargs: Any,
    ) -> str:
        """Persist `bridges` into `output_dir` and return `output_dir`."""


class Slot5BridgePacker(BaseBridgePacker):
    """
    Packs certified `SynapticBridgeItem`s into Slot 5 (`bridges/`) of either an existing
    4-slot Cartridge (copying/preserving Slots 1–4 untouched) or a standalone `version="2.0"`
    Cartridge bundle, writes `bridge_assembly_report.json`, and validates via `load_cartridge_bundle`.
    """

    def pack(
        self,
        bridges: Sequence[SynapticBridgeItem],
        output_dir: str,
        *,
        base_cartridge_dir: Optional[str] = None,
        name: Optional[str] = None,
        base_model: str = "Qwen/Qwen3-8B",
        recipes: Optional[Sequence[BridgeRuleRecipe]] = None,
        report_data: Optional[Dict[str, Any]] = None,
        bridge_state_mode: str = "per_turn_stateless",
        default_gate_deadzone: float = 0.24,
        default_sensitization_kappa: float = 0.65,
        marginal_max_delta_ratio: float = 0.22,
        combined_max_delta_ratio: float = 0.38,
    ) -> str:
        norm_state = str(bridge_state_mode or "per_turn_stateless").strip().lower()
        if norm_state not in LEGAL_BRIDGE_STATE_MODES:
            raise ValueError(
                f"Unsupported bridge_state_mode '{bridge_state_mode}'. "
                f"Expected one of {LEGAL_BRIDGE_STATE_MODES}."
            )

        out_abs = os.path.abspath(output_dir)
        if base_cartridge_dir is not None:
            base_abs = os.path.abspath(base_cartridge_dir)
            base_manifest_path = os.path.join(base_abs, "manifest.json")
            if not os.path.isdir(base_abs) or not os.path.isfile(base_manifest_path):
                raise FileNotFoundError(
                    f"base_cartridge_dir '{base_cartridge_dir}' must exist and contain manifest.json."
                )
            if base_abs != out_abs:
                os.makedirs(out_abs, exist_ok=True)
                for entry in os.listdir(base_abs):
                    if entry in ("bridges", "manifest.json", "bridge_assembly_report.json"):
                        continue
                    src_p = os.path.join(base_abs, entry)
                    dst_p = os.path.join(out_abs, entry)
                    if os.path.isdir(src_p):
                        shutil.copytree(src_p, dst_p, dirs_exist_ok=True)
                    else:
                        shutil.copy2(src_p, dst_p)
            with open(base_manifest_path, "r", encoding="utf-8") as f:
                manifest: Dict[str, Any] = json.load(f)
            if name is not None:
                manifest["name"] = str(name)
        else:
            os.makedirs(out_abs, exist_ok=True)
            manifest = {
                "version": "2.0",
                "name": str(name or "BridgeCartridge"),
                "base_model": str(base_model),
                "skip_prefix_positions": 2,
                "plasticity": {
                    "gamma": 0.70,
                    "initial_warmth": 0.0,
                    "auto_trigger": False,
                },
            }

        bridge_files = write_synaptic_bridge_files(
            out_abs,
            bridges,
            caller_name="Slot5BridgePacker",
        )
        manifest["bridges"] = build_bridge_manifest_section(
            bridges,
            bridge_files=bridge_files,
            state_mode=norm_state,
            enabled=True,
            default_coeff=1.0,
            default_gate_deadzone=float(default_gate_deadzone),
            default_sensitization_kappa=float(default_sensitization_kappa),
            marginal_max_delta_ratio=float(marginal_max_delta_ratio),
            combined_max_delta_ratio=float(combined_max_delta_ratio),
            include_marginal_when_zero=True,
        )

        with open(os.path.join(out_abs, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

        recipe_by_id = {r.bridge_id: r for r in (recipes or ())}
        bridges_report_entries: List[Dict[str, Any]] = []
        for b in bridges:
            rec = recipe_by_id.get(b.bridge_id)
            per_b = (
                (report_data or {}).get("per_bridge", {}).get(b.bridge_id, {})
                if isinstance(report_data, dict)
                else {}
            )
            bridges_report_entries.append(
                {
                    "bridge_id": b.bridge_id,
                    "rule_name": b.rule_name,
                    "src_layer": int(b.src_layer),
                    "dst_layer": int(b.dst_layer),
                    "bridge_type": rec.bridge_type if rec is not None else per_b.get("bridge_type", "type_l"),
                    "anchor_aliases": (
                        list(rec.anchor_aliases)
                        if rec is not None
                        else list(per_b.get("anchor_aliases") or [])
                    ),
                    "source_spans": list(rec.source_spans) if rec is not None else [],
                    "sparsity": b.sparsity_stats(),
                    "verification": per_b.get("verification"),
                }
            )

        assembly_report: Dict[str, Any] = {
            "schema": "bridge_assembly_report_v1",
            "name": manifest.get("name"),
            "base_model": manifest.get("base_model"),
            "base_cartridge_dir": base_cartridge_dir,
            "state_mode": norm_state,
            "bridge_count": len(bridges),
            "bridges": bridges_report_entries,
        }
        if report_data is not None:
            assembly_report["compile_report"] = report_data

        with open(os.path.join(out_abs, "bridge_assembly_report.json"), "w", encoding="utf-8") as f:
            json.dump(assembly_report, f, ensure_ascii=False, indent=2)

        load_cartridge_bundle(out_abs)
        return out_abs


# ---------------------------------------------------------------------------
# 5. Unified CLI (`main`)
# ---------------------------------------------------------------------------


def _parse_sae_map(raw_specs: Optional[Sequence[str]]) -> Dict[int, str]:
    if not raw_specs:
        return {}
    out: Dict[int, str] = {}
    for spec in raw_specs:
        s = str(spec).strip()
        if not s:
            continue
        if "=" in s:
            l_str, path = s.split("=", 1)
            out[int(l_str.strip())] = path.strip()
        elif os.path.isfile(s):
            with open(s, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError(f"--sae-map JSON '{s}' must be an object mapping layer -> path.")
            for k, v in data.items():
                out[int(k)] = str(v)
        else:
            raise ValueError(
                f"Invalid --sae-map entry '{spec}'. Provide a JSON path or 'layer=path'."
            )
    return out


def _read_text_lines_or_json(path: Optional[str]) -> List[str]:
    if not path:
        return []
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Text file not found: {path}")
    if os.path.splitext(path)[1].lower() == ".json":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, list):
            return [str(x).strip() for x in payload if str(x).strip()]
        if isinstance(payload, dict):
            for key in ("texts", "prompts", "terms", "entities"):
                if isinstance(payload.get(key), list):
                    return [str(x).strip() for x in payload[key] if str(x).strip()]
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")]


def _resolve_entity_terms_arg(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    if os.path.isfile(raw):
        return _read_text_lines_or_json(raw)
    return [t.strip() for t in re.split(r"[,，\n]+", raw) if t.strip()]


def _filter_complete_recipes(recipes: Sequence[BridgeRuleRecipe]) -> List[BridgeRuleRecipe]:
    """Filter recipes to those with all 4 non-empty `train_2x2` cells and non-empty `consequence_pairs`."""
    complete: List[BridgeRuleRecipe] = []
    for r in recipes:
        missing_cells = [ck for ck in VALID_CELL_KEYS if not r.train_2x2.get(ck)]
        if missing_cells or not r.consequence_pairs:
            logger.warning(
                f"Skipping incomplete bridge recipe '{r.bridge_id}' "
                f"(missing_train_cells={missing_cells}, consequence_pairs={len(r.consequence_pairs)})."
            )
            continue
        complete.append(r)
    return complete


def build_default_bridge_verifier(
    *,
    backend: Any,
    model: Any,
    tokenizer: Any,
    entity_terms: Sequence[str] = (),
    max_active_ppl_ratio: float = 1.25,
    min_margin_gain: float = 0.02,
) -> Callable[..., Dict[str, Any]]:
    """Build the CLI Tier 1 + Tier 2 counterfactual + Tier 3 leakage verification callback."""
    from pipeline.miners.bridges.bridge_verifier import (
        evaluate_bridge_truth_table_from_acts,
        filter_and_certify_bridges,
        scan_entity_leakage,
        verify_bridge_counterfactual_logprob,
    )

    global_entities = list(entity_terms)

    def _default_verifier(
        bridge: SynapticBridgeItem,
        recipe: BridgeRuleRecipe,
        seq_acts_by_cell: Dict[str, List[np.ndarray]],
        neutral_seq_acts: List[np.ndarray],
        heldout_seq_acts_by_cell: Optional[Dict[str, List[np.ndarray]]] = None,
    ) -> Dict[str, Any]:
        eval_acts = (
            heldout_seq_acts_by_cell
            if heldout_seq_acts_by_cell is not None
            and all(len(heldout_seq_acts_by_cell.get(ck, ())) > 0 for ck in VALID_CELL_KEYS)
            else seq_acts_by_cell
        )
        t1 = evaluate_bridge_truth_table_from_acts(
            bridge,
            seq_acts_by_cell=eval_acts,
            neutral_seq_acts=neutral_seq_acts,
        )
        t2: Optional[Dict[str, Any]] = None
        if recipe.consequence_continuations:
            t2 = verify_bridge_counterfactual_logprob(
                bridge,
                recipe.consequence_continuations,
                backend=backend,
                model=model,
                tokenizer=tokenizer,
                max_active_ppl_ratio=float(max_active_ppl_ratio),
                min_margin_gain=float(min_margin_gain),
            )
        alias_lower = {a.lower() for a in recipe.anchor_aliases}
        ban = [
            t
            for t in _clean_str_list(
                global_entities + list(recipe.entity_blacklist_terms), dedup=True
            )
            if t.lower() not in alias_lower
        ]
        c_texts = [tgt for tgt, _ in recipe.consequence_pairs]
        lk = (
            scan_entity_leakage(c_texts, ban)
            if ban
            else {"response_leakage_rate": 0.0, "passed_leakage": True}
        )
        lk["bridge_id"] = bridge.bridge_id
        cert, _, summary = filter_and_certify_bridges(
            [bridge],
            [t1],
            tier2_reports=[t2] if t2 is not None else None,
            leakage_reports=[lk],
        )
        return {
            "certified": len(cert) == 1,
            "tier1": t1,
            "tier2": t2,
            "leakage": lk,
            "summary": summary,
        }

    return _default_verifier


def _align_recipes_to_available_sae_layers(
    recipes: Sequence[BridgeRuleRecipe],
    available_layers: Iterable[int],
) -> List[BridgeRuleRecipe]:
    """
    Ensure every recipe's `(src_layer, dst_layer)` exists in `available_layers` by preserving exact
    matches and snapping out-of-range layers to the nearest available pair with `src < dst`.
    """
    avail = sorted({int(x) for x in available_layers})
    if len(avail) < 2:
        raise ValueError(
            f"Need at least 2 distinct SAE layers (src < dst) in --sae-map, got {avail}."
        )
    avail_set = set(avail)
    aligned: List[BridgeRuleRecipe] = []
    for r in recipes:
        if r.src_layer in avail_set and r.dst_layer in avail_set and r.src_layer < r.dst_layer:
            aligned.append(r)
            continue
        dst_cand = (
            r.dst_layer
            if r.dst_layer in avail_set and r.dst_layer > avail[0]
            else min((l for l in avail if l > avail[0]), key=lambda l: (abs(l - r.dst_layer), -l))
        )
        valid_srcs = [l for l in avail if l < dst_cand]
        src_cand = (
            r.src_layer
            if r.src_layer in avail_set and r.src_layer < dst_cand
            else min(valid_srcs, key=lambda l: (abs(l - r.src_layer), l))
        )
        logger.warning(
            f"Snapped recipe '{r.bridge_id}' layers L{r.src_layer}->L{r.dst_layer} "
            f"to available SAE layers L{src_cand}->L{dst_cand}."
        )
        payload = r.to_dict()
        payload["src_layer"] = int(src_cand)
        payload["dst_layer"] = int(dst_cand)
        aligned.append(BridgeRuleRecipe.from_dict(payload))
    return aligned


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cartridge v2.2 Book-to-Bridge Assembler, Packer & Verifier CLI"
    )
    parser.add_argument("--backend", choices=["auto", "mlx", "torch"], default="auto")
    parser.add_argument("--model", type=str, default=None, help="Base model path or HF repo ID")
    parser.add_argument("--precision", type=str, default="auto", help="Model precision (4-bit forbidden)")
    parser.add_argument("--recipe", type=str, required=True, help="Path to bridges_recipe.json")
    parser.add_argument("--book", type=str, default=None, help="Path to source book .txt for Stage 1 extraction")
    parser.add_argument("--extract-only", action="store_true", help="Only extract recipes from --book and save --recipe")
    parser.add_argument("--chunk-chars", type=int, default=5500, help="Book chunk size in characters")
    parser.add_argument("--chunk-overlap", type=int, default=300, help="Overlap between adjacent book chunks")
    parser.add_argument("--max-chunks", type=int, default=None, help="Optional cap on number of book chunks")
    parser.add_argument("--max-rules-per-chunk", type=int, default=2, help="Max bridge rules extracted per chunk")
    parser.add_argument(
        "--sae-map",
        nargs="+",
        default=None,
        help="JSON path or repeatable layer=path entries (e.g. 12=/p1 15=/p2 18=/p3)",
    )
    parser.add_argument(
        "--apply-b-dec",
        choices=["auto", "true", "false"],
        default="auto",
        help="Override SAE apply_b_dec_to_input flag ('auto' infers from checkpoint/repo metadata)",
    )
    parser.add_argument("--neutral-file", type=str, default=None, help="Neutral census texts (.txt or .json)")
    parser.add_argument("--base-cartridge", type=str, default=None, help="Optional existing 4-slot cartridge directory")
    parser.add_argument("--output-dir", type=str, default=None, help="Output Cartridge directory")
    parser.add_argument("--skip-verify", action="store_true", help="Skip Tier 1/2/3 verification filtering")
    parser.add_argument("--min-margin-gain", type=float, default=0.02, help="Tier 2 min counterfactual margin gain")
    parser.add_argument("--max-active-ppl-ratio", type=float, default=1.25, help="Tier 2 max active PPL ratio")
    parser.add_argument("--entity-terms", type=str, default=None, help="Comma-separated or file path of entity terms")
    parser.add_argument("--name", type=str, default=None, help="Cartridge name override")
    parser.add_argument("--config", type=str, default="pipeline/config.yaml", help="Pipeline YAML config for LLMClient")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    validate_v2_1_precision(args.precision)
    if args.model:
        validate_v2_1_precision(args.model)

    if args.book:
        with open(args.book, "r", encoding="utf-8") as f:
            book_text = f.read()
        cfg = load_pipeline_config(config_path=args.config)
        llm_client = LLMClient(cfg.get("llm") or {})
        if is_placeholder_secret(llm_client.api_key):
            raise RuntimeError(
                "CARTRIDGE_LLM_API_KEY is missing or placeholder; configure .env or environment variable."
            )
        raw_recipes = extract_bridge_recipes_from_book(
            book_text,
            llm_client,
            chunk_chars=args.chunk_chars,
            chunk_overlap=args.chunk_overlap,
            max_chunks=args.max_chunks,
            max_rules_per_chunk=args.max_rules_per_chunk,
        )
        recipes = _filter_complete_recipes(raw_recipes)
        if not recipes:
            raise RuntimeError(
                f"Book extraction from '{args.book}' produced 0 valid complete bridge recipes; "
                f"refusing to overwrite '{args.recipe}'."
            )
        save_bridge_recipes_json(recipes, args.recipe)
        if args.extract_only:
            logger.info(f"Extracted {len(recipes)} recipes to '{args.recipe}' (--extract-only).")
            return 0
    else:
        recipes = _filter_complete_recipes(load_bridge_recipes_json(args.recipe))

    if args.extract_only:
        return 0

    if not args.output_dir:
        raise ValueError("--output-dir is required unless --extract-only is set.")
    if not args.model:
        raise ValueError("--model is required for compiling bridges.")

    sae_paths = _parse_sae_map(args.sae_map)
    if not sae_paths:
        raise ValueError("--sae-map is required for compiling bridges.")
    apply_b_dec_override = (
        None if args.apply_b_dec == "auto" else (args.apply_b_dec == "true")
    )
    sae_by_layer = {
        layer_idx: load_pretrained_sae(
            path,
            layer=layer_idx,
            apply_b_dec_to_input=apply_b_dec_override,
            local_files_only=True,
        )
        for layer_idx, path in sae_paths.items()
    }

    neutral_texts = _read_text_lines_or_json(args.neutral_file)
    if not neutral_texts:
        from pipeline.evaluate import DEFAULT_MODERN_TRANSFER_PROMPTS

        neutral_texts = list(DEFAULT_MODERN_TRANSFER_PROMPTS)

    entity_terms = _resolve_entity_terms_arg(args.entity_terms)
    backend = create_backend(args.backend, precision=args.precision)
    model, tokenizer = backend.load_model_and_tokenizer(args.model)

    verifier_fn = None
    if not args.skip_verify:
        verifier_fn = build_default_bridge_verifier(
            backend=backend,
            model=model,
            tokenizer=tokenizer,
            entity_terms=entity_terms,
            max_active_ppl_ratio=args.max_active_ppl_ratio,
            min_margin_gain=args.min_margin_gain,
        )

    recipes = _align_recipes_to_available_sae_layers(recipes, sae_by_layer.keys())
    bridges, compile_report = compile_bridge_recipes(
        recipes,
        backend,
        model,
        tokenizer,
        sae_by_layer,
        neutral_texts,
        entity_terms=entity_terms,
        verifier_fn=verifier_fn,
    )

    packer = Slot5BridgePacker()
    packer.pack(
        bridges,
        args.output_dir,
        base_cartridge_dir=args.base_cartridge,
        name=args.name,
        base_model=args.model,
        recipes=recipes,
        report_data=compile_report,
    )
    return 0


__all__ = [
    "BaseBridgePacker",
    "BridgeRuleRecipe",
    "DownstreamConsequenceSlice",
    "Slot5BridgePacker",
    "UpstreamFactorSlice",
    "build_arg_parser",
    "build_default_bridge_verifier",
    "compile_bridge_recipes",
    "extract_bridge_recipes_from_book",
    "fit_sparse_synaptic_bridge",
    "load_bridge_recipes_json",
    "main",
    "mine_consequence_slice_with_q85",
    "mine_disjoint_upstream_factors",
    "save_bridge_recipes_json",
]

if __name__ == "__main__":
    raise SystemExit(main())
