"""
Slot 4 (`Concepts v2`) Atomic Capsule Schema, Pack Serialization & Open Pack Merger
(`pipeline/miners/capsules/schema.py`).

NOTE: Uses ONLY Python standard library imports so it can be imported anywhere
(including `pipeline/runtime/bundle_io.py`) with zero circular dependencies.

Design & Alignment:
  1. 1:1 `AtomicCapsuleSpec` alignment with upstream `invoker` (`orrery/concepts_v2.py`):
     - Zero manual trigger/FAQ/`Type-EF`/`Type-EE` fields (`FORBIDDEN_MANUAL_TRIGGER_FIELDS`).
     - Zero blacklist guard (`exclude_aliases` MUST remain empty).
     - Zero fourth-wall spoiler / stage meta-prohibition phrases.
  2. Open Capsule Pack (`ConceptCapsulePack`) & lossless multi-pack merger
     (`world_base`, `character_private`, `community_addon`) preserving community entries
     for runtime `0.50` absorption.
"""

from dataclasses import dataclass, field
import json
import math
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

CONCEPT_CAPSULE_PACK_FORMAT_ID: str = "concept_capsule_pack_v2_4"

LEGAL_SOURCE_PACKS: Tuple[str, ...] = ("world_base", "character_private", "community_addon")
SOURCE_PACK_PRECEDENCE: Dict[str, int] = {
    "character_private": 3,
    "world_base": 2,
    "community_addon": 1,
}
LEGAL_GRANULARITIES: Tuple[str, ...] = ("auto", "overview", "detail")

FORBIDDEN_FOURTH_WALL_SPOILER_PHRASES: Tuple[str, ...] = (
    "勿剧透",
    "禁止剧透",
    "不要剧透",
    "不可剧透",
    "严禁剧透",
    "剧透",
    "不要提及未来",
    "禁止提及未来",
    "第四面墙",
    "do not spoil",
    "no spoilers",
    "don't spoil",
    "spoiler",
)

FORBIDDEN_STAGE_META_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"当前仅至第\s*[一二三四五六七八九十\d]+\s*阶段"),
    re.compile(r"第\s*[一二三四五六七八九十\d]+\s*(?:阶段|卷)\s*(?:还|尚)?未发生"),
    re.compile(r"后续(?:情节|剧情)?(?:未|尚未|还未)发生"),
    re.compile(r"do\s+not\s+mention\s+future", flags=re.IGNORECASE),
    re.compile(r"only\s+up\s+to\s+stage\s*\d+", flags=re.IGNORECASE),
)

FORBIDDEN_MANUAL_TRIGGER_FIELDS: Tuple[str, ...] = (
    "anchor_aliases",
    "secondary_aliases",
    "facet_type",
    "trigger_words",
    "keywords",
    "faq",
    "faq_questions",
    "train_11",
    "train_01",
    "secular_10",
    "neutral_00",
    "heldout_11",
)

HINDSIGHT_REVERSE_PATCH_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"双耳完好"),
    re.compile(r"耳朵完好"),
    re.compile(r"完好无损"),
    re.compile(r"(?:尚未|还未|还没|还没有)(?:开店|开业|断指|牺牲|失去|发生)"),
    re.compile(r"此时还没"),
    re.compile(r"目前尚未"),
    re.compile(r"将来会"),
    re.compile(r"日后会"),
    re.compile(r"后来才"),
    re.compile(r"未来将会"),
    re.compile(r"not\s+yet\s+opened", flags=re.IGNORECASE),
    re.compile(r"ears\s+still\s+intact", flags=re.IGNORECASE),
    re.compile(r"has\s+not\s+lost", flags=re.IGNORECASE),
    re.compile(r"will\s+later\s+(?:become|lose|open|fall)", flags=re.IGNORECASE),
)

SUBJECTIVE_PINK_ELEPHANT_PATTERNS: Tuple[re.Pattern[str], ...] = (
    # ZH negative-epistemic denial & secret-disclosure phrases (subjective:* only)
    re.compile(
        r"(?:压根|根本|完全|丝毫|全然|并|从|始终|至今|此刻|当时)?(?:没|未|不)"
        r"(?:察觉|知晓|知道|听说过?|意识到|发觉|发现|料到|得知)"
    ),
    re.compile(
        r"(?:毫无所知|一无所知|浑然不知|毫不知情|并不知情|蒙在鼓里|"
        r"无从知晓|无从想象|无从得知|竟不知|殊不知|却不知|未知的)"
    ),
    re.compile(r"(?:^|[\n\r])不知(?=[\u4e00-\u9fffA-Za-z0-9])"),
    re.compile(r"(?:是否曾出现在|是否真有|背后的真相|真实动机|暗中谋划|竟漏画|竟少了)"),
    # EN negative-epistemic denial & secret-disclosure phrases (subjective:* only)
    re.compile(r"\b(?:unaware|oblivious|ignorant)\s+(?:of|that|to)\b", flags=re.IGNORECASE),
    re.compile(
        r"\b(?:never|not|hardly|scarcely)\s+"
        r"(?:knew|known|heard\s+of|realized|noticed|suspected|imagined|discovered|learned)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(r"\b(?:has|have|had)\s+no\s+(?:idea|knowledge|clue|inkling)\b", flags=re.IGNORECASE),
    re.compile(
        r"\b(?:does|do|did)\s+not\s+"
        r"(?:know|realize|notice|suspect|hear\s+of|understand\s+the\s+truth)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:doesn't|don't|didn't)\s+(?:know|realize|notice|suspect)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(r"\blittle\s+(?:does|do|did)\s+\w+\s+know\b", flags=re.IGNORECASE),
)

GENERIC_FRAGMENT_TITLES: frozenset = frozenset(
    {
        "事件",
        "真相",
        "行动",
        "秘密",
        "人物",
        "历史",
        "总览",
        "细节",
        "背景",
        "设定",
        "剧情",
        "情报",
        "关系",
        "组织",
        "物品",
        "地点",
        "介绍",
        "摘要",
        "概述",
        "概要",
        "其他",
        "未知",
        "event",
        "truth",
        "action",
        "secret",
        "character",
        "history",
        "overview",
        "detail",
        "details",
        "background",
        "lore",
        "info",
        "summary",
        "plot",
        "item",
        "place",
        "organization",
        "faction",
    }
)

CAPSULE_TOKEN_MIN_FLOOR: int = 20
CAPSULE_TOKEN_SOFT_CAP: int = 110
CAPSULE_TOKEN_HARD_CAP: int = 180

_MARKDOWN_LIST_LINE_RE = re.compile(r"^\s*(?:[-*+•]\s+|•\s*|#{1,6}(?:\s+|$)|\d+[.)]\s+)")
_TITLE_SPLIT_RE = re.compile(r"[·•・\-—/：:（）()【】\[\]、,，\s]+")
_TITLE_DELIM_CHARS: Tuple[str, ...] = ("·", "•", "・", " ", "-", "_", "/", "：", ":")
_ASCII_EDGE_RE = re.compile(r"[A-Za-z0-9_]")
_CJK_IDEOGRAPH_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_CJK_PUNCT_RE = re.compile(r"[\u3000-\u303f\uff00-\uffef]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9_']+")
_ASCII_PUNCT_RE = re.compile(r"[^\w\s\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]")


def _is_non_empty_forbidden_value(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, str):
        return bool(val.strip())
    if isinstance(val, (list, tuple, set, dict)):
        return len(val) > 0
    return True


def _find_fourth_wall_match(text: str) -> Optional[str]:
    raw = str(text or "")
    lower = raw.lower()
    for phrase in FORBIDDEN_FOURTH_WALL_SPOILER_PHRASES:
        if phrase.lower() in lower:
            return phrase
    for pat in FORBIDDEN_STAGE_META_PATTERNS:
        m = pat.search(raw)
        if m is not None:
            return m.group(0)
    return None


def _contains_term(text: str, term: str) -> bool:
    hay = str(text or "")
    needle = str(term or "").strip()
    if not hay or not needle:
        return False
    left_ascii = bool(_ASCII_EDGE_RE.match(needle[0]))
    right_ascii = bool(_ASCII_EDGE_RE.match(needle[-1]))
    if left_ascii or right_ascii:
        prefix = r"(?<![A-Za-z0-9_])" if left_ascii else ""
        suffix = r"(?![A-Za-z0-9_])" if right_ascii else ""
        pat = re.compile(f"{prefix}{re.escape(needle)}{suffix}", flags=re.IGNORECASE)
        return pat.search(hay) is not None
    return needle in hay


def _mask_term(text: str, term: str) -> str:
    hay = str(text or "")
    needle = str(term or "").strip()
    if not hay or not needle:
        return hay
    left_ascii = bool(_ASCII_EDGE_RE.match(needle[0]))
    right_ascii = bool(_ASCII_EDGE_RE.match(needle[-1]))
    if left_ascii or right_ascii:
        prefix = r"(?<![A-Za-z0-9_])" if left_ascii else ""
        suffix = r"(?![A-Za-z0-9_])" if right_ascii else ""
        pat = re.compile(f"{prefix}{re.escape(needle)}{suffix}", flags=re.IGNORECASE)
        return pat.sub(" ", hay)
    return hay.replace(needle, " ")


def estimate_capsule_tokens(text: str, tokenizer: Any = None) -> int:
    """
    Count tokens in `text` using `tokenizer.encode(..., add_special_tokens=False)` when
    provided, or a calibrated CJK+Latin BPE estimator when running without a tokenizer.
    """
    raw = str(text or "")
    if not raw.strip():
        return 0
    if tokenizer is not None:
        try:
            return int(len(tokenizer.encode(raw, add_special_tokens=False)))
        except TypeError:
            return int(len(tokenizer.encode(raw)))

    cjk_chars = len(_CJK_IDEOGRAPH_RE.findall(raw))
    cjk_punct = len(_CJK_PUNCT_RE.findall(raw))
    stripped_for_latin = _CJK_IDEOGRAPH_RE.sub(" ", raw)
    stripped_for_latin = _CJK_PUNCT_RE.sub(" ", stripped_for_latin)
    latin_words = len(_LATIN_WORD_RE.findall(stripped_for_latin))
    ascii_punct = len(_ASCII_PUNCT_RE.findall(stripped_for_latin))
    est = math.ceil(cjk_chars * 0.85 + cjk_punct * 0.5 + latin_words * 1.25 + ascii_punct * 0.4)
    return max(1, int(est))


def _normalize_exclude_aliases(raw: Any) -> Tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        s = raw.strip()
        return (s,) if s else ()
    if isinstance(raw, (list, tuple, set)):
        out = [str(x).strip() for x in raw if str(x or "").strip()]
        return tuple(out)
    raise ValueError(f"exclude_aliases must be a sequence or empty, got {type(raw).__name__}.")


@dataclass
class AtomicCapsuleSpec:
    """
    1:1 upstream-aligned atomic Slot 4 `Concepts v2` capsule record (`orrery/concepts_v2.py`).
    """

    capsule_id: str
    title: str
    text: str
    source_pack: str = "world_base"
    granularity: str = "auto"
    min_stage: int = 0
    max_stage: Optional[int] = None
    perspective: str = "objective"
    perspective_topic_key: Optional[str] = None
    afterglow_impulse: Dict[str, float] = field(default_factory=dict)
    exclude_aliases: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.capsule_id = str(self.capsule_id or "").strip()
        if not self.capsule_id:
            raise ValueError("AtomicCapsuleSpec.capsule_id must be a non-empty string.")

        self.title = str(self.title or "").strip()
        if not self.title:
            raise ValueError(f"AtomicCapsuleSpec('{self.capsule_id}').title must be non-empty.")

        self.text = str(self.text or "").strip()
        if not self.text:
            raise ValueError(f"AtomicCapsuleSpec('{self.capsule_id}').text must be non-empty.")

        self.source_pack = str(self.source_pack or "world_base").strip()
        if self.source_pack not in LEGAL_SOURCE_PACKS:
            raise ValueError(
                f"AtomicCapsuleSpec('{self.capsule_id}').source_pack='{self.source_pack}' "
                f"must be one of {LEGAL_SOURCE_PACKS}."
            )

        self.granularity = str(self.granularity or "auto").strip()
        if self.granularity not in LEGAL_GRANULARITIES:
            raise ValueError(
                f"AtomicCapsuleSpec('{self.capsule_id}').granularity='{self.granularity}' "
                f"must be one of {LEGAL_GRANULARITIES}."
            )

        if isinstance(self.min_stage, bool):
            raise ValueError(f"AtomicCapsuleSpec('{self.capsule_id}').min_stage must be int.")
        self.min_stage = int(self.min_stage)
        if self.min_stage < 0:
            raise ValueError(
                f"AtomicCapsuleSpec('{self.capsule_id}').min_stage must be >= 0, got {self.min_stage}."
            )

        if self.max_stage is not None:
            if isinstance(self.max_stage, bool):
                raise ValueError(f"AtomicCapsuleSpec('{self.capsule_id}').max_stage must be int or None.")
            self.max_stage = int(self.max_stage)
            if self.max_stage < self.min_stage:
                raise ValueError(
                    f"AtomicCapsuleSpec('{self.capsule_id}').max_stage ({self.max_stage}) "
                    f"must be >= min_stage ({self.min_stage})."
                )

        raw_persp = str(self.perspective or "objective").strip()
        if raw_persp == "objective":
            self.perspective = "objective"
        elif raw_persp.startswith("subjective:"):
            persona_id = raw_persp.split(":", 1)[1].strip()
            if not persona_id:
                raise ValueError(
                    f"AtomicCapsuleSpec('{self.capsule_id}').perspective='{raw_persp}' "
                    "must specify a non-empty persona_id after 'subjective:'."
                )
            self.perspective = f"subjective:{persona_id}"
        else:
            raise ValueError(
                f"AtomicCapsuleSpec('{self.capsule_id}').perspective='{raw_persp}' "
                "must be 'objective' or 'subjective:<persona_id>'."
            )

        if self.perspective_topic_key is not None:
            ptk = str(self.perspective_topic_key).strip()
            self.perspective_topic_key = ptk or None

        if self.afterglow_impulse is None:
            self.afterglow_impulse = {}
        elif not isinstance(self.afterglow_impulse, Mapping):
            raise ValueError(
                f"AtomicCapsuleSpec('{self.capsule_id}').afterglow_impulse must be a mapping."
            )
        else:
            norm_impulse: Dict[str, float] = {}
            for k, v in self.afterglow_impulse.items():
                key = str(k or "").strip()
                if not key:
                    raise ValueError(
                        f"AtomicCapsuleSpec('{self.capsule_id}').afterglow_impulse contains empty key."
                    )
                val = float(v)
                if not math.isfinite(val):
                    raise ValueError(
                        f"AtomicCapsuleSpec('{self.capsule_id}').afterglow_impulse['{key}'] "
                        f"must be finite, got {v}."
                    )
                norm_impulse[key] = val
            self.afterglow_impulse = norm_impulse

        # Zero-Blacklist Guard
        norm_excl = _normalize_exclude_aliases(self.exclude_aliases)
        if norm_excl:
            raise ValueError(
                f"AtomicCapsuleSpec('{self.capsule_id}') violated Zero-Blacklist Guard: "
                f"exclude_aliases must be empty, got {norm_excl}."
            )
        self.exclude_aliases = ()

        # Zero Fourth-Wall / Stage Meta-Prohibition Guard
        hit_title = _find_fourth_wall_match(self.title)
        if hit_title is not None:
            raise ValueError(
                f"AtomicCapsuleSpec('{self.capsule_id}') title contains forbidden fourth-wall/spoiler "
                f"or stage meta-prohibition phrase: '{hit_title}'."
            )
        hit_text = _find_fourth_wall_match(self.text)
        if hit_text is not None:
            raise ValueError(
                f"AtomicCapsuleSpec('{self.capsule_id}') text contains forbidden fourth-wall/spoiler "
                f"or stage meta-prohibition phrase: '{hit_text}'."
            )

    def matches_stage(self, stage: Optional[int]) -> bool:
        """Return True if this capsule is active at `stage` (or `stage is None`)."""
        if stage is None:
            return True
        st = int(stage)
        if st < self.min_stage:
            return False
        if self.max_stage is not None and st > self.max_stage:
            return False
        return True

    def is_visible_for_persona(self, persona_id: Optional[str]) -> bool:
        """Objective capsules are visible to all; subjective capsules match only their persona."""
        if self.perspective == "objective":
            return True
        return self.is_subjective_for(persona_id)

    def is_subjective_for(self, persona_id: Optional[str]) -> bool:
        """Return True iff this capsule is `subjective:<persona_id>` matching `persona_id`."""
        if not self.perspective.startswith("subjective:") or persona_id is None:
            return False
        pid = str(persona_id).strip()
        if not pid:
            return False
        return self.perspective.split(":", 1)[1] == pid

    def to_dict(self) -> Dict[str, Any]:
        return {
            "capsule_id": self.capsule_id,
            "title": self.title,
            "text": self.text,
            "source_pack": self.source_pack,
            "granularity": self.granularity,
            "min_stage": int(self.min_stage),
            "max_stage": int(self.max_stage) if self.max_stage is not None else None,
            "perspective": self.perspective,
            "perspective_topic_key": self.perspective_topic_key,
            "afterglow_impulse": dict(self.afterglow_impulse),
            "exclude_aliases": list(self.exclude_aliases),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AtomicCapsuleSpec":
        if not isinstance(payload, Mapping):
            raise TypeError(f"Expected mapping for AtomicCapsuleSpec.from_dict, got {type(payload).__name__}.")

        # Zero Manual Trigger / FAQ / Type-EF / Type-EE Guard
        for forbidden_key in FORBIDDEN_MANUAL_TRIGGER_FIELDS:
            if forbidden_key in payload and _is_non_empty_forbidden_value(payload[forbidden_key]):
                raise ValueError(
                    f"Capsule '{payload.get('capsule_id', '<unknown>')}' contains forbidden manual "
                    f"trigger/FAQ/legacy field '{forbidden_key}'."
                )

        return cls(
            capsule_id=payload.get("capsule_id", ""),
            title=payload.get("title", ""),
            text=payload.get("text", ""),
            source_pack=payload.get("source_pack", "world_base"),
            granularity=payload.get("granularity", "auto"),
            min_stage=0 if payload.get("min_stage") is None else payload["min_stage"],
            max_stage=payload.get("max_stage"),
            perspective=payload.get("perspective", "objective"),
            perspective_topic_key=payload.get("perspective_topic_key"),
            afterglow_impulse=payload.get("afterglow_impulse") or {},
            exclude_aliases=payload.get("exclude_aliases") or (),
        )


@dataclass
class ConceptCapsulePack:
    """
    Open Slot 4 `Concepts v2` pack combining `world_base`, `character_private`,
    and `community_addon` atomic capsules with stage & hierarchy metadata.
    """

    pack_id: str
    world_id: str
    capsules: List[AtomicCapsuleSpec] = field(default_factory=list)
    format_id: str = CONCEPT_CAPSULE_PACK_FORMAT_ID
    domain_kind: str = "original"
    default_stage: Optional[int] = None
    personas: List[str] = field(default_factory=list)
    stage_labels: Dict[str, str] = field(default_factory=dict)
    overview_children: Dict[str, List[str]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.pack_id = str(self.pack_id or "").strip()
        if not self.pack_id:
            raise ValueError("ConceptCapsulePack.pack_id must be a non-empty string.")
        self.world_id = str(self.world_id or "").strip()
        if not self.world_id:
            raise ValueError("ConceptCapsulePack.world_id must be a non-empty string.")
        self.format_id = str(self.format_id or CONCEPT_CAPSULE_PACK_FORMAT_ID).strip()
        if self.format_id != CONCEPT_CAPSULE_PACK_FORMAT_ID:
            raise ValueError(
                f"Unsupported ConceptCapsulePack format_id '{self.format_id}'. "
                f"Expected '{CONCEPT_CAPSULE_PACK_FORMAT_ID}'."
            )
        self.domain_kind = str(self.domain_kind or "original").strip() or "original"
        if self.default_stage is not None:
            if isinstance(self.default_stage, bool):
                raise ValueError("ConceptCapsulePack.default_stage must be int or None.")
            self.default_stage = int(self.default_stage)
            if self.default_stage < 0:
                raise ValueError(
                    f"ConceptCapsulePack.default_stage must be >= 0, got {self.default_stage}."
                )

        normalized_capsules: List[AtomicCapsuleSpec] = []
        for item in self.capsules or ():
            if isinstance(item, AtomicCapsuleSpec):
                normalized_capsules.append(item)
            elif isinstance(item, Mapping):
                normalized_capsules.append(AtomicCapsuleSpec.from_dict(item))
            else:
                raise TypeError(
                    f"ConceptCapsulePack.capsules items must be AtomicCapsuleSpec, got {type(item).__name__}."
                )
        self.capsules = normalized_capsules

        seen_personas: Set[str] = set()
        norm_personas: List[str] = []
        for p in self.personas or ():
            ps = str(p or "").strip()
            if ps and ps not in seen_personas:
                seen_personas.add(ps)
                norm_personas.append(ps)
        self.personas = norm_personas

        self.stage_labels = {
            str(k).strip(): str(v) for k, v in (self.stage_labels or {}).items() if str(k).strip()
        }
        self.overview_children = {
            str(k).strip(): [str(cid).strip() for cid in (v or ()) if str(cid).strip()]
            for k, v in (self.overview_children or {}).items()
            if str(k).strip()
        }
        self.metadata = dict(self.metadata or {})

    def resolved_personas(self) -> List[str]:
        out = list(self.personas)
        seen = set(out)
        for cap in self.capsules:
            if cap.perspective.startswith("subjective:"):
                pid = cap.perspective.split(":", 1)[1]
                if pid not in seen:
                    seen.add(pid)
                    out.append(pid)
        return out

    def source_pack_counts(self) -> Dict[str, int]:
        return {
            sp: sum(1 for c in self.capsules if c.source_pack == sp)
            for sp in LEGAL_SOURCE_PACKS
        }

    def granularity_counts(self) -> Dict[str, int]:
        return {
            g: sum(1 for c in self.capsules if c.granularity == g)
            for g in LEGAL_GRANULARITIES
        }

    def perspective_topic_keys(self) -> List[str]:
        keys = {
            c.perspective_topic_key
            for c in self.capsules
            if c.perspective_topic_key is not None
        }
        return sorted(keys)

    def to_manifest_dict(
        self,
        *,
        capsules_file: str = "capsules.jsonl",
        linter_report: Optional[Any] = None,
    ) -> Dict[str, Any]:
        linter_summary: Optional[Dict[str, Any]] = None
        if linter_report is not None:
            if hasattr(linter_report, "summary") and callable(linter_report.summary):
                linter_summary = linter_report.summary()
            elif isinstance(linter_report, Mapping):
                linter_summary = dict(linter_report)
        return {
            "format": self.format_id,
            "pack_id": self.pack_id,
            "world_id": self.world_id,
            "domain_kind": self.domain_kind,
            "default_stage": self.default_stage,
            "num_capsules": len(self.capsules),
            "source_pack_counts": self.source_pack_counts(),
            "granularity_counts": self.granularity_counts(),
            "personas": self.resolved_personas(),
            "perspective_topic_keys": self.perspective_topic_keys(),
            "stage_labels": dict(self.stage_labels),
            "overview_children": {k: list(v) for k, v in self.overview_children.items()},
            "capsules_file": capsules_file,
            "linter_summary": linter_summary,
            "metadata": dict(self.metadata),
        }


def save_capsule_pack(
    output_dir_or_jsonl: str,
    pack: ConceptCapsulePack,
    *,
    linter_report: Optional[Any] = None,
) -> Tuple[str, str]:
    """
    Save `pack` to `capsules.jsonl` (one UTF-8 JSON object per line) and
    `capsule_pack_manifest.json`. Returns `(jsonl_path, manifest_path)`.
    """
    if not isinstance(pack, ConceptCapsulePack):
        raise TypeError(f"Expected ConceptCapsulePack, got {type(pack).__name__}.")

    target = str(output_dir_or_jsonl)
    if target.lower().endswith(".jsonl"):
        jsonl_path = target
        out_dir = os.path.dirname(os.path.abspath(jsonl_path)) or "."
        manifest_path = os.path.join(out_dir, "capsule_pack_manifest.json")
    else:
        out_dir = target
        jsonl_path = os.path.join(out_dir, "capsules.jsonl")
        manifest_path = os.path.join(out_dir, "capsule_pack_manifest.json")

    os.makedirs(out_dir, exist_ok=True)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for cap in pack.capsules:
            f.write(json.dumps(cap.to_dict(), ensure_ascii=False) + "\n")

    manifest = pack.to_manifest_dict(
        capsules_file=os.path.basename(jsonl_path),
        linter_report=linter_report,
    )
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return jsonl_path, manifest_path


def load_capsule_pack(path: str) -> ConceptCapsulePack:
    """
    Load and strictly validate a `ConceptCapsulePack` from a directory, a
    `capsule_pack_manifest.json` path, or a `.jsonl` file path.
    """
    raw_path = str(path)
    manifest: Dict[str, Any] = {}
    jsonl_path: str

    if os.path.isdir(raw_path):
        manifest_path = os.path.join(raw_path, "capsule_pack_manifest.json")
        if os.path.isfile(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            c_file = str(manifest.get("capsules_file") or "capsules.jsonl")
            jsonl_path = c_file if os.path.isabs(c_file) else os.path.join(raw_path, c_file)
        else:
            jsonl_path = os.path.join(raw_path, "capsules.jsonl")
    elif os.path.isfile(raw_path):
        if raw_path.lower().endswith(".json"):
            with open(raw_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            base_dir = os.path.dirname(os.path.abspath(raw_path))
            c_file = str(manifest.get("capsules_file") or "capsules.jsonl")
            jsonl_path = c_file if os.path.isabs(c_file) else os.path.join(base_dir, c_file)
        else:
            jsonl_path = raw_path
            base_dir = os.path.dirname(os.path.abspath(jsonl_path))
            sibling_manifest = os.path.join(base_dir, "capsule_pack_manifest.json")
            if os.path.isfile(sibling_manifest):
                with open(sibling_manifest, "r", encoding="utf-8") as f:
                    cand = json.load(f)
                cand_file = str(cand.get("capsules_file") or "capsules.jsonl")
                if os.path.basename(cand_file) == os.path.basename(jsonl_path):
                    manifest = cand
    else:
        raise FileNotFoundError(f"Capsule pack path not found: {raw_path}")

    if manifest:
        fmt = str(manifest.get("format") or "").strip()
        if fmt and fmt != CONCEPT_CAPSULE_PACK_FORMAT_ID:
            raise ValueError(
                f"Unsupported capsule pack manifest format '{fmt}' in '{raw_path}'. "
                f"Expected '{CONCEPT_CAPSULE_PACK_FORMAT_ID}'."
            )

    if not os.path.isfile(jsonl_path):
        raise FileNotFoundError(f"Capsules JSONL file not found: {jsonl_path}")

    capsules: List[AtomicCapsuleSpec] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON in '{jsonl_path}' at line {line_no}: {exc}"
                ) from exc
            capsules.append(AtomicCapsuleSpec.from_dict(rec))

    stem = os.path.splitext(os.path.basename(jsonl_path))[0]
    default_id = os.path.basename(os.path.abspath(raw_path)) if os.path.isdir(raw_path) else stem
    pack_id = str(manifest.get("pack_id") or default_id or "capsule_pack")
    world_id = str(manifest.get("world_id") or pack_id)

    return ConceptCapsulePack(
        pack_id=pack_id,
        world_id=world_id,
        capsules=capsules,
        format_id=str(manifest.get("format") or CONCEPT_CAPSULE_PACK_FORMAT_ID),
        domain_kind=str(manifest.get("domain_kind") or "original"),
        default_stage=manifest.get("default_stage"),
        personas=list(manifest.get("personas") or ()),
        stage_labels=dict(manifest.get("stage_labels") or {}),
        overview_children=dict(manifest.get("overview_children") or {}),
        metadata=dict(manifest.get("metadata") or {}),
    )


def _with_capsule_id(spec: AtomicCapsuleSpec, new_id: str) -> AtomicCapsuleSpec:
    payload = spec.to_dict()
    payload["capsule_id"] = new_id
    return AtomicCapsuleSpec.from_dict(payload)


def merge_capsule_packs(
    packs: Sequence[ConceptCapsulePack],
    *,
    pack_id: str = "merged_capsule_pack",
    world_id: Optional[str] = None,
    domain_kind: Optional[str] = None,
    on_id_conflict: str = "namespace",
) -> ConceptCapsulePack:
    """
    Losslessly merge `world_base`, `character_private`, and `community_addon` packs.

    - Intra-pack conflicting duplicate `capsule_id` always raises `ValueError` (identical
      specs deduplicate).
    - Cross-pack `community_addon` entries are ALWAYS preserved alongside `world_base` /
      `character_private` for runtime `0.50` absorption.
    - `on_id_conflict`:
      - `"error"`: raise `ValueError` on conflicting `capsule_id` across packs.
      - `"precedence"`: higher `SOURCE_PACK_PRECEDENCE` keeps bare ID (non-community loser
        is superseded; `community_addon` loser is preserved under a namespaced ID).
      - `"namespace"` (default): identical specs deduplicate; conflicting specs preserve
        both, keeping bare ID for higher precedence and namespacing the lower-precedence
        entry as `{capsule_id}__{source_pack}`.
    """
    if not packs:
        raise ValueError("merge_capsule_packs requires at least one ConceptCapsulePack.")
    mode = str(on_id_conflict or "namespace").strip().lower()
    if mode not in ("error", "precedence", "namespace"):
        raise ValueError(
            f"Unsupported on_id_conflict='{on_id_conflict}'. Expected 'error', 'precedence', or 'namespace'."
        )

    # First pass: intra-pack dedup & conflict check
    deduped_packs: List[Tuple[int, ConceptCapsulePack, List[AtomicCapsuleSpec]]] = []
    for p_idx, p in enumerate(packs):
        if not isinstance(p, ConceptCapsulePack):
            raise TypeError(f"Expected ConceptCapsulePack, got {type(p).__name__}.")
        by_id_local: Dict[str, Tuple[AtomicCapsuleSpec, Dict[str, Any]]] = {}
        local_list: List[AtomicCapsuleSpec] = []
        for cap in p.capsules:
            cap_dict = cap.to_dict()
            if cap.capsule_id in by_id_local:
                _, prev_dict = by_id_local[cap.capsule_id]
                if prev_dict == cap_dict:
                    continue
                raise ValueError(
                    f"Conflicting duplicate capsule_id '{cap.capsule_id}' within pack '{p.pack_id}'."
                )
            by_id_local[cap.capsule_id] = (cap, cap_dict)
            local_list.append(cap)
        deduped_packs.append((p_idx, p, local_list))

    # Cross-pack resolution indexed by bare capsule_id
    entries_by_bare: Dict[str, List[Tuple[int, AtomicCapsuleSpec, Dict[str, Any]]]] = {}
    ordered_bare_keys: List[str] = []
    for p_idx, _, local_list in deduped_packs:
        for cap in local_list:
            cap_dict = cap.to_dict()
            if cap.capsule_id not in entries_by_bare:
                entries_by_bare[cap.capsule_id] = [(p_idx, cap, cap_dict)]
                ordered_bare_keys.append(cap.capsule_id)
            else:
                group = entries_by_bare[cap.capsule_id]
                if any(prev_dict == cap_dict for _, _, prev_dict in group):
                    continue
                group.append((p_idx, cap, cap_dict))

    resolved_specs: List[AtomicCapsuleSpec] = []
    resolved_pack_origin: List[int] = []
    used_ids: Set[str] = set()
    id_remap_by_pack: Dict[Tuple[int, str], str] = {}

    def _allocate_unique_id(base_candidate: str) -> str:
        if base_candidate not in used_ids:
            used_ids.add(base_candidate)
            return base_candidate
        idx = 2
        while f"{base_candidate}_{idx}" in used_ids:
            idx += 1
        final_id = f"{base_candidate}_{idx}"
        used_ids.add(final_id)
        return final_id

    for bare_id in ordered_bare_keys:
        group = entries_by_bare[bare_id]
        if len(group) == 1:
            used_ids.add(bare_id)

    for bare_id in ordered_bare_keys:
        group = entries_by_bare[bare_id]
        if len(group) == 1:
            p_idx, spec, _ = group[0]
            resolved_specs.append(spec)
            resolved_pack_origin.append(p_idx)
            id_remap_by_pack[(p_idx, spec.capsule_id)] = spec.capsule_id
            continue

        if mode == "error":
            packs_involved = [packs[p_idx].pack_id for p_idx, _, _ in group]
            raise ValueError(
                f"Conflicting capsule_id '{bare_id}' across packs {packs_involved}."
            )

        if mode == "precedence":
            winner_idx = max(
                range(len(group)),
                key=lambda i: (SOURCE_PACK_PRECEDENCE[group[i][1].source_pack], group[i][0]),
            )
            w_p_idx, w_spec, _ = group[winner_idx]
            used_ids.add(bare_id)
            resolved_specs.append(w_spec)
            resolved_pack_origin.append(w_p_idx)
            id_remap_by_pack[(w_p_idx, w_spec.capsule_id)] = bare_id
            for idx_in_g, (p_idx, spec, _) in enumerate(group):
                if idx_in_g == winner_idx:
                    continue
                if spec.source_pack == "community_addon":
                    new_id = _allocate_unique_id(f"{bare_id}__{spec.source_pack}")
                    resolved_specs.append(_with_capsule_id(spec, new_id))
                    resolved_pack_origin.append(p_idx)
                    id_remap_by_pack[(p_idx, spec.capsule_id)] = new_id
            continue

        winner_idx = max(
            range(len(group)),
            key=lambda i: (SOURCE_PACK_PRECEDENCE[group[i][1].source_pack], -group[i][0]),
        )
        w_p_idx, w_spec, _ = group[winner_idx]
        used_ids.add(bare_id)
        resolved_specs.append(w_spec)
        resolved_pack_origin.append(w_p_idx)
        id_remap_by_pack[(w_p_idx, w_spec.capsule_id)] = bare_id

        for idx_in_g, (p_idx, spec, _) in enumerate(group):
            if idx_in_g == winner_idx:
                continue
            new_id = _allocate_unique_id(f"{bare_id}__{spec.source_pack}")
            resolved_specs.append(_with_capsule_id(spec, new_id))
            resolved_pack_origin.append(p_idx)
            id_remap_by_pack[(p_idx, spec.capsule_id)] = new_id

    obj_idx_by_cid: Dict[str, int] = {}
    for s_idx, spec in enumerate(resolved_specs):
        if spec.perspective == "objective":
            obj_idx_by_cid[spec.capsule_id] = s_idx
            if spec.capsule_id.endswith("__world_base"):
                bare = spec.capsule_id[: -len("__world_base")]
                obj_idx_by_cid.setdefault(bare, s_idx)

    merged_target_topic_links: Dict[str, str] = {}
    for p_idx, p, _ in deduped_packs:
        raw_links = p.metadata.get("target_topic_links")
        if not isinstance(raw_links, Mapping):
            continue
        pack_subj_ptks = {
            resolved_specs[i].perspective_topic_key
            for i in range(len(resolved_specs))
            if resolved_pack_origin[i] == p_idx
            and resolved_specs[i].perspective.startswith("subjective:")
            and resolved_specs[i].perspective_topic_key
        }
        for raw_target_cid, raw_ptk in raw_links.items():
            target_cid = str(raw_target_cid or "").strip()
            ptk = str(raw_ptk or "").strip()
            if not target_cid or not ptk or ptk not in pack_subj_ptks:
                continue
            obj_idx = obj_idx_by_cid.get(target_cid)
            if obj_idx is None:
                continue
            obj_spec = resolved_specs[obj_idx]
            if obj_spec.perspective_topic_key is None:
                obj_payload = obj_spec.to_dict()
                obj_payload["perspective_topic_key"] = ptk
                resolved_specs[obj_idx] = AtomicCapsuleSpec.from_dict(obj_payload)
                merged_target_topic_links[obj_spec.capsule_id] = ptk
            elif obj_spec.perspective_topic_key != ptk:
                canonical_ptk = obj_spec.perspective_topic_key
                merged_target_topic_links[obj_spec.capsule_id] = canonical_ptk
                for s_idx, s_spec in enumerate(resolved_specs):
                    if (
                        resolved_pack_origin[s_idx] == p_idx
                        and s_spec.perspective.startswith("subjective:")
                        and s_spec.perspective_topic_key == ptk
                    ):
                        s_payload = s_spec.to_dict()
                        s_payload["perspective_topic_key"] = canonical_ptk
                        resolved_specs[s_idx] = AtomicCapsuleSpec.from_dict(s_payload)
            else:
                merged_target_topic_links[obj_spec.capsule_id] = ptk

    merged_world_id = str(world_id or packs[0].world_id).strip()
    if domain_kind is not None:
        merged_domain = str(domain_kind).strip()
    else:
        merged_domain = (
            "known_ip"
            if any(p.domain_kind == "known_ip" for p in packs)
            else packs[0].domain_kind
        )

    merged_personas: List[str] = []
    seen_personas: Set[str] = set()
    merged_stage_labels: Dict[str, str] = {}
    merged_overview_children: Dict[str, List[str]] = {}
    merged_metadata: Dict[str, Any] = {}
    merged_default_stage: Optional[int] = None

    for p_idx, p, _ in deduped_packs:
        for pers in p.resolved_personas():
            if pers not in seen_personas:
                seen_personas.add(pers)
                merged_personas.append(pers)
        merged_stage_labels.update(p.stage_labels)
        if p.default_stage is not None:
            merged_default_stage = (
                p.default_stage
                if merged_default_stage is None
                else max(merged_default_stage, p.default_stage)
            )
        for ov_id, child_ids in p.overview_children.items():
            mapped_ov = id_remap_by_pack.get((p_idx, ov_id), ov_id)
            bucket = merged_overview_children.setdefault(mapped_ov, [])
            for cid in child_ids:
                mapped_cid = id_remap_by_pack.get((p_idx, cid), cid)
                if mapped_cid not in bucket:
                    bucket.append(mapped_cid)
        merged_metadata.update(p.metadata)

    if merged_target_topic_links:
        merged_metadata["target_topic_links"] = merged_target_topic_links
    if any(p.metadata.get("pack_role") == "persona_overlay" for _, p, _ in deduped_packs) and any(
        c.source_pack == "world_base" for c in resolved_specs
    ):
        merged_metadata.pop("persona_id", None)
        merged_metadata["pack_role"] = "merged"

    return ConceptCapsulePack(
        pack_id=pack_id,
        world_id=merged_world_id,
        capsules=resolved_specs,
        domain_kind=merged_domain,
        default_stage=merged_default_stage,
        personas=merged_personas,
        stage_labels=merged_stage_labels,
        overview_children=merged_overview_children,
        metadata=merged_metadata,
    )


__all__ = [
    "AtomicCapsuleSpec",
    "CAPSULE_TOKEN_HARD_CAP",
    "CAPSULE_TOKEN_MIN_FLOOR",
    "CAPSULE_TOKEN_SOFT_CAP",
    "CONCEPT_CAPSULE_PACK_FORMAT_ID",
    "ConceptCapsulePack",
    "FORBIDDEN_FOURTH_WALL_SPOILER_PHRASES",
    "FORBIDDEN_MANUAL_TRIGGER_FIELDS",
    "FORBIDDEN_STAGE_META_PATTERNS",
    "GENERIC_FRAGMENT_TITLES",
    "HINDSIGHT_REVERSE_PATCH_PATTERNS",
    "LEGAL_GRANULARITIES",
    "LEGAL_SOURCE_PACKS",
    "SOURCE_PACK_PRECEDENCE",
    "SUBJECTIVE_PINK_ELEPHANT_PATTERNS",
    "estimate_capsule_tokens",
    "load_capsule_pack",
    "merge_capsule_packs",
    "save_capsule_pack",
]
