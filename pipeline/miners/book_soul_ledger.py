"""
Canonical Unified Book-Soul Ledger & Dual-Slot Projection Protocol
(`pipeline/miners/book_soul_ledger.py`).

Implements the "Read Book Once, Fill Both Slots" (`读一遍书填满两个槽`) SSOT data
protocol uniting Slot 2 (`Cognition` Branch-A Zero-Synthetic quotes) and Slot 3
(`Attitude` Route 1 Dual-Pole Scene-Reply pairs) under a single verbatim-anchored
`BookSoulLedger`:

  - Pure Python standard library + lightweight internal imports (`slot2_quotes`,
    `attitude.schema`, `capsules.stage_splitter`) — ZERO heavy ML dependencies,
    ZERO circular imports.
  - Lossless JSONL + manifest persistence (`book_soul_ledger.jsonl` +
    `ledger_manifest.json`) with bidirectional conversion (`from_slot2_quotes`,
    `from_slot2_quotes_jsonl`, `from_attitude_pack`).
  - Zero-synthetic Slot 2 projection (`project_slot2_quotes(profile=...)`) supporting
    `"all"` (all 5 Slot 2 forms, default matching `invoker #046` router fix SOTA) and
    `"high_density"` (excluding `decisive_action` while retaining `neutral_daily`),
    NEVER leaking `scene`, `base_reply`, or `persona_reply`.
  - Complete Slot 3 projection (`project_slot3_attitude_pack(...)`) preserving all 4
    tension forms (including `decisive_action`) + `neutral_daily`, keeping proper nouns
    intact, strictly isolating `negative` foils from `positive_and_neutral_pairs()`,
    and exporting `invoker_inputs/` (including optional `blind_base_replies.json`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from pipeline.miners.attitude.schema import (
    LEGAL_EVIDENCE_FORMS as ATTITUDE_LEGAL_EVIDENCE_FORMS,
    LEGAL_POLARITIES as ATTITUDE_LEGAL_POLARITIES,
    LEGAL_SOURCE_TYPES,
    AttitudeSceneReplyPack,
    SceneReplyPair,
    _normalize_stage_range,
    save_attitude_pack,
)
from pipeline.miners.capsules.stage_splitter import split_book_into_stages
from pipeline.miners.slot2_quotes import (
    LEGAL_EVIDENCE_FORMS as SLOT2_LEGAL_EVIDENCE_FORMS,
    BookTextIndex,
    Slot2AuthenticQuote,
    audit_dedup_and_span_overlap,
    audit_eval_leakage,
    compact_alnum_cjk,
    count_cjk,
    export_slot2_quotes_corpus,
    load_slot2_quotes_jsonl,
    summarize_slot2_quotes,
)

BOOK_SOUL_LEDGER_FORMAT_ID: str = "canonical_book_soul_ledger_v1"

LEGAL_SLOT2_PROJECTION_PROFILES: Tuple[str, ...] = ("all", "high_density")

HIGH_DENSITY_SLOT2_FORMS: Tuple[str, ...] = (
    "dialogue",
    "narrator_commentary",
    "inner_thought",
    "neutral_daily",
)

_HEADING_SKIP_RE = re.compile(
    r"^(?:"
    r"第\s*[一二三四五六七八九十百千零〇两0-9]+\s*[章卷部阶段]"
    r"|Chapter\s+(?:[0-9]+|[IVXLCDM]+)"
    r"|(?:Volume|Book|Stage)\s+(?:[0-9]+|[IVXLCDM]+)"
    r"|={2,}\s*STAGE\s+(?:[0-9]+|[IVXLCDM]+).*?={2,}"
    r")(?:\s*[:：\-—.\s].*)?$",
    flags=re.IGNORECASE,
)


def _normalize_optional_int_pair(
    raw: Any,
    *,
    field_name: str,
    entry_id: str,
    min_start: int,
    require_strict_end: bool,
) -> Optional[Tuple[int, int]]:
    if raw is None:
        return None
    if not isinstance(raw, (tuple, list)) or len(raw) != 2:
        raise ValueError(
            f"BookSoulLedgerEntry('{entry_id}').{field_name} must be a 2-tuple of ints or None, got {raw!r}."
        )
    a, b = raw[0], raw[1]
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, int) or not isinstance(b, int):
        raise ValueError(
            f"BookSoulLedgerEntry('{entry_id}').{field_name} elements must be ints, got {raw!r}."
        )
    if (a, b) == (0, 0):
        return None
    if a < min_start:
        raise ValueError(
            f"BookSoulLedgerEntry('{entry_id}').{field_name}[0] must be >= {min_start}, got {a}."
        )
    if require_strict_end:
        if b <= a:
            raise ValueError(
                f"BookSoulLedgerEntry('{entry_id}').{field_name}[1] ({b}) must be > {field_name}[0] ({a})."
            )
    else:
        if b < a:
            raise ValueError(
                f"BookSoulLedgerEntry('{entry_id}').{field_name}[1] ({b}) must be >= {field_name}[0] ({a})."
            )
    return (a, b)


def _infer_language_from_text(text: str, default: str = "zh") -> str:
    sample = str(text or "")[:16000]
    cjk_n = count_cjk(sample)
    alpha_n = sum(1 for ch in sample if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
    if cjk_n == 0 and alpha_n == 0:
        return default
    if cjk_n > 0 and (cjk_n >= alpha_n or cjk_n >= 0.15 * (cjk_n + alpha_n)):
        return "zh"
    return "en"


@dataclass
class BookSoulLedgerEntry:
    """
    Single verbatim-anchored entry in `BookSoulLedger` serving both Slot 2 (`Cognition`)
    and Slot 3 (`Attitude`) projections without ever mixing Slot 3 synthetic fields into
    Slot 2 outputs.
    """

    entry_id: str
    raw_quote: str
    polarity: str
    evidence_form: str
    voice_source: str = ""
    quote_verified: bool = True
    grounding_score: float = 1.0
    value_axis: str = ""
    chapter: str = ""
    line_range: Optional[Tuple[int, int]] = None
    char_span: Optional[Tuple[int, int]] = None
    stage_index: Optional[int] = None
    stage_range: Optional[Tuple[int, Optional[int]]] = None
    trigger_context: str = ""
    spectrum_domain: str = ""
    topic_tags: List[str] = field(default_factory=list)
    source_book: str = ""
    language: str = "zh"
    origin: str = "curated_v2"
    baseline_pair_id: Optional[str] = None
    persona_reply: str = ""
    scene: str = ""
    base_reply: Optional[str] = None
    source_type: str = "route1_book_reverse"
    stance_polarity: str = ""
    question_bank_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.entry_id = str(self.entry_id or "").strip()
        if not self.entry_id:
            raise ValueError("BookSoulLedgerEntry.entry_id must be a non-empty string.")

        self.source_type = str(self.source_type or "route1_book_reverse").strip()
        if self.source_type not in LEGAL_SOURCE_TYPES:
            raise ValueError(
                f"BookSoulLedgerEntry('{self.entry_id}').source_type='{self.source_type}' "
                f"must be one of {LEGAL_SOURCE_TYPES}."
            )

        self.quote_verified = bool(self.quote_verified)
        self.raw_quote = str(self.raw_quote or "").strip()
        if (self.quote_verified or self.source_type == "route1_book_reverse") and not self.raw_quote:
            raise ValueError(
                f"BookSoulLedgerEntry('{self.entry_id}').raw_quote must be non-empty."
            )

        self.polarity = str(self.polarity or "").strip()
        if self.polarity not in ATTITUDE_LEGAL_POLARITIES:
            raise ValueError(
                f"BookSoulLedgerEntry('{self.entry_id}').polarity='{self.polarity}' "
                f"must be one of {ATTITUDE_LEGAL_POLARITIES}."
            )

        self.evidence_form = str(self.evidence_form or "").strip()
        if self.evidence_form not in ATTITUDE_LEGAL_EVIDENCE_FORMS:
            raise ValueError(
                f"BookSoulLedgerEntry('{self.entry_id}').evidence_form='{self.evidence_form}' "
                f"must be one of {ATTITUDE_LEGAL_EVIDENCE_FORMS}."
            )

        self.voice_source = str(self.voice_source or "").strip()
        if isinstance(self.grounding_score, bool):
            raise ValueError(
                f"BookSoulLedgerEntry('{self.entry_id}').grounding_score must be float, not bool."
            )
        self.grounding_score = float(self.grounding_score)
        if not (0.0 <= self.grounding_score <= 1.0):
            raise ValueError(
                f"BookSoulLedgerEntry('{self.entry_id}').grounding_score must be in [0.0, 1.0], "
                f"got {self.grounding_score}."
            )

        self.value_axis = str(self.value_axis or "").strip()
        self.chapter = str(self.chapter or "").strip()
        self.line_range = _normalize_optional_int_pair(
            self.line_range,
            field_name="line_range",
            entry_id=self.entry_id,
            min_start=1,
            require_strict_end=False,
        )
        self.char_span = _normalize_optional_int_pair(
            self.char_span,
            field_name="char_span",
            entry_id=self.entry_id,
            min_start=0,
            require_strict_end=True,
        )

        if self.stage_index is not None:
            if isinstance(self.stage_index, bool):
                raise ValueError(
                    f"BookSoulLedgerEntry('{self.entry_id}').stage_index must be int or None."
                )
            self.stage_index = int(self.stage_index)
            if self.stage_index < 0:
                raise ValueError(
                    f"BookSoulLedgerEntry('{self.entry_id}').stage_index must be >= 0, got {self.stage_index}."
                )
        self.stage_range = _normalize_stage_range(self.stage_range, self.entry_id)

        self.trigger_context = str(self.trigger_context or "").strip()
        self.spectrum_domain = str(self.spectrum_domain or "").strip()

        if self.topic_tags is None:
            normalized_tags: List[str] = []
        elif isinstance(self.topic_tags, str):
            raise TypeError(
                f"BookSoulLedgerEntry('{self.entry_id}').topic_tags must be a sequence of strings, not str."
            )
        else:
            seen_tags: Set[str] = set()
            normalized_tags = []
            for tag in self.topic_tags:
                t = str(tag or "").strip()
                if not t:
                    raise ValueError(
                        f"BookSoulLedgerEntry('{self.entry_id}').topic_tags contains empty tag."
                    )
                if t not in seen_tags:
                    seen_tags.add(t)
                    normalized_tags.append(t)
        self.topic_tags = normalized_tags

        self.source_book = str(self.source_book or "").strip()
        self.language = str(self.language or "zh").strip().lower() or "zh"
        self.origin = str(self.origin or "curated_v2").strip() or "curated_v2"
        if self.baseline_pair_id is not None:
            bp = str(self.baseline_pair_id).strip()
            self.baseline_pair_id = bp if bp else None

        self.persona_reply = str(self.persona_reply or "").strip()
        self.scene = str(self.scene or "").strip()
        if self.base_reply is not None:
            br = str(self.base_reply).strip()
            self.base_reply = br if br else None
        self.stance_polarity = str(self.stance_polarity or "").strip()
        self.question_bank_id = str(self.question_bank_id or "").strip()
        self.metadata = dict(self.metadata or {})

    @property
    def chapter_or_span(self) -> str:
        if self.chapter:
            return self.chapter
        if self.line_range is not None:
            if self.line_range[0] == self.line_range[1]:
                return f"L{self.line_range[0]}"
            return f"L{self.line_range[0]}-{self.line_range[1]}"
        if self.char_span is not None:
            return f"chars:{self.char_span[0]}..{self.char_span[1]}"
        return ""

    @property
    def has_slot3_enrichment(self) -> bool:
        return bool(self.scene.strip() and self.persona_reply.strip())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "raw_quote": self.raw_quote,
            "polarity": self.polarity,
            "evidence_form": self.evidence_form,
            "voice_source": self.voice_source,
            "quote_verified": bool(self.quote_verified),
            "grounding_score": float(self.grounding_score),
            "value_axis": self.value_axis,
            "chapter": self.chapter,
            "line_range": (
                [int(self.line_range[0]), int(self.line_range[1])]
                if self.line_range is not None
                else None
            ),
            "char_span": (
                [int(self.char_span[0]), int(self.char_span[1])]
                if self.char_span is not None
                else None
            ),
            "stage_index": int(self.stage_index) if self.stage_index is not None else None,
            "stage_range": (
                [
                    int(self.stage_range[0]),
                    int(self.stage_range[1]) if self.stage_range[1] is not None else None,
                ]
                if self.stage_range is not None
                else None
            ),
            "trigger_context": self.trigger_context,
            "spectrum_domain": self.spectrum_domain,
            "topic_tags": list(self.topic_tags),
            "source_book": self.source_book,
            "language": self.language,
            "origin": self.origin,
            "baseline_pair_id": self.baseline_pair_id,
            "persona_reply": self.persona_reply,
            "scene": self.scene,
            "base_reply": self.base_reply,
            "source_type": self.source_type,
            "stance_polarity": self.stance_polarity,
            "question_bank_id": self.question_bank_id,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BookSoulLedgerEntry":
        if not isinstance(payload, Mapping):
            raise TypeError(
                f"Expected mapping for BookSoulLedgerEntry.from_dict, got {type(payload).__name__}."
            )
        eid = payload.get("entry_id")
        if not eid:
            eid = payload.get("pair_id", "")
        raw_lr = payload.get("line_range")
        raw_cs = payload.get("char_span")
        raw_sr = payload.get("stage_range")
        return cls(
            entry_id=str(eid or ""),
            raw_quote=str(payload.get("raw_quote") or ""),
            polarity=str(payload.get("polarity") or ""),
            evidence_form=str(payload.get("evidence_form") or ""),
            voice_source=str(payload.get("voice_source") or ""),
            quote_verified=bool(payload.get("quote_verified", True)),
            grounding_score=float(payload.get("grounding_score", 1.0)),
            value_axis=str(payload.get("value_axis") or ""),
            chapter=str(payload.get("chapter") or ""),
            line_range=tuple(raw_lr) if isinstance(raw_lr, (list, tuple)) else raw_lr,
            char_span=tuple(raw_cs) if isinstance(raw_cs, (list, tuple)) else raw_cs,
            stage_index=payload.get("stage_index"),
            stage_range=tuple(raw_sr) if isinstance(raw_sr, (list, tuple)) else raw_sr,
            trigger_context=str(payload.get("trigger_context") or ""),
            spectrum_domain=str(payload.get("spectrum_domain") or ""),
            topic_tags=list(payload.get("topic_tags") or []),
            source_book=str(payload.get("source_book") or ""),
            language=str(payload.get("language") or "zh"),
            origin=str(payload.get("origin") or "curated_v2"),
            baseline_pair_id=payload.get("baseline_pair_id"),
            persona_reply=str(payload.get("persona_reply") or ""),
            scene=str(payload.get("scene") or ""),
            base_reply=payload.get("base_reply"),
            source_type=str(payload.get("source_type") or "route1_book_reverse"),
            stance_polarity=str(payload.get("stance_polarity") or ""),
            question_bank_id=str(payload.get("question_bank_id") or ""),
            metadata=dict(payload.get("metadata") or {}),
        )

    def to_slot2_quote(self) -> Slot2AuthenticQuote:
        """
        Project strictly zero-synthetic Slot 2 `Slot2AuthenticQuote`.
        NEVER includes `scene`, `base_reply`, or `persona_reply`.
        """
        if not self.raw_quote:
            raise ValueError(
                f"Cannot project BookSoulLedgerEntry('{self.entry_id}') with empty raw_quote to Slot2AuthenticQuote."
            )
        if self.evidence_form not in SLOT2_LEGAL_EVIDENCE_FORMS:
            raise ValueError(
                f"BookSoulLedgerEntry('{self.entry_id}').evidence_form='{self.evidence_form}' "
                f"is not in Slot 2 legal forms {SLOT2_LEGAL_EVIDENCE_FORMS}."
            )
        has_exact_spans = self.line_range is not None and self.char_span is not None
        eff_verified = bool(self.quote_verified and has_exact_spans)
        eff_line_range = self.line_range if eff_verified and self.line_range is not None else (0, 0)
        eff_char_span = self.char_span if eff_verified and self.char_span is not None else (0, 0)
        eff_voice = self.voice_source or "narrator"
        eff_axis = self.value_axis or self.spectrum_domain or self.polarity or "general_stance"

        return Slot2AuthenticQuote(
            pair_id=self.entry_id,
            raw_quote=self.raw_quote,
            polarity=self.polarity,
            evidence_form=self.evidence_form,
            voice_source=eff_voice,
            value_axis=eff_axis,
            chapter=self.chapter,
            topic_tags=list(self.topic_tags),
            source_book=self.source_book,
            line_range=eff_line_range,
            char_span=eff_char_span,
            quote_verified=eff_verified,
            grounding_score=float(self.grounding_score),
            origin=self.origin,
            baseline_pair_id=self.baseline_pair_id,
        )

    def to_scene_reply_pair(self) -> SceneReplyPair:
        """Project to Slot 3 `SceneReplyPair` (requires populated `scene` and `persona_reply`)."""
        return SceneReplyPair(
            pair_id=self.entry_id,
            scene=self.scene,
            persona_reply=self.persona_reply,
            source_type=self.source_type,
            polarity=self.polarity,
            evidence_form=self.evidence_form,
            raw_quote=self.raw_quote,
            quote_verified=bool(self.quote_verified),
            voice_source=self.voice_source,
            base_reply=self.base_reply,
            stage_index=self.stage_index,
            stage_range=self.stage_range,
            language=self.language,
            spectrum_domain=self.spectrum_domain,
            value_axis=self.value_axis,
            stance_polarity=self.stance_polarity,
            question_bank_id=self.question_bank_id,
            metadata=dict(self.metadata),
        )


def extract_trigger_context(
    book_index: BookTextIndex,
    line_range: Optional[Tuple[int, int]],
    *,
    lookback_lines: int = 4,
    max_chars: int = 280,
    char_span: Optional[Tuple[int, int]] = None,
) -> str:
    """
    Deterministically extract preceding same-chapter context lines right before `line_range[0]`
    (skipping chapter headings and blank lines) so LLM reverse-scene extraction has authentic
    local dialogue/conflict context without touching `raw_quote`.
    """
    if book_index is None or line_range is None:
        return ""
    line_start = int(line_range[0])
    if line_start < 1 or line_start > book_index.num_lines:
        return ""

    target_chapter = book_index.chapter_for_line(line_start)
    lines = book_index.raw_text.split("\n")
    max_lookback = max(0, int(lookback_lines))
    cap = max(1, int(max_chars))

    collected_rev: List[str] = []
    ln = line_start - 1
    while ln >= 1 and len(collected_rev) < max_lookback:
        if target_chapter and book_index.chapter_for_line(ln) != target_chapter:
            break
        stripped = lines[ln - 1].strip()
        if stripped and not _HEADING_SKIP_RE.match(stripped):
            collected_rev.append(stripped)
        ln -= 1

    parts = list(reversed(collected_rev))

    if char_span is not None and len(char_span) == 2:
        cs_start = int(char_span[0])
        if 0 < cs_start <= len(book_index.raw_text):
            line_char_start = book_index._line_starts[line_start - 1]
            if cs_start > line_char_start:
                same_line_prefix = book_index.raw_text[line_char_start:cs_start].strip()
                if same_line_prefix and not _HEADING_SKIP_RE.match(same_line_prefix):
                    parts.append(same_line_prefix)

    if not parts:
        return ""

    combined = "\n".join(parts).strip()
    if len(combined) <= cap:
        return combined

    trimmed = combined[-cap:].lstrip()
    # Avoid starting mid-word on ASCII text if trimmed mid-stream
    if trimmed and len(combined) > cap:
        boundary_nl = trimmed.find("\n")
        if 0 < boundary_nl <= cap // 2:
            candidate = trimmed[boundary_nl + 1 :].strip()
            if len(candidate) >= cap // 3:
                return candidate
    return trimmed


def _build_line_to_stage_map(
    book_index: BookTextIndex,
    stages_items: Sequence[Mapping[str, Any]],
) -> Tuple[List[Optional[int]], List[Tuple[int, str]]]:
    """
    Deterministically map 0-indexed book lines in `book_index.raw_text` to `stage_index`
    using monotonic line alignment against `split_book_into_stages(...)` outputs.
    """
    if not stages_items:
        return [], []

    book_lines = book_index.raw_text.split("\n")
    stripped_book = [ln.strip() for ln in book_lines]
    n_lines = len(book_lines)
    line_to_stage: List[Optional[int]] = [None] * n_lines

    if len(stages_items) == 1:
        only_stage = int(stages_items[0]["stage"])
        return [only_stage] * n_lines, [(only_stage, str(stages_items[0].get("text") or ""))]

    cursor = 0
    matched_spans: List[Tuple[int, int, int]] = []
    compact_stage_texts: List[Tuple[int, str]] = []

    for st in stages_items:
        s_num = int(st["stage"])
        st_txt = str(st.get("text") or "")
        compact_stage_texts.append((s_num, compact_alnum_cjk(st_txt)))
        st_lines = [ln.strip() for ln in st_txt.splitlines() if ln.strip()]
        first_match: Optional[int] = None
        last_match: Optional[int] = None
        local_cursor = cursor
        for sl in st_lines:
            for j in range(local_cursor, n_lines):
                if stripped_book[j] == sl:
                    if first_match is None:
                        first_match = j
                    last_match = j
                    local_cursor = j + 1
                    break
        if first_match is not None and last_match is not None:
            matched_spans.append((first_match, last_match, s_num))
            cursor = last_match + 1
            for k in range(first_match, last_match + 1):
                line_to_stage[k] = s_num

    # Fill leading/inter-stage heading/blank lines monotonically
    if matched_spans:
        first_idx, _, first_s = matched_spans[0]
        for k in range(0, first_idx):
            line_to_stage[k] = first_s
        last_seen = first_s
        for k in range(first_idx, n_lines):
            if line_to_stage[k] is not None:
                last_seen = line_to_stage[k]  # type: ignore[assignment]
            else:
                line_to_stage[k] = last_seen

    return line_to_stage, compact_stage_texts


def _resolve_stage_for_quote(
    raw_quote: str,
    line_range: Optional[Tuple[int, int]],
    line_to_stage: Sequence[Optional[int]],
    compact_stage_texts: Sequence[Tuple[int, str]],
) -> Optional[int]:
    if line_range is not None and line_to_stage:
        idx = int(line_range[0]) - 1
        if 0 <= idx < len(line_to_stage) and line_to_stage[idx] is not None:
            return int(line_to_stage[idx])  # type: ignore[arg-type]

    q_comp = compact_alnum_cjk(raw_quote)
    if q_comp and compact_stage_texts:
        for s_num, st_comp in compact_stage_texts:
            if q_comp in st_comp:
                return int(s_num)
    return None


@dataclass
class BookSoulLedger:
    """
    Canonical Unified Book-Soul Ledger (`canonical_book_soul_ledger_v1`) supporting
    zero-synthetic Slot 2 (`Cognition`) projection and full Route-1 Slot 3 (`Attitude`)
    projection from one shared verbatim-anchored corpus.
    """

    ledger_id: str
    book_title: str = ""
    source_book: str = ""
    language: str = "zh"
    entries: List[BookSoulLedgerEntry] = field(default_factory=list)
    d_off_bank_ref: str = "builtin:d_off_objective_bank_v1"
    format_id: str = BOOK_SOUL_LEDGER_FORMAT_ID
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.ledger_id = str(self.ledger_id or "").strip()
        if not self.ledger_id:
            raise ValueError("BookSoulLedger.ledger_id must be a non-empty string.")
        self.book_title = str(self.book_title or "").strip()
        self.source_book = str(self.source_book or "").strip()
        self.language = str(self.language or "zh").strip().lower() or "zh"
        self.d_off_bank_ref = str(self.d_off_bank_ref or "builtin:d_off_objective_bank_v1").strip()
        self.format_id = str(self.format_id or BOOK_SOUL_LEDGER_FORMAT_ID).strip()
        if self.format_id != BOOK_SOUL_LEDGER_FORMAT_ID:
            raise ValueError(
                f"Unsupported BookSoulLedger format_id '{self.format_id}'. "
                f"Expected '{BOOK_SOUL_LEDGER_FORMAT_ID}'."
            )

        normalized_entries: List[BookSoulLedgerEntry] = []
        for item in self.entries or ():
            if isinstance(item, BookSoulLedgerEntry):
                normalized_entries.append(item)
            elif isinstance(item, Mapping):
                normalized_entries.append(BookSoulLedgerEntry.from_dict(item))
            else:
                raise TypeError(
                    f"BookSoulLedger.entries items must be BookSoulLedgerEntry, got {type(item).__name__}."
                )
        self.entries = normalized_entries
        self.metadata = dict(self.metadata or {})

    def polarity_counts(self) -> Dict[str, int]:
        return {
            pol: sum(1 for e in self.entries if e.polarity == pol)
            for pol in ATTITUDE_LEGAL_POLARITIES
        }

    def evidence_form_counts(self) -> Dict[str, int]:
        return {
            ef: sum(1 for e in self.entries if e.evidence_form == ef)
            for ef in ATTITUDE_LEGAL_EVIDENCE_FORMS
        }

    def slot3_ready_count(self) -> int:
        return sum(1 for e in self.entries if e.has_slot3_enrichment)

    def base_reply_count(self) -> int:
        return sum(1 for e in self.entries if e.base_reply is not None and bool(e.base_reply.strip()))

    @classmethod
    def from_slot2_quotes(
        cls,
        quotes: Sequence[Slot2AuthenticQuote],
        *,
        book_text: Optional[str] = None,
        book_index: Optional[BookTextIndex] = None,
        ledger_id: str = "book_soul_ledger",
        book_title: str = "",
        language: str = "zh",
        stages: Optional[Union[str, Sequence[Any]]] = None,
        lookback_lines: int = 4,
    ) -> "BookSoulLedger":
        """
        Construct a `BookSoulLedger` from `#032` `Slot2AuthenticQuote` records, deterministically
        assigning `stage_index`/`stage_range` (via `split_book_into_stages`) and `trigger_context`
        from the raw book when `book_text` or `book_index` is supplied.
        """
        quote_list = list(quotes or ())
        inferred_source = ""
        for q in quote_list:
            if q.source_book:
                inferred_source = q.source_book
                break

        eff_index = book_index
        if eff_index is None and book_text is not None and str(book_text).strip():
            eff_index = BookTextIndex(str(book_text), source_book=inferred_source)

        eff_book_text = (
            str(book_text)
            if book_text is not None and str(book_text).strip()
            else (eff_index.raw_text if eff_index is not None else "")
        )
        if eff_index is not None and not inferred_source:
            inferred_source = eff_index.source_book

        eff_title = str(book_title or "").strip()
        if not eff_title and inferred_source:
            eff_title = os.path.splitext(os.path.basename(inferred_source))[0]

        lang_norm = str(language or "zh").strip().lower()
        if lang_norm == "auto":
            sample = eff_book_text or "\n".join(q.raw_quote for q in quote_list[:20])
            lang_norm = _infer_language_from_text(sample, default="zh")
        elif not lang_norm:
            lang_norm = "zh"

        stages_items: List[Dict[str, Any]] = []
        line_to_stage: List[Optional[int]] = []
        compact_stage_texts: List[Tuple[int, str]] = []
        if eff_book_text.strip() and eff_index is not None:
            stages_items = split_book_into_stages(eff_book_text, stages=stages)
            line_to_stage, compact_stage_texts = _build_line_to_stage_map(eff_index, stages_items)

        entries: List[BookSoulLedgerEntry] = []
        for q in quote_list:
            if not isinstance(q, Slot2AuthenticQuote):
                raise TypeError(
                    f"from_slot2_quotes expected Slot2AuthenticQuote, got {type(q).__name__}."
                )
            lr: Optional[Tuple[int, int]] = q.line_range if q.line_range != (0, 0) else None
            cs: Optional[Tuple[int, int]] = q.char_span if q.char_span != (0, 0) else None
            chap = q.chapter
            g_score = float(q.grounding_score)
            q_ver = bool(q.quote_verified)

            if eff_index is not None and (lr is None or cs is None):
                try:
                    loc = eff_index.locate_exact_quote(q.raw_quote)
                    lr = loc.line_range
                    cs = loc.char_span
                    if not chap:
                        chap = loc.chapter
                    g_score = float(loc.grounding_score)
                except ValueError:
                    pass

            trig = ""
            if eff_index is not None and lr is not None:
                trig = extract_trigger_context(
                    eff_index,
                    lr,
                    lookback_lines=lookback_lines,
                    char_span=cs,
                )

            st_idx = _resolve_stage_for_quote(
                q.raw_quote,
                lr,
                line_to_stage,
                compact_stage_texts,
            )
            st_range: Optional[Tuple[int, Optional[int]]] = (
                (st_idx, st_idx) if st_idx is not None else None
            )

            entries.append(
                BookSoulLedgerEntry(
                    entry_id=q.pair_id,
                    raw_quote=q.raw_quote,
                    polarity=q.polarity,
                    evidence_form=q.evidence_form,
                    voice_source=q.voice_source,
                    quote_verified=q_ver,
                    grounding_score=g_score,
                    value_axis=q.value_axis,
                    chapter=chap,
                    line_range=lr,
                    char_span=cs,
                    stage_index=st_idx,
                    stage_range=st_range,
                    trigger_context=trig,
                    spectrum_domain="neutral_daily" if q.polarity == "neutral_anchor" else "",
                    topic_tags=list(q.topic_tags),
                    source_book=q.source_book or inferred_source,
                    language=lang_norm,
                    origin=q.origin,
                    baseline_pair_id=q.baseline_pair_id,
                    source_type="route1_book_reverse",
                )
            )

        meta: Dict[str, Any] = {"source": "slot2_quotes"}
        if stages_items:
            meta["stage_aware"] = True
            meta["stage_count"] = len(stages_items)
            meta["stage_labels"] = {str(st["stage"]): str(st["label"]) for st in stages_items}

        return cls(
            ledger_id=str(ledger_id or "book_soul_ledger").strip() or "book_soul_ledger",
            book_title=eff_title,
            source_book=inferred_source,
            language=lang_norm,
            entries=entries,
            metadata=meta,
        )

    @classmethod
    def from_slot2_quotes_jsonl(
        cls,
        jsonl_path: str,
        *,
        book_text: Optional[str] = None,
        book_index: Optional[BookTextIndex] = None,
        ledger_id: Optional[str] = None,
        book_title: str = "",
        language: str = "zh",
        stages: Optional[Union[str, Sequence[Any]]] = None,
        lookback_lines: int = 4,
    ) -> "BookSoulLedger":
        quotes = load_slot2_quotes_jsonl(jsonl_path)
        stem = os.path.splitext(os.path.basename(jsonl_path))[0]
        resolved_id = str(ledger_id or f"{stem}_ledger").strip() or "book_soul_ledger"
        return cls.from_slot2_quotes(
            quotes,
            book_text=book_text,
            book_index=book_index,
            ledger_id=resolved_id,
            book_title=book_title,
            language=language,
            stages=stages,
            lookback_lines=lookback_lines,
        )

    @classmethod
    def from_attitude_pack(
        cls,
        pack: AttitudeSceneReplyPack,
        *,
        book_index: Optional[BookTextIndex] = None,
        ledger_id: Optional[str] = None,
    ) -> "BookSoulLedger":
        if not isinstance(pack, AttitudeSceneReplyPack):
            raise TypeError(f"Expected AttitudeSceneReplyPack, got {type(pack).__name__}.")

        inferred_source = book_index.source_book if book_index is not None else ""
        entries: List[BookSoulLedgerEntry] = []

        for pair in pack.pairs:
            lr: Optional[Tuple[int, int]] = None
            cs: Optional[Tuple[int, int]] = None
            chap = ""
            trig = ""
            g_score = 1.0 if pair.quote_verified else 0.0
            meta_score = pair.metadata.get("grounding_score") if isinstance(pair.metadata, Mapping) else None
            if isinstance(meta_score, (int, float)) and not isinstance(meta_score, bool):
                g_score = max(0.0, min(1.0, float(meta_score)))

            if book_index is not None and pair.raw_quote:
                try:
                    loc = book_index.locate_exact_quote(pair.raw_quote)
                    lr = loc.line_range
                    cs = loc.char_span
                    chap = loc.chapter
                    g_score = float(loc.grounding_score)
                    trig = extract_trigger_context(book_index, lr, char_span=cs)
                except ValueError:
                    pass

            entries.append(
                BookSoulLedgerEntry(
                    entry_id=pair.pair_id,
                    raw_quote=pair.raw_quote,
                    polarity=pair.polarity,
                    evidence_form=pair.evidence_form,
                    voice_source=pair.voice_source,
                    quote_verified=bool(pair.quote_verified),
                    grounding_score=g_score,
                    value_axis=pair.value_axis,
                    chapter=chap,
                    line_range=lr,
                    char_span=cs,
                    stage_index=pair.stage_index,
                    stage_range=pair.stage_range,
                    trigger_context=trig,
                    spectrum_domain=pair.spectrum_domain,
                    topic_tags=[],
                    source_book=inferred_source,
                    language=pair.language or pack.language,
                    origin="attitude_pack_r1",
                    baseline_pair_id=pair.pair_id,
                    persona_reply=pair.persona_reply,
                    scene=pair.scene,
                    base_reply=pair.base_reply,
                    source_type=pair.source_type,
                    stance_polarity=pair.stance_polarity,
                    question_bank_id=pair.question_bank_id,
                    metadata=dict(pair.metadata),
                )
            )

        resolved_id = str(ledger_id or f"{pack.pack_id}_ledger").strip() or "book_soul_ledger"
        return cls(
            ledger_id=resolved_id,
            book_title=pack.book_title,
            source_book=inferred_source,
            language=pack.language,
            entries=entries,
            d_off_bank_ref=pack.d_off_bank_ref,
            metadata=dict(pack.metadata),
        )

    def project_slot2_quotes(
        self,
        *,
        profile: str = "all",
        evidence_forms: Optional[Sequence[str]] = None,
        require_verified: bool = True,
    ) -> List[Slot2AuthenticQuote]:
        """
        Project strictly Zero-Synthetic Slot 2 `Slot2AuthenticQuote` records.
        NEVER outputs `scene`, `base_reply`, or `persona_reply`.

        Profiles:
          - `"all"` (default): includes all 5 Slot 2 legal evidence forms (matching
            `invoker #046` router fix SOTA on all 345 quotes).
          - `"high_density"`: keeps `HIGH_DENSITY_SLOT2_FORMS` (excluding `decisive_action`
            while retaining `neutral_daily` for `neutral_anchor` `V_lit`).
        """
        eff_profile = str(profile or "all").strip().lower()
        if eff_profile not in LEGAL_SLOT2_PROJECTION_PROFILES:
            raise ValueError(
                f"Unsupported Slot 2 projection profile '{profile}'. "
                f"Expected one of {LEGAL_SLOT2_PROJECTION_PROFILES}."
            )

        if evidence_forms is not None:
            allowed_forms: Set[str] = set()
            for ef in evidence_forms:
                ef_s = str(ef or "").strip()
                if ef_s not in SLOT2_LEGAL_EVIDENCE_FORMS:
                    raise ValueError(
                        f"Unsupported Slot 2 evidence_form '{ef_s}'. "
                        f"Expected one of {SLOT2_LEGAL_EVIDENCE_FORMS}."
                    )
                allowed_forms.add(ef_s)
        elif eff_profile == "high_density":
            allowed_forms = set(HIGH_DENSITY_SLOT2_FORMS)
        else:
            allowed_forms = set(SLOT2_LEGAL_EVIDENCE_FORMS)

        projected: List[Slot2AuthenticQuote] = []
        for entry in self.entries:
            if require_verified and not entry.quote_verified:
                continue
            if not entry.raw_quote:
                continue
            if entry.evidence_form not in allowed_forms:
                continue
            projected.append(entry.to_slot2_quote())
        return projected

    def project_slot3_attitude_pack(
        self,
        *,
        pack_id: Optional[str] = None,
        include_negative: bool = True,
        require_scene: bool = True,
        require_base_reply: bool = False,
        evidence_forms: Optional[Sequence[str]] = None,
    ) -> AttitudeSceneReplyPack:
        """
        Project to Slot 3 `AttitudeSceneReplyPack` (`compiled: false`), preserving all 4
        tension forms (explicitly retaining `decisive_action`) + `neutral_daily`, keeping
        proper nouns verbatim, and strictly keeping `negative` foils separable from
        `positive_and_neutral_pairs()`.
        """
        allowed_forms: Optional[Set[str]] = None
        if evidence_forms is not None:
            allowed_forms = set()
            for ef in evidence_forms:
                ef_s = str(ef or "").strip()
                if ef_s not in ATTITUDE_LEGAL_EVIDENCE_FORMS:
                    raise ValueError(
                        f"Unsupported Slot 3 evidence_form '{ef_s}'. "
                        f"Expected one of {ATTITUDE_LEGAL_EVIDENCE_FORMS}."
                    )
                allowed_forms.add(ef_s)

        pairs: List[SceneReplyPair] = []
        for entry in self.entries:
            if not include_negative and entry.polarity == "negative":
                continue
            if allowed_forms is not None and entry.evidence_form not in allowed_forms:
                continue
            if require_scene and not entry.has_slot3_enrichment:
                continue
            if require_base_reply and not (entry.base_reply and entry.base_reply.strip()):
                continue
            pairs.append(entry.to_scene_reply_pair())

        resolved_pack_id = str(pack_id or f"{self.ledger_id}_attitude").strip() or "attitude_pack"
        meta = dict(self.metadata)
        meta.setdefault("source_route", "route1_book_reverse")
        meta["source_ledger_id"] = self.ledger_id

        return AttitudeSceneReplyPack(
            pack_id=resolved_pack_id,
            book_title=self.book_title,
            language=self.language,
            pairs=pairs,
            d_off_bank_ref=self.d_off_bank_ref,
            compiled=False,
            metadata=meta,
        )

    def to_manifest_dict(
        self,
        *,
        entries_file: str = "book_soul_ledger.jsonl",
    ) -> Dict[str, Any]:
        return {
            "format": self.format_id,
            "ledger_id": self.ledger_id,
            "book_title": self.book_title,
            "source_book": self.source_book,
            "language": self.language,
            "num_entries": len(self.entries),
            "polarity_counts": self.polarity_counts(),
            "evidence_form_counts": self.evidence_form_counts(),
            "slot3_ready_count": self.slot3_ready_count(),
            "base_reply_count": self.base_reply_count(),
            "d_off_bank_ref": self.d_off_bank_ref,
            "entries_file": entries_file,
            "metadata": dict(self.metadata),
        }


def save_book_soul_ledger(
    ledger: BookSoulLedger,
    out_dir: str,
) -> Tuple[str, str]:
    """
    Save `ledger` to `book_soul_ledger.jsonl` and `ledger_manifest.json` under `out_dir`.
    Returns `(jsonl_path, manifest_path)`.
    """
    if not isinstance(ledger, BookSoulLedger):
        raise TypeError(f"Expected BookSoulLedger, got {type(ledger).__name__}.")

    target = str(out_dir)
    if target.lower().endswith(".jsonl"):
        jsonl_path = target
        resolved_dir = os.path.dirname(os.path.abspath(jsonl_path)) or "."
        manifest_path = os.path.join(resolved_dir, "ledger_manifest.json")
    else:
        resolved_dir = target
        jsonl_path = os.path.join(resolved_dir, "book_soul_ledger.jsonl")
        manifest_path = os.path.join(resolved_dir, "ledger_manifest.json")

    os.makedirs(resolved_dir, exist_ok=True)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for entry in ledger.entries:
            f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")

    manifest = ledger.to_manifest_dict(entries_file=os.path.basename(jsonl_path))
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return jsonl_path, manifest_path


def load_book_soul_ledger(path_or_dir: str) -> BookSoulLedger:
    """
    Load and validate a `BookSoulLedger` from a directory, a `ledger_manifest.json` path,
    or a `.jsonl` file path.
    """
    raw_path = str(path_or_dir)
    manifest: Dict[str, Any] = {}
    jsonl_path: str

    if os.path.isdir(raw_path):
        manifest_path = os.path.join(raw_path, "ledger_manifest.json")
        if os.path.isfile(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            e_file = str(manifest.get("entries_file") or "book_soul_ledger.jsonl")
            jsonl_path = e_file if os.path.isabs(e_file) else os.path.join(raw_path, e_file)
        else:
            jsonl_path = os.path.join(raw_path, "book_soul_ledger.jsonl")
    elif os.path.isfile(raw_path):
        if raw_path.lower().endswith(".json"):
            with open(raw_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            base_dir = os.path.dirname(os.path.abspath(raw_path))
            e_file = str(manifest.get("entries_file") or "book_soul_ledger.jsonl")
            jsonl_path = e_file if os.path.isabs(e_file) else os.path.join(base_dir, e_file)
        else:
            jsonl_path = raw_path
            base_dir = os.path.dirname(os.path.abspath(jsonl_path))
            sibling_manifest = os.path.join(base_dir, "ledger_manifest.json")
            if os.path.isfile(sibling_manifest):
                with open(sibling_manifest, "r", encoding="utf-8") as f:
                    cand = json.load(f)
                cand_file = str(cand.get("entries_file") or "book_soul_ledger.jsonl")
                if os.path.basename(cand_file) == os.path.basename(jsonl_path):
                    manifest = cand
    else:
        raise FileNotFoundError(f"BookSoulLedger path not found: {raw_path}")

    if manifest:
        fmt = str(manifest.get("format") or "").strip()
        if fmt and fmt != BOOK_SOUL_LEDGER_FORMAT_ID:
            raise ValueError(
                f"Unsupported BookSoulLedger manifest format '{fmt}' in '{raw_path}'. "
                f"Expected '{BOOK_SOUL_LEDGER_FORMAT_ID}'."
            )

    if not os.path.isfile(jsonl_path):
        raise FileNotFoundError(f"BookSoulLedger JSONL file not found: {jsonl_path}")

    entries: List[BookSoulLedgerEntry] = []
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
            entries.append(BookSoulLedgerEntry.from_dict(rec))

    stem = os.path.splitext(os.path.basename(jsonl_path))[0]
    default_id = os.path.basename(os.path.abspath(raw_path)) if os.path.isdir(raw_path) else stem
    ledger_id = str(manifest.get("ledger_id") or default_id or "book_soul_ledger")
    book_title = str(manifest.get("book_title") or "")
    source_book = str(manifest.get("source_book") or (entries[0].source_book if entries else ""))
    language = str(manifest.get("language") or (entries[0].language if entries else "zh"))

    return BookSoulLedger(
        ledger_id=ledger_id,
        book_title=book_title,
        source_book=source_book,
        language=language,
        entries=entries,
        d_off_bank_ref=str(manifest.get("d_off_bank_ref") or "builtin:d_off_objective_bank_v1"),
        format_id=str(manifest.get("format") or BOOK_SOUL_LEDGER_FORMAT_ID),
        metadata=dict(manifest.get("metadata") or {}),
    )


def export_dual_slot_artifacts(
    ledger: BookSoulLedger,
    out_dir: str,
    *,
    slot2_profile: str = "all",
    slot3_include_blind_base: bool = True,
    d_off_prompts: Optional[Sequence[Any]] = None,
    eval_suites: Optional[Mapping[str, Sequence[str]]] = None,
    strict: bool = False,
) -> Dict[str, Any]:
    """
    Persist the unified `BookSoulLedger` in `out_dir`, plus synchronized projections:
      - `<out_dir>/slot2/` (`quotes_expanded_v2.jsonl`, `corpus_manifest.json`, `audit_report.json`)
      - `<out_dir>/slot3/` (`scene_reply_pairs.jsonl`, `attitude_pack_manifest.json`, and
        `invoker_inputs/{positive_and_neutral.jsonl, negative_foils.jsonl, d_off_objective.jsonl,
        [blind_base_replies.json]}`)
    """
    if not isinstance(ledger, BookSoulLedger):
        raise TypeError(f"Expected BookSoulLedger, got {type(ledger).__name__}.")

    os.makedirs(out_dir, exist_ok=True)
    ledger_jsonl_path, ledger_manifest_path = save_book_soul_ledger(ledger, out_dir)

    # 1. Slot 2 Zero-Synthetic projection
    slot2_dir = os.path.join(out_dir, "slot2")
    slot2_quotes = ledger.project_slot2_quotes(profile=slot2_profile, require_verified=True)
    dedup_audit = audit_dedup_and_span_overlap(slot2_quotes)
    eff_suites: Mapping[str, Sequence[str]] = eval_suites or {}
    eval_audit = audit_eval_leakage(slot2_quotes, eff_suites)
    slot2_summary = summarize_slot2_quotes(
        slot2_quotes,
        dedup_audit=dedup_audit,
        eval_audit=eval_audit,
    )
    slot2_paths = export_slot2_quotes_corpus(
        slot2_quotes,
        slot2_dir,
        summary=slot2_summary,
        dedup_audit=dedup_audit,
        eval_audit=eval_audit,
        version="v2",
    )

    # 2. Slot 3 Attitude projection & invoker ValueTree inputs
    slot3_dir = os.path.join(out_dir, "slot3")
    slot3_pack = ledger.project_slot3_attitude_pack(require_scene=True)

    from pipeline.miners.attitude.linter import lint_attitude_pack

    flat_forbidden: Optional[List[str]] = None
    if eval_suites:
        flat_forbidden = [
            str(txt).strip()
            for texts in eval_suites.values()
            for txt in texts
            if str(txt or "").strip()
        ]
    slot3_lint = lint_attitude_pack(
        slot3_pack,
        strict=bool(strict),
        forbidden_eval_texts=flat_forbidden,
    )

    if strict:
        if not dedup_audit["passed"]:
            raise ValueError(
                f"Slot 2 dedup/span overlap audit failed: {dedup_audit['total_violations']} violations."
            )
        if eval_suites and not eval_audit["passed"]:
            raise ValueError(
                f"Slot 2 eval leakage audit failed: {eval_audit['total_overlaps']} overlaps."
            )
        if ledger.entries and not slot3_pack.pairs:
            raise ValueError("Slot 3 projection yielded 0 pairs in strict mode.")
        if not slot3_lint.passed:
            raise ValueError(
                f"Slot 3 AttitudeDataLinter failed in strict mode: "
                f"{len(slot3_lint.errors)} errors, {len(slot3_lint.warnings)} warnings."
            )

    slot3_jsonl, slot3_manifest = save_attitude_pack(
        slot3_pack,
        slot3_dir,
        linter_report=slot3_lint,
    )
    invoker_dir = os.path.join(slot3_dir, "invoker_inputs")
    invoker_paths = slot3_pack.export_invoker_value_tree_inputs(
        invoker_dir,
        d_off_prompts=d_off_prompts,
        include_blind_base_replies=bool(slot3_include_blind_base),
    )

    return {
        "ledger_jsonl": ledger_jsonl_path,
        "ledger_manifest": ledger_manifest_path,
        "slot2_profile": slot2_profile,
        "slot2_count": len(slot2_quotes),
        "slot2": slot2_paths,
        "slot2_summary": slot2_summary,
        "slot3_count": len(slot3_pack.pairs),
        "slot3": {
            "scene_reply_pairs": slot3_jsonl,
            "manifest": slot3_manifest,
        },
        "slot3_lint": slot3_lint.summary(),
        "slot3_invoker_inputs": invoker_paths,
    }


__all__ = [
    "BOOK_SOUL_LEDGER_FORMAT_ID",
    "HIGH_DENSITY_SLOT2_FORMS",
    "LEGAL_SLOT2_PROJECTION_PROFILES",
    "BookSoulLedger",
    "BookSoulLedgerEntry",
    "export_dual_slot_artifacts",
    "extract_trigger_context",
    "load_book_soul_ledger",
    "save_book_soul_ledger",
]
