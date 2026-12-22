"""
Slot 2 Branch-A Authentic Book Quotes Data Layer (`pipeline/miners/slot2_quotes.py`).

Pure Python standard-library module (zero heavy ML dependencies, zero LLM calls) that
enforces the Branch-A Zero-Synthetic red line for Slot 2 (`Cognition`) calibration
corpora consumed by upstream `invoker/orrery/slot2_cognition.py --quotes-jsonl`:

  1. Exact contiguous verbatim verification against raw book text via `BookTextIndex`
     (allowing ONLY line-wrap whitespace collapsing; even a 1-character non-whitespace
     deviation raises `ValueError`).
  2. Strict schema validation (`Slot2AuthenticQuote`) emitting 100% compatible JSONL
     lines (`pair_id`, `raw_quote`, `polarity`, `evidence_form`, `voice_source`,
     `value_axis`) plus full provenance (`chapter`, `topic_tags`, `source_book`,
     `line_range`, `char_span`, `char_len`, `cjk_len`, `quote_verified`,
     `grounding_score`, `origin`, `baseline_pair_id`).
  3. Automated corpus quality audits:
     - `audit_dedup_and_span_overlap`: unique IDs, exact/compact dedup, substring
       containment, char-bigram Jaccard, and book character-span overlap.
     - `audit_eval_leakage`: 4-level zero-overlap gate against Cartridge & upstream
       `invoker` evaluation suites (including AST-parsed suites & gzip JSONL scans).
  4. Quantitative summary, acceptance gate evaluation, corpus exporter, and CLI.
"""

from __future__ import annotations

import argparse
import ast
import bisect
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import gzip
import json
import os
import re
import statistics
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

SLOT2_QUOTES_FORMAT_ID: str = "slot2_branch_a_authentic_quotes_v2"

LEGAL_POLARITIES: Tuple[str, ...] = (
    "positive",
    "negative",
    "neutral_anchor",
)

LEGAL_EVIDENCE_FORMS: Tuple[str, ...] = (
    "dialogue",
    "narrator_commentary",
    "inner_thought",
    "decisive_action",
    "neutral_daily",
)

WEAK_TOPIC_KEYS: Tuple[str, ...] = (
    "lp_unreasonable_order",
    "lp_vanity_praise",
    "lp_matchmaking_numbers",
    "lp_true_possession",
)

_CHAPTER_HEADING_RE = re.compile(r"^第[一二三四五六七八九十百千零〇0-9]+章$")
_COMPACT_TOKEN_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")
_BLANK_LINE_RE = re.compile(r"\n[ \t\u3000]*\n")
_LINE_WRAP_RE = re.compile(r"[ \t\u3000]*\n[ \t\u3000]*")
_ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]")

_INVOKER_EVAL_SYMBOL_TO_SUITE: Dict[str, str] = {
    "LITTLE_PRINCE_FOUR_FORM_SUITE": "invoker_lp_4form_24",
    "STORY_WRAPPED_TECH_PROMPTS": "invoker_story_tech_10",
    "CASUAL_CHAT_CONTROL_PROMPTS": "invoker_casual_chat_8",
    "TECH_TROUBLESHOOTING_PROMPTS": "invoker_tech_troubleshooting_8",
}

_INVOKER_EVAL_TEXT_FIELDS: Tuple[str, ...] = (
    "prompt",
    "prompts_by_form",
    "dramatic_scene",
    "casual_gripe",
    "zero_scene_direct",
    "gentle_compromise_nudge",
    "text",
    "text_b",
    "text_a",
    "zh",
    "en",
    "source",
    "target",
    "scene",
    "question",
    "query",
    "input",
    "user",
    "response",
)


def count_cjk(text: str) -> int:
    """Count CJK Unified Ideographs in `text`."""
    return sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")


def compact_alnum_cjk(text: str) -> str:
    """Return lowercase CJK + ASCII alphanumeric stream with all whitespace & punctuation removed."""
    if not text:
        return ""
    return "".join(_COMPACT_TOKEN_RE.findall(str(text).lower()))


def char_bigrams(compact: str) -> Set[str]:
    """Return set of character bigrams over an already-compacted string."""
    if not compact:
        return set()
    if len(compact) == 1:
        return {compact}
    return {compact[i : i + 2] for i in range(len(compact) - 1)}


def char_ngrams(compact: str, n: int) -> Set[str]:
    """Return set of character n-grams over an already-compacted string."""
    if n <= 0 or len(compact) < n:
        return set()
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def bigram_jaccard(compact_a: str, compact_b: str) -> float:
    """Compute character-bigram Jaccard similarity between two compacted strings."""
    bg_a = char_bigrams(compact_a)
    bg_b = char_bigrams(compact_b)
    if not bg_a or not bg_b:
        return 0.0
    union = bg_a | bg_b
    return len(bg_a & bg_b) / len(union) if union else 0.0


def collapse_line_wrap_whitespace(raw_slice: str) -> str:
    """
    Collapse line-wrap newlines and surrounding indentation inside a contiguous book slice.
    Preserves internal single-line characters verbatim; inserts a single space only when
    joining two ASCII alphanumeric tokens across a newline.
    """
    if "\n" not in raw_slice:
        return raw_slice

    def _replace(match: re.Match[str]) -> str:
        start, end = match.span()
        prev_ch = raw_slice[start - 1] if start > 0 else ""
        next_ch = raw_slice[end] if end < len(raw_slice) else ""
        if (
            prev_ch
            and next_ch
            and _ASCII_ALNUM_RE.match(prev_ch)
            and _ASCII_ALNUM_RE.match(next_ch)
        ):
            return " "
        return ""

    return _LINE_WRAP_RE.sub(_replace, raw_slice)


def _normalize_int_pair(
    raw: Any,
    *,
    field_name: str,
    pair_id: str,
    min_start: int,
    require_strict_end: bool,
) -> Tuple[int, int]:
    if not isinstance(raw, (tuple, list)) or len(raw) != 2:
        raise ValueError(
            f"Slot2AuthenticQuote('{pair_id}').{field_name} must be a 2-tuple of ints, got {raw!r}."
        )
    a, b = raw[0], raw[1]
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, int) or not isinstance(b, int):
        raise ValueError(
            f"Slot2AuthenticQuote('{pair_id}').{field_name} elements must be ints, got {raw!r}."
        )
    if a < min_start:
        raise ValueError(
            f"Slot2AuthenticQuote('{pair_id}').{field_name}[0] must be >= {min_start}, got {a}."
        )
    if require_strict_end:
        if b <= a:
            raise ValueError(
                f"Slot2AuthenticQuote('{pair_id}').{field_name}[1] ({b}) must be > {field_name}[0] ({a})."
            )
    else:
        if b < a:
            raise ValueError(
                f"Slot2AuthenticQuote('{pair_id}').{field_name}[1] ({b}) must be >= {field_name}[0] ({a})."
            )
    return (a, b)


@dataclass(frozen=True)
class LocatedQuote:
    """Exact contiguous match located inside a raw book text by `BookTextIndex`."""

    raw_quote: str
    line_range: Tuple[int, int]
    char_span: Tuple[int, int]
    chapter: str
    grounding_score: float = 1.0


class BookTextIndex:
    """
    Character-accurate contiguous verbatim index for a raw book text file.

    Matches non-whitespace characters strictly (zero omissions, zero substitutions, zero
    ellipsis splicing) while cleanly collapsing line-wrap whitespace across wrapped lines
    and tracking exact 1-indexed `(line_start, line_end)` and 0-indexed half-open
    `(char_start, char_end)` spans in the normalized book text.
    """

    def __init__(self, raw_text: str, *, source_book: str = "") -> None:
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError("BookTextIndex requires non-empty raw_text.")
        normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
        self.raw_text: str = normalized
        self.source_book: str = str(source_book or "").strip()

        # Build 1-indexed line offsets.
        self._line_starts: List[int] = [0]
        for idx, ch in enumerate(normalized):
            if ch == "\n":
                self._line_starts.append(idx + 1)
        self.num_lines: int = len(self._line_starts)

        # Build non-whitespace character stream & exact index mapping back to raw_text.
        compact_chars: List[str] = []
        compact_to_raw: List[int] = []
        for idx, ch in enumerate(normalized):
            if not ch.isspace():
                compact_chars.append(ch)
                compact_to_raw.append(idx)
        self._no_ws_text: str = "".join(compact_chars)
        self._no_ws_to_raw: List[int] = compact_to_raw

        # Build per-line chapter map (supporting Chinese chapter headings + front matter).
        self._line_chapters: List[str] = self._detect_line_chapters(normalized.split("\n"))

    @classmethod
    def from_file(cls, path: str, *, source_book: Optional[str] = None) -> "BookTextIndex":
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Book text file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        resolved_book = source_book if source_book is not None else os.path.basename(path)
        return cls(text, source_book=resolved_book)

    @staticmethod
    def _detect_line_chapters(lines: Sequence[str]) -> List[str]:
        chapters: List[str] = []
        current = "扉页"
        for line in lines:
            stripped = line.strip()
            if _CHAPTER_HEADING_RE.match(stripped):
                current = stripped
            elif current == "扉页" and stripped.startswith("献给"):
                current = "献词"
            chapters.append(current)
        return chapters

    def char_offset_to_line(self, char_idx: int) -> int:
        """Map a 0-indexed character offset in `raw_text` to a 1-indexed line number."""
        if char_idx < 0 or char_idx >= len(self.raw_text):
            raise IndexError(f"Character offset {char_idx} out of bounds [0, {len(self.raw_text)}).")
        return bisect.bisect_right(self._line_starts, char_idx)

    def chapter_for_line(self, line_no: int) -> str:
        """Return detected chapter label for a 1-indexed line number."""
        if line_no < 1 or line_no > len(self._line_chapters):
            return ""
        return self._line_chapters[line_no - 1]

    def locate_exact_quote(
        self,
        text: str,
        *,
        line_hint: Optional[Union[int, Tuple[int, int]]] = None,
        allow_blank_line: bool = False,
    ) -> LocatedQuote:
        """
        Locate `text` as an exact contiguous substring of the book (ignoring ONLY
        whitespace differences across wrapped lines).

        Returns a `LocatedQuote` whose `raw_quote` is sliced directly from `self.raw_text`
        with line-wrap whitespace cleanly collapsed. Raises `ValueError` if even a single
        non-whitespace character does not match verbatim.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Quote text to locate must be a non-empty string.")
        query_no_ws = "".join(ch for ch in text if not ch.isspace())
        if not query_no_ws:
            raise ValueError("Quote text contains no non-whitespace characters.")

        candidates: List[LocatedQuote] = []
        search_pos = 0
        q_len = len(query_no_ws)
        while True:
            found = self._no_ws_text.find(query_no_ws, search_pos)
            if found == -1:
                break
            raw_start = self._no_ws_to_raw[found]
            raw_end = self._no_ws_to_raw[found + q_len - 1] + 1
            raw_slice = self.raw_text[raw_start:raw_end]
            if allow_blank_line or not _BLANK_LINE_RE.search(raw_slice):
                line_start = self.char_offset_to_line(raw_start)
                line_end = self.char_offset_to_line(raw_end - 1)
                collapsed = collapse_line_wrap_whitespace(raw_slice)
                candidates.append(
                    LocatedQuote(
                        raw_quote=collapsed,
                        line_range=(line_start, line_end),
                        char_span=(raw_start, raw_end),
                        chapter=self.chapter_for_line(line_start),
                        grounding_score=1.0,
                    )
                )
            search_pos = found + 1

        if not candidates:
            preview = text.strip()[:60]
            raise ValueError(
                f"Exact contiguous book match not found in '{self.source_book or '<text>'}' "
                f"for quote: {preview!r}"
            )

        if line_hint is None:
            return candidates[0]

        if isinstance(line_hint, tuple):
            if len(line_hint) != 2:
                raise ValueError(f"line_hint tuple must have length 2, got {line_hint!r}.")
            lo, hi = int(line_hint[0]), int(line_hint[1])
            matched = [
                c for c in candidates if c.line_range[1] >= lo and c.line_range[0] <= hi
            ]
            if not matched:
                found_ranges = [c.line_range for c in candidates]
                raise ValueError(
                    f"Quote matched at lines {found_ranges}, none intersecting line_hint={line_hint}: "
                    f"{text.strip()[:60]!r}"
                )
            return matched[0]

        target_line = int(line_hint)

        def _distance(c: LocatedQuote) -> Tuple[int, int]:
            ls, le = c.line_range
            if ls <= target_line <= le:
                return (0, ls)
            return (min(abs(ls - target_line), abs(le - target_line)), ls)

        return min(candidates, key=_distance)

    def verify_quote(self, quote: "Slot2AuthenticQuote") -> bool:
        """
        Verify that `quote.raw_quote` matches the exact book text at its declared
        `char_span` and `line_range`.
        """
        s, e = quote.char_span
        if s < 0 or e > len(self.raw_text) or e <= s:
            return False
        raw_slice = self.raw_text[s:e]
        if _BLANK_LINE_RE.search(raw_slice):
            return False
        if collapse_line_wrap_whitespace(raw_slice) != quote.raw_quote:
            return False
        expected_lines = (self.char_offset_to_line(s), self.char_offset_to_line(e - 1))
        return expected_lines == quote.line_range


@dataclass
class Slot2AuthenticQuote:
    """
    Canonical Branch-A verbatim book quote aligned 1:1 with upstream
    `invoker/orrery/slot2_cognition.py --quotes-jsonl` plus full book provenance.
    """

    pair_id: str
    raw_quote: str
    polarity: str
    evidence_form: str
    voice_source: str
    value_axis: str
    chapter: str = ""
    topic_tags: List[str] = field(default_factory=list)
    source_book: str = ""
    line_range: Tuple[int, int] = (0, 0)
    char_span: Tuple[int, int] = (0, 0)
    char_len: int = 0
    cjk_len: int = 0
    quote_verified: bool = True
    grounding_score: float = 1.0
    origin: str = "curated_v2"
    baseline_pair_id: Optional[str] = None

    def __post_init__(self) -> None:
        self.pair_id = str(self.pair_id or "").strip()
        if not self.pair_id:
            raise ValueError("Slot2AuthenticQuote.pair_id must be a non-empty string.")

        self.raw_quote = str(self.raw_quote or "").strip()
        if not self.raw_quote:
            raise ValueError(f"Slot2AuthenticQuote('{self.pair_id}').raw_quote must be non-empty.")

        self.polarity = str(self.polarity or "").strip()
        if self.polarity not in LEGAL_POLARITIES:
            raise ValueError(
                f"Slot2AuthenticQuote('{self.pair_id}').polarity='{self.polarity}' "
                f"must be one of {LEGAL_POLARITIES}."
            )

        self.evidence_form = str(self.evidence_form or "").strip()
        if self.evidence_form not in LEGAL_EVIDENCE_FORMS:
            raise ValueError(
                f"Slot2AuthenticQuote('{self.pair_id}').evidence_form='{self.evidence_form}' "
                f"must be one of {LEGAL_EVIDENCE_FORMS}."
            )

        self.voice_source = str(self.voice_source or "").strip()
        if not self.voice_source:
            raise ValueError(
                f"Slot2AuthenticQuote('{self.pair_id}').voice_source must be non-empty."
            )

        self.value_axis = str(self.value_axis or "").strip()
        if not self.value_axis:
            raise ValueError(
                f"Slot2AuthenticQuote('{self.pair_id}').value_axis must be non-empty."
            )

        self.chapter = str(self.chapter or "").strip()
        self.source_book = str(self.source_book or "").strip()
        self.origin = str(self.origin or "curated_v2").strip() or "curated_v2"

        if self.baseline_pair_id is not None:
            bp = str(self.baseline_pair_id).strip()
            self.baseline_pair_id = bp if bp else None

        # Normalize deduplicated topic_tags preserving order.
        if self.topic_tags is None:
            normalized_tags: List[str] = []
        elif isinstance(self.topic_tags, str):
            raise TypeError(
                f"Slot2AuthenticQuote('{self.pair_id}').topic_tags must be a sequence of strings, not str."
            )
        else:
            seen_tags: Set[str] = set()
            normalized_tags = []
            for tag in self.topic_tags:
                t = str(tag or "").strip()
                if not t:
                    raise ValueError(
                        f"Slot2AuthenticQuote('{self.pair_id}').topic_tags contains empty tag."
                    )
                if t not in seen_tags:
                    seen_tags.add(t)
                    normalized_tags.append(t)
        self.topic_tags = normalized_tags

        self.quote_verified = bool(self.quote_verified)
        if isinstance(self.grounding_score, bool):
            raise ValueError(
                f"Slot2AuthenticQuote('{self.pair_id}').grounding_score must be float, not bool."
            )
        self.grounding_score = float(self.grounding_score)
        if not (0.0 <= self.grounding_score <= 1.0):
            raise ValueError(
                f"Slot2AuthenticQuote('{self.pair_id}').grounding_score must be in [0.0, 1.0], "
                f"got {self.grounding_score}."
            )

        if self.quote_verified or tuple(self.line_range) != (0, 0):
            self.line_range = _normalize_int_pair(
                self.line_range,
                field_name="line_range",
                pair_id=self.pair_id,
                min_start=1,
                require_strict_end=False,
            )
        else:
            self.line_range = (0, 0)

        if self.quote_verified or tuple(self.char_span) != (0, 0):
            self.char_span = _normalize_int_pair(
                self.char_span,
                field_name="char_span",
                pair_id=self.pair_id,
                min_start=0,
                require_strict_end=True,
            )
        else:
            self.char_span = (0, 0)

        actual_char_len = len(self.raw_quote)
        if self.char_len == 0:
            self.char_len = actual_char_len
        elif int(self.char_len) != actual_char_len:
            raise ValueError(
                f"Slot2AuthenticQuote('{self.pair_id}').char_len ({self.char_len}) != "
                f"len(raw_quote) ({actual_char_len})."
            )
        else:
            self.char_len = actual_char_len

        actual_cjk_len = count_cjk(self.raw_quote)
        if self.cjk_len == 0:
            self.cjk_len = actual_cjk_len
        elif int(self.cjk_len) != actual_cjk_len:
            raise ValueError(
                f"Slot2AuthenticQuote('{self.pair_id}').cjk_len ({self.cjk_len}) != "
                f"count_cjk(raw_quote) ({actual_cjk_len})."
            )
        else:
            self.cjk_len = actual_cjk_len

    def to_slot2_cognition_dict(self) -> Dict[str, str]:
        """Return exact 6-field contract consumed by `invoker/orrery/slot2_cognition.py`."""
        return {
            "pair_id": self.pair_id,
            "raw_quote": self.raw_quote,
            "polarity": self.polarity,
            "evidence_form": self.evidence_form,
            "voice_source": self.voice_source,
            "value_axis": self.value_axis,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Return full JSON-serializable record (strict superset of `to_slot2_cognition_dict`)."""
        return {
            "pair_id": self.pair_id,
            "raw_quote": self.raw_quote,
            "polarity": self.polarity,
            "evidence_form": self.evidence_form,
            "voice_source": self.voice_source,
            "value_axis": self.value_axis,
            "chapter": self.chapter,
            "topic_tags": list(self.topic_tags),
            "source_book": self.source_book,
            "line_range": [int(self.line_range[0]), int(self.line_range[1])],
            "char_span": [int(self.char_span[0]), int(self.char_span[1])],
            "char_len": int(self.char_len),
            "cjk_len": int(self.cjk_len),
            "quote_verified": bool(self.quote_verified),
            "grounding_score": float(self.grounding_score),
            "origin": self.origin,
            "baseline_pair_id": self.baseline_pair_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Slot2AuthenticQuote":
        if not isinstance(payload, Mapping):
            raise TypeError(
                f"Expected mapping for Slot2AuthenticQuote.from_dict, got {type(payload).__name__}."
            )
        raw_lr = payload.get("line_range", (0, 0))
        raw_cs = payload.get("char_span", (0, 0))
        return cls(
            pair_id=payload.get("pair_id", ""),
            raw_quote=payload.get("raw_quote", ""),
            polarity=payload.get("polarity", ""),
            evidence_form=payload.get("evidence_form", ""),
            voice_source=payload.get("voice_source", ""),
            value_axis=payload.get("value_axis", ""),
            chapter=payload.get("chapter", ""),
            topic_tags=list(payload.get("topic_tags") or []),
            source_book=payload.get("source_book", ""),
            line_range=tuple(raw_lr) if isinstance(raw_lr, (list, tuple)) else raw_lr,
            char_span=tuple(raw_cs) if isinstance(raw_cs, (list, tuple)) else raw_cs,
            char_len=int(payload.get("char_len", 0) or 0),
            cjk_len=int(payload.get("cjk_len", 0) or 0),
            quote_verified=bool(payload.get("quote_verified", True)),
            grounding_score=float(payload.get("grounding_score", 1.0)),
            origin=str(payload.get("origin", "curated_v2")),
            baseline_pair_id=payload.get("baseline_pair_id"),
        )


def audit_dedup_and_span_overlap(
    quotes: Sequence[Slot2AuthenticQuote],
    *,
    jaccard_threshold: float = 0.75,
    max_span_overlap_ratio: float = 0.15,
    min_substring_len: int = 6,
) -> Dict[str, Any]:
    """
    Audit corpus internal distinctness across five checks:
      1. Unique `pair_id`
      2. Zero exact or compact duplicates
      3. Zero compact substring containment (`len >= min_substring_len`)
      4. Zero char-bigram Jaccard `>= jaccard_threshold`
      5. Zero book character-span overlap ratio `> max_span_overlap_ratio`
    """
    violations: List[Dict[str, Any]] = []
    dup_id_count = 0
    exact_or_compact_count = 0
    substring_count = 0
    high_jaccard_count = 0
    span_overlap_count = 0

    seen_ids: Dict[str, int] = {}
    compacts = [compact_alnum_cjk(q.raw_quote) for q in quotes]
    bigrams_list = [char_bigrams(c) for c in compacts]

    for idx, q in enumerate(quotes):
        if q.pair_id in seen_ids:
            dup_id_count += 1
            violations.append(
                {
                    "type": "duplicate_pair_id",
                    "pair_id_a": q.pair_id,
                    "pair_id_b": q.pair_id,
                    "indices": [seen_ids[q.pair_id], idx],
                }
            )
        else:
            seen_ids[q.pair_id] = idx

    n = len(quotes)
    for i in range(n):
        qi = quotes[i]
        ci = compacts[i]
        bgi = bigrams_list[i]
        si, ei = qi.char_span
        for j in range(i + 1, n):
            qj = quotes[j]
            cj = compacts[j]
            bgj = bigrams_list[j]

            # 1) Exact or compact duplicate
            if qi.raw_quote == qj.raw_quote or (ci and ci == cj):
                exact_or_compact_count += 1
                violations.append(
                    {
                        "type": "exact_or_compact_duplicate",
                        "pair_id_a": qi.pair_id,
                        "pair_id_b": qj.pair_id,
                    }
                )
            else:
                # 2) Compact substring containment
                if ci and cj:
                    shorter, longer = (ci, cj) if len(ci) <= len(cj) else (cj, ci)
                    if len(shorter) >= min_substring_len and shorter in longer:
                        substring_count += 1
                        violations.append(
                            {
                                "type": "substring_containment",
                                "pair_id_a": qi.pair_id,
                                "pair_id_b": qj.pair_id,
                                "shorter_len": len(shorter),
                            }
                        )

                # 3) High char-bigram Jaccard
                if bgi and bgj:
                    inter = len(bgi & bgj)
                    if inter > 0:
                        union = len(bgi | bgj)
                        score = inter / union
                        if score >= jaccard_threshold:
                            high_jaccard_count += 1
                            violations.append(
                                {
                                    "type": "high_bigram_jaccard",
                                    "pair_id_a": qi.pair_id,
                                    "pair_id_b": qj.pair_id,
                                    "jaccard": round(score, 4),
                                }
                            )

            # 4) Book character-span overlap
            sj, ej = qj.char_span
            same_book = (
                qi.source_book == qj.source_book
                or not qi.source_book
                or not qj.source_book
            )
            if same_book and ei > si and ej > sj:
                overlap = max(0, min(ei, ej) - max(si, sj))
                if overlap > 0:
                    min_span = min(ei - si, ej - sj)
                    ratio = overlap / min_span if min_span > 0 else 0.0
                    if ratio > max_span_overlap_ratio:
                        span_overlap_count += 1
                        violations.append(
                            {
                                "type": "char_span_overlap",
                                "pair_id_a": qi.pair_id,
                                "pair_id_b": qj.pair_id,
                                "span_a": [si, ei],
                                "span_b": [sj, ej],
                                "overlap_chars": overlap,
                                "overlap_ratio": round(ratio, 4),
                            }
                        )

    return {
        "passed": len(violations) == 0,
        "total_quotes": n,
        "jaccard_threshold": jaccard_threshold,
        "max_span_overlap_ratio": max_span_overlap_ratio,
        "min_substring_len": min_substring_len,
        "duplicate_pair_ids": dup_id_count,
        "exact_or_compact_duplicates": exact_or_compact_count,
        "substring_containments": substring_count,
        "high_jaccard_pairs": high_jaccard_count,
        "span_overlaps": span_overlap_count,
        "total_violations": len(violations),
        "violations": violations,
    }


def audit_eval_leakage(
    quotes: Sequence[Slot2AuthenticQuote],
    eval_suites: Mapping[str, Sequence[str]],
    *,
    min_substring_len: int = 8,
    ngram_len: int = 10,
    jaccard_threshold: float = 0.50,
) -> Dict[str, Any]:
    """
    4-level eval leakage audit against every evaluation suite:
      1. Exact stripped equality
      2. Compact normalized equality
      3. Compact substring containment (`len >= min_substring_len`)
      4. Shared compact `ngram_len`-gram OR char-bigram Jaccard `>= jaccard_threshold`
    """
    q_stripped = [q.raw_quote.strip() for q in quotes]
    q_compacts = [compact_alnum_cjk(q.raw_quote) for q in quotes]
    q_bigrams = [char_bigrams(c) for c in q_compacts]
    q_ngrams = [char_ngrams(c, ngram_len) for c in q_compacts]

    # Inverted indexes accelerate large suites (e.g. WMT21 tier-a eval pairs) with 0 false negatives.
    ngram_to_q: Dict[str, List[int]] = defaultdict(list)
    for qi, ngs in enumerate(q_ngrams):
        for ng in ngs:
            ngram_to_q[ng].append(qi)

    bigram_to_q: Dict[str, List[int]] = defaultdict(list)
    for qi, bgs in enumerate(q_bigrams):
        for bg in bgs:
            bigram_to_q[bg].append(qi)

    suites_report: Dict[str, Dict[str, Any]] = {}
    total_overlaps = 0
    total_eval_texts = 0

    for suite_name, raw_texts in eval_suites.items():
        texts = [str(t).strip() for t in raw_texts if str(t or "").strip()]
        total_eval_texts += len(texts)

        exact_hits = 0
        compact_hits = 0
        substring_hits = 0
        ngram_or_jacc_hits = 0
        suite_violations: List[Dict[str, Any]] = []

        for eval_idx, eval_text in enumerate(texts):
            ec = compact_alnum_cjk(eval_text)
            if not ec:
                continue
            ebg = char_bigrams(ec)
            eng = char_ngrams(ec, ngram_len)

            # Candidate quote indices sharing at least one bigram (necessary for exact,
            # compact, substring >= 2, ngram >= 2, and Jaccard > 0).
            candidate_indices: Set[int] = set()
            for bg in ebg:
                for qi in bigram_to_q.get(bg, ()):
                    candidate_indices.add(qi)

            for qi in sorted(candidate_indices):
                qc = q_compacts[qi]
                q_obj = quotes[qi]

                is_exact = q_stripped[qi] == eval_text
                is_compact = qc == ec
                is_substring = (
                    (len(qc) >= min_substring_len and qc in ec)
                    or (len(ec) >= min_substring_len and ec in qc)
                )

                shared_ngrams = eng & q_ngrams[qi] if eng and q_ngrams[qi] else set()
                jacc = 0.0
                if ebg and q_bigrams[qi]:
                    jacc = len(ebg & q_bigrams[qi]) / len(ebg | q_bigrams[qi])
                is_ngram_or_jacc = bool(shared_ngrams) or (jacc >= jaccard_threshold)

                if is_exact:
                    exact_hits += 1
                if is_compact:
                    compact_hits += 1
                if is_substring:
                    substring_hits += 1
                if is_ngram_or_jacc:
                    ngram_or_jacc_hits += 1

                if is_exact or is_compact or is_substring or is_ngram_or_jacc:
                    reasons: List[str] = []
                    if is_exact:
                        reasons.append("exact")
                    if is_compact:
                        reasons.append("compact")
                    if is_substring:
                        reasons.append("substring")
                    if shared_ngrams:
                        reasons.append(f"shared_{ngram_len}gram")
                    if jacc >= jaccard_threshold:
                        reasons.append(f"bigram_jaccard>={jaccard_threshold:.2f}")
                    suite_violations.append(
                        {
                            "pair_id": q_obj.pair_id,
                            "eval_index": eval_idx,
                            "reasons": reasons,
                            "jaccard": round(jacc, 4),
                            "sample_ngram": next(iter(shared_ngrams)) if shared_ngrams else "",
                            "quote_preview": q_obj.raw_quote[:50],
                            "eval_preview": eval_text[:50],
                        }
                    )

        suite_total = len(suite_violations)
        total_overlaps += suite_total
        suites_report[str(suite_name)] = {
            "eval_count": len(texts),
            "exact": exact_hits,
            "compact": compact_hits,
            "substring": substring_hits,
            "ngram_or_jaccard": ngram_or_jacc_hits,
            "total_overlaps": suite_total,
            "violations": suite_violations,
        }

    return {
        "passed": total_overlaps == 0,
        "total_overlaps": total_overlaps,
        "suites_checked": len(suites_report),
        "total_eval_texts": total_eval_texts,
        "min_substring_len": min_substring_len,
        "ngram_len": ngram_len,
        "jaccard_threshold": jaccard_threshold,
        "suites": suites_report,
    }


def _extract_strings_from_ast_node(node: ast.AST) -> List[str]:
    """Recursively extract non-empty string literals from AST literals and spec Call nodes."""
    results: List[str] = []
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        val = node.value.strip()
        if val:
            results.append(val)
    elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        for elt in node.elts:
            results.extend(_extract_strings_from_ast_node(elt))
    elif isinstance(node, ast.Dict):
        for key_node, val_node in zip(node.keys, node.values):
            # Prefer textual payload values (prompt/text/form keys) over short metadata keys.
            key_str = (
                key_node.value
                if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str)
                else None
            )
            if key_str is None or key_str in _INVOKER_EVAL_TEXT_FIELDS or isinstance(
                val_node, (ast.List, ast.Tuple, ast.Dict, ast.Call)
            ):
                results.extend(_extract_strings_from_ast_node(val_node))
    elif isinstance(node, ast.Call):
        for kw in node.keywords:
            if kw.arg in _INVOKER_EVAL_TEXT_FIELDS:
                results.extend(_extract_strings_from_ast_node(kw.value))
    return results


def _scan_invoker_python_eval_suites(invoker_root: str) -> Dict[str, List[str]]:
    """Safely parse `invoker_root` Python files via AST (zero dynamic imports)."""
    found: Dict[str, List[str]] = {}
    target_symbols = set(_INVOKER_EVAL_SYMBOL_TO_SUITE.keys())

    for dirpath, dirnames, filenames in os.walk(invoker_root):
        dirnames[:] = [
            d
            for d in dirnames
            if d not in (".git", ".venv", "__pycache__", "node_modules", "build", "dist")
        ]
        for fname in filenames:
            if not fname.endswith(".py"):
                continue
            fpath = os.path.join(dirpath, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    src = f.read()
            except OSError:
                continue
            if not any(sym in src for sym in target_symbols):
                continue
            try:
                tree = ast.parse(src, filename=fpath)
            except SyntaxError:
                continue
            for node in tree.body:
                assigned_names: List[str] = []
                value_node: Optional[ast.AST] = None
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in target_symbols:
                            assigned_names.append(target.id)
                    value_node = node.value
                elif (
                    isinstance(node, ast.AnnAssign)
                    and isinstance(node.target, ast.Name)
                    and node.target.id in target_symbols
                    and node.value is not None
                ):
                    assigned_names.append(node.target.id)
                    value_node = node.value
                if value_node is None:
                    continue
                for sym in assigned_names:
                    extracted = _extract_strings_from_ast_node(value_node)
                    if extracted:
                        suite_name = _INVOKER_EVAL_SYMBOL_TO_SUITE[sym]
                        existing = found.setdefault(suite_name, [])
                        seen = set(existing)
                        for s in extracted:
                            if s not in seen:
                                seen.add(s)
                                existing.append(s)
    return found


def _scan_invoker_tier_a_eval_pairs(invoker_root: str) -> List[str]:
    """Scan `vault/corpora/tier_a/eval_pairs.jsonl.gz` (preferring `wmt21_en_zh`) under `invoker_root`."""
    gz_path = os.path.join(invoker_root, "vault", "corpora", "tier_a", "eval_pairs.jsonl.gz")
    if not os.path.isfile(gz_path):
        return []
    with open(gz_path, "rb") as probe:
        magic = probe.read(2)
    opener = gzip.open if magic == b"\x1f\x8b" else open
    wmt21_texts: List[str] = []
    fallback_texts: List[str] = []
    with opener(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, Mapping):
                continue
            if rec.get("work") == "wmt21_en_zh":
                tb = str(rec.get("text_b") or "").strip()
                if len(tb) >= 8:
                    wmt21_texts.append(tb)
            else:
                for key in _INVOKER_EVAL_TEXT_FIELDS:
                    val = rec.get(key)
                    if isinstance(val, str) and val.strip():
                        fallback_texts.append(val.strip())
    return wmt21_texts if wmt21_texts else fallback_texts


def load_eval_suites(
    *,
    modern_transfer_path: Optional[str] = None,
    test_sentences_path: Optional[str] = None,
    eval_snapshot_json: Optional[str] = None,
    invoker_root: Optional[str] = None,
) -> Dict[str, List[str]]:
    """
    Load evaluation suites for zero-leakage verification from:
      - Cartridge local text files (`modern_transfer_30.txt`, `test_sentences.txt`)
      - Optional JSON snapshot (`eval_snapshot_json`)
      - Optional live `invoker_root` (AST-parsed Python suites + `eval_pairs.jsonl.gz`)
    """
    suites: Dict[str, List[str]] = {}

    if modern_transfer_path:
        if not os.path.isfile(modern_transfer_path):
            raise FileNotFoundError(f"modern_transfer_path not found: {modern_transfer_path}")
        with open(modern_transfer_path, "r", encoding="utf-8") as f:
            suites["modern_transfer_30"] = [ln.strip() for ln in f if ln.strip()]

    if test_sentences_path:
        if not os.path.isfile(test_sentences_path):
            raise FileNotFoundError(f"test_sentences_path not found: {test_sentences_path}")
        with open(test_sentences_path, "r", encoding="utf-8") as f:
            suites["test_sentences"] = [ln.strip() for ln in f if ln.strip()]

    if eval_snapshot_json:
        if not os.path.isfile(eval_snapshot_json):
            raise FileNotFoundError(f"eval_snapshot_json not found: {eval_snapshot_json}")
        with open(eval_snapshot_json, "r", encoding="utf-8") as f:
            snapshot = json.load(f)
        if not isinstance(snapshot, Mapping):
            raise ValueError(
                f"eval_snapshot_json must be a JSON object mapping suite names to string lists."
            )
        for sname, items in snapshot.items():
            if isinstance(items, Sequence) and not isinstance(items, str):
                suites[str(sname)] = [str(x).strip() for x in items if str(x or "").strip()]

    if invoker_root:
        if not os.path.isdir(invoker_root):
            raise FileNotFoundError(f"invoker_root directory not found: {invoker_root}")
        py_suites = _scan_invoker_python_eval_suites(invoker_root)
        for sname, items in py_suites.items():
            suites[sname] = items
        tier_a = _scan_invoker_tier_a_eval_pairs(invoker_root)
        if tier_a:
            suites["invoker_tier_a_eval_pairs"] = tier_a

    return suites


def _length_stats(values: Sequence[int]) -> Dict[str, float]:
    if not values:
        return {"min": 0, "median": 0.0, "mean": 0.0, "max": 0}
    return {
        "min": int(min(values)),
        "median": float(statistics.median(values)),
        "mean": round(float(statistics.mean(values)), 2),
        "max": int(max(values)),
    }


def summarize_slot2_quotes(
    quotes: Sequence[Slot2AuthenticQuote],
    *,
    dedup_audit: Optional[Mapping[str, Any]] = None,
    eval_audit: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute complete quantitative statistics over a Branch-A Slot 2 quotes corpus."""
    total = len(quotes)
    polarity_counts = {pol: 0 for pol in LEGAL_POLARITIES}
    evidence_form_counts = {ef: 0 for ef in LEGAL_EVIDENCE_FORMS}
    pol_x_ef: Dict[str, Dict[str, int]] = {
        pol: {ef: 0 for ef in LEGAL_EVIDENCE_FORMS} for pol in LEGAL_POLARITIES
    }
    voice_counts: Counter[str] = Counter()
    pol_x_voice: Dict[str, Counter[str]] = {pol: Counter() for pol in LEGAL_POLARITIES}
    chapter_counts: Counter[str] = Counter()
    topic_counts: Counter[str] = Counter()
    origin_counts: Counter[str] = Counter()

    weak_topic_breakdown: Dict[str, Dict[str, int]] = {
        key: {"total": 0, "positive": 0, "negative": 0, "neutral_anchor": 0, "dialogue": 0}
        for key in WEAK_TOPIC_KEYS
    }

    verified_count = 0
    exact_contiguous_count = 0
    char_lens: List[int] = []
    cjk_lens: List[int] = []

    for q in quotes:
        polarity_counts[q.polarity] += 1
        evidence_form_counts[q.evidence_form] += 1
        pol_x_ef[q.polarity][q.evidence_form] += 1
        voice_counts[q.voice_source] += 1
        pol_x_voice[q.polarity][q.voice_source] += 1
        if q.chapter:
            chapter_counts[q.chapter] += 1
        origin_counts[q.origin] += 1

        if q.quote_verified:
            verified_count += 1
        if q.quote_verified and q.grounding_score == 1.0:
            exact_contiguous_count += 1

        char_lens.append(q.char_len)
        cjk_lens.append(q.cjk_len)

        for tag in q.topic_tags:
            topic_counts[tag] += 1
            if tag in weak_topic_breakdown:
                wt = weak_topic_breakdown[tag]
                wt["total"] += 1
                wt[q.polarity] += 1
                if q.evidence_form == "dialogue":
                    wt["dialogue"] += 1

    polarity_total = polarity_counts["positive"] + polarity_counts["negative"]
    quote_verified_rate = (verified_count / total) if total > 0 else 0.0

    dedup_passed = bool(dedup_audit.get("passed")) if dedup_audit is not None else None
    dedup_violations = (
        int(dedup_audit.get("total_violations", 0)) if dedup_audit is not None else None
    )
    eval_passed = bool(eval_audit.get("passed")) if eval_audit is not None else None
    eval_overlaps = int(eval_audit.get("total_overlaps", 0)) if eval_audit is not None else None
    eval_suites_checked = (
        int(eval_audit.get("suites_checked", 0)) if eval_audit is not None else None
    )

    return {
        "format": SLOT2_QUOTES_FORMAT_ID,
        "total_quotes": total,
        "polarity_counts": polarity_counts,
        "polarity_total": polarity_total,
        "quote_verified_count": verified_count,
        "exact_contiguous_count": exact_contiguous_count,
        "quote_verified_rate": round(quote_verified_rate, 6),
        "evidence_form_counts": evidence_form_counts,
        "polarity_x_evidence_form": pol_x_ef,
        "dialogue_register_balance": {
            "pos_dialogue": pol_x_ef["positive"]["dialogue"],
            "neg_dialogue": pol_x_ef["negative"]["dialogue"],
        },
        "voice_source_counts": dict(voice_counts.most_common()),
        "polarity_x_voice_source": {
            pol: dict(cnt.most_common()) for pol, cnt in pol_x_voice.items()
        },
        "chapters_covered_count": len(chapter_counts),
        "chapter_counts": dict(chapter_counts),
        "topic_counts": dict(topic_counts.most_common()),
        "weak_topic_breakdown": weak_topic_breakdown,
        "origin_counts": dict(origin_counts.most_common()),
        "char_len_stats": _length_stats(char_lens),
        "cjk_len_stats": _length_stats(cjk_lens),
        "dedup_audit_passed": dedup_passed,
        "dedup_total_violations": dedup_violations,
        "eval_audit_passed": eval_passed,
        "eval_total_overlaps": eval_overlaps,
        "eval_suites_checked": eval_suites_checked,
    }


def evaluate_acceptance_gates(summary: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Evaluate all Branch-A Slot 2 acceptance gates against a `summarize_slot2_quotes` dict.
    """
    total = int(summary.get("total_quotes", 0))
    verified_rate = float(summary.get("quote_verified_rate", 0.0))
    exact_count = int(summary.get("exact_contiguous_count", 0))
    pol = summary.get("polarity_counts") or {}
    pos = int(pol.get("positive", 0))
    neg = int(pol.get("negative", 0))
    neu = int(pol.get("neutral_anchor", 0))
    pol_total = pos + neg

    dlg = summary.get("dialogue_register_balance") or {}
    pos_dlg = int(dlg.get("pos_dialogue", 0))
    neg_dlg = int(dlg.get("neg_dialogue", 0))

    wt_breakdown = summary.get("weak_topic_breakdown") or {}
    weak_topic_details: Dict[str, Any] = {}
    weak_topics_ok = True
    for key in WEAK_TOPIC_KEYS:
        stats = wt_breakdown.get(key) or {}
        wt_total = int(stats.get("total", 0))
        wt_pos = int(stats.get("positive", 0))
        wt_neg = int(stats.get("negative", 0))
        ok = wt_total >= 25 and wt_pos >= 5 and wt_neg >= 5
        weak_topics_ok = weak_topics_ok and ok
        weak_topic_details[key] = {
            "passed": ok,
            "total": wt_total,
            "positive": wt_pos,
            "negative": wt_neg,
            "requirement": "total >= 25 and positive >= 5 and negative >= 5",
        }

    dedup_ok = (
        summary.get("dedup_audit_passed") is True
        and int(summary.get("dedup_total_violations", 1)) == 0
    )
    eval_ok = (
        summary.get("eval_audit_passed") is True
        and int(summary.get("eval_total_overlaps", 1)) == 0
        and int(summary.get("eval_suites_checked") or 0) > 0
    )

    gates: Dict[str, Dict[str, Any]] = {
        "verbatim_verified_100pct": {
            "passed": total > 0 and verified_rate == 1.0 and exact_count == total,
            "actual": {
                "total": total,
                "quote_verified_rate": verified_rate,
                "exact_contiguous_count": exact_count,
            },
            "requirement": "total > 0 and quote_verified_rate == 1.0 and exact_contiguous_count == total",
        },
        "negative_count_range": {
            "passed": 60 <= neg <= 120,
            "actual": neg,
            "requirement": "60 <= negative <= 120",
        },
        "polarity_total_range": {
            "passed": 200 <= pol_total <= 400,
            "actual": pol_total,
            "requirement": "200 <= (positive + negative) <= 400",
        },
        "neutral_anchor_range": {
            "passed": 30 <= neu <= 50,
            "actual": neu,
            "requirement": "30 <= neutral_anchor <= 50",
        },
        "weak_topics_coverage": {
            "passed": weak_topics_ok,
            "actual": weak_topic_details,
            "requirement": "Every key in WEAK_TOPIC_KEYS has total >= 25, positive >= 5, negative >= 5",
        },
        "dialogue_register_balance": {
            "passed": pos_dlg >= 60 and neg_dlg >= 50,
            "actual": {"pos_dialogue": pos_dlg, "neg_dialogue": neg_dlg},
            "requirement": "pos_dialogue >= 60 and neg_dialogue >= 50",
        },
        "dedup_and_span_overlap_zero": {
            "passed": dedup_ok,
            "actual": {
                "dedup_audit_passed": summary.get("dedup_audit_passed"),
                "dedup_total_violations": summary.get("dedup_total_violations"),
            },
            "requirement": "dedup_audit.passed == True and total_violations == 0",
        },
        "eval_leakage_zero": {
            "passed": eval_ok,
            "actual": {
                "eval_audit_passed": summary.get("eval_audit_passed"),
                "eval_total_overlaps": summary.get("eval_total_overlaps"),
                "eval_suites_checked": summary.get("eval_suites_checked"),
            },
            "requirement": "eval_audit.passed == True and total_overlaps == 0 and suites_checked > 0",
        },
    }

    failed_gates = [name for name, info in gates.items() if not info["passed"]]
    return {
        "passed": len(failed_gates) == 0,
        "gates": gates,
        "failed_gates": failed_gates,
    }


def export_slot2_quotes_corpus(
    quotes: Sequence[Slot2AuthenticQuote],
    out_dir: str,
    *,
    summary: Mapping[str, Any],
    dedup_audit: Mapping[str, Any],
    eval_audit: Mapping[str, Any],
    version: str = "v2",
) -> Dict[str, str]:
    """
    Export Slot 2 Branch-A authentic quotes corpus and audit manifests under `out_dir`:
      - `quotes_expanded_<version>.jsonl` (UTF-8 JSONL for `slot2_cognition.py --quotes-jsonl`)
      - `corpus_manifest.json`
      - `audit_report.json`
    """
    os.makedirs(out_dir, exist_ok=True)
    jsonl_filename = f"quotes_expanded_{version}.jsonl"
    jsonl_path = os.path.join(out_dir, jsonl_filename)
    manifest_path = os.path.join(out_dir, "corpus_manifest.json")
    audit_path = os.path.join(out_dir, "audit_report.json")

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for quote in quotes:
            f.write(json.dumps(quote.to_dict(), ensure_ascii=False) + "\n")

    acceptance_gates = evaluate_acceptance_gates(summary)
    source_books = sorted({q.source_book for q in quotes if q.source_book})

    manifest = {
        "format": SLOT2_QUOTES_FORMAT_ID,
        "version": version,
        "zero_synthetic": True,
        "quotes_file": jsonl_filename,
        "audit_file": "audit_report.json",
        "source_books": source_books,
        "slot2_cognition_contract_fields": [
            "pair_id",
            "raw_quote",
            "polarity",
            "evidence_form",
            "voice_source",
            "value_axis",
        ],
        "summary": dict(summary),
        "acceptance_gates_passed": acceptance_gates["passed"],
        "failed_gates": acceptance_gates["failed_gates"],
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    audit_report = {
        "format": SLOT2_QUOTES_FORMAT_ID,
        "version": version,
        "acceptance_gates": acceptance_gates,
        "dedup_audit": dict(dedup_audit),
        "eval_audit": dict(eval_audit),
    }
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, ensure_ascii=False, indent=2)

    return {
        "quotes_jsonl": jsonl_path,
        "corpus_manifest": manifest_path,
        "audit_report": audit_path,
    }


def load_slot2_quotes_jsonl(jsonl_path: str) -> List[Slot2AuthenticQuote]:
    """Load and strictly validate a `quotes_expanded_*.jsonl` file."""
    if not os.path.isfile(jsonl_path):
        raise FileNotFoundError(f"Slot 2 quotes JSONL file not found: {jsonl_path}")
    quotes: List[Slot2AuthenticQuote] = []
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
            quotes.append(Slot2AuthenticQuote.from_dict(rec))
    return quotes


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build, audit, and export Slot 2 Branch-A authentic Little Prince quotes corpus."
    )
    parser.add_argument(
        "--book",
        default="pipeline/input/小王子/小王子.txt",
        help="Path to raw book text file (default: pipeline/input/小王子/小王子.txt).",
    )
    parser.add_argument(
        "--output_dir",
        default="pipeline/output/LittlePrince_slot2_branch_a_v2",
        help="Output directory for quotes_expanded_v2.jsonl, corpus_manifest.json, audit_report.json.",
    )
    parser.add_argument(
        "--modern_transfer",
        default="pipeline/input/modern_transfer_30.txt",
        help="Path to Cartridge modern_transfer_30.txt eval prompts.",
    )
    parser.add_argument(
        "--test_sentences",
        default="pipeline/input/test_sentences.txt",
        help="Path to Cartridge test_sentences.txt eval prompts.",
    )
    parser.add_argument(
        "--eval_snapshot_json",
        default=None,
        help="Optional path to JSON file mapping additional eval suite names to string lists.",
    )
    parser.add_argument(
        "--invoker_root",
        default=None,
        help="Optional path to upstream invoker repository root for live eval leakage scanning.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with non-zero status if any acceptance gate fails.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    from pipeline.miners.slot2_little_prince_v2 import build_little_prince_slot2_v2_quotes

    quotes = build_little_prince_slot2_v2_quotes(book_path=args.book)
    dedup_audit = audit_dedup_and_span_overlap(quotes)

    modern_path = args.modern_transfer if args.modern_transfer and os.path.isfile(args.modern_transfer) else None
    test_path = args.test_sentences if args.test_sentences and os.path.isfile(args.test_sentences) else None
    eval_suites = load_eval_suites(
        modern_transfer_path=modern_path,
        test_sentences_path=test_path,
        eval_snapshot_json=args.eval_snapshot_json,
        invoker_root=args.invoker_root,
    )
    eval_audit = audit_eval_leakage(quotes, eval_suites)

    summary = summarize_slot2_quotes(quotes, dedup_audit=dedup_audit, eval_audit=eval_audit)
    gates = evaluate_acceptance_gates(summary)
    paths = export_slot2_quotes_corpus(
        quotes,
        args.output_dir,
        summary=summary,
        dedup_audit=dedup_audit,
        eval_audit=eval_audit,
        version="v2",
    )

    print(
        json.dumps(
            {
                "exported": paths,
                "summary": summary,
                "acceptance_gates_passed": gates["passed"],
                "failed_gates": gates["failed_gates"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if args.strict and not gates["passed"]:
        return 1
    return 0


__all__ = [
    "BookTextIndex",
    "LEGAL_EVIDENCE_FORMS",
    "LEGAL_POLARITIES",
    "LocatedQuote",
    "SLOT2_QUOTES_FORMAT_ID",
    "Slot2AuthenticQuote",
    "WEAK_TOPIC_KEYS",
    "audit_dedup_and_span_overlap",
    "audit_eval_leakage",
    "bigram_jaccard",
    "char_bigrams",
    "char_ngrams",
    "collapse_line_wrap_whitespace",
    "compact_alnum_cjk",
    "count_cjk",
    "evaluate_acceptance_gates",
    "export_slot2_quotes_corpus",
    "load_eval_suites",
    "load_slot2_quotes_jsonl",
    "main",
    "summarize_slot2_quotes",
]


if __name__ == "__main__":
    sys.exit(main())
