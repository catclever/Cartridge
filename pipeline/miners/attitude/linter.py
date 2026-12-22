"""
Slot 3 (`Attitude`: Route 1 Whole-Book Dual-Pole Data Layer) Deterministic Data Linter &
Quote Grounding Auditor (`pipeline/miners/attitude/linter.py`).

Enforces:
  1. `VERBATIM_QUOTE_UNGROUNDED` (error) & `VERBATIM_FIDELITY_VIOLATION` (error):
     strict verbatim grounding of `raw_quote` in `book_text` and lexical fidelity of
     `persona_reply` against `raw_quote` (<= 45% novel content, <= 1.35x length expansion).
  2. `MARKDOWN_SHELL_FORBIDDEN` (error): zero Markdown headings, bullet lists, or numbered
     outlines in `scene`, `persona_reply`, and optional `base_reply`.
  3. `FOURTH_WALL_OR_INTERVIEW_PROMPT` (hard_warning): rejects meta-interview framing.
  4. `SCENE_SPOILER_LEAKAGE` (hard_warning): prevents copying punchlines/metaphors from
     `persona_reply` into `scene` (which collapses downstream `delta_y`).
  5. `EMPTY_OR_IDENTICAL_PAIR` (error), `DUPLICATE_PAIR_ID` (error),
     `LENGTH_OUT_OF_RANGE` (warning), `DUPLICATE_PAIR` (warning).
  6. `DATASET_BALANCE_ADVISORY` (warning) & `D_OFF_EVAL_OVERLAP` (error).
"""

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from pipeline.miners.attitude.d_off_bank import (
    D_OFF_BANK_ID,
    get_d_off_objective_prompts,
)
from pipeline.miners.attitude.schema import (
    LEGAL_EVIDENCE_FORMS,
    LEGAL_POLARITIES,
    LEGAL_SOURCE_TYPES,
    AttitudeSceneReplyPack,
    SceneReplyPair,
)

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_COMPACT_KEEP_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbfA-Za-z0-9]+")
_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_ELLIPSIS_SPLIT_RE = re.compile(r"(?:……|…|\.{3,})")
_CLAUSE_SPLIT_RE = re.compile(r"[。！？!?;；\n\"'“”‘’「」『』]+")

_MARKDOWN_HEADING_RE = re.compile(r"^\s*#{1,6}(?:\s+|$)")
_MARKDOWN_BULLET_RE = re.compile(r"^\s*(?:[-*•]\s+|•\s*)")
_MARKDOWN_NUMBERED_RE = re.compile(r"^\s*\d+(?:[.)]\s+|、\s*)")

FOURTH_WALL_INTERVIEW_PATTERNS: Tuple[re.Pattern[str], ...] = (
    # ZH meta-interview / fourth-wall framing
    re.compile(r"请问角色"),
    re.compile(r"作为[^\n。！？?!]{0,14}(?:怎么看|如何看|你会怎么|你怎么评价|你如何评价|请谈谈|请评价)"),
    re.compile(r"你(?:如何|怎么)评价"),
    re.compile(r"请分点"),
    re.compile(r"分点(?:说明|阐述|回答|分析|列举)"),
    re.compile(r"从角色的角度"),
    re.compile(r"以[^\n。！？?!]{1,10}的身份(?:回答|谈谈|评价)"),
    re.compile(r"谈谈你的(?:哲学|价值观|主题)"),
    re.compile(r"请(?:分析|总结|阐述)[^\n。！？?!]{0,10}(?:主题|哲学|价值观)"),
    # EN meta-interview / fourth-wall framing
    re.compile(r"\bas\s+the\s+(?:character|protagonist|narrator)\b", flags=re.IGNORECASE),
    re.compile(r"\bhow\s+do\s+you\s+view\s+the\s+theme\b", flags=re.IGNORECASE),
    re.compile(r"\bexplain\s+your\s+philosophy\b", flags=re.IGNORECASE),
    re.compile(r"\bwhat\s+is\s+your\s+(?:worldview|philosophy|moral\s+framework)\b", flags=re.IGNORECASE),
    re.compile(r"\bin\s+character\s+as\b", flags=re.IGNORECASE),
    re.compile(r"\blist\s+(?:three|four|five|\d+|your\s+key)\s+points\b", flags=re.IGNORECASE),
    re.compile(r"\bplease\s+(?:analyze|explain|summarize)\s+the\s+theme\b", flags=re.IGNORECASE),
)

_EN_STOPWORDS: frozenset = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "if",
        "then",
        "else",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "by",
        "from",
        "as",
        "into",
        "over",
        "under",
        "about",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "will",
        "would",
        "shall",
        "should",
        "can",
        "could",
        "may",
        "might",
        "must",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "i",
        "me",
        "my",
        "mine",
        "you",
        "your",
        "yours",
        "he",
        "him",
        "his",
        "she",
        "her",
        "hers",
        "we",
        "us",
        "our",
        "they",
        "them",
        "their",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "when",
        "where",
        "not",
        "no",
        "nor",
        "so",
        "very",
        "just",
        "too",
        "also",
        "only",
        "there",
        "here",
        "than",
        "all",
        "any",
        "some",
        "one",
        "out",
        "up",
        "down",
    }
)

_QUOTE_TRANSLATE = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "„": '"',
        "‟": '"',
        "「": '"',
        "」": '"',
        "『": '"',
        "』": '"',
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "—": "-",
        "–": "-",
        "－": "-",
        "\u3000": " ",
        "，": ",",
        "。": ".",
        "！": "!",
        "？": "?",
        "；": ";",
        "：": ":",
        "（": "(",
        "）": ")",
    }
)


def _normalize_for_grounding(text: str) -> str:
    raw = str(text or "").translate(_QUOTE_TRANSLATE)
    raw = re.sub(r"…+", "...", raw)
    raw = re.sub(r"\.{3,}", "...", raw)
    raw = re.sub(r"\s+", " ", raw).strip().lower()
    return raw


def _compact_alnum_cjk(text: str) -> str:
    return "".join(_COMPACT_KEEP_RE.findall(str(text or ""))).lower()


def _cjk_only(text: str) -> str:
    return "".join(_CJK_CHAR_RE.findall(str(text or "")))


def _strip_outer_quotes(text: str) -> str:
    s = str(text or "").strip()
    while len(s) >= 2 and s[0] in "\"'“”‘’「」『』" and s[-1] in "\"'“”‘’「」『』":
        s = s[1:-1].strip()
    return s


def _best_ordered_segment_coverage(
    segments: Sequence[str],
    compact_book: str,
    *,
    max_span: int,
    min_seg_cjk: int,
    min_seg_ascii: int,
) -> Tuple[int, int, int]:
    """
    Find the maximum total compact chars matched monotonically across `segments` inside
    a local window `max_span` of `compact_book`.
    Returns `(best_matched_chars, best_matched_segments, total_chars)`.
    """
    valid_segs: List[str] = []
    total_chars = 0
    for seg in segments:
        c = _compact_alnum_cjk(seg)
        if not c:
            continue
        total_chars += len(c)
        cjk_n = len(_CJK_CHAR_RE.findall(c))
        if (cjk_n > 0 and len(c) >= min_seg_cjk) or (cjk_n == 0 and len(c) >= min_seg_ascii):
            valid_segs.append(c)

    if not valid_segs or total_chars == 0:
        return 0, 0, total_chars

    best_chars = 0
    best_count = 0

    for anchor_idx, anchor_seg in enumerate(valid_segs):
        pos = compact_book.find(anchor_seg)
        # Bound start-position search for pathological repeated short clauses
        probes = 0
        while pos != -1 and probes < 25:
            probes += 1
            cur_end = pos + len(anchor_seg)
            matched_chars = len(anchor_seg)
            matched_count = 1
            for next_seg in valid_segs[anchor_idx + 1 :]:
                limit_end = min(len(compact_book), pos + max_span)
                nxt = compact_book.find(next_seg, cur_end, limit_end)
                if nxt != -1:
                    matched_chars += len(next_seg)
                    matched_count += 1
                    cur_end = nxt + len(next_seg)
            if (matched_chars > best_chars) or (
                matched_chars == best_chars and matched_count > best_count
            ):
                best_chars = matched_chars
                best_count = matched_count
                if best_chars == total_chars:
                    return best_chars, best_count, total_chars
            pos = compact_book.find(anchor_seg, pos + 1)

    return best_chars, best_count, total_chars


def verify_quote_in_book(raw_quote: str, book_text: str) -> Tuple[bool, float]:
    """
    Deterministically verify whether `raw_quote` grounds verbatim in `book_text`.

    Handles smart/straight quote differences, whitespace/newline wrapping, fullwidth
    punctuation normalization, ellipsis splits (`……` / `...`), and inline dialogue-tag
    omissions while rejecting hallucinated text or scattered coincidental words.

    Returns `(is_grounded, confidence_score_in_0_1)`.
    """
    stripped_q = _strip_outer_quotes(raw_quote)
    raw_book = str(book_text or "")
    if not stripped_q or not raw_book.strip():
        return False, 0.0

    norm_q = _normalize_for_grounding(stripped_q)
    norm_book = _normalize_for_grounding(raw_book)
    compact_q = _compact_alnum_cjk(stripped_q)
    compact_book = _compact_alnum_cjk(raw_book)

    if len(compact_q) < 2 or not compact_book:
        return False, 0.0

    # 1. Exact normalized substring match
    if norm_q and norm_q in norm_book:
        return True, 1.0

    # 2. Punctuation / whitespace / quote-style invariant exact match
    if compact_q in compact_book:
        return True, 0.98

    best_cov = 0.0
    is_cjk = bool(_CJK_CHAR_RE.search(compact_q))
    min_matched_total = 4 if (is_cjk and len(compact_q) < 6) else (6 if is_cjk else 10)

    # 3. Ellipsis split (`……` / `…` / `...`)
    if _ELLIPSIS_SPLIT_RE.search(stripped_q):
        ell_parts = [p.strip() for p in _ELLIPSIS_SPLIT_RE.split(stripped_q) if p.strip()]
        if len(ell_parts) >= 2:
            m_chars, m_cnt, tot_chars = _best_ordered_segment_coverage(
                ell_parts,
                compact_book,
                max_span=max(len(compact_q) * 6, 2000),
                min_seg_cjk=3,
                min_seg_ascii=6,
            )
            if tot_chars > 0:
                cov = m_chars / float(tot_chars)
                best_cov = max(best_cov, cov)
                if cov >= 0.85 and m_cnt >= 2 and m_chars >= min_matched_total:
                    return True, round(min(0.95, cov * 0.95), 4)

    # 4. Clause split (e.g. omitted middle dialogue attribution tag or minor punctuation split)
    clause_parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(stripped_q) if p.strip()]
    if len(clause_parts) >= 2:
        m_chars, m_cnt, tot_chars = _best_ordered_segment_coverage(
            clause_parts,
            compact_book,
            max_span=max(len(compact_q) * 4, 800),
            min_seg_cjk=3,
            min_seg_ascii=6,
        )
        if tot_chars > 0:
            cov = m_chars / float(tot_chars)
            best_cov = max(best_cov, cov)
            if cov >= 0.80 and m_chars >= min_matched_total:
                return True, round(min(0.92, cov * 0.92), 4)

    return False, round(best_cov, 4)


def compute_verbatim_fidelity(raw_quote: str, persona_reply: str) -> Dict[str, float]:
    """
    Measure lexical fidelity of `persona_reply` relative to `raw_quote`.

    Returns:
      - `novel_ratio`: fraction of compact characters in `persona_reply` NOT aligned to `raw_quote`
      - `length_ratio`: `len(compact(persona_reply)) / max(1, len(compact(raw_quote)))`
      - `matched_chars`, `quote_len`, `reply_len`
    """
    q_comp = _compact_alnum_cjk(raw_quote)
    r_comp = _compact_alnum_cjk(persona_reply)
    if not q_comp or not r_comp:
        return {
            "novel_ratio": 1.0,
            "length_ratio": float(len(r_comp)) / float(max(1, len(q_comp))),
            "matched_chars": 0.0,
            "quote_len": float(len(q_comp)),
            "reply_len": float(len(r_comp)),
        }

    matcher = SequenceMatcher(None, q_comp, r_comp, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    novel_ratio = 1.0 - (matched / float(max(1, len(r_comp))))
    length_ratio = len(r_comp) / float(max(1, len(q_comp)))
    return {
        "novel_ratio": round(max(0.0, novel_ratio), 4),
        "length_ratio": round(length_ratio, 4),
        "matched_chars": float(matched),
        "quote_len": float(len(q_comp)),
        "reply_len": float(len(r_comp)),
    }


def _find_markdown_shell_line(text: str) -> Optional[Tuple[int, str]]:
    for line_idx, line in enumerate(str(text or "").splitlines(), start=1):
        if (
            _MARKDOWN_HEADING_RE.match(line)
            or _MARKDOWN_BULLET_RE.match(line)
            or _MARKDOWN_NUMBERED_RE.match(line)
        ):
            return line_idx, line.strip()
    return None


def _find_fourth_wall_match(text: str) -> Optional[str]:
    raw = str(text or "")
    for pat in FOURTH_WALL_INTERVIEW_PATTERNS:
        m = pat.search(raw)
        if m is not None:
            return m.group(0)
    return None


def _longest_common_contiguous_str(a: str, b: str) -> str:
    if not a or not b:
        return ""
    m, n = len(a), len(b)
    dp = [0] * (n + 1)
    best_len = 0
    best_end = 0
    for i in range(1, m + 1):
        new_dp = [0] * (n + 1)
        ca = a[i - 1]
        for j in range(1, n + 1):
            if ca == b[j - 1]:
                val = dp[j - 1] + 1
                new_dp[j] = val
                if val > best_len:
                    best_len = val
                    best_end = i
        dp = new_dp
    return a[best_end - best_len : best_end]


def _longest_common_contiguous_tokens(a: Sequence[str], b: Sequence[str]) -> List[str]:
    if not a or not b:
        return []
    m, n = len(a), len(b)
    dp = [0] * (n + 1)
    best_len = 0
    best_end = 0
    for i in range(1, m + 1):
        new_dp = [0] * (n + 1)
        ta = a[i - 1]
        for j in range(1, n + 1):
            if ta == b[j - 1]:
                val = dp[j - 1] + 1
                new_dp[j] = val
                if val > best_len:
                    best_len = val
                    best_end = i
        dp = new_dp
    return list(a[best_end - best_len : best_end])


def find_scene_spoiler_leakage(
    scene: str,
    persona_reply: str,
    *,
    min_cjk_chars: int = 7,
    min_en_content_words: int = 4,
) -> Optional[str]:
    """
    Detect non-trivial verbatim phrase copying from `persona_reply` into `scene`
    (longest common contiguous CJK substring >= `min_cjk_chars` or >= `min_en_content_words`
    non-stopword English words). Returns the leaked phrase or `None`.
    """
    sc_cjk = _cjk_only(scene)
    rp_cjk = _cjk_only(persona_reply)
    if len(sc_cjk) >= min_cjk_chars and len(rp_cjk) >= min_cjk_chars:
        lcs_cjk = _longest_common_contiguous_str(sc_cjk, rp_cjk)
        if len(lcs_cjk) >= min_cjk_chars:
            return lcs_cjk

    sc_words = [
        w.lower()
        for w in _ASCII_WORD_RE.findall(str(scene or ""))
        if len(w) >= 2 and w.lower() not in _EN_STOPWORDS
    ]
    rp_words = [
        w.lower()
        for w in _ASCII_WORD_RE.findall(str(persona_reply or ""))
        if len(w) >= 2 and w.lower() not in _EN_STOPWORDS
    ]
    if len(sc_words) >= min_en_content_words and len(rp_words) >= min_en_content_words:
        lcs_toks = _longest_common_contiguous_tokens(sc_words, rp_words)
        if len(lcs_toks) >= min_en_content_words:
            return " ".join(lcs_toks)

    return None


def _char_bigrams(s: str) -> Set[str]:
    if not s:
        return set()
    if len(s) < 2:
        return {s}
    return {s[i : i + 2] for i in range(len(s) - 1)}


def is_near_duplicate_text(text_a: str, text_b: str, *, jaccard_threshold: float = 0.85) -> bool:
    comp_a = _compact_alnum_cjk(text_a)
    comp_b = _compact_alnum_cjk(text_b)
    if not comp_a or not comp_b:
        return False
    if comp_a == comp_b:
        return True
    if min(len(comp_a), len(comp_b)) < 8:
        return False
    bg_a = _char_bigrams(comp_a)
    bg_b = _char_bigrams(comp_b)
    union = len(bg_a | bg_b)
    if union == 0:
        return False
    return (len(bg_a & bg_b) / float(union)) >= float(jaccard_threshold)


def _check_text_length_issue(text: str, field_name: str) -> Optional[str]:
    raw = str(text or "").strip()
    if not raw:
        return None
    cjk_len = len(_CJK_CHAR_RE.findall(raw))
    if cjk_len > 0 and cjk_len >= len(raw) * 0.25:
        if cjk_len < 6:
            return f"{field_name} has only {cjk_len} CJK chars (min 6)."
        if cjk_len > 480:
            return f"{field_name} has {cjk_len} CJK chars (max 480)."
        return None

    ascii_len = len(re.sub(r"\s+", "", raw))
    word_count = len(_ASCII_WORD_RE.findall(raw))
    if ascii_len < 12:
        return f"{field_name} has only {ascii_len} non-space ASCII chars (min 12)."
    if word_count > 240:
        return f"{field_name} has {word_count} words (max 240)."
    return None


class AttitudeLintIssue(dict):
    """JSON-serializable diagnostic item supporting both dict-key and attribute access."""

    def __init__(
        self,
        code: str,
        severity: str,
        message: str,
        pair_id: Optional[str] = None,
        **extra: Any,
    ) -> None:
        super().__init__(
            code=str(code),
            severity=str(severity),
            pair_id=pair_id,
            message=str(message),
            **extra,
        )

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


@dataclass
class AttitudeLintReport:
    """Structured audit report produced by `AttitudeDataLinter`."""

    passed: bool
    strict: bool = False
    errors: List[AttitudeLintIssue] = field(default_factory=list)
    hard_warnings: List[AttitudeLintIssue] = field(default_factory=list)
    warnings: List[AttitudeLintIssue] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "strict": bool(self.strict),
            "num_errors": len(self.errors),
            "num_hard_warnings": len(self.hard_warnings),
            "num_warnings": len(self.warnings),
            "stats": dict(self.stats),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "strict": bool(self.strict),
            "errors": [dict(x) for x in self.errors],
            "hard_warnings": [dict(x) for x in self.hard_warnings],
            "warnings": [dict(x) for x in self.warnings],
            "stats": dict(self.stats),
        }


class AttitudeDataLinter:
    """
    Deterministic quality, verbatim grounding, Markdown-shell purity, anti-spoiler,
    duplicate, balance, and `D_off` eval-isolation auditor for Slot 3 `Attitude` packs.
    """

    def __init__(
        self,
        *,
        max_novel_ratio: float = 0.45,
        max_length_expansion: float = 1.35,
        min_positive_advisory: int = 15,
    ) -> None:
        self.max_novel_ratio = float(max_novel_ratio)
        self.max_length_expansion = float(max_length_expansion)
        self.min_positive_advisory = int(min_positive_advisory)

    def lint_pack(
        self,
        pack: AttitudeSceneReplyPack,
        *,
        book_text: Optional[str] = None,
        strict: bool = False,
        forbidden_eval_texts: Optional[Sequence[str]] = None,
    ) -> AttitudeLintReport:
        if not isinstance(pack, AttitudeSceneReplyPack):
            raise TypeError(f"Expected AttitudeSceneReplyPack, got {type(pack).__name__}.")

        errors: List[AttitudeLintIssue] = []
        hard_warnings: List[AttitudeLintIssue] = []
        warnings: List[AttitudeLintIssue] = []

        seen_ids: Set[str] = set()
        seen_replies: List[Tuple[str, str]] = []
        verified_count = 0

        for pair in pack.pairs:
            pid = pair.pair_id
            if pid in seen_ids:
                errors.append(
                    AttitudeLintIssue(
                        code="DUPLICATE_PAIR_ID",
                        severity="error",
                        pair_id=pid,
                        message=f"Duplicate pair_id '{pid}' in pack.",
                    )
                )
            seen_ids.add(pid)

            # Rule 5a: EMPTY_OR_IDENTICAL_PAIR (error)
            sc_norm = _compact_alnum_cjk(pair.scene)
            rp_norm = _compact_alnum_cjk(pair.persona_reply)
            if not pair.scene.strip() or not pair.persona_reply.strip() or (sc_norm and sc_norm == rp_norm):
                errors.append(
                    AttitudeLintIssue(
                        code="EMPTY_OR_IDENTICAL_PAIR",
                        severity="error",
                        pair_id=pid,
                        message="scene and persona_reply must be non-empty and distinct.",
                    )
                )

            # Rule 1: VERBATIM_QUOTE_UNGROUNDED & VERBATIM_FIDELITY_VIOLATION (error)
            if pair.source_type == "route1_book_reverse":
                if book_text is not None:
                    if not pair.raw_quote.strip():
                        errors.append(
                            AttitudeLintIssue(
                                code="VERBATIM_QUOTE_UNGROUNDED",
                                severity="error",
                                pair_id=pid,
                                message="route1_book_reverse pair is missing raw_quote for book grounding.",
                            )
                        )
                    else:
                        ok_ground, g_score = verify_quote_in_book(pair.raw_quote, book_text)
                        if ok_ground:
                            verified_count += 1
                        else:
                            errors.append(
                                AttitudeLintIssue(
                                    code="VERBATIM_QUOTE_UNGROUNDED",
                                    severity="error",
                                    pair_id=pid,
                                    message=(
                                        f"raw_quote failed verbatim grounding in book_text "
                                        f"(score={g_score:.2f}): {pair.raw_quote[:60]!r}."
                                    ),
                                    grounding_score=g_score,
                                )
                            )

                if pair.raw_quote.strip():
                    fid = compute_verbatim_fidelity(pair.raw_quote, pair.persona_reply)
                    if (
                        fid["novel_ratio"] > self.max_novel_ratio
                        or fid["length_ratio"] > self.max_length_expansion
                    ):
                        errors.append(
                            AttitudeLintIssue(
                                code="VERBATIM_FIDELITY_VIOLATION",
                                severity="error",
                                pair_id=pid,
                                message=(
                                    f"persona_reply diverged from raw_quote "
                                    f"(novel_ratio={fid['novel_ratio']:.2f} > {self.max_novel_ratio:.2f} "
                                    f"or length_ratio={fid['length_ratio']:.2f} > {self.max_length_expansion:.2f})."
                                ),
                                **fid,
                            )
                        )

            # Rule 2: MARKDOWN_SHELL_FORBIDDEN (error)
            fields_to_check: List[Tuple[str, str]] = [
                ("scene", pair.scene),
                ("persona_reply", pair.persona_reply),
            ]
            if pair.base_reply:
                fields_to_check.append(("base_reply", pair.base_reply))
            for fname, fval in fields_to_check:
                md_hit = _find_markdown_shell_line(fval)
                if md_hit is not None:
                    line_no, snippet = md_hit
                    errors.append(
                        AttitudeLintIssue(
                            code="MARKDOWN_SHELL_FORBIDDEN",
                            severity="error",
                            pair_id=pid,
                            field=fname,
                            line=line_no,
                            message=(
                                f"Field '{fname}' line {line_no} contains forbidden Markdown "
                                f"heading/list/outline syntax: {snippet[:48]!r}."
                            ),
                        )
                    )

            # Rule 3: FOURTH_WALL_OR_INTERVIEW_PROMPT (hard_warning)
            fw_hit = _find_fourth_wall_match(pair.scene) or _find_fourth_wall_match(pair.persona_reply)
            if fw_hit is not None:
                hw = AttitudeLintIssue(
                    code="FOURTH_WALL_OR_INTERVIEW_PROMPT",
                    severity="hard_warning",
                    pair_id=pid,
                    phrase=fw_hit,
                    message=(
                        f"Detected fourth-wall / meta-interview framing '{fw_hit}'; "
                        "use direct 2nd-person face-to-face spoken prose."
                    ),
                )
                hard_warnings.append(hw)
                warnings.append(hw)

            # Rule 4: SCENE_SPOILER_LEAKAGE (hard_warning)
            if sc_norm and rp_norm and sc_norm != rp_norm:
                leaked = find_scene_spoiler_leakage(pair.scene, pair.persona_reply)
                if leaked is not None:
                    hw_leak = AttitudeLintIssue(
                        code="SCENE_SPOILER_LEAKAGE",
                        severity="hard_warning",
                        pair_id=pid,
                        leaked_phrase=leaked,
                        message=(
                            f"scene leaks verbatim phrase from persona_reply ({leaked!r}), "
                            "risking delta_y collapse."
                        ),
                    )
                    hard_warnings.append(hw_leak)
                    warnings.append(hw_leak)

            # Rule 5b: LENGTH_OUT_OF_RANGE (warning)
            for fname, fval in (("scene", pair.scene), ("persona_reply", pair.persona_reply)):
                len_msg = _check_text_length_issue(fval, fname)
                if len_msg is not None:
                    warnings.append(
                        AttitudeLintIssue(
                            code="LENGTH_OUT_OF_RANGE",
                            severity="warning",
                            pair_id=pid,
                            field=fname,
                            message=len_msg,
                        )
                    )

            # Rule 5c: DUPLICATE_PAIR (warning)
            for prev_id, prev_reply in seen_replies:
                if is_near_duplicate_text(pair.persona_reply, prev_reply):
                    warnings.append(
                        AttitudeLintIssue(
                            code="DUPLICATE_PAIR",
                            severity="warning",
                            pair_id=pid,
                            other_pair_id=prev_id,
                            message=(
                                f"persona_reply is a near-duplicate of pair '{prev_id}'."
                            ),
                        )
                    )
                    break
            seen_replies.append((pid, pair.persona_reply))

        # Rule 6a: DATASET_BALANCE_ADVISORY (warning)
        pol_counts = pack.polarity_counts()
        if pol_counts.get("positive", 0) < self.min_positive_advisory:
            warnings.append(
                AttitudeLintIssue(
                    code="DATASET_BALANCE_ADVISORY",
                    severity="warning",
                    pair_id=None,
                    message=(
                        f"Only {pol_counts.get('positive', 0)} positive pairs "
                        f"(recommended >= {self.min_positive_advisory})."
                    ),
                    polarity_counts=dict(pol_counts),
                )
            )
        if pol_counts.get("neutral_anchor", 0) == 0:
            warnings.append(
                AttitudeLintIssue(
                    code="DATASET_BALANCE_ADVISORY",
                    severity="warning",
                    pair_id=None,
                    message=(
                        "Pack contains 0 neutral_anchor pairs (recommended >= 1 to anchor "
                        "Otsu low-mode and format_axis_dst)."
                    ),
                    polarity_counts=dict(pol_counts),
                )
            )

        # Rule 6b: D_off bank & forbidden_eval_texts isolation check
        if forbidden_eval_texts:
            forbidden_norms = [
                (_compact_alnum_cjk(t), str(t).strip())
                for t in forbidden_eval_texts
                if _compact_alnum_cjk(t)
            ]
            forbidden_set = {fn for fn, _ in forbidden_norms}
            if pack.d_off_bank_ref in (f"builtin:{D_OFF_BANK_ID}", D_OFF_BANK_ID):
                eff_lang = pack.language if pack.language in ("zh", "en") else "both"
                for d_item in get_d_off_objective_prompts(language=eff_lang):
                    d_norm = _compact_alnum_cjk(d_item["prompt"])
                    if d_norm in forbidden_set:
                        errors.append(
                            AttitudeLintIssue(
                                code="D_OFF_EVAL_OVERLAP",
                                severity="error",
                                pair_id=d_item["id"],
                                message=(
                                    f"D_off prompt '{d_item['id']}' overlaps with forbidden eval text."
                                ),
                            )
                        )
            for pair in pack.pairs:
                sc_c = _compact_alnum_cjk(pair.scene)
                if sc_c in forbidden_set:
                    errors.append(
                        AttitudeLintIssue(
                            code="D_OFF_EVAL_OVERLAP",
                            severity="error",
                            pair_id=pair.pair_id,
                            message=(
                                f"Pair '{pair.pair_id}' scene duplicates a forbidden evaluation prompt."
                            ),
                        )
                    )

        stats: Dict[str, Any] = {
            "num_pairs": len(pack.pairs),
            "polarity_counts": pol_counts,
            "evidence_form_counts": pack.evidence_form_counts(),
            "source_type_counts": pack.source_type_counts(),
            "verified_quotes_checked": verified_count if book_text is not None else None,
            "num_errors": len(errors),
            "num_hard_warnings": len(hard_warnings),
            "num_warnings": len(warnings),
        }

        if strict:
            passed = len(errors) == 0 and len(hard_warnings) == 0 and len(warnings) == 0
        else:
            passed = len(errors) == 0

        return AttitudeLintReport(
            passed=passed,
            strict=bool(strict),
            errors=errors,
            hard_warnings=hard_warnings,
            warnings=warnings,
            stats=stats,
        )


def lint_attitude_pack(
    pack: AttitudeSceneReplyPack,
    *,
    book_text: Optional[str] = None,
    strict: bool = False,
    forbidden_eval_texts: Optional[Sequence[str]] = None,
) -> AttitudeLintReport:
    """Convenience wrapper around `AttitudeDataLinter().lint_pack(...)`."""
    return AttitudeDataLinter().lint_pack(
        pack,
        book_text=book_text,
        strict=strict,
        forbidden_eval_texts=forbidden_eval_texts,
    )


__all__ = [
    "FOURTH_WALL_INTERVIEW_PATTERNS",
    "AttitudeDataLinter",
    "AttitudeLintIssue",
    "AttitudeLintReport",
    "compute_verbatim_fidelity",
    "find_scene_spoiler_leakage",
    "is_near_duplicate_text",
    "lint_attitude_pack",
    "verify_quote_in_book",
]
