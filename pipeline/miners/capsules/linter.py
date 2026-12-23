"""
Slot 4 (`Concepts v2`) Deterministic Capsule Data Linter (`pipeline/miners/capsules/linter.py`).

Enforces prose purity (no Markdown lists/headings for `Gearbox P_prose`), distinctive titles,
reverse hindsight-patch detection, Pink-Elephant negative-epistemic spoiler rejection, token
budget tiers (`20..110..180`), `AutoTermIndex`-mirrored 1-hop closure & stage monotonicity,
and `perspective_topic_key` objective/subjective pairing integrity.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from pipeline.miners.capsules.schema import (
    CAPSULE_TOKEN_HARD_CAP,
    CAPSULE_TOKEN_MIN_FLOOR,
    CAPSULE_TOKEN_SOFT_CAP,
    FORBIDDEN_MANUAL_TRIGGER_FIELDS,
    GENERIC_FRAGMENT_TITLES,
    HINDSIGHT_REVERSE_PATCH_PATTERNS,
    LEGAL_GRANULARITIES,
    LEGAL_SOURCE_PACKS,
    SUBJECTIVE_PINK_ELEPHANT_PATTERNS,
    AtomicCapsuleSpec,
    ConceptCapsulePack,
    _CJK_IDEOGRAPH_RE,
    _MARKDOWN_LIST_LINE_RE,
    _TITLE_DELIM_CHARS,
    _TITLE_SPLIT_RE,
    _contains_term,
    _find_fourth_wall_match,
    _is_non_empty_forbidden_value,
    _mask_term,
    _normalize_exclude_aliases,
    estimate_capsule_tokens,
)


class CapsuleLintIssue(dict):
    """JSON-serializable diagnostic item supporting both dict-key and attribute access."""

    def __init__(
        self,
        code: str,
        severity: str,
        message: str,
        capsule_id: Optional[str] = None,
        **extra: Any,
    ) -> None:
        super().__init__(
            code=str(code),
            severity=str(severity),
            capsule_id=capsule_id,
            message=str(message),
            **extra,
        )

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


@dataclass
class CapsuleLintReport:
    """Structured audit report produced by `CapsuleDataLinter`."""

    passed: bool
    strict: bool = False
    errors: List[CapsuleLintIssue] = field(default_factory=list)
    warnings: List[CapsuleLintIssue] = field(default_factory=list)
    advisories: List[CapsuleLintIssue] = field(default_factory=list)
    hard_warnings: List[CapsuleLintIssue] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)
    one_hop_edges: List[Dict[str, Any]] = field(default_factory=list)
    dangling_references: List[Dict[str, Any]] = field(default_factory=list)
    perspective_pairs: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "strict": bool(self.strict),
            "num_errors": len(self.errors),
            "num_hard_warnings": len(self.hard_warnings),
            "num_warnings": len(self.warnings),
            "num_advisories": len(self.advisories),
            "num_one_hop_edges": len(self.one_hop_edges),
            "num_dangling_references": len(self.dangling_references),
            "num_perspective_topics": len(self.perspective_pairs),
            "stats": dict(self.stats),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "strict": bool(self.strict),
            "errors": [dict(x) for x in self.errors],
            "hard_warnings": [dict(x) for x in self.hard_warnings],
            "warnings": [dict(x) for x in self.warnings],
            "advisories": [dict(x) for x in self.advisories],
            "stats": dict(self.stats),
            "one_hop_edges": [dict(x) for x in self.one_hop_edges],
            "dangling_references": [dict(x) for x in self.dangling_references],
            "perspective_pairs": dict(self.perspective_pairs),
        }


_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")
_LATIN_WORD_ANCHOR_RE = re.compile(r"[A-Za-z0-9]+")
_ANCHOR_CONNECTOR_CHARS = frozenset("的与和之在了着得地为对把被向从到及并而")
_ANCHOR_CONNECTOR_SPLIT_RE = re.compile(r"[的与和之在了着得地为对把被向从到及并而]+")
_ANCHOR_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "in",
        "on",
        "at",
        "for",
        "to",
        "with",
        "and",
        "or",
        "by",
        "as",
        "from",
        "is",
        "are",
        "was",
        "were",
        "be",
        "it",
        "its",
        "he",
        "she",
        "his",
        "her",
        "they",
        "their",
        "this",
        "that",
        "into",
        "over",
        "under",
    }
)


def _normalize_title_key(title: str) -> str:
    return re.sub(r"[·•・\-—_\s：:（）()【】\[\]、,，.。]+", "", str(title or "").strip()).lower()


def _extract_split_subterms(title: str) -> List[str]:
    parts = [p.strip() for p in _TITLE_SPLIT_RE.split(str(title or "").strip()) if p.strip()]
    out: List[str] = []
    seen: Set[str] = set()
    for p in parts:
        if len(p) >= 3 and p.lower() not in GENERIC_FRAGMENT_TITLES and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _extract_objective_anchor_terms(title: str) -> List[str]:
    """
    Extract distinctive anchor terms (len >= 2, non-stopword) from an objective capsule's
    `title` so `AutoTermIndex` can co-retrieve paired subjective overrides into `pool_ids`.
    """
    raw = str(title or "").strip()
    if not raw:
        return []
    anchors: List[str] = []
    seen: Set[str] = set()

    def _add(cand: str) -> None:
        c = str(cand or "").strip()
        if len(c) < 2:
            return
        low = c.lower()
        if low in GENERIC_FRAGMENT_TITLES or low in _ANCHOR_STOPWORDS:
            return
        if all(ch in _ANCHOR_CONNECTOR_CHARS for ch in c):
            return
        if c not in seen:
            seen.add(c)
            anchors.append(c)

    _add(raw)

    for seg in _TITLE_SPLIT_RE.split(raw):
        _add(seg)

    for run in _CJK_RUN_RE.findall(raw):
        trimmed_run = run.strip("".join(_ANCHOR_CONNECTOR_CHARS))
        if len(trimmed_run) >= 2:
            _add(trimmed_run)
        for clause in _ANCHOR_CONNECTOR_SPLIT_RE.split(run):
            if len(clause) < 2:
                continue
            _add(clause)
            n = len(clause)
            for start in range(n):
                for end in range(start + 2, min(n, start + 4) + 1):
                    _add(clause[start:end])

    for word in _LATIN_WORD_ANCHOR_RE.findall(raw):
        _add(word)

    return anchors


def _build_variant_stems(title: str, source_pack: str) -> List[str]:
    """Generate distinctive near-miss stems/variants of `title` that miss `AutoTermIndex`."""
    t = str(title or "").strip()
    if not t:
        return []
    variants: List[str] = []
    seen: Set[str] = set()

    def _add(cand: str) -> None:
        c = cand.strip()
        if not c or c == t or c.lower() == t.lower():
            return
        if c.lower() in GENERIC_FRAGMENT_TITLES:
            return
        if c not in seen:
            seen.add(c)
            variants.append(c)

    if any(d in t for d in _TITLE_DELIM_CHARS):
        collapsed = re.sub(r"[·•・\-—_\s]+", "", t)
        if len(collapsed) >= 3:
            _add(collapsed)
        spaced = re.sub(r"[·•・\-—_]+", " ", t)
        if len(spaced) >= 4:
            _add(spaced)

    raw_parts = [p.strip() for p in _TITLE_SPLIT_RE.split(t) if p.strip()]
    for seg in raw_parts:
        if len(seg) == 2 and seg.lower() not in GENERIC_FRAGMENT_TITLES:
            _add(seg)
        elif source_pack == "community_addon" and len(seg) >= 3:
            _add(seg)

    cjk_len = len(_CJK_IDEOGRAPH_RE.findall(t))
    if cjk_len >= 4 and len(t) >= 4:
        for drop in (1, 2):
            if len(t) - drop >= 3:
                _add(t[: len(t) - drop])
                _add(t[drop:])
        if len(t) == 4:
            for i in range(1, 3):
                _add(t[:i] + t[i + 1 :])

    words = [w for w in re.split(r"[\s\-_]+", t) if w]
    if len(words) >= 2:
        for span in (words[:-1], words[1:]):
            cand = " ".join(span)
            if len(cand) >= 6:
                _add(cand)

    return variants


class CapsuleDataLinter:
    """
    Deterministic quality, prose-purity, 1-hop closure, stage-monotonicity, and
    perspective-pairing auditor for Slot 4 `Concepts v2` packs and raw capsule dicts.
    """

    def __init__(
        self,
        *,
        min_tokens: int = CAPSULE_TOKEN_MIN_FLOOR,
        soft_cap_tokens: int = CAPSULE_TOKEN_SOFT_CAP,
        hard_cap_tokens: int = CAPSULE_TOKEN_HARD_CAP,
    ) -> None:
        self.min_tokens = int(min_tokens)
        self.soft_cap_tokens = int(soft_cap_tokens)
        self.hard_cap_tokens = int(hard_cap_tokens)

    def lint_pack(
        self,
        pack: ConceptCapsulePack,
        *,
        tokenizer: Any = None,
        strict: bool = False,
        expected_refs: Optional[Mapping[str, Sequence[str]]] = None,
        soft_cap_as_warning: bool = False,
        compound_as_warning: bool = False,
    ) -> CapsuleLintReport:
        if not isinstance(pack, ConceptCapsulePack):
            raise TypeError(f"Expected ConceptCapsulePack, got {type(pack).__name__}.")
        return self._lint_items(
            specs=list(pack.capsules),
            raw_records=None,
            overview_children=pack.overview_children,
            tokenizer=tokenizer,
            strict=strict,
            expected_refs=expected_refs,
            soft_cap_as_warning=soft_cap_as_warning,
            compound_as_warning=compound_as_warning,
        )

    def lint_raw_records(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        tokenizer: Any = None,
        strict: bool = False,
        expected_refs: Optional[Mapping[str, Sequence[str]]] = None,
        overview_children: Optional[Mapping[str, Sequence[str]]] = None,
        soft_cap_as_warning: bool = False,
        compound_as_warning: bool = False,
    ) -> CapsuleLintReport:
        return self._lint_items(
            specs=None,
            raw_records=list(records or ()),
            overview_children=overview_children or {},
            tokenizer=tokenizer,
            strict=strict,
            expected_refs=expected_refs,
            soft_cap_as_warning=soft_cap_as_warning,
            compound_as_warning=compound_as_warning,
        )

    def _lint_items(
        self,
        *,
        specs: Optional[List[AtomicCapsuleSpec]],
        raw_records: Optional[List[Mapping[str, Any]]],
        overview_children: Mapping[str, Sequence[str]],
        tokenizer: Any,
        strict: bool,
        expected_refs: Optional[Mapping[str, Sequence[str]]],
        soft_cap_as_warning: bool,
        compound_as_warning: bool = False,
    ) -> CapsuleLintReport:
        errors: List[CapsuleLintIssue] = []
        warnings: List[CapsuleLintIssue] = []
        advisories: List[CapsuleLintIssue] = []
        hard_warnings: List[CapsuleLintIssue] = []

        items: List[Dict[str, Any]] = []
        if specs is not None:
            for spec in specs:
                items.append(spec.to_dict())
        else:
            for idx, rec in enumerate(raw_records or ()):
                if not isinstance(rec, Mapping):
                    errors.append(
                        CapsuleLintIssue(
                            code="INVALID_CAPSULE_SCHEMA",
                            severity="error",
                            capsule_id=f"record_{idx}",
                            message=f"Capsule record at index {idx} must be a mapping.",
                        )
                    )
                    continue
                cid = str(rec.get("capsule_id") or f"record_{idx}").strip()
                try:
                    excl = _normalize_exclude_aliases(rec.get("exclude_aliases"))
                except ValueError as exc:
                    excl = (str(rec.get("exclude_aliases")),)
                    errors.append(
                        CapsuleLintIssue(
                            code="ZERO_BLACKLIST_VIOLATION",
                            severity="error",
                            capsule_id=cid,
                            message=str(exc),
                        )
                    )
                if excl:
                    errors.append(
                        CapsuleLintIssue(
                            code="ZERO_BLACKLIST_VIOLATION",
                            severity="error",
                            capsule_id=cid,
                            message=f"exclude_aliases must be empty, got {excl}.",
                        )
                    )
                for fk in FORBIDDEN_MANUAL_TRIGGER_FIELDS:
                    if fk in rec and _is_non_empty_forbidden_value(rec[fk]):
                        errors.append(
                            CapsuleLintIssue(
                                code="MANUAL_TRIGGER_OR_FAQ_FORBIDDEN",
                                severity="error",
                                capsule_id=cid,
                                message=f"Forbidden manual trigger/FAQ/legacy field '{fk}' present.",
                                field=fk,
                            )
                        )

                title = str(rec.get("title") or "").strip()
                text = str(rec.get("text") or "").strip()
                source_pack = str(rec.get("source_pack") or "world_base").strip()
                granularity = str(rec.get("granularity") or "auto").strip()
                min_stage_raw = 0 if rec.get("min_stage") is None else rec.get("min_stage")
                max_stage_raw = rec.get("max_stage")
                persp = str(rec.get("perspective") or "objective").strip()
                ptk = str(rec.get("perspective_topic_key") or "").strip() or None

                if not str(rec.get("capsule_id") or "").strip() or not title or not text:
                    errors.append(
                        CapsuleLintIssue(
                            code="INVALID_CAPSULE_SCHEMA",
                            severity="error",
                            capsule_id=cid,
                            message="capsule_id, title, and text must all be non-empty.",
                        )
                    )
                if source_pack not in LEGAL_SOURCE_PACKS:
                    errors.append(
                        CapsuleLintIssue(
                            code="INVALID_CAPSULE_SCHEMA",
                            severity="error",
                            capsule_id=cid,
                            message=f"Invalid source_pack '{source_pack}'.",
                        )
                    )
                if granularity not in LEGAL_GRANULARITIES:
                    errors.append(
                        CapsuleLintIssue(
                            code="INVALID_CAPSULE_SCHEMA",
                            severity="error",
                            capsule_id=cid,
                            message=f"Invalid granularity '{granularity}'.",
                        )
                    )
                try:
                    min_st = int(min_stage_raw)
                    max_st = int(max_stage_raw) if max_stage_raw is not None else None
                    if min_st < 0 or (max_st is not None and max_st < min_st):
                        raise ValueError("Invalid stage bounds")
                except Exception:
                    errors.append(
                        CapsuleLintIssue(
                            code="INVALID_CAPSULE_SCHEMA",
                            severity="error",
                            capsule_id=cid,
                            message=f"Invalid stage range ({min_stage_raw}, {max_stage_raw}).",
                        )
                    )
                    min_st, max_st = 0, None

                if persp != "objective" and not (
                    persp.startswith("subjective:") and bool(persp.split(":", 1)[1].strip())
                ):
                    errors.append(
                        CapsuleLintIssue(
                            code="INVALID_CAPSULE_SCHEMA",
                            severity="error",
                            capsule_id=cid,
                            message=f"Invalid perspective '{persp}'.",
                        )
                    )

                items.append(
                    {
                        "capsule_id": cid,
                        "title": title,
                        "text": text,
                        "source_pack": source_pack,
                        "granularity": granularity,
                        "min_stage": min_st,
                        "max_stage": max_st,
                        "perspective": persp,
                        "perspective_topic_key": ptk,
                    }
                )

        token_counts: Dict[str, int] = {}
        seen_ids: Set[str] = set()
        for item in items:
            cid = item["capsule_id"]
            title = item["title"]
            text = item["text"]
            persp = item["perspective"]
            ptk = item["perspective_topic_key"]

            if cid in seen_ids:
                errors.append(
                    CapsuleLintIssue(
                        code="DUPLICATE_CAPSULE_ID",
                        severity="error",
                        capsule_id=cid,
                        message=f"Duplicate capsule_id '{cid}' in pack.",
                    )
                )
            seen_ids.add(cid)

            for field_name, content in (("title", title), ("text", text)):
                hit = _find_fourth_wall_match(content)
                if hit is not None:
                    errors.append(
                        CapsuleLintIssue(
                            code="FOURTH_WALL_SPOILER_FORBIDDEN",
                            severity="error",
                            capsule_id=cid,
                            message=(
                                f"Field '{field_name}' contains forbidden fourth-wall/spoiler "
                                f"or stage meta-prohibition phrase: '{hit}'."
                            ),
                            phrase=hit,
                        )
                    )

            for line_idx, line in enumerate(text.splitlines(), start=1):
                if _MARKDOWN_LIST_LINE_RE.match(line):
                    errors.append(
                        CapsuleLintIssue(
                            code="MARKDOWN_LIST_FORBIDDEN",
                            severity="error",
                            capsule_id=cid,
                            message=(
                                f"Line {line_idx} uses Markdown list/heading syntax, violating "
                                f"pure-prose P_prose requirement: {line.strip()[:48]!r}."
                            ),
                            line=line_idx,
                        )
                    )
                    break

            if title:
                if len(title) <= 1:
                    errors.append(
                        CapsuleLintIssue(
                            code="TITLE_TOO_SHORT_FRAGMENT",
                            severity="error",
                            capsule_id=cid,
                            message=f"Title '{title}' is too short (<= 1 char).",
                        )
                    )
                elif title.lower() in GENERIC_FRAGMENT_TITLES:
                    errors.append(
                        CapsuleLintIssue(
                            code="TITLE_GENERIC_FRAGMENT",
                            severity="error",
                            capsule_id=cid,
                            message=f"Title '{title}' is a pure generic fragment stopword.",
                        )
                    )
                elif len(title) == 2 and not any(d in title for d in _TITLE_DELIM_CHARS):
                    warnings.append(
                        CapsuleLintIssue(
                            code="TITLE_SHORT_AMBIGUITY_RISK",
                            severity="warning",
                            capsule_id=cid,
                            message=(
                                f"2-char non-delimited title '{title}' risks retrieval ambiguity; "
                                "prefer a canonical distinctive title (e.g., '莱姆斯·卢平护送行动' or '沧澜密匣')."
                            ),
                        )
                    )
                else:
                    cjk_title_len = len(_CJK_IDEOGRAPH_RE.findall(title))
                    has_delims = _TITLE_SPLIT_RE.search(title) is not None
                    en_words = [w for w in re.split(r"\s+", title) if w]
                    is_overlong_cjk = (
                        cjk_title_len >= max(1, len(title) // 2)
                        and not has_delims
                        and len(title) > 12
                    )
                    is_overlong_en = cjk_title_len == 0 and len(en_words) > 7
                    if is_overlong_cjk or is_overlong_en:
                        advisories.append(
                            CapsuleLintIssue(
                                code="TITLE_OVERLONG_CLAUSE_ADVISORY",
                                severity="advisory",
                                capsule_id=cid,
                                message=(
                                    f"Title '{title}' resembles a verbose summary clause; "
                                    "prefer a concise entity, artifact, or event name "
                                    "(<=12 CJK chars without delimiters or <=7 English words)."
                                ),
                            )
                        )

            if persp.startswith("subjective:") and not ptk:
                errors.append(
                    CapsuleLintIssue(
                        code="SUBJECTIVE_MISSING_TOPIC_KEY",
                        severity="error",
                        capsule_id=cid,
                        message=(
                            f"Subjective capsule '{cid}' ({persp}) must define `perspective_topic_key`."
                        ),
                    )
                )

            combined = f"{title}\n{text}"
            for pat in HINDSIGHT_REVERSE_PATCH_PATTERNS:
                m = pat.search(combined)
                if m is not None:
                    warnings.append(
                        CapsuleLintIssue(
                            code="HINDSIGHT_REVERSE_PATCH_WARNING",
                            severity="warning",
                            capsule_id=cid,
                            message=(
                                f"Detected hindsight reverse-patch phrase '{m.group(0)}'; "
                                "use present-state prose + stage max_stage transitions instead."
                            ),
                            phrase=m.group(0),
                        )
                    )
                    break

            if persp.startswith("subjective:"):
                for pat in SUBJECTIVE_PINK_ELEPHANT_PATTERNS:
                    m = pat.search(combined)
                    if m is not None:
                        matched_phrase = m.group(0).strip()
                        warnings.append(
                            CapsuleLintIssue(
                                code="SUBJECTIVE_PINK_ELEPHANT_SPOILER_WARNING",
                                severity="warning",
                                capsule_id=cid,
                                message=(
                                    f"Subjective capsule '{cid}' contains Pink-Elephant negative-epistemic "
                                    f"spoiler phrase '{matched_phrase}'; state only affirmative limited beliefs "
                                    "without naming the hidden secret."
                                ),
                                phrase=matched_phrase,
                            )
                        )
                        break

            tok_len = estimate_capsule_tokens(text, tokenizer=tokenizer)
            token_counts[cid] = tok_len
            if tok_len > self.hard_cap_tokens:
                issue = CapsuleLintIssue(
                    code="TOKEN_HARD_CAP_EXCEEDED",
                    severity="hard_warning",
                    capsule_id=cid,
                    message=(
                        f"Capsule token count {tok_len} exceeds hard cap ({self.hard_cap_tokens})."
                    ),
                    tokens=tok_len,
                )
                hard_warnings.append(issue)
                warnings.append(issue)
            elif tok_len > self.soft_cap_tokens:
                adv = CapsuleLintIssue(
                    code="TOKEN_SOFT_CAP_ADVISORY",
                    severity="advisory",
                    capsule_id=cid,
                    message=(
                        f"Capsule token count {tok_len} exceeds soft target ({self.soft_cap_tokens}, "
                        f"hard cap {self.hard_cap_tokens})."
                    ),
                    tokens=tok_len,
                )
                advisories.append(adv)
                if soft_cap_as_warning:
                    warnings.append(adv)
            elif text and tok_len < self.min_tokens:
                warnings.append(
                    CapsuleLintIssue(
                        code="TOKEN_TOO_TELEGRAPHIC",
                        severity="warning",
                        capsule_id=cid,
                        message=(
                            f"Capsule token count {tok_len} is below telegraphic floor ({self.min_tokens})."
                        ),
                        tokens=tok_len,
                    )
                )

        subterm_owners: Dict[str, Set[str]] = {}
        for item in items:
            if item["source_pack"] != "community_addon" and item["title"]:
                for seg in _extract_split_subterms(item["title"]):
                    subterm_owners.setdefault(seg.lower(), set()).add(item["title"])

        unique_subterms_by_title: Dict[str, List[str]] = {}
        for item in items:
            t = item["title"]
            if not t or t in unique_subterms_by_title:
                continue
            if item["source_pack"] == "community_addon":
                unique_subterms_by_title[t] = []
            else:
                unique_subterms_by_title[t] = [
                    seg
                    for seg in _extract_split_subterms(t)
                    if len(subterm_owners.get(seg.lower(), set())) == 1
                ]

        items_by_id: Dict[str, Dict[str, Any]] = {it["capsule_id"]: it for it in items}
        items_by_title_lower: Dict[str, List[Dict[str, Any]]] = {}
        for it in items:
            if it["title"]:
                items_by_title_lower.setdefault(it["title"].lower(), []).append(it)

        # Task #038: Multi-entity ultra-long compound sentence advisory
        # (preserves semicolons inside sentences so semicolon-stitched mega-sentences are flagged).
        eligible_canonical_titles: List[str] = sorted(
            {
                it["title"]
                for it in items
                if len(it["title"]) >= 2 and it["title"].lower() not in GENERIC_FRAGMENT_TITLES
            }
        )
        for src in items:
            src_id = src["capsule_id"]
            src_title = src["title"]
            gran = src["granularity"]
            entity_thr = 5 if gran == "overview" else 3
            sents = [s.strip() for s in re.split(r"[。！？!?]+", src["text"]) if s.strip()]
            worst: Optional[Tuple[Tuple[int, int, int], Dict[str, Any]]] = None
            for s_idx, sent in enumerate(sents):
                sent_len = len(sent)
                clauses = [cl.strip() for cl in re.split(r"[；;，,]+", sent) if cl.strip()]
                has_semi = ("；" in sent) or (";" in sent)
                mentioned_entities = [
                    t
                    for t in eligible_canonical_titles
                    if t != src_title and _contains_term(sent, t)
                ]
                cjk_chars = len(_CJK_IDEOGRAPH_RE.findall(sent))
                is_multi_ent_compound = len(mentioned_entities) >= entity_thr and (
                    sent_len >= 65 or has_semi or len(clauses) >= 5
                )
                is_cjk_runon = (
                    cjk_chars >= 0.5 * float(max(1, sent_len))
                    and sent_len >= 95
                    and len(clauses) >= 4
                )
                if is_multi_ent_compound or is_cjk_runon:
                    rank = (len(mentioned_entities), sent_len, len(clauses))
                    if worst is None or rank > worst[0]:
                        worst = (
                            rank,
                            {
                                "sentence_index": s_idx,
                                "sentence_chars": sent_len,
                                "clause_count": len(clauses),
                                "has_semicolon": has_semi,
                                "mentioned_entities": mentioned_entities,
                            },
                        )
            if worst is not None:
                info = worst[1]
                sev = "warning" if compound_as_warning else "advisory"
                issue = CapsuleLintIssue(
                    code="COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY",
                    severity=sev,
                    capsule_id=src_id,
                    message=(
                        f"Sentence {info['sentence_index']} is an ultra-long compound sentence "
                        f"({info['sentence_chars']} chars, {info['clause_count']} clauses, "
                        f"semicolon={info['has_semicolon']}, "
                        f"{len(info['mentioned_entities'])} other entities); split into "
                        "concise single-event short sentences to sharpen retrieval & focus."
                    ),
                    sentence_index=info["sentence_index"],
                    sentence_chars=info["sentence_chars"],
                    clause_count=info["clause_count"],
                    has_semicolon=info["has_semicolon"],
                    mentioned_entities=info["mentioned_entities"],
                )
                advisories.append(issue)
                if compound_as_warning:
                    warnings.append(issue)

        one_hop_edges: List[Dict[str, Any]] = []
        dangling_references: List[Dict[str, Any]] = []
        seen_leak_warnings: Set[Tuple[str, str]] = set()
        seen_variant_warnings: Set[Tuple[str, str]] = set()

        for src in items:
            src_id = src["capsule_id"]
            src_title = src["title"]
            src_text = src["text"]
            matched_target_titles: Set[str] = set()
            matched_terms_in_src: List[str] = []

            for target in items:
                tgt_id = target["capsule_id"]
                tgt_title = target["title"]
                if not tgt_title or tgt_id == src_id or tgt_title == src_title:
                    continue

                matched_term: Optional[str] = None
                if _contains_term(src_text, tgt_title):
                    matched_term = tgt_title
                else:
                    for sub in unique_subterms_by_title.get(tgt_title, ()):
                        if _contains_term(src_text, sub):
                            matched_term = sub
                            break

                if matched_term is None:
                    continue

                matched_target_titles.add(tgt_title)
                matched_terms_in_src.append(matched_term)

                same_title_group = items_by_title_lower.get(tgt_title.lower(), [target])
                min_tgt_stage = min(int(b["min_stage"]) for b in same_title_group)
                src_min = int(src["min_stage"])
                src_max = src["max_stage"]
                tgt_min = int(target["min_stage"])
                tgt_max = target["max_stage"]
                overlaps = max(src_min, tgt_min) <= min(
                    src_max if src_max is not None else 10**9,
                    tgt_max if tgt_max is not None else 10**9,
                )

                if src_min < min_tgt_stage:
                    leak_key = (src_id, tgt_title)
                    if leak_key not in seen_leak_warnings:
                        seen_leak_warnings.add(leak_key)
                        warnings.append(
                            CapsuleLintIssue(
                                code="ONE_HOP_STAGE_LEAK_WARNING",
                                severity="warning",
                                capsule_id=src_id,
                                message=(
                                    f"Capsule '{src_id}' (min_stage={src_min}) references future "
                                    f"target '{tgt_title}' (min_stage={min_tgt_stage}) via '{matched_term}'."
                                ),
                                target_id=tgt_id,
                                target_title=tgt_title,
                                matched_term=matched_term,
                            )
                        )
                if overlaps:
                    one_hop_edges.append(
                        {
                            "source_id": src_id,
                            "source_title": src_title,
                            "target_id": tgt_id,
                            "target_title": tgt_title,
                            "matched_term": matched_term,
                            "exact_title_match": matched_term == tgt_title,
                        }
                    )

            residual = src_text
            for mt in sorted(set(matched_terms_in_src + ([src_title] if src_title else [])), key=len, reverse=True):
                residual = _mask_term(residual, mt)

            src_title_norm = _normalize_title_key(src_title)
            for target in items:
                tgt_id = target["capsule_id"]
                tgt_title = target["title"]
                if (
                    not tgt_title
                    or tgt_id == src_id
                    or tgt_title == src_title
                    or (src_title_norm and _normalize_title_key(tgt_title) == src_title_norm)
                ):
                    continue
                if tgt_title in matched_target_titles:
                    continue
                for stem in _build_variant_stems(tgt_title, target["source_pack"]):
                    if src_title and stem in src_title:
                        continue
                    if _contains_term(residual, stem):
                        v_key = (src_id, tgt_title)
                        if v_key not in seen_variant_warnings:
                            seen_variant_warnings.add(v_key)
                            d_ref = {
                                "source_id": src_id,
                                "target_id": tgt_id,
                                "target_title": tgt_title,
                                "variant_used": stem,
                                "reason": "variant_or_truncated_title",
                            }
                            dangling_references.append(d_ref)
                            warnings.append(
                                CapsuleLintIssue(
                                    code="ONE_HOP_DANGLING_OR_VARIANT_REF",
                                    severity="warning",
                                    capsule_id=src_id,
                                    message=(
                                        f"Capsule '{src_id}' uses variant/shortened reference '{stem}' "
                                        f"instead of canonical target title '{tgt_title}' (breaks 1-hop AutoTermIndex)."
                                    ),
                                    target_id=tgt_id,
                                    target_title=tgt_title,
                                    variant_used=stem,
                                )
                            )
                        break

            if expected_refs and src_id in expected_refs:
                for ref in expected_refs[src_id] or ():
                    ref_str = str(ref or "").strip()
                    if not ref_str:
                        continue
                    tgt_obj = items_by_id.get(ref_str)
                    if tgt_obj is not None:
                        tgt_title = tgt_obj["title"]
                        tgt_matches = [tgt_obj]
                    else:
                        tgt_matches = items_by_title_lower.get(ref_str.lower(), [])
                        tgt_title = tgt_matches[0]["title"] if tgt_matches else ref_str

                    if not tgt_matches:
                        dangling_references.append(
                            {
                                "source_id": src_id,
                                "target_id": None,
                                "target_title": ref_str,
                                "variant_used": None,
                                "reason": "missing_target_capsule",
                            }
                        )
                        warnings.append(
                            CapsuleLintIssue(
                                code="ONE_HOP_DANGLING_OR_VARIANT_REF",
                                severity="warning",
                                capsule_id=src_id,
                                message=(
                                    f"Expected 1-hop target '{ref_str}' referenced by '{src_id}' "
                                    "does not exist in pack."
                                ),
                                target_title=ref_str,
                            )
                        )
                    elif tgt_title != src_title and tgt_title not in matched_target_titles:
                        dangling_references.append(
                            {
                                "source_id": src_id,
                                "target_id": tgt_matches[0]["capsule_id"],
                                "target_title": tgt_title,
                                "variant_used": None,
                                "reason": "expected_ref_not_canonically_mentioned",
                            }
                        )
                        warnings.append(
                            CapsuleLintIssue(
                                code="ONE_HOP_DANGLING_OR_VARIANT_REF",
                                severity="warning",
                                capsule_id=src_id,
                                message=(
                                    f"Capsule '{src_id}' is expected to link '{tgt_title}' via 1-hop, "
                                    "but exact canonical title/subterm is missing from its text."
                                ),
                                target_title=tgt_title,
                            )
                        )

        for ov_id, child_ids in (overview_children or {}).items():
            for cid in child_ids or ():
                if cid not in items_by_id:
                    dangling_references.append(
                        {
                            "source_id": ov_id,
                            "target_id": cid,
                            "target_title": None,
                            "variant_used": None,
                            "reason": "missing_overview_child",
                        }
                    )
                    warnings.append(
                        CapsuleLintIssue(
                            code="ONE_HOP_DANGLING_OR_VARIANT_REF",
                            severity="warning",
                            capsule_id=ov_id,
                            message=f"Overview '{ov_id}' references missing child capsule '{cid}'.",
                            target_id=cid,
                        )
                    )

        topics: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for item in items:
            ptk = item["perspective_topic_key"]
            if not ptk:
                continue
            bucket = topics.setdefault(ptk, {"objective": [], "subjective": []})
            if item["perspective"] == "objective":
                bucket["objective"].append(item)
            elif item["perspective"].startswith("subjective:"):
                bucket["subjective"].append(item)

        perspective_pairs: Dict[str, Dict[str, Any]] = {}
        for ptk, bucket in sorted(topics.items()):
            objs = bucket["objective"]
            subjs = bucket["subjective"]
            stage_overlap_ok = True

            if not objs or not subjs:
                for s_item in subjs:
                    warnings.append(
                        CapsuleLintIssue(
                            code="PERSPECTIVE_PAIR_INCOMPLETE",
                            severity="warning",
                            capsule_id=s_item["capsule_id"],
                            message=(
                                f"Subjective capsule '{s_item['capsule_id']}' for topic '{ptk}' "
                                "lacks a matching objective capsule."
                            ),
                            perspective_topic_key=ptk,
                        )
                    )
                for o_item in objs:
                    warnings.append(
                        CapsuleLintIssue(
                            code="PERSPECTIVE_PAIR_INCOMPLETE",
                            severity="warning",
                            capsule_id=o_item["capsule_id"],
                            message=(
                                f"Objective capsule '{o_item['capsule_id']}' declares topic '{ptk}' "
                                "without any matching subjective capsule."
                            ),
                            perspective_topic_key=ptk,
                        )
                    )
                stage_overlap_ok = False
            else:
                for s_item in subjs:
                    s_min = int(s_item["min_stage"])
                    s_max = int(s_item["max_stage"]) if s_item["max_stage"] is not None else 10**9
                    overlapping_objs = [
                        o_item
                        for o_item in objs
                        if max(s_min, int(o_item["min_stage"]))
                        <= min(s_max, int(o_item["max_stage"]) if o_item["max_stage"] is not None else 10**9)
                    ]
                    if not overlapping_objs:
                        stage_overlap_ok = False
                        warnings.append(
                            CapsuleLintIssue(
                                code="PERSPECTIVE_STAGE_MISMATCH",
                                severity="warning",
                                capsule_id=s_item["capsule_id"],
                                message=(
                                    f"Subjective capsule '{s_item['capsule_id']}' for topic '{ptk}' "
                                    f"has stage [{s_min}, {s_item['max_stage']}] non-overlapping with objective pairs."
                                ),
                                perspective_topic_key=ptk,
                            )
                        )
                    else:
                        anchor_terms: List[str] = []
                        seen_anc: Set[str] = set()
                        for o_item in overlapping_objs:
                            for anc in _extract_objective_anchor_terms(o_item["title"]):
                                if anc not in seen_anc:
                                    seen_anc.add(anc)
                                    anchor_terms.append(anc)
                        subj_combined = f"{s_item['title']} {s_item['text']}"
                        if anchor_terms and not any(
                            _contains_term(subj_combined, anc) for anc in anchor_terms
                        ):
                            warnings.append(
                                CapsuleLintIssue(
                                    code="SUBJECTIVE_ANCHOR_MISSING_WARNING",
                                    severity="warning",
                                    capsule_id=s_item["capsule_id"],
                                    message=(
                                        f"Subjective capsule '{s_item['capsule_id']}' for topic '{ptk}' "
                                        f"lacks any distinctive anchor term from paired objective title(s) "
                                        f"{[o['title'] for o in overlapping_objs]} (prevents AutoTermIndex co-retrieval)."
                                    ),
                                    perspective_topic_key=ptk,
                                    objective_titles=[o["title"] for o in overlapping_objs],
                                )
                            )

            perspective_pairs[ptk] = {
                "objective_ids": [o["capsule_id"] for o in objs],
                "subjective_ids": [s["capsule_id"] for s in subjs],
                "personas": sorted({s["perspective"].split(":", 1)[1] for s in subjs}),
                "complete": bool(objs and subjs),
                "stage_overlap": bool(stage_overlap_ok),
            }

        active_by_key: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
        for item in items:
            norm_t = _normalize_title_key(item["title"])
            if norm_t:
                group_key = (item["source_pack"], item["perspective"], norm_t)
                active_by_key.setdefault(group_key, []).append(item)

        for (sp, persp, _), group in active_by_key.items():
            if len(group) < 2:
                continue
            for idx_a in range(len(group)):
                a_it = group[idx_a]
                a_min = int(a_it["min_stage"])
                a_max = int(a_it["max_stage"]) if a_it["max_stage"] is not None else 10**9
                for idx_b in range(idx_a + 1, len(group)):
                    b_it = group[idx_b]
                    b_min = int(b_it["min_stage"])
                    b_max = int(b_it["max_stage"]) if b_it["max_stage"] is not None else 10**9
                    ov_start = max(a_min, b_min)
                    ov_end = min(a_max, b_max)
                    if ov_start <= ov_end:
                        ov_end_out = None if ov_end >= 10**9 else ov_end
                        span_str = f"[{ov_start}, {'∞' if ov_end_out is None else ov_end_out}]"
                        warnings.append(
                            CapsuleLintIssue(
                                code="DUPLICATE_ACTIVE_TITLE_OVERLAP",
                                severity="warning",
                                capsule_id=b_it["capsule_id"],
                                message=(
                                    f"Duplicate active title '{b_it['title']}' ({sp}, {persp}) across "
                                    f"'{a_it['capsule_id']}' and '{b_it['capsule_id']}' overlapping on stage span {span_str}."
                                ),
                                other_capsule_id=a_it["capsule_id"],
                                source_pack=sp,
                                perspective=persp,
                                overlap_range=[ov_start, ov_end_out],
                            )
                        )

        tok_vals = list(token_counts.values())
        stats: Dict[str, Any] = {
            "num_capsules": len(items),
            "num_errors": len(errors),
            "num_hard_warnings": len(hard_warnings),
            "num_warnings": len(warnings),
            "num_advisories": len(advisories),
            "token_counts": token_counts,
            "min_tokens": min(tok_vals) if tok_vals else 0,
            "max_tokens": max(tok_vals) if tok_vals else 0,
            "avg_tokens": round(sum(tok_vals) / float(len(tok_vals)), 2) if tok_vals else 0.0,
            "source_pack_counts": {
                sp: sum(1 for it in items if it["source_pack"] == sp) for sp in LEGAL_SOURCE_PACKS
            },
            "granularity_counts": {
                g: sum(1 for it in items if it["granularity"] == g) for g in LEGAL_GRANULARITIES
            },
        }

        if strict:
            passed = len(errors) == 0 and len(hard_warnings) == 0 and len(warnings) == 0
        else:
            passed = len(errors) == 0

        return CapsuleLintReport(
            passed=passed,
            strict=bool(strict),
            errors=errors,
            warnings=warnings,
            advisories=advisories,
            hard_warnings=hard_warnings,
            stats=stats,
            one_hop_edges=one_hop_edges,
            dangling_references=dangling_references,
            perspective_pairs=perspective_pairs,
        )


def lint_capsule_pack(
    pack: ConceptCapsulePack,
    *,
    tokenizer: Any = None,
    strict: bool = False,
    expected_refs: Optional[Mapping[str, Sequence[str]]] = None,
    soft_cap_as_warning: bool = False,
    compound_as_warning: bool = False,
) -> CapsuleLintReport:
    """Convenience wrapper around `CapsuleDataLinter().lint_pack(...)`."""
    return CapsuleDataLinter().lint_pack(
        pack,
        tokenizer=tokenizer,
        strict=strict,
        expected_refs=expected_refs,
        soft_cap_as_warning=soft_cap_as_warning,
        compound_as_warning=compound_as_warning,
    )


def lint_raw_capsule_records(
    records: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any = None,
    strict: bool = False,
    expected_refs: Optional[Mapping[str, Sequence[str]]] = None,
    overview_children: Optional[Mapping[str, Sequence[str]]] = None,
    soft_cap_as_warning: bool = False,
    compound_as_warning: bool = False,
) -> CapsuleLintReport:
    """Convenience wrapper around `CapsuleDataLinter().lint_raw_records(...)`."""
    return CapsuleDataLinter().lint_raw_records(
        records,
        tokenizer=tokenizer,
        strict=strict,
        expected_refs=expected_refs,
        overview_children=overview_children,
        soft_cap_as_warning=soft_cap_as_warning,
        compound_as_warning=compound_as_warning,
    )


__all__ = [
    "CapsuleDataLinter",
    "CapsuleLintIssue",
    "CapsuleLintReport",
    "lint_capsule_pack",
    "lint_raw_capsule_records",
]
