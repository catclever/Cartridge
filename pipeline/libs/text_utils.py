"""
Shared Book Text Chunking, Lexical Alias Matching, Language Detection & Path Resolution
Utilities (`pipeline/libs/text_utils.py`).

Consolidates duplicated book-processing helpers previously scattered across
`bridge_assembler.py`, `faceted_concepts.py`, `style_miner.py`, `cognition_miner.py`,
`concept_capsule_miner.py`, and `forge.py` so miners never import sideways or upside-down.
"""

import os
import re
from typing import Any, Iterable, List, Optional, Sequence, Set

_HAS_ASCII_ALPHA_RE = re.compile(r"[A-Za-z]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_ASCII_ALPHA_RE = re.compile(r"[A-Za-z]")


def chunk_book_text(
    book_text: str,
    chunk_chars: int = 4500,
    chunk_overlap: int = 250,
) -> List[str]:
    """
    Language-agnostic overlapping text chunker that snaps split points to paragraph or
    sentence boundaries (`\\n\\n`, `\\n`, `。`, `.`, `！`, `!`, `？`, `?`) in the second half
    of each window.
    """
    text = str(book_text or "").strip()
    if not text:
        return []
    c_size = max(128, int(chunk_chars))
    overlap = max(0, min(int(chunk_overlap), c_size // 2))
    if len(text) <= c_size:
        return [text]

    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + c_size)
        if end < n:
            search_from = start + c_size // 2
            best_split = -1
            for sep in ("\n\n", "\n", "。", ".", "！", "!", "？", "?"):
                pos = text.rfind(sep, search_from, end)
                if pos > best_split:
                    best_split = pos + len(sep)
            if best_split > start:
                end = best_split
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start
    return chunks


def normalize_alias_list(raw: Optional[Sequence[str]]) -> List[str]:
    """Strip empty items and deduplicate an alias sequence while preserving exact casing and order."""
    out: List[str] = []
    seen: Set[str] = set()
    for item in raw or ():
        s = str(item or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def strip_excluded_alias_spans(text: str, exclude_aliases: Sequence[str] = ()) -> str:
    """
    Remove `exclude_aliases` from `text` longest-first using boundary-aware matching for
    ASCII-letter aliases and exact substring replacement for non-Latin/CJK aliases.
    """
    cleaned = str(text or "")
    if not cleaned or not exclude_aliases:
        return cleaned

    excludes = sorted(normalize_alias_list(exclude_aliases), key=len, reverse=True)
    for ex in excludes:
        if _HAS_ASCII_ALPHA_RE.search(ex):
            ex_pat = re.compile(
                rf"(?<![A-Za-z0-9_]){re.escape(ex)}(?![A-Za-z0-9_])",
                flags=re.IGNORECASE,
            )
            cleaned = ex_pat.sub(" ", cleaned)
        else:
            cleaned = cleaned.replace(ex, " ")
    return cleaned


def match_entity_aliases(
    text: str,
    aliases: Sequence[str],
    exclude_aliases: Sequence[str] = (),
) -> bool:
    """
    Match `aliases` in `text` after stripping `exclude_aliases`.

    - Any alias containing ASCII letters (`[A-Za-z]`) uses a case-insensitive boundary regex
      `(?<![A-Za-z0-9_])<re.escape(alias)>(?![A-Za-z0-9_])` so `"George"` matches `"George"`
      or `"George's"`, while NEVER false-matching `"Georgia"` or `"Georgetown"`.
    - Non-Latin / CJK aliases use exact substring matching on the cleaned text.
    """
    if not text or not aliases:
        return False
    cleaned = strip_excluded_alias_spans(text, exclude_aliases=exclude_aliases)
    if not cleaned:
        return False

    for alias in aliases:
        cand = str(alias or "").strip()
        if not cand:
            continue
        if _HAS_ASCII_ALPHA_RE.search(cand):
            pat = re.compile(
                rf"(?<![A-Za-z0-9_]){re.escape(cand)}(?![A-Za-z0-9_])",
                flags=re.IGNORECASE,
            )
            if pat.search(cleaned) is not None:
                return True
        else:
            if cand in cleaned:
                return True
    return False


def dedup_terms(terms: Iterable[Any]) -> List[str]:
    """Case-insensitively deduplicate non-empty string terms while preserving first-seen casing."""
    if terms is None:
        return []
    out: List[str] = []
    seen: Set[str] = set()
    for raw in terms:
        s = str(raw or "").strip()
        if not s:
            continue
        key = s.lower()
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def detect_book_language(text: str, default: str = "zh") -> str:
    """
    Detect `'zh'` vs `'en'` from CJK and ASCII-letter character counts over the leading
    16,000 characters of `text`, returning `default` when neither script is present.
    """
    sample = str(text or "")[:16000]
    cjk_count = len(_CJK_RE.findall(sample))
    alpha_count = len(_ASCII_ALPHA_RE.findall(sample))
    if cjk_count == 0 and alpha_count == 0:
        return str(default or "zh").strip().lower()
    if cjk_count > 0 and (cjk_count >= alpha_count or cjk_count >= 0.15 * (cjk_count + alpha_count)):
        return "zh"
    return "en"


def resolve_book_language(
    text: str,
    language: str = "auto",
    default: str = "en",
) -> str:
    """Resolve `'zh'` or `'en'` from explicit `'auto' | 'zh' | 'en'` flag or `detect_book_language`."""
    lang_norm = str(language or "auto").strip().lower()
    if lang_norm in ("zh", "en"):
        return lang_norm
    if lang_norm != "auto":
        raise ValueError(f"Unsupported language '{language}'. Expected 'auto', 'zh', or 'en'.")
    return detect_book_language(text, default=default)


def resolve_book_path(book: str, input_root: Optional[str] = None) -> str:
    """
    Resolve `book` as a literal file path first, falling back to `<input_root>/<book>`
    (default `pipeline/input/<book>`).
    """
    raw = str(book or "").strip()
    if raw and os.path.isfile(raw):
        return raw

    eff_root = input_root if input_root is not None else "pipeline/input"
    fallback = os.path.join(eff_root, raw)
    if raw and os.path.isfile(fallback):
        return fallback

    if input_root is None and raw:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        repo_fallback = os.path.join(repo_root, "pipeline", "input", raw)
        if os.path.isfile(repo_fallback):
            return repo_fallback

    raise FileNotFoundError(f"Book file not found at '{book}' or fallback '{fallback}'.")


__all__ = [
    "chunk_book_text",
    "dedup_terms",
    "detect_book_language",
    "match_entity_aliases",
    "normalize_alias_list",
    "resolve_book_language",
    "resolve_book_path",
    "strip_excluded_alias_spans",
]
