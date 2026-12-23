"""
Book Stage Segmentation, Sanitization, Near-Duplicate Clustering & Shared Repair Helpers
(`pipeline/miners/capsules/stage_splitter.py`).
"""

import json
import logging
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from pipeline.libs.llm_client import (
    call_chat_maybe_async as _call_chat_maybe_async,
    parse_llm_json_dict,
)
from pipeline.miners.capsules.prompts import (
    _EXTRACT_SYS_EN,
    _EXTRACT_SYS_ZH,
    _REPAIR_USER_EN,
    _REPAIR_USER_ZH,
)
from pipeline.miners.capsules.schema import GENERIC_FRAGMENT_TITLES

logger = logging.getLogger("concept_capsule_miner")

_STAGE_MARKER_LINE_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"^\s*={2,}\s*STAGE\s+([0-9]+|[IVXLCDM]+)(?:\s*[:：\-—]\s*(.+?))?\s*={2,}\s*$", re.IGNORECASE),
        "STAGE",
    ),
    (
        re.compile(r"^\s*第\s*([一二三四五六七八九十百零0-9]+)\s*([卷部阶段])(?:\s*[:：\-—\s]+(.*))?$"),
        "ZH",
    ),
    (
        re.compile(r"^\s*(Volume|Book|Stage)\s+([0-9]+|[IVXLCDM]+)(?:\s*[:：\-—\s]+(.*))?$", re.IGNORECASE),
        "EN",
    ),
)

_CHAPTER_MARKER_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"^\s*第\s*([一二三四五六七八九十百零0-9]+)\s*章\b(?:\s*[:：\-—.\s]*(.*))?$"),
        "ZH",
    ),
    (
        re.compile(r"^\s*Chapter\s+([0-9]+|[IVXLCDM]+)\b(?:\s*[:：\-—.\s]*(.*))?$", re.IGNORECASE),
        "EN",
    ),
)

_DISGUISE_CUE_RE = re.compile(
    r"(?:复方汤剂|伪装|假扮|扮作|替身|易容|错认|冒充|化装|"
    r"polyjuice|disguis|impersonat|mistaken\s+for|decoy|body\s+double)",
    flags=re.IGNORECASE,
)

_MARKDOWN_HEADING_PREFIX_RE = re.compile(r"^\s*#{1,6}\s*")
_MARKDOWN_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*+•]\s+|\d+[.)]\s+|•)")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")

_ZH_NUM_MAP: Dict[str, int] = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

_ZH_UNIT_MAP: Dict[str, int] = {"十": 10, "百": 100}

_ROMAN_MAP: Dict[str, int] = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}

_REPAIRABLE_ISSUE_CODES = frozenset(
    {
        "TOKEN_HARD_CAP_EXCEEDED",
        "TOKEN_TOO_TELEGRAPHIC",
        "HINDSIGHT_REVERSE_PATCH_WARNING",
        "ONE_HOP_DANGLING_OR_VARIANT_REF",
        "TITLE_SHORT_AMBIGUITY_RISK",
        "TITLE_TOO_SHORT_FRAGMENT",
        "TITLE_GENERIC_FRAGMENT",
        "MARKDOWN_LIST_FORBIDDEN",
        "FOURTH_WALL_SPOILER_FORBIDDEN",
        "SUBJECTIVE_ANCHOR_MISSING_WARNING",
        "SUBJECTIVE_PINK_ELEPHANT_SPOILER_WARNING",
        "COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY",
    }
)


def _parse_stage_number(token: str) -> Optional[int]:
    raw = str(token or "").strip()
    if not raw:
        return None
    if raw.isdigit():
        return int(raw)

    upper = raw.upper()
    if all(ch in _ROMAN_MAP for ch in upper):
        total = 0
        prev = 0
        for ch in reversed(upper):
            val = _ROMAN_MAP[ch]
            if val < prev:
                total -= val
            else:
                total += val
                prev = val
        return total if total > 0 else None

    total = 0
    curr = 0
    saw_zh = False
    for ch in raw:
        if ch in _ZH_NUM_MAP:
            curr = _ZH_NUM_MAP[ch]
            saw_zh = True
        elif ch in _ZH_UNIT_MAP:
            unit = _ZH_UNIT_MAP[ch]
            if curr == 0:
                curr = 1
            total += curr * unit
            curr = 0
            saw_zh = True
        else:
            return None
    if saw_zh:
        return total + curr
    return None


def _partition_chapters_into_stages(
    chapters: Sequence[Dict[str, Any]],
    *,
    target_auto_stages: int,
) -> List[Dict[str, Any]]:
    n_ch = len(chapters)
    k = max(1, min(int(target_auto_stages), n_ch))
    stages_out: List[Dict[str, Any]] = []
    cur = 0
    for s_idx in range(1, k + 1):
        rem_stages = k - s_idx + 1
        if s_idx == k:
            end = n_ch
        else:
            rem_chars = sum(len(ch["text"]) for ch in chapters[cur:])
            target_chars = rem_chars / float(rem_stages)
            end_limit = n_ch - (rem_stages - 1)
            cur_len = len(chapters[cur]["text"])
            end = cur + 1
            while end < end_limit:
                next_len = cur_len + len(chapters[end]["text"])
                if abs(next_len - target_chars) <= abs(cur_len - target_chars):
                    cur_len = next_len
                    end += 1
                else:
                    break

        bucket = chapters[cur:end]
        first_ch = bucket[0]
        last_ch = bucket[-1]
        if first_ch["kind"] == "ZH":
            span = (
                first_ch["token"]
                if len(bucket) == 1
                else f"{first_ch['token']}–{last_ch['token']}"
            )
        else:
            span = (
                f"Chapter {first_ch['raw_num']}"
                if len(bucket) == 1
                else f"Chapter {first_ch['raw_num']}–{last_ch['raw_num']}"
            )
        stages_out.append(
            {
                "stage": s_idx,
                "label": f"Stage {s_idx} ({span})",
                "text": "\n\n".join(ch["text"] for ch in bucket),
            }
        )
        cur = end
    return stages_out


def split_book_into_stages(
    book_text: str,
    stages: Optional[Union[str, Sequence[Any]]] = None,
    *,
    auto_chapter_stages: bool = True,
    target_auto_stages: int = 4,
    min_chapters_for_auto_split: int = 6,
) -> List[Dict[str, Any]]:
    """
    Segment `book_text` (or explicit `stages` spec/file) into ordered stage dictionaries
    `[{"stage": int, "label": str, "text": str}, ...]`.

    Priority:
      1. Explicit `stages` list/file;
      2. Explicit volume/stage headers (`=== STAGE N ===`, `第X卷/部/阶段`, `Volume/Book/Stage N`);
      3. Automatic balanced grouping of flat chapter headers (`第X章` / `Chapter N`) when
         `auto_chapter_stages=True` and distinct chapters >= `min_chapters_for_auto_split`;
      4. Single `Stage 0` fallback.
    """
    if int(target_auto_stages) < 1:
        raise ValueError(f"target_auto_stages must be >= 1, got {target_auto_stages}.")
    if int(min_chapters_for_auto_split) < 1:
        raise ValueError(
            f"min_chapters_for_auto_split must be >= 1, got {min_chapters_for_auto_split}."
        )

    if stages is not None:
        raw_stages: Any = stages
        if isinstance(stages, str):
            if os.path.isfile(stages):
                with open(stages, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                raw_stages = loaded.get("stages", loaded) if isinstance(loaded, Mapping) else loaded
            else:
                raise FileNotFoundError(f"Stages specification file not found: {stages}")

        parsed_list: List[Dict[str, Any]] = []
        for idx, item in enumerate(raw_stages or ()):
            if isinstance(item, str):
                txt = item.strip()
                if txt:
                    parsed_list.append({"stage": idx, "label": f"Stage {idx}", "text": txt})
            elif isinstance(item, Mapping):
                st_num = int(item.get("stage", item.get("stage_id", item.get("index", idx))))
                if st_num < 0:
                    raise ValueError(f"Stage index must be >= 0, got {st_num}.")
                txt = str(item.get("text") or item.get("content") or "").strip()
                if not txt:
                    continue
                lbl = str(item.get("label") or f"Stage {st_num}").strip()
                parsed_list.append({"stage": st_num, "label": lbl, "text": txt})
            else:
                raise TypeError(f"Unsupported stage item type: {type(item).__name__}.")

        merged_by_stage: Dict[int, Dict[str, Any]] = {}
        for entry in parsed_list:
            s_num = entry["stage"]
            if s_num not in merged_by_stage:
                merged_by_stage[s_num] = dict(entry)
            else:
                merged_by_stage[s_num]["text"] += "\n\n" + entry["text"]
        return [merged_by_stage[k] for k in sorted(merged_by_stage.keys())]

    raw_text = str(book_text or "")
    if not raw_text.strip():
        return []

    lines = raw_text.splitlines()
    markers: List[Tuple[int, int, str]] = []
    for line_idx, line in enumerate(lines):
        for pat, kind in _STAGE_MARKER_LINE_PATTERNS:
            m = pat.match(line)
            if m is None:
                continue
            if kind == "STAGE":
                s_num = _parse_stage_number(m.group(1))
                extra = (m.group(2) or "").strip()
                lbl = f"Stage {s_num}: {extra}" if extra else f"Stage {s_num}"
            elif kind == "ZH":
                s_num = _parse_stage_number(m.group(1))
                unit_lbl = m.group(2)
                extra = (m.group(3) or "").strip()
                base_lbl = f"第{m.group(1)}{unit_lbl}"
                lbl = f"{base_lbl} {extra}".strip()
            else:
                kw = m.group(1)
                s_num = _parse_stage_number(m.group(2))
                extra = (m.group(3) or "").strip()
                lbl = f"{kw} {m.group(2)}: {extra}" if extra else f"{kw} {m.group(2)}"
            if s_num is not None and s_num >= 0:
                markers.append((line_idx, s_num, lbl))
            break

    if not markers:
        if auto_chapter_stages:
            chap_headers: List[Dict[str, Any]] = []
            for line_idx, line in enumerate(lines):
                if len(line.strip()) > 64:
                    continue
                for pat, kind in _CHAPTER_MARKER_PATTERNS:
                    m = pat.match(line)
                    if m is None:
                        continue
                    raw_num = m.group(1).strip()
                    c_num = _parse_stage_number(raw_num)
                    if c_num is None or c_num < 0:
                        break
                    token = f"第{raw_num}章" if kind == "ZH" else f"Chapter {raw_num}"
                    if chap_headers:
                        prev = chap_headers[-1]
                        between = "\n".join(lines[prev["header_end"] + 1 : line_idx]).strip()
                        if prev["num"] == c_num and not between:
                            prev["header_end"] = line_idx
                            break
                    chap_headers.append(
                        {
                            "start_line": line_idx,
                            "header_end": line_idx,
                            "num": c_num,
                            "raw_num": raw_num,
                            "token": token,
                            "kind": kind,
                        }
                    )
                    break

            if len(chap_headers) >= int(min_chapters_for_auto_split):
                chapters: List[Dict[str, Any]] = []
                prologue = "\n".join(lines[: chap_headers[0]["start_line"]]).strip()
                for idx, ch in enumerate(chap_headers):
                    body_start = ch["header_end"] + 1
                    body_end = (
                        chap_headers[idx + 1]["start_line"]
                        if idx + 1 < len(chap_headers)
                        else len(lines)
                    )
                    body = "\n".join(lines[body_start:body_end]).strip()
                    if idx == 0 and prologue:
                        body = f"{prologue}\n\n{body}" if body else prologue
                    if not body:
                        body = ch["token"]
                    chapters.append(
                        {
                            "num": ch["num"],
                            "raw_num": ch["raw_num"],
                            "token": ch["token"],
                            "kind": ch["kind"],
                            "text": body,
                        }
                    )
                if len(chapters) >= int(min_chapters_for_auto_split):
                    return _partition_chapters_into_stages(
                        chapters,
                        target_auto_stages=int(target_auto_stages),
                    )

        return [{"stage": 0, "label": "Stage 0", "text": raw_text.strip()}]

    stage_buckets: Dict[int, Dict[str, Any]] = {}
    first_line, first_stage, _ = markers[0]
    if first_line > 0:
        prologue = "\n".join(lines[:first_line]).strip()
        if prologue:
            pro_stage = 0 if first_stage > 0 else first_stage
            stage_buckets[pro_stage] = {
                "stage": pro_stage,
                "label": f"Stage {pro_stage}",
                "text": prologue,
            }

    for idx, (start_line, s_num, lbl) in enumerate(markers):
        end_line = markers[idx + 1][0] if idx + 1 < len(markers) else len(lines)
        body = "\n".join(lines[start_line + 1 : end_line]).strip()
        if not body:
            continue
        if s_num not in stage_buckets:
            stage_buckets[s_num] = {"stage": s_num, "label": lbl, "text": body}
        else:
            stage_buckets[s_num]["text"] += "\n\n" + body

    if not stage_buckets:
        return [{"stage": 0, "label": "Stage 0", "text": raw_text.strip()}]

    return [stage_buckets[k] for k in sorted(stage_buckets.keys())]


def _parse_json_dict_strict(raw_text: str) -> Optional[Dict[str, Any]]:
    return parse_llm_json_dict(raw_text, default=None, wrap_list_key="items")


def _parse_json_dict(raw_text: str) -> Dict[str, Any]:
    return parse_llm_json_dict(raw_text, wrap_list_key="items")


def _norm_key(text: str) -> str:
    return re.sub(r"[·•・\-—_\s：:（）()【】\[\]、,，.。]+", "", str(text or "").strip()).lower()


_CONNECTOR_EDGE_RE = re.compile(r"^[与和的之在中对从到及并而]+|[与和的之在中对从到及并而]+$")
_EN_WORD_STOPWORDS = frozenset(
    {"the", "a", "an", "and", "or", "of", "in", "on", "at", "to", "for", "with", "under", "between"}
)


def _char_bigrams(s: str) -> Set[str]:
    if not s:
        return set()
    if len(s) < 2:
        return {s}
    return {s[i : i + 2] for i in range(len(s) - 1)}


def _longest_common_contiguous_substring(a: str, b: str) -> str:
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


def _are_near_duplicate_details(
    item_a: Mapping[str, Any],
    group_items: Sequence[Mapping[str, Any]],
    *,
    hub_terms_norm: Set[str],
) -> bool:
    title_a = str(item_a.get("canonical_title") or item_a.get("title") or "").strip()
    topic_a = str(item_a.get("topic_key") or "").strip()
    t_a = _norm_key(title_a)
    k_a = _norm_key(topic_a)
    words_a = {
        w
        for w in re.findall(r"[A-Za-z0-9]+", title_a.lower())
        if len(w) >= 2 and w not in _EN_WORD_STOPWORDS and w not in hub_terms_norm
    }
    bigrams_a = _char_bigrams(t_a)

    for item_b in group_items:
        title_b = str(item_b.get("canonical_title") or item_b.get("title") or "").strip()
        topic_b = str(item_b.get("topic_key") or "").strip()
        t_b = _norm_key(title_b)
        k_b = _norm_key(topic_b)

        if k_a and k_b and k_a == k_b:
            return True
        if t_a and t_b and t_a == t_b:
            return True

        if not t_a or not t_b:
            continue

        shorter, longer = (t_a, t_b) if len(t_a) <= len(t_b) else (t_b, t_a)
        if len(shorter) >= 4 and shorter in longer and shorter not in hub_terms_norm:
            return True

        bigrams_b = _char_bigrams(t_b)
        bg_union = len(bigrams_a | bigrams_b)
        if bg_union > 0 and (len(bigrams_a & bigrams_b) / float(bg_union)) >= 0.50:
            return True

        if words_a and not _CJK_CHAR_RE.search(title_a) and not _CJK_CHAR_RE.search(title_b):
            words_b = {
                w
                for w in re.findall(r"[A-Za-z0-9]+", title_b.lower())
                if len(w) >= 2 and w not in _EN_WORD_STOPWORDS and w not in hub_terms_norm
            }
            if len(words_a) >= 2 and len(words_b) >= 2:
                w_union = len(words_a | words_b)
                if w_union > 0 and (len(words_a & words_b) / float(w_union)) >= 0.50:
                    return True

        lcs_raw = _longest_common_contiguous_substring(t_a, t_b)
        lcs_stem = _CONNECTOR_EDGE_RE.sub("", lcs_raw)
        if (
            len(lcs_stem) >= 4
            and lcs_stem not in hub_terms_norm
            and (len(lcs_stem) / float(min(len(t_a), len(t_b)))) >= 0.40
        ):
            return True

    return False


def _choose_best_group_title(cand_titles: Sequence[str], fallback: str) -> str:
    cleaned = [t for t in cand_titles if t]
    valid = [t for t in cleaned if len(t) > 1 and t.lower() not in GENERIC_FRAGMENT_TITLES]
    pool = valid or cleaned
    if not pool:
        return fallback
    counts: Dict[str, int] = {}
    for t in pool:
        counts[t] = counts.get(t, 0) + 1

    def _score(t: str) -> Tuple[int, int, int, int]:
        cjk_n = len(_CJK_CHAR_RE.findall(t))
        en_words = len([w for w in re.split(r"\s+", t) if w])
        is_concise = int(
            (cjk_n > 0 and 3 <= len(t) <= 12) or (cjk_n == 0 and 2 <= en_words <= 7)
        )
        not_too_short = int(len(t) >= 3)
        freq = counts.get(t, 1)
        length_penalty = -abs(len(t) - 6)
        return (is_concise, not_too_short, freq, length_penalty)

    return max(dict.fromkeys(pool), key=_score)


def _merge_impulses(dst: Dict[str, float], incoming: Mapping[str, float]) -> Dict[str, float]:
    for k, v in incoming.items():
        if k not in dst or float(v) > dst[k]:
            dst[k] = float(v)
    return dst


def _slugify_id(raw: str, fallback: str = "cap") -> str:
    s = re.sub(r"[^\w]+", "_", str(raw or "").strip().lower()).strip("_")
    return s or fallback


def sanitize_capsule_text(text: str) -> str:
    """
    Deterministically convert stray Markdown bullets/headings/multiline breaks into
    clean single-paragraph flowing prose suitable for `Gearbox P_prose`.
    """
    raw = str(text or "").strip()
    if not raw:
        return ""
    has_cjk = bool(_CJK_CHAR_RE.search(raw))
    cleaned_lines: List[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        s = _MARKDOWN_HEADING_PREFIX_RE.sub("", s).strip()
        while _MARKDOWN_BULLET_PREFIX_RE.match(s):
            s = _MARKDOWN_BULLET_PREFIX_RE.sub("", s, count=1).strip()
        if s:
            cleaned_lines.append(s)

    if not cleaned_lines:
        return ""

    out_parts: List[str] = []
    for idx, line in enumerate(cleaned_lines):
        if idx < len(cleaned_lines) - 1 and line[-1] not in ".!?。！？；;:：":
            line = line + ("。" if has_cjk else ".")
        out_parts.append(line)

    joined = ("" if has_cjk else " ").join(out_parts)
    joined = re.sub(r"\s+", " ", joined).strip()
    return joined


def sanitize_capsule_title(title: str) -> str:
    s = str(title or "").strip()
    s = _MARKDOWN_HEADING_PREFIX_RE.sub("", s).strip()
    s = _MARKDOWN_BULLET_PREFIX_RE.sub("", s).strip()
    return s.strip("\"'“”‘’`")


def _format_ledger_for_prompt(ledger: Sequence[Mapping[str, Any]]) -> str:
    if not ledger:
        return "(none)"
    lines = []
    for entry in ledger:
        lines.append(
            f"- title={entry['title']} | topic_key={entry['topic_key']} | min_stage={entry['min_stage']}"
        )
    return "\n".join(lines)


def _matches_focus(item: Mapping[str, Any], focus_terms: Sequence[str]) -> bool:
    if not focus_terms:
        return False
    hay = " ".join(
        [
            str(item.get("canonical_title") or ""),
            str(item.get("topic_key") or ""),
            str(item.get("prose_summary") or ""),
        ]
    ).lower()
    return any(t.lower() in hay for t in focus_terms if t)


def _normalize_impulse(raw: Any) -> Dict[str, float]:
    if not isinstance(raw, Mapping):
        return {}
    out: Dict[str, float] = {}
    for k, v in raw.items():
        ks = str(k or "").strip()
        if ks:
            try:
                out[ks] = float(v)
            except (TypeError, ValueError):
                continue
    return out


async def _run_targeted_repair_pass(
    llm_client: Any,
    *,
    lang: str,
    flagged_payload: Sequence[Mapping[str, Any]],
    canonical_titles: Sequence[str],
    rec_by_id: Mapping[str, Dict[str, Any]],
) -> Tuple[bool, int]:
    if not flagged_payload:
        return False, 0
    sys_prompt = _EXTRACT_SYS_ZH if lang == "zh" else _EXTRACT_SYS_EN
    repair_tmpl = _REPAIR_USER_ZH if lang == "zh" else _REPAIR_USER_EN
    try:
        raw_repair = await _call_chat_maybe_async(
            llm_client,
            [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": repair_tmpl.format(
                        canonical_titles=json.dumps(list(canonical_titles), ensure_ascii=False),
                        flagged_json=json.dumps(list(flagged_payload), ensure_ascii=False, indent=2),
                    ),
                },
            ],
            temperature=0.15,
            json_mode=True,
        )
    except Exception as exc:
        logger.warning(f"Targeted repair pass failed: {exc}")
        raw_repair = ""
    rep_data = _parse_json_dict(raw_repair)
    fixed_count = 0
    for upd in rep_data.get("capsules") or rep_data.get("items") or ():
        if not isinstance(upd, Mapping):
            continue
        cid = str(upd.get("capsule_id") or "").strip()
        if cid not in rec_by_id:
            continue
        new_title = sanitize_capsule_title(str(upd.get("title") or rec_by_id[cid]["title"]))
        new_txt = sanitize_capsule_text(str(upd.get("text") or upd.get("prose_summary") or ""))
        changed = False
        if new_title and new_title != rec_by_id[cid]["title"]:
            rec_by_id[cid]["title"] = new_title
            changed = True
        if new_txt and new_txt != rec_by_id[cid]["text"]:
            rec_by_id[cid]["text"] = new_txt
            changed = True
        if changed:
            fixed_count += 1
    return True, fixed_count


__all__ = [
    "sanitize_capsule_text",
    "sanitize_capsule_title",
    "split_book_into_stages",
]
