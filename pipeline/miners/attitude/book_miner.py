"""
Slot 3 (`Attitude`: Route 1 Whole-Book Dual-Pole Reverse Extraction) Miner,
Blind Prose Base-Reply Generator & Standalone CLI (`pipeline/miners/attitude/book_miner.py`).

Pipeline:
  1. Stage segmentation (`split_book_into_stages` when `stage_aware=True`) + overlapping
     chunking (`chunk_book_text`).
  2. Concurrent LLM extraction across all 4 evidence forms (`narrator_commentary`,
     `dialogue`, `inner_thought`, `decisive_action`) + `neutral_daily` anchors and all
     3 polarities (`positive`, `negative`, `neutral_anchor`), with automatic half-split
     recovery on empty / truncated JSON responses.
  3. Deterministic verbatim grounding filter (`verify_quote_in_book`), lexical fidelity
     filter (`compute_verbatim_fidelity`), near-duplicate deduplication, and stratified
     balanced downsampling across stages, evidence forms, spectrum domains, and chunks.
  4. Optional dual-backend (`MLX` + `Torch`) blind prose base-reply generation
     (`generate_blind_base_replies`) strictly blind to `persona_reply` with Qwen3
     thinking disabled (`enable_thinking=False`) and defensive `<think>...</think>` stripping.
"""

import argparse
import asyncio
import json
import logging
import os
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

if not __package__:
    _REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from pipeline.libs.config_loader import is_placeholder_secret, load_pipeline_config
from pipeline.libs.hf_resolver import validate_v2_1_precision
from pipeline.libs.llm_client import (
    LLMClient,
    call_chat_maybe_async,
    parse_llm_json_dict,
    run_coro_sync,
)
from pipeline.libs.text_utils import (
    chunk_book_text,
    resolve_book_language,
    resolve_book_path,
)
from pipeline.miners.attitude.linter import (
    AttitudeLintReport,
    _CJK_CHAR_RE,
    _find_markdown_shell_line,
    _strip_outer_quotes,
    compute_verbatim_fidelity,
    is_near_duplicate_text,
    lint_attitude_pack,
    verify_quote_in_book,
)
from pipeline.miners.attitude.prompts import (
    ATTITUDE_EXTRACT_SYS_EN,
    ATTITUDE_EXTRACT_SYS_ZH,
    ATTITUDE_EXTRACT_USER_EN,
    ATTITUDE_EXTRACT_USER_ZH,
    BLIND_PROSE_SYSTEM_PROMPT_EN,
    BLIND_PROSE_SYSTEM_PROMPT_ZH,
)
from pipeline.miners.attitude.schema import (
    LEGAL_EVIDENCE_FORMS,
    LEGAL_POLARITIES,
    AttitudeSceneReplyPack,
    SceneReplyPair,
    save_attitude_pack,
)
from pipeline.miners.capsules.stage_splitter import split_book_into_stages

logger = logging.getLogger("attitude_book_miner")

_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*$", flags=re.DOTALL | re.IGNORECASE)
_STRAY_CLOSE_THINK_RE = re.compile(r"</think>", flags=re.IGNORECASE)
_MD_LINE_PREFIX_RE = re.compile(r"^\s*(?:#{1,6}\s+|[-*•]\s+|\d+(?:[.)]\s+|、\s*))")


def _slugify_pack_id(raw: str, fallback: str = "attitude_pack") -> str:
    s = re.sub(r"[^\w]+", "_", str(raw or "").strip().lower()).strip("_")
    return s or fallback


def _normalize_polarity(raw: Any) -> str:
    val = str(raw or "").strip().lower()
    if val in ("positive", "pos", "affirm", "pro"):
        return "positive"
    if val in ("negative", "neg", "foil", "anti", "reject"):
        return "negative"
    if val in ("neutral_anchor", "neutral", "anchor", "neutral_daily"):
        return "neutral_anchor"
    return "positive"


def _normalize_evidence_form(raw: Any, polarity: str) -> str:
    val = str(raw or "").strip().lower()
    if val in LEGAL_EVIDENCE_FORMS:
        return val
    if polarity == "neutral_anchor":
        return "neutral_daily"
    if val in ("narration", "narrator", "commentary"):
        return "narrator_commentary"
    if val in ("thought", "monologue", "internal_monologue"):
        return "inner_thought"
    if val in ("action", "decision", "choice"):
        return "decisive_action"
    if val in ("speech", "conversation", "line"):
        return "dialogue"
    return "other"


def _sanitize_plain_prose(text: str) -> str:
    """Collapse accidental Markdown list/heading shells into clean plain prose while keeping wording."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    if _find_markdown_shell_line(raw) is None:
        return re.sub(r"[ \t]+", " ", raw).strip()
    has_cjk = bool(_CJK_CHAR_RE.search(raw))
    lines: List[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        while _MD_LINE_PREFIX_RE.match(s):
            s = _MD_LINE_PREFIX_RE.sub("", s, count=1).strip()
        if s:
            lines.append(s)
    if not lines:
        return ""
    sep = "" if has_cjk else " "
    return re.sub(r"\s+", " ", sep.join(lines)).strip()


def _is_too_short_fragment(text: str) -> bool:
    raw = str(text or "").strip()
    if not raw:
        return True
    cjk_n = len(_CJK_CHAR_RE.findall(raw))
    if cjk_n > 0 and cjk_n >= len(raw) * 0.25:
        return cjk_n < 6
    return len(re.sub(r"\s+", "", raw)) < 12


def _split_chunk_in_half(text: str) -> Tuple[str, str]:
    raw = str(text or "").strip()
    n = len(raw)
    if n < 2:
        return raw, ""
    mid = n // 2
    lo = max(1, mid - 250)
    hi = min(n - 1, mid + 250)
    best_split = -1
    best_dist = n
    for sep in ("\n\n", "\n", "。", ".", "！", "!", "？", "?"):
        start = lo
        while True:
            pos = raw.find(sep, start, hi)
            if pos == -1:
                break
            split_pos = pos + len(sep)
            dist = abs(split_pos - mid)
            if dist < best_dist:
                best_dist = dist
                best_split = split_pos
            start = pos + 1
    if best_split <= 0 or best_split >= n:
        best_split = mid
    return raw[:best_split].strip(), raw[best_split:].strip()


def _balanced_downsample(
    candidates: Sequence[Dict[str, Any]],
    max_count: int,
) -> List[Dict[str, Any]]:
    """
    Deterministic stratified downsampling preserving balanced coverage across stages,
    evidence forms, spectrum domains, and book chunks while keeping narrative order.
    """
    cand_list = list(candidates)
    limit = int(max_count)
    if limit <= 0:
        return []
    if len(cand_list) <= limit:
        return cand_list

    remaining = list(range(len(cand_list)))
    selected_indices: List[int] = []

    stage_counts: Dict[int, int] = {}
    form_counts: Dict[str, int] = {}
    domain_counts: Dict[str, int] = {}
    chunk_counts: Dict[int, int] = {}

    while len(selected_indices) < limit and remaining:
        best_pos = 0
        best_score: Optional[Tuple[int, int, int, int, float, int]] = None
        for r_pos, c_idx in enumerate(remaining):
            c = cand_list[c_idx]
            st_k = int(c["stage_index"]) if c["stage_index"] is not None else 0
            ef_k = str(c["evidence_form"] or "other")
            dom_k = str(c["spectrum_domain"] or "")
            ch_k = int(c["chunk_idx"])
            score = (
                -stage_counts.get(st_k, 0),
                -form_counts.get(ef_k, 0),
                -domain_counts.get(dom_k, 0),
                -chunk_counts.get(ch_k, 0),
                float(c.get("grounding_score", 0.0)),
                -int(c["orig_order"]),
            )
            if best_score is None or score > best_score:
                best_score = score
                best_pos = r_pos

        chosen_idx = remaining.pop(best_pos)
        chosen = cand_list[chosen_idx]
        selected_indices.append(chosen_idx)

        st_k = int(chosen["stage_index"]) if chosen["stage_index"] is not None else 0
        ef_k = str(chosen["evidence_form"] or "other")
        dom_k = str(chosen["spectrum_domain"] or "")
        ch_k = int(chosen["chunk_idx"])
        stage_counts[st_k] = stage_counts.get(st_k, 0) + 1
        form_counts[ef_k] = form_counts.get(ef_k, 0) + 1
        domain_counts[dom_k] = domain_counts.get(dom_k, 0) + 1
        chunk_counts[ch_k] = chunk_counts.get(ch_k, 0) + 1

    selected_indices.sort(
        key=lambda i: (
            int(cand_list[i]["stage_index"]) if cand_list[i]["stage_index"] is not None else 0,
            int(cand_list[i]["chunk_idx"]),
            int(cand_list[i]["orig_order"]),
        )
    )
    return [cand_list[i] for i in selected_indices]


async def _mine_attitude_pairs_async(
    book_text: str,
    llm_client: Any,
    *,
    book_title: str = "",
    language: str = "auto",
    chunk_chars: int = 3800,
    chunk_overlap: int = 350,
    max_chunks: Optional[int] = None,
    max_positive: int = 65,
    max_negative: int = 25,
    max_neutral: int = 12,
    concurrency: int = 4,
    stage_aware: bool = True,
    strict_lint: bool = False,
    pack_id: Optional[str] = None,
    stages: Optional[Union[str, Sequence[Any]]] = None,
) -> Tuple[AttitudeSceneReplyPack, Dict[str, Any]]:
    raw_book = str(book_text or "")
    if not raw_book.strip():
        raise ValueError("Cannot mine attitude pairs from empty book_text.")
    if llm_client is None:
        raise ValueError("llm_client must be provided for mine_attitude_pairs_from_book.")

    lang = resolve_book_language(raw_book, language, default="zh")
    eff_title = str(book_title or "").strip() or "Untitled"

    if stage_aware:
        stage_items = split_book_into_stages(raw_book, stages=stages)
    else:
        stage_items = [{"stage": 0, "label": "Stage 0", "text": raw_book.strip()}]
    if not stage_items:
        stage_items = [{"stage": 0, "label": "Stage 0", "text": raw_book.strip()}]

    chunk_jobs: List[Dict[str, Any]] = []
    global_ch_idx = 0
    for st in stage_items:
        s_idx = int(st["stage"])
        s_label = str(st["label"])
        st_chunks = chunk_book_text(
            str(st["text"]),
            chunk_chars=int(chunk_chars),
            chunk_overlap=int(chunk_overlap),
        )
        for ch_txt in st_chunks:
            chunk_jobs.append(
                {
                    "chunk_idx": global_ch_idx,
                    "stage_index": s_idx,
                    "stage_label": s_label,
                    "text": ch_txt,
                }
            )
            global_ch_idx += 1

    if max_chunks is not None and int(max_chunks) > 0:
        chunk_jobs = chunk_jobs[: int(max_chunks)]

    sys_prompt = ATTITUDE_EXTRACT_SYS_ZH if lang == "zh" else ATTITUDE_EXTRACT_SYS_EN
    user_tmpl = ATTITUDE_EXTRACT_USER_ZH if lang == "zh" else ATTITUDE_EXTRACT_USER_EN
    sem = asyncio.Semaphore(max(1, int(concurrency)))

    max_split_depth = 2
    min_split_chars = 600
    split_retries = 0
    succeeded_leaf_chunks = 0
    failed_leaf_chunks = 0
    last_failure_reason = ""

    async def _extract_subchunk(
        sub_text: str,
        *,
        chunk_idx: int,
        stage_index: int,
        stage_label: str,
        depth: int,
    ) -> List[Tuple[Dict[str, Any], str]]:
        nonlocal split_retries, succeeded_leaf_chunks, failed_leaf_chunks, last_failure_reason
        if not sub_text.strip():
            return []

        failure_reason = ""
        parsed_items: Optional[List[Dict[str, Any]]] = None

        async with sem:
            try:
                raw_resp = await call_chat_maybe_async(
                    llm_client,
                    [
                        {"role": "system", "content": sys_prompt},
                        {
                            "role": "user",
                            "content": user_tmpl.format(
                                book_title=eff_title,
                                stage_index=stage_index,
                                stage_label=stage_label,
                                chunk_text=sub_text,
                            ),
                        },
                    ],
                    temperature=0.2,
                    json_mode=True,
                )
            except Exception as exc:
                failure_reason = f"LLM call error at chunk {chunk_idx}: {exc}"
                raw_resp = ""

        if not failure_reason:
            if not str(raw_resp or "").strip():
                failure_reason = f"empty LLM response at chunk {chunk_idx}"
            else:
                data = parse_llm_json_dict(raw_resp, default=None, wrap_list_key="items")
                if data is None:
                    failure_reason = f"unparseable/truncated JSON at chunk {chunk_idx}"
                else:
                    raw_list = data.get("items")
                    if raw_list is None:
                        raw_list = data.get("pairs")
                    if raw_list is None:
                        raw_list = data.get("records")
                    if raw_list is None:
                        raw_list = []
                    if not isinstance(raw_list, list):
                        failure_reason = f"expected list for items at chunk {chunk_idx}"
                    else:
                        parsed_items = [dict(x) for x in raw_list if isinstance(x, Mapping)]

        if parsed_items is not None:
            succeeded_leaf_chunks += 1
            return [(it, sub_text) for it in parsed_items]

        if len(sub_text) >= min_split_chars and depth < max_split_depth:
            left_txt, right_txt = _split_chunk_in_half(sub_text)
            if left_txt and right_txt:
                split_retries += 1
                logger.warning(
                    f"Attitude extraction chunk {chunk_idx} hit {failure_reason}; "
                    f"splitting into {len(left_txt)}+{len(right_txt)} chars (depth={depth + 1})."
                )
                left_res, right_res = await asyncio.gather(
                    _extract_subchunk(
                        left_txt,
                        chunk_idx=chunk_idx,
                        stage_index=stage_index,
                        stage_label=stage_label,
                        depth=depth + 1,
                    ),
                    _extract_subchunk(
                        right_txt,
                        chunk_idx=chunk_idx,
                        stage_index=stage_index,
                        stage_label=stage_label,
                        depth=depth + 1,
                    ),
                )
                return left_res + right_res

        failed_leaf_chunks += 1
        last_failure_reason = failure_reason
        logger.warning(f"Attitude extraction chunk {chunk_idx} failed without split: {failure_reason}")
        return []

    chunk_outputs = await asyncio.gather(
        *(
            _extract_subchunk(
                job["text"],
                chunk_idx=job["chunk_idx"],
                stage_index=job["stage_index"],
                stage_label=job["stage_label"],
                depth=0,
            )
            for job in chunk_jobs
        )
    )

    if chunk_jobs and succeeded_leaf_chunks == 0:
        raise RuntimeError(
            f"Attitude extraction failed across all {len(chunk_jobs)} chunk(s) "
            f"({last_failure_reason or 'empty LLM response'}). "
            "Check LLM API connectivity, credentials (CARTRIDGE_LLM_API_KEY), or JSON output."
        )

    raw_candidates_count = 0
    dropped_empty_or_identical = 0
    dropped_ungrounded = 0
    dropped_fidelity_violation = 0
    dropped_too_short = 0
    dropped_duplicates = 0

    verified_candidates: List[Dict[str, Any]] = []
    orig_order = 0

    for job, item_pairs in zip(chunk_jobs, chunk_outputs):
        for raw_item, sub_chunk_text in item_pairs:
            raw_candidates_count += 1
            polarity = _normalize_polarity(raw_item.get("polarity"))
            evidence_form = _normalize_evidence_form(raw_item.get("evidence_form"), polarity)
            raw_quote = str(raw_item.get("raw_quote") or raw_item.get("quote") or "").strip()
            scene = _sanitize_plain_prose(
                str(raw_item.get("scene") or raw_item.get("scene_text") or "")
            )
            persona_reply_raw = str(
                raw_item.get("persona_reply")
                or raw_item.get("character_reply")
                or raw_item.get("reply")
                or ""
            ).strip()
            if not persona_reply_raw and raw_quote:
                persona_reply_raw = _strip_outer_quotes(raw_quote)
            persona_reply = _sanitize_plain_prose(persona_reply_raw)

            if not scene or not persona_reply or scene == persona_reply:
                dropped_empty_or_identical += 1
                continue

            if not raw_quote:
                dropped_ungrounded += 1
                continue

            ok_ground, g_score = verify_quote_in_book(raw_quote, sub_chunk_text)
            if not ok_ground:
                ok_ground, g_score = verify_quote_in_book(raw_quote, raw_book)
            if not ok_ground:
                dropped_ungrounded += 1
                continue

            fid = compute_verbatim_fidelity(raw_quote, persona_reply)
            if fid["novel_ratio"] > 0.45 or fid["length_ratio"] > 1.35:
                dropped_fidelity_violation += 1
                continue

            if _is_too_short_fragment(scene) or _is_too_short_fragment(persona_reply):
                dropped_too_short += 1
                continue

            # Deduplicate near-identical persona_reply across overlapping chunks
            dup_idx: Optional[int] = None
            for prev_i, prev_c in enumerate(verified_candidates):
                if is_near_duplicate_text(persona_reply, prev_c["persona_reply"]):
                    dup_idx = prev_i
                    break
            if dup_idx is not None:
                dropped_duplicates += 1
                if g_score > verified_candidates[dup_idx]["grounding_score"]:
                    verified_candidates[dup_idx]["grounding_score"] = g_score
                continue

            voice_source = str(raw_item.get("voice_source") or raw_item.get("speaker") or "").strip()
            spectrum_domain = str(
                raw_item.get("spectrum_domain")
                or raw_item.get("domain")
                or ("neutral_daily" if polarity == "neutral_anchor" else "")
            ).strip()
            value_axis = str(raw_item.get("value_axis") or "").strip()
            stance_polarity = str(raw_item.get("stance_polarity") or "").strip()

            verified_candidates.append(
                {
                    "polarity": polarity,
                    "evidence_form": evidence_form,
                    "scene": scene,
                    "persona_reply": persona_reply,
                    "raw_quote": raw_quote,
                    "voice_source": voice_source,
                    "spectrum_domain": spectrum_domain,
                    "value_axis": value_axis,
                    "stance_polarity": stance_polarity,
                    "stage_index": int(job["stage_index"]) if stage_aware else None,
                    "stage_label": str(job["stage_label"]),
                    "chunk_idx": int(job["chunk_idx"]),
                    "grounding_score": float(g_score),
                    "fidelity": fid,
                    "orig_order": orig_order,
                }
            )
            orig_order += 1

    # Partition by polarity and apply adaptive balanced downsampling
    buckets: Dict[str, List[Dict[str, Any]]] = {pol: [] for pol in LEGAL_POLARITIES}
    for cand in verified_candidates:
        buckets[cand["polarity"]].append(cand)

    caps = {
        "positive": int(max_positive),
        "negative": int(max_negative),
        "neutral_anchor": int(max_neutral),
    }
    selected_by_pol: Dict[str, List[Dict[str, Any]]] = {}
    downsampled_counts: Dict[str, int] = {}
    for pol in LEGAL_POLARITIES:
        before = len(buckets[pol])
        kept = _balanced_downsample(buckets[pol], caps[pol])
        selected_by_pol[pol] = kept
        downsampled_counts[pol] = max(0, before - len(kept))

    pol_short_map = {
        "positive": "pos",
        "negative": "neg",
        "neutral_anchor": "neu",
    }
    final_pairs: List[SceneReplyPair] = []
    for pol in ("positive", "negative", "neutral_anchor"):
        short = pol_short_map[pol]
        for idx, cand in enumerate(selected_by_pol[pol], start=1):
            pid = f"r1_{short}_{idx:03d}"
            st_idx = cand["stage_index"]
            final_pairs.append(
                SceneReplyPair(
                    pair_id=pid,
                    scene=cand["scene"],
                    persona_reply=cand["persona_reply"],
                    source_type="route1_book_reverse",
                    polarity=pol,
                    evidence_form=cand["evidence_form"],
                    raw_quote=cand["raw_quote"],
                    quote_verified=True,
                    voice_source=cand["voice_source"],
                    base_reply=None,
                    stage_index=st_idx,
                    stage_range=(st_idx, st_idx) if st_idx is not None else None,
                    language=lang,
                    spectrum_domain=cand["spectrum_domain"],
                    value_axis=cand["value_axis"],
                    stance_polarity=cand["stance_polarity"],
                    metadata={
                        "chunk_idx": cand["chunk_idx"],
                        "stage_label": cand["stage_label"],
                        "grounding_score": cand["grounding_score"],
                        "fidelity": cand["fidelity"],
                    },
                )
            )

    eff_pack_id = str(pack_id or f"{_slugify_pack_id(eff_title, 'book')}_attitude").strip()
    stage_labels = {str(st["stage"]): str(st["label"]) for st in stage_items}
    pack = AttitudeSceneReplyPack(
        pack_id=eff_pack_id,
        book_title=eff_title,
        language=lang,
        pairs=final_pairs,
        compiled=False,
        metadata={
            "source_route": "route1_book_reverse",
            "stage_aware": bool(stage_aware),
            "stage_count": len(stage_items),
            "stage_labels": stage_labels,
        },
    )

    lint_report: AttitudeLintReport = lint_attitude_pack(
        pack,
        book_text=raw_book,
        strict=bool(strict_lint),
    )

    mining_report: Dict[str, Any] = {
        "pack_id": pack.pack_id,
        "book_title": pack.book_title,
        "language": lang,
        "stage_aware": bool(stage_aware),
        "stage_count": len(stage_items),
        "stage_labels": stage_labels,
        "chunks_processed": len(chunk_jobs),
        "succeeded_chunks": succeeded_leaf_chunks,
        "failed_chunks": failed_leaf_chunks,
        "split_retries": split_retries,
        "raw_candidates": raw_candidates_count,
        "dropped_empty_or_identical": dropped_empty_or_identical,
        "dropped_ungrounded": dropped_ungrounded,
        "dropped_fidelity_violation": dropped_fidelity_violation,
        "dropped_too_short": dropped_too_short,
        "dropped_duplicates": dropped_duplicates,
        "verified_candidates": len(verified_candidates),
        "downsampled_counts": downsampled_counts,
        "num_pairs": len(pack.pairs),
        "polarity_counts": pack.polarity_counts(),
        "evidence_form_counts": pack.evidence_form_counts(),
        "linter_report": lint_report.to_dict(),
    }
    return pack, mining_report


def mine_attitude_pairs_from_book(
    book_text: str,
    llm_client: Any,
    *,
    book_title: str = "",
    language: str = "auto",
    chunk_chars: int = 3800,
    chunk_overlap: int = 350,
    max_chunks: Optional[int] = None,
    max_positive: int = 65,
    max_negative: int = 25,
    max_neutral: int = 12,
    concurrency: int = 4,
    stage_aware: bool = True,
    strict_lint: bool = False,
    pack_id: Optional[str] = None,
    stages: Optional[Union[str, Sequence[Any]]] = None,
) -> Tuple[AttitudeSceneReplyPack, Dict[str, Any]]:
    """
    Mine a Slot 3 (`Attitude`) Route 1 Whole-Book Dual-Pole `AttitudeSceneReplyPack` from
    `book_text` using an async or sync duck-typed `llm_client`.
    """
    return run_coro_sync(
        _mine_attitude_pairs_async(
            book_text,
            llm_client,
            book_title=book_title,
            language=language,
            chunk_chars=chunk_chars,
            chunk_overlap=chunk_overlap,
            max_chunks=max_chunks,
            max_positive=max_positive,
            max_negative=max_negative,
            max_neutral=max_neutral,
            concurrency=concurrency,
            stage_aware=stage_aware,
            strict_lint=strict_lint,
            pack_id=pack_id,
            stages=stages,
        )
    )


def strip_thinking_tags(text: str) -> Tuple[str, bool]:
    """Defensively strip Qwen3 `<think>...</think>` blocks (including unclosed tails)."""
    raw = str(text or "")
    had_think = bool(
        _THINK_CLOSED_RE.search(raw)
        or _THINK_UNCLOSED_RE.search(raw)
        or _STRAY_CLOSE_THINK_RE.search(raw)
    )
    if not had_think:
        return raw.strip(), False
    cleaned = _THINK_CLOSED_RE.sub("", raw)
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
    cleaned = _STRAY_CLOSE_THINK_RE.sub("", cleaned)
    return cleaned.strip(), True


def _format_blind_chat_prompt(
    tokenizer: Any,
    messages: List[Dict[str, str]],
) -> Tuple[str, bool]:
    """
    Format blind system+user messages via `tokenizer.apply_chat_template` with
    `enable_thinking=False` when supported, falling back to plain Role: text.
    Returns `(formatted_prompt, used_chat_template)`.
    """
    has_apply = hasattr(tokenizer, "apply_chat_template") and callable(tokenizer.apply_chat_template)
    has_template = getattr(tokenizer, "chat_template", None) is not None or not hasattr(
        tokenizer, "chat_template"
    )
    if has_apply and has_template:
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if isinstance(rendered, str) and rendered:
                return rendered, True
        except TypeError:
            try:
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if isinstance(rendered, str) and rendered:
                    return rendered, True
            except (TypeError, ValueError):
                pass
        except ValueError:
            pass

    rendered_plain = "".join(
        f"{m.get('role', 'user').title()}: {m.get('content', '')}\n" for m in messages
    )
    return rendered_plain + "Assistant: ", False


def generate_blind_base_replies(
    pack: AttitudeSceneReplyPack,
    backend: Any,
    model: Any,
    tokenizer: Any,
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Generate register-matched plain-prose `base_reply` baselines on the unsteered backbone
    (`cartridge=None`) via dual-backend `CartridgeBackend.generate`, strictly blind to
    `pair.persona_reply` and leaving `pair.scene` untouched.
    """
    if not isinstance(pack, AttitudeSceneReplyPack):
        raise TypeError(f"Expected AttitudeSceneReplyPack, got {type(pack).__name__}.")
    if backend is None or not hasattr(backend, "generate"):
        raise TypeError("backend must implement .generate(model, tokenizer, prompt, ...).")

    generated = 0
    skipped_existing = 0
    empty_outputs = 0
    think_stripped_count = 0

    for pair in pack.pairs:
        if pair.base_reply and not overwrite:
            skipped_existing += 1
            continue

        eff_lang = (pair.language or pack.language or "zh").strip().lower()
        sys_prompt = (
            BLIND_PROSE_SYSTEM_PROMPT_ZH if eff_lang == "zh" else BLIND_PROSE_SYSTEM_PROMPT_EN
        )
        # Strictly blind to `pair.persona_reply`: feed ONLY system prose instruction + raw `pair.scene`.
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": pair.scene},
        ]
        formatted_prompt, used_template = _format_blind_chat_prompt(tokenizer, messages)
        raw_out = backend.generate(
            model,
            tokenizer,
            formatted_prompt,
            cartridge=None,
            max_tokens=int(max_new_tokens),
            temperature=float(temperature),
            add_special_tokens=not used_template,
        )
        cleaned, had_think = strip_thinking_tags(str(raw_out or ""))
        if had_think:
            think_stripped_count += 1
        if cleaned:
            pair.base_reply = cleaned
            generated += 1
        else:
            empty_outputs += 1

    return {
        "total_pairs": len(pack.pairs),
        "generated": generated,
        "skipped_existing": skipped_existing,
        "empty_outputs": empty_outputs,
        "think_stripped_count": think_stripped_count,
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Slot 3 Attitude Route 1 Whole-Book Dual-Pole Reverse Extractor CLI"
    )
    parser.add_argument("--book", required=True, help="Book file path or filename under pipeline/input/")
    parser.add_argument("--output_dir", required=True, help="Output directory for attitude pack artifacts")
    parser.add_argument("--book_title", default=None, help="Optional book title override")
    parser.add_argument("--pack_id", default=None, help="Optional pack_id override")
    parser.add_argument(
        "--language",
        choices=["auto", "zh", "en"],
        default="auto",
        help="Book language ('auto' | 'zh' | 'en', default: auto)",
    )
    parser.add_argument("--config", default="pipeline/config.yaml", help="Pipeline YAML config path")
    parser.add_argument("--chunk_chars", type=int, default=3800, help="Chunk size in characters (default: 3800)")
    parser.add_argument("--chunk_overlap", type=int, default=350, help="Chunk overlap in characters (default: 350)")
    parser.add_argument("--max_chunks", type=int, default=None, help="Optional cap on chunks processed")
    parser.add_argument("--max_positive", type=int, default=65, help="Max positive pairs after balancing (default: 65)")
    parser.add_argument("--max_negative", type=int, default=25, help="Max negative foil pairs after balancing (default: 25)")
    parser.add_argument("--max_neutral", type=int, default=12, help="Max neutral_anchor pairs after balancing (default: 12)")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent LLM requests (default: 4)")
    parser.add_argument("--no_stage_aware", action="store_true", help="Disable stage segmentation")
    parser.add_argument("--strict", action="store_true", help="Fail if AttitudeDataLinter reports any warning/error")
    parser.add_argument(
        "--generate_blind_base",
        action="store_true",
        help="Populate blind prose base_reply baselines using frozen backbone",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "mlx", "torch"],
        default="auto",
        help="Execution backend for --generate_blind_base (default: auto)",
    )
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Base model repo ID or local path")
    parser.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp16", "8bit", "4bit"],
        default="auto",
        help="Precision for --generate_blind_base (4bit strictly rejected)",
    )
    parser.add_argument("--max_new_tokens", type=int, default=128, help="Max tokens for blind base_reply (default: 128)")
    parser.add_argument("--auto_download", action="store_true", help="Allow HF Hub downloads if uncached")
    parser.add_argument(
        "--export_invoker_dir",
        default=None,
        help="Optional output directory to export upstream invoker ValueTree JSONL inputs",
    )
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    llm_client: Optional[Any] = None,
    backend: Optional[Any] = None,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
) -> Dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.generate_blind_base:
        validate_v2_1_precision(args.precision)
        validate_v2_1_precision(args.model)

    book_path = resolve_book_path(args.book)
    with open(book_path, "r", encoding="utf-8") as f:
        book_text = f.read()

    eff_title = str(args.book_title).strip() if args.book_title else os.path.splitext(os.path.basename(book_path))[0]

    active_llm = llm_client
    if active_llm is None:
        cfg = load_pipeline_config(args.config)
        active_llm = LLMClient(cfg.get("llm") or {})
        if is_placeholder_secret(active_llm.api_key):
            raise ValueError(
                "CARTRIDGE_LLM_API_KEY is not configured. Set CARTRIDGE_LLM_API_KEY in environment or .env."
            )

    pack, mining_report = mine_attitude_pairs_from_book(
        book_text,
        active_llm,
        book_title=eff_title,
        language=args.language,
        chunk_chars=args.chunk_chars,
        chunk_overlap=args.chunk_overlap,
        max_chunks=args.max_chunks,
        max_positive=args.max_positive,
        max_negative=args.max_negative,
        max_neutral=args.max_neutral,
        concurrency=args.concurrency,
        stage_aware=not bool(args.no_stage_aware),
        strict_lint=bool(args.strict),
        pack_id=args.pack_id,
    )

    blind_report: Optional[Dict[str, Any]] = None
    if args.generate_blind_base:
        active_backend = backend
        if active_backend is None:
            from pipeline.runtime.backend_abc import create_backend

            active_backend = create_backend(args.backend, precision=args.precision)
        active_model, active_tok = model, tokenizer
        if active_model is None or active_tok is None:
            active_model, active_tok = active_backend.load_model_and_tokenizer(
                args.model, auto_download=bool(args.auto_download)
            )
        blind_report = generate_blind_base_replies(
            pack,
            active_backend,
            active_model,
            active_tok,
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
        )
        mining_report["blind_base_reply_report"] = blind_report

    final_lint = lint_attitude_pack(pack, book_text=book_text, strict=bool(args.strict))
    mining_report["linter_report"] = final_lint.to_dict()

    jsonl_path, manifest_path = save_attitude_pack(
        pack,
        args.output_dir,
        linter_report=final_lint,
    )
    report_path = os.path.join(args.output_dir, "attitude_mining_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(mining_report, f, ensure_ascii=False, indent=2)

    invoker_exports: Optional[Dict[str, str]] = None
    if args.export_invoker_dir:
        invoker_exports = pack.export_invoker_value_tree_inputs(args.export_invoker_dir)

    if args.strict and not final_lint.passed:
        raise ValueError(
            f"AttitudeDataLinter failed in --strict mode: "
            f"{len(final_lint.errors)} errors, {len(final_lint.warnings)} warnings."
        )

    return {
        "pack_id": pack.pack_id,
        "num_pairs": len(pack.pairs),
        "polarity_counts": pack.polarity_counts(),
        "jsonl_path": jsonl_path,
        "manifest_path": manifest_path,
        "report_path": report_path,
        "lint_passed": bool(final_lint.passed),
        "blind_base_reply_report": blind_report,
        "invoker_exports": invoker_exports,
    }


__all__ = [
    "build_arg_parser",
    "generate_blind_base_replies",
    "main",
    "mine_attitude_pairs_from_book",
    "strip_thinking_tags",
    "verify_quote_in_book",
]

if __name__ == "__main__":
    main()
