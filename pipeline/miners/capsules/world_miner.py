"""
Slot 4 (`Concepts v2`) Step 1 Whole-Book `world_base` Capsule Miner
(`pipeline/miners/capsules/world_miner.py`).

Implements:
  - Stage 0: Stage segmentation (`split_book_into_stages`).
  - Stage 1: Stage-isolated chunk extraction, ephemeral noise filtering, and synthesis.
  - Stage 2: Cross-stage state transitions & same-title auto-closure (`max_stage = s - 1`).
  - Stage 3: Known-IP SVO locking & disguise resolution.
  - Stage 4: Deterministic sanitization, `CapsuleDataLinter`, targeted repair, and optional
    Step 2 decoupled `mine_persona_overlay_async` composition.
"""

import asyncio
import json
import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from pipeline.libs.llm_client import (
    call_chat_maybe_async as _call_chat_maybe_async,
    run_coro_sync as _run_coro_sync,
)
from pipeline.libs.text_utils import (
    chunk_book_text as _chunk_book_text,
    resolve_book_language as resolve_cognition_language,
)
from pipeline.miners.capsules.linter import (
    CapsuleLintReport,
    lint_capsule_pack,
    lint_raw_capsule_records,
)
from pipeline.miners.capsules.overlay_miner import mine_persona_overlay_async
from pipeline.miners.capsules.prompts import (
    _EXTRACT_SYS_EN,
    _EXTRACT_SYS_ZH,
    _EXTRACT_USER_EN,
    _EXTRACT_USER_ZH,
    _INLINE_GAP_ADDENDUM_EN,
    _INLINE_GAP_ADDENDUM_ZH,
    _SVO_USER_EN,
    _SVO_USER_ZH,
    _SYNTH_USER_EN,
    _SYNTH_USER_ZH,
)
from pipeline.miners.capsules.schema import (
    GENERIC_FRAGMENT_TITLES,
    AtomicCapsuleSpec,
    ConceptCapsulePack,
    merge_capsule_packs,
)
from pipeline.miners.capsules.stage_splitter import (
    _DISGUISE_CUE_RE,
    _REPAIRABLE_ISSUE_CODES,
    _are_near_duplicate_details,
    _choose_best_group_title,
    _format_ledger_for_prompt,
    _matches_focus,
    _merge_impulses,
    _norm_key,
    _normalize_impulse,
    _parse_json_dict,
    _parse_json_dict_strict,
    _run_targeted_repair_pass,
    _slugify_id,
    sanitize_capsule_text,
    sanitize_capsule_title,
    split_book_into_stages,
)

logger = logging.getLogger("concept_capsule_miner")


async def _mine_capsules_async(
    book_text: str,
    llm_client: Any,
    *,
    world_id: str = "world",
    pack_id: Optional[str] = None,
    language: str = "auto",
    known_ip: bool = False,
    personas: Optional[Sequence[str]] = None,
    stages: Optional[Union[str, Sequence[Any]]] = None,
    focus_entities: Optional[Sequence[str]] = None,
    chunk_chars: int = 4500,
    chunk_overlap: int = 250,
    max_chunks: Optional[int] = None,
    concurrency: int = 4,
    auto_repair: bool = True,
    tokenizer: Any = None,
    strict_lint: bool = False,
    default_stage: Optional[int] = None,
    auto_chapter_stages: bool = True,
    target_auto_stages: int = 4,
    min_chapters_for_auto_split: int = 6,
    overlay_mode: str = "decoupled",
    overlay_batch_size: int = 12,
) -> Tuple[ConceptCapsulePack, Dict[str, Any]]:
    lang = resolve_cognition_language(book_text, language)
    eff_overlay_mode = str(overlay_mode or "decoupled").strip().lower()
    if eff_overlay_mode not in ("decoupled", "inline"):
        raise ValueError(
            f"Unsupported overlay_mode='{overlay_mode}'. Expected 'decoupled' or 'inline'."
        )
    stage_items = split_book_into_stages(
        book_text,
        stages=stages,
        auto_chapter_stages=auto_chapter_stages,
        target_auto_stages=target_auto_stages,
        min_chapters_for_auto_split=min_chapters_for_auto_split,
    )
    if not stage_items:
        raise ValueError("Cannot mine capsules from empty book_text / stages.")

    eff_personas = [str(p).strip() for p in (personas or ()) if str(p or "").strip()]
    persona_filter_lower = {p.lower() for p in eff_personas}
    eff_focus = [str(e).strip() for e in (focus_entities or ()) if str(e or "").strip()]
    focus_and_personas = eff_focus + eff_personas

    sys_prompt = _EXTRACT_SYS_ZH if lang == "zh" else _EXTRACT_SYS_EN
    extract_tmpl = _EXTRACT_USER_ZH if lang == "zh" else _EXTRACT_USER_EN
    if eff_overlay_mode == "inline":
        inline_addendum = _INLINE_GAP_ADDENDUM_ZH if lang == "zh" else _INLINE_GAP_ADDENDUM_EN
        extract_tmpl = extract_tmpl + "\n" + inline_addendum
    synth_tmpl = _SYNTH_USER_ZH if lang == "zh" else _SYNTH_USER_EN
    svo_tmpl = _SVO_USER_ZH if lang == "zh" else _SVO_USER_EN

    sem = asyncio.Semaphore(max(1, int(concurrency)))

    committed_records: List[Dict[str, Any]] = []
    ledger_entries: List[Dict[str, Any]] = []
    ledger_by_topic_norm: Dict[str, Dict[str, Any]] = {}
    ledger_by_title_norm: Dict[str, Dict[str, Any]] = {}
    used_capsule_ids: Set[str] = set()
    overview_children: Dict[str, List[str]] = {}
    expected_refs_by_id: Dict[str, List[str]] = {}
    state_transitions: List[Dict[str, Any]] = []

    total_chunks = 0
    empty_llm_chunks = 0
    unparseable_llm_chunks = 0
    failed_llm_chunks = 0
    parsed_llm_chunks = 0
    raw_candidates_count = 0
    dropped_ephemeral_count = 0
    synthesized_groups_count = 0

    def _alloc_cid(base: str) -> str:
        clean = _slugify_id(base, "cap")
        if clean not in used_capsule_ids:
            used_capsule_ids.add(clean)
            return clean
        idx = 2
        while f"{clean}_{idx}" in used_capsule_ids:
            idx += 1
        out = f"{clean}_{idx}"
        used_capsule_ids.add(out)
        return out

    # --- Stages 0..2: Strictly Stage-Isolated Extraction, Consolidation & State Closure ---
    for st in stage_items:
        s_num = int(st["stage"])
        s_label = str(st["label"])
        s_text = str(st["text"])
        chunks = _chunk_book_text(
            s_text,
            chunk_chars=int(chunk_chars),
            chunk_overlap=int(chunk_overlap),
        )
        if max_chunks is not None and int(max_chunks) > 0:
            chunks = chunks[: int(max_chunks)]
        total_chunks += len(chunks)

        # Strictly build ledger ONLY from stages <= s_num - 1
        prior_ledger = [e for e in ledger_entries if int(e["min_stage"]) < s_num]
        prior_ledger_str = _format_ledger_for_prompt(prior_ledger)

        async def _extract_chunk(
            ch_txt: str,
        ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
            if not ch_txt.strip():
                return [], [], "blank"
            async with sem:
                try:
                    raw = await _call_chat_maybe_async(
                        llm_client,
                        [
                            {"role": "system", "content": sys_prompt},
                            {
                                "role": "user",
                                "content": extract_tmpl.format(
                                    stage_num=s_num,
                                    stage_label=s_label,
                                    known_ip=str(bool(known_ip)).lower(),
                                    personas=", ".join(eff_personas) if eff_personas else "(auto)",
                                    focus_entities=", ".join(eff_focus) if eff_focus else "(auto)",
                                    prev_stage=max(0, s_num - 1),
                                    prior_ledger=prior_ledger_str,
                                    chunk_text=ch_txt,
                                ),
                            },
                        ],
                        temperature=0.2,
                        json_mode=True,
                    )
                except Exception as exc:
                    logger.warning(f"Chunk extraction failed at stage {s_num}: {exc}")
                    return [], [], "failed"

            if not str(raw or "").strip():
                return [], [], "empty"
            data = _parse_json_dict_strict(raw)
            if data is None:
                return [], [], "unparseable"
            items_out = [
                dict(it)
                for it in (data.get("items") or data.get("capsules") or ())
                if isinstance(it, Mapping)
            ]
            top_gaps = [
                dict(g)
                for g in (data.get("perspective_gaps") or ())
                if isinstance(g, Mapping)
            ]
            return items_out, top_gaps, "parsed"

        chunk_results = await asyncio.gather(*(_extract_chunk(ch) for ch in chunks))

        stage_raw_items: List[Dict[str, Any]] = []
        stage_top_gaps: List[Dict[str, Any]] = []
        freq_by_key: Dict[str, int] = {}

        for ch_idx, (c_items, c_gaps, status) in enumerate(chunk_results):
            if status == "empty":
                empty_llm_chunks += 1
            elif status == "unparseable":
                unparseable_llm_chunks += 1
            elif status == "failed":
                failed_llm_chunks += 1
            elif status == "parsed":
                parsed_llm_chunks += 1

            seen_in_chunk: Set[str] = set()
            for it in c_items:
                raw_candidates_count += 1
                t_key = str(it.get("topic_key") or "").strip()
                c_title = sanitize_capsule_title(str(it.get("canonical_title") or it.get("title") or ""))
                gk = _norm_key(t_key) or _norm_key(c_title)
                if not gk:
                    continue
                it["_group_key"] = gk
                it["_chunk_idx"] = ch_idx
                stage_raw_items.append(it)
                if gk not in seen_in_chunk:
                    freq_by_key[gk] = freq_by_key.get(gk, 0) + 1
                    seen_in_chunk.add(gk)
            stage_top_gaps.extend(c_gaps)

        kept_items: List[Dict[str, Any]] = []
        for it in stage_raw_items:
            sal = str(it.get("salience") or "supporting").strip().lower()
            gran_it = str(it.get("granularity") or "detail").strip().lower()
            gk = it["_group_key"]
            if (
                sal == "ephemeral"
                and gran_it != "overview"
                and freq_by_key.get(gk, 0) < 2
                and not _matches_focus(it, focus_and_personas)
            ):
                dropped_ephemeral_count += 1
                continue
            kept_items.append(it)

        grouped: Dict[str, List[Dict[str, Any]]] = {}
        group_order: List[str] = []
        overview_group_key = f"__stage_{s_num}_overview__"
        hub_terms_norm: Set[str] = (
            {_norm_key(world_id)}
            | {_norm_key(p) for p in eff_personas}
            | {_norm_key(e) for e in eff_focus}
            | set(ledger_by_title_norm.keys())
        )
        hub_terms_norm.discard("")

        for it in kept_items:
            gran_it = str(it.get("granularity") or "detail").strip().lower()
            if gran_it == "overview":
                if overview_group_key not in grouped:
                    grouped[overview_group_key] = [it]
                    group_order.append(overview_group_key)
                else:
                    grouped[overview_group_key].append(it)
                continue

            matched_gk: Optional[str] = None
            for existing_gk in group_order:
                if existing_gk == overview_group_key:
                    continue
                if _are_near_duplicate_details(
                    it, grouped[existing_gk], hub_terms_norm=hub_terms_norm
                ):
                    matched_gk = existing_gk
                    break

            if matched_gk is not None:
                grouped[matched_gk].append(it)
            else:
                gk = it["_group_key"]
                while gk in grouped:
                    gk = f"{gk}_alt"
                grouped[gk] = [it]
                group_order.append(gk)

        stage_new_records: List[Dict[str, Any]] = []
        stage_overview_ids: List[str] = []
        stage_detail_ids: List[str] = []
        stage_gaps: List[Tuple[Optional[Dict[str, Any]], Dict[str, Any]]] = []

        prior_titles_snapshot = [e["title"] for e in prior_ledger]
        stage_titles_in_progress: List[str] = []
        pass2_order = [gk for gk in group_order if gk != overview_group_key]
        if overview_group_key in grouped:
            pass2_order.append(overview_group_key)

        for gk in pass2_order:
            frags = grouped[gk]
            is_overview_group = gk == overview_group_key
            raw_topic = (
                f"stage_{s_num}_overview"
                if is_overview_group and len(frags) > 1 and not str(frags[0].get("topic_key") or "").strip()
                else (str(frags[0].get("topic_key") or "").strip() or gk)
            )
            supersedes = None
            for fr in frags:
                if fr.get("supersedes_topic"):
                    supersedes = str(fr["supersedes_topic"]).strip()
                    break

            cand_titles = [
                sanitize_capsule_title(str(fr.get("canonical_title") or fr.get("title") or ""))
                for fr in frags
            ]
            cand_titles = [t for t in cand_titles if t]
            chosen_title = ""
            prior_ledger_locked = False
            if not supersedes and not is_overview_group:
                if _norm_key(raw_topic) in ledger_by_topic_norm:
                    chosen_title = ledger_by_topic_norm[_norm_key(raw_topic)]["title"]
                    prior_ledger_locked = True
                else:
                    for ct in cand_titles:
                        if _norm_key(ct) in ledger_by_title_norm:
                            chosen_title = ledger_by_title_norm[_norm_key(ct)]["title"]
                            prior_ledger_locked = True
                            break
            if not chosen_title:
                chosen_title = _choose_best_group_title(cand_titles, raw_topic)

            gran = (
                "overview"
                if is_overview_group
                or any(str(fr.get("granularity") or "").lower() == "overview" for fr in frags)
                else "detail"
            )

            prose_frags: List[str] = []
            seen_frags: Set[str] = set()
            linked_titles: List[str] = []
            merged_impulse: Dict[str, float] = {}

            for fr in frags:
                p_txt = sanitize_capsule_text(str(fr.get("prose_summary") or fr.get("text") or ""))
                if p_txt and p_txt not in seen_frags:
                    seen_frags.add(p_txt)
                    prose_frags.append(p_txt)
                for lt in fr.get("linked_titles") or ():
                    lts = sanitize_capsule_title(str(lt))
                    if lts and lts not in linked_titles:
                        linked_titles.append(lts)
                _merge_impulses(merged_impulse, _normalize_impulse(fr.get("afterglow_impulse")))

            if not prose_frags:
                continue

            if len(prose_frags) > 1:
                synthesized_groups_count += 1
                known_titles_for_synth = list(
                    dict.fromkeys(prior_titles_snapshot + stage_titles_in_progress + linked_titles)
                )
                async with sem:
                    try:
                        raw_synth = await _call_chat_maybe_async(
                            llm_client,
                            [
                                {"role": "system", "content": sys_prompt},
                                {
                                    "role": "user",
                                    "content": synth_tmpl.format(
                                        stage_num=s_num,
                                        canonical_title=chosen_title,
                                        granularity=gran,
                                        canonical_titles=json.dumps(known_titles_for_synth, ensure_ascii=False),
                                        fragments="\n".join(f"- {pf}" for pf in prose_frags),
                                    ),
                                },
                            ],
                            temperature=0.2,
                            json_mode=True,
                        )
                    except Exception as exc:
                        logger.warning(f"Stage {s_num} synthesis failed for '{chosen_title}': {exc}")
                        raw_synth = ""
                synth_data = _parse_json_dict(raw_synth)
                synth_title = sanitize_capsule_title(str(synth_data.get("canonical_title") or ""))
                if (
                    not prior_ledger_locked
                    and synth_title
                    and len(synth_title) > 1
                    and synth_title.lower() not in GENERIC_FRAGMENT_TITLES
                ):
                    chosen_title = synth_title
                synth_txt = sanitize_capsule_text(
                    str(synth_data.get("prose_summary") or synth_data.get("text") or "")
                )
                final_prose = synth_txt if synth_txt else sanitize_capsule_text("\n".join(prose_frags))
            else:
                final_prose = prose_frags[0]

            cid = _alloc_cid(f"s{s_num}_{raw_topic}")
            rec: Dict[str, Any] = {
                "capsule_id": cid,
                "title": chosen_title,
                "text": final_prose,
                "source_pack": "world_base",
                "granularity": gran,
                "min_stage": s_num,
                "max_stage": None,
                "perspective": "objective",
                "perspective_topic_key": None,
                "afterglow_impulse": merged_impulse,
                "exclude_aliases": (),
                "_topic_key": raw_topic,
                "_supersedes_topic": supersedes,
                "_linked_titles": linked_titles,
            }
            stage_new_records.append(rec)
            stage_titles_in_progress.append(chosen_title)
            if linked_titles:
                expected_refs_by_id[cid] = linked_titles
            if gran == "overview":
                stage_overview_ids.append(cid)
            else:
                stage_detail_ids.append(cid)

            for fr in frags:
                pg = fr.get("perspective_gap")
                if isinstance(pg, Mapping) and pg:
                    stage_gaps.append((rec, dict(pg)))

        for tg in stage_top_gaps:
            stage_gaps.append((None, tg))

        if stage_overview_ids and stage_detail_ids:
            for ov_id in stage_overview_ids:
                ov_rec = next(r for r in stage_new_records if r["capsule_id"] == ov_id)
                linked_norms = {_norm_key(lt) for lt in ov_rec.get("_linked_titles", ())}
                matched_children = [
                    d_rec["capsule_id"]
                    for d_rec in stage_new_records
                    if d_rec["capsule_id"] in stage_detail_ids
                    and (
                        _norm_key(d_rec["title"]) in linked_norms
                        or d_rec["title"] in ov_rec["text"]
                    )
                ]
                if not matched_children:
                    matched_children = list(stage_detail_ids)
                overview_children[ov_id] = matched_children

        subj_by_pair: Dict[Tuple[str, str], Dict[str, Any]] = {}
        active_stage_gaps = stage_gaps if (eff_personas or eff_overlay_mode == "inline") else []
        for parent_rec, gap in active_stage_gaps:
            persona_raw = str(gap.get("persona_id") or "").strip()
            pt_key = str(gap.get("topic_key") or "").strip()
            subj_text = sanitize_capsule_text(str(gap.get("subjective_summary") or gap.get("text") or ""))
            obj_text = sanitize_capsule_text(str(gap.get("objective_summary") or ""))
            if not persona_raw or not pt_key or not subj_text:
                continue
            if persona_filter_lower and persona_raw.lower() not in persona_filter_lower:
                continue

            gap_impulse = _normalize_impulse(gap.get("afterglow_impulse"))
            pair_dedup = (persona_raw.lower(), pt_key.lower())
            if pair_dedup in subj_by_pair:
                existing_subj = subj_by_pair[pair_dedup]
                _merge_impulses(existing_subj["afterglow_impulse"], gap_impulse)
                if len(subj_text) > len(existing_subj["text"]):
                    existing_subj["text"] = subj_text
                continue

            existing_obj = next(
                (
                    r
                    for r in stage_new_records
                    if r["perspective"] == "objective"
                    and (
                        r.get("perspective_topic_key") == pt_key
                        or (parent_rec is not None and r["capsule_id"] == parent_rec["capsule_id"])
                    )
                ),
                None,
            )
            if existing_obj is not None and (not obj_text or existing_obj.get("perspective_topic_key") in (None, pt_key)):
                if existing_obj.get("perspective_topic_key") is None:
                    existing_obj["perspective_topic_key"] = pt_key
                obj_title = existing_obj["title"]
                if obj_text and len(obj_text) > len(existing_obj["text"]) and obj_text != existing_obj["text"]:
                    if parent_rec is not None and parent_rec.get("_topic_key") == pt_key:
                        existing_obj["text"] = obj_text
            else:
                obj_title = sanitize_capsule_title(
                    str(gap.get("objective_title") or gap.get("title") or (parent_rec["title"] if parent_rec else pt_key))
                )
                obj_cid = _alloc_cid(f"s{s_num}_{pt_key}_obj")
                obj_rec: Dict[str, Any] = {
                    "capsule_id": obj_cid,
                    "title": obj_title,
                    "text": obj_text or (parent_rec["text"] if parent_rec else subj_text),
                    "source_pack": "world_base",
                    "granularity": "detail",
                    "min_stage": s_num,
                    "max_stage": None,
                    "perspective": "objective",
                    "perspective_topic_key": pt_key,
                    "afterglow_impulse": {},
                    "exclude_aliases": (),
                    "_topic_key": pt_key,
                    "_supersedes_topic": None,
                    "_linked_titles": [],
                }
                stage_new_records.append(obj_rec)

            subj_title = sanitize_capsule_title(
                str(gap.get("subjective_title") or gap.get("title") or f"{obj_title}（{persona_raw}视角）")
            )
            if not subj_title or len(subj_title) <= 2:
                subj_title = f"{obj_title}（{persona_raw}视角）"
            subj_cid = _alloc_cid(f"s{s_num}_{pt_key}_{persona_raw}")
            subj_rec: Dict[str, Any] = {
                "capsule_id": subj_cid,
                "title": subj_title,
                "text": subj_text,
                "source_pack": "character_private",
                "granularity": "detail",
                "min_stage": s_num,
                "max_stage": None,
                "perspective": f"subjective:{persona_raw}",
                "perspective_topic_key": pt_key,
                "afterglow_impulse": gap_impulse,
                "exclude_aliases": (),
                "_topic_key": f"{pt_key}__{persona_raw}",
                "_supersedes_topic": None,
                "_linked_titles": [obj_title] if obj_title else [],
            }
            stage_new_records.append(subj_rec)
            subj_by_pair[pair_dedup] = subj_rec

        closed_ids_this_stage: Set[str] = set()
        for new_rec in stage_new_records:
            sup = new_rec.get("_supersedes_topic")
            if sup:
                sup_norm = _norm_key(sup)
                for old_rec in committed_records:
                    if old_rec["capsule_id"] in closed_ids_this_stage:
                        continue
                    if int(old_rec["min_stage"]) >= s_num:
                        continue
                    if old_rec["max_stage"] is not None and int(old_rec["max_stage"]) < s_num:
                        continue
                    if (
                        _norm_key(old_rec.get("_topic_key") or "") == sup_norm
                        or _norm_key(old_rec["title"]) == sup_norm
                        or _norm_key(old_rec["capsule_id"]) == sup_norm
                    ):
                        old_rec["max_stage"] = s_num - 1
                        closed_ids_this_stage.add(old_rec["capsule_id"])
                        state_transitions.append(
                            {
                                "closed_capsule_id": old_rec["capsule_id"],
                                "closed_title": old_rec["title"],
                                "new_max_stage": s_num - 1,
                                "superseded_by": new_rec["capsule_id"],
                                "stage": s_num,
                                "reason": "explicit_supersedes_topic",
                            }
                        )

            if (
                new_rec.get("source_pack", "world_base") == "world_base"
                and new_rec.get("perspective", "objective") == "objective"
            ):
                new_title_norm = _norm_key(new_rec["title"])
                if new_title_norm:
                    for old_rec in committed_records:
                        if old_rec["capsule_id"] in closed_ids_this_stage:
                            continue
                        if (
                            old_rec.get("source_pack", "world_base") != "world_base"
                            or old_rec.get("perspective", "objective") != "objective"
                        ):
                            continue
                        if int(old_rec["min_stage"]) >= s_num:
                            continue
                        if old_rec["max_stage"] is not None and int(old_rec["max_stage"]) < s_num:
                            continue
                        if _norm_key(old_rec["title"]) == new_title_norm:
                            old_rec["max_stage"] = s_num - 1
                            closed_ids_this_stage.add(old_rec["capsule_id"])
                            state_transitions.append(
                                {
                                    "closed_capsule_id": old_rec["capsule_id"],
                                    "closed_title": old_rec["title"],
                                    "new_max_stage": s_num - 1,
                                    "superseded_by": new_rec["capsule_id"],
                                    "stage": s_num,
                                    "reason": "same_title_stage_evolution",
                                }
                            )

        committed_records.extend(stage_new_records)
        for rec in stage_new_records:
            if rec["perspective"] == "objective":
                entry = {
                    "capsule_id": rec["capsule_id"],
                    "title": rec["title"],
                    "topic_key": rec.get("_topic_key") or rec["capsule_id"],
                    "min_stage": rec["min_stage"],
                }
                ledger_entries.append(entry)
                ledger_by_topic_norm[_norm_key(entry["topic_key"])] = entry
                ledger_by_title_norm[_norm_key(entry["title"])] = entry

    if total_chunks > 0 and len(committed_records) == 0:
        raise RuntimeError(
            f"Concept capsule mining produced 0 capsules across {total_chunks} chunk(s) "
            f"(parsed_chunks={parsed_llm_chunks}, empty_chunks={empty_llm_chunks}, "
            f"unparseable_chunks={unparseable_llm_chunks}, failed_chunks={failed_llm_chunks}, "
            f"raw_candidates={raw_candidates_count}, dropped_ephemeral={dropped_ephemeral_count}). "
            "Check LLM API connectivity, credentials (CARTRIDGE_LLM_API_KEY), or prompt/JSON output."
        )

    # --- Stage 3: Known-IP Explicit SVO Locking & Disguise Resolution Pass ---
    disguise_targets = [
        rec
        for rec in committed_records
        if known_ip or _DISGUISE_CUE_RE.search(f"{rec['title']}\n{rec['text']}") is not None
    ]
    svo_locked_count = 0
    canonical_titles_all = list(dict.fromkeys(r["title"] for r in committed_records if r["title"]))
    if disguise_targets:
        payload_for_svo = [
            {
                "capsule_id": r["capsule_id"],
                "title": r["title"],
                "text": r["text"],
                "min_stage": r["min_stage"],
                "perspective": r["perspective"],
            }
            for r in disguise_targets
        ]
        try:
            raw_svo = await _call_chat_maybe_async(
                llm_client,
                [
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": svo_tmpl.format(
                            known_ip=str(bool(known_ip)).lower(),
                            canonical_titles=json.dumps(canonical_titles_all, ensure_ascii=False),
                            capsules_json=json.dumps(payload_for_svo, ensure_ascii=False, indent=2),
                        ),
                    },
                ],
                temperature=0.15,
                json_mode=True,
            )
        except Exception as exc:
            logger.warning(f"SVO locking pass failed: {exc}")
            raw_svo = ""
        svo_data = _parse_json_dict(raw_svo)
        rec_by_id = {r["capsule_id"]: r for r in committed_records}
        for upd in svo_data.get("capsules") or svo_data.get("items") or ():
            if not isinstance(upd, Mapping):
                continue
            cid = str(upd.get("capsule_id") or "").strip()
            new_txt = sanitize_capsule_text(str(upd.get("text") or upd.get("prose_summary") or ""))
            if cid in rec_by_id and new_txt:
                if rec_by_id[cid]["text"] != new_txt:
                    svo_locked_count += 1
                rec_by_id[cid]["text"] = new_txt

    # --- Stage 4: Deterministic Sanitization + Linter Validation & Targeted Repair ---
    for rec in committed_records:
        rec["title"] = sanitize_capsule_title(rec["title"])
        rec["text"] = sanitize_capsule_text(rec["text"])

    known_titles_lower = {r["title"].lower() for r in committed_records if r["title"]}
    filtered_expected_refs: Dict[str, List[str]] = {}
    for cid, refs in expected_refs_by_id.items():
        valid_refs = [rt for rt in refs if rt.lower() in known_titles_lower]
        if valid_refs:
            filtered_expected_refs[cid] = valid_refs

    raw_for_lint = [
        {k: v for k, v in rec.items() if not k.startswith("_")}
        for rec in committed_records
    ]
    pre_lint_report = lint_raw_capsule_records(
        raw_for_lint,
        tokenizer=tokenizer,
        strict=strict_lint,
        expected_refs=filtered_expected_refs,
        overview_children=overview_children,
    )

    repair_attempted = False
    repair_fixed_count = 0
    if auto_repair:
        issues_by_id: Dict[str, List[Dict[str, Any]]] = {}
        repair_candidates = (
            list(pre_lint_report.errors)
            + list(pre_lint_report.warnings)
            + [
                adv
                for adv in getattr(pre_lint_report, "advisories", ())
                if adv.get("code") == "COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY"
                and adv.get("severity") != "warning"
            ]
        )
        for issue in repair_candidates:
            cid = issue.get("capsule_id")
            if cid and issue.get("code") in _REPAIRABLE_ISSUE_CODES:
                issues_by_id.setdefault(cid, []).append(dict(issue))

        if issues_by_id:
            rec_by_id = {r["capsule_id"]: r for r in committed_records}
            flagged_payload = [
                {
                    "capsule_id": cid,
                    "title": rec_by_id[cid]["title"],
                    "text": rec_by_id[cid]["text"],
                    "diagnostics": [
                        {"code": iss["code"], "message": iss["message"]}
                        for iss in issues_by_id[cid]
                    ],
                }
                for cid in issues_by_id
                if cid in rec_by_id
            ]
            repair_attempted, repair_fixed_count = await _run_targeted_repair_pass(
                llm_client,
                lang=lang,
                flagged_payload=flagged_payload,
                canonical_titles=canonical_titles_all,
                rec_by_id=rec_by_id,
            )

    final_specs: List[AtomicCapsuleSpec] = []
    for rec in committed_records:
        clean_rec = {k: v for k, v in rec.items() if not k.startswith("_")}
        final_specs.append(AtomicCapsuleSpec.from_dict(clean_rec))

    stage_labels = {str(st["stage"]): str(st["label"]) for st in stage_items}
    eff_pack_id = str(pack_id or f"{world_id}_capsules").strip()
    inline_covered = {
        c.perspective[len("subjective:") :].strip().lower()
        for c in final_specs
        if c.perspective.startswith("subjective:")
    }
    initial_personas = [p for p in eff_personas if p.lower() in inline_covered]
    if eff_overlay_mode == "inline":
        initial_personas = list(eff_personas)
    pack = ConceptCapsulePack(
        pack_id=eff_pack_id,
        world_id=str(world_id or "world").strip(),
        capsules=final_specs,
        domain_kind="known_ip" if known_ip else "original",
        default_stage=default_stage,
        personas=initial_personas,
        stage_labels=stage_labels,
        overview_children=overview_children,
        metadata={
            "language": lang,
            "known_ip": bool(known_ip),
            "stage_count": len(stage_items),
            "overlay_mode": eff_overlay_mode,
            "pack_role": "world_base" if not initial_personas else "merged",
        },
    )

    world_base_only_count = sum(1 for c in pack.capsules if c.perspective == "objective")
    overlay_reports: Dict[str, Dict[str, Any]] = {}
    if eff_overlay_mode == "decoupled" and eff_personas:
        uncovered_personas = [p for p in eff_personas if p.lower() not in inline_covered]
        if uncovered_personas:
            working_wb_pack = pack
            overlay_packs_to_merge: List[ConceptCapsulePack] = []
            for p_id in uncovered_personas:
                ov_pack, working_wb_pack, ov_rep = await mine_persona_overlay_async(
                    working_wb_pack,
                    p_id,
                    llm_client,
                    book_text=book_text,
                    stages=stages,
                    language=lang,
                    tokenizer=tokenizer,
                    auto_repair=auto_repair,
                    strict_lint=strict_lint,
                    pack_id=f"{eff_pack_id}__{_slugify_id(p_id, 'persona')}_overlay",
                    concurrency=concurrency,
                    overlay_batch_size=overlay_batch_size,
                )
                overlay_packs_to_merge.append(ov_pack)
                overlay_reports[p_id] = ov_rep
            pack = merge_capsule_packs(
                [working_wb_pack] + overlay_packs_to_merge,
                pack_id=eff_pack_id,
                world_id=working_wb_pack.world_id,
                domain_kind=working_wb_pack.domain_kind,
                on_id_conflict="namespace",
            )
            pack.personas = list(dict.fromkeys([*pack.personas, *eff_personas]))
            pack.metadata = {
                **{k: v for k, v in pack.metadata.items() if k != "persona_id"},
                "language": lang,
                "known_ip": bool(known_ip),
                "stage_count": len(stage_items),
                "overlay_mode": eff_overlay_mode,
                "pack_role": "merged",
            }

    persona_overlay_counts: Dict[str, int] = {
        p_id: sum(1 for c in pack.capsules if c.perspective == f"subjective:{p_id}")
        for p_id in eff_personas
    }

    final_lint_report: CapsuleLintReport = lint_capsule_pack(
        pack,
        tokenizer=tokenizer,
        strict=strict_lint,
        expected_refs=filtered_expected_refs,
    )

    mining_report: Dict[str, Any] = {
        "pack_id": pack.pack_id,
        "world_id": pack.world_id,
        "domain_kind": pack.domain_kind,
        "language": lang,
        "overlay_mode": eff_overlay_mode,
        "stage_count": len(stage_items),
        "stage_labels": stage_labels,
        "chunks_processed": total_chunks,
        "parsed_llm_chunks": parsed_llm_chunks,
        "empty_llm_chunks": empty_llm_chunks,
        "unparseable_llm_chunks": unparseable_llm_chunks,
        "failed_llm_chunks": failed_llm_chunks,
        "raw_candidates": raw_candidates_count,
        "filtered_ephemeral": dropped_ephemeral_count,
        "synthesized_groups": synthesized_groups_count,
        "state_transitions": state_transitions,
        "svo_locked_count": svo_locked_count,
        "repair_attempted": repair_attempted,
        "repair_fixed_count": repair_fixed_count,
        "world_base_only_count": world_base_only_count,
        "persona_overlay_counts": persona_overlay_counts,
        "overlay_reports": overlay_reports,
        "num_capsules": len(pack.capsules),
        "canonical_titles": [c.title for c in pack.capsules],
        "linter_report": final_lint_report.to_dict(),
    }
    return pack, mining_report


def mine_capsules_from_book(
    book_text: str,
    llm_client: Any,
    *,
    world_id: str = "world",
    pack_id: Optional[str] = None,
    language: str = "auto",
    known_ip: bool = False,
    personas: Optional[Sequence[str]] = None,
    stages: Optional[Union[str, Sequence[Any]]] = None,
    focus_entities: Optional[Sequence[str]] = None,
    chunk_chars: int = 4500,
    chunk_overlap: int = 250,
    max_chunks: Optional[int] = None,
    concurrency: int = 4,
    auto_repair: bool = True,
    tokenizer: Any = None,
    strict_lint: bool = False,
    default_stage: Optional[int] = None,
    auto_chapter_stages: bool = True,
    target_auto_stages: int = 4,
    min_chapters_for_auto_split: int = 6,
    overlay_mode: str = "decoupled",
    overlay_batch_size: int = 12,
) -> Tuple[ConceptCapsulePack, Dict[str, Any]]:
    """
    Mine a stage-isolated, linter-validated Slot 4 `ConceptCapsulePack` from `book_text`
    using an async or sync duck-typed `llm_client`.
    """
    if llm_client is None:
        raise ValueError("llm_client must be provided for mine_capsules_from_book.")
    return _run_coro_sync(
        _mine_capsules_async(
            book_text,
            llm_client,
            world_id=world_id,
            pack_id=pack_id,
            language=language,
            known_ip=known_ip,
            personas=personas,
            stages=stages,
            focus_entities=focus_entities,
            chunk_chars=chunk_chars,
            chunk_overlap=chunk_overlap,
            max_chunks=max_chunks,
            concurrency=concurrency,
            auto_repair=auto_repair,
            tokenizer=tokenizer,
            strict_lint=strict_lint,
            default_stage=default_stage,
            auto_chapter_stages=auto_chapter_stages,
            target_auto_stages=target_auto_stages,
            min_chapters_for_auto_split=min_chapters_for_auto_split,
            overlay_mode=overlay_mode,
            overlay_batch_size=overlay_batch_size,
        )
    )


__all__ = [
    "mine_capsules_from_book",
]
