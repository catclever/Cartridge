"""
Slot 4 (`Concepts v2`) Step 2 Epistemic Persona Overlay Miner & CLI
(`pipeline/miners/capsules/overlay_miner.py`).

Extracts sparse `character_private` overrides on top of an existing whole-book `world_base`
`ConceptCapsulePack` without re-mining the book, enforcing hard information-asymmetry,
stage retirement (`max_stage`), affirmative limited beliefs (zero Pink-Elephant spoilers),
and mandatory objective-title anchor inheritance.
"""

import argparse
import asyncio
import json
import logging
import os
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

if not __package__:
    _REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from pipeline.libs.config_loader import is_placeholder_secret, load_pipeline_config
from pipeline.libs.llm_client import (
    LLMClient,
    call_chat_maybe_async as _call_chat_maybe_async,
    run_coro_sync as _run_coro_sync,
)
from pipeline.libs.text_utils import (
    resolve_book_language as resolve_cognition_language,
    resolve_book_path as _resolve_book_path,
)
from pipeline.miners.capsules.linter import lint_capsule_pack
from pipeline.miners.capsules.prompts import (
    _OVERLAY_SYS_EN,
    _OVERLAY_SYS_ZH,
    _OVERLAY_USER_EN,
    _OVERLAY_USER_ZH,
)
from pipeline.miners.capsules.schema import (
    AtomicCapsuleSpec,
    ConceptCapsulePack,
    load_capsule_pack,
    merge_capsule_packs,
    save_capsule_pack,
)
from pipeline.miners.capsules.stage_splitter import (
    _REPAIRABLE_ISSUE_CODES,
    _merge_impulses,
    _norm_key,
    _normalize_impulse,
    _parse_json_dict_strict,
    _run_targeted_repair_pass,
    _slugify_id,
    sanitize_capsule_text,
    sanitize_capsule_title,
    split_book_into_stages,
)

logger = logging.getLogger("concept_capsule_miner")


def _partition_overlay_batches(
    obj_caps: Sequence[AtomicCapsuleSpec],
    *,
    batch_size: int,
) -> List[List[AtomicCapsuleSpec]]:
    """
    Partition objective `world_base` capsules into compact batches of at most `batch_size`.
    Preserves exact order in a single batch when `len(obj_caps) <= batch_size`; for larger
    packs, groups cleanly by `min_stage` before slicing any oversized stage.
    """
    cap_list = list(obj_caps)
    if not cap_list:
        return []
    eff_size = max(1, int(batch_size))
    if len(cap_list) <= eff_size:
        return [cap_list]

    by_stage: Dict[int, List[AtomicCapsuleSpec]] = {}
    for cap in cap_list:
        by_stage.setdefault(int(cap.min_stage), []).append(cap)

    batches: List[List[AtomicCapsuleSpec]] = []
    current: List[AtomicCapsuleSpec] = []
    for s_num in sorted(by_stage.keys()):
        stage_group = by_stage[s_num]
        if len(stage_group) > eff_size:
            if current:
                batches.append(current)
                current = []
            for start in range(0, len(stage_group), eff_size):
                batches.append(stage_group[start : start + eff_size])
            continue
        if current and len(current) + len(stage_group) > eff_size:
            batches.append(current)
            current = list(stage_group)
        else:
            current.extend(stage_group)
    if current:
        batches.append(current)
    return batches


def _build_overlay_timeline_index(
    obj_caps: Sequence[AtomicCapsuleSpec],
    *,
    lang: str,
) -> str:
    """Build a compact 1-line-per-capsule cross-stage index (no full text) for multi-batch retirement awareness."""
    ordered = sorted(enumerate(obj_caps), key=lambda pair: (int(pair[1].min_stage), pair[0]))
    lines = [
        f"- {c.capsule_id} | [{int(c.min_stage)}..{'∞' if c.max_stage is None else int(c.max_stage)}] | {c.title}"
        for _, c in ordered
    ]
    if lang == "zh":
        hdr = (
            "[CROSS_STAGE_TIMELINE_INDEX] (全书客观胶囊时间线目录，仅供判断后续阶段何时会揭晓真相以设定 max_stage 退场；"
            "请仅对下方当前批次 JSON 中的胶囊生成覆写)："
        )
    else:
        hdr = (
            "[CROSS_STAGE_TIMELINE_INDEX] (Compact whole-book timeline index for setting max_stage retirement when later stages reveal truth; "
            "emit overrides ONLY for the current batch JSON below):"
        )
    return hdr + "\n" + "\n".join(lines) + "\n"


async def mine_persona_overlay_async(
    world_base_pack: ConceptCapsulePack,
    persona_id: str,
    llm_client: Any,
    *,
    book_text: Optional[str] = None,
    stages: Optional[Union[str, Sequence[Any]]] = None,
    language: str = "auto",
    tokenizer: Any = None,
    auto_repair: bool = True,
    strict_lint: bool = False,
    pack_id: Optional[str] = None,
    concurrency: int = 4,
    overlay_batch_size: int = 12,
) -> Tuple[ConceptCapsulePack, ConceptCapsulePack, Dict[str, Any]]:
    """
    Async Step 2 Epistemic Overlay Miner: extract sparse `character_private` overrides on top
    of an existing whole-book `world_base` `ConceptCapsulePack` without re-mining the book.
    Automatically batches large `world_base` packs (`overlay_batch_size`, default 12) with a
    compact cross-stage timeline index and half-split recovery on empty/truncated responses.
    """
    if not isinstance(world_base_pack, ConceptCapsulePack):
        raise TypeError(
            f"world_base_pack must be a ConceptCapsulePack, got {type(world_base_pack).__name__}."
        )
    eff_persona = str(persona_id or "").strip()
    if not eff_persona:
        raise ValueError("persona_id must be a non-empty string.")
    if llm_client is None:
        raise ValueError("llm_client must be provided for mine_persona_overlay.")
    eff_batch_size = int(overlay_batch_size)
    if eff_batch_size < 1:
        raise ValueError(f"overlay_batch_size must be >= 1, got {overlay_batch_size}.")

    lang_choice = str(language or "auto").strip().lower()
    if lang_choice in ("zh", "en"):
        lang = lang_choice
    elif str(world_base_pack.metadata.get("language") or "").strip().lower() in ("zh", "en"):
        lang = str(world_base_pack.metadata.get("language")).strip().lower()
    else:
        sample = "\n".join(
            [str(book_text or "")]
            + [f"{c.title} {c.text}" for c in world_base_pack.capsules[:8]]
        )
        lang = resolve_cognition_language(sample, lang_choice)

    wb_capsules = [AtomicCapsuleSpec.from_dict(c.to_dict()) for c in world_base_pack.capsules]
    obj_caps = [c for c in wb_capsules if c.perspective == "objective"]
    obj_by_id = {c.capsule_id: c for c in obj_caps}
    obj_by_title_norm: Dict[str, List[AtomicCapsuleSpec]] = {}
    for c in obj_caps:
        obj_by_title_norm.setdefault(_norm_key(c.title), []).append(c)

    stage_labels_dict = dict(world_base_pack.stage_labels or {})
    stage_context_block = ""
    if book_text and str(book_text).strip():
        stage_ctx_items = split_book_into_stages(str(book_text), stages=stages)
        if not stage_labels_dict:
            stage_labels_dict = {str(st["stage"]): str(st["label"]) for st in stage_ctx_items}
        ctx_lines: List[str] = []
        for st in stage_ctx_items:
            snippet = re.sub(r"\s+", " ", str(st.get("text") or "")).strip()[:600]
            if snippet:
                ctx_lines.append(f"- Stage {st['stage']} ({st['label']}): {snippet}")
        if ctx_lines:
            hdr = "[原著各阶段背景摘要]:" if lang == "zh" else "[STAGE_CONTEXT_EXCERPTS]:"
            stage_context_block = hdr + "\n" + "\n".join(ctx_lines) + "\n"

    eff_overlay_pack_id = str(
        pack_id or f"{world_base_pack.pack_id}__{_slugify_id(eff_persona, 'persona')}_overlay"
    ).strip()

    if not obj_caps:
        empty_overlay = ConceptCapsulePack(
            pack_id=eff_overlay_pack_id,
            world_id=world_base_pack.world_id,
            capsules=[],
            domain_kind=world_base_pack.domain_kind,
            default_stage=world_base_pack.default_stage,
            personas=[eff_persona],
            stage_labels=stage_labels_dict,
            overview_children={},
            metadata={
                "language": lang,
                "pack_role": "persona_overlay",
                "persona_id": eff_persona,
                "source_world_base_pack_id": world_base_pack.pack_id,
                "target_topic_links": {},
            },
        )
        linked_wb = ConceptCapsulePack(
            pack_id=world_base_pack.pack_id,
            world_id=world_base_pack.world_id,
            capsules=wb_capsules,
            domain_kind=world_base_pack.domain_kind,
            default_stage=world_base_pack.default_stage,
            personas=list(world_base_pack.personas),
            stage_labels=stage_labels_dict,
            overview_children={k: list(v) for k, v in world_base_pack.overview_children.items()},
            metadata=dict(world_base_pack.metadata),
        )
        empty_lint = lint_capsule_pack(linked_wb, tokenizer=tokenizer, strict=strict_lint)
        return empty_overlay, linked_wb, {
            "persona_id": eff_persona,
            "overlay_pack_id": eff_overlay_pack_id,
            "overlay_batches": 0,
            "overlay_batch_size": eff_batch_size,
            "split_retries": 0,
            "failed_batches": 0,
            "raw_override_candidates": 0,
            "num_overrides": 0,
            "skipped_missing_target": 0,
            "linked_world_base_ids": [],
            "target_topic_links": {},
            "retired_override_ids": [],
            "repair_attempted": False,
            "repair_fixed_count": 0,
            "merged_linter_report": empty_lint.to_dict(),
        }

    batches = _partition_overlay_batches(obj_caps, batch_size=eff_batch_size)
    timeline_index_block = _build_overlay_timeline_index(obj_caps, lang=lang)
    ov_sys = _OVERLAY_SYS_ZH if lang == "zh" else _OVERLAY_SYS_EN
    ov_tmpl = _OVERLAY_USER_ZH if lang == "zh" else _OVERLAY_USER_EN
    sem = asyncio.Semaphore(max(1, int(concurrency)))
    max_split_depth = 2
    split_retries = 0
    succeeded_leaf_batches = 0
    failed_batches = 0
    last_failure_reason = ""

    async def _run_overlay_batch(
        sub_caps: Sequence[AtomicCapsuleSpec],
        *,
        batch_label: str,
        include_timeline: bool,
        depth: int,
    ) -> List[Tuple[Dict[str, Any], Set[str]]]:
        nonlocal split_retries, succeeded_leaf_batches, failed_batches, last_failure_reason
        wb_payload = [
            {
                "capsule_id": c.capsule_id,
                "title": c.title,
                "min_stage": int(c.min_stage),
                "max_stage": int(c.max_stage) if c.max_stage is not None else None,
                "text": c.text,
            }
            for c in sub_caps
        ]
        batch_ctx = stage_context_block
        if include_timeline:
            batch_hdr = f"[OVERLAY_BATCH]: {batch_label} ({len(sub_caps)}/{len(obj_caps)} capsules)\n"
            batch_ctx = f"{stage_context_block}{batch_hdr}{timeline_index_block}"

        async with sem:
            try:
                raw_ov = await _call_chat_maybe_async(
                    llm_client,
                    [
                        {"role": "system", "content": ov_sys},
                        {
                            "role": "user",
                            "content": ov_tmpl.format(
                                world_id=world_base_pack.world_id,
                                persona_id=eff_persona,
                                stage_labels=json.dumps(stage_labels_dict, ensure_ascii=False),
                                stage_context_block=batch_ctx,
                                world_base_json=json.dumps(wb_payload, ensure_ascii=False, indent=2),
                            ),
                        },
                    ],
                    temperature=0.2,
                    json_mode=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Persona overlay extraction failed for persona '{eff_persona}' (batch {batch_label}): {exc}"
                ) from exc

        failure_reason = ""
        parsed_overrides: Optional[List[Any]] = None
        if not str(raw_ov or "").strip():
            failure_reason = f"empty LLM response (batch {batch_label}, size={len(sub_caps)})"
        else:
            ov_data = _parse_json_dict_strict(raw_ov)
            if ov_data is None:
                failure_reason = f"unparseable JSON (batch {batch_label}, size={len(sub_caps)})"
            else:
                raw_list = ov_data.get("overrides")
                if raw_list is None:
                    raw_list = ov_data.get("items") or ov_data.get("capsules") or []
                if not isinstance(raw_list, list):
                    failure_reason = f"'overrides' must be a list (batch {batch_label})"
                else:
                    parsed_overrides = raw_list

        if parsed_overrides is not None:
            succeeded_leaf_batches += 1
            batch_cids = {c.capsule_id for c in sub_caps}
            return [(dict(item), batch_cids) for item in parsed_overrides if isinstance(item, Mapping)]

        if len(sub_caps) >= 2 and depth < max_split_depth:
            mid = len(sub_caps) // 2
            split_retries += 1
            logger.warning(
                f"Persona overlay batch {batch_label} for '{eff_persona}' hit {failure_reason}; "
                f"splitting {len(sub_caps)} capsules into {mid}+{len(sub_caps) - mid} and retrying."
            )
            left_res, right_res = await asyncio.gather(
                _run_overlay_batch(
                    sub_caps[:mid],
                    batch_label=f"{batch_label}.a",
                    include_timeline=True,
                    depth=depth + 1,
                ),
                _run_overlay_batch(
                    sub_caps[mid:],
                    batch_label=f"{batch_label}.b",
                    include_timeline=True,
                    depth=depth + 1,
                ),
            )
            return left_res + right_res

        failed_batches += 1
        last_failure_reason = failure_reason
        logger.warning(
            f"Persona overlay batch {batch_label} for '{eff_persona}' failed without further split: {failure_reason}"
        )
        return []

    batch_results = await asyncio.gather(
        *(
            _run_overlay_batch(
                b_caps,
                batch_label=f"{b_idx + 1}/{len(batches)}",
                include_timeline=(len(batches) > 1),
                depth=0,
            )
            for b_idx, b_caps in enumerate(batches)
        )
    )

    if succeeded_leaf_batches == 0:
        raise RuntimeError(
            f"Persona overlay extraction failed for persona '{eff_persona}': "
            f"all {len(batches)} batch(es) failed ({last_failure_reason or 'empty LLM response'})."
        )

    raw_overrides_with_scope: List[Tuple[Dict[str, Any], Set[str]]] = []
    for br in batch_results:
        raw_overrides_with_scope.extend(br)

    used_ids: Set[str] = {c.capsule_id for c in wb_capsules}

    def _alloc_overlay_cid(base: str) -> str:
        clean = _slugify_id(base, "ov")
        if clean not in used_ids:
            used_ids.add(clean)
            return clean
        idx = 2
        while f"{clean}_{idx}" in used_ids:
            idx += 1
        out = f"{clean}_{idx}"
        used_ids.add(out)
        return out

    overlay_records: List[Dict[str, Any]] = []
    ov_target_titles: Dict[str, str] = {}
    linked_wb_ids: List[str] = []
    seen_linked_wb: Set[str] = set()
    target_topic_links: Dict[str, str] = {}
    dedup_slices: Dict[Tuple[str, int, Optional[int]], Dict[str, Any]] = {}
    records_by_target_cid: Dict[str, List[Dict[str, Any]]] = {}
    record_in_batch: Dict[str, bool] = {}
    skipped_missing_target = 0

    for ov, batch_cids in raw_overrides_with_scope:
        if not isinstance(ov, Mapping):
            continue
        target_cid = str(ov.get("target_capsule_id") or "").strip()
        target_obj = obj_by_id.get(target_cid) if target_cid else None
        if target_obj is None:
            cand_title = str(ov.get("target_title") or ov.get("objective_title") or "").strip()
            if cand_title:
                cands = obj_by_title_norm.get(_norm_key(cand_title), [])
                if cands:
                    target_obj = cands[0]
        if target_obj is None:
            cand_ptk = str(ov.get("perspective_topic_key") or ov.get("topic_key") or "").strip()
            if cand_ptk:
                target_obj = next(
                    (c for c in obj_caps if c.perspective_topic_key == cand_ptk),
                    None,
                )
        if target_obj is None:
            skipped_missing_target += 1
            continue

        subj_text = sanitize_capsule_text(
            str(ov.get("subjective_text") or ov.get("subjective_summary") or ov.get("text") or "")
        )
        if not subj_text:
            continue
        subj_title = sanitize_capsule_title(
            str(ov.get("subjective_title") or ov.get("title") or f"{target_obj.title}（{eff_persona}视角）")
        )
        if not subj_title:
            subj_title = f"{target_obj.title}（{eff_persona}视角）"

        wb_min = int(target_obj.min_stage)
        wb_max = int(target_obj.max_stage) if target_obj.max_stage is not None else None
        try:
            raw_min = int(ov.get("min_stage")) if ov.get("min_stage") is not None else wb_min
        except (TypeError, ValueError):
            raw_min = wb_min
        clamped_min = max(wb_min, raw_min)
        if wb_max is not None:
            clamped_min = min(clamped_min, wb_max)

        raw_max_val = ov.get("max_stage")
        if raw_max_val is None or str(raw_max_val).strip().lower() in ("", "none", "null"):
            clamped_max: Optional[int] = wb_max
        else:
            try:
                parsed_max = int(raw_max_val)
            except (TypeError, ValueError):
                parsed_max = wb_max if wb_max is not None else clamped_min
            clamped_max = max(clamped_min, parsed_max)
            if wb_max is not None:
                clamped_max = min(clamped_max, wb_max)
        if clamped_max is not None and clamped_max < clamped_min:
            clamped_min = clamped_max

        if target_obj.perspective_topic_key:
            pt_key = target_obj.perspective_topic_key
        else:
            raw_ptk = str(ov.get("perspective_topic_key") or ov.get("topic_key") or "").strip()
            pt_key = _slugify_id(raw_ptk or target_obj.title or target_obj.capsule_id, target_obj.capsule_id)
            target_obj.perspective_topic_key = pt_key

        if target_obj.capsule_id not in seen_linked_wb:
            seen_linked_wb.add(target_obj.capsule_id)
            linked_wb_ids.append(target_obj.capsule_id)
        target_topic_links[target_obj.capsule_id] = pt_key

        slice_key = (pt_key.lower(), clamped_min, clamped_max)
        gap_impulse = _normalize_impulse(ov.get("afterglow_impulse"))
        in_owning_batch = target_obj.capsule_id in batch_cids
        if slice_key in dedup_slices:
            prev_rec = dedup_slices[slice_key]
            _merge_impulses(prev_rec["afterglow_impulse"], gap_impulse)
            prev_owned = record_in_batch.get(prev_rec["capsule_id"], False)
            if (in_owning_batch and not prev_owned) or (
                in_owning_batch == prev_owned and len(subj_text) > len(prev_rec["text"])
            ):
                prev_rec["text"] = subj_text
                prev_rec["title"] = subj_title
                record_in_batch[prev_rec["capsule_id"]] = in_owning_batch
            continue

        c_max_inf = clamped_max if clamped_max is not None else 10**9
        overlapping_prev: Optional[Dict[str, Any]] = None
        for cand_prev in records_by_target_cid.get(target_obj.capsule_id, ()):
            p_min = int(cand_prev["min_stage"])
            p_max_inf = int(cand_prev["max_stage"]) if cand_prev["max_stage"] is not None else 10**9
            if max(clamped_min, p_min) <= min(c_max_inf, p_max_inf):
                overlapping_prev = cand_prev
                break
        if overlapping_prev is not None:
            _merge_impulses(overlapping_prev["afterglow_impulse"], gap_impulse)
            prev_owned = record_in_batch.get(overlapping_prev["capsule_id"], False)
            if (in_owning_batch and not prev_owned) or (
                in_owning_batch == prev_owned and len(subj_text) > len(overlapping_prev["text"])
            ):
                overlapping_prev["text"] = subj_text
                overlapping_prev["title"] = subj_title
                overlapping_prev["min_stage"] = clamped_min
                overlapping_prev["max_stage"] = clamped_max
                record_in_batch[overlapping_prev["capsule_id"]] = in_owning_batch
            continue

        ov_cid = _alloc_overlay_cid(f"ov_{eff_persona}_{pt_key}_s{clamped_min}")
        ov_rec: Dict[str, Any] = {
            "capsule_id": ov_cid,
            "title": subj_title,
            "text": subj_text,
            "source_pack": "character_private",
            "granularity": "detail",
            "min_stage": clamped_min,
            "max_stage": clamped_max,
            "perspective": f"subjective:{eff_persona}",
            "perspective_topic_key": pt_key,
            "afterglow_impulse": gap_impulse,
            "exclude_aliases": (),
        }
        overlay_records.append(ov_rec)
        dedup_slices[slice_key] = ov_rec
        records_by_target_cid.setdefault(target_obj.capsule_id, []).append(ov_rec)
        record_in_batch[ov_cid] = in_owning_batch
        ov_target_titles[ov_cid] = target_obj.title

    def _build_overlay_and_wb(
        recs: Sequence[Mapping[str, Any]],
    ) -> Tuple[ConceptCapsulePack, ConceptCapsulePack]:
        ov_specs = [AtomicCapsuleSpec.from_dict(r) for r in recs]
        ov_pack_local = ConceptCapsulePack(
            pack_id=eff_overlay_pack_id,
            world_id=world_base_pack.world_id,
            capsules=ov_specs,
            domain_kind=world_base_pack.domain_kind,
            default_stage=world_base_pack.default_stage,
            personas=[eff_persona],
            stage_labels=stage_labels_dict,
            overview_children={},
            metadata={
                "language": lang,
                "pack_role": "persona_overlay",
                "persona_id": eff_persona,
                "source_world_base_pack_id": world_base_pack.pack_id,
                "target_topic_links": dict(target_topic_links),
            },
        )
        wb_meta = dict(world_base_pack.metadata)
        prev_linked = [str(p) for p in (wb_meta.get("linked_personas") or ()) if str(p).strip()]
        if eff_persona not in prev_linked:
            prev_linked.append(eff_persona)
        wb_meta["linked_personas"] = prev_linked
        wb_pack_local = ConceptCapsulePack(
            pack_id=world_base_pack.pack_id,
            world_id=world_base_pack.world_id,
            capsules=wb_capsules,
            domain_kind=world_base_pack.domain_kind,
            default_stage=world_base_pack.default_stage,
            personas=list(world_base_pack.personas),
            stage_labels=stage_labels_dict,
            overview_children={k: list(v) for k, v in world_base_pack.overview_children.items()},
            metadata=wb_meta,
        )
        return ov_pack_local, wb_pack_local

    overlay_pack, linked_wb_pack = _build_overlay_and_wb(overlay_records)
    merged_preview = merge_capsule_packs(
        [linked_wb_pack, overlay_pack],
        pack_id=f"{world_base_pack.pack_id}__{eff_persona}_preview",
        world_id=world_base_pack.world_id,
        domain_kind=world_base_pack.domain_kind,
        on_id_conflict="namespace",
    )
    pre_merged_lint = lint_capsule_pack(merged_preview, tokenizer=tokenizer, strict=strict_lint)

    ov_repair_attempted = False
    ov_repair_fixed = 0
    if auto_repair and overlay_records:
        ov_rec_by_id = {r["capsule_id"]: r for r in overlay_records}
        ov_issues_by_id: Dict[str, List[Dict[str, Any]]] = {}
        ov_repair_candidates = (
            list(pre_merged_lint.errors)
            + list(pre_merged_lint.warnings)
            + [
                adv
                for adv in getattr(pre_merged_lint, "advisories", ())
                if adv.get("code") == "COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY"
                and adv.get("severity") != "warning"
            ]
        )
        for issue in ov_repair_candidates:
            cid = issue.get("capsule_id")
            if cid in ov_rec_by_id and issue.get("code") in _REPAIRABLE_ISSUE_CODES:
                ov_issues_by_id.setdefault(cid, []).append(dict(issue))
        if ov_issues_by_id:
            flagged_ov_payload = [
                {
                    "capsule_id": cid,
                    "title": ov_rec_by_id[cid]["title"],
                    "text": ov_rec_by_id[cid]["text"],
                    "paired_objective_title": ov_target_titles.get(cid, ""),
                    "diagnostics": [
                        {"code": iss["code"], "message": iss["message"]}
                        for iss in ov_issues_by_id[cid]
                    ],
                }
                for cid in ov_issues_by_id
            ]
            ov_canonical_ctx = list(
                dict.fromkeys(
                    [ov_target_titles.get(cid, "") for cid in ov_issues_by_id if ov_target_titles.get(cid, "")]
                    + [c.title for c in obj_caps if c.title]
                )
            )
            ov_repair_attempted, ov_repair_fixed = await _run_targeted_repair_pass(
                llm_client,
                lang=lang,
                flagged_payload=flagged_ov_payload,
                canonical_titles=ov_canonical_ctx,
                rec_by_id=ov_rec_by_id,
            )
            if ov_repair_fixed > 0:
                overlay_pack, linked_wb_pack = _build_overlay_and_wb(overlay_records)
                merged_preview = merge_capsule_packs(
                    [linked_wb_pack, overlay_pack],
                    pack_id=f"{world_base_pack.pack_id}__{eff_persona}_preview",
                    world_id=world_base_pack.world_id,
                    domain_kind=world_base_pack.domain_kind,
                    on_id_conflict="namespace",
                )

    final_merged_lint = lint_capsule_pack(merged_preview, tokenizer=tokenizer, strict=strict_lint)
    overlay_report: Dict[str, Any] = {
        "persona_id": eff_persona,
        "overlay_pack_id": overlay_pack.pack_id,
        "overlay_batches": len(batches),
        "overlay_batch_size": eff_batch_size,
        "split_retries": split_retries,
        "failed_batches": failed_batches,
        "raw_override_candidates": len(raw_overrides_with_scope),
        "num_overrides": len(overlay_pack.capsules),
        "skipped_missing_target": skipped_missing_target,
        "linked_world_base_ids": linked_wb_ids,
        "target_topic_links": dict(target_topic_links),
        "retired_override_ids": [c.capsule_id for c in overlay_pack.capsules if c.max_stage is not None],
        "repair_attempted": ov_repair_attempted,
        "repair_fixed_count": ov_repair_fixed,
        "merged_linter_report": final_merged_lint.to_dict(),
    }
    return overlay_pack, linked_wb_pack, overlay_report


_mine_persona_overlay_async = mine_persona_overlay_async


def mine_persona_overlay(
    world_base_pack: ConceptCapsulePack,
    persona_id: str,
    llm_client: Any,
    *,
    book_text: Optional[str] = None,
    stages: Optional[Union[str, Sequence[Any]]] = None,
    language: str = "auto",
    tokenizer: Any = None,
    auto_repair: bool = True,
    strict_lint: bool = False,
    pack_id: Optional[str] = None,
    concurrency: int = 4,
    overlay_batch_size: int = 12,
) -> Tuple[ConceptCapsulePack, ConceptCapsulePack, Dict[str, Any]]:
    """
    Step 2 Epistemic Overlay Miner: extract sparse `character_private` overrides on top of
    an existing whole-book `world_base` `ConceptCapsulePack`, clamping stage bounds, stamping
    paired `perspective_topic_key` anchors on a copied `linked_world_base_pack`, and validating
    with `CapsuleDataLinter`.

    Returns `(persona_overlay_pack, linked_world_base_pack, overlay_report)`.
    """
    return _run_coro_sync(
        _mine_persona_overlay_async(
            world_base_pack,
            persona_id,
            llm_client,
            book_text=book_text,
            stages=stages,
            language=language,
            tokenizer=tokenizer,
            auto_repair=auto_repair,
            strict_lint=strict_lint,
            pack_id=pack_id,
            concurrency=concurrency,
            overlay_batch_size=overlay_batch_size,
        )
    )


def _try_load_tokenizer(model_or_path: Optional[str]) -> Any:
    if not model_or_path:
        return None
    from transformers import AutoTokenizer  # lazy import so tests without HF stay lightweight

    return AutoTokenizer.from_pretrained(model_or_path, local_files_only=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cartridge v2.4 Slot 4 Book-to-Capsules Automated Miner"
    )
    parser.add_argument(
        "--book",
        required=False,
        default=None,
        help="Book file path or filename under pipeline/input/ (required unless --world_base_pack and --persona_overlay are set)",
    )
    parser.add_argument("--output_dir", default="pipeline/output/capsules", help="Output directory for capsules pack")
    parser.add_argument("--world_id", default=None, help="World identifier (default: derived from book filename)")
    parser.add_argument("--pack_id", default=None, help="Capsule pack ID (default: <world_id>_capsules)")
    parser.add_argument("--known_ip", action="store_true", help="Enable Known-IP explicit SVO locking pass")
    parser.add_argument("--personas", default=None, help="Comma-separated target persona IDs for subjective overlays")
    parser.add_argument(
        "--world_base_pack",
        default=None,
        help="Existing world_base capsule pack directory or JSONL for standalone Step 2 overlay extraction",
    )
    parser.add_argument(
        "--persona_overlay",
        default=None,
        help="Target persona_id for standalone character_private overlay extraction on top of --world_base_pack",
    )
    parser.add_argument(
        "--merged_output_dir",
        default=None,
        help="Optional directory to also export the merged (linked world_base + overlay) pack in --persona_overlay mode",
    )
    parser.add_argument(
        "--overlay_mode",
        choices=["decoupled", "inline"],
        default="decoupled",
        help="Overlay extraction strategy ('decoupled' two-stage default or 'inline' legacy single-pass)",
    )
    parser.add_argument(
        "--overlay_batch_size",
        type=int,
        default=12,
        help="Max world_base capsules per Step 2 persona overlay LLM request (default: 12)",
    )
    parser.add_argument("--stages_file", default=None, help="Optional JSON file defining explicit stages")
    parser.add_argument(
        "--language",
        choices=["auto", "zh", "en"],
        default="auto",
        help="Book language ('auto' | 'zh' | 'en', default: auto)",
    )
    parser.add_argument("--tokenizer", default=None, help="Optional local HF tokenizer path for exact token counts")
    parser.add_argument("--config", default="pipeline/config.yaml", help="Pipeline YAML config path")
    parser.add_argument("--chunk_chars", type=int, default=4500, help="Chunk size in chars (default: 4500)")
    parser.add_argument("--chunk_overlap", type=int, default=250, help="Chunk overlap in chars (default: 250)")
    parser.add_argument("--max_chunks", type=int, default=None, help="Optional cap on chunks per stage")
    parser.add_argument("--focus_entities", default=None, help="Comma-separated focus entity names")
    parser.add_argument("--no_auto_repair", action="store_true", help="Disable targeted LLM lint repair pass")
    parser.add_argument("--strict", action="store_true", help="Fail if any linter warning/hard_warning remains")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.persona_overlay and not args.world_base_pack:
        raise ValueError("--persona_overlay requires --world_base_pack.")
    if not args.persona_overlay and not args.book:
        raise ValueError("Either --book or (--world_base_pack and --persona_overlay) must be specified.")

    cfg = load_pipeline_config(args.config)
    llm_client = LLMClient(cfg.get("llm") or {})
    if is_placeholder_secret(llm_client.api_key):
        raise ValueError(
            "CARTRIDGE_LLM_API_KEY is not configured (set in environment or .env)."
        )

    book_path: Optional[str] = None
    book_text: Optional[str] = None
    if args.book:
        book_path = _resolve_book_path(args.book)
        with open(book_path, "r", encoding="utf-8") as f:
            book_text = f.read()

    tok = _try_load_tokenizer(args.tokenizer)

    if args.persona_overlay:
        wb_pack = load_capsule_pack(args.world_base_pack)
        overlay_pack, linked_wb_pack, overlay_report = mine_persona_overlay(
            wb_pack,
            args.persona_overlay,
            llm_client,
            book_text=book_text,
            stages=args.stages_file,
            language=args.language,
            tokenizer=tok,
            auto_repair=not args.no_auto_repair,
            strict_lint=bool(args.strict),
            pack_id=args.pack_id,
            overlay_batch_size=args.overlay_batch_size,
        )
        merged_lint = overlay_report["merged_linter_report"]
        if not merged_lint["passed"]:
            raise ValueError(
                f"CapsuleDataLinter failed (strict={bool(args.strict)}): "
                f"{merged_lint['errors'] or merged_lint['warnings']}"
            )
        jsonl_path, manifest_path = save_capsule_pack(
            args.output_dir,
            overlay_pack,
            linter_report=merged_lint,
        )
        report_path = os.path.join(args.output_dir, "persona_overlay_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(overlay_report, f, ensure_ascii=False, indent=2)

        merged_paths: Optional[Tuple[str, str]] = None
        if args.merged_output_dir:
            merged_pack = merge_capsule_packs(
                [linked_wb_pack, overlay_pack],
                pack_id=f"{wb_pack.pack_id}__{_slugify_id(args.persona_overlay, 'persona')}_merged",
                world_id=wb_pack.world_id,
                domain_kind=wb_pack.domain_kind,
                on_id_conflict="namespace",
            )
            merged_pack.metadata = {
                **{k: v for k, v in merged_pack.metadata.items() if k != "persona_id"},
                "pack_role": "merged",
            }
            merged_lint_obj = lint_capsule_pack(
                merged_pack,
                tokenizer=tok,
                strict=bool(args.strict),
            )
            if not merged_lint_obj.passed:
                raise ValueError(
                    f"Merged CapsuleDataLinter failed (strict={bool(args.strict)}): "
                    f"{merged_lint_obj.errors or merged_lint_obj.warnings}"
                )
            merged_paths = save_capsule_pack(
                args.merged_output_dir,
                merged_pack,
                linter_report=merged_lint_obj,
            )

        out: Dict[str, Any] = {
            "jsonl_path": jsonl_path,
            "manifest_path": manifest_path,
            "report_path": report_path,
            "num_capsules": len(overlay_pack.capsules),
            "linter_passed": bool(merged_lint["passed"]),
        }
        if merged_paths is not None:
            out["merged_jsonl_path"] = merged_paths[0]
            out["merged_manifest_path"] = merged_paths[1]
        return out

    from pipeline.miners.capsules.world_miner import mine_capsules_from_book

    assert book_text is not None and book_path is not None
    eff_world_id = args.world_id or os.path.splitext(os.path.basename(book_path))[0]
    personas_list = (
        [p.strip() for p in str(args.personas).split(",") if p.strip()]
        if args.personas
        else []
    )
    focus_list = (
        [e.strip() for e in str(args.focus_entities).split(",") if e.strip()]
        if args.focus_entities
        else []
    )

    pack, report = mine_capsules_from_book(
        book_text,
        llm_client,
        world_id=eff_world_id,
        pack_id=args.pack_id,
        language=args.language,
        known_ip=bool(args.known_ip),
        personas=personas_list,
        stages=args.stages_file,
        focus_entities=focus_list,
        chunk_chars=args.chunk_chars,
        chunk_overlap=args.chunk_overlap,
        max_chunks=args.max_chunks,
        auto_repair=not args.no_auto_repair,
        tokenizer=tok,
        strict_lint=bool(args.strict),
        overlay_mode=args.overlay_mode,
        overlay_batch_size=args.overlay_batch_size,
    )

    if not report["linter_report"]["passed"]:
        raise ValueError(
            f"CapsuleDataLinter failed (strict={bool(args.strict)}): "
            f"{report['linter_report']['errors'] or report['linter_report']['warnings']}"
        )

    jsonl_path, manifest_path = save_capsule_pack(
        args.output_dir,
        pack,
        linter_report=report["linter_report"],
    )
    report_path = os.path.join(args.output_dir, "capsule_mining_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return {
        "jsonl_path": jsonl_path,
        "manifest_path": manifest_path,
        "report_path": report_path,
        "num_capsules": len(pack.capsules),
        "linter_passed": bool(report["linter_report"]["passed"]),
        "overlay_mode": report.get("overlay_mode", "decoupled"),
    }


__all__ = [
    "build_arg_parser",
    "main",
    "mine_persona_overlay",
    "mine_persona_overlay_async",
]

if __name__ == "__main__":
    main()
