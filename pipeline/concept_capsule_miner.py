"""
Backward-compatible facade for `pipeline.concept_capsule_miner`.

Canonical Slot 4 Concept Capsule miners live under `pipeline.miners.capsules`
(`prompts`, `stage_splitter`, `world_miner`, `overlay_miner`).
"""

from pipeline.miners.capsules.overlay_miner import (
    _build_overlay_timeline_index,
    _mine_persona_overlay_async,
    _partition_overlay_batches,
    _try_load_tokenizer,
    build_arg_parser,
    main,
    mine_persona_overlay,
    mine_persona_overlay_async,
)
from pipeline.miners.capsules.prompts import (
    _EXTRACT_SYS_EN,
    _EXTRACT_SYS_ZH,
    _EXTRACT_USER_EN,
    _EXTRACT_USER_ZH,
    _INLINE_GAP_ADDENDUM_EN,
    _INLINE_GAP_ADDENDUM_ZH,
    _OVERLAY_SYS_EN,
    _OVERLAY_SYS_ZH,
    _OVERLAY_USER_EN,
    _OVERLAY_USER_ZH,
    _REPAIR_USER_EN,
    _REPAIR_USER_ZH,
    _SVO_USER_EN,
    _SVO_USER_ZH,
    _SYNTH_USER_EN,
    _SYNTH_USER_ZH,
)
from pipeline.miners.capsules.stage_splitter import (
    _CHAPTER_MARKER_PATTERNS,
    _CJK_CHAR_RE,
    _CONNECTOR_EDGE_RE,
    _DISGUISE_CUE_RE,
    _EN_WORD_STOPWORDS,
    _MARKDOWN_BULLET_PREFIX_RE,
    _MARKDOWN_HEADING_PREFIX_RE,
    _REPAIRABLE_ISSUE_CODES,
    _ROMAN_MAP,
    _STAGE_MARKER_LINE_PATTERNS,
    _ZH_NUM_MAP,
    _ZH_UNIT_MAP,
    _are_near_duplicate_details,
    _char_bigrams,
    _choose_best_group_title,
    _format_ledger_for_prompt,
    _longest_common_contiguous_substring,
    _matches_focus,
    _merge_impulses,
    _norm_key,
    _normalize_impulse,
    _parse_json_dict,
    _parse_json_dict_strict,
    _parse_stage_number,
    _partition_chapters_into_stages,
    _run_targeted_repair_pass,
    _slugify_id,
    sanitize_capsule_text,
    sanitize_capsule_title,
    split_book_into_stages,
)
from pipeline.miners.capsules.world_miner import (
    _mine_capsules_async,
    mine_capsules_from_book,
)

__all__ = [
    "build_arg_parser",
    "main",
    "mine_capsules_from_book",
    "mine_persona_overlay",
    "mine_persona_overlay_async",
    "sanitize_capsule_text",
    "sanitize_capsule_title",
    "split_book_into_stages",
]

if __name__ == "__main__":
    raise SystemExit(main())
