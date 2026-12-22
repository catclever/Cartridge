"""
Slot 4 `Concepts v2` Modular Package (`pipeline/miners/capsules`).

Exports the atomic capsule schema, pack serialization & lossless merger (`schema`),
deterministic data linter (`linter`), bilingual prompt templates (`prompts`), book stage
segmentation & sanitization (`stage_splitter`), Step 1 whole-book `world_base` miner
(`world_miner`), and Step 2 decoupled epistemic persona overlay miner (`overlay_miner`).
"""

from pipeline.miners.capsules.linter import (
    CapsuleDataLinter,
    CapsuleLintIssue,
    CapsuleLintReport,
    lint_capsule_pack,
    lint_raw_capsule_records,
)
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
from pipeline.miners.capsules.schema import (
    CAPSULE_TOKEN_HARD_CAP,
    CAPSULE_TOKEN_MIN_FLOOR,
    CAPSULE_TOKEN_SOFT_CAP,
    CONCEPT_CAPSULE_PACK_FORMAT_ID,
    FORBIDDEN_FOURTH_WALL_SPOILER_PHRASES,
    FORBIDDEN_MANUAL_TRIGGER_FIELDS,
    FORBIDDEN_STAGE_META_PATTERNS,
    GENERIC_FRAGMENT_TITLES,
    HINDSIGHT_REVERSE_PATCH_PATTERNS,
    LEGAL_GRANULARITIES,
    LEGAL_SOURCE_PACKS,
    SOURCE_PACK_PRECEDENCE,
    SUBJECTIVE_PINK_ELEPHANT_PATTERNS,
    AtomicCapsuleSpec,
    ConceptCapsulePack,
    estimate_capsule_tokens,
    load_capsule_pack,
    merge_capsule_packs,
    save_capsule_pack,
)
from pipeline.miners.capsules.stage_splitter import (
    _REPAIRABLE_ISSUE_CODES,
    _run_targeted_repair_pass,
    sanitize_capsule_text,
    sanitize_capsule_title,
    split_book_into_stages,
)
from pipeline.miners.capsules.world_miner import (
    _mine_capsules_async,
    mine_capsules_from_book,
)
from pipeline.miners.capsules.atlas_assembler import compile_concept_atlas_v2

__all__ = [
    "AtomicCapsuleSpec",
    "CAPSULE_TOKEN_HARD_CAP",
    "CAPSULE_TOKEN_MIN_FLOOR",
    "CAPSULE_TOKEN_SOFT_CAP",
    "CONCEPT_CAPSULE_PACK_FORMAT_ID",
    "CapsuleDataLinter",
    "CapsuleLintIssue",
    "CapsuleLintReport",
    "ConceptCapsulePack",
    "FORBIDDEN_FOURTH_WALL_SPOILER_PHRASES",
    "FORBIDDEN_MANUAL_TRIGGER_FIELDS",
    "FORBIDDEN_STAGE_META_PATTERNS",
    "GENERIC_FRAGMENT_TITLES",
    "HINDSIGHT_REVERSE_PATCH_PATTERNS",
    "LEGAL_GRANULARITIES",
    "LEGAL_SOURCE_PACKS",
    "SOURCE_PACK_PRECEDENCE",
    "SUBJECTIVE_PINK_ELEPHANT_PATTERNS",
    "build_arg_parser",
    "compile_concept_atlas_v2",
    "estimate_capsule_tokens",
    "lint_capsule_pack",
    "lint_raw_capsule_records",
    "load_capsule_pack",
    "main",
    "merge_capsule_packs",
    "mine_capsules_from_book",
    "mine_persona_overlay",
    "mine_persona_overlay_async",
    "sanitize_capsule_text",
    "sanitize_capsule_title",
    "save_capsule_pack",
    "split_book_into_stages",
]
