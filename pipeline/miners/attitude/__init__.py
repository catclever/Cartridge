"""
Slot 3 (`Attitude`) Miners Package (`pipeline.miners.attitude`).

Exports:
  - Plugin seam & slot reservation/active contracts (`BaseAttitudeAssembler`, `AttitudeDataSlotSpec`),
  - Canonical Route 1 Scene-Reply schema & pack I/O (`SceneReplyPair`, `AttitudeSceneReplyPack`,
    `save_attitude_pack`, `load_attitude_pack`, `ATTITUDE_PACK_FORMAT_ID`),
  - Static pure-objective `D_off` bank (`D_OFF_BANK_ID`, `D_OFF_OBJECTIVE_BANK_ZH`,
    `D_OFF_OBJECTIVE_BANK_EN`, `get_d_off_objective_prompts`, `save_d_off_bank_jsonl`),
  - Bilingual extraction & blind-prose prompts (`ATTITUDE_EXTRACT_*`, `BLIND_PROSE_SYSTEM_PROMPT_*`),
  - Deterministic linter & verbatim quote grounding (`AttitudeDataLinter`, `AttitudeLintIssue`,
    `AttitudeLintReport`, `lint_attitude_pack`, `verify_quote_in_book`),
  - Whole-book Route 1 dual-pole miner & blind base-reply generator (`mine_attitude_pairs_from_book`,
    `generate_blind_base_replies`),
  - Zero-remine `BookSoulLedger` Slot 3 derivation pipeline (`derive_scenes_for_ledger`,
    `reuse_validated_r1_entries`, `populate_ledger_blind_base_replies`, `run_ledger_slot3_derivation`),
  - Cartridge v2.6 zero-SAE ValueForest compiler & assembler (`ValueForestAttitudeAssembler`,
    `compile_value_forest_attitude_bank`).
"""

from pipeline.miners.attitude.base import (
    AttitudeDataSlotSpec,
    BaseAttitudeAssembler,
)
from pipeline.miners.attitude.d_off_bank import (
    D_OFF_BANK_ID,
    D_OFF_CATEGORIES,
    D_OFF_OBJECTIVE_BANK_EN,
    D_OFF_OBJECTIVE_BANK_ZH,
    get_d_off_objective_prompts,
    save_d_off_bank_jsonl,
)
from pipeline.miners.attitude.linter import (
    FOURTH_WALL_INTERVIEW_PATTERNS,
    AttitudeDataLinter,
    AttitudeLintIssue,
    AttitudeLintReport,
    compute_verbatim_fidelity,
    find_scene_spoiler_leakage,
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
    SPECTRUM_DOMAINS,
)
from pipeline.miners.attitude.schema import (
    ATTITUDE_PACK_FORMAT_ID,
    LEGAL_EVIDENCE_FORMS,
    LEGAL_POLARITIES,
    LEGAL_SOURCE_TYPES,
    LEGAL_SPECTRUM_DOMAINS,
    AttitudeSceneReplyPack,
    SceneReplyPair,
    load_attitude_pack,
    save_attitude_pack,
)

__all__ = [
    "ATTITUDE_EXTRACT_SYS_EN",
    "ATTITUDE_EXTRACT_SYS_ZH",
    "ATTITUDE_EXTRACT_USER_EN",
    "ATTITUDE_EXTRACT_USER_ZH",
    "ATTITUDE_PACK_FORMAT_ID",
    "BLIND_PROSE_SYSTEM_PROMPT_EN",
    "BLIND_PROSE_SYSTEM_PROMPT_ZH",
    "DERIVE_SCENE_BATCH_SYS_EN",
    "DERIVE_SCENE_BATCH_SYS_ZH",
    "DERIVE_SCENE_BATCH_USER_EN",
    "DERIVE_SCENE_BATCH_USER_ZH",
    "D_OFF_BANK_ID",
    "D_OFF_CATEGORIES",
    "D_OFF_OBJECTIVE_BANK_EN",
    "D_OFF_OBJECTIVE_BANK_ZH",
    "FOURTH_WALL_INTERVIEW_PATTERNS",
    "LEGAL_EVIDENCE_FORMS",
    "LEGAL_POLARITIES",
    "LEGAL_SOURCE_TYPES",
    "LEGAL_SPECTRUM_DOMAINS",
    "SPECTRUM_DOMAINS",
    "AttitudeDataLinter",
    "AttitudeDataSlotSpec",
    "AttitudeLintIssue",
    "AttitudeLintReport",
    "AttitudeSceneReplyPack",
    "BaseAttitudeAssembler",
    "SceneReplyPair",
    "ValueForestAttitudeAssembler",
    "build_arg_parser",
    "compile_value_forest_attitude_bank",
    "compute_verbatim_fidelity",
    "derive_default_persona_reply",
    "derive_scenes_for_ledger",
    "find_scene_spoiler_leakage",
    "generate_blind_base_replies",
    "get_d_off_objective_prompts",
    "is_near_duplicate_text",
    "lint_attitude_pack",
    "load_attitude_pack",
    "main",
    "mine_attitude_pairs_from_book",
    "populate_ledger_blind_base_replies",
    "reuse_validated_r1_entries",
    "run_ledger_slot3_derivation",
    "save_attitude_pack",
    "save_d_off_bank_jsonl",
    "strip_thinking_tags",
    "verify_quote_in_book",
]

_LAZY_BOOK_MINER_EXPORTS = frozenset(
    {
        "build_arg_parser",
        "generate_blind_base_replies",
        "main",
        "mine_attitude_pairs_from_book",
        "strip_thinking_tags",
    }
)

_LAZY_LEDGER_DERIVER_EXPORTS = frozenset(
    {
        "DERIVE_SCENE_BATCH_SYS_EN",
        "DERIVE_SCENE_BATCH_SYS_ZH",
        "DERIVE_SCENE_BATCH_USER_EN",
        "DERIVE_SCENE_BATCH_USER_ZH",
        "derive_default_persona_reply",
        "derive_scenes_for_ledger",
        "populate_ledger_blind_base_replies",
        "reuse_validated_r1_entries",
        "run_ledger_slot3_derivation",
    }
)

_LAZY_VALUE_FOREST_EXPORTS = frozenset(
    {
        "ValueForestAttitudeAssembler",
        "compile_value_forest_attitude_bank",
    }
)


def __getattr__(name: str):
    if name in _LAZY_BOOK_MINER_EXPORTS:
        from pipeline.miners.attitude import book_miner as _bm

        return getattr(_bm, name)
    if name in _LAZY_LEDGER_DERIVER_EXPORTS:
        from pipeline.miners.attitude import ledger_deriver as _ld

        return getattr(_ld, name)
    if name in _LAZY_VALUE_FOREST_EXPORTS:
        from pipeline.miners.attitude import value_forest_compiler as _vf

        return getattr(_vf, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
