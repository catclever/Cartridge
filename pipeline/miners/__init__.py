"""
Cartridge Four-Slot & Synaptic Miners Package (`pipeline.miners`).

Organized strictly by the 4-Slot Architecture (`kb/two_engine_chassis_and_four_slot_charter.md`):
  - Unified Book-Soul Ledger (Read Once, Fill Both Slots 2 & 3):
    `pipeline.miners.book_soul_ledger`
  - Slot 1 (`Style`): `pipeline.miners.style_miner`
  - Slot 2 (`Cognition`): `pipeline.miners.cognition_miner`, `pipeline.miners.slot2_quotes`
  - Slot 3 (`Attitude`): `pipeline.miners.attitude`
  - Slot 4 (`Concepts` v2 capsules & legacy v2.3 faceted prism):
    `pipeline.miners.capsules` and `pipeline.miners.faceted_concepts`
  - Slot 3/v2.2 Synaptic Bridges: `pipeline.miners.bridges`
  - Unified Cartridge Mother-Furnace Assembler: `pipeline.miners.soul_assembler`

Submodules and symbols are resolved lazily via PEP 562 `__getattr__` so importing leaf data
modules (`pipeline.miners.capsules.schema`, `pipeline.miners.faceted_concepts`,
`pipeline.miners.attitude.base`, `pipeline.miners.book_soul_ledger`) from `pipeline.runtime`
never creates circular imports.
"""

import importlib
from typing import TYPE_CHECKING, Any, Dict, Tuple

if TYPE_CHECKING:
    from pipeline.miners import (
        attitude,
        book_soul_ledger,
        bridges,
        capsules,
        cognition_miner,
        faceted_concepts,
        slot2_quotes,
        soul_assembler,
        style_miner,
    )

_SUBMODULES = frozenset(
    {
        "attitude",
        "book_soul_ledger",
        "bridges",
        "capsules",
        "cognition_miner",
        "faceted_concepts",
        "slot2_quotes",
        "soul_assembler",
        "style_miner",
    }
)

_SYMBOL_TO_SUBMODULE: Dict[str, Tuple[str, str]] = {
    # Unified Book-Soul Ledger (Dual-Slot 2 & 3 SSOT)
    "BOOK_SOUL_LEDGER_FORMAT_ID": (
        "pipeline.miners.book_soul_ledger",
        "BOOK_SOUL_LEDGER_FORMAT_ID",
    ),
    "HIGH_DENSITY_SLOT2_FORMS": (
        "pipeline.miners.book_soul_ledger",
        "HIGH_DENSITY_SLOT2_FORMS",
    ),
    "LEGAL_SLOT2_PROJECTION_PROFILES": (
        "pipeline.miners.book_soul_ledger",
        "LEGAL_SLOT2_PROJECTION_PROFILES",
    ),
    "BookSoulLedger": ("pipeline.miners.book_soul_ledger", "BookSoulLedger"),
    "BookSoulLedgerEntry": ("pipeline.miners.book_soul_ledger", "BookSoulLedgerEntry"),
    "export_dual_slot_artifacts": (
        "pipeline.miners.book_soul_ledger",
        "export_dual_slot_artifacts",
    ),
    "extract_trigger_context": (
        "pipeline.miners.book_soul_ledger",
        "extract_trigger_context",
    ),
    "load_book_soul_ledger": (
        "pipeline.miners.book_soul_ledger",
        "load_book_soul_ledger",
    ),
    "save_book_soul_ledger": (
        "pipeline.miners.book_soul_ledger",
        "save_book_soul_ledger",
    ),
    # Slot 1: Style
    "StyleMiner": ("pipeline.miners.style_miner", "StyleMiner"),
    "mine_style_pairs_from_book": ("pipeline.miners.style_miner", "mine_style_pairs_from_book"),
    "mine_style_slices_from_pairs": ("pipeline.miners.style_miner", "mine_style_slices_from_pairs"),
    # Slot 2: Cognition
    "extract_cognition_pairs_from_book": (
        "pipeline.miners.cognition_miner",
        "extract_cognition_pairs_from_book",
    ),
    "filter_cognition_pairs": ("pipeline.miners.cognition_miner", "filter_cognition_pairs"),
    "load_cognition_pairs_json": ("pipeline.miners.cognition_miner", "load_cognition_pairs_json"),
    "mine_cognition_slices_from_pairs": (
        "pipeline.miners.cognition_miner",
        "mine_cognition_slices_from_pairs",
    ),
    "resolve_cognition_language": ("pipeline.miners.cognition_miner", "resolve_cognition_language"),
    "save_cognition_pairs_json": ("pipeline.miners.cognition_miner", "save_cognition_pairs_json"),
    # Slot 3: Attitude
    "AttitudeDataSlotSpec": ("pipeline.miners.attitude", "AttitudeDataSlotSpec"),
    "BaseAttitudeAssembler": ("pipeline.miners.attitude", "BaseAttitudeAssembler"),
    "SceneReplyPair": ("pipeline.miners.attitude", "SceneReplyPair"),
    "derive_default_persona_reply": (
        "pipeline.miners.attitude",
        "derive_default_persona_reply",
    ),
    "derive_scenes_for_ledger": ("pipeline.miners.attitude", "derive_scenes_for_ledger"),
    "populate_ledger_blind_base_replies": (
        "pipeline.miners.attitude",
        "populate_ledger_blind_base_replies",
    ),
    "reuse_validated_r1_entries": (
        "pipeline.miners.attitude",
        "reuse_validated_r1_entries",
    ),
    "run_ledger_slot3_derivation": (
        "pipeline.miners.attitude",
        "run_ledger_slot3_derivation",
    ),
    # Slot 4: Concepts v2 Capsules & Legacy v2.3 Faceted Prism
    "CONCEPT_CAPSULE_PACK_FORMAT_ID": (
        "pipeline.miners.capsules.schema",
        "CONCEPT_CAPSULE_PACK_FORMAT_ID",
    ),
    "LEGAL_GRANULARITIES": ("pipeline.miners.capsules.schema", "LEGAL_GRANULARITIES"),
    "LEGAL_SOURCE_PACKS": ("pipeline.miners.capsules.schema", "LEGAL_SOURCE_PACKS"),
    "AtomicCapsuleSpec": ("pipeline.miners.capsules.schema", "AtomicCapsuleSpec"),
    "CapsuleDataLinter": ("pipeline.miners.capsules.linter", "CapsuleDataLinter"),
    "CapsuleLintIssue": ("pipeline.miners.capsules.linter", "CapsuleLintIssue"),
    "CapsuleLintReport": ("pipeline.miners.capsules.linter", "CapsuleLintReport"),
    "ConceptCapsulePack": ("pipeline.miners.capsules.schema", "ConceptCapsulePack"),
    "lint_capsule_pack": ("pipeline.miners.capsules.linter", "lint_capsule_pack"),
    "lint_raw_capsule_records": ("pipeline.miners.capsules.linter", "lint_raw_capsule_records"),
    "load_capsule_pack": ("pipeline.miners.capsules.schema", "load_capsule_pack"),
    "merge_capsule_packs": ("pipeline.miners.capsules.schema", "merge_capsule_packs"),
    "mine_capsules_from_book": ("pipeline.miners.capsules.world_miner", "mine_capsules_from_book"),
    "mine_persona_overlay": ("pipeline.miners.capsules.overlay_miner", "mine_persona_overlay"),
    "mine_persona_overlay_async": (
        "pipeline.miners.capsules.overlay_miner",
        "mine_persona_overlay_async",
    ),
    "save_capsule_pack": ("pipeline.miners.capsules.schema", "save_capsule_pack"),
    "split_book_into_stages": ("pipeline.miners.capsules.stage_splitter", "split_book_into_stages"),
    "FACETED_CONCEPTS_FORMAT_ID": (
        "pipeline.miners.faceted_concepts",
        "FACETED_CONCEPTS_FORMAT_ID",
    ),
    "ConceptEntityCore": ("pipeline.miners.faceted_concepts", "ConceptEntityCore"),
    "ConceptFacetItem": ("pipeline.miners.faceted_concepts", "ConceptFacetItem"),
    "FacetProbeRecipe": ("pipeline.miners.faceted_concepts", "FacetProbeRecipe"),
    "FacetedConceptConfig": ("pipeline.miners.faceted_concepts", "FacetedConceptConfig"),
    "compile_faceted_concept_pack": (
        "pipeline.miners.faceted_concepts",
        "compile_faceted_concept_pack",
    ),
    "load_faceted_concepts_safetensors": (
        "pipeline.miners.faceted_concepts",
        "load_faceted_concepts_safetensors",
    ),
    "save_faceted_concepts_safetensors": (
        "pipeline.miners.faceted_concepts",
        "save_faceted_concepts_safetensors",
    ),
    # Slot 5 / v2.2 Conditional Synaptic Bridges
    "BridgeRuleRecipe": ("pipeline.miners.bridges", "BridgeRuleRecipe"),
    "Slot5BridgePacker": ("pipeline.miners.bridges", "Slot5BridgePacker"),
    "compile_bridge_recipes": ("pipeline.miners.bridges", "compile_bridge_recipes"),
    "extract_bridge_recipes_from_book": (
        "pipeline.miners.bridges",
        "extract_bridge_recipes_from_book",
    ),
    "filter_and_certify_bridges": ("pipeline.miners.bridges", "filter_and_certify_bridges"),
    "verify_bridge_truth_table_prefill": (
        "pipeline.miners.bridges",
        "verify_bridge_truth_table_prefill",
    ),
    # Mother-Furnace Soul Assembler
    "assemble_v2_1_soul_cartridge": (
        "pipeline.miners.soul_assembler",
        "assemble_v2_1_soul_cartridge",
    ),
    "find_entity_contaminated_features": (
        "pipeline.miners.soul_assembler",
        "find_entity_contaminated_features",
    ),
    "mine_bidirectional_slot_slice": (
        "pipeline.miners.soul_assembler",
        "mine_bidirectional_slot_slice",
    ),
    "mine_pp_msae_style_slice": ("pipeline.miners.soul_assembler", "mine_pp_msae_style_slice"),
}


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(f"pipeline.miners.{name}")
    target = _SYMBOL_TO_SUBMODULE.get(name)
    if target is not None:
        mod = importlib.import_module(target[0])
        return getattr(mod, target[1])
    raise AttributeError(f"module 'pipeline.miners' has no attribute '{name}'")


__all__ = sorted(tuple(_SUBMODULES) + tuple(_SYMBOL_TO_SUBMODULE.keys()))
