"""
Cartridge v2.2+ Conditional Synaptic Bridges Package (`pipeline.miners.bridges`).

Exports bridge recipe extraction, sparse bridge assembly/packing (`bridge_assembler`),
and lazy-loaded three-tier bridge verification (`bridge_verifier`).
"""

from typing import TYPE_CHECKING, Any

from pipeline.miners.bridges.bridge_assembler import (
    VALID_BRIDGE_TYPES,
    BaseBridgePacker,
    BridgeRuleRecipe,
    DownstreamConsequenceSlice,
    Slot5BridgePacker,
    UpstreamFactorSlice,
    build_arg_parser,
    build_default_bridge_verifier,
    compile_bridge_recipes,
    extract_bridge_recipes_from_book,
    fit_sparse_synaptic_bridge,
    load_bridge_recipes_json,
    main,
    mine_consequence_slice_with_q85,
    mine_disjoint_upstream_factors,
    save_bridge_recipes_json,
)

if TYPE_CHECKING:
    from pipeline.miners.bridges import bridge_assembler, bridge_verifier
    from pipeline.miners.bridges.bridge_verifier import (
        VALID_CELL_KEYS,
        compute_bridge_seq_gate_np,
        compute_continuation_logprob_and_ppl,
        evaluate_bridge_truth_table_from_acts,
        filter_and_certify_bridges,
        scan_entity_leakage,
        verify_bridge_blind_generation,
        verify_bridge_counterfactual_logprob,
        verify_bridge_truth_table_prefill,
    )

_VERIFIER_EXPORTS = frozenset(
    {
        "VALID_CELL_KEYS",
        "compute_bridge_seq_gate_np",
        "compute_continuation_logprob_and_ppl",
        "evaluate_bridge_truth_table_from_acts",
        "filter_and_certify_bridges",
        "scan_entity_leakage",
        "verify_bridge_blind_generation",
        "verify_bridge_counterfactual_logprob",
        "verify_bridge_truth_table_prefill",
    }
)


def __getattr__(name: str) -> Any:
    if name == "bridge_assembler":
        from pipeline.miners.bridges import bridge_assembler as _ba

        return _ba
    if name == "bridge_verifier":
        from pipeline.miners.bridges import bridge_verifier as _bv

        return _bv
    if name in _VERIFIER_EXPORTS:
        from pipeline.miners.bridges import bridge_verifier as _bv

        return getattr(_bv, name)
    raise AttributeError(f"module 'pipeline.miners.bridges' has no attribute '{name}'")


__all__ = [
    "VALID_BRIDGE_TYPES",
    "VALID_CELL_KEYS",
    "BaseBridgePacker",
    "BridgeRuleRecipe",
    "DownstreamConsequenceSlice",
    "Slot5BridgePacker",
    "UpstreamFactorSlice",
    "bridge_assembler",
    "bridge_verifier",
    "build_arg_parser",
    "build_default_bridge_verifier",
    "compile_bridge_recipes",
    "compute_bridge_seq_gate_np",
    "compute_continuation_logprob_and_ppl",
    "evaluate_bridge_truth_table_from_acts",
    "extract_bridge_recipes_from_book",
    "filter_and_certify_bridges",
    "fit_sparse_synaptic_bridge",
    "load_bridge_recipes_json",
    "main",
    "mine_consequence_slice_with_q85",
    "mine_disjoint_upstream_factors",
    "save_bridge_recipes_json",
    "scan_entity_leakage",
    "verify_bridge_blind_generation",
    "verify_bridge_counterfactual_logprob",
    "verify_bridge_truth_table_prefill",
]
