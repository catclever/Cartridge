"""
Backward-compatible facade for `pipeline.bridge_assembler`.

Canonical Slot 5 / v2.2 Conditional Synaptic Bridge assembler lives at
`pipeline.miners.bridges.bridge_assembler`.
"""

from pipeline.miners.bridges.bridge_assembler import (
    _BOOK_BRIDGE_SYSTEM_PROMPT,
    _BOOK_BRIDGE_USER_TEMPLATE,
    VALID_BRIDGE_TYPES,
    VALID_CELL_KEYS,
    BaseBridgePacker,
    BridgeRuleRecipe,
    DownstreamConsequenceSlice,
    Slot5BridgePacker,
    UpstreamFactorSlice,
    _align_recipes_to_available_sae_layers,
    _build_upstream_slice,
    _chunk_book_text,
    _clean_str_list,
    _encode_jumprelu_numpy,
    _filter_complete_recipes,
    _invoke_verifier_fn,
    _normalize_2x2_dict,
    _parse_llm_recipes_payload,
    _parse_sae_map,
    _pool_outer_features_for_seqs,
    _rank_select_consequence_indices,
    _read_text_lines_or_json,
    _resolve_entity_terms_arg,
    _run_coro_sync,
    _select_factor_indices,
    _slugify_bridge_id,
    _trim_seq_prefix,
    build_arg_parser,
    build_default_bridge_verifier,
    compile_bridge_recipes,
    extract_bridge_recipes_from_book,
    find_entity_contaminated_features,
    fit_sparse_synaptic_bridge,
    load_bridge_recipes_json,
    main,
    mine_consequence_slice_with_q85,
    mine_disjoint_upstream_factors,
    save_bridge_recipes_json,
)

__all__ = [
    "BaseBridgePacker",
    "BridgeRuleRecipe",
    "DownstreamConsequenceSlice",
    "Slot5BridgePacker",
    "UpstreamFactorSlice",
    "build_arg_parser",
    "build_default_bridge_verifier",
    "compile_bridge_recipes",
    "extract_bridge_recipes_from_book",
    "fit_sparse_synaptic_bridge",
    "load_bridge_recipes_json",
    "main",
    "mine_consequence_slice_with_q85",
    "mine_disjoint_upstream_factors",
    "save_bridge_recipes_json",
]

if __name__ == "__main__":
    raise SystemExit(main())
