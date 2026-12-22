"""
Backward-compatible facade for `pipeline.faceted_concepts`.

Canonical legacy v2.3 Slot 4 Compound Concept Prism module lives at
`pipeline.miners.faceted_concepts`.
"""

from pipeline.miners.faceted_concepts import (
    _CONTROL_TOKEN_STRS,
    _ROLE_TOKEN_STRS,
    FACETED_CONCEPTS_FORMAT_ID,
    VALID_FACET_TYPES,
    ConceptEntityCore,
    ConceptFacetItem,
    FacetedConceptConfig,
    FacetProbeRecipe,
    _check_finite,
    _extract_latest_user_slice,
    _format_compile_prompt,
    _load_st_tensors,
    _read_faceted_concepts_metadata,
    _resolve_compile_special_and_role_ids,
    _resolve_faceted_concepts_path,
    compile_faceted_concept_pack,
    fit_projected_ista_nonneg,
    load_faceted_concepts_safetensors,
    match_entity_aliases,
    save_faceted_concepts_safetensors,
)

__all__ = [
    "ConceptEntityCore",
    "ConceptFacetItem",
    "FACETED_CONCEPTS_FORMAT_ID",
    "FacetProbeRecipe",
    "FacetedConceptConfig",
    "VALID_FACET_TYPES",
    "compile_faceted_concept_pack",
    "fit_projected_ista_nonneg",
    "load_faceted_concepts_safetensors",
    "match_entity_aliases",
    "save_faceted_concepts_safetensors",
]
