"""
Backward-compatible facade for `pipeline.bridge_verifier`.

Canonical Slot 5 / v2.2 Conditional Synaptic Bridge verifier lives at
`pipeline.miners.bridges.bridge_verifier`.
"""

from pipeline.miners.bridges.bridge_verifier import (
    _CJK_SPAN_RE,
    _LATIN_WORD_RE,
    VALID_CELL_KEYS,
    _align_prompt_continuation_ids,
    _clean_probe_keywords,
    _encode_text_ids,
    _extract_discriminative_terms,
    _lookup_report_for_bridge,
    _normalize_continuation_item,
    compute_bridge_seq_gate_np,
    compute_continuation_logprob_and_ppl,
    evaluate_bridge_truth_table_from_acts,
    filter_and_certify_bridges,
    scan_entity_leakage,
    verify_bridge_blind_generation,
    verify_bridge_counterfactual_logprob,
    verify_bridge_truth_table_prefill,
)

__all__ = [
    "VALID_CELL_KEYS",
    "compute_bridge_seq_gate_np",
    "compute_continuation_logprob_and_ppl",
    "evaluate_bridge_truth_table_from_acts",
    "filter_and_certify_bridges",
    "scan_entity_leakage",
    "verify_bridge_blind_generation",
    "verify_bridge_counterfactual_logprob",
    "verify_bridge_truth_table_prefill",
]
