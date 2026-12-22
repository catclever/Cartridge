"""
Backward-compatible facade for `pipeline.cognition_miner`.

Canonical Slot 2 Cognition miner lives at `pipeline.miners.cognition_miner`.
"""

from pipeline.libs.sae_loader import PretrainedSAE, load_pretrained_sae
from pipeline.miners.cognition_miner import (
    _COGNITION_SYSTEM_EN,
    _COGNITION_SYSTEM_ZH,
    _COGNITION_USER_EN,
    _COGNITION_USER_ZH,
    _call_chat_maybe_async,
    _chunk_book_text,
    _dedup_terms,
    _extract_cognition_pairs_async,
    _parse_cognition_json,
    _parse_sae_map_spec,
    _resolve_book_path,
    _run_coro_sync,
    _strip_json_fences,
    _trim_seq_prefix,
    build_arg_parser,
    extract_cognition_pairs_from_book,
    filter_cognition_pairs,
    load_cognition_pairs_json,
    main,
    mine_cognition_slices_from_pairs,
    resolve_cognition_language,
    save_cognition_pairs_json,
)

__all__ = [
    "PretrainedSAE",
    "build_arg_parser",
    "extract_cognition_pairs_from_book",
    "filter_cognition_pairs",
    "load_cognition_pairs_json",
    "load_pretrained_sae",
    "main",
    "mine_cognition_slices_from_pairs",
    "resolve_cognition_language",
    "save_cognition_pairs_json",
]

if __name__ == "__main__":
    main()
