"""
Backward-compatible facade for `pipeline.style_miner`.

Canonical Slot 1 Style miner lives at `pipeline.miners.style_miner`.
"""

from pipeline.miners.style_miner import (
    _STYLE_NEGATIVE_SYSTEM_EN,
    _STYLE_NEGATIVE_SYSTEM_ZH,
    _STYLE_NEGATIVE_USER_EN,
    _STYLE_NEGATIVE_USER_ZH,
    _STYLE_SELECTION_SYSTEM_EN,
    _STYLE_SELECTION_SYSTEM_ZH,
    _STYLE_SELECTION_USER_EN,
    _STYLE_SELECTION_USER_ZH,
    StyleMiner,
    _call_chat_maybe_async,
    _chunk_book_text,
    _dedup_terms,
    _extract_pair_texts,
    _mine_style_pairs_async,
    _parse_json_dict,
    _resolve_book_path,
    _run_coro_sync,
    _strip_json_fences,
    _trim_seq_prefix,
    build_arg_parser,
    main,
    mine_style_pairs_from_book,
    mine_style_slices_from_pairs,
    resolve_book_language,
)

__all__ = [
    "StyleMiner",
    "build_arg_parser",
    "main",
    "mine_style_pairs_from_book",
    "mine_style_slices_from_pairs",
    "resolve_book_language",
]

if __name__ == "__main__":
    main()
