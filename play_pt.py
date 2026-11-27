"""
Legacy PyTorch Entrypoint Compatibility Wrapper (`play_pt.py`).

Re-exports the unified `CartridgePlayer`, `Colors`, `find_model_from_cache`,
`resolve_model_path`, and `parse_layers` from `play`, while defaulting
`--backend` to `'torch'` in `build_arg_parser()` and `main()`.
"""

import argparse
from typing import Optional, Sequence

from play import (
    CHAT_TEMPLATES,
    CartridgePlayer,
    Colors,
    MLXCartridgePlayer,
    build_arg_parser as _build_play_arg_parser,
    find_model_from_cache,
    infer_model_path_from_cartridge,
    main as _play_main,
    parse_layers,
    resolve_model_path,
)

DEFAULT_BACKEND = "torch"


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser with `--backend` defaulting to `'torch'`."""
    return _build_play_arg_parser(default_backend=DEFAULT_BACKEND)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Run unified `CartridgePlayer` CLI defaulting to the PyTorch (`'torch'`) backend."""
    _play_main(argv=argv, default_backend=DEFAULT_BACKEND)


__all__ = [
    "CHAT_TEMPLATES",
    "CartridgePlayer",
    "Colors",
    "DEFAULT_BACKEND",
    "MLXCartridgePlayer",
    "build_arg_parser",
    "find_model_from_cache",
    "infer_model_path_from_cartridge",
    "main",
    "parse_layers",
    "resolve_model_path",
]


if __name__ == "__main__":
    main()
