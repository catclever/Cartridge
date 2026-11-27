"""
Legacy PyTorch Entrypoint Compatibility Wrapper (`pipeline/evaluate_pt.py`).

[BUG FIX & DUAL-BACKEND CONSOLIDATION]
1. Specific problem fixed: Legacy `pipeline/evaluate_pt.py` duplicated model loading in PyTorch
   (`float16`), relied on unportable `.pt` files (`style_vector.pt` / `keyword_patch.pt`), ran only
   a single prompt without quantitative metrics, and lacked Cartridge v2.0 SAE Soft Clamping and
   Logic Soft Prompt support.
2. Method / logic used: Thin compatibility wrapper delegating directly to `pipeline.evaluate` while
   defaulting `--backend torch` whenever `--backend` is not explicitly provided on `sys.argv` / `argv`.
3. Caveats: Supports both modern `--cartridges <dir1> [<dir2> ...]` and legacy `--cartridge_dir`,
   `--prompt`, and `--coeff` CLI flags through `pipeline.evaluate`.
"""

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

if not __package__:
    _REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from pipeline.backends import resolve_model_path
from pipeline.evaluate import (
    DEFAULT_MODERN_TRANSFER_PROMPTS,
    build_arg_parser as _build_evaluate_arg_parser,
    compute_4gram_repetition_rate,
    compute_topic_leakage_rate,
    format_markdown_report,
    main as _evaluate_main,
    resolve_entity_lexicon,
    run_evaluation,
    run_pairwise_blind_judge,
)

DEFAULT_BACKEND = "torch"


def inject_default_torch_backend(argv: Optional[Sequence[str]] = None) -> List[str]:
    """Prepend `--backend torch` unless `--backend` is already specified in `argv`."""
    raw_args = list(sys.argv[1:] if argv is None else argv)
    has_backend = any(arg == "--backend" or arg.startswith("--backend=") for arg in raw_args)
    if not has_backend:
        return ["--backend", DEFAULT_BACKEND] + raw_args
    return raw_args


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser with `--backend` defaulting to `'torch'`."""
    return _build_evaluate_arg_parser(default_backend=DEFAULT_BACKEND)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Run unified Three-Dimensional Benchmark defaulting to PyTorch (`'torch'`) backend."""
    effective_argv = inject_default_torch_backend(argv)
    return _evaluate_main(argv=effective_argv, default_backend=DEFAULT_BACKEND)


__all__ = [
    "DEFAULT_BACKEND",
    "DEFAULT_MODERN_TRANSFER_PROMPTS",
    "build_arg_parser",
    "compute_4gram_repetition_rate",
    "compute_topic_leakage_rate",
    "format_markdown_report",
    "inject_default_torch_backend",
    "main",
    "resolve_entity_lexicon",
    "resolve_model_path",
    "run_evaluation",
    "run_pairwise_blind_judge",
]


if __name__ == "__main__":
    main()
