"""
Legacy PyTorch Entrypoint Wrapper (`pipeline/assembler_pt.py`).

[BUG FIX & DUAL-BACKEND CONSOLIDATION]
1. Specific problem fixed: Legacy `assembler_pt.py` duplicated `assembler.py` with an off-by-one
   `outputs.hidden_states[layer_idx]` indexing bug, lacked Cartridge v2 SAE slicing, and wrote
   non-portable `.pt` pickle files.
2. Method / logic used: Thin wrapper delegating directly to `pipeline.assembler` while defaulting
   `--backend torch` whenever `--backend` is not explicitly provided on `sys.argv` / `argv`.
3. Caveats: All Cartridge v2 and RepE artifacts are now emitted as cross-platform `.safetensors`
   bundles loadable by both `TorchBackend` and `MLXBackend`.
"""

import os
import sys
from typing import List, Optional, Sequence

if not __package__:
    _REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from pipeline.assembler import (
    assemble_cartridge,
    build_arg_parser,
    compute_concept_vectors,
    compute_style_sae_slice,
    compute_style_vector,
    main as _assembler_main,
    parse_layers,
)


def inject_default_torch_backend(argv: Optional[Sequence[str]] = None) -> List[str]:
    """Prepend `--backend torch` unless `--backend` is already specified in `argv`."""
    raw_args = list(sys.argv[1:] if argv is None else argv)
    has_backend = any(arg == "--backend" or arg.startswith("--backend=") for arg in raw_args)
    if not has_backend:
        return ["--backend", "torch"] + raw_args
    return raw_args


def main(argv: Optional[Sequence[str]] = None):
    effective_argv = inject_default_torch_backend(argv)
    return _assembler_main(effective_argv)


__all__ = [
    "assemble_cartridge",
    "build_arg_parser",
    "compute_concept_vectors",
    "compute_style_sae_slice",
    "compute_style_vector",
    "inject_default_torch_backend",
    "main",
    "parse_layers",
]


if __name__ == "__main__":
    main()
