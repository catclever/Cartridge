"""
Thin CLI wrapper & re-export facade for Slot 4 Concepts v2 Atlas Compiler
(`pipeline/concept_atlas_assembler.py`).

Canonical implementation lives in `pipeline.miners.capsules.atlas_assembler`.
"""

from pipeline.miners.capsules.atlas_assembler import (
    CONCEPT_ATLAS_V2_FORMAT_ID,
    build_arg_parser,
    compile_concept_atlas_v2,
    main,
)

__all__ = [
    "CONCEPT_ATLAS_V2_FORMAT_ID",
    "build_arg_parser",
    "compile_concept_atlas_v2",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
