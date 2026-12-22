"""
Backward-compatible facade for `pipeline.soul_assembler`.

Canonical Mother-Furnace Soul Assembler lives at `pipeline.miners.soul_assembler`
and Slot 3 `BaseAttitudeAssembler` lives at `pipeline.miners.attitude`.
"""

from pipeline.miners.attitude import BaseAttitudeAssembler
from pipeline.miners.soul_assembler import (
    _B_CONTENT_GUARDED_ROLES,
    _rank_select_candidates,
    _resolve_partition_thresholds,
    _select_partition_range,
    assemble_v2_1_soul_cartridge,
    find_entity_contaminated_features,
    mine_bidirectional_slot_slice,
    mine_pp_msae_style_slice,
)

__all__ = [
    "BaseAttitudeAssembler",
    "assemble_v2_1_soul_cartridge",
    "find_entity_contaminated_features",
    "mine_bidirectional_slot_slice",
    "mine_pp_msae_style_slice",
]
