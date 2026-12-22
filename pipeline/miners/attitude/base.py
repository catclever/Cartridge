"""
Slot 3 (`Attitude`: Dynamic Worldview & Zero-SAE ValueForest Causal Synapses) Base Seam & Re-exports
(`pipeline/miners/attitude/base.py`).

Houses `BaseAttitudeAssembler` (extracted from `pipeline/miners/soul_assembler.py`)
alongside `AttitudeDataSlotSpec` (updated for Cartridge v2.6 active zero-SAE ValueForest
compilation while remaining 100% backward-compatible with `#023`/`#030` defaults) and
canonical re-exports of `SceneReplyPair` / `AttitudeSceneReplyPack`.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from pipeline.libs.sae_loader import PretrainedSAE
from pipeline.miners.attitude.schema import (
    ATTITUDE_PACK_FORMAT_ID,
    LEGAL_EVIDENCE_FORMS,
    LEGAL_POLARITIES,
    LEGAL_SOURCE_TYPES,
    AttitudeSceneReplyPack,
    SceneReplyPair,
)

LEGAL_ATTITUDE_SLOT_STATUSES: Tuple[str, ...] = ("reserved", "active")


@dataclass
class AttitudeDataSlotSpec:
    """
    Manifest/miner descriptor for Slot 3 (`Attitude`) under the 4-Slot Architecture.

    Aligned with `kb/two_engine_chassis_and_four_slot_charter.md` (`Style`, `Cognition`,
    `Attitude`, `Concepts`):
      - Default `status` remains `"reserved"` for backward compatibility with uncompiled
        packs (`compiled: false`), while `"active"` designates compiled Cartridge v2.6
        zero-SAE ValueForest banks (`carrier_mode="residual_low_rank"`).
      - Use `AttitudeDataSlotSpec.active_v2_6(...)` to construct an active v2.6 slot spec.
    """

    slot_index: int = 3
    slot_name: str = "attitude"
    status: str = "reserved"
    schema_version: str = "2.6"
    carrier_mode: str = "residual_low_rank"
    question_bank_ref: str = ""
    planned_modules: Tuple[str, ...] = (
        "pipeline.miners.attitude.book_miner",
        "pipeline.miners.attitude.worldview_bank",
        "pipeline.miners.attitude.value_forest_compiler",
    )
    notes: str = (
        "Slot 3 Attitude data layer (#030 Route 1 whole-book reverse extraction, "
        "#034 BookSoulLedger) & Cartridge v2.6 zero-SAE ValueForest compiler (#033)."
    )

    def __post_init__(self) -> None:
        self.status = str(self.status or "reserved").strip().lower()
        if self.status not in LEGAL_ATTITUDE_SLOT_STATUSES:
            raise ValueError(
                f"AttitudeDataSlotSpec.status='{self.status}' must be one of {LEGAL_ATTITUDE_SLOT_STATUSES}."
            )
        self.schema_version = str(self.schema_version or "2.6").strip()
        self.carrier_mode = str(self.carrier_mode or "residual_low_rank").strip().lower()

    @classmethod
    def active_v2_6(
        cls,
        *,
        question_bank_ref: str = "",
        notes: Optional[str] = None,
    ) -> "AttitudeDataSlotSpec":
        """Construct an active Cartridge v2.6 zero-SAE ValueForest Slot 3 descriptor."""
        return cls(
            status="active",
            schema_version="2.6",
            carrier_mode="residual_low_rank",
            question_bank_ref=question_bank_ref,
            notes=notes
            or "Cartridge v2.6 active Slot 3 zero-SAE ValueForest + LeadAntiCapitulationSpec (#049/#050 v2).",
        )


class BaseAttitudeAssembler(ABC):
    """
    Plugin seam for Cartridge v2.3+ / v2.6 Slot 3 (`Attitude`: conditional causal synapses).

    Subclasses implement `extract_recipes` and `compile_attitude_slot` to supply conditional
    value/stance recipes and compiled runtime payloads for `forge.py` and `soul_assembler.py`.
    `sae_by_layer` is optional (`None`) for Cartridge v2.6 zero-SAE residual compilers.
    """

    slot_name: str = "attitude"

    @abstractmethod
    def extract_recipes(
        self,
        book_text: str,
        llm_client: Any,
        **kwargs: Any,
    ) -> List[Any]:
        """Extract conditional value/attitude recipes from `book_text`."""

    @abstractmethod
    def compile_attitude_slot(
        self,
        recipes: Sequence[Any],
        backend: Any,
        model: Any,
        tokenizer: Any,
        sae_by_layer: Optional[Mapping[int, PretrainedSAE]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Compile extracted attitude recipes into runtime slot assets and manifest metadata."""


__all__ = [
    "ATTITUDE_PACK_FORMAT_ID",
    "LEGAL_ATTITUDE_SLOT_STATUSES",
    "LEGAL_EVIDENCE_FORMS",
    "LEGAL_POLARITIES",
    "LEGAL_SOURCE_TYPES",
    "AttitudeDataSlotSpec",
    "AttitudeSceneReplyPack",
    "BaseAttitudeAssembler",
    "SceneReplyPair",
]
