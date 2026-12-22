"""
Slot 3 (`Attitude`: Route 1 Whole-Book Dual-Pole Scene-Reply Data Layer) Schema & Pack I/O
(`pipeline/miners/attitude/schema.py`).

NOTE: Uses ONLY Python standard library imports so it can be imported anywhere
(including `pipeline/runtime/bundle_io.py`) with zero circular dependencies.

Design & Alignment:
  1. 1:1 `SceneReplyPair` alignment with upstream `invoker ValueTree` (`#029`–`#036`):
     - `to_invoker_dict()` emits exact `{pair_id, scene, persona_reply, source_type}`.
     - 100% backward-compatible with legacy Cartridge kwargs & properties
       (`scene_id`, `scene_text`, `character_reply`, `contrast_reply`).
  2. Dual-pole `AttitudeSceneReplyPack` (`positive`, `negative`, `neutral_anchor`)
     supporting lossless disk persistence (`scene_reply_pairs.jsonl` +
     `attitude_pack_manifest.json`) and direct export to upstream `invoker` ValueTree
     inputs (`positive_and_neutral.jsonl`, `negative_foils.jsonl`, `d_off_objective.jsonl`,
     and optional `blind_base_replies.json`).
"""

from dataclasses import dataclass, field
import json
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ATTITUDE_PACK_FORMAT_ID: str = "attitude_scene_reply_pack_v2_6"

LEGAL_SOURCE_TYPES: Tuple[str, ...] = (
    "route1_book_reverse",
    "route2_worldview_human",
    "route2_worldview_untriggered",
    "route3_runtime_correction",
)

LEGAL_POLARITIES: Tuple[str, ...] = (
    "positive",
    "negative",
    "neutral_anchor",
)

LEGAL_EVIDENCE_FORMS: Tuple[str, ...] = (
    "narrator_commentary",
    "dialogue",
    "inner_thought",
    "decisive_action",
    "neutral_daily",
    "other",
)

LEGAL_SPECTRUM_DOMAINS: Tuple[str, ...] = (
    "existence_time",
    "life_worth",
    "order_contract",
    "wealth_utility",
    "epistemology",
    "interpersonal_boundary",
    "neutral_daily",
)


def _resolve_alias_value(
    canonical_name: str,
    canonical_val: Optional[str],
    legacy_name: str,
    legacy_val: Optional[str],
    *,
    required: bool,
) -> Optional[str]:
    c_str = str(canonical_val).strip() if canonical_val is not None else None
    l_str = str(legacy_val).strip() if legacy_val is not None else None
    if c_str is not None and l_str is not None and c_str != l_str:
        raise ValueError(
            f"Conflicting values for '{canonical_name}' ({c_str!r}) and legacy alias "
            f"'{legacy_name}' ({l_str!r})."
        )
    chosen = c_str if c_str is not None else l_str
    if required and not chosen:
        raise ValueError(
            f"SceneReplyPair.{canonical_name} (or legacy '{legacy_name}') must be a non-empty string."
        )
    if chosen is not None and not chosen:
        return None
    return chosen


def _normalize_stage_range(
    raw: Any,
    pair_id: str,
) -> Optional[Tuple[int, Optional[int]]]:
    if raw is None:
        return None
    if not isinstance(raw, (tuple, list)) or len(raw) != 2:
        raise ValueError(
            f"SceneReplyPair('{pair_id}').stage_range must be a 2-tuple (min_stage, max_stage), got {raw!r}."
        )
    raw_min, raw_max = raw[0], raw[1]
    if isinstance(raw_min, bool) or raw_min is None:
        raise ValueError(f"SceneReplyPair('{pair_id}').stage_range[0] must be int >= 0.")
    min_s = int(raw_min)
    if min_s < 0:
        raise ValueError(f"SceneReplyPair('{pair_id}').stage_range[0] must be >= 0, got {min_s}.")
    if raw_max is None:
        max_s: Optional[int] = None
    else:
        if isinstance(raw_max, bool):
            raise ValueError(f"SceneReplyPair('{pair_id}').stage_range[1] must be int or None.")
        max_s = int(raw_max)
        if max_s < min_s:
            raise ValueError(
                f"SceneReplyPair('{pair_id}').stage_range max ({max_s}) must be >= min ({min_s})."
            )
    return (min_s, max_s)


@dataclass(init=False)
class SceneReplyPair:
    """
    Canonical Slot 3 `Attitude` situational scene-reply pair aligned 1:1 with upstream
    `invoker ValueTree` (`{pair_id, scene, persona_reply, source_type}`) while preserving
    full backward compatibility with legacy Cartridge kwargs and attribute aliases
    (`scene_id`, `scene_text`, `character_reply`, `contrast_reply`).
    """

    pair_id: str
    scene: str
    persona_reply: str
    source_type: str = "route1_book_reverse"
    polarity: str = "positive"
    evidence_form: str = "dialogue"
    raw_quote: str = ""
    quote_verified: bool = False
    voice_source: str = ""
    base_reply: Optional[str] = None
    stage_index: Optional[int] = None
    stage_range: Optional[Tuple[int, Optional[int]]] = None
    language: str = "zh"
    spectrum_domain: str = ""
    value_axis: str = ""
    stance_polarity: str = ""
    question_bank_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        pair_id: Optional[str] = None,
        scene: Optional[str] = None,
        persona_reply: Optional[str] = None,
        source_type: str = "route1_book_reverse",
        polarity: str = "positive",
        evidence_form: str = "dialogue",
        raw_quote: str = "",
        quote_verified: bool = False,
        voice_source: str = "",
        base_reply: Optional[str] = None,
        stage_index: Optional[int] = None,
        stage_range: Optional[Tuple[int, Optional[int]]] = None,
        language: str = "zh",
        spectrum_domain: str = "",
        value_axis: str = "",
        stance_polarity: str = "",
        question_bank_id: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        *,
        scene_id: Optional[str] = None,
        scene_text: Optional[str] = None,
        character_reply: Optional[str] = None,
        contrast_reply: Optional[str] = None,
    ) -> None:
        resolved_pair_id = _resolve_alias_value(
            "pair_id", pair_id, "scene_id", scene_id, required=True
        )
        resolved_scene = _resolve_alias_value(
            "scene", scene, "scene_text", scene_text, required=True
        )
        resolved_reply = _resolve_alias_value(
            "persona_reply", persona_reply, "character_reply", character_reply, required=True
        )
        resolved_base = _resolve_alias_value(
            "base_reply", base_reply, "contrast_reply", contrast_reply, required=False
        )

        self.pair_id = str(resolved_pair_id)
        self.scene = str(resolved_scene)
        self.persona_reply = str(resolved_reply)
        self.source_type = str(source_type or "route1_book_reverse").strip()
        self.polarity = str(polarity or "positive").strip()
        self.evidence_form = str(evidence_form or "dialogue").strip()
        self.raw_quote = str(raw_quote or "").strip()
        self.quote_verified = bool(quote_verified)
        self.voice_source = str(voice_source or "").strip()
        self.base_reply = resolved_base
        self.stage_index = stage_index
        self.stage_range = stage_range
        self.language = str(language or "zh").strip().lower() or "zh"
        self.spectrum_domain = str(spectrum_domain or "").strip()
        self.value_axis = str(value_axis or "").strip()
        self.stance_polarity = str(stance_polarity or "").strip()
        self.question_bank_id = str(question_bank_id or "").strip()
        self.metadata = dict(metadata or {})
        self._validate()

    def _validate(self) -> None:
        if self.source_type not in LEGAL_SOURCE_TYPES:
            raise ValueError(
                f"SceneReplyPair('{self.pair_id}').source_type='{self.source_type}' "
                f"must be one of {LEGAL_SOURCE_TYPES}."
            )
        if self.polarity not in LEGAL_POLARITIES:
            raise ValueError(
                f"SceneReplyPair('{self.pair_id}').polarity='{self.polarity}' "
                f"must be one of {LEGAL_POLARITIES}."
            )
        if self.evidence_form not in LEGAL_EVIDENCE_FORMS:
            raise ValueError(
                f"SceneReplyPair('{self.pair_id}').evidence_form='{self.evidence_form}' "
                f"must be one of {LEGAL_EVIDENCE_FORMS}."
            )
        if self.stage_index is not None:
            if isinstance(self.stage_index, bool):
                raise ValueError(f"SceneReplyPair('{self.pair_id}').stage_index must be int or None.")
            self.stage_index = int(self.stage_index)
            if self.stage_index < 0:
                raise ValueError(
                    f"SceneReplyPair('{self.pair_id}').stage_index must be >= 0, got {self.stage_index}."
                )
        self.stage_range = _normalize_stage_range(self.stage_range, self.pair_id)

    # --- Backward-compatible legacy property aliases ---
    @property
    def scene_id(self) -> str:
        return self.pair_id

    @scene_id.setter
    def scene_id(self, value: str) -> None:
        val = str(value or "").strip()
        if not val:
            raise ValueError("SceneReplyPair.scene_id must be non-empty.")
        self.pair_id = val

    @property
    def scene_text(self) -> str:
        return self.scene

    @scene_text.setter
    def scene_text(self, value: str) -> None:
        val = str(value or "").strip()
        if not val:
            raise ValueError("SceneReplyPair.scene_text must be non-empty.")
        self.scene = val

    @property
    def character_reply(self) -> str:
        return self.persona_reply

    @character_reply.setter
    def character_reply(self, value: str) -> None:
        val = str(value or "").strip()
        if not val:
            raise ValueError("SceneReplyPair.character_reply must be non-empty.")
        self.persona_reply = val

    @property
    def contrast_reply(self) -> Optional[str]:
        return self.base_reply

    @contrast_reply.setter
    def contrast_reply(self, value: Optional[str]) -> None:
        if value is None:
            self.base_reply = None
        else:
            s = str(value).strip()
            self.base_reply = s if s else None

    def to_invoker_dict(self) -> Dict[str, str]:
        """Return exact 4-field dict required by upstream `invoker ValueTree`."""
        return {
            "pair_id": self.pair_id,
            "scene": self.scene,
            "persona_reply": self.persona_reply,
            "source_type": self.source_type,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "scene": self.scene,
            "persona_reply": self.persona_reply,
            "source_type": self.source_type,
            "polarity": self.polarity,
            "evidence_form": self.evidence_form,
            "raw_quote": self.raw_quote,
            "quote_verified": bool(self.quote_verified),
            "voice_source": self.voice_source,
            "base_reply": self.base_reply,
            "stage_index": int(self.stage_index) if self.stage_index is not None else None,
            "stage_range": (
                [int(self.stage_range[0]), int(self.stage_range[1]) if self.stage_range[1] is not None else None]
                if self.stage_range is not None
                else None
            ),
            "language": self.language,
            "spectrum_domain": self.spectrum_domain,
            "value_axis": self.value_axis,
            "stance_polarity": self.stance_polarity,
            "question_bank_id": self.question_bank_id,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SceneReplyPair":
        if not isinstance(payload, Mapping):
            raise TypeError(
                f"Expected mapping for SceneReplyPair.from_dict, got {type(payload).__name__}."
            )
        return cls(
            pair_id=payload.get("pair_id"),
            scene=payload.get("scene"),
            persona_reply=payload.get("persona_reply"),
            source_type=payload.get("source_type", "route1_book_reverse"),
            polarity=payload.get("polarity", "positive"),
            evidence_form=payload.get("evidence_form", "dialogue"),
            raw_quote=payload.get("raw_quote", ""),
            quote_verified=bool(payload.get("quote_verified", False)),
            voice_source=payload.get("voice_source", ""),
            base_reply=payload.get("base_reply"),
            stage_index=payload.get("stage_index"),
            stage_range=payload.get("stage_range"),
            language=payload.get("language", "zh"),
            spectrum_domain=payload.get("spectrum_domain", ""),
            value_axis=payload.get("value_axis", ""),
            stance_polarity=payload.get("stance_polarity", ""),
            question_bank_id=payload.get("question_bank_id", ""),
            metadata=payload.get("metadata") or {},
            scene_id=payload.get("scene_id"),
            scene_text=payload.get("scene_text"),
            character_reply=payload.get("character_reply"),
            contrast_reply=payload.get("contrast_reply"),
        )


@dataclass
class AttitudeSceneReplyPack:
    """
    Slot 3 (`Attitude`) Route 1 Dual-Pole Scene-Reply Pack (`compiled: false` data layer
    ready for upstream `invoker ValueTree` / `#028` runtime compiler).
    """

    pack_id: str
    book_title: str = ""
    language: str = "zh"
    pairs: List[SceneReplyPair] = field(default_factory=list)
    d_off_bank_ref: str = "builtin:d_off_objective_bank_v1"
    format_id: str = ATTITUDE_PACK_FORMAT_ID
    compiled: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.pack_id = str(self.pack_id or "").strip()
        if not self.pack_id:
            raise ValueError("AttitudeSceneReplyPack.pack_id must be a non-empty string.")
        self.book_title = str(self.book_title or "").strip()
        self.language = str(self.language or "zh").strip().lower() or "zh"
        self.d_off_bank_ref = str(self.d_off_bank_ref or "builtin:d_off_objective_bank_v1").strip()
        self.format_id = str(self.format_id or ATTITUDE_PACK_FORMAT_ID).strip()
        if self.format_id != ATTITUDE_PACK_FORMAT_ID:
            raise ValueError(
                f"Unsupported AttitudeSceneReplyPack format_id '{self.format_id}'. "
                f"Expected '{ATTITUDE_PACK_FORMAT_ID}'."
            )
        self.compiled = bool(self.compiled)

        normalized_pairs: List[SceneReplyPair] = []
        for item in self.pairs or ():
            if isinstance(item, SceneReplyPair):
                normalized_pairs.append(item)
            elif isinstance(item, Mapping):
                normalized_pairs.append(SceneReplyPair.from_dict(item))
            else:
                raise TypeError(
                    f"AttitudeSceneReplyPack.pairs items must be SceneReplyPair, got {type(item).__name__}."
                )
        self.pairs = normalized_pairs
        self.metadata = dict(self.metadata or {})

    def polarity_counts(self) -> Dict[str, int]:
        return {
            pol: sum(1 for p in self.pairs if p.polarity == pol)
            for pol in LEGAL_POLARITIES
        }

    def evidence_form_counts(self) -> Dict[str, int]:
        return {
            ef: sum(1 for p in self.pairs if p.evidence_form == ef)
            for ef in LEGAL_EVIDENCE_FORMS
        }

    def source_type_counts(self) -> Dict[str, int]:
        return {
            st: sum(1 for p in self.pairs if p.source_type == st)
            for st in LEGAL_SOURCE_TYPES
        }

    def positive_and_neutral_pairs(self) -> List[SceneReplyPair]:
        """Return `positive` and `neutral_anchor` pairs, strictly excluding `negative` foils."""
        return [p for p in self.pairs if p.polarity != "negative"]

    def negative_foil_pairs(self) -> List[SceneReplyPair]:
        """Return strictly `polarity == 'negative'` foil pairs (for `-V_suppress`)."""
        return [p for p in self.pairs if p.polarity == "negative"]

    def export_blind_base_replies_dict(self) -> Dict[str, str]:
        """Return `{pair_id: base_reply}` for all pairs with a populated `base_reply`."""
        return {
            p.pair_id: p.base_reply
            for p in self.pairs
            if p.base_reply
        }

    def to_manifest_dict(
        self,
        *,
        pairs_file: str = "scene_reply_pairs.jsonl",
        linter_report: Optional[Any] = None,
    ) -> Dict[str, Any]:
        linter_summary: Optional[Dict[str, Any]] = None
        if linter_report is not None:
            if hasattr(linter_report, "summary") and callable(linter_report.summary):
                linter_summary = linter_report.summary()
            elif isinstance(linter_report, Mapping):
                linter_summary = dict(linter_report)
        return {
            "format": self.format_id,
            "pack_id": self.pack_id,
            "book_title": self.book_title,
            "language": self.language,
            "num_pairs": len(self.pairs),
            "polarity_counts": self.polarity_counts(),
            "evidence_form_counts": self.evidence_form_counts(),
            "source_type_counts": self.source_type_counts(),
            "d_off_bank_ref": self.d_off_bank_ref,
            "compiled": bool(self.compiled),
            "pairs_file": pairs_file,
            "linter_summary": linter_summary,
            "metadata": dict(self.metadata),
        }

    def export_invoker_value_tree_inputs(
        self,
        out_dir: str,
        d_off_prompts: Optional[Sequence[Any]] = None,
        *,
        include_blind_base_replies: bool = False,
    ) -> Dict[str, str]:
        """
        Export upstream `invoker ValueTree` ready JSONL artifacts under `out_dir`:
          - `positive_and_neutral.jsonl`: `positive` + `neutral_anchor` pairs (strictly no `negative`!)
          - `negative_foils.jsonl`: strictly `negative` foil pairs
          - `d_off_objective.jsonl`: pure-objective `D_off` bank prompts
          - `blind_base_replies.json` (optional, written only when `include_blind_base_replies=True`
            and at least one pair has a populated `base_reply`)
        Returns a mapping of artifact names to written file paths.
        """
        os.makedirs(out_dir, exist_ok=True)

        pos_neu_path = os.path.join(out_dir, "positive_and_neutral.jsonl")
        with open(pos_neu_path, "w", encoding="utf-8") as f:
            for pair in self.positive_and_neutral_pairs():
                f.write(json.dumps(pair.to_invoker_dict(), ensure_ascii=False) + "\n")

        neg_path = os.path.join(out_dir, "negative_foils.jsonl")
        with open(neg_path, "w", encoding="utf-8") as f:
            for pair in self.negative_foil_pairs():
                f.write(json.dumps(pair.to_invoker_dict(), ensure_ascii=False) + "\n")

        if d_off_prompts is None:
            from pipeline.miners.attitude.d_off_bank import get_d_off_objective_prompts

            eff_lang = self.language if self.language in ("zh", "en") else "zh"
            resolved_d_off: List[Dict[str, Any]] = get_d_off_objective_prompts(language=eff_lang)
        else:
            resolved_d_off = []
            for idx, item in enumerate(d_off_prompts, start=1):
                if isinstance(item, Mapping):
                    rec = dict(item)
                    if "prompt" not in rec and "text" in rec:
                        rec["prompt"] = str(rec["text"])
                    rec.setdefault("id", f"d_off_{idx:03d}")
                    rec.setdefault("category", "factual_tool_qa")
                    rec.setdefault("language", self.language)
                    resolved_d_off.append(rec)
                else:
                    s = str(item or "").strip()
                    if s:
                        resolved_d_off.append(
                            {
                                "id": f"d_off_{idx:03d}",
                                "category": "factual_tool_qa",
                                "prompt": s,
                                "language": self.language,
                            }
                        )

        d_off_path = os.path.join(out_dir, "d_off_objective.jsonl")
        with open(d_off_path, "w", encoding="utf-8") as f:
            for entry in resolved_d_off:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        result: Dict[str, str] = {
            "positive_and_neutral": pos_neu_path,
            "negative_foils": neg_path,
            "d_off_objective": d_off_path,
        }
        if include_blind_base_replies:
            blind_replies = self.export_blind_base_replies_dict()
            if blind_replies:
                blind_path = os.path.join(out_dir, "blind_base_replies.json")
                with open(blind_path, "w", encoding="utf-8") as f:
                    json.dump(blind_replies, f, ensure_ascii=False, indent=2)
                result["blind_base_replies"] = blind_path

        return result


def save_attitude_pack(
    pack: AttitudeSceneReplyPack,
    out_dir: str,
    *,
    linter_report: Optional[Any] = None,
) -> Tuple[str, str]:
    """
    Save `pack` to `scene_reply_pairs.jsonl` (one UTF-8 JSON object per line) and
    `attitude_pack_manifest.json` under `out_dir`. Returns `(jsonl_path, manifest_path)`.
    """
    if not isinstance(pack, AttitudeSceneReplyPack):
        raise TypeError(f"Expected AttitudeSceneReplyPack, got {type(pack).__name__}.")

    target = str(out_dir)
    if target.lower().endswith(".jsonl"):
        jsonl_path = target
        resolved_dir = os.path.dirname(os.path.abspath(jsonl_path)) or "."
        manifest_path = os.path.join(resolved_dir, "attitude_pack_manifest.json")
    else:
        resolved_dir = target
        jsonl_path = os.path.join(resolved_dir, "scene_reply_pairs.jsonl")
        manifest_path = os.path.join(resolved_dir, "attitude_pack_manifest.json")

    os.makedirs(resolved_dir, exist_ok=True)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for pair in pack.pairs:
            f.write(json.dumps(pair.to_dict(), ensure_ascii=False) + "\n")

    manifest = pack.to_manifest_dict(
        pairs_file=os.path.basename(jsonl_path),
        linter_report=linter_report,
    )
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return jsonl_path, manifest_path


def load_attitude_pack(path_or_dir: str) -> AttitudeSceneReplyPack:
    """
    Load and validate an `AttitudeSceneReplyPack` from a directory, an
    `attitude_pack_manifest.json` path, or a `.jsonl` file path.
    """
    raw_path = str(path_or_dir)
    manifest: Dict[str, Any] = {}
    jsonl_path: str

    if os.path.isdir(raw_path):
        manifest_path = os.path.join(raw_path, "attitude_pack_manifest.json")
        if os.path.isfile(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            p_file = str(manifest.get("pairs_file") or "scene_reply_pairs.jsonl")
            jsonl_path = p_file if os.path.isabs(p_file) else os.path.join(raw_path, p_file)
        else:
            jsonl_path = os.path.join(raw_path, "scene_reply_pairs.jsonl")
    elif os.path.isfile(raw_path):
        if raw_path.lower().endswith(".json"):
            with open(raw_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            base_dir = os.path.dirname(os.path.abspath(raw_path))
            p_file = str(manifest.get("pairs_file") or "scene_reply_pairs.jsonl")
            jsonl_path = p_file if os.path.isabs(p_file) else os.path.join(base_dir, p_file)
        else:
            jsonl_path = raw_path
            base_dir = os.path.dirname(os.path.abspath(jsonl_path))
            sibling_manifest = os.path.join(base_dir, "attitude_pack_manifest.json")
            if os.path.isfile(sibling_manifest):
                with open(sibling_manifest, "r", encoding="utf-8") as f:
                    cand = json.load(f)
                cand_file = str(cand.get("pairs_file") or "scene_reply_pairs.jsonl")
                if os.path.basename(cand_file) == os.path.basename(jsonl_path):
                    manifest = cand
    else:
        raise FileNotFoundError(f"Attitude pack path not found: {raw_path}")

    if manifest:
        fmt = str(manifest.get("format") or "").strip()
        if fmt and fmt != ATTITUDE_PACK_FORMAT_ID:
            raise ValueError(
                f"Unsupported attitude pack manifest format '{fmt}' in '{raw_path}'. "
                f"Expected '{ATTITUDE_PACK_FORMAT_ID}'."
            )

    if not os.path.isfile(jsonl_path):
        raise FileNotFoundError(f"Attitude scene_reply_pairs JSONL file not found: {jsonl_path}")

    pairs: List[SceneReplyPair] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON in '{jsonl_path}' at line {line_no}: {exc}"
                ) from exc
            pairs.append(SceneReplyPair.from_dict(rec))

    stem = os.path.splitext(os.path.basename(jsonl_path))[0]
    default_id = os.path.basename(os.path.abspath(raw_path)) if os.path.isdir(raw_path) else stem
    pack_id = str(manifest.get("pack_id") or default_id or "attitude_pack")
    book_title = str(manifest.get("book_title") or "")
    language = str(manifest.get("language") or (pairs[0].language if pairs else "zh"))

    return AttitudeSceneReplyPack(
        pack_id=pack_id,
        book_title=book_title,
        language=language,
        pairs=pairs,
        d_off_bank_ref=str(manifest.get("d_off_bank_ref") or "builtin:d_off_objective_bank_v1"),
        format_id=str(manifest.get("format") or ATTITUDE_PACK_FORMAT_ID),
        compiled=bool(manifest.get("compiled", False)),
        metadata=dict(manifest.get("metadata") or {}),
    )


__all__ = [
    "ATTITUDE_PACK_FORMAT_ID",
    "LEGAL_EVIDENCE_FORMS",
    "LEGAL_POLARITIES",
    "LEGAL_SOURCE_TYPES",
    "LEGAL_SPECTRUM_DOMAINS",
    "AttitudeSceneReplyPack",
    "SceneReplyPair",
    "load_attitude_pack",
    "save_attitude_pack",
]
