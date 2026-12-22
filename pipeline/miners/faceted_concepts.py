"""
Cartridge v2.3 Slot 4: Compound Concept Prism Facets & Turn-Local Ephemeral Micro-Capsules.

Implements:
  - `match_entity_aliases`: boundary-aware English regex + exact CJK/non-Latin lexical matching
    with `exclude_aliases` pre-stripping (`"George"` never matches `"Georgia"`/`"Georgetown"`).
  - `ConceptEntityCore`, `ConceptFacetItem`, `FacetedConceptConfig`: entity thin identity core,
    `Type-EF` (Entity x SAE Facet) & `Type-EE` (Dual-Entity Relation) facet items, `stage_range`
    timeline locks, strict zero-`softplus_floor` scoring, `apply_b_dec_to_input` branching, and
    strict disjointness enforcement across sibling `Type-EF` facets sharing `(entity_id, src_layer)`.
  - `save_faceted_concepts_safetensors` / `load_faceted_concepts_safetensors`: lossless `.safetensors`
    + companion `_config.json` + embedded safetensors metadata fallback.
  - `fit_projected_ista_nonneg` & `compile_faceted_concept_pack`: offline `Type-EF` non-negative
    projected ISTA compiler using `PretrainedSAE` (zero `sae-lens` dependency).

NOTE: This module MUST NOT import `pipeline.backends` or `pipeline.runtime` at top level so
`pipeline/runtime/bundle_io.py` can import `pipeline.miners.faceted_concepts` cleanly without circular dependencies.
"""

import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file as load_safetensors_numpy
from safetensors.numpy import save_file as save_safetensors_numpy

from pipeline.libs.sae_loader import PretrainedSAE
from pipeline.libs.text_utils import (
    match_entity_aliases,
    normalize_alias_list as _normalize_alias_list,
)

logger = logging.getLogger("cartridge.faceted_concepts")

FACETED_CONCEPTS_FORMAT_ID = "faceted_concept_pack_v1"
VALID_FACET_TYPES: Tuple[str, ...] = ("type_ef", "type_ee")

_ROLE_TOKEN_STRS: Tuple[str, ...] = ("user", "assistant", "system", "model")
_CONTROL_TOKEN_STRS: Tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<start_of_turn>",
    "<end_of_turn>",
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<bos>",
    "<eos>",
    "<pad>",
    "<s>",
    "</s>",
    "<think>",
    "</think>",
)


def _check_finite(arr: np.ndarray, name: str, owner: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values detected in {owner}.{name}.")


@dataclass
class ConceptEntityCore:
    """Thin 15-char identity core + anchor/exclude aliases for a faceted concept entity."""

    entity_id: str
    anchor_aliases: List[str]
    core_capsule: str
    exclude_aliases: List[str] = field(default_factory=list)
    core_token_ids: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.entity_id = str(self.entity_id or "").strip()
        if not self.entity_id:
            raise ValueError("ConceptEntityCore.entity_id must be a non-empty string.")
        self.anchor_aliases = _normalize_alias_list(self.anchor_aliases)
        if not self.anchor_aliases:
            raise ValueError(
                f"ConceptEntityCore('{self.entity_id}').anchor_aliases must be non-empty."
            )
        self.core_capsule = str(self.core_capsule or "").strip()
        if not self.core_capsule:
            raise ValueError(
                f"ConceptEntityCore('{self.entity_id}').core_capsule must be non-empty."
            )
        self.exclude_aliases = _normalize_alias_list(self.exclude_aliases)
        if self.core_token_ids is not None:
            arr = np.ascontiguousarray(self.core_token_ids, dtype=np.int32).reshape(-1)
            if np.any(arr < 0):
                raise ValueError(
                    f"ConceptEntityCore('{self.entity_id}').core_token_ids must be >= 0."
                )
            self.core_token_ids = arr


@dataclass
class ConceptFacetItem:
    """
    Single compound concept facet (`Type-EF`: Entity x SAE Facet, or `Type-EE`: Dual-Entity).

    Strictly enforces zero `softplus_floor` and explicit `apply_b_dec_to_input` branching.
    """

    facet_id: str
    entity_id: str
    facet_type: str
    anchor_aliases: List[str]
    secondary_aliases: List[str] = field(default_factory=list)
    stage_range: Tuple[int, int] = (1, 99)
    capsule_text: str = ""
    capsule_token_ids: Optional[np.ndarray] = None
    enabled: bool = True
    priority: float = 1.0
    src_layer: int = 15

    # Positive Type-EF sensor tensors
    pos_indices: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int32))
    W_enc_pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    b_enc_pos: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    theta_pos: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    ref_levels_p75_pos: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    w_pos: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))

    # Optional negative contrast Type-EF sensor tensors
    neg_indices: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int32))
    W_enc_neg: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    b_enc_neg: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    theta_neg: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    ref_levels_p75_neg: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    w_neg: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))

    # SAE centering & probe gate calibration
    apply_b_dec_to_input: bool = False
    b_dec: Optional[np.ndarray] = None
    bias: float = -0.25
    temperature: float = 0.6
    gate_deadzone: float = 0.25
    skip_prefix_positions: int = 2
    latest_turn_window_tokens: int = 96

    def __post_init__(self) -> None:
        self.facet_id = str(self.facet_id or "").strip()
        if not self.facet_id:
            raise ValueError("ConceptFacetItem.facet_id must be non-empty.")
        self.entity_id = str(self.entity_id or "").strip()
        if not self.entity_id:
            raise ValueError(f"Facet '{self.facet_id}' entity_id must be non-empty.")

        self.facet_type = str(self.facet_type or "").strip().lower()
        if self.facet_type not in VALID_FACET_TYPES:
            raise ValueError(
                f"Facet '{self.facet_id}' has unsupported facet_type='{self.facet_type}'. "
                f"Expected one of {VALID_FACET_TYPES}."
            )

        self.anchor_aliases = _normalize_alias_list(self.anchor_aliases)
        if not self.anchor_aliases:
            raise ValueError(f"Facet '{self.facet_id}' anchor_aliases must be non-empty.")

        self.secondary_aliases = _normalize_alias_list(self.secondary_aliases)
        if self.facet_type == "type_ee" and not self.secondary_aliases:
            raise ValueError(
                f"Type-EE facet '{self.facet_id}' requires non-empty secondary_aliases."
            )
        if self.facet_type == "type_ef" and self.secondary_aliases:
            raise ValueError(
                f"Type-EF facet '{self.facet_id}' must have empty secondary_aliases, "
                f"got {self.secondary_aliases}."
            )

        if not isinstance(self.stage_range, (tuple, list)) or len(self.stage_range) != 2:
            raise ValueError(
                f"Facet '{self.facet_id}' stage_range must be a (min_stage, max_stage) pair."
            )
        min_s, max_s = int(self.stage_range[0]), int(self.stage_range[1])
        if min_s < 1 or max_s < 1 or min_s > max_s:
            raise ValueError(
                f"Facet '{self.facet_id}' stage_range=({min_s}, {max_s}) invalid: "
                "require 1 <= min_stage <= max_stage."
            )
        self.stage_range = (min_s, max_s)

        self.capsule_text = str(self.capsule_text or "").strip()
        if not self.capsule_text:
            raise ValueError(f"Facet '{self.facet_id}' capsule_text must be non-empty.")

        if self.capsule_token_ids is not None:
            ctok = np.ascontiguousarray(self.capsule_token_ids, dtype=np.int32).reshape(-1)
            if np.any(ctok < 0):
                raise ValueError(f"Facet '{self.facet_id}' capsule_token_ids must be >= 0.")
            self.capsule_token_ids = ctok

        self.enabled = bool(self.enabled)
        self.priority = float(self.priority)
        if not (math.isfinite(self.priority) and self.priority >= 0.0):
            raise ValueError(f"Facet '{self.facet_id}' priority must be finite and >= 0.")

        self.src_layer = int(self.src_layer)
        if self.src_layer < 0:
            raise ValueError(f"Facet '{self.facet_id}' src_layer must be >= 0.")

        self.apply_b_dec_to_input = bool(self.apply_b_dec_to_input)
        self.bias = float(self.bias)
        if not math.isfinite(self.bias):
            raise ValueError(f"Facet '{self.facet_id}' bias must be finite.")
        self.temperature = float(self.temperature)
        if not (math.isfinite(self.temperature) and self.temperature > 0.0):
            raise ValueError(f"Facet '{self.facet_id}' temperature must be > 0.")
        self.gate_deadzone = float(self.gate_deadzone)
        if not (0.0 <= self.gate_deadzone < 1.0):
            raise ValueError(
                f"Facet '{self.facet_id}' gate_deadzone must be in [0.0, 1.0), got {self.gate_deadzone}."
            )
        self.skip_prefix_positions = int(self.skip_prefix_positions)
        if self.skip_prefix_positions < 0:
            raise ValueError(f"Facet '{self.facet_id}' skip_prefix_positions must be >= 0.")
        self.latest_turn_window_tokens = int(self.latest_turn_window_tokens)
        if self.latest_turn_window_tokens <= 0:
            raise ValueError(f"Facet '{self.facet_id}' latest_turn_window_tokens must be > 0.")

        self.pos_indices = np.ascontiguousarray(self.pos_indices, dtype=np.int32).reshape(-1)
        self.neg_indices = np.ascontiguousarray(self.neg_indices, dtype=np.int32).reshape(-1)
        if np.any(self.pos_indices < 0) or np.any(self.neg_indices < 0):
            raise ValueError(f"Facet '{self.facet_id}' feature indices must be >= 0.")

        owner = f"ConceptFacetItem('{self.facet_id}')"
        if self.facet_type == "type_ef":
            k_pos = int(self.pos_indices.shape[0])
            if k_pos <= 0:
                raise ValueError(f"{owner} Type-EF facet requires non-empty pos_indices.")
            self.W_enc_pos = np.ascontiguousarray(self.W_enc_pos, dtype=np.float32)
            if self.W_enc_pos.ndim != 2 or self.W_enc_pos.shape[0] != k_pos or self.W_enc_pos.shape[1] <= 0:
                raise ValueError(
                    f"{owner} W_enc_pos shape {self.W_enc_pos.shape} != ({k_pos}, d_model > 0)."
                )
            d_model = int(self.W_enc_pos.shape[1])
            self.b_enc_pos = np.ascontiguousarray(self.b_enc_pos, dtype=np.float32).reshape(-1)
            self.theta_pos = np.ascontiguousarray(self.theta_pos, dtype=np.float32).reshape(-1)
            self.ref_levels_p75_pos = np.ascontiguousarray(
                self.ref_levels_p75_pos, dtype=np.float32
            ).reshape(-1)
            self.w_pos = np.ascontiguousarray(self.w_pos, dtype=np.float32).reshape(-1)
            for vn, vec in (
                ("b_enc_pos", self.b_enc_pos),
                ("theta_pos", self.theta_pos),
                ("ref_levels_p75_pos", self.ref_levels_p75_pos),
                ("w_pos", self.w_pos),
            ):
                if vec.shape != (k_pos,):
                    raise ValueError(f"{owner} {vn} shape {vec.shape} != ({k_pos},).")
                _check_finite(vec, vn, owner)
            _check_finite(self.W_enc_pos, "W_enc_pos", owner)
            if np.any(self.w_pos < 0.0):
                raise ValueError(f"{owner} w_pos must be >= 0.0.")
            self.ref_levels_p75_pos = np.maximum(self.ref_levels_p75_pos, 1e-4).astype(np.float32)

            k_neg = int(self.neg_indices.shape[0])
            if k_neg == 0:
                self.W_enc_neg = np.zeros((0, d_model), dtype=np.float32)
                self.b_enc_neg = np.zeros((0,), dtype=np.float32)
                self.theta_neg = np.zeros((0,), dtype=np.float32)
                self.ref_levels_p75_neg = np.zeros((0,), dtype=np.float32)
                self.w_neg = np.zeros((0,), dtype=np.float32)
            else:
                self.W_enc_neg = np.ascontiguousarray(self.W_enc_neg, dtype=np.float32)
                if self.W_enc_neg.shape != (k_neg, d_model):
                    raise ValueError(
                        f"{owner} W_enc_neg shape {self.W_enc_neg.shape} != ({k_neg}, {d_model})."
                    )
                self.b_enc_neg = np.ascontiguousarray(self.b_enc_neg, dtype=np.float32).reshape(-1)
                self.theta_neg = np.ascontiguousarray(self.theta_neg, dtype=np.float32).reshape(-1)
                self.ref_levels_p75_neg = np.ascontiguousarray(
                    self.ref_levels_p75_neg, dtype=np.float32
                ).reshape(-1)
                self.w_neg = np.ascontiguousarray(self.w_neg, dtype=np.float32).reshape(-1)
                for vn, vec in (
                    ("b_enc_neg", self.b_enc_neg),
                    ("theta_neg", self.theta_neg),
                    ("ref_levels_p75_neg", self.ref_levels_p75_neg),
                    ("w_neg", self.w_neg),
                ):
                    if vec.shape != (k_neg,):
                        raise ValueError(f"{owner} {vn} shape {vec.shape} != ({k_neg},).")
                    _check_finite(vec, vn, owner)
                _check_finite(self.W_enc_neg, "W_enc_neg", owner)
                if np.any(self.w_neg < 0.0):
                    raise ValueError(f"{owner} w_neg must be >= 0.0.")
                self.ref_levels_p75_neg = np.maximum(
                    self.ref_levels_p75_neg, 1e-4
                ).astype(np.float32)

            if self.b_dec is not None:
                b_arr = np.ascontiguousarray(self.b_dec, dtype=np.float32).reshape(-1)
                if b_arr.shape != (d_model,):
                    raise ValueError(f"{owner} b_dec shape {b_arr.shape} != ({d_model},).")
                _check_finite(b_arr, "b_dec", owner)
                self.b_dec = b_arr
            elif self.apply_b_dec_to_input:
                raise ValueError(
                    f"{owner} has apply_b_dec_to_input=True but b_dec is None."
                )
        else:
            if self.apply_b_dec_to_input and self.b_dec is None:
                raise ValueError(
                    f"{owner} has apply_b_dec_to_input=True but b_dec is None."
                )
            if self.b_dec is not None:
                b_arr = np.ascontiguousarray(self.b_dec, dtype=np.float32).reshape(-1)
                _check_finite(b_arr, "b_dec", owner)
                self.b_dec = b_arr

    @property
    def num_pos(self) -> int:
        return int(self.pos_indices.shape[0])

    @property
    def num_neg(self) -> int:
        return int(self.neg_indices.shape[0])

    @property
    def d_model(self) -> int:
        return int(self.W_enc_pos.shape[1]) if self.W_enc_pos.ndim == 2 else 0

    def matches_stage(self, stage: Optional[int]) -> bool:
        if stage is None:
            return True
        s = int(stage)
        return self.stage_range[0] <= s <= self.stage_range[1]

    def score_hidden_window(self, h_valid: np.ndarray) -> Tuple[float, Dict[str, float]]:
        """
        Score a `[L_win, d_model]` residual-stream window using zero-softplus JumpReLU/TopK
        thresholding, max-pooling over the window, and non-negative linear combination.
        """
        if self.facet_type != "type_ef":
            return 0.0, {"u": 0.0, "s_raw": 0.0, "gate": 0.0}

        h_arr = np.asarray(h_valid, dtype=np.float32)
        if h_arr.ndim == 1:
            h_arr = h_arr[None, :]
        elif h_arr.ndim == 3:
            h_arr = h_arr[0]
        elif h_arr.ndim != 2:
            raise ValueError(f"Expected 2D hidden window, got shape {h_arr.shape}.")

        if h_arr.shape[0] == 0:
            return 0.0, {"u": 0.0, "s_raw": 0.0, "gate": 0.0}
        if h_arr.shape[1] != self.d_model:
            raise ValueError(
                f"Facet '{self.facet_id}' d_model={self.d_model} != hidden dim {h_arr.shape[1]}."
            )

        x_in = (h_arr - self.b_dec) if (self.apply_b_dec_to_input and self.b_dec is not None) else h_arr
        pre_p = x_in @ self.W_enc_pos.T + self.b_enc_pos
        f_p = np.maximum(pre_p, 0.0) * (pre_p > self.theta_pos).astype(np.float32)
        phi_p = np.max(np.clip(f_p / np.maximum(self.ref_levels_p75_pos, 1e-4), 0.0, 3.0), axis=0)

        neg_term = 0.0
        if self.num_neg > 0:
            pre_n = x_in @ self.W_enc_neg.T + self.b_enc_neg
            f_n = np.maximum(pre_n, 0.0) * (pre_n > self.theta_neg).astype(np.float32)
            phi_n = np.max(
                np.clip(f_n / np.maximum(self.ref_levels_p75_neg, 1e-4), 0.0, 3.0), axis=0
            )
            neg_term = float(phi_n @ self.w_neg)

        u = float(phi_p @ self.w_pos - neg_term + self.bias)
        s_raw = float(math.tanh(max(u, 0.0) / max(self.temperature, 1e-4)))
        gate = s_raw if s_raw > self.gate_deadzone else 0.0
        return gate, {"u": u, "s_raw": s_raw, "gate": gate}


@dataclass
class FacetedConceptConfig:
    """Declarative runtime configuration for Cartridge v2.3 Slot 4 Compound Concept Prism Pack."""

    pack_id: str = "faceted_concepts_v1"
    format_id: str = FACETED_CONCEPTS_FORMAT_ID
    model_repo: str = "Qwen/Qwen3-8B"
    entities: Dict[str, ConceptEntityCore] = field(default_factory=dict)
    facets: List[ConceptFacetItem] = field(default_factory=list)
    top_k: int = 1
    sibling_competition_ratio: float = 0.75
    max_capsule_tokens: int = 50
    capsule_prefix_template: str = "[设定：{body}]\n"
    stage_shield_enabled: bool = True
    fade_start_step: Optional[int] = 64
    fade_biases: Tuple[float, ...] = (-2.0, -5.0, -10.0, -10000.0)
    require_chat_turn: bool = True
    enforce_disjoint_siblings: bool = True

    def __post_init__(self) -> None:
        self.pack_id = str(self.pack_id or "").strip() or "faceted_concepts_v1"
        self.format_id = str(self.format_id or "").strip()
        if self.format_id != FACETED_CONCEPTS_FORMAT_ID:
            raise ValueError(
                f"Unsupported FacetedConceptConfig.format_id='{self.format_id}'; "
                f"expected '{FACETED_CONCEPTS_FORMAT_ID}'."
            )
        self.model_repo = str(self.model_repo or "").strip() or "Qwen/Qwen3-8B"
        self.top_k = int(self.top_k)
        if self.top_k < 1:
            raise ValueError(f"FacetedConceptConfig.top_k must be >= 1, got {self.top_k}.")
        self.sibling_competition_ratio = float(self.sibling_competition_ratio)
        if not (0.0 <= self.sibling_competition_ratio <= 1.0):
            raise ValueError(
                f"FacetedConceptConfig.sibling_competition_ratio must be in [0.0, 1.0], "
                f"got {self.sibling_competition_ratio}."
            )
        self.max_capsule_tokens = int(self.max_capsule_tokens)
        if self.max_capsule_tokens < 1:
            raise ValueError(
                f"FacetedConceptConfig.max_capsule_tokens must be >= 1, got {self.max_capsule_tokens}."
            )
        self.capsule_prefix_template = str(self.capsule_prefix_template or "[设定：{body}]\n")
        if "{body}" not in self.capsule_prefix_template:
            raise ValueError("FacetedConceptConfig.capsule_prefix_template must contain '{body}'.")
        self.stage_shield_enabled = bool(self.stage_shield_enabled)
        self.require_chat_turn = bool(self.require_chat_turn)
        self.enforce_disjoint_siblings = bool(self.enforce_disjoint_siblings)

        if self.fade_start_step is not None:
            self.fade_start_step = int(self.fade_start_step)
            if self.fade_start_step < 0:
                raise ValueError(
                    f"FacetedConceptConfig.fade_start_step must be >= 0 or None, got {self.fade_start_step}."
                )
        if self.fade_biases is None:
            self.fade_biases = (-10000.0,)
        else:
            fb = tuple(float(b) for b in self.fade_biases)
            self.fade_biases = fb if len(fb) > 0 else (-10000.0,)
        for b in self.fade_biases:
            if not math.isfinite(b):
                raise ValueError(
                    f"FacetedConceptConfig.fade_biases must contain only finite floats, got {self.fade_biases}."
                )

        norm_entities: Dict[str, ConceptEntityCore] = {}
        for ek, ev in self.entities.items():
            k_str = str(ek).strip()
            if k_str != ev.entity_id:
                raise ValueError(
                    f"Entity key '{k_str}' mismatches ConceptEntityCore.entity_id='{ev.entity_id}'."
                )
            norm_entities[k_str] = ev
        self.entities = norm_entities

        seen_fids: Set[str] = set()
        ref_d: Optional[int] = None
        sibling_groups: Dict[Tuple[str, int], List[ConceptFacetItem]] = {}
        for f in self.facets:
            if f.facet_id in seen_fids:
                raise ValueError(f"Duplicate facet_id '{f.facet_id}' in FacetedConceptConfig.")
            seen_fids.add(f.facet_id)
            if f.entity_id not in self.entities:
                raise ValueError(
                    f"Facet '{f.facet_id}' references unknown entity_id='{f.entity_id}'."
                )
            if f.facet_type == "type_ef":
                if ref_d is None:
                    ref_d = f.d_model
                elif f.d_model != ref_d:
                    raise ValueError(
                        f"Facet '{f.facet_id}' d_model={f.d_model} != expected {ref_d}."
                    )
                sibling_groups.setdefault((f.entity_id, int(f.src_layer)), []).append(f)

        if self.enforce_disjoint_siblings:
            for (eid, layer), group in sibling_groups.items():
                used: Dict[int, str] = {}
                for f in group:
                    for idx_val in f.pos_indices.tolist():
                        if idx_val in used:
                            raise ValueError(
                                f"Sibling Type-EF facets '{used[idx_val]}' and '{f.facet_id}' "
                                f"on (entity='{eid}', src_layer={layer}) must have disjoint "
                                f"pos_indices; overlapping index={idx_val}."
                            )
                        used[idx_val] = f.facet_id

    @property
    def d_model(self) -> Optional[int]:
        for f in self.facets:
            if f.facet_type == "type_ef" and f.d_model > 0:
                return f.d_model
        return None

    def required_probe_layers(self) -> List[int]:
        return sorted(
            {int(f.src_layer) for f in self.facets if f.enabled and f.facet_type == "type_ef"}
        )


def _resolve_faceted_concepts_path(path: str) -> str:
    if os.path.isfile(path):
        return path
    if os.path.isdir(path):
        cands = sorted(
            os.path.join(path, fn)
            for fn in os.listdir(path)
            if fn.endswith(".safetensors")
            and ("concept" in fn.lower() or "facet" in fn.lower())
        )
        if len(cands) == 1:
            return cands[0]
        all_st = sorted(
            os.path.join(path, fn) for fn in os.listdir(path) if fn.endswith(".safetensors")
        )
        if len(all_st) == 1:
            return all_st[0]
        if len(cands) > 1:
            raise ValueError(f"Ambiguous faceted concept .safetensors files in '{path}': {cands}")
        raise FileNotFoundError(f"No faceted concept .safetensors file found in '{path}'.")
    raise FileNotFoundError(f"Faceted concept path not found: {path}")


def _load_st_tensors(path: str) -> Dict[str, np.ndarray]:
    try:
        return {k: np.ascontiguousarray(v) for k, v in load_safetensors_numpy(path).items()}
    except Exception:
        pass
    try:
        from safetensors.torch import load_file as load_safetensors_torch

        raw_pt = load_safetensors_torch(path, device="cpu")
        out: Dict[str, np.ndarray] = {}
        for k, v in raw_pt.items():
            if v.dtype.is_floating_point:
                out[k] = np.ascontiguousarray(v.detach().cpu().float().numpy(), dtype=np.float32)
            else:
                out[k] = np.ascontiguousarray(v.detach().cpu().numpy())
        return out
    except Exception:
        import mlx.core as mx

        raw_mx = mx.load(path)
        return {k: np.ascontiguousarray(np.array(v)) for k, v in raw_mx.items()}


def _read_faceted_concepts_metadata(path: str) -> Dict[str, Any]:
    stem, _ = os.path.splitext(path)
    cfg_path = f"{stem}_config.json"
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Faceted concepts config '{cfg_path}' must be a JSON object.")
        return data
    try:
        with safe_open(path, framework="numpy") as f:
            meta = f.metadata()
        if isinstance(meta, dict) and meta.get("faceted_concepts_config"):
            raw = meta["faceted_concepts_config"]
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(parsed, dict):
                return parsed
    except Exception:
        pass
    return {}


def save_faceted_concepts_safetensors(
    path: str,
    config: FacetedConceptConfig,
) -> Tuple[str, str]:
    """
    Serialize a `FacetedConceptConfig` into `.safetensors` + `<stem>_config.json`,
    with full config JSON also embedded in safetensors header metadata.
    """
    if os.path.isdir(path) or not path.endswith(".safetensors"):
        os.makedirs(path, exist_ok=True)
        out_st_path = os.path.join(path, f"{config.pack_id}.safetensors")
    else:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        out_st_path = path

    tensors: Dict[str, np.ndarray] = {}
    for eid, ent in sorted(config.entities.items()):
        if ent.core_token_ids is not None:
            tensors[f"entity__{eid}__core_token_ids"] = np.ascontiguousarray(
                ent.core_token_ids, dtype=np.int32
            )

    for fac in config.facets:
        fid = fac.facet_id
        if fac.capsule_token_ids is not None:
            tensors[f"facet__{fid}__capsule_token_ids"] = np.ascontiguousarray(
                fac.capsule_token_ids, dtype=np.int32
            )
        if fac.facet_type == "type_ef":
            tensors[f"facet__{fid}__pos_indices"] = np.ascontiguousarray(
                fac.pos_indices, dtype=np.int32
            )
            tensors[f"facet__{fid}__W_enc_pos"] = np.ascontiguousarray(
                fac.W_enc_pos, dtype=np.float32
            )
            tensors[f"facet__{fid}__b_enc_pos"] = np.ascontiguousarray(
                fac.b_enc_pos, dtype=np.float32
            )
            tensors[f"facet__{fid}__theta_pos"] = np.ascontiguousarray(
                fac.theta_pos, dtype=np.float32
            )
            tensors[f"facet__{fid}__ref_levels_p75_pos"] = np.ascontiguousarray(
                fac.ref_levels_p75_pos, dtype=np.float32
            )
            tensors[f"facet__{fid}__w_pos"] = np.ascontiguousarray(fac.w_pos, dtype=np.float32)
            if fac.num_neg > 0:
                tensors[f"facet__{fid}__neg_indices"] = np.ascontiguousarray(
                    fac.neg_indices, dtype=np.int32
                )
                tensors[f"facet__{fid}__W_enc_neg"] = np.ascontiguousarray(
                    fac.W_enc_neg, dtype=np.float32
                )
                tensors[f"facet__{fid}__b_enc_neg"] = np.ascontiguousarray(
                    fac.b_enc_neg, dtype=np.float32
                )
                tensors[f"facet__{fid}__theta_neg"] = np.ascontiguousarray(
                    fac.theta_neg, dtype=np.float32
                )
                tensors[f"facet__{fid}__ref_levels_p75_neg"] = np.ascontiguousarray(
                    fac.ref_levels_p75_neg, dtype=np.float32
                )
                tensors[f"facet__{fid}__w_neg"] = np.ascontiguousarray(fac.w_neg, dtype=np.float32)
            if fac.b_dec is not None:
                tensors[f"facet__{fid}__b_dec"] = np.ascontiguousarray(fac.b_dec, dtype=np.float32)

    cfg_dict: Dict[str, Any] = {
        "format": FACETED_CONCEPTS_FORMAT_ID,
        "pack_id": config.pack_id,
        "model_repo": config.model_repo,
        "top_k": int(config.top_k),
        "sibling_competition_ratio": float(config.sibling_competition_ratio),
        "max_capsule_tokens": int(config.max_capsule_tokens),
        "capsule_prefix_template": config.capsule_prefix_template,
        "stage_shield_enabled": bool(config.stage_shield_enabled),
        "fade_start_step": (
            int(config.fade_start_step) if config.fade_start_step is not None else None
        ),
        "fade_biases": [float(b) for b in config.fade_biases],
        "require_chat_turn": bool(config.require_chat_turn),
        "enforce_disjoint_siblings": bool(config.enforce_disjoint_siblings),
        "entities": {
            eid: {
                "entity_id": ent.entity_id,
                "anchor_aliases": list(ent.anchor_aliases),
                "core_capsule": ent.core_capsule,
                "exclude_aliases": list(ent.exclude_aliases),
            }
            for eid, ent in sorted(config.entities.items())
        },
        "facets": [
            {
                "facet_id": fac.facet_id,
                "entity_id": fac.entity_id,
                "facet_type": fac.facet_type,
                "anchor_aliases": list(fac.anchor_aliases),
                "secondary_aliases": list(fac.secondary_aliases),
                "stage_range": [int(fac.stage_range[0]), int(fac.stage_range[1])],
                "capsule_text": fac.capsule_text,
                "enabled": bool(fac.enabled),
                "priority": float(fac.priority),
                "src_layer": int(fac.src_layer),
                "apply_b_dec_to_input": bool(fac.apply_b_dec_to_input),
                "bias": float(fac.bias),
                "temperature": float(fac.temperature),
                "gate_deadzone": float(fac.gate_deadzone),
                "skip_prefix_positions": int(fac.skip_prefix_positions),
                "latest_turn_window_tokens": int(fac.latest_turn_window_tokens),
            }
            for fac in config.facets
        ],
    }

    metadata = {
        "format": FACETED_CONCEPTS_FORMAT_ID,
        "faceted_concepts_config": json.dumps(cfg_dict, ensure_ascii=False),
    }
    save_safetensors_numpy(tensors, out_st_path, metadata=metadata)

    stem, _ = os.path.splitext(out_st_path)
    cfg_path = f"{stem}_config.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, ensure_ascii=False, indent=2)

    return out_st_path, cfg_path


def load_faceted_concepts_safetensors(path: str) -> FacetedConceptConfig:
    """Load a `FacetedConceptConfig` from `.safetensors` + `_config.json` or header metadata."""
    st_path = _resolve_faceted_concepts_path(path)
    tensors = _load_st_tensors(st_path)
    cfg = _read_faceted_concepts_metadata(st_path)
    if not cfg:
        raise ValueError(
            f"Faceted concepts artifact '{st_path}' missing _config.json and header metadata."
        )

    fmt = str(cfg.get("format", "")).strip()
    if fmt != FACETED_CONCEPTS_FORMAT_ID:
        raise ValueError(
            f"Unsupported faceted concepts format '{fmt}' in '{st_path}'; "
            f"expected '{FACETED_CONCEPTS_FORMAT_ID}'."
        )

    entities: Dict[str, ConceptEntityCore] = {}
    for eid, e_meta in (cfg.get("entities") or {}).items():
        tok_key = f"entity__{eid}__core_token_ids"
        entities[eid] = ConceptEntityCore(
            entity_id=str(e_meta.get("entity_id", eid)),
            anchor_aliases=list(e_meta.get("anchor_aliases") or []),
            core_capsule=str(e_meta.get("core_capsule", "")),
            exclude_aliases=list(e_meta.get("exclude_aliases") or []),
            core_token_ids=tensors.get(tok_key),
        )

    facets: List[ConceptFacetItem] = []
    for f_meta in cfg.get("facets") or []:
        fid = str(f_meta["facet_id"])
        ftype = str(f_meta["facet_type"]).strip().lower()
        sr = f_meta.get("stage_range", [1, 99])
        kwargs: Dict[str, Any] = {
            "facet_id": fid,
            "entity_id": str(f_meta["entity_id"]),
            "facet_type": ftype,
            "anchor_aliases": list(f_meta.get("anchor_aliases") or []),
            "secondary_aliases": list(f_meta.get("secondary_aliases") or []),
            "stage_range": (int(sr[0]), int(sr[1])),
            "capsule_text": str(f_meta["capsule_text"]),
            "capsule_token_ids": tensors.get(f"facet__{fid}__capsule_token_ids"),
            "enabled": bool(f_meta.get("enabled", True)),
            "priority": float(f_meta.get("priority", 1.0)),
            "src_layer": int(f_meta.get("src_layer", 15)),
            "apply_b_dec_to_input": bool(f_meta.get("apply_b_dec_to_input", False)),
            "b_dec": tensors.get(f"facet__{fid}__b_dec"),
            "bias": float(f_meta.get("bias", -0.25)),
            "temperature": float(f_meta.get("temperature", 0.6)),
            "gate_deadzone": float(f_meta.get("gate_deadzone", 0.25)),
            "skip_prefix_positions": int(f_meta.get("skip_prefix_positions", 2)),
            "latest_turn_window_tokens": int(f_meta.get("latest_turn_window_tokens", 96)),
        }
        if ftype == "type_ef":
            kwargs.update(
                {
                    "pos_indices": tensors[f"facet__{fid}__pos_indices"],
                    "W_enc_pos": tensors[f"facet__{fid}__W_enc_pos"],
                    "b_enc_pos": tensors[f"facet__{fid}__b_enc_pos"],
                    "theta_pos": tensors[f"facet__{fid}__theta_pos"],
                    "ref_levels_p75_pos": tensors[f"facet__{fid}__ref_levels_p75_pos"],
                    "w_pos": tensors[f"facet__{fid}__w_pos"],
                }
            )
            if f"facet__{fid}__neg_indices" in tensors:
                kwargs.update(
                    {
                        "neg_indices": tensors[f"facet__{fid}__neg_indices"],
                        "W_enc_neg": tensors[f"facet__{fid}__W_enc_neg"],
                        "b_enc_neg": tensors[f"facet__{fid}__b_enc_neg"],
                        "theta_neg": tensors[f"facet__{fid}__theta_neg"],
                        "ref_levels_p75_neg": tensors[f"facet__{fid}__ref_levels_p75_neg"],
                        "w_neg": tensors[f"facet__{fid}__w_neg"],
                    }
                )
        facets.append(ConceptFacetItem(**kwargs))

    stem_name = os.path.splitext(os.path.basename(st_path))[0]
    raw_fs = cfg.get("fade_start_step", 64)
    raw_fb = cfg.get("fade_biases", (-2.0, -5.0, -10.0, -10000.0))
    return FacetedConceptConfig(
        pack_id=str(cfg.get("pack_id") or stem_name),
        format_id=fmt,
        model_repo=str(cfg.get("model_repo") or "Qwen/Qwen3-8B"),
        entities=entities,
        facets=facets,
        top_k=int(cfg.get("top_k", 1)),
        sibling_competition_ratio=float(cfg.get("sibling_competition_ratio", 0.75)),
        max_capsule_tokens=int(cfg.get("max_capsule_tokens", 50)),
        capsule_prefix_template=str(cfg.get("capsule_prefix_template", "[设定：{body}]\n")),
        stage_shield_enabled=bool(cfg.get("stage_shield_enabled", True)),
        fade_start_step=int(raw_fs) if raw_fs is not None else None,
        fade_biases=tuple(float(b) for b in raw_fb),
        require_chat_turn=bool(cfg.get("require_chat_turn", True)),
        enforce_disjoint_siblings=bool(cfg.get("enforce_disjoint_siblings", True)),
    )


@dataclass
class FacetProbeRecipe:
    """Offline training recipe for a `Type-EF` or `Type-EE` facet probe."""

    facet_id: str
    entity_id: str
    facet_type: str
    anchor_aliases: List[str]
    secondary_aliases: List[str] = field(default_factory=list)
    stage_range: Tuple[int, int] = (1, 99)
    capsule_text: str = ""
    src_layer: int = 15
    priority: float = 1.0
    train_11: List[str] = field(default_factory=list)
    train_01: List[str] = field(default_factory=list)
    secular_10: List[str] = field(default_factory=list)
    neutral_00: List[str] = field(default_factory=list)
    heldout_11: List[str] = field(default_factory=list)
    top_pos_k: int = 24
    top_neg_k: int = 12
    temperature: float = 0.6
    gate_deadzone: float = 0.12
    skip_prefix_positions: int = 2
    latest_turn_window_tokens: int = 96


def fit_projected_ista_nonneg(
    X: np.ndarray,
    y: np.ndarray,
    l1: float = 0.02,
    l2: float = 0.05,
    max_iter: int = 250,
    tol: float = 1e-6,
) -> np.ndarray:
    """
    Solve non-negative L1+L2 regularized least squares via Projected ISTA:
        min_{w >= 0} (1 / (2 N)) ||X w - y||_2^2 + (l2 / 2) ||w||_2^2 + l1 ||w||_1
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    if X_arr.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X_arr.shape}.")
    n_samples, n_features = X_arr.shape
    if n_features == 0 or n_samples == 0:
        return np.zeros((n_features,), dtype=np.float32)
    if y_arr.shape[0] != n_samples:
        raise ValueError(f"y length ({y_arr.shape[0]}) != X rows ({n_samples}).")

    gram = (X_arr.T @ X_arr) / float(n_samples)
    if l2 > 0.0:
        gram = gram + float(l2) * np.eye(n_features, dtype=np.float64)
    eig_max = float(np.linalg.eigvalsh(gram)[-1]) if n_features > 0 else 1.0
    lip = max(eig_max, 1e-4)
    step = 1.0 / lip
    xty = (X_arr.T @ y_arr) / float(n_samples)

    w = np.zeros((n_features,), dtype=np.float64)
    shrink = step * float(l1)
    for _ in range(int(max_iter)):
        grad = gram @ w - xty
        w_next = np.maximum(w - step * grad - shrink, 0.0)
        if float(np.max(np.abs(w_next - w))) < tol:
            w = w_next
            break
        w = w_next
    return np.ascontiguousarray(w, dtype=np.float32)


def _format_compile_prompt(tokenizer: Any, user_text: str) -> str:
    msgs = [{"role": "user", "content": user_text}]
    if getattr(tokenizer, "chat_template", None) and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            try:
                return tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
            except TypeError:
                pass
    return f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"


def _resolve_compile_special_and_role_ids(tokenizer: Any) -> Tuple[Dict[str, Any], Set[int]]:
    def _single_id(tok_str: str, allow_encode: bool = False) -> Optional[int]:
        unk_id = getattr(tokenizer, "unk_token_id", None)
        unk_tok = getattr(tokenizer, "unk_token", None)
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            try:
                tid = tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, (int, np.integer)):
                    tid_int = int(tid)
                    if tid_int >= 0 and (unk_id is None or tid_int != int(unk_id) or tok_str == unk_tok):
                        return tid_int
            except Exception:
                pass
        added = getattr(tokenizer, "added_tokens_encoder", None)
        if isinstance(added, dict) and tok_str in added:
            return int(added[tok_str])
        if allow_encode and hasattr(tokenizer, "encode"):
            try:
                enc = tokenizer.encode(tok_str, add_special_tokens=False)
                if isinstance(enc, (list, tuple)) and len(enc) == 1:
                    tid_int = int(enc[0])
                    if tid_int >= 0 and (unk_id is None or tid_int != int(unk_id) or tok_str == unk_tok):
                        return tid_int
            except Exception:
                pass
        return None

    spec_ids: Set[int] = set()
    for tid in getattr(tokenizer, "all_special_ids", []) or []:
        if isinstance(tid, (int, np.integer)) and int(tid) >= 0:
            spec_ids.add(int(tid))
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, (int, np.integer)) and int(val) >= 0:
            spec_ids.add(int(val))
    for tok_s in _CONTROL_TOKEN_STRS:
        tid = _single_id(tok_s, allow_encode=False)
        if tid is not None:
            spec_ids.add(tid)

    im_start = _single_id("<|im_start|>")
    im_end = _single_id("<|im_end|>")
    start_hdr = _single_id("<|start_header_id|>")
    end_hdr = _single_id("<|end_header_id|>")
    eot = _single_id("<|eot_id|>")
    sot = _single_id("<start_of_turn>")
    e_turn = _single_id("<end_of_turn>")

    turn_starts = {t for t in (im_start, start_hdr, sot) if t is not None}
    turn_ends = {t for t in (im_end, eot, e_turn) if t is not None}
    spec_ids.update(turn_starts)
    spec_ids.update(turn_ends)
    if end_hdr is not None:
        spec_ids.add(end_hdr)

    user_ids = {t for t in (_single_id("user", allow_encode=True),) if t is not None}
    asst_ids = {
        t
        for t in (_single_id("assistant", allow_encode=True), _single_id("model", allow_encode=True))
        if t is not None
    }
    role_ids = {
        "turn_start_ids": turn_starts,
        "turn_end_ids": turn_ends,
        "end_header_id": end_hdr,
        "user_ids": user_ids,
        "assistant_ids": asst_ids,
        "special_ids": spec_ids,
    }
    return role_ids, spec_ids


def _extract_latest_user_slice(
    hidden_states: np.ndarray,
    token_ids: Sequence[int],
    role_ids: Dict[str, Any],
    special_ids: Set[int],
    *,
    skip_prefix_positions: int = 2,
    latest_turn_window_tokens: int = 96,
) -> np.ndarray:
    """Slice out latest user-turn content tokens after `skip_prefix_positions` (symmetric with runtime)."""
    ids_list = [int(t) for t in token_ids]
    n = min(len(ids_list), int(hidden_states.shape[0]))
    if n <= 0:
        return hidden_states[:0]
    turn_starts: Set[int] = role_ids.get("turn_start_ids") or set()
    turn_ends: Set[int] = role_ids.get("turn_end_ids") or set()
    end_hdr = role_ids.get("end_header_id")
    user_ids: Set[int] = role_ids.get("user_ids") or set()
    asst_ids: Set[int] = role_ids.get("assistant_ids") or set()

    starts = [i for i in range(n) if ids_list[i] in turn_starts]
    content_start = 0
    turn_end = n
    chosen_start = -1
    if starts:
        if user_ids:
            for pos in reversed(starts):
                if pos + 1 < n and ids_list[pos + 1] in user_ids:
                    chosen_start = pos
                    break
        if chosen_start < 0:
            last_pos = starts[-1]
            if len(starts) >= 2 and last_pos + 1 < n and asst_ids and ids_list[last_pos + 1] in asst_ids:
                chosen_start = starts[-2]
            else:
                chosen_start = last_pos
        content_start = chosen_start + 1
        if content_start < n and (ids_list[content_start] in user_ids or ids_list[content_start] in asst_ids):
            content_start += 1
        if end_hdr is not None and content_start < n and ids_list[content_start] == int(end_hdr):
            content_start += 1
        for j in range(chosen_start + 1, n):
            if ids_list[j] in turn_starts or ids_list[j] in turn_ends:
                turn_end = j
                break

    win_k = max(1, int(latest_turn_window_tokens))
    skip_k = max(0, int(skip_prefix_positions))
    win_e = max(0, min(n, turn_end))
    win_s = max(content_start, win_e - win_k)
    if chosen_start == 0 or chosen_start < 0:
        win_s = max(win_s, min(skip_k, win_e))

    valid_pos = [pos for pos in range(win_s, win_e) if ids_list[pos] not in special_ids]
    if not valid_pos:
        valid_pos = [pos for pos in range(content_start, win_e) if ids_list[pos] not in special_ids]
    if not valid_pos:
        valid_pos = [pos for pos in range(n) if ids_list[pos] not in special_ids]
    if not valid_pos:
        valid_pos = [n - 1]
    return np.ascontiguousarray(hidden_states[valid_pos], dtype=np.float32)


def compile_faceted_concept_pack(
    recipes: Sequence[FacetProbeRecipe],
    entities: Dict[str, ConceptEntityCore],
    *,
    backend: Any,
    model: Any,
    tokenizer: Any,
    sae_by_layer: Mapping[int, PretrainedSAE],
    pack_id: str = "faceted_concepts_v1",
    model_repo: str = "Qwen/Qwen3-8B",
    top_k: int = 1,
    sibling_competition_ratio: float = 0.75,
    max_capsule_tokens: int = 50,
    capsule_prefix_template: str = "[设定：{body}]\n",
    stage_shield_enabled: bool = True,
    fade_start_step: Optional[int] = 64,
    fade_biases: Tuple[float, ...] = (-2.0, -5.0, -10.0, -10000.0),
    require_chat_turn: bool = True,
    l1: float = 0.001,
    l2: float = 0.15,
) -> Tuple[FacetedConceptConfig, Dict[str, Any]]:
    """
    Offline compiler for Cartridge v2.3 `FacetedConceptConfig`.

    Extracts latest-turn hidden states in one deduplicated pass per layer, encodes via
    `PretrainedSAE` (honoring `sae.apply_b_dec_to_input`), mines mutually disjoint `pos_indices`
    across sibling `Type-EF` facets, learns non-negative `w_pos`/`w_neg` via Projected ISTA,
    and calibrates `bias`/`gate_deadzone` so `00/10/01` and sibling `11` score `0.0000`.
    """
    if not recipes:
        raise ValueError("compile_faceted_concept_pack requires at least one FacetProbeRecipe.")

    role_ids, special_ids = _resolve_compile_special_and_role_ids(tokenizer)

    # Pre-tokenize entities
    compiled_entities: Dict[str, ConceptEntityCore] = {}
    for eid, ent in entities.items():
        c_ids = np.asarray(
            tokenizer.encode(ent.core_capsule, add_special_tokens=False), dtype=np.int32
        )
        compiled_entities[eid] = ConceptEntityCore(
            entity_id=ent.entity_id,
            anchor_aliases=ent.anchor_aliases,
            core_capsule=ent.core_capsule,
            exclude_aliases=ent.exclude_aliases,
            core_token_ids=c_ids,
        )

    # Deduplicate texts per src_layer for Type-EF recipes (including cross-layer entity siblings)
    texts_by_layer: Dict[int, List[str]] = {}
    seen_by_layer: Dict[int, Set[str]] = {}
    ef_recipes: List[FacetProbeRecipe] = []
    ee_recipes: List[FacetProbeRecipe] = []
    for rec in recipes:
        ftype = str(rec.facet_type).strip().lower()
        if ftype == "type_ef":
            if int(rec.src_layer) not in sae_by_layer:
                raise KeyError(
                    f"Recipe '{rec.facet_id}' requires src_layer={rec.src_layer} in sae_by_layer."
                )
            ef_recipes.append(rec)
        elif ftype == "type_ee":
            ee_recipes.append(rec)
        else:
            raise ValueError(f"Unsupported facet_type='{rec.facet_type}' in recipe '{rec.facet_id}'.")

    for rec in ef_recipes:
        sl = int(rec.src_layer)
        t_list = texts_by_layer.setdefault(sl, [])
        t_set = seen_by_layer.setdefault(sl, set())
        own_and_sib_texts: List[str] = (
            list(rec.train_11)
            + list(rec.train_01)
            + list(rec.secular_10)
            + list(rec.neutral_00)
            + list(rec.heldout_11)
        )
        for other in ef_recipes:
            if other.entity_id == rec.entity_id and other.facet_id != rec.facet_id:
                own_and_sib_texts.extend(other.train_11)
                own_and_sib_texts.extend(other.train_01)
        for txt in own_and_sib_texts:
            if txt not in t_set:
                t_set.add(txt)
                t_list.append(txt)

    # Single deduplicated extraction pass per layer + SAE encode
    encoded_cache: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]] = {}
    all_f_by_layer: Dict[int, np.ndarray] = {}
    for l_idx, unique_texts in sorted(texts_by_layer.items()):
        if not unique_texts:
            continue
        formatted = [_format_compile_prompt(tokenizer, t) for t in unique_texts]
        acts = backend.extract_layer_activations(
            model,
            tokenizer,
            formatted,
            target_layer=l_idx,
            exclude_special_tokens=False,
            pooling="none",
        )
        if len(acts) != len(unique_texts):
            raise RuntimeError(
                f"Expected {len(unique_texts)} activations at layer {l_idx}, got {len(acts)}."
            )
        sae = sae_by_layer[l_idx]
        layer_f_list: List[np.ndarray] = []
        for raw_txt, act_item in zip(unique_texts, acts):
            h_win = _extract_latest_user_slice(
                act_item.hidden_states,
                act_item.token_ids,
                role_ids,
                special_ids,
                skip_prefix_positions=2,
                latest_turn_window_tokens=96,
            )
            f_win, pre_win = sae.encode(h_win, return_pre_acts=True, return_numpy=True)
            encoded_cache[(l_idx, raw_txt)] = (
                np.ascontiguousarray(f_win, dtype=np.float32),
                np.ascontiguousarray(pre_win, dtype=np.float32),
            )
            layer_f_list.append(f_win)
        all_f_by_layer[l_idx] = (
            np.concatenate(layer_f_list, axis=0)
            if layer_f_list
            else np.zeros((0, sae.d_sae), dtype=np.float32)
        )

    # Group Type-EF recipes by (entity_id, src_layer) for sibling-disjoint feature mining
    groups: Dict[Tuple[str, int], List[FacetProbeRecipe]] = {}
    for rec in ef_recipes:
        groups.setdefault((rec.entity_id, int(rec.src_layer)), []).append(rec)

    compiled_facets_map: Dict[str, ConceptFacetItem] = {}
    report_facets: Dict[str, Dict[str, Any]] = {}

    for (eid, l_idx), group_recipes in groups.items():
        sae = sae_by_layer[l_idx]
        d_sae = sae.d_sae
        all_f_layer = all_f_by_layer[l_idx]
        ent_excludes = compiled_entities[eid].exclude_aliases

        def _sent_max(texts: Sequence[str]) -> np.ndarray:
            if not texts:
                return np.zeros((0, d_sae), dtype=np.float32)
            return np.stack(
                [np.max(encoded_cache[(l_idx, t)][0], axis=0) for t in texts], axis=0
            )

        # Precompute per-sentence max-active rates for every recipe in this group
        stats: Dict[str, Dict[str, np.ndarray]] = {}
        for rec in group_recipes:
            m_11 = _sent_max(rec.train_11)
            m_10 = _sent_max(rec.secular_10)
            m_01 = _sent_max(rec.train_01)
            m_00 = _sent_max(rec.neutral_00)

            r_11 = np.mean(m_11 > 0.0, axis=0) if m_11.shape[0] > 0 else np.zeros((d_sae,), dtype=np.float32)
            r_10 = np.mean(m_10 > 0.0, axis=0) if m_10.shape[0] > 0 else np.zeros((d_sae,), dtype=np.float32)
            r_01 = np.mean(m_01 > 0.0, axis=0) if m_01.shape[0] > 0 else np.zeros((d_sae,), dtype=np.float32)
            r_00 = np.mean(m_00 > 0.0, axis=0) if m_00.shape[0] > 0 else np.zeros((d_sae,), dtype=np.float32)
            mean_11 = np.mean(m_11, axis=0) if m_11.shape[0] > 0 else np.zeros((d_sae,), dtype=np.float32)
            stats[rec.facet_id] = {
                "m_11": m_11,
                "r_11": r_11,
                "r_10": r_10,
                "r_01": r_01,
                "r_00": r_00,
                "mean_11": mean_11,
            }

        # Precompute r_11 at layer l_idx for cross-layer siblings sharing entity_id
        cross_layer_r11: Dict[str, np.ndarray] = {}
        entity_ef_recipes = [o for o in ef_recipes if o.entity_id == eid]
        for o in entity_ef_recipes:
            if o.facet_id in stats:
                cross_layer_r11[o.facet_id] = stats[o.facet_id]["r_11"]
            else:
                m_o_11 = _sent_max(o.train_11)
                cross_layer_r11[o.facet_id] = (
                    np.mean(m_o_11 > 0.0, axis=0)
                    if m_o_11.shape[0] > 0
                    else np.zeros((d_sae,), dtype=np.float32)
                )

        # Compute cross-layer sibling max rate and selectivity per recipe, then assign disjoint pos_indices per (entity_id, src_layer)
        sel_scores: Dict[str, np.ndarray] = {}
        eligible_masks: Dict[str, np.ndarray] = {}
        sib_rates_all: Dict[str, np.ndarray] = {}
        for rec in group_recipes:
            st = stats[rec.facet_id]
            other_r11 = [
                cross_layer_r11[o.facet_id]
                for o in entity_ef_recipes
                if o.facet_id != rec.facet_id
            ]
            r_sib_all = (
                np.max(np.stack(other_r11, axis=0), axis=0)
                if other_r11
                else np.zeros((d_sae,), dtype=np.float32)
            )
            sib_rates_all[rec.facet_id] = r_sib_all

            # Name-leak & weak-signal filter; train_01 is positive domain context B_k (not negative!)
            pure_elig = (
                (st["r_11"] > 0.08)
                & (st["r_10"] == 0.0)
                & (st["r_00"] == 0.0)
                & (r_sib_all == 0.0)
            )
            leak_thresh = np.maximum(2.0 * st["r_00"], 0.08)
            elig = (
                (st["r_11"] > 0.15)
                & (st["r_11"] > st["r_10"])
                & (st["r_10"] <= leak_thresh)
            )
            if int(np.sum(pure_elig)) >= min(int(rec.top_pos_k), 4):
                eligible_masks[rec.facet_id] = pure_elig
            else:
                eligible_masks[rec.facet_id] = elig
            off_rate = np.maximum.reduce([st["r_10"], r_sib_all, st["r_00"]])
            r_on_eff = 0.75 * st["r_11"] + 0.25 * st["r_01"]
            score = (
                (r_on_eff - off_rate)
                + 0.20 * st["r_01"]
                + 0.10 * (st["mean_11"] / (1.0 + st["mean_11"]))
                - 0.50 * st["r_10"]
                - 0.50 * r_sib_all
            )
            sel_scores[rec.facet_id] = score

        # Round-robin competitive disjoint selection scoped per (entity_id, src_layer)
        assigned_pos: Dict[str, List[int]] = {rec.facet_id: [] for rec in group_recipes}
        claimed: Set[int] = set()
        max_pos_k = max(int(rec.top_pos_k) for rec in group_recipes)
        sorted_cands: Dict[str, List[int]] = {}
        for rec in group_recipes:
            sc = sel_scores[rec.facet_id]
            elig = eligible_masks[rec.facet_id]
            elig_idx = np.flatnonzero(elig)
            if elig_idx.size == 0:
                elig_idx = np.flatnonzero(stats[rec.facet_id]["r_11"] > stats[rec.facet_id]["r_10"])
            if elig_idx.size == 0:
                elig_idx = np.flatnonzero(stats[rec.facet_id]["r_11"] > 0.0)
            order = elig_idx[np.argsort(-sc[elig_idx])]
            sorted_cands[rec.facet_id] = [int(i) for i in order.tolist()]

        for _round in range(max_pos_k):
            progressed = False
            for rec in group_recipes:
                if len(assigned_pos[rec.facet_id]) >= int(rec.top_pos_k):
                    continue
                for fid_feat in sorted_cands[rec.facet_id]:
                    if fid_feat not in claimed:
                        claimed.add(fid_feat)
                        assigned_pos[rec.facet_id].append(fid_feat)
                        progressed = True
                        break
            if not progressed:
                break

        # Build each Type-EF facet in this group
        for rec in group_recipes:
            pos_list = assigned_pos[rec.facet_id]
            if not pos_list:
                raise ValueError(
                    f"Could not mine any eligible positive SAE features for recipe '{rec.facet_id}' "
                    f"at layer {l_idx}."
                )
            pos_idx = np.asarray(pos_list, dtype=np.int32)
            st = stats[rec.facet_id]
            r_sib_all = sib_rates_all[rec.facet_id]

            all_sibs = [o for o in entity_ef_recipes if o.facet_id != rec.facet_id]
            sib_11_texts_all = [t for o in all_sibs for t in o.train_11]
            sib_off_texts = [
                t for o in all_sibs for t in (list(o.train_11) + list(o.train_01))
            ]

            # Mine strict secular-10-only negative contrast features (eliminates r_00 question false triggers)
            neg_score = st["r_10"] - np.maximum.reduce(
                [st["r_11"], st["r_01"], st["r_00"], r_sib_all]
            )
            neg_mask = (
                (st["r_10"] > 0.0)
                & (st["r_00"] == 0.0)
                & (st["r_11"] == 0.0)
                & (st["r_01"] == 0.0)
                & (r_sib_all == 0.0)
            )
            for p_i in pos_list:
                neg_mask[p_i] = False
            neg_cands = np.flatnonzero(neg_mask)
            if neg_cands.size > 0 and int(rec.top_neg_k) > 0:
                neg_order = neg_cands[np.argsort(-neg_score[neg_cands])][: int(rec.top_neg_k)]
                neg_idx = np.asarray(neg_order, dtype=np.int32)
            else:
                neg_idx = np.zeros((0,), dtype=np.int32)

            theta_pos = sae.calibrate_empirical_thresholds(all_f_layer, pos_idx, quantile=0.05)
            theta_neg = (
                sae.calibrate_empirical_thresholds(all_f_layer, neg_idx, quantile=0.05)
                if neg_idx.size > 0
                else np.zeros((0,), dtype=np.float32)
            )

            # Calibrate p75 reference levels from active values
            m_11_mat = st["m_11"]
            ref_pos = np.ones((pos_idx.size,), dtype=np.float32)
            for k_i, feat_id in enumerate(pos_idx.tolist()):
                vals = m_11_mat[:, feat_id] if m_11_mat.shape[0] > 0 else np.zeros((0,), dtype=np.float32)
                act = vals[vals > 0.0]
                if act.size == 0:
                    col = all_f_layer[:, feat_id]
                    act = col[col > 0.0]
                ref_pos[k_i] = max(float(np.quantile(act, 0.75)), 1e-4) if act.size > 0 else 1.0

            ref_neg = np.ones((neg_idx.size,), dtype=np.float32)
            if neg_idx.size > 0:
                off_texts_for_ref = list(rec.secular_10)
                m_off_ref = _sent_max(off_texts_for_ref)
                for k_i, feat_id in enumerate(neg_idx.tolist()):
                    vals = m_off_ref[:, feat_id] if m_off_ref.shape[0] > 0 else np.zeros((0,), dtype=np.float32)
                    act = vals[vals > 0.0]
                    if act.size == 0:
                        col = all_f_layer[:, feat_id]
                        act = col[col > 0.0]
                    ref_neg[k_i] = max(float(np.quantile(act, 0.75)), 1e-4) if act.size > 0 else 1.0

            def _phi_pair(txt: str) -> Tuple[np.ndarray, np.ndarray]:
                _f_win, pre_win = encoded_cache[(l_idx, txt)]
                pre_p = pre_win[:, pos_idx]
                f_p = np.maximum(pre_p, 0.0) * (pre_p > theta_pos).astype(np.float32)
                phi_p = np.max(np.clip(f_p / ref_pos, 0.0, 3.0), axis=0)
                if neg_idx.size > 0:
                    pre_n = pre_win[:, neg_idx]
                    f_n = np.maximum(pre_n, 0.0) * (pre_n > theta_neg).astype(np.float32)
                    phi_n = np.max(np.clip(f_n / ref_neg, 0.0, 3.0), axis=0)
                else:
                    phi_n = np.zeros((0,), dtype=np.float32)
                return phi_p, phi_n

            train_11_pairs = [_phi_pair(t) for t in rec.train_11]
            train_01_pairs = [
                (pp, pn) for pp, pn in (_phi_pair(t) for t in rec.train_01) if float(np.sum(pp)) > 0.0
            ]
            pos_pairs = train_11_pairs + train_01_pairs
            off_pairs_fit = [
                _phi_pair(t) for t in (list(rec.secular_10) + list(rec.neutral_00) + sib_off_texts)
            ]
            off_pairs_cal = [
                _phi_pair(t) for t in (list(rec.secular_10) + list(rec.neutral_00) + sib_11_texts_all)
            ]

            k_p = int(pos_idx.size)
            P_pos = (
                np.stack([pp for pp, _ in pos_pairs], axis=0)
                if pos_pairs
                else np.zeros((0, k_p), dtype=np.float32)
            )
            P_off = (
                np.stack([pp for pp, _ in off_pairs_fit], axis=0)
                if off_pairs_fit
                else np.zeros((0, k_p), dtype=np.float32)
            )
            pos_scale = math.sqrt(float(len(off_pairs_fit)) / float(max(len(pos_pairs), 1)))
            X_p = np.vstack([P_pos * pos_scale, P_off]).astype(np.float32)
            y_p = np.concatenate(
                [
                    np.full((len(pos_pairs),), pos_scale, dtype=np.float32),
                    np.zeros((len(off_pairs_fit),), dtype=np.float32),
                ]
            )
            w_pos_ista = fit_projected_ista_nonneg(X_p, y_p, l1=l1, l2=l2)

            w_pos_prior_raw = np.maximum(sel_scores[rec.facet_id][pos_idx], 0.0).astype(np.float32)
            if off_pairs_cal:
                P_off_cal = np.stack([pp for pp, _ in off_pairs_cal], axis=0)
                leak_cols = np.max(P_off_cal, axis=0) > 0.0
                if np.any(leak_cols):
                    w_pos_prior_raw = w_pos_prior_raw.copy()
                    w_pos_prior_raw[leak_cols] = 0.0
                    non_leak = ~leak_cols
                    if int(np.sum(non_leak)) >= min(4, k_p) and float(np.max(w_pos_ista[non_leak])) > 1e-6:
                        w_pos_ista = w_pos_ista.copy()
                        w_pos_ista[leak_cols] = 0.0
            pos_prior_mask = w_pos_prior_raw > 0.0
            if np.any(pos_prior_mask):
                active_ista = w_pos_ista > 1e-6
                mean_ista = (
                    float(np.mean(w_pos_ista[active_ista]))
                    if np.any(active_ista)
                    else (1.0 / max(k_p, 1))
                )
                mean_prior = float(np.mean(w_pos_prior_raw[pos_prior_mask]))
                w_pos_prior = (w_pos_prior_raw * (mean_ista / max(mean_prior, 1e-6))).astype(
                    np.float32
                )
                w_pos = (0.50 * w_pos_ista + 0.50 * w_pos_prior).astype(np.float32)
            else:
                w_pos = w_pos_ista

            if float(np.max(w_pos)) <= 1e-6 and pos_pairs:
                p_mat = P_pos
                o_mat = P_off if off_pairs_fit else np.zeros((1, k_p), dtype=np.float32)
                diff_p = np.maximum(np.mean(p_mat, axis=0) - np.mean(o_mat, axis=0), 0.0)
                if float(np.max(diff_p)) > 0.0:
                    w_pos = (diff_p / float(np.max(diff_p))).astype(np.float32)
                else:
                    w_pos = np.ones((k_p,), dtype=np.float32)

            if neg_idx.size > 0:
                w_neg = np.full(
                    (neg_idx.size,),
                    0.25 * float(np.sum(w_pos)) / max(int(neg_idx.size), 1),
                    dtype=np.float32,
                )
            else:
                w_neg = np.zeros((0,), dtype=np.float32)

            # Calibrate bias & scale so all off samples score exact 0.0000 while 11 >= 0.45
            raw_11 = np.array(
                [
                    float(pp @ w_pos - (pn @ w_neg if neg_idx.size > 0 else 0.0))
                    for pp, pn in train_11_pairs
                ],
                dtype=np.float32,
            )
            raw_off = np.array(
                [
                    float(pp @ w_pos - (pn @ w_neg if neg_idx.size > 0 else 0.0))
                    for pp, pn in off_pairs_cal
                ],
                dtype=np.float32,
            )
            max_off = max(float(np.max(raw_off)), 0.0) if raw_off.size > 0 else 0.0
            ref_11 = float(np.percentile(raw_11, 15)) if raw_11.size > 0 else 1.0
            temp_val = float(rec.temperature)
            post_margin = 0.015
            target_u = temp_val * math.atanh(0.82)
            raw_gap = max(ref_11 - max_off, 1e-3)
            scale = min(max((target_u + post_margin) / raw_gap, 0.25), 25.0)
            w_pos_scaled = (w_pos * scale).astype(np.float32)
            w_neg_scaled = (w_neg * scale).astype(np.float32)
            max_off_scaled = max(float(np.max(raw_off * scale)), 0.0) if raw_off.size > 0 else 0.0
            bias_val = -float(max_off_scaled + post_margin)
            if (
                raw_11.size > 0
                and max_off_scaled == 0.0
                and float(np.min(raw_11 * scale + bias_val)) < temp_val * math.atanh(0.50)
            ):
                min_raw_11 = max(float(np.min(raw_11)), 1e-3)
                scale = max(scale, min(target_u / min_raw_11, 25.0))
                w_pos_scaled = (w_pos * scale).astype(np.float32)
                w_neg_scaled = (w_neg * scale).astype(np.float32)
                max_off_scaled = max(float(np.max(raw_off * scale)), 0.0) if raw_off.size > 0 else 0.0
                bias_val = -float(max_off_scaled + post_margin)
            w_pos = w_pos_scaled
            w_neg = w_neg_scaled

            cap_ids = np.asarray(
                tokenizer.encode(rec.capsule_text, add_special_tokens=False), dtype=np.int32
            )
            facet_obj = ConceptFacetItem(
                facet_id=rec.facet_id,
                entity_id=rec.entity_id,
                facet_type="type_ef",
                anchor_aliases=rec.anchor_aliases,
                secondary_aliases=[],
                stage_range=rec.stage_range,
                capsule_text=rec.capsule_text,
                capsule_token_ids=cap_ids,
                enabled=True,
                priority=rec.priority,
                src_layer=l_idx,
                pos_indices=pos_idx,
                W_enc_pos=sae.W_enc[pos_idx, :],
                b_enc_pos=sae.b_enc[pos_idx],
                theta_pos=theta_pos,
                ref_levels_p75_pos=ref_pos,
                w_pos=w_pos,
                neg_indices=neg_idx,
                W_enc_neg=sae.W_enc[neg_idx, :] if neg_idx.size > 0 else np.zeros((0, sae.d_model), dtype=np.float32),
                b_enc_neg=sae.b_enc[neg_idx] if neg_idx.size > 0 else np.zeros((0,), dtype=np.float32),
                theta_neg=theta_neg,
                ref_levels_p75_neg=ref_neg,
                w_neg=w_neg,
                apply_b_dec_to_input=bool(sae.apply_b_dec_to_input),
                b_dec=sae.b_dec.copy() if sae.apply_b_dec_to_input else None,
                bias=bias_val,
                temperature=temp_val,
                gate_deadzone=float(rec.gate_deadzone),
                skip_prefix_positions=int(rec.skip_prefix_positions),
                latest_turn_window_tokens=int(rec.latest_turn_window_tokens),
            )
            compiled_facets_map[rec.facet_id] = facet_obj

            # Compute compile audit metrics (with lexical A == 0 gate and raw sensor 01 diagnostic)
            def _eval_texts(txts: Sequence[str], apply_lexical_gate: bool = True) -> List[float]:
                out_g: List[float] = []
                for t in txts:
                    if apply_lexical_gate and not match_entity_aliases(
                        t, rec.anchor_aliases, ent_excludes
                    ):
                        out_g.append(0.0)
                        continue
                    _, pre_w = encoded_cache[(l_idx, t)]
                    pr_p = pre_w[:, pos_idx]
                    fp = np.maximum(pr_p, 0.0) * (pr_p > theta_pos).astype(np.float32)
                    ph_p = np.max(np.clip(fp / ref_pos, 0.0, 3.0), axis=0)
                    nt = 0.0
                    if neg_idx.size > 0:
                        pr_n = pre_w[:, neg_idx]
                        fn = np.maximum(pr_n, 0.0) * (pr_n > theta_neg).astype(np.float32)
                        ph_n = np.max(np.clip(fn / ref_neg, 0.0, 3.0), axis=0)
                        nt = float(ph_n @ w_neg)
                    u_v = float(ph_p @ w_pos - nt + bias_val)
                    sr = float(math.tanh(max(u_v, 0.0) / max(temp_val, 1e-4)))
                    out_g.append(sr if sr > float(rec.gate_deadzone) else 0.0)
                return out_g

            g_11 = _eval_texts(rec.train_11, apply_lexical_gate=True)
            g_10 = _eval_texts(rec.secular_10, apply_lexical_gate=True)
            g_01 = _eval_texts(rec.train_01, apply_lexical_gate=True)
            g_01_raw = _eval_texts(rec.train_01, apply_lexical_gate=False)
            g_00 = _eval_texts(rec.neutral_00, apply_lexical_gate=True)
            g_sib = _eval_texts(sib_11_texts_all, apply_lexical_gate=True)
            g_held = _eval_texts(rec.heldout_11, apply_lexical_gate=True)

            ent_core = compiled_entities[rec.entity_id].core_capsule
            formatted_single = capsule_prefix_template.format(
                body=f"{ent_core} {rec.capsule_text}"
            )
            single_tok_len = len(tokenizer.encode(formatted_single, add_special_tokens=False))
            report_facets[rec.facet_id] = {
                "facet_type": "type_ef",
                "src_layer": l_idx,
                "num_pos": int(pos_idx.size),
                "num_neg": int(neg_idx.size),
                "train_11_min_gate": min(g_11) if g_11 else 0.0,
                "train_11_mean_gate": float(np.mean(g_11)) if g_11 else 0.0,
                "heldout_11_mean_gate": float(np.mean(g_held)) if g_held else 0.0,
                "secular_10_max_gate": max(g_10) if g_10 else 0.0,
                "train_01_max_gate": max(g_01) if g_01 else 0.0,
                "raw_sensor_01_mean_gate": float(np.mean(g_01_raw)) if g_01_raw else 0.0,
                "neutral_00_max_gate": max(g_00) if g_00 else 0.0,
                "sibling_11_max_gate": max(g_sib) if g_sib else 0.0,
                "formatted_capsule_tokens": single_tok_len,
            }

    # Build Type-EE facets in recipe order
    for rec in ee_recipes:
        cap_ids = np.asarray(
            tokenizer.encode(rec.capsule_text, add_special_tokens=False), dtype=np.int32
        )
        compiled_facets_map[rec.facet_id] = ConceptFacetItem(
            facet_id=rec.facet_id,
            entity_id=rec.entity_id,
            facet_type="type_ee",
            anchor_aliases=rec.anchor_aliases,
            secondary_aliases=rec.secondary_aliases,
            stage_range=rec.stage_range,
            capsule_text=rec.capsule_text,
            capsule_token_ids=cap_ids,
            enabled=True,
            priority=rec.priority,
            src_layer=int(rec.src_layer),
            apply_b_dec_to_input=False,
        )
        ent_core = compiled_entities[rec.entity_id].core_capsule
        formatted_single = capsule_prefix_template.format(
            body=f"{ent_core} {rec.capsule_text}"
        )
        report_facets[rec.facet_id] = {
            "facet_type": "type_ee",
            "formatted_capsule_tokens": len(
                tokenizer.encode(formatted_single, add_special_tokens=False)
            ),
        }

    ordered_facets = [compiled_facets_map[rec.facet_id] for rec in recipes]
    cfg = FacetedConceptConfig(
        pack_id=pack_id,
        format_id=FACETED_CONCEPTS_FORMAT_ID,
        model_repo=model_repo,
        entities=compiled_entities,
        facets=ordered_facets,
        top_k=top_k,
        sibling_competition_ratio=sibling_competition_ratio,
        max_capsule_tokens=max_capsule_tokens,
        capsule_prefix_template=capsule_prefix_template,
        stage_shield_enabled=stage_shield_enabled,
        fade_start_step=fade_start_step,
        fade_biases=fade_biases,
        require_chat_turn=require_chat_turn,
        enforce_disjoint_siblings=True,
    )
    report: Dict[str, Any] = {
        "pack_id": pack_id,
        "num_entities": len(compiled_entities),
        "num_facets": len(ordered_facets),
        "facets": report_facets,
    }
    return cfg, report


__all__ = [
    "ConceptEntityCore",
    "ConceptFacetItem",
    "FACETED_CONCEPTS_FORMAT_ID",
    "FacetProbeRecipe",
    "FacetedConceptConfig",
    "VALID_FACET_TYPES",
    "compile_faceted_concept_pack",
    "fit_projected_ista_nonneg",
    "load_faceted_concepts_safetensors",
    "match_entity_aliases",
    "save_faceted_concepts_safetensors",
]
