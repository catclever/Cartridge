"""
Legacy v2.3 PoC Slot 4 Faceted Concept Runtime Probe Helpers (`pipeline/runtime/faceted_probe.py`).

Isolated cleanly out of `gearbox.py` / `base.py` so legacy `faceted_concept_pack_v1` (`Type-EF`
and `Type-EE`) runtime probing remains 100% supported without polluting Gearbox v2 or Concepts v2.
"""

from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from pipeline.libs.text_utils import match_entity_aliases
from pipeline.runtime.chat_window import (
    _find_latest_user_turn_bounds,
    extract_latest_user_probe_ids,
    extract_latest_user_text,
    find_assistant_header_index,
    has_chat_turn_marker,
    locate_latest_user_window,
    resolve_chat_role_token_ids,
)

if TYPE_CHECKING:
    from pipeline.miners.faceted_concepts import ConceptFacetItem, FacetedConceptConfig
    from pipeline.runtime.bundle_io import CartridgeRuntimeConfig


def default_faceted_concept_telemetry(enabled: bool = False) -> Dict[str, Any]:
    """Return canonical initial Cartridge v2.3 Slot 4 Faceted Concept telemetry dictionary."""
    return {
        "enabled": bool(enabled),
        "chat_turn_detected": False,
        "matched_entities": [],
        "type_ee_hits": [],
        "type_ef_scores": {},
        "winning_facets": [],
        "stage": None,
        "stage_blocked_facets": [],
        "stage_shield_applied": False,
        "capsule_active": False,
        "capsule_text": "",
        "capsule_num_tokens": 0,
        "capsule_kv_start": None,
        "capsule_kv_end": None,
        "fade_start_step": None,
        "fade_steps_applied": 0,
        "decode_step": 0,
        "last_fade_bias": 0.0,
        "short_circuited": False,
        "short_circuit_reason": "",
        "probe_forward_layers": [],
    }


def _make_faceted_concept_route_dict(
    *,
    enabled: bool,
    chat_turn_detected: bool = False,
    target_split_idx: Optional[int] = None,
    capsule_active: bool = False,
    capsule_text: str = "",
    capsule_token_ids: Optional[Sequence[int]] = None,
    matched_entities: Optional[Sequence[str]] = None,
    type_ee_hits: Optional[Sequence[str]] = None,
    type_ef_scores: Optional[Mapping[str, float]] = None,
    winning_facets: Optional[Sequence[str]] = None,
    stage: Optional[int] = None,
    stage_blocked_facets: Optional[Sequence[str]] = None,
    stage_shield_applied: bool = False,
    fade_start_step: Optional[int] = 64,
    fade_biases: Sequence[float] = (-2.0, -5.0, -10.0, -10000.0),
    short_circuited: bool = False,
    short_circuit_reason: str = "",
    probe_forward_layers: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    cap_ids = [int(t) for t in (capsule_token_ids or ())]
    m_ents = list(matched_entities or ())
    ee_hits = list(type_ee_hits or ())
    ef_scores = {str(k): float(v) for k, v in (type_ef_scores or {}).items()}
    winners = list(winning_facets or ())
    blocked = list(stage_blocked_facets or ())
    p_layers = [int(l) for l in (probe_forward_layers or ())]
    tel = default_faceted_concept_telemetry(enabled=enabled)
    tel["chat_turn_detected"] = bool(chat_turn_detected)
    tel["matched_entities"] = list(m_ents)
    tel["type_ee_hits"] = list(ee_hits)
    tel["type_ef_scores"] = dict(ef_scores)
    tel["winning_facets"] = list(winners)
    tel["stage"] = int(stage) if stage is not None else None
    tel["stage_blocked_facets"] = list(blocked)
    tel["stage_shield_applied"] = bool(stage_shield_applied)
    tel["capsule_active"] = bool(capsule_active)
    tel["capsule_text"] = str(capsule_text)
    tel["capsule_num_tokens"] = len(cap_ids)
    tel["fade_start_step"] = int(fade_start_step) if (enabled and fade_start_step is not None) else None
    tel["short_circuited"] = bool(short_circuited)
    tel["short_circuit_reason"] = str(short_circuit_reason)
    tel["probe_forward_layers"] = list(p_layers)
    return {
        "enabled": bool(enabled),
        "chat_turn_detected": bool(chat_turn_detected),
        "target_split_idx": target_split_idx,
        "capsule_active": bool(capsule_active),
        "capsule_text": str(capsule_text),
        "capsule_token_ids": cap_ids,
        "k_cap": len(cap_ids),
        "matched_entities": m_ents,
        "type_ee_hits": ee_hits,
        "type_ef_scores": ef_scores,
        "winning_facets": winners,
        "stage": int(stage) if stage is not None else None,
        "stage_blocked_facets": blocked,
        "stage_shield_applied": bool(stage_shield_applied),
        "fade_start_step": int(fade_start_step) if (enabled and fade_start_step is not None) else None,
        "fade_biases": tuple(float(b) for b in fade_biases),
        "short_circuited": bool(short_circuited),
        "short_circuit_reason": str(short_circuit_reason),
        "probe_forward_layers": p_layers,
        "telemetry": tel,
    }


def _decode_latest_user_text_from_ids(
    tokenizer: Optional[Any],
    ids_list: List[int],
    role_ids: Optional[Dict[str, Any]],
) -> str:
    if tokenizer is None or not hasattr(tokenizer, "decode"):
        return ""
    bounds = _find_latest_user_turn_bounds(ids_list, role_ids)
    user_ids_slice = ids_list[bounds[1] : bounds[2]] if bounds is not None else ids_list
    try:
        return str(tokenizer.decode(user_ids_slice, skip_special_tokens=True) or "")
    except Exception:
        return ""


def prepare_faceted_concept_probe_context(
    tokenizer: Optional[Any],
    token_ids: Sequence[int],
    config: "CartridgeRuntimeConfig",
    *,
    prompt_text: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """
    Perform latest-turn entity lexical gating (`A == 0` -> O(1) short-circuit with 0 forward passes)
    and zero-matrix `Type-EE` evaluation prior to any `Type-EF` hidden-state probe pass.
    """
    pack = config.faceted_concepts
    if pack is None or not config.faceted_concepts_enabled:
        return None, _make_faceted_concept_route_dict(
            enabled=False,
            short_circuited=True,
            short_circuit_reason="concepts_disabled",
        )

    ids_list = [int(t) for t in token_ids]
    role_ids = resolve_chat_role_token_ids(tokenizer)
    split_idx = find_assistant_header_index(ids_list, role_ids)
    chat_detected = (split_idx is not None) or has_chat_turn_marker(ids_list, role_ids)
    eff_stage = config.concept_stage

    if len(ids_list) <= 1:
        return None, _make_faceted_concept_route_dict(
            enabled=True,
            chat_turn_detected=chat_detected,
            stage=eff_stage,
            fade_start_step=pack.fade_start_step,
            fade_biases=pack.fade_biases,
            short_circuited=True,
            short_circuit_reason="empty_or_single_token",
        )

    if pack.require_chat_turn and split_idx is None:
        return None, _make_faceted_concept_route_dict(
            enabled=True,
            chat_turn_detected=chat_detected,
            stage=eff_stage,
            fade_start_step=pack.fade_start_step,
            fade_biases=pack.fade_biases,
            short_circuited=True,
            short_circuit_reason="missing_assistant_header",
        )

    if prompt_text is not None:
        user_text = extract_latest_user_text(prompt_text)
    else:
        user_text = _decode_latest_user_text_from_ids(tokenizer, ids_list, role_ids)

    matched_entities: List[str] = []
    for eid, ent in pack.entities.items():
        if match_entity_aliases(user_text, ent.anchor_aliases, ent.exclude_aliases):
            matched_entities.append(eid)
            continue
        for fac in pack.facets:
            if (
                fac.enabled
                and fac.entity_id == eid
                and match_entity_aliases(user_text, fac.anchor_aliases, ent.exclude_aliases)
            ):
                matched_entities.append(eid)
                break

    if not matched_entities:
        return None, _make_faceted_concept_route_dict(
            enabled=True,
            chat_turn_detected=chat_detected,
            target_split_idx=split_idx,
            stage=eff_stage,
            fade_start_step=pack.fade_start_step,
            fade_biases=pack.fade_biases,
            short_circuited=True,
            short_circuit_reason="no_entity_match",
        )

    matched_set = set(matched_entities)
    ee_candidates: List["ConceptFacetItem"] = []
    ef_candidates: List["ConceptFacetItem"] = []
    for fac in pack.facets:
        if not fac.enabled or fac.entity_id not in matched_set:
            continue
        ent = pack.entities[fac.entity_id]
        if not match_entity_aliases(user_text, fac.anchor_aliases, ent.exclude_aliases):
            continue
        if fac.facet_type == "type_ee":
            if match_entity_aliases(user_text, fac.secondary_aliases, ent.exclude_aliases):
                ee_candidates.append(fac)
        elif fac.facet_type == "type_ef":
            ef_candidates.append(fac)

    probe_ids = extract_latest_user_probe_ids(ids_list, role_ids) or ids_list
    required_layers = sorted({int(f.src_layer) for f in ef_candidates})
    ctx: Dict[str, Any] = {
        "pack": pack,
        "user_text": user_text,
        "probe_ids": probe_ids,
        "role_ids": role_ids,
        "split_idx": split_idx,
        "chat_detected": chat_detected,
        "matched_entities": matched_entities,
        "ee_candidates": ee_candidates,
        "ef_candidates": ef_candidates,
        "required_layers": required_layers,
    }
    if not ef_candidates:
        return None, finalize_faceted_concept_route(
            ctx, {}, config, tokenizer=tokenizer
        )
    return ctx, {}


def finalize_faceted_concept_route(
    probe_ctx: Dict[str, Any],
    hidden_by_layer: Mapping[int, np.ndarray],
    config: "CartridgeRuntimeConfig",
    *,
    tokenizer: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Score `Type-EF` facets across `hidden_by_layer`, apply `stage_range` locking + lateral
    competition + `top_k` arbitration, and format/tokenize the ephemeral micro-capsule.
    """
    pack: "FacetedConceptConfig" = probe_ctx["pack"]
    role_ids: Dict[str, Any] = probe_ctx["role_ids"]
    probe_ids: List[int] = probe_ctx["probe_ids"]
    split_idx: Optional[int] = probe_ctx["split_idx"]
    eff_stage = config.concept_stage
    eff_top_k = (
        int(config.concept_top_k_override)
        if config.concept_top_k_override is not None
        else int(pack.top_k)
    )

    merged_special: Set[int] = set(config.special_token_ids)
    merged_special.update(role_ids.get("special_ids") or set())

    type_ef_scores: Dict[str, float] = {}
    stage_blocked_facets: List[str] = []
    active_ef: List[Tuple["ConceptFacetItem", float]] = []

    for fac in probe_ctx["ef_candidates"]:
        h_layer = hidden_by_layer.get(int(fac.src_layer))
        raw_gate = 0.0
        if h_layer is not None:
            h_arr = np.asarray(h_layer, dtype=np.float32)
            if h_arr.ndim == 3:
                h_arr = h_arr[0]
            if h_arr.ndim == 2 and h_arr.shape[0] > 0:
                _, _, win_mask = locate_latest_user_window(
                    probe_ids,
                    seq_len=h_arr.shape[0],
                    latest_turn_window_tokens=fac.latest_turn_window_tokens,
                    skip_prefix_positions=fac.skip_prefix_positions,
                    role_ids=role_ids,
                    special_token_ids=merged_special,
                )
                if np.any(win_mask):
                    raw_gate, _ = fac.score_hidden_window(h_arr[win_mask])
        type_ef_scores[fac.facet_id] = float(raw_gate)
        if raw_gate > 0.0:
            if fac.matches_stage(eff_stage):
                active_ef.append((fac, float(raw_gate)))
            elif eff_stage is not None and int(eff_stage) < int(fac.stage_range[0]):
                stage_blocked_facets.append(fac.facet_id)

    type_ee_hits: List[str] = []
    active_ee: List["ConceptFacetItem"] = []
    for fac in probe_ctx["ee_candidates"]:
        if fac.matches_stage(eff_stage):
            type_ee_hits.append(fac.facet_id)
            active_ee.append(fac)
        elif eff_stage is not None and int(eff_stage) < int(fac.stage_range[0]):
            stage_blocked_facets.append(fac.facet_id)

    comp_ef: List[Tuple["ConceptFacetItem", float]] = []
    if active_ef:
        max_ef = max(g for _, g in active_ef)
        comp_ef = [
            (f, g) for f, g in active_ef if g >= pack.sibling_competition_ratio * max_ef
        ]
        comp_ef.sort(key=lambda item: (item[1], item[0].priority, item[0].facet_id), reverse=True)

    active_ee.sort(key=lambda f: (f.priority, f.facet_id), reverse=True)
    ordered_candidates: List["ConceptFacetItem"] = list(active_ee) + [f for f, _ in comp_ef]

    def _encode_text(txt: str) -> List[int]:
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            return [int(t) for t in tokenizer.encode(txt, add_special_tokens=False)]
        return []

    shield_needed = bool(
        pack.stage_shield_enabled and eff_stage is not None and len(stage_blocked_facets) > 0
    )
    shield_str = (
        f"当前仅至第{int(eff_stage)}阶段，后续未发生，勿剧透未来结局。" if shield_needed else ""
    )

    winners: List["ConceptFacetItem"] = []
    capsule_text = ""
    capsule_token_ids: List[int] = []
    stage_shield_applied = False

    if ordered_candidates:
        selected: List["ConceptFacetItem"] = []
        for cand in ordered_candidates:
            if len(selected) >= eff_top_k:
                break
            trial = selected + [cand]
            seen_ents: List[str] = []
            for item in trial:
                if item.entity_id not in seen_ents:
                    seen_ents.append(item.entity_id)
            body_parts = [pack.entities[eid].core_capsule for eid in seen_ents]
            body_parts.extend(item.capsule_text for item in trial)
            if shield_str:
                body_parts.append(shield_str)
            trial_text = pack.capsule_prefix_template.format(body=" ".join(body_parts))
            trial_ids = _encode_text(trial_text)
            if selected and trial_ids and len(trial_ids) > pack.max_capsule_tokens:
                continue
            selected = trial

        winners = selected or [ordered_candidates[0]]
        seen_ents = []
        for item in winners:
            if item.entity_id not in seen_ents:
                seen_ents.append(item.entity_id)
        body_parts = [pack.entities[eid].core_capsule for eid in seen_ents]
        body_parts.extend(item.capsule_text for item in winners)
        if shield_str:
            body_parts.append(shield_str)
            stage_shield_applied = True
        capsule_text = pack.capsule_prefix_template.format(body=" ".join(body_parts))
        capsule_token_ids = _encode_text(capsule_text)
        if not capsule_token_ids:
            # Fallback to pre-tokenized cached arrays when tokenizer is omitted in unit tests
            fallback_ids: List[int] = []
            for eid in seen_ents:
                ct = pack.entities[eid].core_token_ids
                if ct is not None:
                    fallback_ids.extend(int(t) for t in ct.tolist())
            for item in winners:
                if item.capsule_token_ids is not None:
                    fallback_ids.extend(int(t) for t in item.capsule_token_ids.tolist())
            capsule_token_ids = fallback_ids
        if len(capsule_token_ids) > pack.max_capsule_tokens:
            capsule_token_ids = capsule_token_ids[: pack.max_capsule_tokens]
    elif shield_needed:
        ent_id = probe_ctx["matched_entities"][0]
        body_parts = [pack.entities[ent_id].core_capsule, shield_str]
        capsule_text = pack.capsule_prefix_template.format(body=" ".join(body_parts))
        capsule_token_ids = _encode_text(capsule_text)
        if not capsule_token_ids and pack.entities[ent_id].core_token_ids is not None:
            capsule_token_ids = [int(t) for t in pack.entities[ent_id].core_token_ids.tolist()]
        if len(capsule_token_ids) > pack.max_capsule_tokens:
            capsule_token_ids = capsule_token_ids[: pack.max_capsule_tokens]
        stage_shield_applied = bool(len(capsule_token_ids) > 0)

    capsule_active = bool(len(capsule_token_ids) > 0 and split_idx is not None)
    short_circuited = not capsule_active
    short_reason = (
        ""
        if capsule_active
        else ("stage_blocked_all" if stage_blocked_facets else "zero_facet_gate")
    )

    return _make_faceted_concept_route_dict(
        enabled=True,
        chat_turn_detected=probe_ctx["chat_detected"],
        target_split_idx=split_idx,
        capsule_active=capsule_active,
        capsule_text=capsule_text if capsule_active else "",
        capsule_token_ids=capsule_token_ids if capsule_active else (),
        matched_entities=probe_ctx["matched_entities"],
        type_ee_hits=type_ee_hits,
        type_ef_scores=type_ef_scores,
        winning_facets=[f.facet_id for f in winners],
        stage=eff_stage,
        stage_blocked_facets=stage_blocked_facets,
        stage_shield_applied=stage_shield_applied if capsule_active else False,
        fade_start_step=pack.fade_start_step,
        fade_biases=pack.fade_biases,
        short_circuited=short_circuited,
        short_circuit_reason=short_reason,
        probe_forward_layers=probe_ctx.get("required_layers") or (),
    )


__all__ = [
    "default_faceted_concept_telemetry",
    "finalize_faceted_concept_route",
    "prepare_faceted_concept_probe_context",
]
