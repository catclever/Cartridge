"""
Book-Level 4-Slot Soul Cartridge v2.1 (Scheme A) Assembler (`pipeline/soul_assembler.py`).

Provides clean, off-the-shelf `PretrainedSAE` mining and assembly utilities:
  1. `find_entity_contaminated_features`: token-level top-k entity-name contamination
     blacklisting (removes proper-noun / protagonist leakage before slicing).
  2. `mine_pp_msae_style_slice`: strict `B_delta [d_content, d_sae)` style feature miner.
  3. `mine_bidirectional_slot_slice`: bidirectional (`pos` boost + `neg` suppression)
     `B_content [0, d_content)` miner for `cognition`, `concept`, and `logic` slots with
     optional False Free Will v2 `q85_neutral` & `sensitivity_G` calibration.
  4. `assemble_v2_1_soul_cartridge`: exports self-contained `.safetensors`, `manifest.json`
     (`version: "2.0"`, static default `plasticity.auto_trigger=False`), and
     `assembly_report.json`, verified via `load_cartridge_bundle`.
"""

import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from pipeline.backends.base import (
    LayerActivationItem,
    load_cartridge_bundle,
    validate_clamp_mode,
)
from pipeline.libs.sae_loader import (
    PretrainedSAE,
    calibrate_neutral_q85_and_sensitivity_G,
    save_sae_slice_safetensors,
)

_B_CONTENT_GUARDED_ROLES = frozenset({"cognition", "concept", "logic", "worldview", "mood"})


def _select_partition_range(
    sae: PretrainedSAE,
    *,
    role: str,
) -> Tuple[int, int, str]:
    """Return `(start_idx, end_idx, partition_name)` enforcing Scheme A partition safety."""
    role_norm = (role or "style").strip().lower()
    if 0 < sae.d_content < sae.d_sae:
        if role_norm in ("style", "thought"):
            return int(sae.d_content), int(sae.d_sae), "B_delta"
        if role_norm in _B_CONTENT_GUARDED_ROLES:
            return 0, int(sae.d_content), "B_content"
    return 0, int(sae.d_sae), "full"


def _resolve_partition_thresholds(
    sae: PretrainedSAE,
    f_combined: np.ndarray,
    start_idx: int,
    end_idx: int,
) -> np.ndarray:
    """Resolve JumpReLU native thresholds or empirical TopK thresholds for `[start_idx, end_idx)`."""
    if sae.threshold is not None:
        return sae.threshold[start_idx:end_idx].astype(np.float32).copy()
    return sae.calibrate_empirical_thresholds(
        f_combined,
        np.arange(start_idx, end_idx, dtype=np.int64),
        quantile=0.05,
    )


def _rank_select_candidates(
    scores: np.ndarray,
    diff: np.ndarray,
    strict_mask: np.ndarray,
    pre_diff: np.ndarray,
    forbidden_local: Set[int],
    n_target: int,
    start_idx: int,
) -> Tuple[List[int], int]:
    """Select up to `n_target` global feature indices respecting strict/backfill/fallback tiers."""
    if n_target <= 0:
        return [], 0

    n_pool = scores.shape[0]
    allowed_mask = np.ones(n_pool, dtype=bool)
    for loc_i in forbidden_local:
        if 0 <= loc_i < n_pool:
            allowed_mask[loc_i] = False

    chosen_local: List[int] = []
    chosen_set: Set[int] = set()

    strict_cands = np.flatnonzero(strict_mask & allowed_mask)
    if strict_cands.size > 0:
        order = strict_cands[np.argsort(-scores[strict_cands], kind="stable")]
        for loc_i in order[:n_target].tolist():
            loc_int = int(loc_i)
            chosen_local.append(loc_int)
            chosen_set.add(loc_int)
    num_strict = len(chosen_local)

    if len(chosen_local) < n_target:
        backfill_mask = (diff > 0.0) & allowed_mask & (~strict_mask)
        backfill_cands = np.flatnonzero(backfill_mask)
        if backfill_cands.size > 0:
            order = backfill_cands[np.argsort(-scores[backfill_cands], kind="stable")]
            for loc_i in order.tolist():
                loc_int = int(loc_i)
                if loc_int not in chosen_set:
                    chosen_local.append(loc_int)
                    chosen_set.add(loc_int)
                    if len(chosen_local) >= n_target:
                        break

    if not chosen_local:
        allowed_cands = np.flatnonzero(allowed_mask)
        if allowed_cands.size > 0:
            order = allowed_cands[np.argsort(-pre_diff[allowed_cands], kind="stable")]
            for loc_i in order[:n_target].tolist():
                chosen_local.append(int(loc_i))

    return [start_idx + loc_i for loc_i in chosen_local], num_strict


def find_entity_contaminated_features(
    sae: PretrainedSAE,
    activation_items: Sequence[LayerActivationItem],
    tokenizer: Any,
    banned_substrings: Sequence[str],
    *,
    skip_prefix: int = 2,
    top_k_tokens: int = 12,
    max_entity_hit_ratio: float = 0.30,
    partition_range: Optional[Tuple[int, int]] = None,
) -> Set[int]:
    """
    Identify SAE feature indices whose top-k firing tokens disproportionately match
    `banned_substrings` (e.g., proper nouns / character names), returning a blacklist `Set[int]`.
    """
    banned = [str(s).strip().lower() for s in banned_substrings if str(s).strip()]
    if not banned or not activation_items:
        return set()

    if partition_range is not None:
        p_start = max(0, int(partition_range[0]))
        p_end = min(int(sae.d_sae), int(partition_range[1]))
    else:
        p_start, p_end = 0, int(sae.d_sae)
    if p_start >= p_end:
        return set()

    k_top = max(1, int(top_k_tokens))
    n_skip = max(0, int(skip_prefix))
    tok_hit_cache: Dict[int, bool] = {}

    def _is_entity_token(tid: int) -> bool:
        if tid in tok_hit_cache:
            return tok_hit_cache[tid]
        try:
            decoded = tokenizer.decode([int(tid)], skip_special_tokens=True)
        except TypeError:
            decoded = tokenizer.decode([int(tid)])
        norm = str(decoded or "").strip().lower()
        hit = bool(norm) and any(b in norm for b in banned)
        tok_hit_cache[tid] = hit
        return hit

    f_chunks: List[np.ndarray] = []
    hit_chunks: List[np.ndarray] = []

    for item in activation_items:
        h = np.asarray(item.hidden_states, dtype=np.float32)
        tids = list(item.token_ids)
        n_valid = min(int(h.shape[0]), len(tids))
        if n_valid <= n_skip:
            continue
        h_sub = h[n_skip:n_valid]
        tid_sub = tids[n_skip:n_valid]
        if h_sub.shape[0] == 0:
            continue

        f_item = sae.encode(h_sub, return_pre_acts=False, return_numpy=True)
        f_chunks.append(f_item[:, p_start:p_end])
        hit_chunks.append(np.asarray([_is_entity_token(int(t)) for t in tid_sub], dtype=bool))

    if not f_chunks:
        return set()

    f_sub = np.concatenate(f_chunks, axis=0)
    is_entity_tok = np.concatenate(hit_chunks, axis=0)
    if not np.any(is_entity_tok):
        return set()

    # Fast exact pre-filter: only features firing at least once on an entity token can exceed 0.0
    cand_local = np.flatnonzero(np.any(f_sub[is_entity_tok] > 1e-6, axis=0))
    contaminated: Set[int] = set()
    for loc_j in cand_local.tolist():
        col = f_sub[:, loc_j]
        active_idx = np.flatnonzero(col > 1e-6)
        if active_idx.size == 0:
            continue
        if active_idx.size > k_top:
            vals = col[active_idx]
            part = np.argpartition(vals, vals.size - k_top)[-k_top:]
            top_tok_idx = active_idx[part]
        else:
            top_tok_idx = active_idx
        hit_ratio = float(np.mean(is_entity_tok[top_tok_idx]))
        if hit_ratio > float(max_entity_hit_ratio):
            contaminated.add(p_start + int(loc_j))

    return contaminated


def mine_pp_msae_style_slice(
    sae: PretrainedSAE,
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    *,
    num_features: int = 20,
    band_sigma: float = 1.0,
    min_pos_rate: float = 0.02,
    max_neg_rate: float = 0.30,
    forbidden_indices: Optional[Iterable[int]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Mine a single-polarity `Style` / `Thought` SAE slice restricted strictly to `PP-MSAE`
    `B_delta [sae.d_content, sae.d_sae)` when `0 < sae.d_content < sae.d_sae`.
    """
    pos_arr = np.asarray(pos_acts, dtype=np.float32)
    neg_arr = np.asarray(neg_acts, dtype=np.float32)
    if pos_arr.ndim < 2 or pos_arr.shape[-1] != sae.d_model:
        raise ValueError(f"Expected pos_acts (..., {sae.d_model}), got {pos_arr.shape}")
    if neg_arr.ndim < 2 or neg_arr.shape[-1] != sae.d_model:
        raise ValueError(f"Expected neg_acts (..., {sae.d_model}), got {neg_arr.shape}")

    pos_2d = pos_arr.reshape(-1, sae.d_model)
    neg_2d = neg_arr.reshape(-1, sae.d_model)
    if pos_2d.shape[0] == 0 or neg_2d.shape[0] == 0:
        raise ValueError("pos_acts and neg_acts must contain at least one token activation.")

    start_idx, end_idx, partition_name = _select_partition_range(sae, role="style")
    forb_local = {
        int(i) - start_idx
        for i in (forbidden_indices or ())
        if start_idx <= int(i) < end_idx
    }

    f_pos, pre_pos = sae.encode(pos_2d, return_pre_acts=True, return_numpy=True)
    f_neg, pre_neg = sae.encode(neg_2d, return_pre_acts=True, return_numpy=True)
    theta_full = _resolve_partition_thresholds(
        sae, np.concatenate([f_pos, f_neg], axis=0), start_idx, end_idx
    )

    pre_p_sub = pre_pos[:, start_idx:end_idx]
    pre_n_sub = pre_neg[:, start_idx:end_idx]
    fp = np.maximum(pre_p_sub, 0.0) * (pre_p_sub > theta_full[None, :]).astype(np.float32)
    fn = np.maximum(pre_n_sub, 0.0) * (pre_n_sub > theta_full[None, :]).astype(np.float32)

    mean_fp = np.mean(fp, axis=0)
    mean_fn = np.mean(fn, axis=0)
    std_fn = np.std(fn, axis=0)
    pos_rate = np.mean(fp > 1e-6, axis=0)
    neg_rate = np.mean(fn > 1e-6, axis=0)
    selectivity = (pos_rate + 1e-4) / (neg_rate + 1e-4)
    diff = mean_fp - mean_fn
    scores = (diff / (std_fn + 1e-6)) * np.log1p(selectivity)
    pre_diff = np.mean(pre_p_sub, axis=0) - np.mean(pre_n_sub, axis=0)

    n_target = max(0, min(int(num_features), end_idx - start_idx - len(forb_local)))
    strict_mask = (
        (diff > 0.0)
        & (pos_rate >= float(min_pos_rate))
        & (neg_rate <= float(max_neg_rate))
    )
    selected_global, num_strict = _rank_select_candidates(
        scores=scores,
        diff=diff,
        strict_mask=strict_mask,
        pre_diff=pre_diff,
        forbidden_local=forb_local,
        n_target=n_target,
        start_idx=start_idx,
    )
    if not selected_global:
        raise ValueError("No eligible style features found after applying partition and blacklist.")

    sel_local = np.asarray([gid - start_idx for gid in selected_global], dtype=np.int64)
    target_levels = np.zeros(len(selected_global), dtype=np.float32)
    for out_i, loc_id in enumerate(sel_local):
        col = fp[:, loc_id]
        active_vals = col[col > 1e-6]
        if active_vals.size > 0:
            target_levels[out_i] = float(np.quantile(active_vals, 0.75))
        else:
            target_levels[out_i] = max(float(mean_fp[loc_id]), 0.5)

    bw_slice = sae.calibrate_band_widths(
        pre_neg,
        np.asarray(selected_global, dtype=np.int64),
        band_sigma=float(band_sigma),
    )

    slice_tensors = sae.slice_subdictionary(
        feature_indices=selected_global,
        target_levels=target_levels,
        empirical_thresholds=theta_full[sel_local],
        band_width_slice=bw_slice,
        dtype="float32",
        scale_stats_by_dec_norm=True,
    )

    report: Dict[str, Any] = {
        "role": "style",
        "partition": partition_name,
        "partition_range": [int(start_idx), int(end_idx)],
        "d_sae": int(sae.d_sae),
        "d_content": int(sae.d_content),
        "apply_b_dec_to_input": bool(sae.apply_b_dec_to_input),
        "num_selected": len(selected_global),
        "num_strict": int(num_strict),
        "num_forbidden_excluded": len(forb_local),
        "feature_indices": [int(i) for i in selected_global],
        "target_levels_unit": [float(v) for v in slice_tensors["target_levels"].tolist()],
        "band_width_unit": [float(v) for v in slice_tensors["band_width_slice"].tolist()],
    }
    return slice_tensors, report


def mine_bidirectional_slot_slice(
    sae: PretrainedSAE,
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    neutral_acts: Optional[np.ndarray] = None,
    *,
    layer: int,
    role: str,
    num_pos: int = 12,
    num_neg: int = 8,
    band_sigma: float = 1.0,
    include_sensitivity_G: bool = False,
    neutral_quantile: float = 0.85,
    min_pos_rate: float = 0.03,
    max_neg_rate: float = 0.25,
    forbidden_indices: Optional[Iterable[int]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Mine a bidirectional (`pos` boost + `neg` suppression) SAE slice for `cognition`, `concept`,
    or `logic`, strictly enforcing `B_content [0, sae.d_content)` when `0 < sae.d_content < sae.d_sae`.
    """
    pos_arr = np.asarray(pos_acts, dtype=np.float32)
    neg_arr = np.asarray(neg_acts, dtype=np.float32)
    if pos_arr.ndim < 2 or pos_arr.shape[-1] != sae.d_model:
        raise ValueError(f"Expected pos_acts (..., {sae.d_model}), got {pos_arr.shape}")
    if neg_arr.ndim < 2 or neg_arr.shape[-1] != sae.d_model:
        raise ValueError(f"Expected neg_acts (..., {sae.d_model}), got {neg_arr.shape}")

    pos_2d = pos_arr.reshape(-1, sae.d_model)
    neg_2d = neg_arr.reshape(-1, sae.d_model)
    if pos_2d.shape[0] == 0 or neg_2d.shape[0] == 0:
        raise ValueError("pos_acts and neg_acts must contain at least one token activation.")

    role_norm = (role or "cognition").strip().lower()
    start_idx, end_idx, partition_name = _select_partition_range(sae, role=role_norm)
    forb_local = {
        int(i) - start_idx
        for i in (forbidden_indices or ())
        if start_idx <= int(i) < end_idx
    }

    f_pos, pre_pos = sae.encode(pos_2d, return_pre_acts=True, return_numpy=True)
    f_neg, pre_neg = sae.encode(neg_2d, return_pre_acts=True, return_numpy=True)
    theta_full = _resolve_partition_thresholds(
        sae, np.concatenate([f_pos, f_neg], axis=0), start_idx, end_idx
    )

    pre_p_sub = pre_pos[:, start_idx:end_idx]
    pre_n_sub = pre_neg[:, start_idx:end_idx]
    fp = np.maximum(pre_p_sub, 0.0) * (pre_p_sub > theta_full[None, :]).astype(np.float32)
    fn = np.maximum(pre_n_sub, 0.0) * (pre_n_sub > theta_full[None, :]).astype(np.float32)

    mean_fp = np.mean(fp, axis=0)
    mean_fn = np.mean(fn, axis=0)
    std_fn = np.std(fn, axis=0)
    std_fp = np.std(fp, axis=0)
    pos_rate = np.mean(fp > 1e-6, axis=0)
    neg_rate = np.mean(fn > 1e-6, axis=0)

    # Positive boost candidates (pos > neg)
    pos_sel = (pos_rate + 1e-4) / (neg_rate + 1e-4)
    pos_diff = mean_fp - mean_fn
    pos_scores = (pos_diff / (std_fn + 1e-6)) * np.log1p(pos_sel)
    pos_pre_diff = np.mean(pre_p_sub, axis=0) - np.mean(pre_n_sub, axis=0)

    pool_avail = max(0, end_idx - start_idx - len(forb_local))
    n_pos_target = max(0, min(int(num_pos), pool_avail))
    pos_strict_mask = (
        (pos_diff > 0.0)
        & (pos_rate >= float(min_pos_rate))
        & (neg_rate <= float(max_neg_rate))
    )
    pos_indices_list, num_strict_pos = _rank_select_candidates(
        scores=pos_scores,
        diff=pos_diff,
        strict_mask=pos_strict_mask,
        pre_diff=pos_pre_diff,
        forbidden_local=forb_local,
        n_target=n_pos_target,
        start_idx=start_idx,
    )

    # Negative suppression candidates (neg > pos), excluding chosen pos & forbidden indices
    pos_local_set = {gid - start_idx for gid in pos_indices_list}
    forb_for_neg = forb_local | pos_local_set
    n_neg_target = max(0, min(int(num_neg), max(0, end_idx - start_idx - len(forb_for_neg))))
    neg_indices_list: List[int] = []
    num_strict_neg = 0
    if n_neg_target > 0:
        neg_sel = (neg_rate + 1e-4) / (pos_rate + 1e-4)
        neg_diff = mean_fn - mean_fp
        neg_scores = (neg_diff / (std_fp + 1e-6)) * np.log1p(neg_sel)
        neg_pre_diff = -pos_pre_diff
        neg_strict_mask = (
            (neg_diff > 0.0)
            & (neg_rate >= float(min_pos_rate))
            & (pos_rate <= float(max_neg_rate))
        )
        neg_indices_list, num_strict_neg = _rank_select_candidates(
            scores=neg_scores,
            diff=neg_diff,
            strict_mask=neg_strict_mask,
            pre_diff=neg_pre_diff,
            forbidden_local=forb_for_neg,
            n_target=n_neg_target,
            start_idx=start_idx,
        )

    if not pos_indices_list and not neg_indices_list:
        raise ValueError(
            "mine_bidirectional_slot_slice requires num_pos > 0 or num_neg > 0 with eligible features."
        )

    pos_idx_arr = np.asarray(pos_indices_list, dtype=np.int64)
    pos_loc_arr = np.asarray([gid - start_idx for gid in pos_indices_list], dtype=np.int64)
    target_levels_pos = np.zeros(len(pos_indices_list), dtype=np.float32)
    for out_i, loc_id in enumerate(pos_loc_arr):
        col = fp[:, loc_id]
        active_vals = col[col > 1e-6]
        if active_vals.size > 0:
            target_levels_pos[out_i] = max(float(np.quantile(active_vals, 0.75)), 0.25)
        else:
            target_levels_pos[out_i] = max(float(mean_fp[loc_id]), 0.25)

    q85_neu: Optional[np.ndarray] = None
    G_pos: Optional[np.ndarray] = None
    if len(pos_indices_list) > 0:
        band_width_pos: Optional[np.ndarray] = sae.calibrate_band_widths(
            pre_pos, pos_idx_arr, band_sigma=float(band_sigma)
        )
        emp_theta_pos: Optional[np.ndarray] = theta_full[pos_loc_arr]
        if include_sensitivity_G and neutral_acts is not None:
            neu_arr = np.asarray(neutral_acts, dtype=np.float32).reshape(-1, sae.d_model)
            if neu_arr.shape[0] > 0:
                _, pre_neu = sae.encode(neu_arr, return_pre_acts=True, return_numpy=True)
                q85_neu, G_pos = calibrate_neutral_q85_and_sensitivity_G(
                    pre_neu,
                    pos_idx_arr,
                    theta_full[pos_loc_arr],
                    quantile=float(neutral_quantile),
                )
    else:
        band_width_pos = None
        emp_theta_pos = None

    if len(neg_indices_list) > 0:
        neg_idx_arr = np.asarray(neg_indices_list, dtype=np.int64)
        neg_loc_arr = np.asarray([gid - start_idx for gid in neg_indices_list], dtype=np.int64)
        band_width_neg: Optional[np.ndarray] = sae.calibrate_band_widths(
            pre_neg, neg_idx_arr, band_sigma=float(band_sigma)
        )
        emp_theta_neg: Optional[np.ndarray] = theta_full[neg_loc_arr]
    else:
        band_width_neg = None
        emp_theta_neg = None

    slice_tensors = sae.slice_bidirectional_subdictionary(
        pos_indices=pos_indices_list,
        target_levels_pos=target_levels_pos,
        neg_indices=neg_indices_list if neg_indices_list else None,
        empirical_thresholds_pos=emp_theta_pos,
        empirical_thresholds_neg=emp_theta_neg,
        band_width_pos=band_width_pos,
        band_width_neg=band_width_neg,
        role=role_norm,
        dtype="float32",
        scale_stats_by_dec_norm=True,
        sensitivity_G_pos=G_pos,
        q85_neutral_pos=q85_neu,
    )

    report: Dict[str, Any] = {
        "layer": int(layer),
        "role": role_norm,
        "partition": partition_name,
        "partition_range": [int(start_idx), int(end_idx)],
        "d_sae": int(sae.d_sae),
        "d_content": int(sae.d_content),
        "apply_b_dec_to_input": bool(sae.apply_b_dec_to_input),
        "num_pos_selected": len(pos_indices_list),
        "num_strict_pos": int(num_strict_pos),
        "num_neg_selected": len(neg_indices_list),
        "num_strict_neg": int(num_strict_neg),
        "num_forbidden_excluded": len(forb_local),
        "has_sensitivity_G": bool(G_pos is not None),
        "pos_indices": [int(i) for i in pos_indices_list],
        "neg_indices": [int(i) for i in neg_indices_list],
    }
    return slice_tensors, report


def assemble_v2_1_soul_cartridge(
    output_dir: str,
    *,
    name: str,
    base_model: str = "Qwen/Qwen3-8B",
    style_slices: Optional[Dict[int, Dict[str, np.ndarray]]] = None,
    style_layer_roles: Optional[Dict[int, str]] = None,
    cognition_slices: Optional[Dict[int, Dict[str, np.ndarray]]] = None,
    concept_slices: Optional[Dict[int, Dict[str, np.ndarray]]] = None,
    logic_slices: Optional[Dict[int, Dict[str, np.ndarray]]] = None,
    apply_b_dec_by_section: Optional[Dict[str, bool]] = None,
    clamp_mode: str = "group_b_threshold_band",
    style_alpha: float = 0.85,
    style_max_ratio: float = 0.14,
    cognition_alpha_pos: float = 2.2,
    cognition_alpha_neg: float = 1.0,
    cognition_max_ratio: float = 0.14,
    concept_alpha: float = 1.2,
    concept_max_ratio: float = 0.10,
    logic_alpha_pos: float = 1.4,
    logic_alpha_neg: float = 0.9,
    logic_max_ratio: float = 0.10,
    max_delta_ratio_by_layer: Optional[Dict[int, float]] = None,
    extra_report: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Assemble and write a complete 4-slot v2.1 Book-Soul Cartridge bundle (`manifest.json`,
    per-slot `.safetensors` slices, and `assembly_report.json`), verifying via `load_cartridge_bundle`.
    """
    valid_mode = validate_clamp_mode(clamp_mode, allow_legacy_v2_0=False)
    os.makedirs(output_dir, exist_ok=True)
    b_dec_map = apply_b_dec_by_section or {}
    role_map = style_layer_roles or {}

    manifest: Dict[str, Any] = {
        "version": "2.0",
        "name": str(name),
        "base_model": str(base_model),
        "skip_prefix_positions": 2,
        "plasticity": {
            "gamma": 0.70,
            "initial_warmth": 0.0,
            "auto_trigger": False,
        },
    }
    if max_delta_ratio_by_layer:
        manifest["max_delta_ratio_by_layer"] = {
            str(int(k)): float(v) for k, v in sorted(max_delta_ratio_by_layer.items())
        }

    saved_files_summary: Dict[str, Dict[str, str]] = {}

    if style_slices:
        s_files: Dict[str, str] = {}
        s_roles: Dict[str, str] = {}
        s_a_pos: Dict[str, float] = {}
        s_max_r: Dict[str, float] = {}
        for l_idx in sorted(style_slices.keys()):
            role_l = str(role_map.get(l_idx, "style")).strip().lower()
            fname = f"{role_l}_L{int(l_idx)}_sae_slice.safetensors"
            save_sae_slice_safetensors(os.path.join(output_dir, fname), style_slices[l_idx])
            key = str(int(l_idx))
            s_files[key] = fname
            s_roles[key] = role_l
            s_a_pos[key] = float(style_alpha)
            s_max_r[key] = float(style_max_ratio)
        manifest["style"] = {
            "type": "sae_soft_clamp",
            "layers": sorted(int(k) for k in style_slices.keys()),
            "files": s_files,
            "layer_roles": s_roles,
            "clamp_mode": valid_mode,
            "apply_b_dec_to_input": bool(b_dec_map.get("style", False)),
            "default_alpha": 1.0,
            "alpha_pos_by_layer": s_a_pos,
            "max_delta_ratio": float(style_max_ratio),
            "max_delta_ratio_by_layer": s_max_r,
            "skip_prefix_positions": 2,
        }
        saved_files_summary["style"] = s_files

    if cognition_slices:
        cog_files: Dict[str, str] = {}
        cog_roles: Dict[str, str] = {}
        cog_a_pos: Dict[str, float] = {}
        cog_a_neg: Dict[str, float] = {}
        cog_max_r: Dict[str, float] = {}
        for l_idx in sorted(cognition_slices.keys()):
            fname = f"cognition_L{int(l_idx)}_sae_slice.safetensors"
            save_sae_slice_safetensors(os.path.join(output_dir, fname), cognition_slices[l_idx])
            key = str(int(l_idx))
            cog_files[key] = fname
            cog_roles[key] = "cognition"
            cog_a_pos[key] = float(cognition_alpha_pos)
            cog_a_neg[key] = float(cognition_alpha_neg)
            cog_max_r[key] = float(cognition_max_ratio)
        manifest["cognition"] = {
            "files": cog_files,
            "layer_roles": cog_roles,
            "clamp_mode": valid_mode,
            "apply_b_dec_to_input": bool(b_dec_map.get("cognition", False)),
            "alpha_pos_by_layer": cog_a_pos,
            "alpha_neg_by_layer": cog_a_neg,
            "max_delta_ratio": float(cognition_max_ratio),
            "max_delta_ratio_by_layer": cog_max_r,
        }
        saved_files_summary["cognition"] = cog_files

    if concept_slices:
        con_files: Dict[str, str] = {}
        con_roles: Dict[str, str] = {}
        con_a_pos: Dict[str, float] = {}
        con_max_r: Dict[str, float] = {}
        for l_idx in sorted(concept_slices.keys()):
            fname = f"concept_L{int(l_idx)}_sae_slice.safetensors"
            save_sae_slice_safetensors(os.path.join(output_dir, fname), concept_slices[l_idx])
            key = str(int(l_idx))
            con_files[key] = fname
            con_roles[key] = "concept"
            con_a_pos[key] = float(concept_alpha)
            con_max_r[key] = float(concept_max_ratio)
        manifest["concept"] = {
            "type": "sae_slice",
            "mode": "sae_slice",
            "layers": sorted(int(k) for k in concept_slices.keys()),
            "files": con_files,
            "layer_roles": con_roles,
            "clamp_mode": valid_mode,
            "apply_b_dec_to_input": bool(b_dec_map.get("concept", False)),
            "default_coeff": 1.0,
            "alpha_pos_by_layer": con_a_pos,
            "max_delta_ratio": float(concept_max_ratio),
            "max_delta_ratio_by_layer": con_max_r,
        }
        saved_files_summary["concept"] = con_files
    else:
        manifest["concept"] = {"mode": "disabled"}

    if logic_slices:
        log_files: Dict[str, str] = {}
        log_roles: Dict[str, str] = {}
        log_a_pos: Dict[str, float] = {}
        log_a_neg: Dict[str, float] = {}
        log_max_r: Dict[str, float] = {}
        for l_idx in sorted(logic_slices.keys()):
            fname = f"logic_L{int(l_idx)}_sae_slice.safetensors"
            save_sae_slice_safetensors(os.path.join(output_dir, fname), logic_slices[l_idx])
            key = str(int(l_idx))
            log_files[key] = fname
            log_roles[key] = "logic"
            log_a_pos[key] = float(logic_alpha_pos)
            log_a_neg[key] = float(logic_alpha_neg)
            log_max_r[key] = float(logic_max_ratio)
        manifest["logic"] = {
            "files": log_files,
            "layer_roles": log_roles,
            "clamp_mode": valid_mode,
            "apply_b_dec_to_input": bool(b_dec_map.get("logic", False)),
            "default_coeff": 1.0,
            "alpha_pos_by_layer": log_a_pos,
            "alpha_neg_by_layer": log_a_neg,
            "max_delta_ratio": float(logic_max_ratio),
            "max_delta_ratio_by_layer": log_max_r,
        }
        saved_files_summary["logic"] = log_files

    with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    assembly_report: Dict[str, Any] = {
        "name": str(name),
        "base_model": str(base_model),
        "clamp_mode": valid_mode,
        "sections": saved_files_summary,
        "plasticity": manifest["plasticity"],
    }
    if extra_report is not None:
        assembly_report["extra"] = extra_report

    with open(os.path.join(output_dir, "assembly_report.json"), "w", encoding="utf-8") as f:
        json.dump(assembly_report, f, ensure_ascii=False, indent=2)

    load_cartridge_bundle(output_dir)
    return output_dir


__all__ = [
    "assemble_v2_1_soul_cartridge",
    "find_entity_contaminated_features",
    "mine_bidirectional_slot_slice",
    "mine_pp_msae_style_slice",
]
