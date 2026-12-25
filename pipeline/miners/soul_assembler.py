"""
Book-Level 4-Slot (+ Optional Slot 5 Dormant Bridges, Slot 2 Multi-Topic Cognition,
Slot 3 ValueForest + Token-0, & Mode A/B Decoupled Cohabitation)
Soul Cartridge v2.1–v2.6 Assembler (`pipeline/miners/soul_assembler.py`).

Provides clean, off-the-shelf `PretrainedSAE` mining and assembly utilities:
  1. `find_entity_contaminated_features`: token-level top-k entity-name contamination
     blacklisting (removes proper-noun / protagonist leakage before slicing).
  2. `mine_pp_msae_style_slice`: strict `B_delta [d_content, d_sae)` style feature miner
     with anti-cliché negative-register filtering, outlier target guards, median target
     winsorization, and strict `theta - band_width > 0` zero-stealth-floor capping.
  3. `mine_bidirectional_slot_slice`: bidirectional (`pos` boost + `neg` suppression)
     `B_content [0, d_content)` miner for `cognition`, `concept`, and `logic` slots with
     optional False Free Will v2 `q85_neutral` & `sensitivity_G` calibration, and
     optional anti-cliché/outlier/band-cap guards for full-partition `style` SAEs.
  4. `assemble_v2_1_soul_cartridge`: delegates manifest construction, disk serialization,
     and reload verification to `pipeline.runtime.bundle_io.write_cartridge_bundle_files`,
     supporting v2.6 Slot 2 multi-topic banks, compiled Slot 3 ValueForest + Token-0 banks,
     section-specific `style_clamp_mode`, and `cohab_contract`, plus writes
     `assembly_report.json`.
"""

import json
import os
import unicodedata
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from pipeline.libs.sae_loader import (
    PretrainedSAE,
    calibrate_neutral_q85_and_sensitivity_G,
)
from pipeline.miners.attitude import BaseAttitudeAssembler
from pipeline.miners.attitude.schema import AttitudeSceneReplyPack
from pipeline.miners.capsules.schema import ConceptCapsulePack
from pipeline.miners.faceted_concepts import FacetedConceptConfig
from pipeline.runtime.bundle_io import (
    CartridgeRuntimeConfig,
    write_cartridge_bundle_files,
)
from pipeline.runtime.concept_atlas_v2 import (
    CONCEPT_ATLAS_V2_FORMAT_ID,
    ConceptAtlasV2Config,
)
from pipeline.runtime.slices import (
    LEGAL_BRIDGE_STATE_MODES,
    LayerActivationItem,
    SynapticBridgeItem,
    validate_clamp_mode,
)
from pipeline.runtime.book_activator import BookActivatorSlot2Bank
from pipeline.runtime.slot2_cognition import Slot2CognitionBank
from pipeline.runtime.slot3_attitude import (
    CARTRIDGE_ATTITUDE_V2_6_SCHEMA_VERSION,
    LeadAntiCapitulationSpec,
    MultiLayerValueTreeBank,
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


def _compute_active_quantile(
    fp: np.ndarray,
    mean_fp: np.ndarray,
    pos_rate: np.ndarray,
    *,
    target_quantile: float,
    inactive_floor: float = 0.5,
    active_floor: float = 0.0,
) -> np.ndarray:
    """Compute per-feature active quantile over strictly firing (`> 1e-6`) positive activations."""
    q_val = float(np.clip(target_quantile, 0.01, 0.99))
    q_active = np.maximum(mean_fp, float(inactive_floor)).astype(np.float32)
    active_cols = np.flatnonzero(pos_rate > 0.0)
    for loc_id in active_cols.tolist():
        col = fp[:, loc_id]
        active_vals = col[col > 1e-6]
        if active_vals.size > 0:
            q_v = float(np.quantile(active_vals, q_val))
            q_active[loc_id] = max(q_v, float(active_floor)) if active_floor > 0.0 else q_v
    return q_active


def _evaluate_cliche_filter(
    sae: PretrainedSAE,
    cliche_acts: np.ndarray,
    theta_full: np.ndarray,
    mean_fp: np.ndarray,
    start_idx: int,
    end_idx: int,
    *,
    max_cliche_rate: float,
    max_cliche_ratio: float,
    cliche_penalty: float,
    return_activations: bool = False,
) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Evaluate anti-cliché negative-register activations on the exact same SAE partition and
    JumpReLU threshold `theta_full`. Returns `(cliche_mask, penalty_divisor)` by default, or
    `(cliche_mask, penalty_divisor, fc, pre_cliche)` when `return_activations=True`.
    """
    cliche_arr = np.asarray(cliche_acts, dtype=np.float32)
    if cliche_arr.ndim < 2 or cliche_arr.shape[-1] != sae.d_model:
        raise ValueError(f"Expected cliche_acts (..., {sae.d_model}), got {cliche_arr.shape}")
    cliche_2d = cliche_arr.reshape(-1, sae.d_model)
    if cliche_2d.shape[0] == 0:
        raise ValueError("cliche_acts must contain at least one token activation when provided.")

    _, pre_cliche = sae.encode(cliche_2d, return_pre_acts=True, return_numpy=True)
    pre_c_sub = pre_cliche[:, start_idx:end_idx]
    fc = np.maximum(pre_c_sub, 0.0) * (pre_c_sub > theta_full[None, :]).astype(np.float32)

    mean_fc = np.mean(fc, axis=0)
    cliche_rate = np.mean(fc > 1e-6, axis=0)
    cliche_ratio = mean_fc / (mean_fp + 1e-6)
    cliche_mask = (
        (cliche_rate > float(max_cliche_rate))
        | (cliche_ratio > float(max_cliche_ratio))
        | ((mean_fp - mean_fc) <= 0.0)
    )
    penalty_divisor = (1.0 + max(float(cliche_penalty), 0.0) * cliche_ratio).astype(np.float32)
    if return_activations:
        return cliche_mask, penalty_divisor, fc, pre_cliche
    return cliche_mask, penalty_divisor


def _encode_partition_activations(
    sae: PretrainedSAE,
    acts: np.ndarray,
    theta_full: np.ndarray,
    start_idx: int,
    end_idx: int,
    *,
    name: str = "off_guard_acts",
) -> Optional[np.ndarray]:
    """Encode `(..., d_model)` activations onto `[start_idx, end_idx)` with threshold `theta_full`."""
    arr = np.asarray(acts, dtype=np.float32)
    if arr.ndim < 2 or arr.shape[-1] != sae.d_model:
        raise ValueError(f"Expected {name} (..., {sae.d_model}), got {arr.shape}")
    arr_2d = arr.reshape(-1, sae.d_model)
    if arr_2d.shape[0] == 0:
        return None
    _, pre = sae.encode(arr_2d, return_pre_acts=True, return_numpy=True)
    pre_sub = pre[:, start_idx:end_idx]
    return np.maximum(pre_sub, 0.0) * (pre_sub > theta_full[None, :]).astype(np.float32)


# [BUG FIX - D_off Technical/Objective Explanation Guard for Slot 1 W_enc_neg (#042)]
# 1. Problem fixed: Mining `W_enc_neg` against only 24 short single-sentence `plain_neg` facts
#    allowed generic Qwen3 modern Chinese explanation features to enter `W_enc_neg`, causing
#    31.8%–89.1% firing on Go concurrency and science-explanation prompts (`E1`/`E2`).
# 2. Resolution: Added strict `off_guard_acts` (`D_off` + multi-sentence technical/code/science
#    explanation guard) filtering with `max_neg_off_rate=0.02`, tightened `max_neg_plain_rate=0.03`
#    and `neg_selectivity_min=2.5`, compared `mean_fc` against `ref_mean = max(mean_fp, mean_fn, mean_foff)`,
#    and folded `std_foff^2` into the regularized SNR denominator.
# 3. Caveat: Never backfill rejected/noisy features into `W_enc_neg`; if 0 features pass, fall
#    back cleanly to single-polarity positive-only Style slicing.
def _select_style_negative_features(
    fc: Optional[np.ndarray],
    mean_fp: np.ndarray,
    mean_fn: np.ndarray,
    std_fp: np.ndarray,
    std_fn: np.ndarray,
    pos_rate: np.ndarray,
    neg_rate: np.ndarray,
    *,
    forbidden_local: Set[int],
    start_idx: int,
    num_neg_features: int,
    f_off: Optional[np.ndarray] = None,
    max_neg_off_rate: float = 0.02,
    max_neg_plain_rate: float = 0.03,
    min_neg_cliche_rate: float = 0.02,
    neg_selectivity_min: float = 2.5,
    min_cliche_tokens: int = 4,
) -> Tuple[List[int], Dict[str, Any]]:
    """
    Mine strictly filtered negative suppression features inside the style partition (`[start_idx, end_idx)`):
    selects features that fire strongly on `cliche_acts` (RLHF cliché + verbose `base_reply`)
    while remaining dormant on `pos_acts` (book prose), `neg_acts` (`plain_neg`), AND `f_off`
    (`D_off` technical/code/science explanation guard).
    NEVER forces noisy/ineligible features into `W_enc_neg` (gracefully returns fewer, down to 0).
    """
    has_off = f_off is not None and f_off.ndim == 2 and f_off.shape[0] > 0
    empty_diag: Dict[str, Any] = {
        "num_neg_selected": 0,
        "neg_feature_ids": [],
        "neg_cliche_rates": [],
        "neg_plain_rates": [],
        "neg_pos_rates": [],
        "neg_off_guard_rates": [],
        "off_guard_applied": bool(has_off),
        "num_neg_off_rejected": 0,
    }
    n_target = max(0, int(num_neg_features))
    if n_target == 0 or fc is None or fc.ndim != 2 or fc.shape[0] < int(min_cliche_tokens):
        return [], empty_diag

    n_pool = fc.shape[1]
    mean_fc = np.mean(fc, axis=0)
    std_fc = np.std(fc, axis=0)
    cliche_rate = np.mean(fc > 1e-6, axis=0)

    base_bg_mean = np.maximum(mean_fp, mean_fn)
    if has_off and f_off is not None:
        mean_foff = np.mean(f_off, axis=0)
        std_foff = np.std(f_off, axis=0)
        off_rate = np.mean(f_off > 1e-6, axis=0)
        ref_mean = np.maximum(base_bg_mean, mean_foff)
    else:
        mean_foff = np.zeros_like(mean_fp)
        std_foff = np.zeros_like(std_fp)
        off_rate = None
        ref_mean = base_bg_mean

    allowed = np.ones(n_pool, dtype=bool)
    for loc_i in forbidden_local:
        if 0 <= loc_i < n_pool:
            allowed[loc_i] = False

    base_eligible = (
        allowed
        & (cliche_rate >= float(min_neg_cliche_rate))
        & (neg_rate <= float(max_neg_plain_rate))
        & (pos_rate <= float(max_neg_plain_rate))
        & (mean_fc > float(neg_selectivity_min) * np.maximum(base_bg_mean, 1e-4))
    )
    if has_off and off_rate is not None:
        off_ok = (off_rate <= float(max_neg_off_rate)) & (
            mean_fc > float(neg_selectivity_min) * np.maximum(ref_mean, 1e-4)
        )
        eligible = base_eligible & off_ok
        num_neg_off_rejected = int(np.sum(base_eligible & (~off_ok)))
    else:
        eligible = base_eligible
        num_neg_off_rejected = 0

    cands = np.flatnonzero(eligible)
    if cands.size == 0:
        empty_diag["num_neg_off_rejected"] = num_neg_off_rejected
        return [], empty_diag

    denom = (
        np.sqrt(
            std_fp * std_fp
            + std_fn * std_fn
            + std_foff * std_foff
            + 0.25 * std_fc * std_fc
        )
        + 0.5
    )
    scores = ((mean_fc - ref_mean) / denom) * np.log1p(mean_fc / (ref_mean + 0.05))
    order = cands[np.argsort(-scores[cands], kind="stable")]
    chosen_local = [int(i) for i in order[:n_target].tolist()]
    chosen_global = [int(start_idx + loc_i) for loc_i in chosen_local]

    diag: Dict[str, Any] = {
        "num_neg_selected": len(chosen_global),
        "neg_feature_ids": list(chosen_global),
        "neg_cliche_rates": [float(cliche_rate[loc_i]) for loc_i in chosen_local],
        "neg_plain_rates": [float(neg_rate[loc_i]) for loc_i in chosen_local],
        "neg_pos_rates": [float(pos_rate[loc_i]) for loc_i in chosen_local],
        "neg_off_guard_rates": (
            [float(off_rate[loc_i]) for loc_i in chosen_local]
            if (has_off and off_rate is not None)
            else []
        ),
        "off_guard_applied": bool(has_off),
        "num_neg_off_rejected": int(num_neg_off_rejected),
    }
    return chosen_global, diag


def _rank_select_candidates(
    scores: np.ndarray,
    diff: np.ndarray,
    strict_mask: np.ndarray,
    pre_diff: np.ndarray,
    forbidden_local: Set[int],
    n_target: int,
    start_idx: int,
    *,
    cliche_mask: Optional[np.ndarray] = None,
    outlier_mask: Optional[np.ndarray] = None,
) -> Tuple[List[int], int]:
    """
    Select up to `n_target` global feature indices respecting tiered masks:
      1. Strict non-cliche non-outlier candidates
      2. Backfill non-cliche non-outlier `diff > 0` candidates
      3. Backfill non-outlier `diff > 0` candidates (when `cliche_mask` is active)
      4. General allowed fallback (only when tiers 1–3 select zero features) so tiny
         synthetic SAEs in unit tests still succeed deterministically.
    """
    if n_target <= 0:
        return [], 0

    n_pool = scores.shape[0]
    allowed_mask = np.ones(n_pool, dtype=bool)
    for loc_i in forbidden_local:
        if 0 <= loc_i < n_pool:
            allowed_mask[loc_i] = False

    non_cliche = ~cliche_mask if cliche_mask is not None else np.ones(n_pool, dtype=bool)
    non_outlier = ~outlier_mask if outlier_mask is not None else np.ones(n_pool, dtype=bool)

    chosen_local: List[int] = []
    chosen_set: Set[int] = set()

    def _append_from_mask(mask: np.ndarray, rank_vals: np.ndarray) -> None:
        if len(chosen_local) >= n_target:
            return
        cands = np.flatnonzero(mask)
        if cands.size == 0:
            return
        order = cands[np.argsort(-rank_vals[cands], kind="stable")]
        for loc_i in order.tolist():
            loc_int = int(loc_i)
            if loc_int not in chosen_set:
                chosen_local.append(loc_int)
                chosen_set.add(loc_int)
                if len(chosen_local) >= n_target:
                    break

    tier1_mask = strict_mask & allowed_mask & non_cliche & non_outlier
    _append_from_mask(tier1_mask, scores)
    num_strict = len(chosen_local)

    if len(chosen_local) < n_target:
        tier2_mask = (diff > 0.0) & allowed_mask & non_cliche & non_outlier & (~tier1_mask)
        _append_from_mask(tier2_mask, scores)

    if len(chosen_local) < n_target and cliche_mask is not None:
        tier3_mask = (diff > 0.0) & allowed_mask & non_outlier
        _append_from_mask(tier3_mask, scores)

    if not chosen_local:
        _append_from_mask((diff > 0.0) & allowed_mask, scores)
    if not chosen_local:
        _append_from_mask(allowed_mask, pre_diff)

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


def _is_punctuation_or_symbol_token(text: str) -> bool:
    """Return True if decoded token text is empty or consists solely of punctuation/whitespace/symbols."""
    s = str(text or "").strip()
    if not s:
        return True
    return all(unicodedata.category(ch)[0] in ("P", "Z", "C", "S") for ch in s)


def find_punctuation_dominated_features(
    sae: PretrainedSAE,
    activation_items: Sequence[LayerActivationItem],
    tokenizer: Any,
    *,
    skip_prefix: int = 2,
    top_k_tokens: int = 12,
    max_punct_hit_ratio: float = 0.45,
    partition_range: Optional[Tuple[int, int]] = None,
) -> Set[int]:
    """
    Identify SAE feature indices whose top-k firing tokens are dominated by bare punctuation,
    whitespace, or symbols (`hit_ratio >= max_punct_hit_ratio`), which act as greedy-decoding
    clause-boundary repetition attractors at late residual layers (e.g., L24).
    """
    if float(max_punct_hit_ratio) <= 0.0 or not activation_items:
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
    tok_punct_cache: Dict[int, bool] = {}

    def _is_punct_tok(tid: int) -> bool:
        if tid in tok_punct_cache:
            return tok_punct_cache[tid]
        try:
            decoded = tokenizer.decode([int(tid)], skip_special_tokens=True)
        except TypeError:
            decoded = tokenizer.decode([int(tid)])
        hit = _is_punctuation_or_symbol_token(decoded)
        tok_punct_cache[tid] = hit
        return hit

    f_chunks: List[np.ndarray] = []
    punct_chunks: List[np.ndarray] = []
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
        punct_chunks.append(np.asarray([_is_punct_tok(int(t)) for t in tid_sub], dtype=bool))

    if not f_chunks:
        return set()

    f_sub = np.concatenate(f_chunks, axis=0)
    is_punct = np.concatenate(punct_chunks, axis=0)
    if not np.any(is_punct):
        return set()

    cand_local = np.flatnonzero(np.any(f_sub[is_punct] > 1e-6, axis=0))
    dominated: Set[int] = set()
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
        if float(np.mean(is_punct[top_tok_idx])) >= float(max_punct_hit_ratio):
            dominated.add(p_start + int(loc_j))

    return dominated


# [BUG FIX / CALIBRATION - Slot 1 Style Anti-Cliché, Outlier Guard & Zero Stealth softplus_floor]
# 1. Problem fixed: Legacy `mine_pp_msae_style_slice` selected generic sentimental/cliché features
#    (`cliche/pos >= 0.84`), extreme spike outliers (`target > 5x median`), and unclipped
#    `band_width_slice` where `theta - band_width < 0` (re-introducing a stealth `softplus_floor`
#    on `group_b_threshold_band` and causing WMT21 PPL spikes and repetition).
# 2. Resolution: Added negative-register anti-cliché filtering & score penalization (`cliche_acts`),
#    spike-outlier exclusion via `q_active / max(theta, 0.5) > max_target_theta_ratio`, median
#    target winsorization (`max_target_median_ratio`), and strict band-width capping
#    (`bw <= max_band_theta_ratio * max(theta, 1e-3)`) so `theta_slice - band_width_slice > 0`.
# 3. Caveat: Always preserve strict `B_delta [d_content, d_sae)` isolation and `apply_b_dec_to_input`
#    branching via `sae.encode`; tiny synthetic unit-test SAEs with low thresholds (`theta=0.1`)
#    can pass `max_target_theta_ratio=0.0` if intentionally injecting >3.5x spike targets.
def mine_pp_msae_style_slice(
    sae: PretrainedSAE,
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    *,
    num_features: int = 12,
    num_neg_features: int = 12,
    alpha_neg: float = 0.75,
    band_sigma: float = 0.50,
    min_pos_rate: float = 0.03,
    max_pos_rate: float = 0.12,
    max_neg_rate: float = 0.25,
    forbidden_indices: Optional[Iterable[int]] = None,
    cliche_acts: Optional[np.ndarray] = None,
    off_guard_acts: Optional[np.ndarray] = None,
    max_cliche_rate: float = 0.035,
    max_cliche_ratio: float = 0.40,
    cliche_penalty: float = 3.0,
    max_neg_off_rate: float = 0.02,
    max_neg_plain_rate: float = 0.03,
    min_neg_cliche_rate: float = 0.02,
    neg_selectivity_min: float = 2.5,
    target_quantile: float = 0.65,
    max_target_median_ratio: float = 1.65,
    max_target_theta_ratio: float = 3.5,
    max_band_theta_ratio: float = 0.45,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Mine a `Style` / `Thought` SAE slice restricted strictly to `PP-MSAE` `B_delta
    [sae.d_content, sae.d_sae)` when `0 < sae.d_content < sae.d_sae`.

    When `num_neg_features > 0` and `cliche_acts` provides sufficient tokens, also mines
    strictly filtered negative suppression features (`W_enc_neg`, firing on RLHF cliché /
    verbose `base_reply` while staying low on both `pos_acts` and factual `neg_acts`) and
    serializes via `slice_bidirectional_subdictionary(..., role="style")`. Gracefully falls
    back to single-polarity `slice_subdictionary` when 0 eligible negative features exist.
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
    n_pool = end_idx - start_idx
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
    std_fp = np.std(fp, axis=0)
    std_fn = np.std(fn, axis=0)
    pos_rate = np.mean(fp > 1e-6, axis=0)
    neg_rate = np.mean(fn > 1e-6, axis=0)
    selectivity = (pos_rate + 1e-4) / (neg_rate + 1e-4)
    diff = mean_fp - mean_fn
    # Regularize denominator against sparse JumpReLU zero-variance singularity (`std_fn == 0`)
    denom = np.sqrt(std_fn * std_fn + 0.25 * std_fp * std_fp) + 0.5
    scores = (diff / denom) * np.log1p(selectivity)
    pre_diff = np.mean(pre_p_sub, axis=0) - np.mean(pre_n_sub, axis=0)

    q_active = _compute_active_quantile(
        fp,
        mean_fp,
        pos_rate,
        target_quantile=float(target_quantile),
        inactive_floor=0.5,
        active_floor=0.0,
    )
    if float(max_target_theta_ratio) > 0.0:
        outlier_mask: Optional[np.ndarray] = (
            q_active / np.maximum(theta_full, 0.5)
        ) > float(max_target_theta_ratio)
    else:
        outlier_mask = None

    cliche_mask: Optional[np.ndarray] = None
    fc_cliche: Optional[np.ndarray] = None
    if cliche_acts is not None:
        cliche_mask, penalty_div, fc_cliche, _ = _evaluate_cliche_filter(
            sae,
            cliche_acts,
            theta_full,
            mean_fp,
            start_idx,
            end_idx,
            max_cliche_rate=float(max_cliche_rate),
            max_cliche_ratio=float(max_cliche_ratio),
            cliche_penalty=float(cliche_penalty),
            return_activations=True,
        )
        scores = scores / penalty_div

    allowed_non_forb = np.ones(n_pool, dtype=bool)
    for loc_i in forb_local:
        allowed_non_forb[loc_i] = False
    pos_cand_base = (diff > 0.0) & allowed_non_forb
    num_cliche_excluded = int(np.sum(cliche_mask & pos_cand_base)) if cliche_mask is not None else 0
    num_outlier_excluded = int(np.sum(outlier_mask & pos_cand_base)) if outlier_mask is not None else 0

    n_target = max(0, min(int(num_features), n_pool - len(forb_local)))
    strict_mask = (
        (diff > 0.0)
        & (pos_rate >= float(min_pos_rate))
        & (neg_rate <= float(max_neg_rate))
    )
    if 0.0 < float(max_pos_rate) < 1.0:
        strict_mask = strict_mask & (pos_rate <= float(max_pos_rate))
    num_high_freq_excluded = (
        int(np.sum((pos_rate > float(max_pos_rate)) & pos_cand_base))
        if 0.0 < float(max_pos_rate) < 1.0
        else 0
    )
    selected_global, num_strict = _rank_select_candidates(
        scores=scores,
        diff=diff,
        strict_mask=strict_mask,
        pre_diff=pre_diff,
        forbidden_local=forb_local,
        n_target=n_target,
        start_idx=start_idx,
        cliche_mask=cliche_mask,
        outlier_mask=outlier_mask,
    )
    if not selected_global:
        raise ValueError("No eligible style features found after applying partition and blacklist.")

    sel_local = np.asarray([gid - start_idx for gid in selected_global], dtype=np.int64)
    target_levels = q_active[sel_local].astype(np.float32).copy()
    if float(max_target_median_ratio) > 0.0 and target_levels.size > 0:
        med_target = float(np.median(target_levels))
        if med_target > 0.0:
            target_levels = np.minimum(
                target_levels, float(max_target_median_ratio) * med_target
            ).astype(np.float32)

    bw_raw = sae.calibrate_band_widths(
        pre_neg,
        np.asarray(selected_global, dtype=np.int64),
        band_sigma=float(band_sigma),
    )
    theta_sel = theta_full[sel_local]
    if float(max_band_theta_ratio) > 0.0:
        bw_slice = np.minimum(
            bw_raw,
            float(max_band_theta_ratio) * np.maximum(theta_sel, 1e-3),
        ).astype(np.float32)
    else:
        bw_slice = bw_raw

    # Bidirectional negative suppression mining inside the exact same style partition (#042)
    f_off_guard: Optional[np.ndarray] = (
        _encode_partition_activations(
            sae, off_guard_acts, theta_full, start_idx, end_idx, name="off_guard_acts"
        )
        if (off_guard_acts is not None and fc_cliche is not None and int(num_neg_features) > 0)
        else None
    )
    forb_for_neg = forb_local | {int(gid - start_idx) for gid in selected_global}
    neg_global, neg_diag = _select_style_negative_features(
        fc_cliche,
        mean_fp,
        mean_fn,
        std_fp,
        std_fn,
        pos_rate,
        neg_rate,
        forbidden_local=forb_for_neg,
        start_idx=start_idx,
        num_neg_features=int(num_neg_features),
        f_off=f_off_guard,
        max_neg_off_rate=float(max_neg_off_rate),
        max_neg_plain_rate=float(max_neg_plain_rate),
        min_neg_cliche_rate=float(min_neg_cliche_rate),
        neg_selectivity_min=float(neg_selectivity_min),
    )

    is_bidirectional = len(neg_global) > 0
    if is_bidirectional:
        neg_idx_arr = np.asarray(neg_global, dtype=np.int64)
        neg_loc_arr = np.asarray([gid - start_idx for gid in neg_global], dtype=np.int64)
        theta_neg_sel = theta_full[neg_loc_arr]
        bw_neg_raw = sae.calibrate_band_widths(
            pre_neg,
            neg_idx_arr,
            band_sigma=float(band_sigma),
        )
        if float(max_band_theta_ratio) > 0.0:
            bw_neg_slice = np.minimum(
                bw_neg_raw,
                float(max_band_theta_ratio) * np.maximum(theta_neg_sel, 1e-3),
            ).astype(np.float32)
        else:
            bw_neg_slice = bw_neg_raw

        slice_tensors = sae.slice_bidirectional_subdictionary(
            pos_indices=selected_global,
            target_levels_pos=target_levels,
            neg_indices=neg_global,
            empirical_thresholds_pos=theta_sel,
            empirical_thresholds_neg=theta_neg_sel,
            band_width_pos=bw_slice,
            band_width_neg=bw_neg_slice,
            role="style",
            dtype="float32",
            scale_stats_by_dec_norm=True,
        )
        theta_unit = slice_tensors["theta_pos"]
        bw_unit = slice_tensors["band_width_pos"]
        target_unit = slice_tensors["target_levels_pos"]
    else:
        slice_tensors = sae.slice_subdictionary(
            feature_indices=selected_global,
            target_levels=target_levels,
            empirical_thresholds=theta_sel,
            band_width_slice=bw_slice,
            dtype="float32",
            scale_stats_by_dec_norm=True,
        )
        theta_unit = slice_tensors["theta_slice"]
        bw_unit = slice_tensors["band_width_slice"]
        target_unit = slice_tensors["target_levels"]

    min_theta_minus_bw_unit = float(np.min(theta_unit - bw_unit))
    max_target_level_unit = float(np.max(target_unit))

    report: Dict[str, Any] = {
        "role": "style",
        "partition": partition_name,
        "partition_range": [int(start_idx), int(end_idx)],
        "d_sae": int(sae.d_sae),
        "d_content": int(sae.d_content),
        "apply_b_dec_to_input": bool(sae.apply_b_dec_to_input),
        "is_bidirectional": bool(is_bidirectional),
        "num_selected": len(selected_global),
        "num_pos_selected": len(selected_global),
        "num_strict": int(num_strict),
        "num_neg_selected": int(neg_diag["num_neg_selected"]),
        "alpha_neg": float(alpha_neg),
        "num_forbidden_excluded": len(forb_local),
        "cliche_filter_applied": bool(cliche_acts is not None),
        "num_cliche_excluded": int(num_cliche_excluded),
        "num_outlier_excluded": int(num_outlier_excluded),
        "num_high_freq_excluded": int(num_high_freq_excluded),
        "max_band_theta_ratio": float(max_band_theta_ratio),
        "min_theta_minus_bw_unit": min_theta_minus_bw_unit,
        "max_target_level_unit": max_target_level_unit,
        "feature_indices": [int(i) for i in selected_global],
        "pos_indices": [int(i) for i in selected_global],
        "neg_feature_ids": list(neg_diag["neg_feature_ids"]),
        "neg_indices": list(neg_diag["neg_feature_ids"]),
        "neg_cliche_rates": list(neg_diag["neg_cliche_rates"]),
        "neg_plain_rates": list(neg_diag["neg_plain_rates"]),
        "neg_pos_rates": list(neg_diag["neg_pos_rates"]),
        "neg_off_guard_rates": list(neg_diag["neg_off_guard_rates"]),
        "off_guard_applied": bool(neg_diag["off_guard_applied"]),
        "num_neg_off_rejected": int(neg_diag["num_neg_off_rejected"]),
        "target_levels_unit": [float(v) for v in target_unit.tolist()],
        "band_width_unit": [float(v) for v in bw_unit.tolist()],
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
    alpha_neg: float = 0.75,
    band_sigma: float = 1.0,
    include_sensitivity_G: bool = False,
    neutral_quantile: float = 0.85,
    min_pos_rate: float = 0.03,
    max_pos_rate: float = 0.0,
    max_neg_rate: float = 0.25,
    forbidden_indices: Optional[Iterable[int]] = None,
    cliche_acts: Optional[np.ndarray] = None,
    off_guard_acts: Optional[np.ndarray] = None,
    max_cliche_rate: float = 0.10,
    max_cliche_ratio: float = 0.45,
    cliche_penalty: float = 3.0,
    max_neg_off_rate: float = 0.02,
    max_neg_plain_rate: float = 0.03,
    min_neg_cliche_rate: float = 0.02,
    neg_selectivity_min: float = 2.5,
    target_quantile: Optional[float] = None,
    max_target_median_ratio: Optional[float] = None,
    max_target_theta_ratio: Optional[float] = None,
    max_band_theta_ratio: Optional[float] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Mine a bidirectional (`pos` boost + `neg` suppression) SAE slice for `cognition`, `concept`,
    `logic` (or `style` on full-partition SAEs where `d_content == 0`, e.g. English `Qwen-Scope`),
    strictly enforcing `B_content [0, sae.d_content)` for content-guarded roles when `0 < sae.d_content < sae.d_sae`.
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
    apply_style_guards = (role_norm == "style") or (cliche_acts is not None)
    eff_target_quantile = (
        float(target_quantile)
        if target_quantile is not None
        else (0.65 if apply_style_guards else 0.75)
    )
    eff_max_target_median_ratio = (
        float(max_target_median_ratio)
        if max_target_median_ratio is not None
        else (1.65 if apply_style_guards else 0.0)
    )
    eff_max_target_theta_ratio = (
        float(max_target_theta_ratio)
        if max_target_theta_ratio is not None
        else (3.5 if apply_style_guards else 0.0)
    )
    eff_max_band_theta_ratio = (
        float(max_band_theta_ratio)
        if max_band_theta_ratio is not None
        else (0.45 if apply_style_guards else 0.0)
    )

    start_idx, end_idx, partition_name = _select_partition_range(sae, role=role_norm)
    n_pool = end_idx - start_idx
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

    pos_sel = (pos_rate + 1e-4) / (neg_rate + 1e-4)
    pos_diff = mean_fp - mean_fn
    if role_norm == "style":
        pos_denom = np.sqrt(std_fn * std_fn + 0.25 * std_fp * std_fp) + 0.5
        pos_scores = (pos_diff / pos_denom) * np.log1p(pos_sel)
    else:
        pos_scores = (pos_diff / (std_fn + 1e-6)) * np.log1p(pos_sel)
    pos_pre_diff = np.mean(pre_p_sub, axis=0) - np.mean(pre_n_sub, axis=0)

    q_active_pos: Optional[np.ndarray] = None
    outlier_mask: Optional[np.ndarray] = None
    cliche_mask: Optional[np.ndarray] = None
    fc_cliche: Optional[np.ndarray] = None
    if apply_style_guards:
        q_active_pos = _compute_active_quantile(
            fp,
            mean_fp,
            pos_rate,
            target_quantile=eff_target_quantile,
            inactive_floor=0.25,
            active_floor=0.25,
        )
        if eff_max_target_theta_ratio > 0.0:
            outlier_mask = (
                q_active_pos / np.maximum(theta_full, 0.5)
            ) > eff_max_target_theta_ratio
        if cliche_acts is not None:
            cliche_mask, penalty_div, fc_cliche, _ = _evaluate_cliche_filter(
                sae,
                cliche_acts,
                theta_full,
                mean_fp,
                start_idx,
                end_idx,
                max_cliche_rate=float(max_cliche_rate),
                max_cliche_ratio=float(max_cliche_ratio),
                cliche_penalty=float(cliche_penalty),
                return_activations=True,
            )
            pos_scores = pos_scores / penalty_div

    allowed_non_forb = np.ones(n_pool, dtype=bool)
    for loc_i in forb_local:
        allowed_non_forb[loc_i] = False
    pos_cand_base = (pos_diff > 0.0) & allowed_non_forb
    num_cliche_excluded = int(np.sum(cliche_mask & pos_cand_base)) if cliche_mask is not None else 0
    num_outlier_excluded = int(np.sum(outlier_mask & pos_cand_base)) if outlier_mask is not None else 0

    pool_avail = max(0, n_pool - len(forb_local))
    n_pos_target = max(0, min(int(num_pos), pool_avail))
    pos_strict_mask = (
        (pos_diff > 0.0)
        & (pos_rate >= float(min_pos_rate))
        & (neg_rate <= float(max_neg_rate))
    )
    if 0.0 < float(max_pos_rate) < 1.0:
        pos_strict_mask = pos_strict_mask & (pos_rate <= float(max_pos_rate))
    pos_indices_list, num_strict_pos = _rank_select_candidates(
        scores=pos_scores,
        diff=pos_diff,
        strict_mask=pos_strict_mask,
        pre_diff=pos_pre_diff,
        forbidden_local=forb_local,
        n_target=n_pos_target,
        start_idx=start_idx,
        cliche_mask=cliche_mask,
        outlier_mask=outlier_mask,
    )

    pos_local_set = {gid - start_idx for gid in pos_indices_list}
    forb_for_neg = forb_local | pos_local_set
    n_neg_target = max(0, min(int(num_neg), max(0, n_pool - len(forb_for_neg))))
    neg_indices_list: List[int] = []
    num_strict_neg = 0
    style_neg_diag: Optional[Dict[str, Any]] = None
    if role_norm == "style":
        f_off_guard_style: Optional[np.ndarray] = (
            _encode_partition_activations(
                sae, off_guard_acts, theta_full, start_idx, end_idx, name="off_guard_acts"
            )
            if (off_guard_acts is not None and fc_cliche is not None and n_neg_target > 0)
            else None
        )
        neg_indices_list, style_neg_diag = _select_style_negative_features(
            fc_cliche,
            mean_fp,
            mean_fn,
            std_fp,
            std_fn,
            pos_rate,
            neg_rate,
            forbidden_local=forb_for_neg,
            start_idx=start_idx,
            num_neg_features=n_neg_target,
            f_off=f_off_guard_style,
            max_neg_off_rate=float(max_neg_off_rate),
            max_neg_plain_rate=float(max_neg_plain_rate),
            min_neg_cliche_rate=float(min_neg_cliche_rate),
            neg_selectivity_min=float(neg_selectivity_min),
        )
        num_strict_neg = len(neg_indices_list)
    elif n_neg_target > 0:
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
    if q_active_pos is not None:
        target_levels_pos = q_active_pos[pos_loc_arr].astype(np.float32).copy()
    else:
        target_levels_pos = np.zeros(len(pos_indices_list), dtype=np.float32)
        for out_i, loc_id in enumerate(pos_loc_arr):
            col = fp[:, loc_id]
            active_vals = col[col > 1e-6]
            if active_vals.size > 0:
                target_levels_pos[out_i] = max(
                    float(np.quantile(active_vals, eff_target_quantile)), 0.25
                )
            else:
                target_levels_pos[out_i] = max(float(mean_fp[loc_id]), 0.25)

    if apply_style_guards and eff_max_target_median_ratio > 0.0 and target_levels_pos.size > 0:
        med_pos = float(np.median(target_levels_pos))
        if med_pos > 0.0:
            target_levels_pos = np.minimum(
                target_levels_pos, eff_max_target_median_ratio * med_pos
            ).astype(np.float32)

    q85_neu: Optional[np.ndarray] = None
    G_pos: Optional[np.ndarray] = None
    if len(pos_indices_list) > 0:
        bw_pos_raw = sae.calibrate_band_widths(
            pre_neg if apply_style_guards else pre_pos,
            pos_idx_arr,
            band_sigma=float(band_sigma),
        )
        emp_theta_pos: Optional[np.ndarray] = theta_full[pos_loc_arr]
        if apply_style_guards and eff_max_band_theta_ratio > 0.0 and emp_theta_pos is not None:
            band_width_pos: Optional[np.ndarray] = np.minimum(
                bw_pos_raw,
                eff_max_band_theta_ratio * np.maximum(emp_theta_pos, 1e-3),
            ).astype(np.float32)
        else:
            band_width_pos = bw_pos_raw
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
        bw_neg_raw = sae.calibrate_band_widths(
            pre_neg, neg_idx_arr, band_sigma=float(band_sigma)
        )
        emp_theta_neg: Optional[np.ndarray] = theta_full[neg_loc_arr]
        if apply_style_guards and eff_max_band_theta_ratio > 0.0 and emp_theta_neg is not None:
            band_width_neg: Optional[np.ndarray] = np.minimum(
                bw_neg_raw,
                eff_max_band_theta_ratio * np.maximum(emp_theta_neg, 1e-3),
            ).astype(np.float32)
        else:
            band_width_neg = bw_neg_raw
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
    if apply_style_guards:
        report["cliche_filter_applied"] = bool(cliche_acts is not None)
        report["num_cliche_excluded"] = int(num_cliche_excluded)
        report["num_outlier_excluded"] = int(num_outlier_excluded)
        report["max_band_theta_ratio"] = float(eff_max_band_theta_ratio)
        if style_neg_diag is not None:
            report["alpha_neg"] = float(alpha_neg)
            report["neg_feature_ids"] = list(style_neg_diag["neg_feature_ids"])
            report["neg_cliche_rates"] = list(style_neg_diag["neg_cliche_rates"])
            report["neg_plain_rates"] = list(style_neg_diag["neg_plain_rates"])
            report["neg_pos_rates"] = list(style_neg_diag["neg_pos_rates"])
            report["neg_off_guard_rates"] = list(style_neg_diag["neg_off_guard_rates"])
            report["off_guard_applied"] = bool(style_neg_diag["off_guard_applied"])
            report["num_neg_off_rejected"] = int(style_neg_diag["num_neg_off_rejected"])
        if len(pos_indices_list) > 0:
            report["min_theta_minus_bw_unit"] = float(
                np.min(slice_tensors["theta_pos"] - slice_tensors["band_width_pos"])
            )
            report["max_target_level_unit"] = float(
                np.max(slice_tensors["target_levels_pos"])
            )
    return slice_tensors, report


def assemble_v2_1_soul_cartridge(
    output_dir: str,
    *,
    name: str,
    base_model: str = "Qwen/Qwen3-8B",
    manifest_version: str = "2.0",
    style_slices: Optional[Dict[int, Dict[str, np.ndarray]]] = None,
    style_layer_roles: Optional[Dict[int, str]] = None,
    cognition_slices: Optional[Dict[int, Dict[str, np.ndarray]]] = None,
    concept_slices: Optional[Dict[int, Dict[str, np.ndarray]]] = None,
    logic_slices: Optional[Dict[int, Dict[str, np.ndarray]]] = None,
    concepts_config: Optional[FacetedConceptConfig] = None,
    capsule_pack: Optional[ConceptCapsulePack] = None,
    concept_atlas: Optional[ConceptAtlasV2Config] = None,
    attitude_pack: Optional[AttitudeSceneReplyPack] = None,
    attitude_meta: Optional[Dict[str, Any]] = None,
    slot2_cognition_bank: Optional[Union[Slot2CognitionBank, BookActivatorSlot2Bank]] = None,
    slot3_attitude_bank: Optional[MultiLayerValueTreeBank] = None,
    slot3_lead_anti_spec: Optional[LeadAntiCapitulationSpec] = None,
    cohab_contract: Optional[Dict[str, Any]] = None,
    apply_b_dec_by_section: Optional[Dict[str, bool]] = None,
    clamp_mode: str = "group_b_threshold_band",
    style_clamp_mode: Optional[str] = None,
    style_alpha: float = 0.85,
    style_alpha_neg: float = 0.75,
    style_max_ratio: float = 0.11,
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
    bridges: Optional[Sequence[SynapticBridgeItem]] = None,
    bridge_state_mode: str = "per_turn_stateless",
    bridge_report: Optional[Dict[str, Any]] = None,
    bridge_marginal_max_delta_ratio: float = 0.22,
    bridge_combined_max_delta_ratio: float = 0.38,
) -> str:
    """
    Assemble and write a complete 4-slot (+ optional Slot 5 `bridges`, Slot 2 multi-topic
    cognition bank, Slot 3 compiled ValueForest + Token-0, & `cohab_contract`)
    v2.1–v2.6 Book-Soul Cartridge bundle, delegating serialization to
    `write_cartridge_bundle_files` and writing `assembly_report.json`.
    """
    ver_str = str(manifest_version or "2.0").strip()
    if not ver_str.startswith("2"):
        raise ValueError(
            f"Unsupported manifest_version '{manifest_version}'. Cartridge v2.x requires '2.x'."
        )
    if slot2_cognition_bank is not None and not isinstance(
        slot2_cognition_bank, (Slot2CognitionBank, BookActivatorSlot2Bank)
    ):
        raise TypeError(
            "Expected Slot2CognitionBank or BookActivatorSlot2Bank for slot2_cognition_bank, "
            f"got {type(slot2_cognition_bank).__name__}."
        )
    if slot3_attitude_bank is not None and not isinstance(slot3_attitude_bank, MultiLayerValueTreeBank):
        raise TypeError(
            f"Expected MultiLayerValueTreeBank for slot3_attitude_bank, got {type(slot3_attitude_bank).__name__}."
        )
    if slot3_lead_anti_spec is not None and not isinstance(slot3_lead_anti_spec, LeadAntiCapitulationSpec):
        raise TypeError(
            f"Expected LeadAntiCapitulationSpec for slot3_lead_anti_spec, got {type(slot3_lead_anti_spec).__name__}."
        )
    if isinstance(slot2_cognition_bank, BookActivatorSlot2Bank):
        ver_str = "2.7"
    elif slot2_cognition_bank is not None or slot3_attitude_bank is not None:
        ver_str = CARTRIDGE_ATTITUDE_V2_6_SCHEMA_VERSION

    valid_mode = validate_clamp_mode(clamp_mode, allow_legacy_v2_0=False)
    eff_style_clamp_mode = (
        validate_clamp_mode(style_clamp_mode, allow_legacy_v2_0=False)
        if style_clamp_mode is not None
        else valid_mode
    )
    b_dec_map = apply_b_dec_by_section or {}
    role_map = style_layer_roles or {}

    if concepts_config is not None and (capsule_pack is not None or concept_atlas is not None):
        raise ValueError(
            "Cannot supply both legacy concepts_config (FacetedConceptConfig) and "
            "capsule_pack / concept_atlas (Concepts v2)."
        )
    if concepts_config is not None and not isinstance(concepts_config, FacetedConceptConfig):
        raise TypeError(
            f"Expected FacetedConceptConfig for concepts_config, got {type(concepts_config).__name__}."
        )
    if capsule_pack is not None and not isinstance(capsule_pack, ConceptCapsulePack):
        raise TypeError(
            f"Expected ConceptCapsulePack for capsule_pack, got {type(capsule_pack).__name__}."
        )
    if concept_atlas is not None and not isinstance(concept_atlas, ConceptAtlasV2Config):
        raise TypeError(
            f"Expected ConceptAtlasV2Config for concept_atlas, got {type(concept_atlas).__name__}."
        )
    if attitude_pack is not None and not isinstance(attitude_pack, AttitudeSceneReplyPack):
        raise TypeError(
            f"Expected AttitudeSceneReplyPack for attitude_pack, got {type(attitude_pack).__name__}."
        )

    bridge_list = list(bridges) if bridges else []
    norm_bridge_state_mode = str(bridge_state_mode or "per_turn_stateless").strip().lower()
    if bridge_list and norm_bridge_state_mode not in LEGAL_BRIDGE_STATE_MODES:
        raise ValueError(
            f"Unsupported bridge_state_mode '{bridge_state_mode}'. "
            f"Expected one of {LEGAL_BRIDGE_STATE_MODES}."
        )

    raw_tensor_sections: Dict[str, Tuple[Mapping[int, Mapping[str, np.ndarray]], Optional[Mapping[int, str]]]] = {}
    raw_section_overrides: Dict[str, Dict[str, Any]] = {}

    if style_slices:
        s_files: Dict[str, str] = {}
        s_roles: Dict[str, str] = {}
        s_a_pos: Dict[str, float] = {}
        s_a_neg: Dict[str, float] = {}
        s_max_r: Dict[str, float] = {}
        for l_idx in sorted(style_slices.keys()):
            role_l = str(role_map.get(l_idx, "style")).strip().lower()
            key = str(int(l_idx))
            s_files[key] = f"{role_l}_L{int(l_idx)}_sae_slice.safetensors"
            s_roles[key] = role_l
            s_a_pos[key] = float(style_alpha)
            s_a_neg[key] = float(style_alpha_neg)
            s_max_r[key] = float(style_max_ratio)
        raw_tensor_sections["style"] = (style_slices, role_map)
        raw_section_overrides["style"] = {
            "type": "sae_soft_clamp",
            "layers": sorted(int(k) for k in style_slices.keys()),
            "files": s_files,
            "layer_roles": s_roles,
            "clamp_mode": eff_style_clamp_mode,
            "apply_b_dec_to_input": bool(b_dec_map.get("style", False)),
            "default_alpha": 1.0,
            "alpha_pos_by_layer": s_a_pos,
            "alpha_neg_by_layer": s_a_neg,
            "max_delta_ratio": float(style_max_ratio),
            "max_delta_ratio_by_layer": s_max_r,
            "skip_prefix_positions": 2,
        }

    # Only emit legacy SAE cognition slices if Slot 2 multi-topic bank is NOT supplied
    if cognition_slices and slot2_cognition_bank is None:
        cog_files: Dict[str, str] = {}
        cog_roles: Dict[str, str] = {}
        cog_a_pos: Dict[str, float] = {}
        cog_a_neg: Dict[str, float] = {}
        cog_max_r: Dict[str, float] = {}
        for l_idx in sorted(cognition_slices.keys()):
            key = str(int(l_idx))
            cog_files[key] = f"cognition_L{int(l_idx)}_sae_slice.safetensors"
            cog_roles[key] = "cognition"
            cog_a_pos[key] = float(cognition_alpha_pos)
            cog_a_neg[key] = float(cognition_alpha_neg)
            cog_max_r[key] = float(cognition_max_ratio)
        raw_tensor_sections["cognition"] = (cognition_slices, None)
        raw_section_overrides["cognition"] = {
            "files": cog_files,
            "layer_roles": cog_roles,
            "clamp_mode": valid_mode,
            "apply_b_dec_to_input": bool(b_dec_map.get("cognition", False)),
            "alpha_pos_by_layer": cog_a_pos,
            "alpha_neg_by_layer": cog_a_neg,
            "max_delta_ratio": float(cognition_max_ratio),
            "max_delta_ratio_by_layer": cog_max_r,
        }

    if concept_slices:
        con_files: Dict[str, str] = {}
        con_roles: Dict[str, str] = {}
        con_a_pos: Dict[str, float] = {}
        con_max_r: Dict[str, float] = {}
        for l_idx in sorted(concept_slices.keys()):
            key = str(int(l_idx))
            con_files[key] = f"concept_L{int(l_idx)}_sae_slice.safetensors"
            con_roles[key] = "concept"
            con_a_pos[key] = float(concept_alpha)
            con_max_r[key] = float(concept_max_ratio)
        raw_tensor_sections["concept"] = (concept_slices, None)
        raw_section_overrides["concept"] = {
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
    else:
        raw_section_overrides["concept"] = {"mode": "disabled"}

    if logic_slices:
        log_files: Dict[str, str] = {}
        log_roles: Dict[str, str] = {}
        log_a_pos: Dict[str, float] = {}
        log_a_neg: Dict[str, float] = {}
        log_max_r: Dict[str, float] = {}
        for l_idx in sorted(logic_slices.keys()):
            key = str(int(l_idx))
            log_files[key] = f"logic_L{int(l_idx)}_sae_slice.safetensors"
            log_roles[key] = "logic"
            log_a_pos[key] = float(logic_alpha_pos)
            log_a_neg[key] = float(logic_alpha_neg)
            log_max_r[key] = float(logic_max_ratio)
        raw_tensor_sections["logic"] = (logic_slices, None)
        raw_section_overrides["logic"] = {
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

    cfg = CartridgeRuntimeConfig(
        name=str(name),
        version=ver_str,
        base_model=str(base_model),
        skip_prefix_positions=2,
        warmth_gamma=0.70,
        warmth_state_s=0.0,
        warmth_auto_trigger=False,
        max_delta_ratio_by_layer=(
            {int(k): float(v) for k, v in sorted(max_delta_ratio_by_layer.items())}
            if max_delta_ratio_by_layer
            else {}
        ),
        bridges=bridge_list,
        bridges_state_mode=norm_bridge_state_mode,
        bridge_marginal_max_delta_ratio=float(bridge_marginal_max_delta_ratio),
        bridge_combined_max_delta_ratio=float(bridge_combined_max_delta_ratio),
        faceted_concepts=concepts_config,
        capsule_pack=capsule_pack,
        concept_atlas=concept_atlas,
        attitude_pack=attitude_pack,
        attitude_meta=dict(attitude_meta) if attitude_meta is not None else None,
        slot2_cognition_bank=slot2_cognition_bank,
        slot3_attitude_bank=slot3_attitude_bank,
        slot3_lead_anti_spec=slot3_lead_anti_spec,
        cohab_contract=dict(cohab_contract) if cohab_contract is not None else None,
    )

    bridge_manifest_kwargs = (
        {
            "state_mode": norm_bridge_state_mode,
            "enabled": True,
            "default_coeff": 1.0,
            "default_gate_deadzone": 0.24,
            "default_sensitization_kappa": 0.65,
            "marginal_max_delta_ratio": float(bridge_marginal_max_delta_ratio),
            "combined_max_delta_ratio": float(bridge_combined_max_delta_ratio),
            "include_marginal_when_zero": True,
        }
        if bridge_list
        else None
    )

    manifest, saved_files_summary = write_cartridge_bundle_files(
        output_dir,
        cfg,
        force_static_plasticity=True,
        faceted_concepts_rel_path="concepts/faceted_concepts.safetensors",
        bridge_caller_name="bridges",
        raw_section_overrides=raw_section_overrides,
        raw_tensor_sections=raw_tensor_sections,
        bridge_manifest_kwargs=bridge_manifest_kwargs,
        verify_reload=True,
    )

    assembly_report: Dict[str, Any] = {
        "version": manifest["version"],
        "name": str(name),
        "base_model": str(base_model),
        "clamp_mode": valid_mode,
        "sections": saved_files_summary,
        "plasticity": manifest["plasticity"],
    }
    if style_slices:
        assembly_report["style_clamp_mode"] = eff_style_clamp_mode
    if slot2_cognition_bank is not None:
        assembly_report["slot2_cognition"] = {
            "format": manifest.get("cognition", {}).get("format"),
            "layers": list(slot2_cognition_bank.layers),
            "num_clusters": int(slot2_cognition_bank.num_clusters),
            "score_mode": slot2_cognition_bank.score_mode,
            "gate_mode": slot2_cognition_bank.gate_mode,
            "router_mode": slot2_cognition_bank.router_mode,
            "router_ema_rho": float(slot2_cognition_bank.router_ema_rho),
        }
    if concept_atlas is not None:
        ca_rep: Dict[str, Any] = {
            "type": CONCEPT_ATLAS_V2_FORMAT_ID,
            "format": CONCEPT_ATLAS_V2_FORMAT_ID,
            "compiled": True,
            "world_id": concept_atlas.world_id,
            "num_capsules": concept_atlas.num_capsules,
            "source_pack_counts": concept_atlas.source_pack_counts(),
            "probe_layers": [int(l) for l in concept_atlas.probe_layers],
            "default_fusion_layers": [int(l) for l in concept_atlas.default_fusion_layers],
            "default_router_mode": concept_atlas.default_router_mode,
            "one_hop_mode": concept_atlas.one_hop_policy.mode,
            "weights_path": "concepts/concept_atlas_v2.safetensors",
            "config_path": "concepts/concept_atlas_v2_config.json",
        }
        if capsule_pack is not None:
            ca_rep["pack_id"] = capsule_pack.pack_id
            ca_rep["file"] = "concepts/capsules.jsonl"
            ca_rep["manifest_file"] = "concepts/capsule_pack_manifest.json"
        assembly_report["concepts"] = ca_rep
    elif concepts_config is not None:
        assembly_report["concepts"] = {
            "pack_id": concepts_config.pack_id,
            "num_entities": len(concepts_config.entities),
            "num_facets": len(concepts_config.facets),
            "file": "concepts/faceted_concepts.safetensors",
        }
    elif capsule_pack is not None:
        assembly_report["concepts"] = {
            "type": "concept_capsule_pack",
            "format": capsule_pack.format_id,
            "pack_id": capsule_pack.pack_id,
            "world_id": capsule_pack.world_id,
            "num_capsules": len(capsule_pack.capsules),
            "source_pack_counts": capsule_pack.source_pack_counts(),
            "file": "concepts/capsules.jsonl",
            "manifest_file": "concepts/capsule_pack_manifest.json",
        }
    if slot3_attitude_bank is not None:
        eff_lead = (
            slot3_lead_anti_spec
            if slot3_lead_anti_spec is not None
            else slot3_attitude_bank.lead_anti_spec
        )
        assembly_report["attitude"] = {
            "compiled": True,
            "format": manifest.get("attitude", {}).get("format"),
            "probe_layers": list(slot3_attitude_bank.probe_layers),
            "steer_layers": list(slot3_attitude_bank.steer_layers),
            "num_clusters": int(slot3_attitude_bank.num_clusters),
            "has_value_forest": slot3_attitude_bank.forest_topology is not None,
            "has_lead_anti": eff_lead is not None,
            "weights_path": "attitude/value_forest.safetensors",
        }
        if attitude_pack is not None:
            assembly_report["attitude"]["num_pairs"] = len(attitude_pack.pairs)
    elif attitude_pack is not None:
        att_rep: Dict[str, Any] = {
            "type": "attitude_scene_reply_pack",
            "format": attitude_pack.format_id,
            "pack_id": attitude_pack.pack_id,
            "book_title": attitude_pack.book_title,
            "language": attitude_pack.language,
            "num_pairs": len(attitude_pack.pairs),
            "polarity_counts": attitude_pack.polarity_counts(),
            "evidence_form_counts": attitude_pack.evidence_form_counts(),
            "d_off_bank_ref": attitude_pack.d_off_bank_ref,
            "compiled": bool(attitude_pack.compiled),
            "file": "attitude/scene_reply_pairs.jsonl",
            "manifest_file": "attitude/attitude_pack_manifest.json",
        }
        if attitude_meta is not None:
            for k, v in attitude_meta.items():
                if k not in att_rep:
                    att_rep[k] = v
        assembly_report["attitude"] = att_rep
    elif attitude_meta is not None:
        assembly_report["attitude"] = dict(attitude_meta)
    if cohab_contract is not None:
        assembly_report["cohab_contract"] = dict(cohab_contract)
    if bridge_list:
        assembly_report["bridges"] = {
            "count": len(bridge_list),
            "state_mode": norm_bridge_state_mode,
            "bridge_ids": [b.bridge_id for b in bridge_list],
            "sparsity": {b.bridge_id: b.sparsity_stats() for b in bridge_list},
        }
        if bridge_report is not None:
            assembly_report["bridges"]["report"] = bridge_report
    elif bridge_report is not None:
        assembly_report["bridges"] = {"count": 0, "report": bridge_report}

    if extra_report is not None:
        assembly_report["extra"] = extra_report

    with open(os.path.join(output_dir, "assembly_report.json"), "w", encoding="utf-8") as f:
        json.dump(assembly_report, f, ensure_ascii=False, indent=2)

    return output_dir


__all__ = [
    "BaseAttitudeAssembler",
    "assemble_v2_1_soul_cartridge",
    "find_entity_contaminated_features",
    "find_punctuation_dominated_features",
    "mine_bidirectional_slot_slice",
    "mine_pp_msae_style_slice",
]
