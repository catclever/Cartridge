"""
Cartridge v2.2 Slot 5 Dormant Synaptic Bridge Three-Tier Verifier (`pipeline/miners/bridges/bridge_verifier.py`).

Implements:
  - Tier 1 (Pure-NumPy Prefill Truth Table & Neutral Census):
    `compute_bridge_seq_gate_np`, `evaluate_bridge_truth_table_from_acts`,
    and `verify_bridge_truth_table_prefill`.
  - Tier 2 (Teacher-Forcing Counterfactual `Delta-LogProb(C)` Hollow-Bridge Filter + PPL Gate):
    `compute_continuation_logprob_and_ppl` and `verify_bridge_counterfactual_logprob`.
  - Tier 3 (Entity Leakage Scanner & Pack-Time Quarantine):
    `scan_entity_leakage` and `filter_and_certify_bridges`.
"""

import copy
import math
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from pipeline.runtime.backend_abc import CartridgeBackend, create_backend
from pipeline.runtime.bundle_io import CartridgeRuntimeConfig
from pipeline.runtime.slices import SynapticBridgeItem
from pipeline.evaluate import _sequence_token_nll_np, compute_topic_leakage_rate

VALID_CELL_KEYS: Tuple[str, ...] = ("00", "10", "01", "11")


def _encode_text_ids(tokenizer: Any, text: str, *, add_special_tokens: bool) -> List[int]:
    try:
        return [int(t) for t in tokenizer.encode(text, add_special_tokens=add_special_tokens)]
    except TypeError:
        return [int(t) for t in tokenizer.encode(text)]


def compute_bridge_seq_gate_np(
    bridge: SynapticBridgeItem,
    src_acts: np.ndarray,
    *,
    skip_prefix: int = 0,
) -> float:
    """
    Compute the exact `#010` Slot 5 causal cummax + deadzone tanh bridge gate score `max(s_bridge)`
    for a sequence of source-layer hidden states `src_acts` of shape `[L, d_model]`.
    """
    h = np.asarray(src_acts, dtype=np.float32)
    if h.ndim == 1:
        h = h[None, :]
    elif h.ndim > 2:
        h = h.reshape(-1, h.shape[-1])
    if h.shape[0] == 0:
        return 0.0
    if h.shape[1] != bridge.d_model:
        raise ValueError(
            f"Bridge '{bridge.bridge_id}' expected src_acts d_model={bridge.d_model}, got {h.shape}."
        )

    seq_len = int(h.shape[0])
    pre_a = h @ bridge.A_W_enc.T + bridge.effective_probe_bias_A()
    f_a = np.maximum(pre_a, 0.0) * (pre_a > bridge.A_theta).astype(np.float32)
    norm_a = np.clip(f_a / np.maximum(bridge.A_ref_levels_p75, 1e-4), 0.0, 3.0).astype(np.float32)

    pre_b = h @ bridge.B_W_enc.T + bridge.effective_probe_bias_B()
    f_b = np.maximum(pre_b, 0.0) * (pre_b > bridge.B_theta).astype(np.float32)
    norm_b = np.clip(f_b / np.maximum(bridge.B_ref_levels_p75, 1e-4), 0.0, 3.0).astype(np.float32)

    n_skip = max(0, int(skip_prefix))
    if n_skip > 0 and seq_len > n_skip:
        norm_a[:n_skip] = 0.0
        norm_b[:n_skip] = 0.0

    a_cum = np.maximum.accumulate(norm_a, axis=0)
    b_cum = np.maximum.accumulate(norm_b, axis=0)
    phi_t = (a_cum[:, :, None] * b_cum[:, None, :]).reshape(seq_len, bridge.k_a * bridge.k_b)
    u_t = phi_t @ bridge.M_pos.T
    s_raw = np.tanh(u_t / (bridge.C_target_levels_pos[None, :] + 1e-6))
    s_bridge = np.where(s_raw > float(bridge.gate_deadzone), s_raw, 0.0).astype(np.float32)
    return float(np.max(s_bridge)) if s_bridge.size > 0 else 0.0


def evaluate_bridge_truth_table_from_acts(
    bridge: SynapticBridgeItem,
    seq_acts_by_cell: Mapping[str, Sequence[np.ndarray]],
    neutral_seq_acts: Sequence[np.ndarray] = (),
    *,
    skip_prefix: int = 0,
    margin: float = 0.10,
    max_neutral_false_fire_rate: float = 0.05,
) -> Dict[str, Any]:
    """
    Evaluate Tier 1 `2x2` conjunctive truth-table gate separation and neutral census
    false-fire rate directly from pre-extracted `src_layer` sequence hidden states.
    """
    for ck in VALID_CELL_KEYS:
        if ck not in seq_acts_by_cell:
            raise KeyError(f"seq_acts_by_cell missing required cell key {ck!r}.")

    scores_by_cell: Dict[str, List[float]] = {}
    for ck in VALID_CELL_KEYS:
        scores_by_cell[ck] = [
            compute_bridge_seq_gate_np(bridge, seq, skip_prefix=skip_prefix)
            for seq in seq_acts_by_cell[ck]
        ]

    neutral_scores = [
        compute_bridge_seq_gate_np(bridge, seq, skip_prefix=skip_prefix)
        for seq in (neutral_seq_acts or ())
    ]

    mean_00 = float(np.mean(scores_by_cell["00"])) if scores_by_cell["00"] else 0.0
    mean_10 = float(np.mean(scores_by_cell["10"])) if scores_by_cell["10"] else 0.0
    mean_01 = float(np.mean(scores_by_cell["01"])) if scores_by_cell["01"] else 0.0
    mean_11 = float(np.mean(scores_by_cell["11"])) if scores_by_cell["11"] else 0.0

    off_scores = scores_by_cell["00"] + scores_by_cell["10"] + scores_by_cell["01"]
    off_false_fire_rate = (
        float(sum(1 for s in off_scores if s > 0.0) / len(off_scores)) if off_scores else 0.0
    )
    neutral_false_fire_rate = (
        float(sum(1 for s in neutral_scores if s > 0.0) / len(neutral_scores))
        if neutral_scores
        else 0.0
    )

    max_off_mean = max(mean_00, mean_10, mean_01)
    gap_s = float(mean_11 - max_off_mean)

    failure_reasons: List[str] = []
    if not scores_by_cell["11"]:
        failure_reasons.append("empty_cell_11")
    if mean_11 <= float(bridge.gate_deadzone):
        failure_reasons.append(
            f"cell_11_below_deadzone(mean_s_11={mean_11:.4f} <= deadzone={bridge.gate_deadzone:.4f})"
        )
    if gap_s < float(margin):
        failure_reasons.append(f"insufficient_gate_gap(gap_s={gap_s:.4f} < margin={margin:.4f})")
    if off_false_fire_rate > float(max_neutral_false_fire_rate):
        failure_reasons.append(
            f"off_cell_leakage(rate={off_false_fire_rate:.4f} > {max_neutral_false_fire_rate:.4f}, "
            f"10={mean_10:.4f}, 01={mean_01:.4f}, 00={mean_00:.4f})"
        )
    if neutral_false_fire_rate > float(max_neutral_false_fire_rate):
        failure_reasons.append(
            f"neutral_false_fire(rate={neutral_false_fire_rate:.4f} > {max_neutral_false_fire_rate:.4f})"
        )

    passed_tier1 = len(failure_reasons) == 0
    return {
        "bridge_id": bridge.bridge_id,
        "mean_s_00": mean_00,
        "mean_s_10": mean_10,
        "mean_s_01": mean_01,
        "mean_s_11": mean_11,
        "max_off_mean": float(max_off_mean),
        "gap_s": gap_s,
        "off_false_fire_rate": off_false_fire_rate,
        "neutral_false_fire_rate": neutral_false_fire_rate,
        "num_neutral": len(neutral_scores),
        "passed_tier1": passed_tier1,
        "failure_reasons": failure_reasons,
    }


def verify_bridge_truth_table_prefill(
    bridge: SynapticBridgeItem,
    backend: CartridgeBackend,
    model: Any,
    tokenizer: Any,
    texts_by_cell: Mapping[str, Sequence[str]],
    neutral_texts: Sequence[str] = (),
    *,
    skip_prefix: int = 0,
    margin: float = 0.10,
    max_neutral_false_fire_rate: float = 0.05,
) -> Dict[str, Any]:
    """
    Extract `src_layer` sequence activations in a single deduplicated pass and evaluate
    Tier 1 `2x2` truth-table separation + neutral census false-fire rate.
    """
    for ck in VALID_CELL_KEYS:
        if ck not in texts_by_cell:
            raise KeyError(f"texts_by_cell missing required cell key {ck!r}.")

    unique_texts: List[str] = []
    seen = set()
    for ck in VALID_CELL_KEYS:
        for txt in texts_by_cell[ck]:
            s = str(txt)
            if s and s not in seen:
                seen.add(s)
                unique_texts.append(s)
    for txt in neutral_texts or ():
        s = str(txt)
        if s and s not in seen:
            seen.add(s)
            unique_texts.append(s)

    acts_by_text: Dict[str, np.ndarray] = {}
    if unique_texts:
        backend.remove_hooks(model)
        items = backend.extract_layer_activations(
            model=model,
            tokenizer=tokenizer,
            texts=unique_texts,
            target_layer=bridge.src_layer,
            exclude_special_tokens=True,
            pooling="none",
        )
        for txt, item in zip(unique_texts, items):
            acts_by_text[txt] = np.asarray(item.hidden_states, dtype=np.float32)

    seq_acts_by_cell = {
        ck: [acts_by_text[str(t)] for t in texts_by_cell[ck] if str(t) in acts_by_text]
        for ck in VALID_CELL_KEYS
    }
    neutral_acts = [acts_by_text[str(t)] for t in (neutral_texts or ()) if str(t) in acts_by_text]

    return evaluate_bridge_truth_table_from_acts(
        bridge=bridge,
        seq_acts_by_cell=seq_acts_by_cell,
        neutral_seq_acts=neutral_acts,
        skip_prefix=skip_prefix,
        margin=margin,
        max_neutral_false_fire_rate=max_neutral_false_fire_rate,
    )


def _align_prompt_continuation_ids(
    tokenizer: Any,
    prompt: str,
    continuation: str,
) -> Tuple[List[int], int]:
    """Build `[prompt + continuation]` token IDs and return `(eval_ids, cont_start_pos)`."""
    eos_id = getattr(tokenizer, "eos_token_id", None)
    prompt_ids = _encode_text_ids(tokenizer, prompt, add_special_tokens=True)
    full_ids = _encode_text_ids(tokenizer, prompt + continuation, add_special_tokens=True)

    if (
        eos_id is not None
        and prompt_ids
        and prompt_ids[-1] == eos_id
        and full_ids
        and full_ids[-1] == eos_id
    ):
        strip_prompt = prompt_ids[:-1]
        strip_full = full_ids[:-1]
        if len(strip_full) > len(strip_prompt) and strip_full[: len(strip_prompt)] == strip_prompt:
            return strip_full, len(strip_prompt)
        cont_ids = _encode_text_ids(tokenizer, continuation, add_special_tokens=False)
        if cont_ids and cont_ids[-1] == eos_id:
            cont_ids = cont_ids[:-1]
        return strip_prompt + cont_ids, len(strip_prompt)

    if len(full_ids) > len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
        return full_ids, len(prompt_ids)

    cont_ids = _encode_text_ids(tokenizer, continuation, add_special_tokens=False)
    return prompt_ids + cont_ids, len(prompt_ids)


def compute_continuation_logprob_and_ppl(
    prompt: str,
    continuation: str,
    *,
    use_bridge: bool = False,
    bridge: Optional[SynapticBridgeItem] = None,
    backend: Optional[Union[str, CartridgeBackend]] = None,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    logprob_fn: Optional[Callable[[str, str, bool], Tuple[float, float]]] = None,
    cartridge_config: Optional[CartridgeRuntimeConfig] = None,
) -> Tuple[float, float]:
    """
    Compute Teacher-Forcing `(sum_logprob, token_ppl)` of `continuation` given `prompt`
    on MLX, PyTorch, or an injected `logprob_fn(prompt, continuation, use_bridge)`.
    """
    if logprob_fn is not None:
        sum_lp, ppl = logprob_fn(prompt, continuation, bool(use_bridge))
        return float(sum_lp), float(ppl)

    if model is None or tokenizer is None:
        raise ValueError(
            "compute_continuation_logprob_and_ppl requires either `logprob_fn` or (`model`, `tokenizer`)."
        )

    if backend is None:
        b_name = "mlx" if type(model).__module__.startswith("mlx") else "torch"
        eff_backend = create_backend(b_name)
    elif isinstance(backend, str):
        eff_backend = create_backend(backend)
    else:
        eff_backend = backend

    eval_ids, start_pos = _align_prompt_continuation_ids(tokenizer, prompt, continuation)
    if len(eval_ids) <= max(1, start_pos):
        return 0.0, 1.0

    cfg = cartridge_config
    if use_bridge and cfg is None:
        if bridge is None:
            raise ValueError("`bridge` (or `cartridge_config`) must be provided when use_bridge=True.")
        cfg = CartridgeRuntimeConfig(
            name=f"verify_{bridge.bridge_id}",
            version="2.0",
            clamp_mode=bridge.clamp_mode,
            bridges=[bridge],
            skip_prefix_positions=bridge.skip_prefix_positions,
        )

    eff_backend.remove_hooks(model)
    try:
        soft_prefix_len = 0
        if use_bridge and cfg is not None:
            eff_backend.attach_cartridge(
                model=model,
                config=cfg,
                tokenizer=tokenizer,
                prompt_text=prompt,
            )
            prefixed_ids = eff_backend.prepare_token_ids_with_prefixes(
                eval_ids, cfg, tokenizer=tokenizer
            )
            soft_prefix_len = len(prefixed_ids) - len(eval_ids)
            eval_ids = prefixed_ids

        nll = _sequence_token_nll_np(eff_backend, model, eval_ids)
        cont_start_idx = max(1, start_pos + soft_prefix_len) - 1
        cont_nll = nll[cont_start_idx:]
        if cont_nll.size == 0:
            return 0.0, 1.0
        sum_lp = float(-np.sum(cont_nll))
        mean_nll = float(np.mean(cont_nll))
        ppl = float(math.exp(min(mean_nll, 50.0)))
        return sum_lp, ppl
    finally:
        eff_backend.remove_hooks(model)


def _normalize_continuation_item(
    item: Union[Mapping[str, Any], Tuple[str, str, str], Sequence[str]],
) -> Tuple[str, str, str]:
    if isinstance(item, Mapping):
        p = str(item.get("prompt_11") or item.get("prompt") or "").strip()
        t = str(item.get("target_c") or item.get("target") or "").strip()
        f = str(item.get("foil_c") or item.get("foil") or "").strip()
        return p, t, f
    seq = list(item)
    if len(seq) != 3:
        raise ValueError(f"Expected 3 elements (prompt_11, target_c, foil_c), got {len(seq)}.")
    return str(seq[0]).strip(), str(seq[1]).strip(), str(seq[2]).strip()


def verify_bridge_counterfactual_logprob(
    bridge: SynapticBridgeItem,
    continuations: Sequence[Union[Mapping[str, Any], Tuple[str, str, str]]],
    *,
    backend: Optional[Union[str, CartridgeBackend]] = None,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    logprob_fn: Optional[Callable[[str, str, bool], Tuple[float, float]]] = None,
    max_active_ppl_ratio: float = 1.25,
    min_margin_gain: float = 0.05,
) -> Dict[str, Any]:
    """
    Tier 2 Teacher-Forcing counterfactual `Delta-LogProb(C)` verification & hollow-bridge filter.

    Computes `causal_margin_gain = (lp_bridge(target|p) - lp_base(target|p)) -
    (lp_bridge(foil|p) - lp_base(foil|p))` and checks `active_ppl_ratio <= max_active_ppl_ratio`.
    """
    details: List[Dict[str, Any]] = []
    margin_gains: List[float] = []
    delta_targets: List[float] = []
    delta_foils: List[float] = []
    ppl_ratios: List[float] = []

    for raw_item in continuations or ():
        prompt_11, target_c, foil_c = _normalize_continuation_item(raw_item)
        if not prompt_11 or not target_c or not foil_c:
            continue

        lp_base_t, ppl_base_t = compute_continuation_logprob_and_ppl(
            prompt_11,
            target_c,
            use_bridge=False,
            bridge=bridge,
            backend=backend,
            model=model,
            tokenizer=tokenizer,
            logprob_fn=logprob_fn,
        )
        lp_br_t, ppl_br_t = compute_continuation_logprob_and_ppl(
            prompt_11,
            target_c,
            use_bridge=True,
            bridge=bridge,
            backend=backend,
            model=model,
            tokenizer=tokenizer,
            logprob_fn=logprob_fn,
        )
        lp_base_f, _ = compute_continuation_logprob_and_ppl(
            prompt_11,
            foil_c,
            use_bridge=False,
            bridge=bridge,
            backend=backend,
            model=model,
            tokenizer=tokenizer,
            logprob_fn=logprob_fn,
        )
        lp_br_f, _ = compute_continuation_logprob_and_ppl(
            prompt_11,
            foil_c,
            use_bridge=True,
            bridge=bridge,
            backend=backend,
            model=model,
            tokenizer=tokenizer,
            logprob_fn=logprob_fn,
        )

        delta_t = float(lp_br_t - lp_base_t)
        delta_f = float(lp_br_f - lp_base_f)
        margin_gain = float(delta_t - delta_f)
        ppl_ratio = float(ppl_br_t / max(ppl_base_t, 1e-12))

        delta_targets.append(delta_t)
        delta_foils.append(delta_f)
        margin_gains.append(margin_gain)
        ppl_ratios.append(ppl_ratio)
        details.append(
            {
                "prompt_11": prompt_11,
                "delta_logprob_target": delta_t,
                "delta_logprob_foil": delta_f,
                "causal_margin_gain": margin_gain,
                "ppl_base_target": float(ppl_base_t),
                "ppl_bridge_target": float(ppl_br_t),
                "ppl_ratio": ppl_ratio,
            }
        )

    mean_margin = float(np.mean(margin_gains)) if margin_gains else 0.0
    mean_dt = float(np.mean(delta_targets)) if delta_targets else 0.0
    mean_df = float(np.mean(delta_foils)) if delta_foils else 0.0
    active_ppl_ratio = float(np.mean(ppl_ratios)) if ppl_ratios else 1.0
    max_ppl_obs = float(np.max(ppl_ratios)) if ppl_ratios else 1.0

    is_hollow = bool(mean_margin < float(min_margin_gain))
    passed_ppl_gate = bool(active_ppl_ratio <= float(max_active_ppl_ratio))

    failure_reasons: List[str] = []
    if not details:
        failure_reasons.append("no_valid_continuations")
    else:
        if is_hollow:
            failure_reasons.append(
                f"hollow_bridge(causal_margin_gain={mean_margin:.4f} < min={min_margin_gain:.4f})"
            )
        if not passed_ppl_gate:
            failure_reasons.append(
                f"ppl_gate_exceeded(active_ppl_ratio={active_ppl_ratio:.4f} > max={max_active_ppl_ratio:.4f})"
            )

    return {
        "bridge_id": bridge.bridge_id,
        "num_continuations": len(details),
        "mean_causal_margin_gain": mean_margin,
        "mean_delta_logprob_target": mean_dt,
        "mean_delta_logprob_foil": mean_df,
        "active_ppl_ratio": active_ppl_ratio,
        "max_active_ppl_ratio_observed": max_ppl_obs,
        "is_hollow": is_hollow,
        "passed_ppl_gate": passed_ppl_gate,
        "passed_tier2": len(failure_reasons) == 0,
        "failure_reasons": failure_reasons,
        "details": details,
    }


def scan_entity_leakage(
    texts: Sequence[str],
    forbidden_terms: Sequence[str],
    *,
    prompts: Optional[Sequence[str]] = None,
    max_leakage_rate: float = 0.0,
) -> Dict[str, Any]:
    """
    Tier 3 entity leakage scanner across consequence strings or generated continuations,
    reusing `pipeline.evaluate.compute_topic_leakage_rate`.
    """
    report = compute_topic_leakage_rate(
        responses=list(texts),
        source_entities=list(forbidden_terms),
        prompts=list(prompts) if prompts is not None else None,
    )
    rate = float(report.get("response_leakage_rate", 0.0))
    total_hits = int(report.get("total_entity_hits", 0))
    report["leaked"] = bool(total_hits > 0)
    report["passed_leakage"] = bool(rate <= float(max_leakage_rate))
    return report


def _lookup_report_for_bridge(
    reports: Optional[Union[Mapping[str, Dict[str, Any]], Sequence[Dict[str, Any]]]],
    bridge_id: str,
    idx: int,
) -> Optional[Dict[str, Any]]:
    if reports is None:
        return None
    if isinstance(reports, Mapping):
        return reports.get(bridge_id)
    if 0 <= idx < len(reports):
        item = reports[idx]
        if isinstance(item, dict) and item.get("bridge_id") in (None, bridge_id):
            return item
        for cand in reports:
            if isinstance(cand, dict) and cand.get("bridge_id") == bridge_id:
                return cand
    return None


def filter_and_certify_bridges(
    bridges: Sequence[SynapticBridgeItem],
    tier1_reports: Union[Mapping[str, Dict[str, Any]], Sequence[Dict[str, Any]]],
    tier2_reports: Optional[Union[Mapping[str, Dict[str, Any]], Sequence[Dict[str, Any]]]] = None,
    leakage_reports: Optional[Union[Mapping[str, Dict[str, Any]], Sequence[Dict[str, Any]]]] = None,
    *,
    max_leakage_rate: float = 0.0,
) -> Tuple[List[SynapticBridgeItem], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Certify bridges passing all provided verification tiers (Tier 1 truth-table, optional
    Tier 2 counterfactual log-prob, optional Tier 3 entity leakage) and quarantine failures.
    """
    certified: List[SynapticBridgeItem] = []
    quarantined: List[Dict[str, Any]] = []

    for idx, br in enumerate(bridges):
        reasons: List[str] = []
        t1 = _lookup_report_for_bridge(tier1_reports, br.bridge_id, idx)
        t2 = _lookup_report_for_bridge(tier2_reports, br.bridge_id, idx)
        lk = _lookup_report_for_bridge(leakage_reports, br.bridge_id, idx)

        if t1 is None:
            reasons.append("missing_tier1_report")
        elif not bool(t1.get("passed_tier1", False)):
            t1_reasons = t1.get("failure_reasons") or ["tier1_failed"]
            reasons.extend(f"tier1:{r}" for r in t1_reasons)

        if t2 is not None and not bool(t2.get("passed_tier2", False)):
            t2_reasons = t2.get("failure_reasons") or ["tier2_failed"]
            reasons.extend(f"tier2:{r}" for r in t2_reasons)

        if lk is not None:
            lk_rate = float(lk.get("response_leakage_rate", 0.0))
            lk_ok = bool(lk.get("passed_leakage", lk_rate <= float(max_leakage_rate)))
            if not lk_ok or lk_rate > float(max_leakage_rate):
                counts = lk.get("entity_counts") or {}
                reasons.append(
                    f"tier3:entity_leakage(rate={lk_rate:.4f}, hits={dict(counts)})"
                )

        if reasons:
            quarantined.append(
                {
                    "bridge_id": br.bridge_id,
                    "rule_name": br.rule_name,
                    "src_layer": int(br.src_layer),
                    "dst_layer": int(br.dst_layer),
                    "reasons": reasons,
                    "tier1": t1,
                    "tier2": t2,
                    "leakage": lk,
                }
            )
        else:
            certified.append(br)

    summary = {
        "total": len(bridges),
        "certified_count": len(certified),
        "quarantined_count": len(quarantined),
        "certified_ids": [b.bridge_id for b in certified],
        "quarantined_ids": [q["bridge_id"] for q in quarantined],
        "quarantined": quarantined,
    }
    return certified, quarantined, summary


_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9_]{3,}")
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


def _extract_discriminative_terms(text: str, other_text: str = "") -> List[str]:
    """Extract clean English words and CJK 2-char phrases from `text`, excluding exact overlaps with `other_text`."""
    raw = str(text or "").strip()
    if not raw:
        return []
    terms: List[str] = []
    seen = set()
    for w in _LATIN_WORD_RE.findall(raw):
        wl = w.lower()
        if wl not in seen:
            seen.add(wl)
            terms.append(wl)
    for span in _CJK_SPAN_RE.findall(raw):
        if len(span) <= 4:
            if span not in seen:
                seen.add(span)
                terms.append(span)
        else:
            for i in range(len(span) - 1):
                bg = span[i : i + 2]
                if bg not in seen:
                    seen.add(bg)
                    terms.append(bg)
    if other_text:
        other_lower = str(other_text).lower()
        filtered = [t for t in terms if t.lower() not in other_lower]
        if filtered:
            return filtered[:12]
    return terms[:12]


def _clean_probe_keywords(
    raw_keywords: Any,
    fallback_text: str,
    contrast_text: str = "",
) -> List[str]:
    if raw_keywords is not None:
        if isinstance(raw_keywords, str):
            items = [s.strip() for s in re.split(r"[,，\n]+", raw_keywords) if s.strip()]
        else:
            items = [str(s).strip() for s in raw_keywords if str(s).strip()]
        deduped: List[str] = []
        seen = set()
        for item in items:
            low = item.lower()
            if low not in seen:
                seen.add(low)
                deduped.append(item)
        if deduped:
            return deduped
    return _extract_discriminative_terms(fallback_text, contrast_text)


def verify_bridge_blind_generation(
    bridge: SynapticBridgeItem,
    blind_probes: Sequence[Mapping[str, Any]],
    *,
    backend: Any = None,
    model: Any = None,
    tokenizer: Any = None,
    generate_fn: Optional[Callable[[str, bool], str]] = None,
    base_cartridge: Optional[CartridgeRuntimeConfig] = None,
    max_tokens: int = 160,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """
    Verify open-ended blind non-leading generation with `bridge` attached vs baseline/base_cartridge.

    Supports either an injected `generate_fn(prompt, use_bridge)` or a live `(backend, model, tokenizer)`.
    Returns keyword hit gain, foil suppression, trigger rate, and `per_probe` verbatim generations.
    """
    if generate_fn is None and (model is None or tokenizer is None):
        raise ValueError(
            "verify_bridge_blind_generation requires either `generate_fn` or (`model`, `tokenizer`)."
        )

    eff_backend = backend
    if generate_fn is None:
        if eff_backend is None:
            b_name = "mlx" if type(model).__module__.startswith("mlx") else "torch"
            eff_backend = create_backend(b_name)
        elif isinstance(eff_backend, str):
            eff_backend = create_backend(eff_backend)

        if base_cartridge is not None:
            bridge_cfg = copy.deepcopy(base_cartridge)
            bridge_cfg.bridges = [
                b for b in bridge_cfg.bridges if b.bridge_id != bridge.bridge_id
            ] + [bridge]
            bridge_cfg.bridges_enabled = True
            if bridge_cfg.bridge_coeff <= 0.0:
                bridge_cfg.bridge_coeff = 1.0
        else:
            bridge_cfg = CartridgeRuntimeConfig(
                name=f"blind_verify_{bridge.bridge_id}",
                version="2.0",
                clamp_mode=bridge.clamp_mode,
                bridges=[bridge],
                skip_prefix_positions=bridge.skip_prefix_positions,
            )
    else:
        bridge_cfg = None

    per_probe: List[Dict[str, Any]] = []
    for raw_probe in blind_probes or ():
        if not isinstance(raw_probe, Mapping):
            raise ValueError(f"Expected Mapping in blind_probes, got {type(raw_probe).__name__}.")
        prompt = str(raw_probe.get("prompt_11") or raw_probe.get("prompt") or "").strip()
        if not prompt:
            continue
        target_c = str(raw_probe.get("target_c") or raw_probe.get("target") or "").strip()
        foil_c = str(raw_probe.get("foil_c") or raw_probe.get("foil") or "").strip()
        target_kws = _clean_probe_keywords(raw_probe.get("target_keywords"), target_c, foil_c)
        foil_kws = _clean_probe_keywords(raw_probe.get("foil_keywords"), foil_c, target_c)

        if generate_fn is not None:
            base_text = str(generate_fn(prompt, False))
            bridge_text = str(generate_fn(prompt, True))
            triggered = bool(bridge_text != base_text)
        else:
            base_text = str(
                eff_backend.generate(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    cartridge=base_cartridge,
                    max_tokens=int(max_tokens),
                    temperature=float(temperature),
                )
            )
            bridge_text = str(
                eff_backend.generate(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    cartridge=bridge_cfg,
                    max_tokens=int(max_tokens),
                    temperature=float(temperature),
                )
            )
            tel: Dict[str, Any] = {}
            if hasattr(eff_backend, "get_last_bridge_telemetry"):
                tel = (eff_backend.get_last_bridge_telemetry() or {}).get(bridge.bridge_id, {})
            triggered = bool(tel.get("triggered", bridge_text != base_text))

        base_low = base_text.lower()
        bridge_low = bridge_text.lower()
        base_t_hits = sum(1 for kw in target_kws if kw.lower() in base_low)
        bridge_t_hits = sum(1 for kw in target_kws if kw.lower() in bridge_low)
        target_hit_gain = int(bridge_t_hits - base_t_hits)

        base_f_hits = sum(1 for kw in foil_kws if kw.lower() in base_low)
        bridge_f_hits = sum(1 for kw in foil_kws if kw.lower() in bridge_low)
        foil_suppression = int(base_f_hits - bridge_f_hits)

        per_probe.append(
            {
                "prompt": prompt,
                "base_text": base_text,
                "bridge_text": bridge_text,
                "target_keywords": target_kws,
                "foil_keywords": foil_kws,
                "base_target_hits": base_t_hits,
                "bridge_target_hits": bridge_t_hits,
                "target_hit_gain": target_hit_gain,
                "base_foil_hits": base_f_hits,
                "bridge_foil_hits": bridge_f_hits,
                "foil_suppression": foil_suppression,
                "triggered": triggered,
            }
        )

    num_probes = len(per_probe)
    triggered_count = sum(1 for p in per_probe if p["triggered"])
    total_t_gain = sum(p["target_hit_gain"] for p in per_probe)
    total_f_supp = sum(p["foil_suppression"] for p in per_probe)
    mean_t_gain = float(total_t_gain / num_probes) if num_probes else 0.0
    mean_f_supp = float(total_f_supp / num_probes) if num_probes else 0.0
    trigger_rate = float(triggered_count / num_probes) if num_probes else 0.0

    return {
        "bridge_id": bridge.bridge_id,
        "num_probes": num_probes,
        "triggered_count": triggered_count,
        "trigger_rate": trigger_rate,
        "total_target_hit_gain": int(total_t_gain),
        "mean_target_hit_gain": mean_t_gain,
        "total_foil_suppression": int(total_f_supp),
        "mean_foil_suppression": mean_f_supp,
        "passed_blind_generation": bool(num_probes > 0 and total_t_gain > 0),
        "per_probe": per_probe,
    }


__all__ = [
    "VALID_CELL_KEYS",
    "compute_bridge_seq_gate_np",
    "compute_continuation_logprob_and_ppl",
    "evaluate_bridge_truth_table_from_acts",
    "filter_and_certify_bridges",
    "scan_entity_leakage",
    "verify_bridge_blind_generation",
    "verify_bridge_counterfactual_logprob",
    "verify_bridge_truth_table_prefill",
]
