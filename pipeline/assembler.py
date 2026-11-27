"""
Unified Dual-Backend (`auto | mlx | torch`) LSA-Cartridge v2 Assembler (`pipeline/assembler.py`).

[BUG FIX & ARCHITECTURAL UPGRADE - Cartridge v2 SAE Style Slicing & Dual-Backend Parity]
1. Specific problems fixed:
   - Legacy `assembler.py` (MLX-only) and `assembler_pt.py` (PyTorch-only) extracted only the single
     final token (`hidden_states[-1]`) and computed a dense RepE mean-difference vector
     (`mean_pos - mean_neg`), conflating concrete book entities ("玫瑰", "沙漠", "小王子") with style.
   - Legacy `assembler_pt.py` indexed HuggingFace `outputs.hidden_states[layer_idx]`, causing an
     off-by-one layer mismatch relative to `layers[layer_idx]`, serialized non-portable `.pt` pickle
     files, and crashed on multimodal `Qwen3.5` model hierarchies (`model.language_model.layers`).
   - Legacy `global_concept1_vector` applied unconditional concept shifts across unrelated prompts.
2. Method / logic used to resolve:
   - Unified both backends through `pipeline.backends` (`create_backend`, `get_transformer_layers`,
     `extract_layer_activations`).
   - Upgraded Style extraction in `sae` mode to capture ALL non-special tokens across each paired
     `(positive, negative)` sentence (`exclude_special_tokens=True, pooling="none"`), encode them via
     off-the-shelf `PretrainedSAE`, and pass features through a Three-Stage Debiasing Sieve:
       * Filter 1 (Paired Same-Topic Differential Hedging): cancels shared topic/entity features whose
         positive and negative activations match (`delta_mean`, `delta_freq`, specificity & effect size).
       * Filter 2 (Cross-Sample Consistency >= 25%): filters single-sentence memorization outliers via
         sentence-level presence rate `pos_doc_freq >= min_consistency` (with safe multi-sentence
         relaxation when tiny datasets yield fewer than `M` strict features).
       * Filter 3 (Batched LLM Semantic Audit): classifies Top-100 candidates from Top-5 peak-highlighted
         snippets into `COGNITION_RHETORIC_SYNTAX` vs `CONCRETE_ENTITY_TOPIC`, hard-rejecting concrete
         entities/topics and keeping up to `M` (`--num_style_features`, default 32) style features.
   - Calibrates 75th-percentile `target_levels` and 10th-percentile TopK `empirical_thresholds`, slices
     unit-L2 decoder columns with `-W_enc_slice @ b_dec` folded offline into `b_enc_slice`, converges
     Concept steering to `lexical_match_only` `keyword_patch.safetensors`, and writes portable
     `.safetensors` + `manifest.json` (`version: "2.0"`), verified via `load_cartridge_bundle`.
3. Caveats for subsequent development:
   - Always keep `scale_stats_by_dec_norm=True` when calling `sae.slice_subdictionary` with raw
     `sae.encode(...)` statistics so decoder norm normalization preserves exact feature scales.
   - Never hardcode LLM API keys; Filter 3 resolves `CARTRIDGE_LLM_API_KEY` via `load_pipeline_config`
     / `LLMClient` and degrades cleanly when `--skip_llm_audit` is passed or no API key is configured.
"""

import argparse
import asyncio
import concurrent.futures
import inspect
import json
import logging
import os
import re
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from safetensors.numpy import save_file as save_safetensors_numpy

# Ensure repo root is importable when invoked directly as `python pipeline/assembler.py`
if not __package__:
    _REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from pipeline.backends import (
    CartridgeBackend,
    CartridgeRuntimeConfig,
    LayerActivationItem,
    create_backend,
    get_transformer_layers,
    load_cartridge_bundle,
    parse_layers,
)
from pipeline.backends.base import _load_tensor_dict_flexible
from pipeline.libs.config_loader import load_pipeline_config
from pipeline.libs.llm_client import LLMClient
from pipeline.libs.prompts import SAE_FEATURE_SEMANTIC_AUDIT_PROMPT
from pipeline.libs.sae_loader import (
    PretrainedSAE,
    load_pretrained_sae,
    save_sae_slice_safetensors,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("cartridge.assembler")


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fmt_layers(layers: Sequence[int]) -> str:
    if not layers:
        return "None"
    if len(layers) == 1:
        return str(layers[0])
    if list(layers) == list(range(layers[0], layers[-1] + 1)):
        return f"{layers[0]}-{layers[-1]}"
    return f"{layers[0]}..{layers[-1]}"


def _infer_base_model_name(model_path: str) -> str:
    base_name = os.path.basename(model_path.rstrip("/"))
    if "models--" in base_name:
        parts = base_name.split("--")
        if len(parts) >= 3:
            base_name = parts[-1]
    elif base_name and len(base_name) == 40 and "models--" in model_path:
        # Snapshot commit hash directory under models--Org--Model/snapshots/<sha>
        for seg in model_path.split(os.sep):
            if seg.startswith("models--"):
                parts = seg.split("--")
                if len(parts) >= 3:
                    base_name = parts[-1]
                    break
    base_name = re.sub(
        r"-(4bit|8bit|awq|gptq|1m-4bit|int4|int8|bnb).*$",
        "",
        base_name,
        flags=re.IGNORECASE,
    )
    return base_name or "UnknownModel"


def resolve_style_mode(style_mode: Optional[str], sae_source: Optional[str]) -> str:
    """
    Resolve effective style extraction mode (`'sae' | 'repe'`).
    Defaults to `'sae'` when `--sae_path` or `--sae_repo` is provided; otherwise falls back to
    `'repe'` with a clear warning unless `--style_mode sae` was explicitly requested.
    """
    has_sae = bool(sae_source and str(sae_source).strip())
    if style_mode is None:
        if has_sae:
            return "sae"
        logger.warning(
            "Neither --sae_path nor --sae_repo was provided; falling back to --style_mode repe "
            "(legacy v1 RepE vector mode). Pass --sae_path or --sae_repo for Cartridge v2 SAE slicing."
        )
        return "repe"

    norm_mode = style_mode.strip().lower()
    if norm_mode not in ("sae", "repe"):
        raise ValueError(f"Unsupported --style_mode '{style_mode}'. Expected 'sae' or 'repe'.")
    if norm_mode == "sae" and not has_sae:
        raise ValueError(
            "Explicit --style_mode sae requires --sae_path or --sae_repo to be provided."
        )
    return norm_mode


def _run_maybe_async(result_or_coro: Any) -> Any:
    """Execute an async coroutine safely from sync context, even if an event loop is already active."""
    if not inspect.iscoroutine(result_or_coro):
        return result_or_coro
    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        running_loop = None

    if running_loop is not None and running_loop.is_running():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, result_or_coro).result()
    return asyncio.run(result_or_coro)


def _decode_single_token(tokenizer: Any, token_id: int) -> str:
    try:
        decoded = tokenizer.decode([int(token_id)], skip_special_tokens=False)
        if isinstance(decoded, str):
            return decoded
    except TypeError:
        try:
            decoded = tokenizer.decode([int(token_id)])
            if isinstance(decoded, str):
                return decoded
        except Exception:
            pass
    except Exception:
        pass
    return f"<tok:{int(token_id)}>"


def _highlight_peak_token(sentence: str, peak_token: str) -> str:
    tok_clean = peak_token.strip()
    if tok_clean and tok_clean in sentence:
        return sentence.replace(tok_clean, f"«{tok_clean}»", 1)
    if peak_token and peak_token in sentence:
        return sentence.replace(peak_token, f"«{peak_token}»", 1)
    return f"{sentence} [peak: «{peak_token}»]"


def _parse_audit_classifications(raw_response: str) -> List[Dict[str, Any]]:
    if not raw_response or not raw_response.strip():
        return []
    cleaned = raw_response.strip()
    if cleaned.startswith("```"):
        nl = cleaned.find("\n")
        if nl != -1:
            cleaned = cleaned[nl + 1 :]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start_brace = cleaned.find("{")
        end_brace = cleaned.rfind("}")
        if start_brace != -1 and end_brace > start_brace:
            try:
                parsed = json.loads(cleaned[start_brace : end_brace + 1])
            except json.JSONDecodeError:
                return []
        else:
            return []

    if isinstance(parsed, dict):
        items = parsed.get("classifications", [])
        return items if isinstance(items, list) else []
    if isinstance(parsed, list):
        return parsed
    return []


def _resolve_audit_llm_client(
    llm_client: Optional[Any],
    config_path: str,
) -> Optional[Any]:
    """Resolve injected or configured `LLMClient` if it has usable credentials."""
    if llm_client is not None:
        if isinstance(llm_client, LLMClient):
            return llm_client if bool(llm_client.api_key) else None
        if hasattr(llm_client, "chat") and callable(llm_client.chat):
            api_key_attr = getattr(llm_client, "api_key", "injected")
            return llm_client if bool(api_key_attr) else None
        return None

    try:
        cfg = load_pipeline_config(config_path=config_path)
        client = LLMClient(cfg.get("llm", {}))
    except FileNotFoundError:
        client = LLMClient({})
    except Exception as e:
        logger.warning(f"Could not initialize LLMClient from '{config_path}': {e}")
        return None

    if not client.api_key:
        return None
    return client


def compute_style_sae_slice(
    backend: CartridgeBackend,
    model: Any,
    tokenizer: Any,
    style_data: Dict[str, Any],
    sae: PretrainedSAE,
    target_layer: int,
    num_style_features: int = 32,
    candidate_pool_size: int = 100,
    min_consistency: float = 0.25,
    skip_llm_audit: bool = False,
    llm_client: Optional[Any] = None,
    config_path: str = "pipeline/config.yaml",
    max_samples: int = 200,
    audit_batch_size: int = 20,
    threshold_quantile: float = 0.10,
    target_quantile: float = 0.75,
    pos_items_precomputed: Optional[List[LayerActivationItem]] = None,
    neg_items_precomputed: Optional[List[LayerActivationItem]] = None,
    paired_texts_precomputed: Optional[Tuple[List[str], List[str]]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Extract full-sequence non-special token activations on paired `(positive, negative)` style sentences,
    run the Three-Stage Debiasing Sieve, calibrate Soft Clamping target/threshold statistics, and slice
    a compact `M`-feature sub-dictionary (`style_sae_slice` + `style_features_report`).
    """
    if num_style_features <= 0:
        raise ValueError(f"num_style_features must be > 0, got {num_style_features}")
    if candidate_pool_size < num_style_features:
        candidate_pool_size = num_style_features

    if (
        pos_items_precomputed is not None
        and neg_items_precomputed is not None
        and paired_texts_precomputed is not None
    ):
        pos_texts, neg_texts = paired_texts_precomputed
        pos_items = pos_items_precomputed
        neg_items = neg_items_precomputed
    else:
        raw_pairs = style_data.get("data", [])
        pos_texts = []
        neg_texts = []
        for entry in raw_pairs:
            p_txt = str(entry.get("positive", "")).strip()
            n_txt = str(entry.get("negative", "")).strip()
            if not p_txt or not n_txt:
                continue
            if not list(tokenizer.encode(p_txt)) or not list(tokenizer.encode(n_txt)):
                continue
            pos_texts.append(p_txt)
            neg_texts.append(n_txt)
            if len(pos_texts) >= max_samples:
                break

        if not pos_texts:
            raise ValueError("No valid (positive, negative) text pairs found in style_data.")

        logger.info(
            f"[Style v2 SAE] Extracting sequence activations at layer {target_layer} "
            f"for {len(pos_texts)} paired positive/negative sentences..."
        )
        pos_items_raw = backend.extract_layer_activations(
            model,
            tokenizer,
            pos_texts,
            target_layer=target_layer,
            exclude_special_tokens=True,
            pooling="none",
        )
        neg_items_raw = backend.extract_layer_activations(
            model,
            tokenizer,
            neg_texts,
            target_layer=target_layer,
            exclude_special_tokens=True,
            pooling="none",
        )
        assert isinstance(pos_items_raw, list) and isinstance(neg_items_raw, list)
        pos_items = pos_items_raw
        neg_items = neg_items_raw

    num_pos_sents = len(pos_items)
    num_neg_sents = len(neg_items)
    if num_pos_sents == 0 or num_neg_sents == 0:
        raise ValueError("Sequence activation extraction produced zero valid items.")

    actual_d_model = int(pos_items[0].hidden_states.shape[-1])
    if actual_d_model != sae.d_model:
        raise ValueError(
            f"Model hidden dimension ({actual_d_model}) does not match SAE d_model ({sae.d_model})."
        )

    # Flatten token activations while tracking per-sentence token spans
    pos_spans: List[Tuple[int, int]] = []
    pos_cursor = 0
    for it in pos_items:
        n_tok = int(it.hidden_states.shape[0])
        pos_spans.append((pos_cursor, pos_cursor + n_tok))
        pos_cursor += n_tok

    neg_spans: List[Tuple[int, int]] = []
    neg_cursor = 0
    for it in neg_items:
        n_tok = int(it.hidden_states.shape[0])
        neg_spans.append((neg_cursor, neg_cursor + n_tok))
        neg_cursor += n_tok

    all_pos_hidden = np.concatenate([it.hidden_states for it in pos_items], axis=0)
    all_neg_hidden = np.concatenate([it.hidden_states for it in neg_items], axis=0)

    logger.info(
        f"[Style v2 SAE] Encoding {all_pos_hidden.shape[0]} positive tokens and "
        f"{all_neg_hidden.shape[0]} negative tokens through PretrainedSAE "
        f"(d_sae={sae.d_sae}, type={sae.sae_type})..."
    )
    f_pos_tokens = np.asarray(sae.encode(all_pos_hidden, return_numpy=True), dtype=np.float32)
    f_neg_tokens = np.asarray(sae.encode(all_neg_hidden, return_numpy=True), dtype=np.float32)

    # Per-sentence peak activations [N_sents, d_sae]
    pos_sent_max = np.zeros((num_pos_sents, sae.d_sae), dtype=np.float32)
    for s_idx, (st, ed) in enumerate(pos_spans):
        pos_sent_max[s_idx] = np.max(f_pos_tokens[st:ed], axis=0)

    neg_sent_max = np.zeros((num_neg_sents, sae.d_sae), dtype=np.float32)
    for s_idx, (st, ed) in enumerate(neg_spans):
        neg_sent_max[s_idx] = np.max(f_neg_tokens[st:ed], axis=0)

    # =========================================================================
    # Filter 1: Paired Same-Topic Differential Hedging
    # =========================================================================
    pos_mean = f_pos_tokens.mean(axis=0, dtype=np.float64)
    neg_mean = f_neg_tokens.mean(axis=0, dtype=np.float64)
    delta_mean = pos_mean - neg_mean

    pos_freq = (f_pos_tokens > 0.0).mean(axis=0, dtype=np.float64)
    neg_freq = (f_neg_tokens > 0.0).mean(axis=0, dtype=np.float64)
    delta_freq = pos_freq - neg_freq

    pos_doc_count = (pos_sent_max > 0.0).sum(axis=0)
    neg_doc_count = (neg_sent_max > 0.0).sum(axis=0)
    pos_doc_freq = pos_doc_count.astype(np.float64) / float(num_pos_sents)
    neg_doc_freq = neg_doc_count.astype(np.float64) / float(num_neg_sents)
    delta_doc_freq = pos_doc_freq - neg_doc_freq

    pos_sent_max_mean = pos_sent_max.mean(axis=0, dtype=np.float64)
    neg_sent_max_mean = neg_sent_max.mean(axis=0, dtype=np.float64)
    delta_sent_max = pos_sent_max_mean - neg_sent_max_mean

    # Normalized specificity in [-1, 1]: ~0 when concrete entities fire equally in pos & neg
    specificity = delta_mean / (pos_mean + neg_mean + 1e-8)
    sent_specificity = delta_sent_max / (pos_sent_max_mean + neg_sent_max_mean + 1e-8)

    pooled_var = 0.5 * (
        pos_sent_max.var(axis=0, dtype=np.float64) + neg_sent_max.var(axis=0, dtype=np.float64)
    )
    effect_size = delta_sent_max / np.sqrt(pooled_var + 1e-6)

    filter1_mask = (
        (delta_mean > 1e-6)
        & (delta_sent_max > 1e-6)
        & (specificity > 0.05)
        & (sent_specificity > 0.05)
    )

    freq_gain = np.maximum(delta_freq, 0.0) + 0.5 * np.maximum(delta_doc_freq, 0.0)
    composite_score = (
        np.maximum(delta_mean, 0.0)
        * np.maximum(specificity, 0.0)
        * (1.0 + np.maximum(effect_size, 0.0))
        * (0.5 + freq_gain + 0.5 * pos_doc_freq)
    )

    def _sort_feature_ids(mask: np.ndarray) -> List[int]:
        fids = np.flatnonzero(mask)
        if fids.size == 0:
            return []
        order = np.lexsort((fids, -composite_score[fids]))
        return [int(fids[i]) for i in order]

    num_filter1 = int(np.sum(filter1_mask))
    logger.info(f"[Style v2 SAE] Filter 1 (Differential Hedging): {num_filter1}/{sae.d_sae} passed.")
    if num_filter1 == 0:
        # Emergency fallback if positive and negative activations are nearly identical everywhere
        fallback_mask = delta_mean > 0.0
        if not np.any(fallback_mask):
            raise ValueError(
                "Zero SAE features exhibited positive differential activation (delta_mean > 0)."
            )
        filter1_mask = fallback_mask
        logger.warning(
            "[Style v2 SAE] Strict specificity check yielded 0 features; relaxed Filter 1 to delta_mean > 0."
        )

    # =========================================================================
    # Filter 2: Cross-Sample Consistency (pos_doc_freq >= min_consistency)
    # =========================================================================
    strict_mask = filter1_mask & (pos_doc_freq >= float(min_consistency) - 1e-9)
    strict_ids = _sort_feature_ids(strict_mask)
    consistency_relaxed = False

    if len(strict_ids) >= num_style_features:
        filtered_ids = strict_ids
    else:
        filtered_ids = list(strict_ids)
        if num_pos_sents < 4:
            relaxed_extra = _sort_feature_ids(filter1_mask & (~strict_mask))
            if relaxed_extra:
                consistency_relaxed = True
                logger.warning(
                    f"[Style v2 SAE] Tiny dataset ({num_pos_sents} < 4 samples) yielded "
                    f"{len(strict_ids)} strict features (< M={num_style_features}); "
                    f"appending {len(relaxed_extra)} relaxed Filter-1 features after strict passes."
                )
                filtered_ids.extend(relaxed_extra)
        else:
            # First relax only to multi-sentence features (pos_doc_count >= 2) so single-sentence
            # memorization outliers (pos_doc_count == 1) remain excluded whenever possible.
            multi_sent_mask = filter1_mask & (~strict_mask) & (pos_doc_count >= 2)
            multi_extra = _sort_feature_ids(multi_sent_mask)
            if multi_extra:
                consistency_relaxed = True
                logger.warning(
                    f"[Style v2 SAE] Only {len(strict_ids)} features met strict consistency "
                    f">={min_consistency:.2f} (< M={num_style_features}); appending "
                    f"{len(multi_extra)} multi-sentence features (pos_doc_count >= 2) after strict passes."
                )
                filtered_ids.extend(multi_extra)

            if len(filtered_ids) == 0:
                single_extra = _sort_feature_ids(filter1_mask & (~strict_mask))
                consistency_relaxed = True
                logger.warning(
                    "[Style v2 SAE] Zero features survived multi-sentence consistency; "
                    "falling back to single-sentence Filter-1 features to avoid empty slice."
                )
                filtered_ids.extend(single_extra)

    candidate_ids = filtered_ids[:candidate_pool_size]
    logger.info(
        f"[Style v2 SAE] Filter 2 (Consistency >= {min_consistency:.2f}): "
        f"{len(strict_ids)} strict passes, {len(candidate_ids)} candidates entering pool."
    )

    # =========================================================================
    # Top-5 Snippet Collection & Filter 3: Batched LLM Semantic Audit
    # =========================================================================
    candidate_records: List[Dict[str, Any]] = []
    for cand_rank, fid in enumerate(candidate_ids):
        sent_scores = pos_sent_max[:, fid]
        active_sents = np.flatnonzero(sent_scores > 0.0)
        if active_sents.size > 0:
            sorted_sents = active_sents[np.argsort(-sent_scores[active_sents])][:5]
        else:
            sorted_sents = np.array([], dtype=np.int64)

        top_snippets: List[Dict[str, Any]] = []
        for s_idx_np in sorted_sents:
            s_idx = int(s_idx_np)
            st, ed = pos_spans[s_idx]
            sent_feat_acts = f_pos_tokens[st:ed, fid]
            rel_peak = int(np.argmax(sent_feat_acts))
            peak_val = float(sent_feat_acts[rel_peak])
            peak_tid = int(pos_items[s_idx].token_ids[rel_peak])
            peak_tok = _decode_single_token(tokenizer, peak_tid)
            sent_text = pos_texts[s_idx]
            top_snippets.append(
                {
                    "sentence_idx": s_idx,
                    "text": sent_text,
                    "highlighted": _highlight_peak_token(sent_text, peak_tok),
                    "peak_token": peak_tok,
                    "peak_token_id": peak_tid,
                    "peak_activation": round(peak_val, 4),
                }
            )

        candidate_records.append(
            {
                "feature_id": int(fid),
                "candidate_rank": cand_rank + 1,
                "composite_score": float(composite_score[fid]),
                "delta_mean": float(delta_mean[fid]),
                "delta_freq": float(delta_freq[fid]),
                "pos_doc_freq": float(pos_doc_freq[fid]),
                "neg_doc_freq": float(neg_doc_freq[fid]),
                "top_snippets": top_snippets,
            }
        )

    rejected_entity_features: List[Dict[str, Any]] = []
    selected_records: List[Dict[str, Any]] = []

    active_llm = None if skip_llm_audit else _resolve_audit_llm_client(llm_client, config_path)
    if skip_llm_audit:
        audit_status = "skipped"
        logger.info("[Style v2 SAE] Filter 3 (LLM Semantic Audit) skipped via --skip_llm_audit.")
        for rec in candidate_records[:num_style_features]:
            peak_preview = (
                rec["top_snippets"][0]["peak_token"].strip() if rec["top_snippets"] else "n/a"
            )
            rec_copy = dict(rec)
            rec_copy["category"] = "UNAUDITED_STATISTICAL_TOP"
            rec_copy["label"] = f"Statistical style candidate (peak token '{peak_preview}')"
            selected_records.append(rec_copy)
    elif active_llm is None:
        audit_status = "skipped_no_api_key"
        logger.warning(
            "[Style v2 SAE] No CARTRIDGE_LLM_API_KEY configured; skipping online Filter 3 LLM audit "
            f"and selecting statistical Top-{num_style_features} from Filter 1+2."
        )
        for rec in candidate_records[:num_style_features]:
            peak_preview = (
                rec["top_snippets"][0]["peak_token"].strip() if rec["top_snippets"] else "n/a"
            )
            rec_copy = dict(rec)
            rec_copy["category"] = "UNAUDITED_STATISTICAL_TOP"
            rec_copy["label"] = f"Statistical style candidate (peak token '{peak_preview}')"
            selected_records.append(rec_copy)
    else:
        audit_status = "completed"
        eff_batch = max(1, int(audit_batch_size))
        unclassified_fallbacks: List[Dict[str, Any]] = []

        logger.info(
            f"[Style v2 SAE] Running Filter 3 (LLM Semantic Audit) on up to {len(candidate_records)} "
            f"candidates in batches of {eff_batch}..."
        )
        for b_start in range(0, len(candidate_records), eff_batch):
            if len(selected_records) >= num_style_features:
                break
            batch = candidate_records[b_start : b_start + eff_batch]
            payload_items = [
                {
                    "feature_id": r["feature_id"],
                    "pos_doc_freq": round(r["pos_doc_freq"], 3),
                    "delta_mean": round(r["delta_mean"], 4),
                    "top_snippets": [
                        {
                            "peak_token": s["peak_token"],
                            "snippet": s["highlighted"],
                        }
                        for s in r["top_snippets"]
                    ],
                }
                for r in batch
            ]
            prompt_str = SAE_FEATURE_SEMANTIC_AUDIT_PROMPT.format(
                features_payload=json.dumps(payload_items, ensure_ascii=False, indent=2)
            )
            messages = [{"role": "user", "content": prompt_str}]
            raw_resp = _run_maybe_async(active_llm.chat(messages, temperature=0.0, json_mode=True))
            parsed_items = _parse_audit_classifications(raw_resp)

            verdict_by_id: Dict[int, Dict[str, Any]] = {}
            for item in parsed_items:
                if not isinstance(item, dict) or "feature_id" not in item:
                    continue
                try:
                    verdict_by_id[int(item["feature_id"])] = item
                except (TypeError, ValueError):
                    continue

            for rec in batch:
                fid = rec["feature_id"]
                verdict = verdict_by_id.get(fid)
                if verdict is None:
                    rec_fb = dict(rec)
                    rec_fb["category"] = "UNCLASSIFIED_FALLBACK"
                    rec_fb["label"] = f"Unclassified statistical feature #{fid}"
                    unclassified_fallbacks.append(rec_fb)
                    continue

                cat_raw = str(verdict.get("category", "")).strip().upper()
                label_str = (
                    str(verdict.get("label", "")).strip() or f"Audited SAE style feature #{fid}"
                )
                if "ENTITY" in cat_raw or "TOPIC" in cat_raw:
                    rejected_entity_features.append(
                        {
                            "feature_id": fid,
                            "candidate_rank": rec["candidate_rank"],
                            "category": "CONCRETE_ENTITY_TOPIC",
                            "label": label_str,
                            "peak_token": (
                                rec["top_snippets"][0]["peak_token"] if rec["top_snippets"] else ""
                            ),
                        }
                    )
                elif (
                    cat_raw == "COGNITION_RHETORIC_SYNTAX"
                    or "COGNITION" in cat_raw
                    or "RHETORIC" in cat_raw
                    or "SYNTAX" in cat_raw
                ):
                    if len(selected_records) < num_style_features:
                        rec_ok = dict(rec)
                        rec_ok["category"] = "COGNITION_RHETORIC_SYNTAX"
                        rec_ok["label"] = label_str
                        selected_records.append(rec_ok)
                else:
                    # Unknown category label -> conservatively reject as potential topic leak
                    rejected_entity_features.append(
                        {
                            "feature_id": fid,
                            "candidate_rank": rec["candidate_rank"],
                            "category": cat_raw or "UNKNOWN_REJECTED",
                            "label": label_str,
                        }
                    )

        if not selected_records and unclassified_fallbacks:
            audit_status = "fallback_api_error"
            logger.warning(
                "[Style v2 SAE] LLM audit returned no valid classifications; falling back to "
                "unclassified statistical candidates (excluding any explicitly rejected entities)."
            )
            selected_records = unclassified_fallbacks[:num_style_features]

        logger.info(
            f"[Style v2 SAE] Filter 3 complete: selected {len(selected_records)} "
            f"COGNITION_RHETORIC_SYNTAX features, hard-rejected {len(rejected_entity_features)} "
            f"CONCRETE_ENTITY_TOPIC features."
        )

    if not selected_records:
        raise RuntimeError(
            "Zero style features survived the Three-Stage Debiasing Sieve (all candidates were "
            "rejected as CONCRETE_ENTITY_TOPIC). Try increasing --candidate_pool_size."
        )

    # =========================================================================
    # Threshold Calibration & Sub-Dictionary Slicing
    # =========================================================================
    selected_indices = [int(r["feature_id"]) for r in selected_records]
    target_levels_raw = np.zeros(len(selected_indices), dtype=np.float32)
    for pos_i, fid in enumerate(selected_indices):
        pos_col = f_pos_tokens[:, fid]
        active_vals = pos_col[pos_col > 0.0]
        if active_vals.size > 0:
            target_levels_raw[pos_i] = float(np.quantile(active_vals, target_quantile))

    all_pos_neg_acts = np.concatenate([f_pos_tokens, f_neg_tokens], axis=0)
    empirical_thresholds_raw = sae.calibrate_empirical_thresholds(
        all_pos_neg_acts,
        selected_indices,
        quantile=threshold_quantile,
    )

    slice_dict = sae.slice_subdictionary(
        feature_indices=selected_indices,
        target_levels=target_levels_raw,
        empirical_thresholds=empirical_thresholds_raw,
        dtype="float32",
        scale_stats_by_dec_norm=True,
    )

    orig_dec_norms = np.maximum(
        np.linalg.norm(sae.W_dec[:, selected_indices].astype(np.float64), axis=0),
        1e-8,
    )

    report_features: List[Dict[str, Any]] = []
    for idx_i, rec in enumerate(selected_records):
        report_features.append(
            {
                "feature_id": int(rec["feature_id"]),
                "rank": idx_i + 1,
                "candidate_rank": int(rec["candidate_rank"]),
                "composite_score": round(float(rec["composite_score"]), 6),
                "delta_mean": round(float(rec["delta_mean"]), 6),
                "delta_freq": round(float(rec["delta_freq"]), 6),
                "pos_doc_freq": round(float(rec["pos_doc_freq"]), 6),
                "neg_doc_freq": round(float(rec["neg_doc_freq"]), 6),
                "target_level_raw": round(float(target_levels_raw[idx_i]), 6),
                "target_level_scaled": round(float(slice_dict["target_levels"][idx_i]), 6),
                "theta_raw": round(float(empirical_thresholds_raw[idx_i]), 6),
                "theta_scaled": round(float(slice_dict["theta_slice"][idx_i]), 6),
                "decoder_col_norm_orig": round(float(orig_dec_norms[idx_i]), 6),
                "category": str(rec["category"]),
                "label": str(rec["label"]),
                "top_snippets": rec["top_snippets"],
            }
        )

    report_dict: Dict[str, Any] = {
        "version": "2.0",
        "anchor_layer": int(target_layer),
        "sae_type": sae.sae_type,
        "sae_top_k": int(sae.top_k),
        "d_model": int(sae.d_model),
        "d_sae": int(sae.d_sae),
        "num_paired_samples": num_pos_sents,
        "num_pos_tokens": int(f_pos_tokens.shape[0]),
        "num_neg_tokens": int(f_neg_tokens.shape[0]),
        "min_consistency": float(min_consistency),
        "consistency_relaxed": bool(consistency_relaxed),
        "audit_status": audit_status,
        "num_selected_features": len(selected_indices),
        "rejected_entity_features": rejected_entity_features,
        "features": report_features,
    }
    return slice_dict, report_dict


def compute_style_vector(
    backend: CartridgeBackend,
    model: Any,
    tokenizer: Any,
    style_data: Dict[str, Any],
    target_layer: int,
    max_samples: int = 200,
) -> np.ndarray:
    """Compute legacy v1 RepE dense mean-difference vector `[d_model]` via symmetric backend."""
    logger.info(f"[Style RepE] Computing dense style vector at layer {target_layer}...")
    pairs = [
        (str(item.get("positive", "")).strip(), str(item.get("negative", "")).strip())
        for item in style_data.get("data", [])
        if str(item.get("positive", "")).strip() and str(item.get("negative", "")).strip()
    ][:max_samples]
    if not pairs:
        raise ValueError("No valid (positive, negative) samples found in style_data.")

    pos_texts = [p for p, _ in pairs]
    neg_texts = [n for _, n in pairs]
    pos_states = backend.extract_layer_activations(
        model, tokenizer, pos_texts, target_layer=target_layer, pooling="last"
    )
    neg_states = backend.extract_layer_activations(
        model, tokenizer, neg_texts, target_layer=target_layer, pooling="last"
    )
    assert isinstance(pos_states, np.ndarray) and isinstance(neg_states, np.ndarray)
    style_vec = np.mean(pos_states, axis=0) - np.mean(neg_states, axis=0)
    return np.ascontiguousarray(style_vec, dtype=np.float32)


def compute_concept_vectors(
    backend: CartridgeBackend,
    model: Any,
    tokenizer: Any,
    keyword_data: Dict[str, Any],
    target_layer: int,
) -> Dict[str, np.ndarray]:
    """
    Compute per-term concept meaning shift vectors (`Meaning(Book) - Meaning(Dictionary)`)
    at `target_layer` using `backend.extract_layer_activations(..., pooling='last')`.
    """
    entries = keyword_data.get("data", []) if isinstance(keyword_data, dict) else []
    terms: List[str] = []
    book_texts: List[str] = []
    dict_texts: List[str] = []

    for item in entries:
        term = str(item.get("term", "")).strip()
        book_desc = str(item.get("book_style", "")).strip()
        dict_desc = str(item.get("dictionary_style", "")).strip()
        if not term or not book_desc or not dict_desc:
            continue
        terms.append(term)
        book_texts.append(f"The definition of {term} is: {book_desc}")
        dict_texts.append(f"The definition of {term} is: {dict_desc}")

    if not terms:
        return {}

    logger.info(
        f"[Concept v2] Computing {len(terms)} lexical concept patches at layer {target_layer}..."
    )
    start_states = backend.extract_layer_activations(
        model, tokenizer, book_texts, target_layer=target_layer, pooling="last"
    )
    end_states = backend.extract_layer_activations(
        model, tokenizer, dict_texts, target_layer=target_layer, pooling="last"
    )
    assert isinstance(start_states, np.ndarray) and isinstance(end_states, np.ndarray)

    concept_patches: Dict[str, np.ndarray] = {}
    for idx, term in enumerate(terms):
        delta = start_states[idx] - end_states[idx]
        concept_patches[term] = np.ascontiguousarray(delta, dtype=np.float32)
    return concept_patches


def _package_logic_prompt(logic_source: Optional[str], final_output_dir: str) -> Tuple[bool, int]:
    """
    Copy or convert `logic_source` into `logic_prompt.safetensors` inside `final_output_dir`.
    Returns `(was_packaged, num_soft_tokens)`.
    """
    default_tokens = 20
    if not logic_source or not os.path.isfile(logic_source):
        return False, default_tokens

    dest_path = os.path.join(final_output_dir, "logic_prompt.safetensors")
    ext = os.path.splitext(logic_source)[1].lower()
    td = _load_tensor_dict_flexible(logic_source)
    lvec = td.get("logic_prompt")
    if lvec is None and td:
        lvec = next(iter(td.values()))

    num_soft = int(lvec.shape[0]) if (lvec is not None and lvec.ndim >= 1) else default_tokens
    if ext == ".safetensors" and os.path.abspath(logic_source) != os.path.abspath(dest_path):
        shutil.copy2(logic_source, dest_path)
        logger.info(f"Copied logic_prompt.safetensors from {logic_source}")
        return True, num_soft
    elif ext == ".safetensors":
        return True, num_soft
    elif lvec is not None:
        save_safetensors_numpy(
            {"logic_prompt": np.ascontiguousarray(lvec, dtype=np.float32)},
            dest_path,
        )
        logger.info(f"Converted legacy {logic_source} -> {dest_path}")
        return True, num_soft
    return False, default_tokens


def assemble_cartridge(
    model_path: str,
    style_data: Dict[str, Any],
    keyword_data: Optional[Dict[str, Any]] = None,
    logic_data: Optional[Dict[str, Any]] = None,
    backend_name: str = "auto",
    precision: str = "auto",
    auto_download: bool = False,
    style_mode: Optional[str] = None,
    sae_path: Optional[str] = None,
    sae_repo: Optional[str] = None,
    sae_filename: Optional[str] = None,
    sae_topk: Optional[int] = None,
    style_layer: str = "20",
    concept_layer: str = "8",
    num_style_features: int = 32,
    candidate_pool_size: int = 100,
    min_consistency: float = 0.25,
    skip_llm_audit: bool = False,
    config_path: str = "pipeline/config.yaml",
    content_name: str = "小王子",
    output_dir: Optional[str] = None,
    logic_source: Optional[str] = None,
    backend: Optional[CartridgeBackend] = None,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    sae: Optional[PretrainedSAE] = None,
    llm_client: Optional[Any] = None,
) -> CartridgeRuntimeConfig:
    """
    End-to-end Cartridge v2.0 (or legacy RepE) assembly pipeline across `MLXBackend` & `TorchBackend`.
    Returns the verified `CartridgeRuntimeConfig` loaded back from `final_output_dir`.
    """
    sae_source = sae_path or sae_repo or ("in_memory_sae" if sae is not None else None)
    eff_style_mode = resolve_style_mode(style_mode, sae_source)

    if backend is None:
        backend = create_backend(backend=backend_name, precision=precision)
    if model is None or tokenizer is None:
        logger.info(
            f"Loading model '{model_path}' via backend='{backend.name}' (precision='{precision}')..."
        )
        model, tokenizer = backend.load_model_and_tokenizer(
            model_path=model_path,
            auto_download=auto_download,
        )

    max_layers = len(get_transformer_layers(model))
    style_layers = parse_layers(style_layer, max_layers=max_layers)
    concept_layers = parse_layers(concept_layer, max_layers=max_layers)
    if not style_layers:
        raise ValueError(f"Parsed empty style_layers from '{style_layer}'.")
    anchor_style_layer = style_layers[0]

    base_model_name = _infer_base_model_name(model_path)
    meta_source = os.path.basename(str(style_data.get("meta", {}).get("source", ""))).replace(
        ".txt", ""
    )
    resolved_content_name = meta_source or content_name or "Generic"

    if output_dir:
        final_output_dir = output_dir
    else:
        mode_tag = "V2" if eff_style_mode == "sae" else backend.name.upper()
        dir_name = (
            f"{base_model_name}_{resolved_content_name}_"
            f"S{fmt_layers(style_layers)}_C{fmt_layers(concept_layers)}_{mode_tag}"
        )
        final_output_dir = os.path.join("cartridges", dir_name)

    os.makedirs(final_output_dir, exist_ok=True)
    logger.info(f"Output Cartridge Directory: {final_output_dir}")

    files_list: List[str] = []
    selected_count = 0

    # --- 1. Style Component (v2 SAE Slice or v1 RepE Vector) ---
    if eff_style_mode == "sae":
        pos_items_pre: Optional[List[LayerActivationItem]] = None
        neg_items_pre: Optional[List[LayerActivationItem]] = None
        paired_texts_pre: Optional[Tuple[List[str], List[str]]] = None

        if sae is None:
            raw_pairs = style_data.get("data", [])
            p_list, n_list = [], []
            for entry in raw_pairs:
                pt = str(entry.get("positive", "")).strip()
                nt = str(entry.get("negative", "")).strip()
                if pt and nt and list(tokenizer.encode(pt)) and list(tokenizer.encode(nt)):
                    p_list.append(pt)
                    n_list.append(nt)
                    if len(p_list) >= 200:
                        break
            if not p_list:
                raise ValueError("No valid (positive, negative) pairs in style_data.")

            logger.info(
                f"[Style v2 SAE] Extracting layer {anchor_style_layer} sequence activations "
                f"({len(p_list)} pairs)..."
            )
            p_raw = backend.extract_layer_activations(
                model,
                tokenizer,
                p_list,
                target_layer=anchor_style_layer,
                exclude_special_tokens=True,
                pooling="none",
            )
            n_raw = backend.extract_layer_activations(
                model,
                tokenizer,
                n_list,
                target_layer=anchor_style_layer,
                exclude_special_tokens=True,
                pooling="none",
            )
            assert isinstance(p_raw, list) and isinstance(n_raw, list)
            pos_items_pre = p_raw
            neg_items_pre = n_raw
            paired_texts_pre = (p_list, n_list)
            inferred_d_model = int(pos_items_pre[0].hidden_states.shape[-1])

            concrete_sae_src = sae_path or sae_repo
            assert concrete_sae_src is not None
            logger.info(
                f"[Style v2 SAE] Loading PretrainedSAE from '{concrete_sae_src}' "
                f"(layer={anchor_style_layer}, filename={sae_filename}, top_k={sae_topk})..."
            )
            sae = load_pretrained_sae(
                path_or_repo=concrete_sae_src,
                layer=anchor_style_layer,
                filename=sae_filename,
                top_k=sae_topk,
                d_model=inferred_d_model,
            )

        slice_dict, report_dict = compute_style_sae_slice(
            backend=backend,
            model=model,
            tokenizer=tokenizer,
            style_data=style_data,
            sae=sae,
            target_layer=anchor_style_layer,
            num_style_features=num_style_features,
            candidate_pool_size=candidate_pool_size,
            min_consistency=min_consistency,
            skip_llm_audit=skip_llm_audit,
            llm_client=llm_client,
            config_path=config_path,
            pos_items_precomputed=pos_items_pre,
            neg_items_precomputed=neg_items_pre,
            paired_texts_precomputed=paired_texts_pre,
        )
        selected_count = int(slice_dict["feature_indices"].shape[0])

        slice_path = os.path.join(final_output_dir, "style_sae_slice.safetensors")
        save_sae_slice_safetensors(
            slice_path,
            slice_dict,
            metadata={
                "version": "2.0",
                "anchor_layer": str(anchor_style_layer),
                "sae_type": str(sae.sae_type),
                "num_features": str(selected_count),
            },
        )
        files_list.append("style_sae_slice.safetensors")

        report_path = os.path.join(final_output_dir, "style_features_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report_dict, f, indent=2, ensure_ascii=False)
        files_list.append("style_features_report.json")
        logger.info(
            f"Saved style_sae_slice.safetensors ({selected_count} features) & style_features_report.json"
        )
    else:
        style_vec = compute_style_vector(
            backend=backend,
            model=model,
            tokenizer=tokenizer,
            style_data=style_data,
            target_layer=anchor_style_layer,
        )
        save_safetensors_numpy(
            {"style_vector": style_vec},
            os.path.join(final_output_dir, "style_vector.safetensors"),
        )
        files_list.append("style_vector.safetensors")
        logger.info("Saved style_vector.safetensors")

    # --- 2. Concept Component (`keyword_patch.safetensors` with lexical_match_only convergence) ---
    concept_patches: Dict[str, np.ndarray] = {}
    if concept_layers and keyword_data and keyword_data.get("data"):
        anchor_concept_layer = concept_layers[0]
        concept_patches = compute_concept_vectors(
            backend=backend,
            model=model,
            tokenizer=tokenizer,
            keyword_data=keyword_data,
            target_layer=anchor_concept_layer,
        )
        if concept_patches:
            save_safetensors_numpy(
                concept_patches,
                os.path.join(final_output_dir, "keyword_patch.safetensors"),
            )
            files_list.append("keyword_patch.safetensors")
            logger.info(f"Saved keyword_patch.safetensors ({len(concept_patches)} terms)")

            if eff_style_mode == "repe":
                global_vec = np.mean(np.stack(list(concept_patches.values()), axis=0), axis=0)
                save_safetensors_numpy(
                    {"global_concept1_vector": np.ascontiguousarray(global_vec, dtype=np.float32)},
                    os.path.join(final_output_dir, "global_concept1_vector.safetensors"),
                )
                files_list.append("global_concept1_vector.safetensors")

    # --- 3. Logic Store & Optional Distilled Soft Prompt ---
    if logic_data is not None:
        with open(os.path.join(final_output_dir, "logic_store.json"), "w", encoding="utf-8") as f:
            json.dump(logic_data, f, indent=2, ensure_ascii=False)
        files_list.append("logic_store.json")

    logic_packaged, num_soft_tokens = _package_logic_prompt(logic_source, final_output_dir)
    if logic_packaged:
        files_list.append("logic_prompt.safetensors")

    # --- 4. Manifest v2.0 (or RepE) Serialization & Load Verification ---
    if eff_style_mode == "sae":
        manifest: Dict[str, Any] = {
            "version": "2.0",
            "name": resolved_content_name,
            "base_model": base_model_name,
            "framework": backend.name,
            "style": {
                "type": "sae_soft_clamp",
                "layer": anchor_style_layer,
                "layers": style_layers,
                "file": "style_sae_slice.safetensors",
                "report_file": "style_features_report.json",
                "num_features": selected_count,
                "clamp_mode": "softplus_floor",
                "default_alpha": 1.0,
                "beta": 4.0,
                "max_delta_ratio": 0.25,
            },
            "concept": {
                "layers": concept_layers,
                "file": "keyword_patch.safetensors",
                "mode": "lexical_match_only",
                "default_coeff": 0.5,
            },
            "logic": {
                "file": "logic_prompt.safetensors",
                "num_soft_tokens": num_soft_tokens,
                "trained_via": "kl_distillation",
            },
            "layers": {
                "style": style_layers,
                "concept": concept_layers,
            },
            "files": files_list,
        }
    else:
        manifest = {
            "version": "1.0",
            "name": resolved_content_name,
            "base_model": base_model_name,
            "framework": backend.name,
            "style": {
                "type": "repe_vector",
                "layer": anchor_style_layer,
                "layers": style_layers,
                "file": "style_vector.safetensors",
                "default_coeff": 0.5,
            },
            "concept": {
                "layers": concept_layers,
                "file": "keyword_patch.safetensors",
                "mode": "lexical_match_only",
                "default_coeff": 0.5,
            },
            "logic": {
                "file": "logic_prompt.safetensors",
                "num_soft_tokens": num_soft_tokens,
            },
            "layers": {
                "style": style_layers,
                "concept": concept_layers,
            },
            "files": files_list,
        }

    manifest_path = os.path.join(final_output_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    verified_bundle = load_cartridge_bundle(final_output_dir)
    logger.info(
        f"Cartridge Assembly ({backend.name}, mode={eff_style_mode}, version={verified_bundle.version}) Complete!"
    )
    return verified_bundle


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LSA-Cartridge v2 Unified Dual-Backend Assembler (MLX & PyTorch/CUDA)"
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "mlx", "torch"],
        default="auto",
        help="Execution backend ('auto' | 'mlx' | 'torch', default: 'auto')",
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=["auto", "bf16", "fp16", "8bit", "4bit"],
        default="auto",
        help="Model loading precision for TorchBackend (default: 'auto')",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Local path or HuggingFace repo ID for the base model",
    )
    parser.add_argument(
        "--auto_download",
        action="store_true",
        help="Allow downloading base model weights from HuggingFace Hub if not cached locally",
    )
    parser.add_argument(
        "--style_mode",
        type=str,
        choices=["sae", "repe"],
        default=None,
        help="Style extraction mode ('sae' default when --sae_path/--sae_repo provided, else 'repe')",
    )
    parser.add_argument(
        "--sae_path",
        type=str,
        default=None,
        help="Local file/directory path (or HF repo ID) for PretrainedSAE weights",
    )
    parser.add_argument(
        "--sae_repo",
        type=str,
        default=None,
        help="HuggingFace Hub repo ID for PretrainedSAE (e.g. Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50)",
    )
    parser.add_argument(
        "--sae_filename",
        type=str,
        default=None,
        help="Optional explicit SAE weight filename inside directory or HF repo",
    )
    parser.add_argument(
        "--sae_topk",
        type=int,
        default=None,
        help="Optional explicit Top-K override for TopK SAEs",
    )
    parser.add_argument(
        "--style_layer",
        type=str,
        default="20",
        help="Target layer(s) for Style (default: '20'; style_layers[0] is anchor layer)",
    )
    parser.add_argument(
        "--concept_layer",
        type=str,
        default="8",
        help="Target layer(s) for Concepts (default: '8')",
    )
    parser.add_argument(
        "--num_style_features",
        type=int,
        default=32,
        help="Number of debiased SAE style features M to retain (default: 32)",
    )
    parser.add_argument(
        "--candidate_pool_size",
        type=int,
        default=100,
        help="Candidate pool size entering Filter 3 LLM semantic audit (default: 100)",
    )
    parser.add_argument(
        "--min_consistency",
        type=float,
        default=0.25,
        help="Minimum positive sentence presence rate for Filter 2 (default: 0.25)",
    )
    parser.add_argument(
        "--skip_llm_audit",
        action="store_true",
        help="Skip online LLM Filter 3 semantic audit for deterministic/offline runs",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default="pipeline/config.yaml",
        help="Path to pipeline config YAML for LLM audit credentials (default: 'pipeline/config.yaml')",
    )
    parser.add_argument(
        "--content_name",
        type=str,
        default="小王子",
        help="Content subdirectory name under pipeline/output/<content_name>/",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Optional explicit output directory override for the assembled cartridge",
    )
    parser.add_argument(
        "--logic_source",
        type=str,
        default=None,
        help="Optional path to logic_prompt.safetensors (or legacy .pt) to package",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> Optional[CartridgeRuntimeConfig]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Validate --style_mode / --sae_path / --sae_repo early before heavy model loading
    try:
        resolve_style_mode(args.style_mode, args.sae_path or args.sae_repo)
    except ValueError as e:
        parser.error(str(e))

    style_path = os.path.join("pipeline", "output", args.content_name, "style_data.json")
    keyword_path = os.path.join("pipeline", "output", args.content_name, "keyword_data.json")
    logic_path = os.path.join("pipeline", "output", args.content_name, "logic_data.json")

    if not os.path.isfile(style_path):
        logger.error(f"Required style data file not found: {style_path}")
        return None

    style_data = load_json(style_path)
    keyword_data = load_json(keyword_path) if os.path.isfile(keyword_path) else {"data": []}
    logic_data = load_json(logic_path) if os.path.isfile(logic_path) else {"data": []}

    return assemble_cartridge(
        model_path=args.model_path,
        style_data=style_data,
        keyword_data=keyword_data,
        logic_data=logic_data,
        backend_name=args.backend,
        precision=args.precision,
        auto_download=args.auto_download,
        style_mode=args.style_mode,
        sae_path=args.sae_path,
        sae_repo=args.sae_repo,
        sae_filename=args.sae_filename,
        sae_topk=args.sae_topk,
        style_layer=args.style_layer,
        concept_layer=args.concept_layer,
        num_style_features=args.num_style_features,
        candidate_pool_size=args.candidate_pool_size,
        min_consistency=args.min_consistency,
        skip_llm_audit=args.skip_llm_audit,
        config_path=args.config_path,
        content_name=args.content_name,
        output_dir=args.output_dir,
        logic_source=args.logic_source,
    )


if __name__ == "__main__":
    main()
