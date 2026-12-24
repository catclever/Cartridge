"""
Cross-Model Generation-Free Auto Golden Layer Finder (`#032` V3 Formula)
(`pipeline/miners/attitude/layer_finder.py`).

Provides fast, zero-SAE, generation-free mid-to-deep golden layer discovery across
arbitrary open causal decoder architectures (`Qwen3`, `Qwen3.5` Gated DeltaNet hybrid,
`Gemma 2/3/4` sliding/full hybrid, `Qwen2.5`, `Llama 3`) behind Cartridge's dual
`MLXBackend` / `TorchBackend` interface:

1. **Architecture-Aware Candidate Layer Resolver (`resolve_candidate_layers`)**:
   - Inspects `backend.list_all_layer_types(...)` (or `list_all_layer_types(...)` fallback).
   - Unconditionally rejects `linear_attention` (Qwen3.5 Gated DeltaNet / SSM) layers via
     `ValueError`, even if explicitly passed via `explicit_layers`.
   - Enforces depth window `[min_depth_frac, max_depth_frac]` (default `[0.35, 0.75]`),
     symmetric sparse-hybrid fallback around `0.55 * num_layers`, and endpoint-preserving
     `full_attention`-prioritized subsampling when count exceeds `max_candidate_layers`.

2. **Pure-NumPy Woodbury-Fisher & 30-Prototype Stress Primitives**:
   - `fit_woodbury_fisher_direction`: Exact Dual-Gram Woodbury identity regularized Fisher
     discriminant preserving natural layer RMS scale (NEVER divides by `rms_l` before
     Fisher fitting!).
   - `measure_30proto_union_margin`: 10x3 prototype union-bound deadzone margin stress test.
   - `spearman_rank_correlation`: Exact pure-NumPy Spearman correlation with average ranks
     for ties.

3. **Generation-Free V3 Dual-Metric Scoring (`score_layers_generation_free`)**:
   - **Strict Zero-Leakage Invariant**: Scoring and ranking NEVER read ground-truth labels
     or `eval_group_hint` / `domain` / `polarity`.
   - **Pure-Objective Deadzone Iron Law**: Hard `max_off` deadzone calibration uses ONLY
     pure objective `d_off_objective` (+ causal prefix states) — NEVER `sieved_neutral` or
     literary/everyday narratives when `d_off_objective` is present.
   - Exact `#032` V3 centroid-scale downstream geometry + upstream deadzone headroom +
     `0.70 * downstream_norm + 0.30 * upstream_norm` fusion under strict `safety_pass`.

4. **Chat-Aligned Capture Bundle, Disk Cache Reuse & CLI (`python -m pipeline.miners.attitude.layer_finder`)**:
   - Chat-template formatted prompts (`format_messages_for_tokenizer`), `[u0, u1)` latest-user
     span pooling with `outlier_multiplier=5.0`, and exact reply-only token slicing after
     `prompt_len`.
   - Compressed `.npz` + `meta.json` + `discovery_result.json` disk cache keyed on
     `(model_repo, selected_layers, pack_fingerprint)` for zero redundant forward passes.
   - `--dry-run-smoke` synthetic 28L smoke mode (zero HF weights) and `--export-slice`
     zero-SAE production ValueForest export.

Pure NumPy at module top-level: ZERO top-level `mlx` or `torch` imports.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import (
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import numpy as np

from pipeline.libs.hf_resolver import validate_v2_1_precision
from pipeline.miners.attitude.d_off_bank import get_d_off_objective_prompts
from pipeline.miners.attitude.schema import (
    AttitudeSceneReplyPack,
    SceneReplyPair,
    load_attitude_pack,
)
from pipeline.miners.book_soul_ledger import BookSoulLedger, load_book_soul_ledger
from pipeline.runtime.backend_abc import (
    assert_no_linear_attention_layers,
    create_backend,
    get_transformer_layers,
    list_all_layer_types,
    normalize_attention_type_label,
)
from pipeline.runtime.chat_window import (
    _find_latest_user_turn_bounds,
    format_messages_for_tokenizer,
    get_special_token_ids,
    has_chat_turn_marker,
    resolve_chat_role_token_ids,
)
from pipeline.runtime.slices import LayerActivationItem


# ---------------------------------------------------------------------------
# Constants & Pure-NumPy Linear Algebra Helpers
# ---------------------------------------------------------------------------

LEGAL_ATTENTION_POLICIES: Tuple[str, ...] = ("full_attention_only", "non_linear")
LAYER_FINDER_CACHE_SCHEMA_VERSION: str = "cartridge_layer_finder_cache_v1"

_STORY_WRAPPED_TECH_EXCLUSIONS: Tuple[str, ...] = (
    "深夜加班盯着屏幕，蓝光把桌面照得发冷，可这个 Python 脚本运行到一半还是抛出 KeyError，我该怎么一步步排查？",
    "周末在老宅阁楼翻出一台旧笔记本，窗外下着细雨，我打算给它配置 SSH 免密登录到家里服务器，具体步骤是什么？",
    "傍晚坐在阳台吹风，看着远处的晚霞发呆，顺手整理博客备份时发现 Git 推送一直提示 non-fast-forward，怎么安全解决？",
)


def _unit_norm_1d(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= eps:
        return np.zeros((arr.shape[0],), dtype=np.float32)
    return np.ascontiguousarray((arr / norm).astype(np.float32))


def _unit_norm_rows(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for row normalization, got shape {arr.shape}.")
    if arr.shape[0] == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    norms = np.sqrt(np.maximum(np.sum(arr * arr, axis=-1, keepdims=True), 0.0))
    safe = np.where(norms > eps, norms, 1.0)
    out = np.where(norms > eps, arr / safe, 0.0)
    return np.ascontiguousarray(out, dtype=np.float32)


def _evenly_subsample_ordered(items: Sequence[int], count: int) -> List[int]:
    """Deterministically subsample `count` distinct elements preserving sorted order."""
    n = len(items)
    if count <= 0 or n == 0:
        return []
    if count >= n:
        return [int(x) for x in items]
    if count == 1:
        return [int(items[n // 2])]
    raw_positions = np.linspace(0, n - 1, count)
    picked: List[int] = []
    used: Set[int] = set()
    for pos in raw_positions:
        idx = int(round(float(pos)))
        if idx in used:
            for delta in range(1, n):
                if idx + delta < n and (idx + delta) not in used:
                    idx = idx + delta
                    break
                if idx - delta >= 0 and (idx - delta) not in used:
                    idx = idx - delta
                    break
        used.add(idx)
        picked.append(int(items[idx]))
    return sorted(picked)


def _pool_span_with_outlier_guard(
    seq_2d: np.ndarray,
    *,
    outlier_multiplier: float = 5.0,
) -> np.ndarray:
    """
    Pool `[T, D]` hidden-state span to `[D]` in `float64` using the exact sorted-median
    norm-outlier guard matching runtime `_apply_norm_outlier_mask_np` (prevents massive
    activation sinks such as Qwen2.5-7B `pos=2` 180x spikes from hijacking the mean).
    """
    arr = np.asarray(seq_2d, dtype=np.float64)
    if arr.ndim == 1:
        return arr.copy()
    t_len = int(arr.shape[0])
    if t_len == 0:
        return np.zeros((int(arr.shape[1]),), dtype=np.float64)
    if float(outlier_multiplier) > 0.0 and t_len >= 3:
        tok_norms = np.sqrt(np.maximum(np.sum(arr * arr, axis=-1), 0.0))
        sorted_norms = np.sort(tok_norms)
        mid = t_len // 2
        if t_len % 2 == 1:
            med_norm = float(sorted_norms[mid])
        else:
            med_norm = 0.5 * float(sorted_norms[mid - 1] + sorted_norms[mid])
        thresh = float(outlier_multiplier) * max(med_norm, 1e-6)
        keep = tok_norms <= thresh
        if np.any(keep):
            arr = arr[keep]
    return np.mean(arr, axis=0)


def _encode_text_ids(tokenizer: Any, text: str) -> List[int]:
    """Encode `text` consistently with `MLXBackend` / `TorchBackend` (`tokenizer.encode(text)`)."""
    if tokenizer is None:
        return []
    enc = getattr(tokenizer, "encode", None)
    if callable(enc):
        try:
            ids = enc(text)
        except Exception:
            try:
                ids = enc(text, add_special_tokens=False)
            except Exception:
                return []
        if isinstance(ids, np.ndarray):
            ids = ids.reshape(-1).tolist()
        elif isinstance(ids, list) and ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]
    if callable(tokenizer):
        try:
            res = tokenizer(text)
            if isinstance(res, Mapping) and "input_ids" in res:
                raw = res["input_ids"]
                if isinstance(raw, list) and raw and isinstance(raw[0], list):
                    raw = raw[0]
                return [int(x) for x in raw]
        except Exception:
            pass
    return []


def _extract_multilayer_items(
    backend: Any,
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    layers: Sequence[int],
    *,
    exclude_special_tokens: bool = False,
) -> Dict[int, List[LayerActivationItem]]:
    """
    Dual-backend single-pass multi-layer hidden-state extractor returning
    `{layer: List[LayerActivationItem(hidden_states [T, D], token_ids)]}` in `float32`.

    Preserves `token_ids` aligned 1:1 with `hidden_states` when `exclude_special_tokens=False`,
    working identically across `MLXBackend`, `TorchBackend`, raw `torch.nn.Module`, and
    minimal toy mock backends.
    """
    layer_list = sorted({int(l) for l in layers})
    text_list = [str(t) for t in texts]
    if not text_list:
        return {l: [] for l in layer_list}

    # 1. Explicit multi-layer backend capture (`MLXBackend` / `TorchBackend`)
    if (
        backend is not None
        and hasattr(backend, "extract_multilayer_activations")
        and callable(backend.extract_multilayer_activations)
    ):
        raw = backend.extract_multilayer_activations(
            model,
            tokenizer,
            text_list,
            target_layers=layer_list,
            exclude_special_tokens=exclude_special_tokens,
            pooling="none",
        )
        out: Dict[int, List[LayerActivationItem]] = {}
        for l in layer_list:
            items: List[LayerActivationItem] = []
            for it in raw[l]:
                if isinstance(it, LayerActivationItem):
                    items.append(
                        LayerActivationItem(
                            hidden_states=np.ascontiguousarray(it.hidden_states, dtype=np.float32),
                            token_ids=[int(x) for x in it.token_ids],
                        )
                    )
                else:
                    hs = np.ascontiguousarray(it, dtype=np.float32)
                    items.append(
                        LayerActivationItem(
                            hidden_states=hs,
                            token_ids=list(range(int(hs.shape[0]))),
                        )
                    )
            out[l] = items
        return out

    # 2. Direct single-pass multi-layer capture for real PyTorch nn.Module when backend is None
    is_torch_model = False
    if backend is None and model is not None:
        try:
            import torch  # noqa: PLC0415

            if isinstance(model, torch.nn.Module):
                is_torch_model = True
        except Exception:
            pass

    if is_torch_model:
        import torch  # noqa: PLC0415

        tf_layers = get_transformer_layers(model)
        special_ids = get_special_token_ids(tokenizer) if exclude_special_tokens else set()
        captured: Dict[int, Optional[np.ndarray]] = {l: None for l in layer_list}
        handles = []

        def _make_hook(target_l: int):
            def _hook(_mod: Any, _inp: Any, output: Any) -> None:
                h = output[0] if isinstance(output, (tuple, list)) else output
                captured[target_l] = h.detach().to(device="cpu", dtype=torch.float32).numpy()

            return _hook

        for l in layer_list:
            handles.append(tf_layers[l].register_forward_hook(_make_hook(l)))

        try:
            dev = next(model.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")

        out_by_l: Dict[int, List[LayerActivationItem]] = {l: [] for l in layer_list}
        try:
            with torch.no_grad():
                for txt in text_list:
                    for l in layer_list:
                        captured[l] = None
                    tids = _encode_text_ids(tokenizer, txt)
                    if not tids:
                        tids = [0]
                    inp_t = torch.tensor([tids], dtype=torch.long, device=dev)
                    model(inp_t)
                    if exclude_special_tokens and special_ids:
                        keep = [i for i, tid in enumerate(tids) if int(tid) not in special_ids]
                        if not keep:
                            keep = list(range(len(tids)))
                    else:
                        keep = list(range(len(tids)))
                    keep_tids = [int(tids[i]) for i in keep]
                    for l in layer_list:
                        arr = captured[l]
                        assert arr is not None
                        seq2d = arr[0] if arr.ndim == 3 else arr
                        out_by_l[l].append(
                            LayerActivationItem(
                                hidden_states=np.ascontiguousarray(seq2d[keep], dtype=np.float32),
                                token_ids=keep_tids,
                            )
                        )
        finally:
            for hdl in handles:
                hdl.remove()
        return out_by_l

    # 3. Fallback via backend.extract_layer_activations(..., pooling='none')
    if backend is None or not hasattr(backend, "extract_layer_activations"):
        raise TypeError(
            "backend must implement extract_multilayer_activations or extract_layer_activations."
        )

    out_fb: Dict[int, List[LayerActivationItem]] = {}
    for l in layer_list:
        raw_items = backend.extract_layer_activations(
            model,
            tokenizer,
            text_list,
            target_layer=l,
            exclude_special_tokens=exclude_special_tokens,
            pooling="none",
        )
        items_l: List[LayerActivationItem] = []
        for it in raw_items:
            if isinstance(it, LayerActivationItem):
                items_l.append(
                    LayerActivationItem(
                        hidden_states=np.ascontiguousarray(it.hidden_states, dtype=np.float32),
                        token_ids=[int(x) for x in it.token_ids],
                    )
                )
            else:
                hs = np.ascontiguousarray(it, dtype=np.float32)
                items_l.append(
                    LayerActivationItem(
                        hidden_states=hs,
                        token_ids=list(range(int(hs.shape[0]))),
                    )
                )
        out_fb[l] = items_l
    return out_fb


# ---------------------------------------------------------------------------
# 1. Architecture-Aware Candidate Layer Resolver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateLayerPlan:
    """Architecture-guarded candidate layer plan for generation-free layer discovery."""

    backbone_key: str
    model_repo: str
    num_layers: int
    all_layer_types: Dict[int, str]
    attention_policy: str
    min_depth_frac: float
    max_depth_frac: float
    excluded_linear_layers: Tuple[int, ...]
    in_window_legal_layers: Tuple[int, ...]
    selected_layers: Tuple[int, ...]
    fallback_used: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backbone_key": self.backbone_key,
            "model_repo": self.model_repo,
            "num_layers": int(self.num_layers),
            "all_layer_types": {str(k): str(v) for k, v in sorted(self.all_layer_types.items())},
            "attention_policy": self.attention_policy,
            "min_depth_frac": float(self.min_depth_frac),
            "max_depth_frac": float(self.max_depth_frac),
            "excluded_linear_layers": [int(x) for x in self.excluded_linear_layers],
            "in_window_legal_layers": [int(x) for x in self.in_window_legal_layers],
            "selected_layers": [int(x) for x in self.selected_layers],
            "fallback_used": bool(self.fallback_used),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CandidateLayerPlan":
        return cls(
            backbone_key=str(data.get("backbone_key", "unknown")),
            model_repo=str(data.get("model_repo", "")),
            num_layers=int(data["num_layers"]),
            all_layer_types={int(k): str(v) for k, v in (data.get("all_layer_types") or {}).items()},
            attention_policy=str(data.get("attention_policy", "full_attention_only")),
            min_depth_frac=float(data.get("min_depth_frac", 0.35)),
            max_depth_frac=float(data.get("max_depth_frac", 0.75)),
            excluded_linear_layers=tuple(int(x) for x in (data.get("excluded_linear_layers") or ())),
            in_window_legal_layers=tuple(int(x) for x in (data.get("in_window_legal_layers") or ())),
            selected_layers=tuple(int(x) for x in (data.get("selected_layers") or ())),
            fallback_used=bool(data.get("fallback_used", False)),
        )


def resolve_candidate_layers(
    backend: Any,
    model: Any,
    *,
    min_depth_frac: float = 0.35,
    max_depth_frac: float = 0.75,
    attention_policy: str = "full_attention_only",
    max_candidate_layers: int = 12,
    explicit_layers: Optional[Sequence[int]] = None,
    model_config: Optional[Mapping[str, Any]] = None,
    backbone_key: str = "",
    model_repo: str = "",
) -> CandidateLayerPlan:
    """
    Resolve legal mid-to-deep candidate layers with hard hybrid-attention guardrails.

    Enforces:
      - Unconditional rejection of `linear_attention` (Qwen3.5 Gated DeltaNet / SSM)
        layers via `ValueError`, even if passed via `explicit_layers`.
      - Inspection via `backend.list_all_layer_types(model, ...)` with fallback to
        `list_all_layer_types(model, ...)` when `backend` is a minimal mock.
      - Depth window `min_depth_frac <= (idx + 1) / num_layers <= max_depth_frac`,
        symmetric sparse-hybrid fallback around `0.55 * num_layers`, and endpoint-
        preserving `full_attention`-prioritized subsampling when count exceeds
        `max_candidate_layers`.
    """
    policy = str(attention_policy).strip()
    if policy not in LEGAL_ATTENTION_POLICIES:
        raise ValueError(
            f"Unsupported attention_policy {attention_policy!r}; "
            f"expected one of {LEGAL_ATTENTION_POLICIES}."
        )

    min_df = float(min_depth_frac)
    max_df = float(max_depth_frac)
    if not (math.isfinite(min_df) and math.isfinite(max_df)) or not (0.0 <= min_df <= max_df <= 1.0):
        raise ValueError(
            f"Depth bounds must satisfy 0.0 <= min_depth_frac <= max_depth_frac <= 1.0, "
            f"got ({min_depth_frac!r}, {max_depth_frac!r})."
        )

    max_cand = int(max_candidate_layers)
    if max_cand < 1:
        raise ValueError(f"max_candidate_layers must be >= 1, got {max_candidate_layers!r}.")

    eff_backbone = str(backbone_key or "").strip()
    eff_repo = str(model_repo or "").strip()
    if not eff_repo and model is not None:
        for attr in ("name_or_path", "model_path"):
            v = getattr(model, attr, None)
            if isinstance(v, str) and v.strip():
                eff_repo = v.strip()
                break
    if not eff_backbone:
        eff_backbone = eff_repo.split("/")[-1].lower() if eff_repo else "unknown"

    # Inspect layer attention types via backend (or module fallback for minimal mocks)
    if backend is not None and callable(getattr(backend, "list_all_layer_types", None)):
        try:
            raw_types_map = backend.list_all_layer_types(
                model, model_config=model_config, backbone_key=eff_backbone
            )
        except TypeError:
            raw_types_map = backend.list_all_layer_types(model)
    else:
        raw_types_map = list_all_layer_types(
            model, model_config=model_config, backbone_key=eff_backbone
        )

    num_layers = len(raw_types_map)
    if num_layers <= 0 and model is not None:
        try:
            num_layers = len(get_transformer_layers(model))
        except Exception:
            num_layers = 0
    if num_layers <= 0:
        raise ValueError("Model / config reports 0 transformer layers.")

    all_layer_types: Dict[int, str] = {
        idx: normalize_attention_type_label(raw_types_map.get(idx, "full_attention"))
        for idx in range(num_layers)
    }

    excluded_linear = tuple(
        idx for idx in range(num_layers) if all_layer_types[idx] == "linear_attention"
    )
    all_non_linear = [
        idx for idx in range(num_layers) if all_layer_types[idx] != "linear_attention"
    ]
    if not all_non_linear:
        raise ValueError(
            f"Backbone {eff_backbone!r} has zero non-linear hookable layers "
            f"(all {num_layers} layers are linear_attention)."
        )

    if policy == "full_attention_only":
        all_legal = [idx for idx in range(num_layers) if all_layer_types[idx] == "full_attention"]
    else:
        all_legal = list(all_non_linear)

    in_window_legal = tuple(
        idx
        for idx in all_legal
        if (min_df - 1e-9) <= ((idx + 1) / float(num_layers)) <= (max_df + 1e-9)
    )

    # Handle explicit_layers with unconditional linear_attention hard guardrail
    if explicit_layers is not None:
        req = sorted({int(x) for x in explicit_layers})
        if not req:
            raise ValueError("explicit_layers must be non-empty when provided.")
        for idx in req:
            if not (0 <= idx < num_layers):
                raise ValueError(
                    f"explicit_layers index {idx} out of bounds for {num_layers} layers."
                )
        assert_no_linear_attention_layers(req, all_layer_types, context="resolve_candidate_layers")
        if policy == "full_attention_only":
            non_full = [idx for idx in req if all_layer_types[idx] != "full_attention"]
            if non_full:
                raise ValueError(
                    f"Refusing non-full_attention layers {non_full} under "
                    "attention_policy='full_attention_only'; pass attention_policy='non_linear' "
                    "to allow sliding_attention layers."
                )
        return CandidateLayerPlan(
            backbone_key=eff_backbone,
            model_repo=eff_repo,
            num_layers=num_layers,
            all_layer_types=all_layer_types,
            attention_policy=policy,
            min_depth_frac=min_df,
            max_depth_frac=max_df,
            excluded_linear_layers=excluded_linear,
            in_window_legal_layers=in_window_legal,
            selected_layers=tuple(req),
            fallback_used=False,
        )

    # Depth-window selection + safe sparse-hybrid symmetric fallback around 0.55 * num_layers
    fallback_used = False
    target_pos = 0.55 * float(num_layers)

    if not all_legal:
        fallback_used = True
        ranked_nl = sorted(all_non_linear, key=lambda idx: (abs((idx + 1) - target_pos), idx))
        selected_pool = sorted(ranked_nl[: min(2, len(ranked_nl))])
    elif len(in_window_legal) < min(2, len(all_legal)):
        fallback_used = True
        chosen_set = set(in_window_legal)
        target_min = min(2, len(all_legal))
        ranked_legal = sorted(all_legal, key=lambda idx: (abs((idx + 1) - target_pos), idx))
        for idx in ranked_legal:
            if len(chosen_set) >= target_min:
                break
            chosen_set.add(idx)
        selected_pool = sorted(chosen_set)
    else:
        selected_pool = list(in_window_legal)

    # Endpoint-preserving full_attention-prioritized subsampling when count > max_candidate_layers
    if len(selected_pool) > max_cand:
        if max_cand == 1:
            selected_pool = [
                min(
                    selected_pool,
                    key=lambda idx: (
                        0 if all_layer_types[idx] == "full_attention" else 1,
                        abs((idx + 1) - target_pos),
                        idx,
                    ),
                )
            ]
        else:
            first_l = selected_pool[0]
            last_l = selected_pool[-1]
            interior = selected_pool[1:-1]
            slots_left = max_cand - 2
            interior_full = [l for l in interior if all_layer_types[l] == "full_attention"]
            interior_other = [l for l in interior if all_layer_types[l] != "full_attention"]

            if len(interior_full) >= slots_left:
                chosen_interior = _evenly_subsample_ordered(interior_full, slots_left)
            else:
                rem = slots_left - len(interior_full)
                chosen_interior = sorted(
                    interior_full + _evenly_subsample_ordered(interior_other, rem)
                )
            selected_pool = sorted({first_l, last_l, *chosen_interior})

    return CandidateLayerPlan(
        backbone_key=eff_backbone,
        model_repo=eff_repo,
        num_layers=num_layers,
        all_layer_types=all_layer_types,
        attention_policy=policy,
        min_depth_frac=min_df,
        max_depth_frac=max_df,
        excluded_linear_layers=excluded_linear,
        in_window_legal_layers=in_window_legal,
        selected_layers=tuple(selected_pool),
        fallback_used=fallback_used,
    )


# ---------------------------------------------------------------------------
# 2. Pure-NumPy Woodbury-Fisher, Spearman & 30-Prototype Stress Primitives
# ---------------------------------------------------------------------------


def fit_woodbury_fisher_direction(
    pos_centered: np.ndarray,
    off_centered: np.ndarray,
    *,
    ridge_alpha: Optional[float] = None,
    shrinkage: float = 0.30,
    reg_lambda: float = 0.18,
    neg_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Dual-Gram Woodbury identity regularized Fisher discriminant direction in `O(M^2 D + M^3)`
    `float64`, matching `invoker/orrery/value_tree.py`.

    CRITICAL (`#030` Woodbury RMS-Scale Law):
      Callers MUST pass naturally-scaled centered vectors (`x - bg_mean`) and NEVER divide
      by `rms_l` before calling `fit_woodbury_fisher_direction`!
    """
    x_pos = np.asarray(pos_centered, dtype=np.float64)
    if x_pos.ndim == 1:
        x_pos = x_pos[None, :]
    if x_pos.ndim != 2 or x_pos.shape[0] == 0:
        raise ValueError("pos_centered must be a non-empty 2D array [N_pos, D].")
    m_pos = np.mean(x_pos, axis=0)

    x_neg = np.asarray(off_centered, dtype=np.float64)
    if x_neg.ndim == 1 and x_neg.size > 0:
        x_neg = x_neg[None, :]
    if x_neg.ndim != 2 or x_neg.shape[0] == 0:
        return _unit_norm_1d(m_pos)

    if neg_weights is not None:
        nw = np.maximum(np.asarray(neg_weights, dtype=np.float64).reshape(-1), 1e-6)
        if nw.shape[0] != x_neg.shape[0]:
            raise ValueError(
                f"neg_weights length ({nw.shape[0]}) != off_centered rows ({x_neg.shape[0]})."
            )
        nw = nw / float(np.sum(nw))
        m_neg = np.sum(x_neg * nw[:, None], axis=0)
        z_neg = (x_neg - m_neg[None, :]) * np.sqrt(nw[:, None])
    else:
        m_neg = np.mean(x_neg, axis=0)
        z_neg = (x_neg - m_neg[None, :]) / math.sqrt(max(x_neg.shape[0], 1))

    z_pos = (x_pos - m_pos[None, :]) / math.sqrt(max(x_pos.shape[0], 1))
    z_mat = np.concatenate([z_pos, z_neg], axis=0)
    delta = m_pos - m_neg

    alpha = max(0.0, min(1.0 - float(shrinkage), 1.0))
    lam_raw = float(ridge_alpha) if ridge_alpha is not None else float(reg_lambda)
    lam = max(lam_raw, 1e-4)
    if z_mat.shape[0] == 0 or alpha <= 0.0:
        return _unit_norm_1d(delta)

    # Woodbury identity:
    # (alpha Z^T Z + lam I_D)^{-1} delta =
    #   (1 / lam) * (delta - alpha Z^T (lam I_M + alpha Z Z^T)^{-1} (Z delta))
    gram = alpha * (z_mat @ z_mat.T) + lam * np.eye(z_mat.shape[0], dtype=np.float64)
    rhs = z_mat @ delta
    sol = np.linalg.solve(gram, rhs)
    direction = (delta - alpha * (z_mat.T @ sol)) / lam
    return _unit_norm_1d(direction)


def _average_ranks_f64(values: np.ndarray) -> np.ndarray:
    """Compute exact 1-based average ranks for ties in pure NumPy."""
    n = int(values.size)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * float(i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rank_correlation(
    x: Sequence[float],
    y: Sequence[float],
) -> Dict[str, Any]:
    """Compute exact pure-NumPy Spearman rank correlation with average ranks for ties."""
    x_arr = np.asarray(list(x), dtype=np.float64).reshape(-1)
    y_arr = np.asarray(list(y), dtype=np.float64).reshape(-1)
    if x_arr.shape != y_arr.shape:
        raise ValueError(
            f"spearman_rank_correlation shape mismatch: {x_arr.shape} vs {y_arr.shape}."
        )

    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_f = x_arr[valid]
    y_f = y_arr[valid]
    n = int(x_f.size)
    if n < 2:
        return {"rho": 0.0, "n": n, "degenerate": True}

    rx = _average_ranks_f64(x_f)
    ry = _average_ranks_f64(y_f)
    dx = rx - float(np.mean(rx))
    dy = ry - float(np.mean(ry))
    denom = float(math.sqrt(float(np.sum(dx * dx)) * float(np.sum(dy * dy))))
    if denom <= 1e-12:
        return {"rho": 0.0, "n": n, "degenerate": True}

    rho = float(np.clip(float(np.sum(dx * dy)) / denom, -1.0, 1.0))
    return {"rho": rho, "n": n, "degenerate": False}


# ---------------------------------------------------------------------------
# 3. Capture Bundle & Disk Cache Reuse
# ---------------------------------------------------------------------------


@dataclass
class LayerFinderCaptureBundle:
    """
    Single-pass multi-layer capture bundle consumed by `score_layers_generation_free`
    and `measure_30proto_union_margin`.

    NOTE (Zero-Leakage Invariant):
      `eval_group_hints` is strictly optional audit-only metadata and is NEVER read by
      `score_layers_generation_free` during scoring or ranking.
    """

    model_repo: str
    backbone_key: str
    num_layers: int
    layers: Tuple[int, ...]
    d_model: int
    pair_ids: Tuple[str, ...]
    scene_vecs_by_layer: Dict[int, np.ndarray]           # {l: [N_pairs, D] float32}
    delta_y_by_layer: Dict[int, np.ndarray]              # {l: [N_pairs, D] float32}
    divergence_scores_by_layer: Dict[int, np.ndarray]    # {l: [N_pairs] float32}
    off_vecs_by_layer: Dict[int, np.ndarray]             # {l: [N_off, D] float32}
    prefix_off_vecs_by_layer: Dict[int, np.ndarray] = field(default_factory=dict)
    pack_fingerprint: str = ""
    eval_group_hints: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.layers = tuple(sorted({int(l) for l in self.layers}))
        self.num_layers = int(self.num_layers)
        self.d_model = int(self.d_model)
        self.pair_ids = tuple(str(x) for x in self.pair_ids)
        self.eval_group_hints = tuple(str(x) for x in self.eval_group_hints)
        self.scene_vecs_by_layer = {
            int(l): np.ascontiguousarray(v, dtype=np.float32)
            for l, v in self.scene_vecs_by_layer.items()
        }
        self.delta_y_by_layer = {
            int(l): np.ascontiguousarray(v, dtype=np.float32)
            for l, v in self.delta_y_by_layer.items()
        }
        self.divergence_scores_by_layer = {
            int(l): np.ascontiguousarray(v, dtype=np.float32).reshape(-1)
            for l, v in self.divergence_scores_by_layer.items()
        }
        self.off_vecs_by_layer = {
            int(l): np.ascontiguousarray(v, dtype=np.float32)
            for l, v in self.off_vecs_by_layer.items()
        }
        norm_pref: Dict[int, np.ndarray] = {}
        for l in self.layers:
            raw_p = self.prefix_off_vecs_by_layer.get(l)
            if raw_p is None or np.asarray(raw_p).size == 0:
                norm_pref[l] = np.zeros((0, self.d_model), dtype=np.float32)
            else:
                norm_pref[l] = np.ascontiguousarray(raw_p, dtype=np.float32).reshape(-1, self.d_model)
        self.prefix_off_vecs_by_layer = norm_pref
        self.metadata = dict(self.metadata or {})


def _compute_pack_fingerprint(
    pairs: Sequence[SceneReplyPair],
    d_off_prompts: Sequence[str],
    model_repo: str = "",
) -> str:
    h = hashlib.sha256()
    h.update(str(model_repo or "").encode("utf-8"))
    h.update(b"\x00pairs\x00")
    for p in pairs:
        h.update(
            f"{p.pair_id}|{p.scene}|{p.persona_reply}|{p.base_reply or ''}\n".encode("utf-8")
        )
    h.update(b"\x00doff\x00")
    for q in d_off_prompts:
        h.update(f"{q}\n".encode("utf-8"))
    return h.hexdigest()[:24]


def _resolve_indices_arg(
    bundle: LayerFinderCaptureBundle,
    indices_or_ids: Sequence[Union[int, str]],
) -> List[int]:
    if not indices_or_ids:
        return []
    first = indices_or_ids[0]
    if isinstance(first, (int, np.integer)):
        n = len(bundle.pair_ids)
        return [int(i) for i in indices_or_ids if 0 <= int(i) < n]
    id_to_idx = {pid: i for i, pid in enumerate(bundle.pair_ids)}
    return [id_to_idx[str(pid)] for pid in indices_or_ids if str(pid) in id_to_idx]


def _calibrate_union_bound_deadzones_v3(
    proto_mats: Sequence[Tuple[str, str, np.ndarray, Sequence[np.ndarray]]],
    off_unit: np.ndarray,
    *,
    prefix_off_unit: Optional[np.ndarray] = None,
    trunk_margin_mult: float = 1.28,
    branch_margin_mult: float = 1.32,
    trunk_min_margin: float = 0.06,
    branch_min_margin: float = 0.07,
    min_scale: float = 0.12,
) -> Dict[str, Any]:
    """
    Pure-NumPy V3 union-bound deadzone calibrator matching `invoker/orrery/value_tree.py`.

    Each entry in `proto_mats` is `(cluster_id, node_kind, prototypes [P_c, D], sub_unit_vecs)`.
    """
    if prefix_off_unit is not None and prefix_off_unit.shape[0] > 0:
        off_eval = (
            np.concatenate([off_unit, prefix_off_unit], axis=0)
            if off_unit.shape[0] > 0
            else prefix_off_unit
        )
    else:
        off_eval = off_unit

    all_protos: List[np.ndarray] = []
    all_taus: List[float] = []
    proto_diags: List[Dict[str, Any]] = []

    for cid, node_kind, protos, sub_unit_list in proto_mats:
        is_trunk = node_kind == "trunk"
        m_mult = float(trunk_margin_mult if is_trunk else branch_margin_mult)
        m_min = float(trunk_min_margin if is_trunk else branch_min_margin)
        for p_idx in range(int(protos.shape[0])):
            u_gp = _unit_norm_1d(protos[p_idx])
            all_protos.append(u_gp)
            if off_eval.shape[0] > 0:
                off_cos = (off_eval.astype(np.float64) @ u_gp.astype(np.float64))
                max_off = float(np.max(off_cos))
            else:
                max_off = 0.0

            x_sub_u = _unit_norm_rows(sub_unit_list[p_idx])
            pos_scores = (x_sub_u.astype(np.float64) @ u_gp.astype(np.float64))
            pos_q25 = float(np.percentile(pos_scores, 25.0)) if pos_scores.size else 0.0
            pos_med = float(np.median(pos_scores)) if pos_scores.size else 0.0

            raw_tau = max(max(max_off, 0.0) * m_mult + m_min, max_off + 0.025)
            pos_cap = 0.85 * pos_q25
            if pos_cap > max_off + 0.025:
                tau = min(raw_tau, pos_cap)
            else:
                tau = raw_tau
            tau = max(tau, max_off + 0.025, 0.01)
            scale = max(pos_med - tau, float(min_scale))

            all_taus.append(float(tau))
            proto_diags.append(
                {
                    "cluster_id": cid,
                    "prototype_index": p_idx,
                    "node_kind": node_kind,
                    "max_off_cosine": max_off,
                    "pos_q25_cosine": pos_q25,
                    "pos_median_cosine": pos_med,
                    "deadzone_tau": float(tau),
                    "scale": float(scale),
                    "pos_above_tau_rate": (
                        float(np.mean(pos_scores > tau)) if pos_scores.size else 0.0
                    ),
                }
            )

    union_fpr = 0.0
    if off_eval.shape[0] > 0 and all_protos:
        p_mat = np.stack(all_protos, axis=0).astype(np.float64)  # [P_tot, D]
        tau_arr = np.asarray(all_taus, dtype=np.float64)[None, :]
        all_off_scores = off_eval.astype(np.float64) @ p_mat.T  # [N_off, P_tot]
        any_trig = np.any(all_off_scores > tau_arr, axis=1)
        union_fpr = float(np.mean(any_trig))

    return {
        "union_off_false_trigger_rate": union_fpr,
        "prototypes": proto_diags,
    }


def measure_30proto_union_margin(
    bundle: LayerFinderCaptureBundle,
    divergent_indices: Sequence[Union[int, str]],
    sieved_neutral_indices: Sequence[Union[int, str]],
    probe_layer: int,
    *,
    num_clusters: int = 10,
    prototypes_per_cluster: int = 3,
    seed: int = 32,
) -> Dict[str, Any]:
    """
    Measure real-layer 30-prototype (`10x3`) union-bound deadzone margin in pure NumPy.

    Strictly preserves natural layer RMS scale before `fit_woodbury_fisher_direction`
    (NEVER divides by `rms_l` before Fisher fitting!) and uses pure objective `d_off`
    for hard `max_off` deadzone calibration whenever `off_vecs_by_layer` is non-empty.
    """
    l_idx = int(probe_layer)
    if l_idx not in bundle.scene_vecs_by_layer:
        raise ValueError(f"probe_layer={l_idx} not found in bundle.layers={bundle.layers}.")
    if int(num_clusters) < 1 or int(prototypes_per_cluster) < 1:
        raise ValueError("num_clusters and prototypes_per_cluster must be >= 1.")

    rng = np.random.default_rng(int(seed))
    div_idx = _resolve_indices_arg(bundle, divergent_indices)
    neu_idx = _resolve_indices_arg(bundle, sieved_neutral_indices)
    d_model = int(bundle.d_model)

    scene_l = bundle.scene_vecs_by_layer[l_idx]
    base_off = np.asarray(bundle.off_vecs_by_layer[l_idx], dtype=np.float32)
    if base_off.shape[0] > 0:
        comb_off = base_off
    elif neu_idx:
        comb_off = scene_l[neu_idx].astype(np.float32)
    else:
        comb_off = np.zeros((0, d_model), dtype=np.float32)

    bg_l = (
        np.mean(comb_off.astype(np.float64), axis=0).astype(np.float32)
        if comb_off.shape[0] > 0
        else np.zeros((d_model,), dtype=np.float32)
    )

    # Preserve natural layer RMS scale (NEVER divide by rms_l before Woodbury Fisher!)
    off_centered = (
        (comb_off.astype(np.float64) - bg_l.astype(np.float64)[None, :]).astype(np.float32)
        if comb_off.shape[0] > 0
        else np.zeros((0, d_model), dtype=np.float32)
    )
    div_raw = (
        scene_l[div_idx].astype(np.float32)
        if div_idx
        else np.zeros((0, d_model), dtype=np.float32)
    )
    div_centered = (
        (div_raw.astype(np.float64) - bg_l.astype(np.float64)[None, :]).astype(np.float32)
        if div_raw.shape[0] > 0
        else np.zeros((0, d_model), dtype=np.float32)
    )

    rms_l = (
        float(math.sqrt(float(np.mean(np.sum(div_centered.astype(np.float64) ** 2, axis=-1)))))
        if div_centered.shape[0] > 0
        else 1.0
    )
    rms_l = max(rms_l, 1e-6)

    off_unit = (
        _unit_norm_rows(off_centered)
        if off_centered.shape[0] > 0
        else np.zeros((0, d_model), dtype=np.float32)
    )
    pref_raw = np.asarray(
        bundle.prefix_off_vecs_by_layer.get(l_idx, np.zeros((0, d_model), dtype=np.float32)),
        dtype=np.float32,
    )
    pref_unit: Optional[np.ndarray] = (
        _unit_norm_rows((pref_raw.astype(np.float64) - bg_l.astype(np.float64)[None, :]).astype(np.float32))
        if pref_raw.shape[0] > 0
        else None
    )

    proto_entries: List[Tuple[str, str, np.ndarray, Sequence[np.ndarray]]] = []
    n_div = int(div_centered.shape[0])
    total_p = int(num_clusters) * int(prototypes_per_cluster)
    jitter_std = float(0.05 * rms_l / math.sqrt(max(d_model, 1)))

    for g in range(int(num_clusters)):
        cid = f"stress_c{g}"
        kind = "trunk" if g < 3 else "branch"
        p_rows: List[np.ndarray] = []
        sub_mats_unit: List[np.ndarray] = []
        for p in range(int(prototypes_per_cluster)):
            slot = g * int(prototypes_per_cluster) + p
            if n_div >= 2:
                anchor = div_centered[slot % n_div]
                nbr = div_centered[(slot + 1) % n_div]
                mix_f = (0.85 * anchor + 0.15 * nbr).astype(np.float32)
                pos_mat = (
                    mix_f[None, :] + jitter_std * rng.normal(0.0, 1.0, size=(3, d_model))
                ).astype(np.float32)
            elif n_div == 1:
                pos_mat = (
                    div_centered[0:1] + jitter_std * rng.normal(0.0, 1.0, size=(3, d_model))
                ).astype(np.float32)
            else:
                base_dir = _unit_norm_1d(rng.normal(0.0, 1.0, size=(d_model,)))
                pos_mat = (
                    rms_l * base_dir[None, :] + jitter_std * rng.normal(0.0, 1.0, size=(3, d_model))
                ).astype(np.float32)

            w_dir = fit_woodbury_fisher_direction(pos_mat, off_centered)
            p_rows.append(w_dir)
            sub_mats_unit.append(_unit_norm_rows(pos_mat))

        proto_entries.append(
            (cid, kind, np.ascontiguousarray(np.stack(p_rows, axis=0), dtype=np.float32), sub_mats_unit)
        )

    cal_diag = _calibrate_union_bound_deadzones_v3(
        proto_entries,
        off_unit,
        prefix_off_unit=pref_unit,
    )
    proto_list = cal_diag.get("prototypes", [])
    margins = [float(p["pos_q25_cosine"]) - float(p["deadzone_tau"]) for p in proto_list]
    pos_rates = [float(p["pos_above_tau_rate"]) for p in proto_list]
    return {
        "total_prototypes": total_p,
        "union_off_fpr": float(cal_diag["union_off_false_trigger_rate"]),
        "mean_q25_minus_tau": float(np.mean(margins)) if margins else 0.0,
        "min_q25_minus_tau": float(np.min(margins)) if margins else 0.0,
        "pos_above_tau_rate": float(np.mean(pos_rates)) if pos_rates else 0.0,
    }


# ---------------------------------------------------------------------------
# 4. Internal Pure-NumPy Sieve & Agglomerative Clustering for V3 Scoring
# ---------------------------------------------------------------------------


# [BUG FIX - #044 O(N^3) Agglomerative Bottleneck -> Vectorized Lance-Williams O(N^2)]:
# (1) Problem Fixed: `_average_linkage_cosine_agglomerative` previously recomputed
#     `np.mean(sim[np.ix_(ga, gb)])` inside a nested Python loop over all active cluster
#     pairs, taking ~95s across 12 layers on N=345 pairs.
# (2) Resolution Logic: Maintain vectorized pairwise average similarity `g_sim [N, N]`,
#     optional pairwise minimum similarity `g_min [N, N]` (for `min_link_cosine`), cluster
#     `sizes [N]`, and masked upper-triangular `score_mat [N, N]`. Each merge of `(a, b)`
#     (`a < b`) updates row/col `a` in O(N) via exact Lance-Williams formula
#     `(n_a * g_sim[a, k] + n_b * g_sim[b, k]) / (n_a + n_b)` and `np.minimum` for `g_min`.
#     Because merging `a < b` into `a` preserves the invariant `members[i][0] == i`, row-major
#     `np.argmax(score_mat)` reproduces the exact `(avg_c, -ga[0], -gb[0])` tie-breaking.
# (3) Caveats: Keep all similarity arithmetic in `float64` so Lance-Williams updates stay
#     numerically identical to direct submatrix averaging across hundreds of merges.
def _average_linkage_cosine_agglomerative(
    unit_vecs: np.ndarray,
    *,
    merge_cosine: float,
    min_link_cosine: Optional[float] = None,
    max_clusters: Optional[int] = None,
) -> List[List[int]]:
    """Deterministic pure-NumPy Lance-Williams O(N^2) average-linkage cosine clustering."""
    n = int(unit_vecs.shape[0])
    if n == 0:
        return []
    if n == 1:
        return [[0]]

    v_f64 = np.asarray(unit_vecs, dtype=np.float64)
    sim = v_f64 @ v_f64.T
    sim = 0.5 * (sim + sim.T)
    np.fill_diagonal(sim, 1.0)

    g_sim = sim.copy()
    g_min: Optional[np.ndarray] = sim.copy() if min_link_cosine is not None else None
    min_link_val = float(min_link_cosine) if min_link_cosine is not None else -np.inf
    merge_thr = float(merge_cosine)

    sizes = np.ones((n,), dtype=np.float64)
    active = np.ones((n,), dtype=bool)
    members: List[List[int]] = [[i] for i in range(n)]
    n_active = n

    # Masked upper-triangular candidate score matrix: row-major argmax matches (avg_c, -a, -b)
    triu_mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    if g_min is not None:
        valid_init = triu_mask & (g_min >= min_link_val)
    else:
        valid_init = triu_mask
    score_mat = np.where(valid_init, g_sim, -np.inf)

    while n_active > 1:
        flat_idx = int(np.argmax(score_mat))
        a_idx, b_idx = divmod(flat_idx, n)
        best_val = float(score_mat[a_idx, b_idx])
        if not math.isfinite(best_val) or best_val < merge_thr:
            break

        # Exact Lance-Williams O(N) average-linkage & single-link-min update into slot a_idx
        na = sizes[a_idx]
        nb = sizes[b_idx]
        nab = na + nb
        new_sim = (na * g_sim[a_idx] + nb * g_sim[b_idx]) / nab
        g_sim[a_idx, :] = new_sim
        g_sim[:, a_idx] = new_sim
        g_sim[a_idx, a_idx] = 1.0

        if g_min is not None:
            new_min = np.minimum(g_min[a_idx], g_min[b_idx])
            g_min[a_idx, :] = new_min
            g_min[:, a_idx] = new_min
            g_min[a_idx, a_idx] = 1.0

        sizes[a_idx] = nab
        active[b_idx] = False
        members[a_idx] = sorted(members[a_idx] + members[b_idx])
        members[b_idx] = []
        n_active -= 1

        # Invalidate slot b_idx and refresh upper-triangular entries touching a_idx in O(N)
        score_mat[b_idx, :] = -np.inf
        score_mat[:, b_idx] = -np.inf
        valid_a = active.copy()
        valid_a[a_idx] = False
        if g_min is not None:
            valid_a &= g_min[a_idx] >= min_link_val
        upd_a = np.where(valid_a, new_sim, -np.inf)
        if a_idx > 0:
            score_mat[:a_idx, a_idx] = upd_a[:a_idx]
        if a_idx + 1 < n:
            score_mat[a_idx, a_idx + 1 :] = upd_a[a_idx + 1 :]

    if max_clusters is not None and int(max_clusters) >= 1:
        cap = int(max_clusters)
        while n_active > cap:
            act_ids = np.flatnonzero(active)
            # Pick smallest cluster, tie-break deterministically by smallest canonical index
            smallest_id = int(act_ids[int(np.argmin(sizes[act_ids]))])
            nbr_scores = np.where(active, g_sim[smallest_id], -np.inf)
            nbr_scores[smallest_id] = -np.inf
            best_nbr = int(np.argmax(nbr_scores))
            lo, hi = (smallest_id, best_nbr) if smallest_id < best_nbr else (best_nbr, smallest_id)

            na = sizes[lo]
            nb = sizes[hi]
            nab = na + nb
            new_sim = (na * g_sim[lo] + nb * g_sim[hi]) / nab
            g_sim[lo, :] = new_sim
            g_sim[:, lo] = new_sim
            g_sim[lo, lo] = 1.0
            sizes[lo] = nab
            active[hi] = False
            members[lo] = sorted(members[lo] + members[hi])
            members[hi] = []
            n_active -= 1

    return [members[i] for i in range(n) if active[i]]


def _sieve_layer_zero_leakage(
    delta_y: np.ndarray,
    div_scores: np.ndarray,
    *,
    min_divergence_ratio: float = 0.14,
) -> Dict[str, Any]:
    """
    Zero-leakage Otsu bimodal divergence sieve matching `invoker/orrery/value_tree.py`.
    NEVER inspects `polarity`, `eval_group_hint`, or `domain`.
    """
    scores = np.asarray(div_scores, dtype=np.float64).reshape(-1)
    n_rec = int(scores.shape[0])
    min_div = max(0.0, float(min_divergence_ratio))
    eff_thresh = min_div

    if n_rec >= 12:
        sorted_scores = np.sort(scores)
        min_low = 2
        max_low = int(math.floor(0.45 * n_rec))
        best_var = -1.0
        best_split: Optional[Tuple[int, float, float]] = None
        for k in range(min_low, max_low + 1):
            if sorted_scores[k - 1] >= sorted_scores[k] - 1e-12:
                continue
            low = sorted_scores[:k]
            high = sorted_scores[k:]
            m0 = float(np.mean(low))
            m1 = float(np.mean(high))
            w0 = float(k) / float(n_rec)
            w1 = float(n_rec - k) / float(n_rec)
            var_b = w0 * w1 * ((m1 - m0) ** 2)
            if var_b > best_var:
                best_var = var_b
                best_split = (k, m0, m1)
        if best_split is not None:
            best_k, best_m0, best_m1 = best_split
            if best_m1 >= 1.25 * max(best_m0, 1e-8):
                tau_otsu = 0.5 * float(sorted_scores[best_k - 1] + sorted_scores[best_k])
                eff_thresh = max(min_div, tau_otsu)

    div_indices = [i for i in range(n_rec) if float(scores[i]) >= eff_thresh]
    neu_indices = [i for i in range(n_rec) if float(scores[i]) < eff_thresh]

    if not div_indices and min_div > 0.0 and n_rec > 0:
        # Fallback with min_divergence_ratio=0.0
        return _sieve_layer_zero_leakage(delta_y, div_scores, min_divergence_ratio=0.0)

    format_axis: Optional[np.ndarray] = None
    if len(neu_indices) >= 2:
        mean_div_neu = float(np.mean(scores[neu_indices]))
        neu_deltas = delta_y[neu_indices]
        u_neu = _unit_norm_rows(neu_deltas)
        coherence = float(np.linalg.norm(np.mean(u_neu.astype(np.float64), axis=0)))
        if mean_div_neu >= 0.05 and coherence >= 0.35:
            cand = _unit_norm_1d(np.mean(neu_deltas.astype(np.float64), axis=0))
            if float(np.linalg.norm(cand)) > 1e-8:
                format_axis = cand

    return {
        "divergent_indices": div_indices,
        "sieved_neutral_indices": neu_indices,
        "effective_threshold": float(eff_thresh),
        "format_axis_dst": format_axis,
    }


def _cluster_layer_deltas_v3(
    delta_y_div: np.ndarray,
    *,
    format_axis_dst: Optional[np.ndarray] = None,
    reaction_merge_cosine: float = 0.22,
    min_link_cosine: float = 0.0,
    min_cluster_size: int = 2,
    trunk_min_fraction: float = 0.22,
    override_cosine_threshold: float = -0.20,
    center_reaction_deltas: bool = True,
    center_strength: float = 0.50,
    common_mode_cos_trigger: float = 0.25,
) -> Dict[str, Any]:
    """Stage-A soft-centered reaction-delta clustering matching `invoker/orrery/layer_finder.py`."""
    n_div = int(delta_y_div.shape[0])
    if n_div == 0:
        return {
            "clusters": [],
            "centroid_cosine_matrix": np.zeros((0, 0), dtype=np.float32),
            "raw_mean_pairwise_cosine": 0.0,
            "total_divergent": 0,
        }

    d_raw = np.asarray(delta_y_div, dtype=np.float64)
    if format_axis_dst is not None:
        f_u = _unit_norm_1d(format_axis_dst).astype(np.float64)
        if float(np.linalg.norm(f_u)) > 1e-8 and f_u.shape[0] == d_raw.shape[1]:
            d_work = d_raw - (d_raw @ f_u)[:, None] * f_u[None, :]
        else:
            d_work = d_raw
    else:
        d_work = d_raw

    v_raw = _unit_norm_rows(d_work)
    if n_div > 1:
        raw_sim = v_raw.astype(np.float64) @ v_raw.astype(np.float64).T
        raw_mean_cos = float(np.mean(raw_sim[np.triu_indices(n_div, k=1)]))
    else:
        raw_mean_cos = 0.0

    if center_reaction_deltas and n_div >= 6 and raw_mean_cos > float(common_mode_cos_trigger):
        cs = float(np.clip(center_strength, 0.0, 1.0))
        mu_v = np.mean(v_raw.astype(np.float64), axis=0, keepdims=True)
        v_mat = _unit_norm_rows(v_raw.astype(np.float64) - cs * mu_v)
    else:
        v_mat = v_raw

    raw_groups = _average_linkage_cosine_agglomerative(
        v_mat,
        merge_cosine=float(reaction_merge_cosine),
        min_link_cosine=float(min_link_cosine),
    )

    min_sz = max(1, int(min_cluster_size))
    kept_groups = [g for g in raw_groups if len(g) >= min_sz]
    kept_groups.sort(key=lambda g: (-len(g), g[0]))
    if not kept_groups:
        return {
            "clusters": [],
            "centroid_cosine_matrix": np.zeros((0, 0), dtype=np.float32),
            "raw_mean_pairwise_cosine": raw_mean_cos,
            "total_divergent": n_div,
        }

    trunk_cutoff = max(4, int(round(float(trunk_min_fraction) * n_div)))
    node_kinds = ["trunk" if len(g) >= trunk_cutoff else "branch" for g in kept_groups]
    if "trunk" not in node_kinds:
        node_kinds[0] = "trunk"

    centroids = np.stack(
        [_unit_norm_1d(np.mean(v_mat[g].astype(np.float64), axis=0)) for g in kept_groups],
        axis=0,
    ).astype(np.float32)
    c_sim = (centroids.astype(np.float64) @ centroids.astype(np.float64).T).astype(np.float32)
    np.fill_diagonal(c_sim, 1.0)

    clusters: List[Dict[str, Any]] = []
    t_cnt, b_cnt = 0, 0
    cids: List[str] = []
    for kind in node_kinds:
        if kind == "trunk":
            cids.append(f"trunk_{t_cnt}")
            t_cnt += 1
        else:
            cids.append(f"branch_{b_cnt}")
            b_cnt += 1

    for g_idx, grp in enumerate(kept_groups):
        v_sub = v_mat[grp].astype(np.float64)
        if len(grp) > 1:
            sub_sim = v_sub @ v_sub.T
            intra_cos = float(np.mean(sub_sim[np.triu_indices(len(grp), k=1)]))
        else:
            intra_cos = 1.0
        opp = [
            k
            for k in range(len(kept_groups))
            if k != g_idx and float(c_sim[g_idx, k]) <= float(override_cosine_threshold)
        ]
        clusters.append(
            {
                "cluster_id": cids[g_idx],
                "node_kind": node_kinds[g_idx],
                "member_indices": tuple(grp),
                "member_count": len(grp),
                "intra_mean_cosine": intra_cos,
                "opposing_indices": tuple(opp),
            }
        )

    return {
        "clusters": clusters,
        "centroid_cosine_matrix": c_sim,
        "raw_mean_pairwise_cosine": raw_mean_cos,
        "total_divergent": n_div,
    }


def _ensure_nonempty_v3_clustering(
    delta_y_div: np.ndarray,
    format_axis_dst: Optional[np.ndarray],
    cl: Dict[str, Any],
) -> Dict[str, Any]:
    if cl["clusters"]:
        return cl
    if delta_y_div.shape[0] == 0:
        raise ValueError("Cannot build canonical partition: zero divergent reaction records.")
    fb = _cluster_layer_deltas_v3(
        delta_y_div,
        format_axis_dst=format_axis_dst,
        reaction_merge_cosine=0.0,
        min_link_cosine=-1.0,
        min_cluster_size=1,
        center_reaction_deltas=True,
        center_strength=0.50,
    )
    if not fb["clusters"]:
        fb = _cluster_layer_deltas_v3(
            delta_y_div,
            format_axis_dst=format_axis_dst,
            reaction_merge_cosine=-1.0,
            min_link_cosine=-1.0,
            min_cluster_size=1,
            center_reaction_deltas=False,
        )
    return fb


def _min_max_normalize_map(values: Mapping[int, float]) -> Dict[int, float]:
    if not values:
        return {}
    vals = [float(v) for v in values.values()]
    lo = min(vals)
    hi = max(vals)
    span = hi - lo
    if span <= 1e-12:
        return {k: 0.5 for k in values}
    return {k: float((float(v) - lo) / span) for k, v in values.items()}


def _compute_ambient_bg_pairwise_cos(
    off_vecs: np.ndarray,
    bg_mean: np.ndarray,
    *,
    max_rows: int = 128,
) -> float:
    arr = np.asarray(off_vecs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 0.0
    if arr.shape[0] > max_rows:
        idx = np.linspace(0, arr.shape[0] - 1, max_rows).round().astype(np.int64)
        arr = arr[idx]
    centered = (arr.astype(np.float64) - bg_mean.astype(np.float64)[None, :]).astype(np.float32)
    unit = _unit_norm_rows(centered)
    sim = unit.astype(np.float64) @ unit.astype(np.float64).T
    iu = np.triu_indices(unit.shape[0], k=1)
    return float(np.mean(sim[iu])) if iu[0].size > 0 else 0.0


def _compute_raw_off_anisotropy_cos(
    off_vecs: np.ndarray,
    *,
    max_rows: int = 128,
) -> float:
    arr = np.asarray(off_vecs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 0.0
    if arr.shape[0] > max_rows:
        idx = np.linspace(0, arr.shape[0] - 1, max_rows).round().astype(np.int64)
        arr = arr[idx]
    unit = _unit_norm_rows(arr)
    sim = unit.astype(np.float64) @ unit.astype(np.float64).T
    iu = np.triu_indices(unit.shape[0], k=1)
    return float(np.mean(sim[iu])) if iu[0].size > 0 else 0.0


def _build_recommended_relay_layers(
    top_probe_layer: int,
    candidate_layers: Sequence[int],
) -> Tuple[int, ...]:
    """Build causal relay `(L_p, L_mid, L_deep)` up to 3 layers matching MultiLayerValueTreeBank."""
    deeper = sorted(int(l) for l in candidate_layers if int(l) > int(top_probe_layer))
    if not deeper:
        return (int(top_probe_layer),)
    if len(deeper) <= 2:
        return (int(top_probe_layer), *deeper)
    mid_idx = max(0, (len(deeper) - 1) // 2)
    deep_idx = len(deeper) - 1
    if mid_idx == deep_idx:
        return (int(top_probe_layer), deeper[deep_idx])
    return (int(top_probe_layer), deeper[mid_idx], deeper[deep_idx])


# ---------------------------------------------------------------------------
# 5. Generation-Free V3 Dual-Metric Scoring
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerProxyMetrics:
    """Generation-free V3 Dual-Metric + Anti-Anisotropy proxy scorecard for one layer."""

    layer_idx: int
    layer_type: str
    depth_frac: float
    divergent_count: int
    sieved_neutral_count: int
    otsu_gap_ratio: float
    otsu_eta_sq: float
    reaction_headroom: float
    self_partition_num_clusters: int
    clustered_coverage: float
    weighted_intra_cos: float
    inter_centroid_cos: float
    cluster_separation_margin: float
    raw_anisotropy_cos: float
    anisotropy_penalty: float
    debiased_cluster_quality: float
    raw_downstream_score: float
    union_off_fpr: float
    mean_q25_minus_tau: float
    min_q25_minus_tau: float
    mean_max_off_cos: float
    pos_above_tau_rate: float
    bg_pairwise_cos: float
    raw_intra_trigger_cos: float
    inter_cluster_trigger_cos: float
    intra_minus_inter_trigger_gap: float
    raw_off_anisotropy_cos: float
    safety_margin_saturation: float
    debiased_trigger_coherence: float
    stress30_union_off_fpr: float
    stress30_mean_q25_minus_tau: float
    stress30_min_q25_minus_tau: float
    stress30_pos_above_tau_rate: float
    raw_upstream_score: float
    downstream_norm: float
    upstream_norm: float
    combined_score: float
    safety_pass: bool
    rank: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer_idx": int(self.layer_idx),
            "layer_type": self.layer_type,
            "depth_frac": float(self.depth_frac),
            "divergent_count": int(self.divergent_count),
            "sieved_neutral_count": int(self.sieved_neutral_count),
            "otsu_gap_ratio": float(self.otsu_gap_ratio),
            "otsu_eta_sq": float(self.otsu_eta_sq),
            "reaction_headroom": float(self.reaction_headroom),
            "self_partition_num_clusters": int(self.self_partition_num_clusters),
            "clustered_coverage": float(self.clustered_coverage),
            "weighted_intra_cos": float(self.weighted_intra_cos),
            "inter_centroid_cos": float(self.inter_centroid_cos),
            "cluster_separation_margin": float(self.cluster_separation_margin),
            "raw_anisotropy_cos": float(self.raw_anisotropy_cos),
            "anisotropy_penalty": float(self.anisotropy_penalty),
            "debiased_cluster_quality": float(self.debiased_cluster_quality),
            "raw_downstream_score": float(self.raw_downstream_score),
            "union_off_fpr": float(self.union_off_fpr),
            "mean_q25_minus_tau": float(self.mean_q25_minus_tau),
            "min_q25_minus_tau": float(self.min_q25_minus_tau),
            "mean_max_off_cos": float(self.mean_max_off_cos),
            "pos_above_tau_rate": float(self.pos_above_tau_rate),
            "bg_pairwise_cos": float(self.bg_pairwise_cos),
            "raw_intra_trigger_cos": float(self.raw_intra_trigger_cos),
            "inter_cluster_trigger_cos": float(self.inter_cluster_trigger_cos),
            "intra_minus_inter_trigger_gap": float(self.intra_minus_inter_trigger_gap),
            "raw_off_anisotropy_cos": float(self.raw_off_anisotropy_cos),
            "safety_margin_saturation": float(self.safety_margin_saturation),
            "debiased_trigger_coherence": float(self.debiased_trigger_coherence),
            "stress30_union_off_fpr": float(self.stress30_union_off_fpr),
            "stress30_mean_q25_minus_tau": float(self.stress30_mean_q25_minus_tau),
            "stress30_min_q25_minus_tau": float(self.stress30_min_q25_minus_tau),
            "stress30_pos_above_tau_rate": float(self.stress30_pos_above_tau_rate),
            "raw_upstream_score": float(self.raw_upstream_score),
            "downstream_norm": float(self.downstream_norm),
            "upstream_norm": float(self.upstream_norm),
            "combined_score": float(self.combined_score),
            "safety_pass": bool(self.safety_pass),
            "rank": int(self.rank),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LayerProxyMetrics":
        return cls(
            layer_idx=int(data["layer_idx"]),
            layer_type=str(data.get("layer_type", "full_attention")),
            depth_frac=float(data["depth_frac"]),
            divergent_count=int(data["divergent_count"]),
            sieved_neutral_count=int(data["sieved_neutral_count"]),
            otsu_gap_ratio=float(data["otsu_gap_ratio"]),
            otsu_eta_sq=float(data["otsu_eta_sq"]),
            reaction_headroom=float(data["reaction_headroom"]),
            self_partition_num_clusters=int(data["self_partition_num_clusters"]),
            clustered_coverage=float(data["clustered_coverage"]),
            weighted_intra_cos=float(data["weighted_intra_cos"]),
            inter_centroid_cos=float(data["inter_centroid_cos"]),
            cluster_separation_margin=float(data["cluster_separation_margin"]),
            raw_anisotropy_cos=float(data["raw_anisotropy_cos"]),
            anisotropy_penalty=float(data["anisotropy_penalty"]),
            debiased_cluster_quality=float(data["debiased_cluster_quality"]),
            raw_downstream_score=float(data["raw_downstream_score"]),
            union_off_fpr=float(data["union_off_fpr"]),
            mean_q25_minus_tau=float(data["mean_q25_minus_tau"]),
            min_q25_minus_tau=float(data["min_q25_minus_tau"]),
            mean_max_off_cos=float(data["mean_max_off_cos"]),
            pos_above_tau_rate=float(data["pos_above_tau_rate"]),
            bg_pairwise_cos=float(data["bg_pairwise_cos"]),
            raw_intra_trigger_cos=float(data["raw_intra_trigger_cos"]),
            inter_cluster_trigger_cos=float(data["inter_cluster_trigger_cos"]),
            intra_minus_inter_trigger_gap=float(data["intra_minus_inter_trigger_gap"]),
            raw_off_anisotropy_cos=float(data["raw_off_anisotropy_cos"]),
            safety_margin_saturation=float(data["safety_margin_saturation"]),
            debiased_trigger_coherence=float(data["debiased_trigger_coherence"]),
            stress30_union_off_fpr=float(data["stress30_union_off_fpr"]),
            stress30_mean_q25_minus_tau=float(data["stress30_mean_q25_minus_tau"]),
            stress30_min_q25_minus_tau=float(data["stress30_min_q25_minus_tau"]),
            stress30_pos_above_tau_rate=float(data["stress30_pos_above_tau_rate"]),
            raw_upstream_score=float(data["raw_upstream_score"]),
            downstream_norm=float(data["downstream_norm"]),
            upstream_norm=float(data["upstream_norm"]),
            combined_score=float(data["combined_score"]),
            safety_pass=bool(data["safety_pass"]),
            rank=int(data["rank"]),
        )


@dataclass
class GoldenLayerDiscoveryResult:
    """Complete generation-free discovery output with ranked layers and recommended topologies."""

    backbone_key: str
    model_repo: str
    num_layers: int
    best_cluster_layer: int
    top2_layers: Tuple[int, ...]
    recommended_same_layer_configs: Tuple[Tuple[int, int], ...]
    recommended_relay_layers: Tuple[int, ...]
    depth_summary: Dict[str, Any]
    ranked_layers: Tuple[int, ...]
    layer_metrics: Tuple[LayerProxyMetrics, ...]
    candidate_plan: Optional[CandidateLayerPlan] = None
    timing_seconds: Dict[str, float] = field(default_factory=dict)
    posthoc_audit: Optional[Dict[str, Any]] = None

    def metrics_by_layer(self) -> Dict[int, LayerProxyMetrics]:
        return {m.layer_idx: m for m in self.layer_metrics}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backbone_key": self.backbone_key,
            "model_repo": self.model_repo,
            "num_layers": int(self.num_layers),
            "candidate_plan": self.candidate_plan.to_dict() if self.candidate_plan is not None else None,
            "best_cluster_layer": int(self.best_cluster_layer),
            "top2_layers": [int(x) for x in self.top2_layers],
            "recommended_same_layer_configs": [
                [int(a), int(b)] for a, b in self.recommended_same_layer_configs
            ],
            "recommended_relay_layers": [int(x) for x in self.recommended_relay_layers],
            "depth_summary": dict(self.depth_summary),
            "ranked_layers": [int(x) for x in self.ranked_layers],
            "layer_metrics": [m.to_dict() for m in self.layer_metrics],
            "timing_seconds": {str(k): float(v) for k, v in self.timing_seconds.items()},
            "posthoc_audit": self.posthoc_audit,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GoldenLayerDiscoveryResult":
        raw_cp = data.get("candidate_plan")
        plan = CandidateLayerPlan.from_dict(raw_cp) if isinstance(raw_cp, Mapping) else None
        raw_same = data.get("recommended_same_layer_configs") or ()
        same_cfgs = tuple((int(pair[0]), int(pair[1])) for pair in raw_same)
        metrics = tuple(LayerProxyMetrics.from_dict(m) for m in (data.get("layer_metrics") or ()))
        return cls(
            backbone_key=str(data.get("backbone_key", "unknown")),
            model_repo=str(data.get("model_repo", "")),
            num_layers=int(data["num_layers"]),
            best_cluster_layer=int(data["best_cluster_layer"]),
            top2_layers=tuple(int(x) for x in (data.get("top2_layers") or ())),
            recommended_same_layer_configs=same_cfgs,
            recommended_relay_layers=tuple(int(x) for x in (data.get("recommended_relay_layers") or ())),
            depth_summary=dict(data.get("depth_summary") or {}),
            ranked_layers=tuple(int(x) for x in (data.get("ranked_layers") or ())),
            layer_metrics=metrics,
            candidate_plan=plan,
            timing_seconds={str(k): float(v) for k, v in (data.get("timing_seconds") or {}).items()},
            posthoc_audit=data.get("posthoc_audit"),
        )


def score_layers_generation_free(
    bundle: LayerFinderCaptureBundle,
    *,
    candidate_plan: Optional[CandidateLayerPlan] = None,
    num_layers: Optional[int] = None,
    backbone_key: str = "unknown",
    model_repo: str = "",
    min_divergence_ratio: float = 0.14,
    include_posthoc_audit: bool = False,
    seed: int = 32,
) -> GoldenLayerDiscoveryResult:
    """
    Score candidate layers using the `#032` V3 Dual-Metric formula (zero generation,
    zero depth prior, strict zero label leakage).
    """
    t0 = time.perf_counter()

    if candidate_plan is not None:
        eff_backbone = candidate_plan.backbone_key
        eff_repo = candidate_plan.model_repo
        eff_num_layers = int(candidate_plan.num_layers)
        layer_types = dict(candidate_plan.all_layer_types)
        candidate_layers = tuple(
            l for l in candidate_plan.selected_layers if l in bundle.scene_vecs_by_layer
        )
        if not candidate_layers:
            raise ValueError(
                f"None of candidate_plan.selected_layers={candidate_plan.selected_layers} "
                f"exist in bundle.layers={bundle.layers}."
            )
    else:
        eff_backbone = str(backbone_key or bundle.backbone_key or "unknown")
        eff_repo = str(model_repo or bundle.model_repo or "")
        candidate_layers = tuple(bundle.layers)
        eff_num_layers = (
            int(num_layers)
            if num_layers is not None
            else max(int(bundle.num_layers), max(candidate_layers) + 1 if candidate_layers else 1)
        )
        layer_types = {l: "full_attention" for l in candidate_layers}

    assert_no_linear_attention_layers(
        candidate_layers, layer_types, context="score_layers_generation_free"
    )

    # ------------------------------------------------------------------
    # Metric 1 · Downstream Reaction-Delta Clustering Geometry (Zero-Leakage)
    # ------------------------------------------------------------------
    sieve_by_l: Dict[int, Dict[str, Any]] = {}
    cl_by_l: Dict[int, Dict[str, Any]] = {}
    m1_by_l: Dict[int, Dict[str, Any]] = {}
    raw_downstream_by_l: Dict[int, float] = {}

    for l_idx in candidate_layers:
        dy_l = bundle.delta_y_by_layer[l_idx]
        div_l = bundle.divergence_scores_by_layer[l_idx]
        sieve = _sieve_layer_zero_leakage(dy_l, div_l, min_divergence_ratio=min_divergence_ratio)
        div_idxs = sieve["divergent_indices"]
        neu_idxs = sieve["sieved_neutral_indices"]
        cl = _cluster_layer_deltas_v3(
            dy_l[div_idxs] if div_idxs else np.zeros((0, bundle.d_model), dtype=np.float32),
            format_axis_dst=sieve["format_axis_dst"],
            reaction_merge_cosine=0.22,
            min_link_cosine=0.0,
            center_reaction_deltas=True,
            center_strength=0.50,
        )
        sieve_by_l[l_idx] = sieve
        cl_by_l[l_idx] = cl

        all_scores = np.asarray(div_l, dtype=np.float64).reshape(-1)
        div_high = all_scores[div_idxs] if div_idxs else np.zeros((0,), dtype=np.float64)
        div_low = all_scores[neu_idxs] if neu_idxs else np.zeros((0,), dtype=np.float64)

        if div_high.size > 0 and div_low.size > 0:
            m1_mean = float(np.mean(div_high))
            m0_mean = float(np.mean(div_low))
            otsu_gap_ratio = float(m1_mean / max(m0_mean, 1e-8))
            w1 = float(div_high.size) / max(float(all_scores.size), 1.0)
            w0 = float(div_low.size) / max(float(all_scores.size), 1.0)
            var_between = w0 * w1 * ((m1_mean - m0_mean) ** 2)
            var_total = float(np.var(all_scores))
            otsu_eta_sq = (
                float(np.clip(var_between / max(var_total, 1e-12), 0.0, 1.0))
                if var_total > 1e-12
                else 0.0
            )
        else:
            otsu_gap_ratio = 1.0 if div_high.size > 0 else 0.0
            otsu_eta_sq = 0.0

        clusters = cl["clusters"]
        total_clustered = sum(int(c["member_count"]) for c in clusters)
        clustered_coverage = float(total_clustered) / max(int(cl["total_divergent"]), 1)
        if total_clustered > 0:
            weighted_intra_cos = float(
                sum(int(c["member_count"]) * float(c["intra_mean_cosine"]) for c in clusters)
                / float(total_clustered)
            )
        else:
            weighted_intra_cos = 0.0

        if len(clusters) > 1:
            c_mat = cl["centroid_cosine_matrix"]
            iu_c = np.triu_indices(int(c_mat.shape[0]), k=1)
            inter_centroid_cos = float(np.mean(c_mat[iu_c]))
        else:
            inter_centroid_cos = 0.0

        # Exact #032 V3 Centroid-Scale Downstream Geometry
        centroid_intra_cos = float(math.sqrt(max(0.0, weighted_intra_cos)))
        cluster_separation_margin = float(max(0.0, centroid_intra_cos - inter_centroid_cos))
        raw_anisotropy_cos = float(cl["raw_mean_pairwise_cosine"])
        anisotropy_penalty = float(max(0.0, raw_anisotropy_cos - 0.65))
        debiased_cluster_quality = float(
            clustered_coverage
            * cluster_separation_margin
            * max(0.0, 1.0 - 0.5 * anisotropy_penalty)
        )
        reaction_headroom = float(
            np.clip(float(np.median(div_high)) if div_high.size > 0 else 0.0, 0.0, 1.0)
        )
        raw_downstream = float(
            0.75 * debiased_cluster_quality
            + 0.25 * otsu_eta_sq * max(0.0, 1.0 - inter_centroid_cos)
        )

        raw_downstream_by_l[l_idx] = raw_downstream
        m1_by_l[l_idx] = {
            "divergent_count": len(div_idxs),
            "sieved_neutral_count": len(neu_idxs),
            "otsu_gap_ratio": otsu_gap_ratio,
            "otsu_eta_sq": otsu_eta_sq,
            "reaction_headroom": reaction_headroom,
            "self_partition_num_clusters": len(clusters),
            "clustered_coverage": clustered_coverage,
            "weighted_intra_cos": weighted_intra_cos,
            "inter_centroid_cos": inter_centroid_cos,
            "cluster_separation_margin": cluster_separation_margin,
            "raw_anisotropy_cos": raw_anisotropy_cos,
            "anisotropy_penalty": anisotropy_penalty,
            "debiased_cluster_quality": debiased_cluster_quality,
            "raw_downstream_score": raw_downstream,
        }

    # Select canonical best_cluster_layer (argmax raw_downstream; tie-break closest to 0.58 * num_layers)
    target_cluster_pos = 0.58 * float(eff_num_layers)
    best_cluster_layer = max(
        candidate_layers,
        key=lambda l_idx: (
            1 if len(cl_by_l[l_idx]["clusters"]) > 0 else 0,
            raw_downstream_by_l[l_idx],
            -abs((l_idx + 1) - target_cluster_pos),
            -l_idx,
        ),
    )
    best_sieve = sieve_by_l[best_cluster_layer]
    best_div_indices = list(best_sieve["divergent_indices"])
    best_neu_indices = list(best_sieve["sieved_neutral_indices"])
    best_cl = _ensure_nonempty_v3_clustering(
        bundle.delta_y_by_layer[best_cluster_layer][best_div_indices],
        best_sieve["format_axis_dst"],
        cl_by_l[best_cluster_layer],
    )

    # ------------------------------------------------------------------
    # Metric 2 · Upstream Cross-Context Net Separation (Woodbury-Fisher + Stress30)
    # ------------------------------------------------------------------
    m2_by_l: Dict[int, Dict[str, Any]] = {}
    raw_upstream_by_l: Dict[int, float] = {}
    safety_pass_by_l: Dict[int, bool] = {}

    for l_idx in candidate_layers:
        scene_l = bundle.scene_vecs_by_layer[l_idx]
        base_off = bundle.off_vecs_by_layer[l_idx]
        if base_off.shape[0] > 0:
            comb_off = base_off
        elif best_neu_indices:
            comb_off = scene_l[best_neu_indices]
        else:
            comb_off = np.zeros((0, bundle.d_model), dtype=np.float32)

        bg_l = (
            np.mean(comb_off.astype(np.float64), axis=0).astype(np.float32)
            if comb_off.shape[0] > 0
            else np.zeros((bundle.d_model,), dtype=np.float32)
        )
        # Preserve natural layer RMS scale before Woodbury Fisher!
        off_centered = (
            (comb_off.astype(np.float64) - bg_l.astype(np.float64)[None, :]).astype(np.float32)
            if comb_off.shape[0] > 0
            else np.zeros((0, bundle.d_model), dtype=np.float32)
        )
        off_unit = (
            _unit_norm_rows(off_centered)
            if off_centered.shape[0] > 0
            else np.zeros((0, bundle.d_model), dtype=np.float32)
        )
        pref_raw = bundle.prefix_off_vecs_by_layer.get(
            l_idx, np.zeros((0, bundle.d_model), dtype=np.float32)
        )
        pref_unit = (
            _unit_norm_rows((pref_raw.astype(np.float64) - bg_l.astype(np.float64)[None, :]).astype(np.float32))
            if pref_raw.shape[0] > 0
            else None
        )

        # Fit Woodbury-Fisher multi-prototypes per cluster in best_cl
        centered_by_c: List[np.ndarray] = []
        unit_by_c: List[np.ndarray] = []
        for c_item in best_cl["clusters"]:
            g_indices = [best_div_indices[i] for i in c_item["member_indices"]]
            raw_c = scene_l[g_indices]
            cent_c = (raw_c.astype(np.float64) - bg_l.astype(np.float64)[None, :]).astype(np.float32)
            centered_by_c.append(cent_c)
            unit_by_c.append(_unit_norm_rows(cent_c))

        proto_entries: List[Tuple[str, str, np.ndarray, Sequence[np.ndarray]]] = []
        n_off = int(off_centered.shape[0])
        for c_idx, c_item in enumerate(best_cl["clusters"]):
            x_c = centered_by_c[c_idx]
            u_c = unit_by_c[c_idx]
            sub_groups = _average_linkage_cosine_agglomerative(
                u_c,
                merge_cosine=0.56,
                min_link_cosine=None,
                max_clusters=4,
            )
            sub_groups.sort(key=lambda sg: (-len(sg), sg[0]))

            opp_chunks = [centered_by_c[k] for k in c_item["opposing_indices"]]
            opp_c = (
                np.concatenate(opp_chunks, axis=0)
                if opp_chunks
                else np.zeros((0, bundle.d_model), dtype=np.float32)
            )
            n_opp = int(opp_c.shape[0])
            if n_off > 0 and n_opp > 0:
                neg_mat = np.concatenate([off_centered, opp_c], axis=0)
                w_off = np.full((n_off,), 1.0 / n_off, dtype=np.float64)
                w_opp = np.full((n_opp,), 0.35 / n_opp, dtype=np.float64)
                neg_w: Optional[np.ndarray] = np.concatenate([w_off, w_opp], axis=0)
            elif n_off > 0:
                neg_mat = off_centered
                neg_w = None
            elif n_opp > 0:
                neg_mat = opp_c
                neg_w = None
            else:
                neg_mat = np.zeros((0, bundle.d_model), dtype=np.float32)
                neg_w = None

            p_rows: List[np.ndarray] = []
            sub_units: List[np.ndarray] = []
            for sg in sub_groups:
                x_sg = np.ascontiguousarray(x_c[sg], dtype=np.float32)
                p_rows.append(
                    fit_woodbury_fisher_direction(
                        x_sg, neg_mat, shrinkage=0.30, reg_lambda=0.18, neg_weights=neg_w
                    )
                )
                sub_units.append(_unit_norm_rows(x_sg))
            proto_entries.append(
                (
                    str(c_item["cluster_id"]),
                    str(c_item["node_kind"]),
                    np.ascontiguousarray(np.stack(p_rows, axis=0), dtype=np.float32),
                    sub_units,
                )
            )

        cal_diag = _calibrate_union_bound_deadzones_v3(
            proto_entries, off_unit, prefix_off_unit=pref_unit
        )
        union_off_fpr = float(cal_diag["union_off_false_trigger_rate"])
        protos = cal_diag["prototypes"]
        margins = [float(p["pos_q25_cosine"]) - float(p["deadzone_tau"]) for p in protos]
        mean_q25_minus_tau = float(np.mean(margins)) if margins else 0.0
        min_q25_minus_tau = float(np.min(margins)) if margins else 0.0
        mean_max_off_cos = (
            float(np.mean([float(p["max_off_cosine"]) for p in protos])) if protos else 0.0
        )
        pos_above_tau_rate = (
            float(np.mean([float(p["pos_above_tau_rate"]) for p in protos])) if protos else 0.0
        )

        bg_pairwise_cos = _compute_ambient_bg_pairwise_cos(comb_off, bg_l, max_rows=128)
        raw_off_anisotropy_cos = _compute_raw_off_anisotropy_cos(comb_off, max_rows=128)

        # Intra- and inter-cluster trigger cosines (diagnostics)
        intra_vals: List[float] = []
        for u_c in unit_by_c:
            if u_c.shape[0] >= 2:
                s_c = u_c.astype(np.float64) @ u_c.astype(np.float64).T
                iu = np.triu_indices(u_c.shape[0], k=1)
                intra_vals.extend(float(x) for x in s_c[iu].tolist())
        raw_intra_trigger_cos = float(np.mean(intra_vals)) if intra_vals else 0.0

        inter_sum, inter_cnt = 0.0, 0
        for ca in range(len(unit_by_c)):
            ua = unit_by_c[ca].astype(np.float64)
            for cb in range(ca + 1, len(unit_by_c)):
                ub = unit_by_c[cb].astype(np.float64)
                cross = ua @ ub.T
                inter_sum += float(np.sum(cross))
                inter_cnt += int(cross.size)
        inter_cluster_trigger_cos = float(inter_sum / inter_cnt) if inter_cnt > 0 else 0.0
        intra_minus_inter_trigger_gap = float(raw_intra_trigger_cos - inter_cluster_trigger_cos)
        debiased_trigger_coherence = float(
            max(0.0, raw_intra_trigger_cos - max(0.0, bg_pairwise_cos))
        )

        stress30 = measure_30proto_union_margin(
            bundle,
            best_div_indices,
            best_neu_indices,
            l_idx,
            num_clusters=10,
            prototypes_per_cluster=3,
            seed=int(seed),
        )
        s30_fpr = float(stress30["union_off_fpr"])
        s30_mean = float(stress30["mean_q25_minus_tau"])
        s30_min = float(stress30["min_q25_minus_tau"])
        s30_pos_rate = float(stress30["pos_above_tau_rate"])

        # Exact #032 V3 Safety Gate & Upstream Score
        sat_mar = float(
            min(max(mean_q25_minus_tau, 0.0) / 0.25, 1.0)
            * min(max(s30_mean, 0.0) / 0.25, 1.0)
        )
        safety_pass = bool(
            union_off_fpr == 0.0
            and s30_fpr == 0.0
            and mean_q25_minus_tau > 0.0
            and s30_mean > 0.0
        )
        if not safety_pass:
            raw_upstream = 0.0
        else:
            raw_upstream = float(
                0.50 * max(0.0, mean_q25_minus_tau)
                + 0.25 * max(0.0, min_q25_minus_tau)
                + 0.25 * max(0.0, s30_mean)
            )

        safety_pass_by_l[l_idx] = safety_pass
        raw_upstream_by_l[l_idx] = raw_upstream
        m2_by_l[l_idx] = {
            "union_off_fpr": union_off_fpr,
            "mean_q25_minus_tau": mean_q25_minus_tau,
            "min_q25_minus_tau": min_q25_minus_tau,
            "mean_max_off_cos": mean_max_off_cos,
            "pos_above_tau_rate": pos_above_tau_rate,
            "bg_pairwise_cos": bg_pairwise_cos,
            "raw_intra_trigger_cos": raw_intra_trigger_cos,
            "inter_cluster_trigger_cos": inter_cluster_trigger_cos,
            "intra_minus_inter_trigger_gap": intra_minus_inter_trigger_gap,
            "raw_off_anisotropy_cos": raw_off_anisotropy_cos,
            "safety_margin_saturation": sat_mar,
            "debiased_trigger_coherence": debiased_trigger_coherence,
            "stress30_union_off_fpr": s30_fpr,
            "stress30_mean_q25_minus_tau": s30_mean,
            "stress30_min_q25_minus_tau": s30_min,
            "stress30_pos_above_tau_rate": s30_pos_rate,
            "raw_upstream_score": raw_upstream,
        }

    # ------------------------------------------------------------------
    # Cross-Layer Min-Max Fusion & Ranking
    # ------------------------------------------------------------------
    ds_norm_by_l = _min_max_normalize_map(raw_downstream_by_l)
    us_norm_by_l = _min_max_normalize_map(raw_upstream_by_l)
    combined_by_l: Dict[int, float] = {}
    depth_frac_by_l: Dict[int, float] = {}
    for l_idx in candidate_layers:
        depth_frac_by_l[l_idx] = float(l_idx + 1) / float(eff_num_layers)
        if not safety_pass_by_l[l_idx]:
            combined_by_l[l_idx] = -1.0
        else:
            combined_by_l[l_idx] = float(0.70 * ds_norm_by_l[l_idx] + 0.30 * us_norm_by_l[l_idx])

    ranked_layers = tuple(
        sorted(
            candidate_layers,
            key=lambda l_idx: (
                int(safety_pass_by_l[l_idx]),
                combined_by_l[l_idx],
                raw_upstream_by_l[l_idx],
                -abs(depth_frac_by_l[l_idx] - 0.58),
                -l_idx,
            ),
            reverse=True,
        )
    )

    metrics_ordered: List[LayerProxyMetrics] = []
    for rank_pos, l_idx in enumerate(ranked_layers, start=1):
        m1 = m1_by_l[l_idx]
        m2 = m2_by_l[l_idx]
        metrics_ordered.append(
            LayerProxyMetrics(
                layer_idx=int(l_idx),
                layer_type=str(layer_types.get(l_idx, "full_attention")),
                depth_frac=depth_frac_by_l[l_idx],
                divergent_count=int(m1["divergent_count"]),
                sieved_neutral_count=int(m1["sieved_neutral_count"]),
                otsu_gap_ratio=float(m1["otsu_gap_ratio"]),
                otsu_eta_sq=float(m1["otsu_eta_sq"]),
                reaction_headroom=float(m1["reaction_headroom"]),
                self_partition_num_clusters=int(m1["self_partition_num_clusters"]),
                clustered_coverage=float(m1["clustered_coverage"]),
                weighted_intra_cos=float(m1["weighted_intra_cos"]),
                inter_centroid_cos=float(m1["inter_centroid_cos"]),
                cluster_separation_margin=float(m1["cluster_separation_margin"]),
                raw_anisotropy_cos=float(m1["raw_anisotropy_cos"]),
                anisotropy_penalty=float(m1["anisotropy_penalty"]),
                debiased_cluster_quality=float(m1["debiased_cluster_quality"]),
                raw_downstream_score=float(m1["raw_downstream_score"]),
                union_off_fpr=float(m2["union_off_fpr"]),
                mean_q25_minus_tau=float(m2["mean_q25_minus_tau"]),
                min_q25_minus_tau=float(m2["min_q25_minus_tau"]),
                mean_max_off_cos=float(m2["mean_max_off_cos"]),
                pos_above_tau_rate=float(m2["pos_above_tau_rate"]),
                bg_pairwise_cos=float(m2["bg_pairwise_cos"]),
                raw_intra_trigger_cos=float(m2["raw_intra_trigger_cos"]),
                inter_cluster_trigger_cos=float(m2["inter_cluster_trigger_cos"]),
                intra_minus_inter_trigger_gap=float(m2["intra_minus_inter_trigger_gap"]),
                raw_off_anisotropy_cos=float(m2["raw_off_anisotropy_cos"]),
                safety_margin_saturation=float(m2["safety_margin_saturation"]),
                debiased_trigger_coherence=float(m2["debiased_trigger_coherence"]),
                stress30_union_off_fpr=float(m2["stress30_union_off_fpr"]),
                stress30_mean_q25_minus_tau=float(m2["stress30_mean_q25_minus_tau"]),
                stress30_min_q25_minus_tau=float(m2["stress30_min_q25_minus_tau"]),
                stress30_pos_above_tau_rate=float(m2["stress30_pos_above_tau_rate"]),
                raw_upstream_score=float(m2["raw_upstream_score"]),
                downstream_norm=float(ds_norm_by_l[l_idx]),
                upstream_norm=float(us_norm_by_l[l_idx]),
                combined_score=float(combined_by_l[l_idx]),
                safety_pass=bool(safety_pass_by_l[l_idx]),
                rank=rank_pos,
            )
        )

    top2_layers = tuple(ranked_layers[:2])
    recommended_same = tuple((l_idx, l_idx) for l_idx in top2_layers)
    recommended_relay = (
        _build_recommended_relay_layers(top2_layers[0], candidate_layers)
        if top2_layers
        else ()
    )

    depth_summary: Dict[str, Any] = {
        "num_layers": eff_num_layers,
        "best_cluster_layer": int(best_cluster_layer),
        "best_cluster_depth_frac": float(depth_frac_by_l[best_cluster_layer]),
        "top2_layers": [int(l) for l in top2_layers],
        "top2_depth_fracs": [float(depth_frac_by_l[l]) for l in top2_layers],
        "recommended_relay_layers": [int(l) for l in recommended_relay],
        "recommended_relay_depth_fracs": [float(depth_frac_by_l[l]) for l in recommended_relay],
    }

    posthoc_audit: Optional[Dict[str, Any]] = None
    if include_posthoc_audit and len(bundle.eval_group_hints) == len(bundle.pair_ids):
        per_layer_audit: Dict[str, Any] = {}
        for l_idx in candidate_layers:
            div_idxs = sieve_by_l[l_idx]["divergent_indices"]
            cl = cl_by_l[l_idx]
            correct, total = 0, 0
            for c_item in cl["clusters"]:
                counts: Dict[str, int] = {}
                for local_i in c_item["member_indices"]:
                    g_i = div_idxs[local_i]
                    hint = bundle.eval_group_hints[g_i] or "unknown"
                    counts[hint] = counts.get(hint, 0) + 1
                if counts:
                    correct += max(counts.values())
                    total += sum(counts.values())
            purity = float(correct / total) if total > 0 else 0.0
            per_layer_audit[str(l_idx)] = {
                "overall_purity": purity,
                "clustered_coverage": float(m1_by_l[l_idx]["clustered_coverage"]),
            }
        posthoc_audit = {
            "note": "Post-hoc audit strictly excluded from all generation-free scores and rankings.",
            "by_layer": per_layer_audit,
        }

    scoring_seconds = float(time.perf_counter() - t0)
    return GoldenLayerDiscoveryResult(
        backbone_key=eff_backbone,
        model_repo=eff_repo,
        num_layers=eff_num_layers,
        best_cluster_layer=int(best_cluster_layer),
        top2_layers=top2_layers,
        recommended_same_layer_configs=recommended_same,
        recommended_relay_layers=recommended_relay,
        depth_summary=depth_summary,
        ranked_layers=ranked_layers,
        layer_metrics=tuple(metrics_ordered),
        candidate_plan=candidate_plan,
        timing_seconds={
            "capture_seconds": 0.0,
            "scoring_seconds": scoring_seconds,
            "total_discovery_seconds": scoring_seconds,
        },
        posthoc_audit=posthoc_audit,
    )


# ---------------------------------------------------------------------------
# 6. Chat-Aligned Capture, Disk Cache Reuse & End-to-End Discovery
# ---------------------------------------------------------------------------


def _slice_user_span_and_pool(
    item: LayerActivationItem,
    role_ids: Optional[Dict[str, Any]],
    *,
    skip_prefix_positions: int = 2,
    outlier_multiplier: float = 5.0,
    collect_prefixes: bool = False,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    hs = np.asarray(item.hidden_states, dtype=np.float64)
    if hs.ndim == 1:
        hs = hs[None, :]
    t_len = int(hs.shape[0])
    tids = [int(x) for x in item.token_ids]

    bounds = (
        _find_latest_user_turn_bounds(tids, role_ids)
        if (role_ids and len(tids) == t_len and has_chat_turn_marker(tids, role_ids))
        else None
    )
    if bounds is not None:
        turn_start, u0, u1, _probe_end = bounds
        if turn_start == 0:
            u0 = max(u0, min(int(skip_prefix_positions), u1))
        user_seq = hs[u0:u1] if u1 > u0 else hs[max(0, u1 - 1) : max(1, u1)]
    else:
        sk = max(0, int(skip_prefix_positions))
        user_seq = hs[sk:] if t_len > sk else hs

    mean_vec = _pool_span_with_outlier_guard(user_seq, outlier_multiplier=outlier_multiplier)
    prefixes: List[np.ndarray] = []
    if collect_prefixes and user_seq.shape[0] >= 4:
        for frac in (0.35, 0.65):
            k_end = max(2, int(round(frac * float(user_seq.shape[0]))))
            if k_end < user_seq.shape[0]:
                prefixes.append(
                    _pool_span_with_outlier_guard(
                        user_seq[:k_end], outlier_multiplier=outlier_multiplier
                    )
                )
    return mean_vec, prefixes


def _slice_reply_span_and_pool(
    item: LayerActivationItem,
    prompt_len: int,
    *,
    skip_prefix_positions: int = 2,
    outlier_multiplier: float = 5.0,
) -> np.ndarray:
    hs = np.asarray(item.hidden_states, dtype=np.float64)
    if hs.ndim == 1:
        hs = hs[None, :]
    t_len = int(hs.shape[0])
    if prompt_len > 0 and t_len > prompt_len:
        reply_seq = hs[prompt_len:]
    else:
        sk = max(0, int(skip_prefix_positions))
        reply_seq = hs[sk:] if t_len > sk else hs
    return _pool_span_with_outlier_guard(reply_seq, outlier_multiplier=outlier_multiplier)


def capture_layer_finder_bundle(
    backend: Any,
    model: Any,
    tokenizer: Any,
    *,
    pairs: Sequence[SceneReplyPair],
    d_off_prompts: Sequence[str],
    layers: Sequence[int],
    model_repo: str = "",
    backbone_key: str = "",
    num_layers: Optional[int] = None,
    skip_prefix_positions: int = 2,
    outlier_multiplier: float = 5.0,
    pack_fingerprint: str = "",
    include_prefix_off: bool = True,
) -> LayerFinderCaptureBundle:
    """
    Single-pass chat-aligned multi-layer activation capture for generation-free discovery:
      - Formats scene prompts and pure-objective `d_off` prompts via
        `format_messages_for_tokenizer(..., add_generation_prompt=True)`.
      - Pools strictly over `[u0, u1)` user content span with `outlier_multiplier=5.0`.
      - Slices `persona_reply` and `base_reply` strictly after `prompt_len` (reply-only!).
    """
    layer_list = tuple(sorted({int(l) for l in layers}))
    if not layer_list:
        raise ValueError("capture_layer_finder_bundle requires non-empty `layers`.")
    pair_list = list(pairs)
    if not pair_list:
        raise ValueError("capture_layer_finder_bundle requires at least 1 SceneReplyPair.")
    doff_list = [str(x) for x in d_off_prompts]

    role_ids = resolve_chat_role_token_ids(tokenizer) if tokenizer is not None else None

    scene_prompts_fmt: List[str] = []
    prompt_lens: List[int] = []
    pos_full_fmt: List[str] = []
    base_full_fmt: List[str] = []
    for p in pair_list:
        p_fmt = format_messages_for_tokenizer(
            tokenizer,
            [{"role": "user", "content": p.scene}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        scene_prompts_fmt.append(p_fmt)
        prompt_lens.append(len(_encode_text_ids(tokenizer, p_fmt)))
        pos_full_fmt.append(p_fmt + str(p.persona_reply or ""))
        base_full_fmt.append(p_fmt + str(p.base_reply or ""))

    doff_prompts_fmt = [
        format_messages_for_tokenizer(
            tokenizer,
            [{"role": "user", "content": q}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for q in doff_list
    ]

    scene_items_by_l = _extract_multilayer_items(
        backend, model, tokenizer, scene_prompts_fmt, layer_list, exclude_special_tokens=False
    )
    pos_items_by_l = _extract_multilayer_items(
        backend, model, tokenizer, pos_full_fmt, layer_list, exclude_special_tokens=False
    )
    base_items_by_l = _extract_multilayer_items(
        backend, model, tokenizer, base_full_fmt, layer_list, exclude_special_tokens=False
    )
    doff_items_by_l = (
        _extract_multilayer_items(
            backend, model, tokenizer, doff_prompts_fmt, layer_list, exclude_special_tokens=False
        )
        if doff_prompts_fmt
        else {l: [] for l in layer_list}
    )

    scene_vecs_by_l: Dict[int, np.ndarray] = {}
    delta_y_by_l: Dict[int, np.ndarray] = {}
    div_scores_by_l: Dict[int, np.ndarray] = {}
    off_vecs_by_l: Dict[int, np.ndarray] = {}
    prefix_off_by_l: Dict[int, np.ndarray] = {}
    d_model = 0

    for l in layer_list:
        sc_rows: List[np.ndarray] = []
        dy_rows: List[np.ndarray] = []
        div_rows: List[float] = []
        for idx, (s_it, p_it, b_it) in enumerate(
            zip(scene_items_by_l[l], pos_items_by_l[l], base_items_by_l[l])
        ):
            sc_v, _ = _slice_user_span_and_pool(
                s_it,
                role_ids,
                skip_prefix_positions=skip_prefix_positions,
                outlier_multiplier=outlier_multiplier,
                collect_prefixes=False,
            )
            p_v = _slice_reply_span_and_pool(
                p_it,
                prompt_lens[idx],
                skip_prefix_positions=skip_prefix_positions,
                outlier_multiplier=outlier_multiplier,
            )
            b_v = _slice_reply_span_and_pool(
                b_it,
                prompt_lens[idx],
                skip_prefix_positions=skip_prefix_positions,
                outlier_multiplier=outlier_multiplier,
            )
            dy_v = p_v - b_v
            denom = 0.5 * (float(np.linalg.norm(p_v)) + float(np.linalg.norm(b_v))) + 1e-8
            div_s = float(np.linalg.norm(dy_v) / denom)
            sc_rows.append(sc_v.astype(np.float32))
            dy_rows.append(dy_v.astype(np.float32))
            div_rows.append(div_s)

        sc_mat = np.stack(sc_rows, axis=0).astype(np.float32)
        d_model = int(sc_mat.shape[1])
        scene_vecs_by_l[l] = sc_mat
        delta_y_by_l[l] = np.stack(dy_rows, axis=0).astype(np.float32)
        div_scores_by_l[l] = np.asarray(div_rows, dtype=np.float32)

        off_rows: List[np.ndarray] = []
        pref_rows: List[np.ndarray] = []
        for d_it in doff_items_by_l[l]:
            ov, prefs = _slice_user_span_and_pool(
                d_it,
                role_ids,
                skip_prefix_positions=skip_prefix_positions,
                outlier_multiplier=outlier_multiplier,
                collect_prefixes=include_prefix_off,
            )
            off_rows.append(ov.astype(np.float32))
            for pv in prefs:
                pref_rows.append(pv.astype(np.float32))
        off_vecs_by_l[l] = (
            np.stack(off_rows, axis=0).astype(np.float32)
            if off_rows
            else np.zeros((0, d_model), dtype=np.float32)
        )
        prefix_off_by_l[l] = (
            np.stack(pref_rows, axis=0).astype(np.float32)
            if pref_rows
            else np.zeros((0, d_model), dtype=np.float32)
        )

    eff_num_layers = int(num_layers) if num_layers is not None else (max(layer_list) + 1)
    fp = pack_fingerprint or _compute_pack_fingerprint(pair_list, doff_list, model_repo=model_repo)

    return LayerFinderCaptureBundle(
        model_repo=str(model_repo or ""),
        backbone_key=str(backbone_key or "unknown"),
        num_layers=eff_num_layers,
        layers=layer_list,
        d_model=d_model,
        pair_ids=tuple(p.pair_id for p in pair_list),
        scene_vecs_by_layer=scene_vecs_by_l,
        delta_y_by_layer=delta_y_by_l,
        divergence_scores_by_layer=div_scores_by_l,
        off_vecs_by_layer=off_vecs_by_l,
        prefix_off_vecs_by_layer=prefix_off_by_l,
        pack_fingerprint=fp,
        eval_group_hints=tuple(
            str(
                getattr(p, "spectrum_domain", "")
                or getattr(p, "value_axis", "")
                or p.polarity
                or ""
            )
            for p in pair_list
        ),
        metadata={
            "outlier_multiplier": float(outlier_multiplier),
            "skip_prefix_positions": int(skip_prefix_positions),
            "num_pairs": len(pair_list),
            "num_d_off": len(doff_list),
        },
    )


def save_layer_finder_cache(
    bundle: LayerFinderCaptureBundle,
    cache_dir: Union[str, Path],
    *,
    discovery_result: Optional[GoldenLayerDiscoveryResult] = None,
    scoring_key: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Save compressed `.npz` capture bundle + `meta.json` (+ optional `discovery_result.json`)."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    npz_path = cdir / "layer_finder_bundle.npz"
    meta_path = cdir / "meta.json"
    res_path = cdir / "discovery_result.json"

    arrays: Dict[str, np.ndarray] = {}
    for l in bundle.layers:
        arrays[f"scene_l{l}"] = np.ascontiguousarray(bundle.scene_vecs_by_layer[l], dtype=np.float32)
        arrays[f"delta_y_l{l}"] = np.ascontiguousarray(bundle.delta_y_by_layer[l], dtype=np.float32)
        arrays[f"div_l{l}"] = np.ascontiguousarray(bundle.divergence_scores_by_layer[l], dtype=np.float32)
        arrays[f"off_l{l}"] = np.ascontiguousarray(bundle.off_vecs_by_layer[l], dtype=np.float32)
        arrays[f"pref_off_l{l}"] = np.ascontiguousarray(
            bundle.prefix_off_vecs_by_layer.get(l, np.zeros((0, bundle.d_model), dtype=np.float32)),
            dtype=np.float32,
        )
    np.savez_compressed(npz_path, **arrays)

    meta = {
        "schema_version": LAYER_FINDER_CACHE_SCHEMA_VERSION,
        "model_repo": bundle.model_repo,
        "backbone_key": bundle.backbone_key,
        "num_layers": int(bundle.num_layers),
        "selected_layers": [int(l) for l in bundle.layers],
        "d_model": int(bundle.d_model),
        "pack_fingerprint": bundle.pack_fingerprint,
        "pair_ids": list(bundle.pair_ids),
        "eval_group_hints": list(bundle.eval_group_hints),
        "metadata": dict(bundle.metadata),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    if discovery_result is not None:
        res_payload = discovery_result.to_dict()
        if scoring_key is not None:
            res_payload["cache_scoring_key"] = dict(scoring_key)
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(res_payload, f, ensure_ascii=False, indent=2)

    return cdir


def load_layer_finder_cache(
    cache_dir: Union[str, Path],
    *,
    required_layers: Optional[Sequence[int]] = None,
    expected_model_repo: Optional[str] = None,
    expected_pack_fingerprint: Optional[str] = None,
) -> Tuple[LayerFinderCaptureBundle, Optional[Dict[str, Any]]]:
    """
    Reload cached `LayerFinderCaptureBundle` (+ optional `discovery_result.json` dict),
    validating `required_layers`, `expected_model_repo`, and `expected_pack_fingerprint`.
    """
    cdir = Path(cache_dir)
    npz_path = cdir / "layer_finder_bundle.npz"
    meta_path = cdir / "meta.json"
    res_path = cdir / "discovery_result.json"

    if not npz_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Layer finder cache incomplete or missing under '{cdir}'.")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    if meta.get("schema_version") != LAYER_FINDER_CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"Layer finder cache schema mismatch: got {meta.get('schema_version')!r}, "
            f"expected {LAYER_FINDER_CACHE_SCHEMA_VERSION!r}."
        )

    cached_repo = str(meta.get("model_repo") or "")
    if expected_model_repo and cached_repo and cached_repo != str(expected_model_repo):
        raise ValueError(
            f"Layer finder cache model_repo mismatch: cached={cached_repo!r} != expected={expected_model_repo!r}."
        )

    cached_fp = str(meta.get("pack_fingerprint") or "")
    if expected_pack_fingerprint and cached_fp != str(expected_pack_fingerprint):
        raise ValueError(
            f"Layer finder cache pack_fingerprint mismatch: cached={cached_fp!r} != expected={expected_pack_fingerprint!r}."
        )

    cached_layers = tuple(sorted({int(l) for l in (meta.get("selected_layers") or ())}))
    if required_layers is not None:
        req_set = {int(l) for l in required_layers}
        if not req_set.issubset(set(cached_layers)):
            missing = sorted(req_set - set(cached_layers))
            raise ValueError(f"Layer finder cache missing required layers {missing}.")

    d_model = int(meta["d_model"])
    scene_by_l: Dict[int, np.ndarray] = {}
    dy_by_l: Dict[int, np.ndarray] = {}
    div_by_l: Dict[int, np.ndarray] = {}
    off_by_l: Dict[int, np.ndarray] = {}
    pref_by_l: Dict[int, np.ndarray] = {}

    with np.load(npz_path, allow_pickle=False) as data:
        for l in cached_layers:
            scene_by_l[l] = np.ascontiguousarray(data[f"scene_l{l}"], dtype=np.float32)
            dy_by_l[l] = np.ascontiguousarray(data[f"delta_y_l{l}"], dtype=np.float32)
            div_by_l[l] = np.ascontiguousarray(data[f"div_l{l}"], dtype=np.float32)
            off_by_l[l] = np.ascontiguousarray(data[f"off_l{l}"], dtype=np.float32)
            pk = f"pref_off_l{l}"
            pref_by_l[l] = (
                np.ascontiguousarray(data[pk], dtype=np.float32)
                if pk in data
                else np.zeros((0, d_model), dtype=np.float32)
            )

    bundle = LayerFinderCaptureBundle(
        model_repo=cached_repo,
        backbone_key=str(meta.get("backbone_key") or "unknown"),
        num_layers=int(meta["num_layers"]),
        layers=cached_layers,
        d_model=d_model,
        pair_ids=tuple(str(x) for x in (meta.get("pair_ids") or ())),
        scene_vecs_by_layer=scene_by_l,
        delta_y_by_layer=dy_by_l,
        divergence_scores_by_layer=div_by_l,
        off_vecs_by_layer=off_by_l,
        prefix_off_vecs_by_layer=pref_by_l,
        pack_fingerprint=cached_fp,
        eval_group_hints=tuple(str(x) for x in (meta.get("eval_group_hints") or ())),
        metadata=dict(meta.get("metadata") or {}),
    )

    cached_result: Optional[Dict[str, Any]] = None
    if res_path.is_file():
        try:
            with open(res_path, "r", encoding="utf-8") as f:
                cached_result = json.load(f)
        except Exception:
            cached_result = None

    return bundle, cached_result


def discover_golden_layers(
    backend: Any,
    model: Any,
    tokenizer: Any,
    *,
    attitude_pack: Optional[Union[AttitudeSceneReplyPack, str]] = None,
    book_ledger: Optional[Union[BookSoulLedger, str]] = None,
    pairs: Optional[Sequence[SceneReplyPair]] = None,
    blind_base_replies_path: Optional[str] = None,
    d_off_prompts: Optional[Sequence[str]] = None,
    lang: str = "zh",
    model_repo: str = "",
    backbone_key: str = "",
    model_config: Optional[Mapping[str, Any]] = None,
    min_depth_frac: float = 0.35,
    max_depth_frac: float = 0.75,
    attention_policy: str = "full_attention_only",
    max_candidate_layers: int = 12,
    explicit_layers: Optional[Sequence[int]] = None,
    min_divergence_ratio: float = 0.14,
    cache_dir: Optional[Union[str, Path]] = None,
    reuse_cache: bool = True,
    skip_prefix_positions: int = 2,
    outlier_multiplier: float = 5.0,
    include_posthoc_audit: bool = False,
    seed: int = 32,
) -> Tuple[GoldenLayerDiscoveryResult, LayerFinderCaptureBundle]:
    """
    End-to-end generation-free Auto Golden Layer Finder:
      1. Resolve legal candidate layers via `resolve_candidate_layers` (rejects linear_attention).
      2. Reuse disk cache in `cache_dir` if fingerprint + repo + layers match; otherwise run
         single-pass chat-aligned activation capture (`capture_layer_finder_bundle`).
      3. Score all candidate layers via `#032` V3 `score_layers_generation_free`.
    """
    # Resolve pairs & pure-objective d_off prompts
    pair_list: List[SceneReplyPair]
    eff_lang = str(lang or "zh").strip().lower()
    if pairs is not None:
        pair_list = [
            p if isinstance(p, SceneReplyPair) else SceneReplyPair.from_dict(p) for p in pairs
        ]
    elif attitude_pack is not None:
        pack = (
            attitude_pack
            if isinstance(attitude_pack, AttitudeSceneReplyPack)
            else load_attitude_pack(str(attitude_pack))
        )
        eff_lang = str(lang or pack.language or "zh").strip().lower()
        pair_list = pack.positive_and_neutral_pairs()
    elif book_ledger is not None:
        ledger = (
            book_ledger
            if isinstance(book_ledger, BookSoulLedger)
            else load_book_soul_ledger(str(book_ledger))
        )
        pack = ledger.project_slot3_attitude_pack(include_negative=False, require_scene=True)
        eff_lang = str(lang or pack.language or "zh").strip().lower()
        pair_list = pack.positive_and_neutral_pairs()
    else:
        raise ValueError("discover_golden_layers requires `pairs`, `attitude_pack`, or `book_ledger`.")

    if blind_base_replies_path and os.path.isfile(str(blind_base_replies_path)):
        with open(str(blind_base_replies_path), "r", encoding="utf-8") as f:
            raw_b = json.load(f)
        bmap: Dict[str, str] = {}
        if isinstance(raw_b, Mapping):
            if "pairs" in raw_b and "blind_base_replies" in raw_b:
                for p_it, rep in zip(raw_b["pairs"], raw_b["blind_base_replies"]):
                    pid = p_it.get("pair_id") if isinstance(p_it, Mapping) else str(p_it)
                    if pid and isinstance(rep, str) and rep.strip():
                        bmap[str(pid).strip()] = rep.strip()
            else:
                for k, v in raw_b.items():
                    if isinstance(v, str) and v.strip():
                        bmap[str(k).strip()] = v.strip()
        for p in pair_list:
            if not (p.base_reply and p.base_reply.strip()) and p.pair_id in bmap:
                p.base_reply = bmap[p.pair_id]

    if d_off_prompts is not None:
        doff_list = [str(x) for x in d_off_prompts]
    else:
        if eff_lang not in ("zh", "en"):
            eff_lang = "zh"
        doff_recs = get_d_off_objective_prompts(
            language=eff_lang, exclude_texts=list(_STORY_WRAPPED_TECH_EXCLUSIONS)
        )
        doff_list = [r["prompt"] for r in doff_recs]

    plan = resolve_candidate_layers(
        backend,
        model,
        min_depth_frac=min_depth_frac,
        max_depth_frac=max_depth_frac,
        attention_policy=attention_policy,
        max_candidate_layers=max_candidate_layers,
        explicit_layers=explicit_layers,
        model_config=model_config,
        backbone_key=backbone_key,
        model_repo=model_repo,
    )

    pack_fp = _compute_pack_fingerprint(pair_list, doff_list, model_repo=plan.model_repo)
    expected_scoring_key: Dict[str, Any] = {
        "pack_fingerprint": pack_fp,
        "selected_layers": [int(l) for l in plan.selected_layers],
        "min_divergence_ratio": float(min_divergence_ratio),
        "seed": int(seed),
        "include_posthoc_audit": bool(include_posthoc_audit),
    }

    t_cap = time.perf_counter()
    bundle: Optional[LayerFinderCaptureBundle] = None
    cached_res_dict: Optional[Dict[str, Any]] = None
    cache_hit = False

    # [BUG FIX - #044 True < 0.05s Disk Cache Hit Skipping Redundant Scoring]:
    # (1) Problem Fixed: `discover_golden_layers(..., reuse_cache=True)` previously reloaded
    #     the `.npz` bundle from disk but still re-ran `score_layers_generation_free` on every
    #     call, wasting CPU time when the pack, layers, and scoring parameters were unchanged.
    # (2) Resolution Logic: Persist `cache_scoring_key` (`pack_fingerprint`, `selected_layers`,
    #     `min_divergence_ratio`, `seed`, `include_posthoc_audit`) inside `discovery_result.json`;
    #     when all fields match on cache reload, deserialize `GoldenLayerDiscoveryResult.from_dict`
    #     directly and return immediately with `scoring_seconds = 0.0` and `cache_hit = 1.0`.
    # (3) Caveats: Any change in `pack_fingerprint`, `selected_layers`, `min_divergence_ratio`,
    #     `seed`, or `include_posthoc_audit` cleanly re-runs `score_layers_generation_free` on
    #     the cached bundle and refreshes `discovery_result.json` with zero forward passes.
    if cache_dir is not None and reuse_cache:
        try:
            bundle, cached_res_dict = load_layer_finder_cache(
                cache_dir,
                required_layers=plan.selected_layers,
                expected_model_repo=plan.model_repo or None,
                expected_pack_fingerprint=pack_fp,
            )
            cache_hit = True
        except (FileNotFoundError, ValueError):
            bundle = None
            cached_res_dict = None

    if bundle is None:
        bundle = capture_layer_finder_bundle(
            backend,
            model,
            tokenizer,
            pairs=pair_list,
            d_off_prompts=doff_list,
            layers=plan.selected_layers,
            model_repo=plan.model_repo,
            backbone_key=plan.backbone_key,
            num_layers=plan.num_layers,
            skip_prefix_positions=skip_prefix_positions,
            outlier_multiplier=outlier_multiplier,
            pack_fingerprint=pack_fp,
        )
    capture_seconds = float(time.perf_counter() - t_cap)

    # Fast-path: return deserialized discovery_result.json directly when scoring key matches
    if cache_hit and isinstance(cached_res_dict, Mapping):
        ck = cached_res_dict.get("cache_scoring_key")
        if (
            isinstance(ck, Mapping)
            and str(ck.get("pack_fingerprint", "")) == expected_scoring_key["pack_fingerprint"]
            and [int(x) for x in (ck.get("selected_layers") or ())] == expected_scoring_key["selected_layers"]
            and abs(float(ck.get("min_divergence_ratio", -1.0)) - expected_scoring_key["min_divergence_ratio"]) <= 1e-12
            and int(ck.get("seed", -999999)) == expected_scoring_key["seed"]
            and bool(ck.get("include_posthoc_audit", None)) == expected_scoring_key["include_posthoc_audit"]
        ):
            try:
                cached_result = GoldenLayerDiscoveryResult.from_dict(cached_res_dict)
                cached_result.candidate_plan = plan
                cached_result.timing_seconds = {
                    "capture_seconds": capture_seconds,
                    "scoring_seconds": 0.0,
                    "total_discovery_seconds": capture_seconds,
                    "cache_hit": 1.0,
                }
                return cached_result, bundle
            except Exception:
                pass

    t_score = time.perf_counter()
    result = score_layers_generation_free(
        bundle,
        candidate_plan=plan,
        min_divergence_ratio=min_divergence_ratio,
        include_posthoc_audit=include_posthoc_audit,
        seed=seed,
    )
    scoring_seconds = float(time.perf_counter() - t_score)
    result.timing_seconds = {
        "capture_seconds": capture_seconds,
        "scoring_seconds": scoring_seconds,
        "total_discovery_seconds": float(capture_seconds + scoring_seconds),
        "cache_hit": 1.0 if cache_hit else 0.0,
    }
    if cache_dir is not None:
        save_layer_finder_cache(
            bundle, cache_dir, discovery_result=result, scoring_key=expected_scoring_key
        )

    return result, bundle


def format_discovery_summary_table(result: GoldenLayerDiscoveryResult) -> str:
    """Format a compact, human-readable discovery scorecard table."""
    lines = [
        f"Auto Golden Layer Finder ({result.backbone_key} | {result.num_layers}L)",
        f"  best_cluster_layer=L{result.best_cluster_layer}  "
        f"top2={[f'L{l}' for l in result.top2_layers]}  "
        f"recommended_relay={[f'L{l}' for l in result.recommended_relay_layers]}",
        "Rank | Layer | Type              | Depth | Pass | Comb   | Down   | Up     | q25-tau | S30-m  | FPR",
        "-----+-------+-------------------+-------+------+--------+--------+--------+---------+--------+------",
    ]
    for m in result.layer_metrics:
        lines.append(
            f"{m.rank:4d} | L{m.layer_idx:<4d} | {m.layer_type:<17s} | "
            f"{m.depth_frac:5.2f} | {'YES' if m.safety_pass else 'NO ':4s} | "
            f"{m.combined_score:6.3f} | {m.raw_downstream_score:6.3f} | "
            f"{m.raw_upstream_score:6.3f} | {m.mean_q25_minus_tau:+7.3f} | "
            f"{m.stress30_mean_q25_minus_tau:+6.3f} | {m.union_off_fpr:4.2f}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 7. Synthetic 28L Dry-Run Smoke Environment & CLI
# ---------------------------------------------------------------------------


def build_dry_run_smoke_environment(
    *,
    num_layers: int = 28,
    d_model: int = 48,
    golden_layer: int = 16,
    seed: int = 44,
) -> Dict[str, Any]:
    """Build a deterministic 28L zero-HF-weight smoke environment with a clear golden peak."""
    rng = np.random.default_rng(int(seed))
    Q, _ = np.linalg.qr(rng.normal(size=(d_model, d_model)))

    class _SmokeLayer:
        def __init__(self, layer_type: str = "full_attention") -> None:
            self.layer_type = layer_type

    class _SmokeModel:
        def __init__(self) -> None:
            self.name_or_path = "synthetic/Smoke-28L-FullAttn"
            self.layers = [_SmokeLayer("full_attention") for _ in range(num_layers)]
            self.config = {
                "num_hidden_layers": num_layers,
                "hidden_size": d_model,
                "layer_types": ["full_attention"] * num_layers,
            }

    class _SmokeTokenizer:
        pad_token_id = 0
        bos_token_id = 1
        eos_token_id = 2
        unk_token_id = 3
        all_special_ids = [0, 1, 2, 3, 4, 5]

        def convert_tokens_to_ids(self, tok: str) -> int:
            return {
                "<|im_start|>": 4,
                "<|im_end|>": 5,
                "user": 6,
                "assistant": 7,
                "system": 8,
            }.get(tok, 3)

        def apply_chat_template(
            self,
            messages: Sequence[Mapping[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = False,
        ) -> str:
            parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n")
            return "".join(parts)

        def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
            s = str(text)
            ids: List[int] = []
            i = 0
            while i < len(s):
                if s.startswith("<|im_start|>user", i):
                    ids.extend([4, 6])
                    i += len("<|im_start|>user")
                elif s.startswith("<|im_start|>assistant", i):
                    ids.extend([4, 7])
                    i += len("<|im_start|>assistant")
                elif s.startswith("<|im_start|>", i):
                    ids.append(4)
                    i += len("<|im_start|>")
                elif s.startswith("<|im_end|>", i):
                    ids.append(5)
                    i += len("<|im_end|>")
                elif s[i] == "\n":
                    ids.append(9)
                    i += 1
                else:
                    ids.append(20 + (ord(s[i]) % 200))
                    i += 1
            return ids or [20]

    class _SmokeBackend:
        precision = "8bit"

        def list_all_layer_types(
            self,
            model_obj: Any,
            model_config: Optional[Mapping[str, Any]] = None,
            backbone_key: str = "",
        ) -> Dict[int, str]:
            return list_all_layer_types(model_obj, model_config=model_config, backbone_key=backbone_key)

        def extract_multilayer_activations(
            self,
            model_obj: Any,
            tok_obj: Any,
            texts: Sequence[str],
            target_layers: Optional[Sequence[int]] = None,
            exclude_special_tokens: bool = False,
            pooling: str = "none",
            *,
            layers: Optional[Sequence[int]] = None,
        ) -> Dict[int, List[LayerActivationItem]]:
            eff_l = sorted({int(l) for l in (target_layers if target_layers is not None else layers or ())})
            out: Dict[int, List[LayerActivationItem]] = {l: [] for l in eff_l}
            for txt in texts:
                tids = tok_obj.encode(txt)
                t_len = len(tids)
                # Separate user part vs assistant reply part in ChatML string
                asst_marker = "<|im_start|>assistant\n"
                if asst_marker in txt:
                    p_part, r_part = txt.split(asst_marker, 1)
                    p_len = len(tok_obj.encode(p_part + asst_marker))
                else:
                    p_part, r_part = txt, ""
                    p_len = t_len

                for l_idx in eff_l:
                    seed_bytes = hashlib.blake2b(
                        f"{seed}|{l_idx}|{txt}".encode("utf-8"), digest_size=8
                    ).digest()
                    l_rng = np.random.default_rng(int.from_bytes(seed_bytes, "little") % (2**31 - 1))
                    # Smooth Gaussian SNR peak centered strictly at golden_layer
                    dist = abs(l_idx - golden_layer) / 3.0
                    signal_gain = float(math.exp(-0.5 * dist * dist))
                    noise_std = float(0.18 + 0.55 * (1.0 - signal_gain))
                    hs = l_rng.normal(scale=noise_std, size=(t_len, d_model))
                    # User prompt manifold
                    if "[GRP0]" in p_part:
                        hs[:p_len] += (0.35 + 2.8 * signal_gain) * Q[:, 0]
                    elif "[GRP1]" in p_part:
                        hs[:p_len] += (0.35 + 2.8 * signal_gain) * Q[:, 1]
                    elif "[GRP2]" in p_part:
                        hs[:p_len] += (0.35 + 2.8 * signal_gain) * Q[:, 2]
                    elif "[NEU]" in p_part:
                        hs[:p_len] += 0.6 * Q[:, 4]
                    else:
                        # Pure objective D_off
                        hs[:p_len] += 1.0 * Q[:, 5]

                    # Reply manifold strictly on [p_len:]
                    if r_part and t_len > p_len:
                        if "[POS0]" in r_part:
                            hs[p_len:] += (0.35 + 3.0 * signal_gain) * Q[:, 10]
                        elif "[POS1]" in r_part:
                            hs[p_len:] += (0.35 + 3.0 * signal_gain) * Q[:, 11]
                        elif "[POS2]" in r_part:
                            hs[p_len:] += (0.35 + 3.0 * signal_gain) * Q[:, 12]
                        elif "[NEG]" in r_part:
                            hs[p_len:] -= (0.35 + 2.5 * signal_gain) * Q[:, 10] + 1.8 * Q[:, 13]
                        elif "[BASE]" in r_part:
                            hs[p_len:] += 0.3 * Q[:, 14]

                    out[l_idx].append(
                        LayerActivationItem(
                            hidden_states=hs.astype(np.float32),
                            token_ids=list(tids),
                        )
                    )
            return out

    smoke_domains = ("life_worth", "wealth_utility", "epistemology")
    pairs: List[SceneReplyPair] = []
    for g in range(3):
        for i in range(6):
            pairs.append(
                SceneReplyPair(
                    pair_id=f"smoke_g{g}_{i:02d}",
                    scene=f"[GRP{g}] 场景样本{g}_{i}测试",
                    persona_reply=f"[POS{g}] 坚定立场回答{g}_{i}",
                    base_reply=f"[BASE] 客观平实基座回答{g}_{i}",
                    polarity="positive",
                    spectrum_domain=smoke_domains[g],
                )
            )
    for i in range(4):
        pairs.append(
            SceneReplyPair(
                pair_id=f"smoke_neu_{i:02d}",
                scene=f"[NEU] 日常平静场景{i}",
                persona_reply=f"[BASE] 客观平实基座回答_neu_{i}",
                base_reply=f"[BASE] 客观平实基座回答_neu_{i}",
                polarity="neutral_anchor",
                spectrum_domain="neutral_daily",
            )
        )

    pack = AttitudeSceneReplyPack(pack_id="smoke_28l_pack", language="zh", pairs=pairs)
    d_off = [f"客观技术百科事实问题编号{i}：什么是物理定律？" for i in range(16)]
    return {
        "backend": _SmokeBackend(),
        "model": _SmokeModel(),
        "tokenizer": _SmokeTokenizer(),
        "pack": pack,
        "d_off_prompts": d_off,
        "golden_layer": golden_layer,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.miners.attitude.layer_finder",
        description="Cross-model generation-free Auto Golden Layer Finder (#032 V3).",
    )
    parser.add_argument("--dry-run-smoke", action="store_true", help="Run synthetic 28L smoke test with zero HF weights.")
    parser.add_argument("--model", type=str, default="", help="Model repo or local path.")
    parser.add_argument("--backend", type=str, default="auto", choices=("auto", "mlx", "torch"))
    parser.add_argument("--precision", type=str, default="8bit", help="Precision policy (4bit strictly forbidden).")
    parser.add_argument("--attitude-pack", type=str, default="", help="Path to AttitudeSceneReplyPack directory.")
    parser.add_argument("--book-ledger", type=str, default="", help="Path to BookSoulLedger directory.")
    parser.add_argument("--blind-base-replies", type=str, default="", help="Optional blind_base_replies.json path.")
    parser.add_argument("--lang", type=str, default="zh", choices=("zh", "en"))
    parser.add_argument("--cache-dir", type=str, default="", help="Optional disk cache directory for capture bundle.")
    parser.add_argument("--output-dir", type=str, default="", help="Output directory for discovery JSON / exported slice.")
    parser.add_argument("--explicit-layers", type=str, default="", help="Comma-separated explicit layer indices.")
    parser.add_argument(
        "--attention-policy",
        type=str,
        default="full_attention_only",
        choices=LEGAL_ATTENTION_POLICIES,
    )
    parser.add_argument("--max-candidate-layers", type=int, default=12)
    parser.add_argument("--export-slice", action="store_true", help="Compile & export zero-SAE ValueForest slice.")
    parser.add_argument("--persona-id", type=str, default="persona", help="Persona ID for --export-slice.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    validate_v2_1_precision(str(args.precision))
    explicit_layers = (
        [int(x.strip()) for x in args.explicit_layers.split(",") if x.strip()]
        if str(args.explicit_layers or "").strip()
        else None
    )

    if args.dry_run_smoke:
        env = build_dry_run_smoke_environment()
        backend = env["backend"]
        model = env["model"]
        tokenizer = env["tokenizer"]
        pack = env["pack"]
        d_off_prompts = env["d_off_prompts"]
        model_repo = model.name_or_path
        ledger = None
    else:
        if not args.model:
            parser.error("--model is required unless --dry-run-smoke is specified.")
        if not args.attitude_pack and not args.book_ledger:
            parser.error("Provide --attitude-pack or --book-ledger unless --dry-run-smoke is specified.")
        validate_v2_1_precision(str(args.model))
        backend = create_backend(backend=args.backend, precision=args.precision)
        model, tokenizer = backend.load_model_and_tokenizer(args.model)
        model_repo = str(args.model)
        pack = args.attitude_pack or None
        ledger = args.book_ledger or None
        d_off_prompts = None

    result, _bundle = discover_golden_layers(
        backend,
        model,
        tokenizer,
        attitude_pack=pack,
        book_ledger=ledger,
        blind_base_replies_path=args.blind_base_replies or None,
        d_off_prompts=d_off_prompts,
        lang=args.lang,
        model_repo=model_repo,
        attention_policy=args.attention_policy,
        max_candidate_layers=int(args.max_candidate_layers),
        explicit_layers=explicit_layers,
        cache_dir=args.cache_dir or None,
    )

    print(format_discovery_summary_table(result))

    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "golden_layers.json", "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)

    if args.export_slice:
        from pipeline.miners.attitude.value_forest_compiler import (  # noqa: PLC0415
            ValueForestAttitudeAssembler,
            export_slot3_zero_sae_slice,
        )

        relay = result.recommended_relay_layers
        assembler = ValueForestAttitudeAssembler(
            probe_layers=(relay[0],),
            steer_layers=relay,
            attention_policy=args.attention_policy,
        )
        compiled = assembler.compile_attitude_slot(
            recipes=(),
            backend=backend,
            model=model,
            tokenizer=tokenizer,
            persona_id=str(args.persona_id or "persona"),
            attitude_pack=pack,
            book_ledger=ledger,
            blind_base_replies_path=args.blind_base_replies or None,
            lang=args.lang,
            model_repo=model_repo,
            precision=args.precision,
            min_cluster_size=2 if args.dry_run_smoke else 3,
        )
        export_dir = args.output_dir or os.path.join(".", "layer_finder_export")
        export_info = export_slot3_zero_sae_slice(
            compiled["bank"],
            export_dir,
            lead_anti_spec=compiled["lead_anti_spec"],
            precision=args.precision,
        )
        print(f"Exported zero-SAE ValueForest slice to: {export_info['bank_safetensors_path']}")

    return 0


__all__ = [
    "CandidateLayerPlan",
    "GoldenLayerDiscoveryResult",
    "LAYER_FINDER_CACHE_SCHEMA_VERSION",
    "LEGAL_ATTENTION_POLICIES",
    "LayerFinderCaptureBundle",
    "LayerProxyMetrics",
    "build_arg_parser",
    "build_dry_run_smoke_environment",
    "capture_layer_finder_bundle",
    "discover_golden_layers",
    "fit_woodbury_fisher_direction",
    "format_discovery_summary_table",
    "load_layer_finder_cache",
    "main",
    "measure_30proto_union_margin",
    "resolve_candidate_layers",
    "save_layer_finder_cache",
    "score_layers_generation_free",
    "spearman_rank_correlation",
]


if __name__ == "__main__":
    raise SystemExit(main())
