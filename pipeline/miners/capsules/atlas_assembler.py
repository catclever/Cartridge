"""
Slot 4 Concepts v2 Zero-FAQ Atlas Compiler (`pipeline/miners/capsules/atlas_assembler.py`).

Compiles one or more `ConceptCapsulePack`s (auto-merging `world_base + character_private +
community_addon` via `merge_capsule_packs`) into a framework-agnostic packed-CSR
`ConceptAtlasV2Config` (`concept_atlas_v2.safetensors` + `concept_atlas_v2_config.json`):

1. Single-pass multi-layer hidden-state extraction via `backend.extract_multilayer_activations`
   with in-memory text deduplication/caching (zero duplicate forwards; skips `[0, 1]` BOS sinks).
2. Domain-agnostic `MoodCalibrationBank` fit on universal declarative/interrogative pairs
   (zero novel entities).
3. Pack-level Woodbury Fisher world-vs-secular directions (`world_dir_{raw,dual}`, `world_bias`,
   `world_scale`, `sim_deadzone`) calibrated strictly against universal generic secular negatives
   + neutral mood pairs (zero held-out homonym traps).
4. High-scale `AutoTermIndex` (Aho-Corasick), automatic `overview -> subsumed_child_ids`
   discovery, and exact tokenizer token counting per `【title】text`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from pipeline.miners.capsules.schema import (
    AtomicCapsuleSpec,
    ConceptCapsulePack,
    estimate_capsule_tokens,
    load_capsule_pack,
    merge_capsule_packs,
)
from pipeline.runtime.gearbox import GearboxFadeSchedule

from pipeline.runtime.concept_atlas_v2 import (
    CONCEPT_ATLAS_V2_FORMAT_ID,
    DEFAULT_CONCEPT_V2_FUSION_LAYERS,
    DEFAULT_CONCEPT_V2_PROBE_LAYERS,
    LEGAL_CONCEPT_V2_ROUTER_MODES,
    LEGAL_CONCEPT_V2_SLOT_FORMATS,
    UNIVERSAL_GENERIC_SECULAR_NEGATIVES,
    UNIVERSAL_NEUTRAL_MOOD_PAIRS,
    AutoTermIndex,
    CompiledCapsuleMeta,
    ConceptAtlasV2Config,
    DynamicAbsorptionPolicy,
    MoodCalibrationBank,
    MultiSlotFocusPolicy,
    OneHopFollowPolicy,
    _unit_norm,
    detect_interrogative_mood,
    discover_overview_subsumed_children,
    export_concept_atlas_v2_manifest_section,
    fit_woodbury_fisher_direction,
    generate_mechanical_title_views,
    save_concept_atlas_v2_safetensors,
    split_capsule_sentences,
    validate_concept_atlas_v2_charter,
)

logger = logging.getLogger("cartridge.miners.capsules.atlas_assembler")


def _pool_hidden_window(
    h_seq: np.ndarray,
    *,
    skip_prefix_positions: int = 2,
    latest_turn_window_tokens: int = 96,
) -> np.ndarray:
    """Slice out `[0, skip_prefix_positions)` attention sinks + trailing window and mean-pool."""
    arr = np.asarray(h_seq, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.shape[0] == 0:
        return np.zeros((arr.shape[-1],), dtype=np.float32)
    skip_k = max(0, int(skip_prefix_positions))
    if arr.shape[0] > skip_k:
        arr = arr[skip_k:]
    win_k = max(1, int(latest_turn_window_tokens))
    if arr.shape[0] > win_k:
        arr = arr[-win_k:]
    return np.mean(arr, axis=0, dtype=np.float32)


def _extract_pooled_vectors_cached(
    backend: Any,
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    layers: Sequence[int],
    *,
    skip_prefix_positions: int = 2,
    latest_turn_window_tokens: int = 96,
    cache: Dict[str, Dict[int, np.ndarray]],
) -> None:
    """Extract and cache mean-pooled multi-layer vectors for all uncached unique texts in one pass."""
    sorted_layers = tuple(sorted({int(l) for l in layers}))
    uncached: List[str] = []
    seen_uncached: set[str] = set()
    for raw in texts:
        key = str(raw)
        if not key or key in seen_uncached:
            continue
        existing = cache.get(key)
        if existing is not None and all(l in existing for l in sorted_layers):
            continue
        seen_uncached.add(key)
        uncached.append(key)

    if not uncached:
        return

    acts_by_layer = backend.extract_multilayer_activations(
        model,
        tokenizer,
        uncached,
        target_layers=sorted_layers,
        exclude_special_tokens=True,
        pooling="none",
    )

    # Align items back to `uncached` texts (defensively skipping any empty-token strings)
    non_empty_texts: List[str] = []
    for txt in uncached:
        try:
            toks = list(tokenizer.encode(txt))
        except Exception:
            toks = [1]
        if toks:
            non_empty_texts.append(txt)

    for lyr in sorted_layers:
        items = acts_by_layer[lyr]
        for idx, txt in enumerate(non_empty_texts):
            if idx >= len(items):
                break
            item = items[idx]
            h_seq = item.hidden_states if hasattr(item, "hidden_states") else item
            pooled = _pool_hidden_window(
                np.asarray(h_seq, dtype=np.float32),
                skip_prefix_positions=skip_prefix_positions,
                latest_turn_window_tokens=latest_turn_window_tokens,
            )
            cache.setdefault(txt, {})[lyr] = pooled


def _normalize_capsule_inputs(
    capsule_pack_or_packs: Union[
        ConceptCapsulePack,
        Sequence[ConceptCapsulePack],
        Sequence[AtomicCapsuleSpec],
    ],
    *,
    world_id: Optional[str] = None,
) -> Tuple[List[AtomicCapsuleSpec], str, Dict[str, List[str]], Dict[str, Any]]:
    if isinstance(capsule_pack_or_packs, ConceptCapsulePack):
        pack = capsule_pack_or_packs
        return (
            list(pack.capsules),
            str(world_id or pack.world_id),
            dict(pack.overview_children),
            dict(pack.metadata),
        )

    seq = list(capsule_pack_or_packs)
    if not seq:
        raise ValueError("compile_concept_atlas_v2 requires at least one capsule or capsule pack.")

    if all(isinstance(x, ConceptCapsulePack) for x in seq):
        packs: List[ConceptCapsulePack] = seq  # type: ignore[assignment]
        merged = (
            packs[0]
            if len(packs) == 1
            else merge_capsule_packs(packs, world_id=world_id)
        )
        return (
            list(merged.capsules),
            str(world_id or merged.world_id),
            dict(merged.overview_children),
            dict(merged.metadata),
        )

    if all(isinstance(x, AtomicCapsuleSpec) for x in seq):
        caps: List[AtomicCapsuleSpec] = seq  # type: ignore[assignment]
        return caps, str(world_id or "world_v2"), {}, {}

    raise TypeError(
        "capsule_pack_or_packs must be a ConceptCapsulePack, Sequence[ConceptCapsulePack], "
        "or Sequence[AtomicCapsuleSpec]."
    )


def compile_concept_atlas_v2(
    backend: Any,
    model: Any,
    tokenizer: Any,
    capsule_pack_or_packs: Union[
        ConceptCapsulePack,
        Sequence[ConceptCapsulePack],
        Sequence[AtomicCapsuleSpec],
    ],
    *,
    model_repo: str = "Qwen/Qwen3-8B",
    world_id: Optional[str] = None,
    probe_layers: Sequence[int] = DEFAULT_CONCEPT_V2_PROBE_LAYERS,
    default_fusion_layers: Sequence[int] = DEFAULT_CONCEPT_V2_FUSION_LAYERS,
    default_router_mode: str = "dual_mood_centered",
    slot_format: str = "structured_slot_lines",
    absorption_policy: Optional[DynamicAbsorptionPolicy] = None,
    one_hop_policy: Optional[OneHopFollowPolicy] = None,
    focus_policy: Optional[MultiSlotFocusPolicy] = None,
    fade_schedule: Optional[GearboxFadeSchedule] = None,
    skip_prefix_positions: int = 2,
    latest_turn_window_tokens: int = 96,
    mood_pairs: Sequence[Tuple[str, str]] = UNIVERSAL_NEUTRAL_MOOD_PAIRS,
    secular_negatives: Sequence[str] = UNIVERSAL_GENERIC_SECULAR_NEGATIVES,
    output_dir: Optional[Union[str, Path]] = None,
    save_filename: str = "concept_atlas_v2.safetensors",
    precomputed_cache: Optional[Dict[str, Dict[int, np.ndarray]]] = None,
) -> ConceptAtlasV2Config:
    """
    Zero-FAQ, zero-blacklist compiler turning one or multiple `ConceptCapsulePack`s into a
    vectorized packed-CSR `ConceptAtlasV2Config` (optionally persisting to `output_dir`).
    """
    capsules, eff_world_id, explicit_overview_children, pack_metadata = _normalize_capsule_inputs(
        capsule_pack_or_packs, world_id=world_id
    )
    if not capsules:
        raise ValueError("compile_concept_atlas_v2 requires at least one AtomicCapsuleSpec.")

    validate_concept_atlas_v2_charter(capsules, apply_b_dec_to_input=False)
    if default_router_mode not in LEGAL_CONCEPT_V2_ROUTER_MODES:
        raise ValueError(
            f"Illegal default_router_mode {default_router_mode!r}; "
            f"expected one of {LEGAL_CONCEPT_V2_ROUTER_MODES}."
        )
    if slot_format not in LEGAL_CONCEPT_V2_SLOT_FORMATS:
        raise ValueError(
            f"Illegal slot_format {slot_format!r}; expected one of {LEGAL_CONCEPT_V2_SLOT_FORMATS}."
        )

    sorted_layers = tuple(sorted({int(l) for l in probe_layers}))
    if not sorted_layers:
        raise ValueError("probe_layers must be non-empty.")
    fusion_layers = tuple(int(l) for l in default_fusion_layers if int(l) in sorted_layers)
    if not fusion_layers:
        fusion_layers = sorted_layers[-min(2, len(sorted_layers)) :]

    cache: Dict[str, Dict[int, np.ndarray]] = (
        precomputed_cache if precomputed_cache is not None else {}
    )

    # 1. Pre-plan all texts to extract in a single deduplicated multi-layer forward sweep
    all_texts_to_extract: List[str] = []
    for d_txt, q_txt in mood_pairs:
        all_texts_to_extract.append(d_txt)
        all_texts_to_extract.append(q_txt)
    for neg_txt in secular_negatives:
        all_texts_to_extract.append(neg_txt)

    cap_chunks_list: List[List[str]] = []
    cap_views_list: List[List[str]] = []
    for cap in capsules:
        full_chunk = f"{cap.title}：{cap.text}"
        chunks = [full_chunk] + [
            f"{cap.title}：{s}" for s in split_capsule_sentences(cap.text)[:5]
        ]
        views = generate_mechanical_title_views(cap.title)
        cap_chunks_list.append(chunks)
        cap_views_list.append(views)
        all_texts_to_extract.extend(chunks)
        all_texts_to_extract.extend(views)

    _extract_pooled_vectors_cached(
        backend,
        model,
        tokenizer,
        all_texts_to_extract,
        sorted_layers,
        skip_prefix_positions=skip_prefix_positions,
        latest_turn_window_tokens=latest_turn_window_tokens,
        cache=cache,
    )

    # 2. Fit domain-agnostic MoodCalibrationBank (Rank-3 SVD of paired interrogative - declarative)
    decl_by_l: Dict[int, List[np.ndarray]] = {l: [] for l in sorted_layers}
    interrog_by_l: Dict[int, List[np.ndarray]] = {l: [] for l in sorted_layers}
    for d_txt, q_txt in mood_pairs:
        wd = cache.get(d_txt)
        wq = cache.get(q_txt)
        if wd is None or wq is None:
            continue
        if all(l in wd and l in wq for l in sorted_layers):
            for lyr in sorted_layers:
                decl_by_l[lyr].append(wd[lyr])
                interrog_by_l[lyr].append(wq[lyr])

    mood_bank = MoodCalibrationBank.fit_from_hidden_pairs(
        {l: np.stack(v, axis=0) for l, v in decl_by_l.items()},
        {l: np.stack(v, axis=0) for l, v in interrog_by_l.items()},
        rank=3,
    )
    d_model = int(mood_bank.mu_decl[sorted_layers[0]].shape[0])

    # 3. Build secular calibration negatives (universal secular + neutral mood pairs; zero traps)
    neg_raw_by_l: Dict[int, List[np.ndarray]] = {l: [] for l in sorted_layers}
    neg_dual_by_l: Dict[int, List[np.ndarray]] = {l: [] for l in sorted_layers}
    for neg_txt in secular_negatives:
        wn = cache.get(neg_txt)
        if wn is None:
            continue
        for lyr in sorted_layers:
            if lyr in wn:
                h_m = wn[lyr]
                neg_raw_by_l[lyr].append(_unit_norm(h_m))
                h_d = mood_bank.transform_window(
                    h_m, lyr, is_interrogative=False, mode="dual_mood_centered"
                )
                neg_dual_by_l[lyr].append(_unit_norm(h_d))

    for lyr in sorted_layers:
        for h_m in decl_by_l[lyr]:
            neg_raw_by_l[lyr].append(_unit_norm(h_m))
            h_d = mood_bank.transform_window(
                h_m, lyr, is_interrogative=False, mode="dual_mood_centered"
            )
            neg_dual_by_l[lyr].append(_unit_norm(h_d))
        for h_q in interrog_by_l[lyr]:
            neg_raw_by_l[lyr].append(_unit_norm(h_q))
            h_dq = mood_bank.transform_window(
                h_q, lyr, is_interrogative=True, mode="dual_mood_centered"
            )
            neg_dual_by_l[lyr].append(_unit_norm(h_dq))

    # 4. Pack per-capsule CSR chunk/view matrices, prototypes & exact token counts
    pos_raw_all: Dict[int, List[np.ndarray]] = {l: [] for l in sorted_layers}
    pos_dual_all: Dict[int, List[np.ndarray]] = {l: [] for l in sorted_layers}
    raw_lists: Dict[int, List[np.ndarray]] = {l: [] for l in sorted_layers}
    dual_lists: Dict[int, List[np.ndarray]] = {l: [] for l in sorted_layers}
    view_lists: Dict[int, List[np.ndarray]] = {l: [] for l in sorted_layers}
    raw_offs: List[int] = [0]
    dual_offs: List[int] = [0]
    view_offs: List[int] = [0]
    proto_rows: List[np.ndarray] = []
    entries: List[CompiledCapsuleMeta] = []

    for cap, chunks, views in zip(capsules, cap_chunks_list, cap_views_list):
        rc_by_l: Dict[int, List[np.ndarray]] = {l: [] for l in sorted_layers}
        dc_by_l: Dict[int, List[np.ndarray]] = {l: [] for l in sorted_layers}
        vc_by_l: Dict[int, List[np.ndarray]] = {l: [] for l in sorted_layers}

        for ch_txt in chunks:
            wc = cache.get(ch_txt)
            if wc is None:
                continue
            for lyr in sorted_layers:
                if lyr in wc:
                    hm = wc[lyr]
                    ur = _unit_norm(hm)
                    ud = _unit_norm(
                        mood_bank.transform_window(
                            hm, lyr, is_interrogative=False, mode="dual_mood_centered"
                        )
                    )
                    rc_by_l[lyr].append(ur)
                    dc_by_l[lyr].append(ud)
                    vc_by_l[lyr].append(ud)
                    pos_raw_all[lyr].append(ur)
                    pos_dual_all[lyr].append(ud)

        for v_txt in views:
            wv = cache.get(v_txt)
            if wv is None:
                continue
            is_q = detect_interrogative_mood(v_txt)
            for lyr in sorted_layers:
                if lyr in wv:
                    hm = wv[lyr]
                    uv = _unit_norm(
                        mood_bank.transform_window(
                            hm, lyr, is_interrogative=is_q, mode="dual_mood_centered"
                        )
                    )
                    vc_by_l[lyr].append(uv)

        # Fallback guard if all chunks failed (should never happen on non-empty text)
        for lyr in sorted_layers:
            if not rc_by_l[lyr]:
                z = np.zeros((d_model,), dtype=np.float32)
                rc_by_l[lyr].append(z)
                dc_by_l[lyr].append(z)
                vc_by_l[lyr].append(z)
                pos_raw_all[lyr].append(z)
                pos_dual_all[lyr].append(z)

        dual_mats_fusion: List[np.ndarray] = []
        for lyr in sorted_layers:
            rm = np.stack(rc_by_l[lyr], axis=0).astype(np.float32)
            dm = np.stack(dc_by_l[lyr], axis=0).astype(np.float32)
            vm = np.stack(vc_by_l[lyr], axis=0).astype(np.float32)
            raw_lists[lyr].append(rm)
            dual_lists[lyr].append(dm)
            view_lists[lyr].append(vm)
            if lyr in fusion_layers:
                dual_mats_fusion.append(dm)

        raw_offs.append(raw_offs[-1] + len(rc_by_l[sorted_layers[0]]))
        dual_offs.append(dual_offs[-1] + len(dc_by_l[sorted_layers[0]]))
        view_offs.append(view_offs[-1] + len(vc_by_l[sorted_layers[0]]))

        proto = _unit_norm(
            np.mean(np.concatenate(dual_mats_fusion, axis=0), axis=0, dtype=np.float32)
        )
        proto_rows.append(proto)

        tok_cnt = max(4, estimate_capsule_tokens(f"【{cap.title}】{cap.text}", tokenizer=tokenizer))
        entries.append(
            CompiledCapsuleMeta(
                capsule=cap,
                token_count=int(tok_cnt),
                resolved_granularity=cap.granularity,
                subsumed_child_ids=(),
            )
        )

    proto_vecs = np.stack(proto_rows, axis=0).astype(np.float32)
    raw_chunks_by_layer = {
        lyr: np.concatenate(raw_lists[lyr], axis=0).astype(np.float32) for lyr in sorted_layers
    }
    dual_chunks_by_layer = {
        lyr: np.concatenate(dual_lists[lyr], axis=0).astype(np.float32) for lyr in sorted_layers
    }
    view_chunks_by_layer = {
        lyr: np.concatenate(view_lists[lyr], axis=0).astype(np.float32) for lyr in sorted_layers
    }

    # 5. Build AutoTermIndex & auto-discover `overview -> subsumed_child_ids`
    auto_index = AutoTermIndex.build_from_capsules(capsules)
    discover_overview_subsumed_children(
        entries,
        proto_vecs,
        auto_index,
        explicit_overview_children=explicit_overview_children,
    )

    # 6. Fit pack-level Woodbury Fisher world-vs-secular directions & union-bound deadzones
    world_dir_raw: Dict[int, np.ndarray] = {}
    world_bias_raw: Dict[int, float] = {}
    world_scale_raw: Dict[int, float] = {}
    sim_deadzone_raw: Dict[int, float] = {}
    world_dir_dual: Dict[int, np.ndarray] = {}
    world_bias_dual: Dict[int, float] = {}
    world_scale_dual: Dict[int, float] = {}
    sim_deadzone_dual: Dict[int, float] = {}

    for lyr in sorted_layers:
        pr = np.stack(pos_raw_all[lyr], axis=0)
        nr = np.stack(neg_raw_by_l[lyr], axis=0)
        pd = np.stack(pos_dual_all[lyr], axis=0)
        nd = np.stack(neg_dual_by_l[lyr], axis=0)

        w_r = fit_woodbury_fisher_direction(pr, nr, ridge=1.5)
        w_d = fit_woodbury_fisher_direction(pd, nd, ridge=1.5)
        world_dir_raw[lyr] = w_r
        world_dir_dual[lyr] = w_d

        for pos_m, neg_m, w_vec, b_map, s_map, dz_map in (
            (pr, nr, w_r, world_bias_raw, world_scale_raw, sim_deadzone_raw),
            (pd, nd, w_d, world_bias_dual, world_scale_dual, sim_deadzone_dual),
        ):
            p_proj = pos_m @ w_vec
            n_proj = neg_m @ w_vec
            n_hi = float(np.max(n_proj))
            p_lo = float(np.quantile(p_proj, 0.15))
            p_med = float(np.median(p_proj))
            n_med = float(np.median(n_proj))
            bias = (
                float(n_hi + 0.24 * max(0.05, p_lo - n_hi))
                if p_lo > n_hi
                else float(n_hi + 0.03)
            )
            b_map[lyr] = float(bias)
            s_map[lyr] = float(max(0.15, p_med - n_med))
            neg_sims = np.max(neg_m @ pos_m.T, axis=1)
            dz_map[lyr] = float(
                min(0.75, max(0.18, float(np.quantile(neg_sims, 0.95)) + 0.02))
            )

    atlas = ConceptAtlasV2Config(
        world_id=eff_world_id,
        model_repo=str(model_repo or "Qwen/Qwen3-8B"),
        d_model=d_model,
        probe_layers=sorted_layers,
        default_fusion_layers=fusion_layers,
        default_router_mode=default_router_mode,
        slot_format=slot_format,
        apply_b_dec_to_input=False,
        latest_turn_window_tokens=int(latest_turn_window_tokens),
        skip_prefix_positions=int(skip_prefix_positions),
        mood_bank=mood_bank,
        world_dir_raw=world_dir_raw,
        world_bias_raw=world_bias_raw,
        world_scale_raw=world_scale_raw,
        sim_deadzone_raw=sim_deadzone_raw,
        world_dir_dual=world_dir_dual,
        world_bias_dual=world_bias_dual,
        world_scale_dual=world_scale_dual,
        sim_deadzone_dual=sim_deadzone_dual,
        entries=entries,
        proto_vecs=proto_vecs,
        raw_chunks_by_layer=raw_chunks_by_layer,
        raw_offsets=np.asarray(raw_offs, dtype=np.int32),
        dual_chunks_by_layer=dual_chunks_by_layer,
        dual_offsets=np.asarray(dual_offs, dtype=np.int32),
        view_chunks_by_layer=view_chunks_by_layer,
        view_offsets=np.asarray(view_offs, dtype=np.int32),
        auto_index=auto_index,
        absorption_policy=absorption_policy or DynamicAbsorptionPolicy(),
        one_hop_policy=one_hop_policy or OneHopFollowPolicy(),
        focus_policy=focus_policy or MultiSlotFocusPolicy(),
        fade_schedule=fade_schedule or GearboxFadeSchedule(fade_start_step=None),
        metadata=dict(pack_metadata),
    )

    if output_dir is not None:
        out_path = Path(output_dir) / str(save_filename)
        st_path, cfg_path = save_concept_atlas_v2_safetensors(out_path, atlas)
        logger.info(
            "Saved compiled ConceptAtlasV2Config (%d capsules, %d terms) to %s & %s",
            atlas.num_capsules,
            len(auto_index.term_to_capsules),
            st_path,
            cfg_path,
        )

    return atlas


def _parse_int_csv(spec: str) -> Tuple[int, ...]:
    vals = [int(x.strip()) for x in str(spec).split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Expected comma-separated integer layer list, got {spec!r}.")
    return tuple(sorted(set(vals)))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compile one or more Slot 4 Concepts v2 ConceptCapsulePacks into a "
            "packed-CSR ConceptAtlasV2Config (.safetensors + _config.json)."
        )
    )
    parser.add_argument(
        "--pack",
        action="append",
        required=True,
        help="Path to a ConceptCapsulePack directory, manifest JSON, or .jsonl (repeatable for multi-pack merge).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-8B",
        help="Target backbone model repo or local path (default: Qwen/Qwen3-8B).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=("auto", "mlx", "torch"),
        help="Compute backend (auto | mlx | torch).",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="auto",
        help="Model precision (8bit for MLX, bf16/fp16/fp32 for Torch; 4bit forbidden).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Destination directory for concept_atlas_v2.safetensors + _config.json.",
    )
    parser.add_argument(
        "--probe_layers",
        type=str,
        default=",".join(str(l) for l in DEFAULT_CONCEPT_V2_PROBE_LAYERS),
        help="Comma-separated probe layers (default: 12,15,18,20,22,24).",
    )
    parser.add_argument(
        "--fusion_layers",
        type=str,
        default=",".join(str(l) for l in DEFAULT_CONCEPT_V2_FUSION_LAYERS),
        help="Comma-separated default fusion layers (default: 18,22).",
    )
    parser.add_argument(
        "--router_mode",
        type=str,
        default="dual_mood_centered",
        choices=LEGAL_CONCEPT_V2_ROUTER_MODES,
        help="Default online router mode (default: dual_mood_centered).",
    )
    parser.add_argument(
        "--slot_format",
        type=str,
        default="structured_slot_lines",
        choices=LEGAL_CONCEPT_V2_SLOT_FORMATS,
        help="Multi-capsule splice formatting (default: structured_slot_lines).",
    )
    parser.add_argument(
        "--world_id",
        type=str,
        default=None,
        help="Optional override for compiled atlas world_id.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    from pipeline.libs.hf_resolver import validate_v2_1_precision  # noqa: PLC0415
    from pipeline.runtime.backend_abc import create_backend  # noqa: PLC0415

    validate_v2_1_precision(args.precision)
    validate_v2_1_precision(args.model)

    packs = [load_capsule_pack(p) for p in args.pack]
    probe_layers = _parse_int_csv(args.probe_layers)
    fusion_layers = _parse_int_csv(args.fusion_layers)

    backend = create_backend(args.backend, precision=args.precision)
    model, tokenizer = backend.load_model_and_tokenizer(args.model, v2_1=True)

    atlas = compile_concept_atlas_v2(
        backend,
        model,
        tokenizer,
        packs,
        model_repo=args.model,
        world_id=args.world_id,
        probe_layers=probe_layers,
        default_fusion_layers=fusion_layers,
        default_router_mode=args.router_mode,
        slot_format=args.slot_format,
        output_dir=args.output_dir,
    )

    manifest_sec = export_concept_atlas_v2_manifest_section(
        atlas, rel_weights_path="concepts/concept_atlas_v2.safetensors"
    )
    os.makedirs(args.output_dir, exist_ok=True)
    with open(
        os.path.join(args.output_dir, "concept_atlas_manifest_section.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump({"concepts": manifest_sec}, f, ensure_ascii=False, indent=2)

    print(
        f"[ConceptAtlasV2] Compiled {atlas.num_capsules} capsules "
        f"(world_id={atlas.world_id}, layers={list(atlas.probe_layers)}, "
        f"router_mode={atlas.default_router_mode}) -> {args.output_dir}"
    )
    return 0


__all__ = [
    "CONCEPT_ATLAS_V2_FORMAT_ID",
    "build_arg_parser",
    "compile_concept_atlas_v2",
    "main",
]
