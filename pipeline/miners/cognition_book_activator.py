"""
Zero-Summary Whole-Book `BookActivator` Slot 2 Compiler & Miner
(`pipeline/miners/cognition_book_activator.py`).

Pure `float64` compiler (zero SciPy, zero LLM API calls, zero `sae-lens` lock-in) turning
an unlabeled raw book string (`book_text`, ZH/EN) directly into a Cartridge v2.7
`BookActivatorSlot2Bank` on deep commitment layers `L18/20/22`:
  1. **Zero-Summary Chapter Parsing** (`extract_unlabeled_book_passages`):
     parses ZH (`第X章`) and EN (`Chapter X`) headers and paragraph boundaries cleanly.
  2. **Chapter-Sliding Masked Target-Span Context Pooling**
     (`capture_book_passages_with_chapter_context`):
     forwards each chapter in sliding windows (`window_tokens=1024, min_left_tokens=256`),
     applies Attention Sink exclusion (`pos >= skip_prefix_positions`) +
     `outlier_multiplier=5.0` spike filter, and pools **strictly** each passage's own
     `[local_start, local_end)` tokens (causal `uniform_mean`).
  3. **Shell Stripping (`V_lit`) & Contrastive Covariance Subspace (`CCS`)**:
     `tier_a_modern_lit` is strictly restricted to `fit_shell_basis_v_lit` and `Sigma_bg`
     and **NEVER** enters `mu_chat_obj`, `mu_raw_obj`, `tau_chat`, or `tau_raw`.
  4. **Fit-Time L2-Normalized Sparse Bipolar Dictionary Learning** (`fit_bipolar_1d_activator`):
     deterministic unit-L2-normalized dictionary learning preventing ultra-short outlier
     exclamations from hijacking atoms, while preserving unnormalized `raw_energy` inference.
  5. **Rule 3 Auto-Pruning & Cognitive-vs-Plot Facet Routing** (`prune_and_route_book_facets`):
     drops `dead`, `single-chapter local`, and `duplicate` units, scores survivors via
     `cog_score = chapter_entropy_norm * pn_invariance_cos` using zero-leakage proper-noun
     substitution pairs, routes **only** cognitive facets (`selected_unit_ids`) into Slot 2
     `L18/20/22`, and cleanly separates plot/local facets into
     `pruning_audit["plot_or_local_facets"]`.
  6. **Dual-Center Calibration (`#055`)**:
     `mu_chat_obj_l` / `tau_chat_l` on Token-0-stripped user-span `[u0:u1)` chat sequences
     (`d_off_objective + d_off_scene_shell_chat`), `mu_raw_obj_l = 0` / `tau_raw_l` on raw
     `d_off_objective + tier_a_wiki`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from pipeline.libs.hf_resolver import validate_v2_1_precision
from pipeline.miners.cognition_multitopic import (
    STORY_WRAPPED_TECH_PROMPTS,
    _FALLBACK_SCENE_SHELL_OBJECTIVE_CHAT_EN,
    _FALLBACK_SCENE_SHELL_OBJECTIVE_CHAT_ZH,
    extract_chat_user_span_sequences,
    extract_multilayer_sequences,
    load_slot2_off_domain_pools,
)
from pipeline.runtime.backend_abc import get_transformer_layers
from pipeline.runtime.book_activator import (
    DEFAULT_BOOK_ACTIVATOR_ALPHAS,
    DEFAULT_BOOK_ACTIVATOR_LAYERS,
    DEFAULT_BOOK_ACTIVATOR_MAX_DELTA_RATIO,
    DEFAULT_OUTLIER_MULTIPLIER,
    FORBIDDEN_DEADZONE_TAGS,
    LEGAL_BOOK_ACTIVATOR_FILTER_MODES,
    LEGAL_BOOK_ACTIVATOR_SCORE_MODES,
    BookActivatorLayerParam,
    BookActivatorSlot2Bank,
    compute_dual_center_gate_score_np,
    orthonormalize_columns,
    project_out_orthonormal,
    unit_vector_f64,
)
from pipeline.runtime.chat_window import get_special_token_ids


# ---------------------------------------------------------------------------
# Dataclasses & Zero-Summary Unlabeled Book Passage Parsing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BookPassage:
    """Unlabeled verbatim passage extracted from a raw whole-book text."""

    passage_id: str
    text: str
    chapter_id: int
    span_index_in_chapter: int = 0
    chapter_name: str = ""


_CHAPTER_HEADING_RE = re.compile(
    r"^(?:#{1,4}\s+|(?:第[一二三四五六七八九十百千0-9]+[章回节部卷]|Chapter\s+[0-9IVXLC]+)(?:\s+[^\s].*)?$)",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?;；…])(?:[”’」』》\)\"']+)?")


def _is_chapter_heading_line(stripped: str) -> bool:
    """Match genuine standalone ZH/EN chapter headers without false-matching narrative prose."""
    if not stripped:
        return False
    if re.match(r"^#{1,4}\s+", stripped):
        return len(stripped) <= 80
    if len(stripped) > 40:
        return False
    if any(ch in stripped for ch in ("。", "！", "？", "，", "：", ":", "“", "”", ";", "；")):
        return False
    return bool(_CHAPTER_HEADING_RE.match(stripped))


def _join_wrapped_lines(lines: Sequence[str]) -> str:
    out = ""
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if not out:
            out = s
        elif ord(out[-1]) < 128 and ord(s[0]) < 128:
            out = out + " " + s
        else:
            out = out + s
    return out


def _split_paragraph_at_sentences(para: str, *, max_chars: int) -> List[str]:
    text = para.strip()
    cap = max(int(max_chars), 16)
    if len(text) <= cap:
        return [text] if text else []

    raw_sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if not raw_sents:
        raw_sents = [text]

    atomic: List[str] = []
    for sent in raw_sents:
        if len(sent) <= cap:
            atomic.append(sent)
            continue
        cur_s = sent
        while len(cur_s) > cap:
            cut = -1
            lo = max(1, cap // 3)
            for punct in ("。", "！", "？", "；", "，", "、", ",", ";", " "):
                pos = cur_s.rfind(punct, lo, cap)
                if pos > cut:
                    cut = pos
            if cut >= lo:
                part = cur_s[: cut + 1].strip()
                cur_s = cur_s[cut + 1 :].strip()
            else:
                part = cur_s[:cap].strip()
                cur_s = cur_s[cap:].strip()
            if part:
                atomic.append(part)
        if cur_s:
            atomic.append(cur_s)

    chunks: List[str] = []
    buf = ""
    for piece in atomic:
        if not buf:
            buf = piece
        elif len(buf) + len(piece) <= cap:
            sep = " " if (ord(buf[-1]) < 128 and ord(piece[0]) < 128) else ""
            buf = buf + sep + piece
        else:
            chunks.append(buf)
            buf = piece
    if buf:
        chunks.append(buf)
    return chunks


def _merge_chapter_spans(
    paragraphs: Sequence[str],
    *,
    min_chars: int,
    max_chars: int,
) -> List[str]:
    t_min = max(1, int(min_chars))
    t_max = max(t_min, int(max_chars))

    segments: List[str] = []
    for para in paragraphs:
        segments.extend(_split_paragraph_at_sentences(para, max_chars=t_max))
    segments = [s for s in segments if s.strip()]
    if not segments:
        return []

    spans: List[str] = []
    cur = ""
    for seg in segments:
        if not cur:
            cur = seg
            continue
        if len(cur) < t_min:
            if len(cur) + 1 + len(seg) <= t_max:
                cur = cur + "\n" + seg
            elif len(cur) < max(t_min // 2, 10) and spans and len(spans[-1]) + 1 + len(cur) <= int(t_max * 1.2):
                spans[-1] = spans[-1] + "\n" + cur
                cur = seg
            else:
                spans.append(cur)
                cur = seg
        else:
            spans.append(cur)
            cur = seg
    if cur:
        if len(cur) < t_min and spans and len(spans[-1]) + 1 + len(cur) <= t_max:
            spans[-1] = spans[-1] + "\n" + cur
        else:
            spans.append(cur)

    hard_min = max(4, min(t_min // 2, 12))
    kept = [s for s in spans if len(s.strip()) >= t_min]
    if kept:
        return kept
    return [s for s in spans if len(s.strip()) >= hard_min]


def extract_unlabeled_book_passages(
    book_text: str,
    *,
    min_chars: int = 24,
    max_chars: int = 260,
    num_pseudo_chapters: int = 4,
    book_stem: str = "book",
) -> List[BookPassage]:
    """
    Parse raw whole-book text (ZH `第X章` / EN `Chapter X` / Markdown `#` headings)
    into unlabeled `BookPassage` entries with exact `chapter_id` and `span_index_in_chapter`.
    Never merges paragraphs across chapter boundaries.
    """
    raw_text = str(book_text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not raw_text.strip():
        return []

    chapters: List[Tuple[str, List[str]]] = []
    cur_ch_name = "ch_0"
    cur_paras: List[str] = []
    buf: List[str] = []
    saw_heading = False
    last_header_norm = ""

    def _flush_para() -> None:
        nonlocal buf
        if buf:
            joined = _join_wrapped_lines(buf)
            if joined:
                cur_paras.append(joined)
            buf = []

    for line in raw_text.split("\n"):
        stripped = line.strip()
        if not stripped:
            _flush_para()
            continue
        if _is_chapter_heading_line(stripped):
            _flush_para()
            norm_hdr = re.sub(r"^#{1,4}\s*", "", stripped).strip()
            if saw_heading and norm_hdr == last_header_norm and not cur_paras:
                continue
            if cur_paras:
                chapters.append((cur_ch_name, cur_paras))
                cur_paras = []
            cur_ch_name = norm_hdr
            last_header_norm = norm_hdr
            saw_heading = True
            continue
        buf.append(stripped)
    _flush_para()
    if cur_paras:
        chapters.append((cur_ch_name, cur_paras))

    passages: List[BookPassage] = []
    if saw_heading and len(chapters) > 1:
        for ch_idx, (ch_name, paras) in enumerate(chapters):
            spans = _merge_chapter_spans(paras, min_chars=min_chars, max_chars=max_chars)
            for span_i, span_text in enumerate(spans):
                passages.append(
                    BookPassage(
                        passage_id=f"{book_stem}_c{ch_idx:02d}_s{span_i:03d}",
                        text=span_text,
                        chapter_id=ch_idx,
                        span_index_in_chapter=span_i,
                        chapter_name=ch_name,
                    )
                )
        return passages

    all_paras = [para for _, plist in chapters for para in plist]
    all_spans = _merge_chapter_spans(all_paras, min_chars=min_chars, max_chars=max_chars)
    n_spans = len(all_spans)
    n_buckets = max(1, min(int(num_pseudo_chapters), max(1, n_spans)))
    ch_span_cnt: Counter[int] = Counter()
    for idx, span_text in enumerate(all_spans):
        eff_ch = int(idx * n_buckets // max(n_spans, 1))
        span_i = int(ch_span_cnt[eff_ch])
        ch_span_cnt[eff_ch] += 1
        passages.append(
            BookPassage(
                passage_id=f"{book_stem}_{idx:04d}",
                text=span_text,
                chapter_id=eff_ch,
                span_index_in_chapter=span_i,
                chapter_name=f"ch_{eff_ch}",
            )
        )
    return passages


# ---------------------------------------------------------------------------
# Chapter-Sliding Masked Target-Span Context Pooling
# ---------------------------------------------------------------------------


def _normalize_ids_list(raw: Any) -> List[int]:
    if isinstance(raw, np.ndarray):
        return [int(x) for x in raw.reshape(-1).tolist()]
    if isinstance(raw, (list, tuple)):
        if raw and isinstance(raw[0], (list, tuple, np.ndarray)):
            return [int(x) for x in list(raw[0])]
        return [int(x) for x in raw]
    return [int(x) for x in list(raw)]


def _encode_no_special_ids(tokenizer: Any, text: str) -> List[int]:
    if tokenizer is None:
        return [ord(ch) % 256 + 10 for ch in str(text)] or [11, 12]
    if hasattr(tokenizer, "encode") and callable(tokenizer.encode):
        try:
            ids = _normalize_ids_list(tokenizer.encode(str(text), add_special_tokens=False))
        except TypeError:
            ids = _normalize_ids_list(tokenizer.encode(str(text)))
    elif callable(tokenizer):
        try:
            ids = _normalize_ids_list(tokenizer(str(text), add_special_tokens=False)["input_ids"])
        except TypeError:
            ids = _normalize_ids_list(tokenizer(str(text))["input_ids"])
    else:
        ids = [ord(ch) % 256 + 10 for ch in str(text)]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int) and len(ids) > 1 and ids[-1] == eos_id:
        ids = ids[:-1]
    return ids


def _compute_window_sink_mask(
    seq_len: int,
    token_ids: Optional[Sequence[int]],
    hs: Mapping[int, np.ndarray],
    layers: Sequence[int],
    *,
    special_token_ids: Set[int],
    outlier_multiplier: float = DEFAULT_OUTLIER_MULTIPLIER,
    skip_prefix_positions: int = 1,
) -> np.ndarray:
    """Window-level Attention Sink (`pos >= skip_prefix_positions`) + `outlier_multiplier` spike filter."""
    pos_ok = np.arange(seq_len, dtype=np.int64) >= max(0, int(skip_prefix_positions))
    if token_ids is not None and len(token_ids) == seq_len and special_token_ids:
        tids = np.asarray(token_ids, dtype=np.int64)
        not_special = ~np.isin(tids, list(special_token_ids))
    else:
        not_special = np.ones((seq_len,), dtype=bool)
    base_valid = pos_ok & not_special
    if not np.any(base_valid):
        base_valid = not_special.copy()
    if not np.any(base_valid):
        return np.ones((seq_len,), dtype=bool)

    joint = base_valid.copy()
    mult = float(outlier_multiplier)
    if mult > 0.0:
        for l_i in layers:
            h = np.asarray(hs[l_i], dtype=np.float32)
            norms = np.linalg.norm(h, axis=-1)
            med = float(np.median(norms[base_valid]))
            if med > 1e-12:
                joint &= norms <= (mult * med)
    return joint


def _capture_window_hidden_multilayer(
    backend: Any,
    model: Any,
    tokenizer: Any,
    win_ids: Sequence[int],
    win_text: str,
    layers: Sequence[int],
) -> Dict[int, np.ndarray]:
    """Capture `[T_win, D]` float32 hidden states across `layers` in a single forward pass."""
    layer_list = sorted({int(l) for l in layers})

    # 1. Explicit ID-based multi-layer capture hook on backend (ideal for synthetic/custom engines)
    for attr in ("extract_multilayer_from_ids", "capture_multilayer_hidden"):
        fn = getattr(backend, attr, None)
        if callable(fn):
            raw = fn(model, list(win_ids), layer_list)
            out: Dict[int, np.ndarray] = {}
            for l_i in layer_list:
                arr = np.asarray(raw[l_i], dtype=np.float32)
                out[l_i] = arr[0] if arr.ndim == 3 else arr
            return out

    # 2. Direct single-pass multi-layer hook on real PyTorch nn.Module
    is_torch_model = False
    try:
        import torch

        if isinstance(model, torch.nn.Module):
            is_torch_model = True
    except Exception:
        pass

    if is_torch_model:
        import torch

        tf_layers = get_transformer_layers(model)
        captured: Dict[int, Optional[np.ndarray]] = {l: None for l in layer_list}
        handles = []

        def _make_hook(target_l: int):
            def _hook(_mod, _inp, output):
                h = output[0] if isinstance(output, (tuple, list)) else output
                captured[target_l] = h.detach().to(device="cpu", dtype=torch.float32).numpy()
            return _hook

        for l_i in layer_list:
            handles.append(tf_layers[l_i].register_forward_hook(_make_hook(l_i)))

        try:
            dev = next(model.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")

        try:
            with torch.no_grad():
                inp_t = torch.tensor([list(win_ids)], dtype=torch.long, device=dev)
                model(inp_t)
        finally:
            for h in handles:
                h.remove()

        out_t: Dict[int, np.ndarray] = {}
        for l_i in layer_list:
            arr = captured[l_i]
            assert arr is not None
            out_t[l_i] = np.ascontiguousarray(arr[0] if arr.ndim == 3 else arr, dtype=np.float32)
        return out_t

    # 3. Fallback via shared `extract_multilayer_sequences` (works with MLX & text-only mock backends)
    seqs = extract_multilayer_sequences(
        backend,
        model,
        tokenizer,
        [win_text],
        layer_list,
        exclude_special_tokens=False,
    )
    out_fb: Dict[int, np.ndarray] = {}
    for l_i in layer_list:
        arr = np.asarray(seqs[l_i][0], dtype=np.float32)
        out_fb[l_i] = arr[0] if arr.ndim == 3 else arr
    return out_fb


def capture_book_passages_with_chapter_context(
    backend: Any,
    model: Any,
    tokenizer: Any,
    passages: Sequence[BookPassage],
    layers: Sequence[int],
    *,
    window_tokens: int = 1024,
    min_left_tokens: int = 256,
    outlier_multiplier: float = DEFAULT_OUTLIER_MULTIPLIER,
    skip_prefix_positions: int = 1,
    return_metadata: bool = False,
) -> Union[Dict[int, np.ndarray], Tuple[Dict[int, np.ndarray], Dict[str, Any]]]:
    """
    Chapter-sliding forward pass pooling **strictly** each target passage's `[local_start, local_end)`
    token span (causal `uniform_mean`, Attention Sink exclusion, `outlier_multiplier=5.0` spike filter).

    Returns `{layer: np.ndarray [N_passages, D] float32}` (or `(means_by_layer, meta)` when
    `return_metadata=True`).
    """
    layer_list = sorted({int(l) for l in layers})
    if not layer_list:
        raise ValueError("layers must be non-empty.")
    n_passages = len(passages)
    if n_passages == 0:
        empty = {l: np.zeros((0, 0), dtype=np.float32) for l in layer_list}
        if return_metadata:
            return empty, {"n_forward_windows": 0, "mean_left_ctx_tokens": 0.0, "ntoks": []}
        return empty

    special_ids = get_special_token_ids(tokenizer) if tokenizer is not None else set()
    raw_tok = getattr(tokenizer, "_tokenizer", tokenizer) if tokenizer is not None else None
    bos_cand = getattr(raw_tok, "bos_token_id", None) if raw_tok is not None else None
    bos_id: Optional[int] = int(bos_cand) if isinstance(bos_cand, int) and bos_cand >= 0 else None
    offset = 1 if bos_id is not None else 0

    raw_sep = [t for t in _encode_no_special_ids(tokenizer, "\n") if t not in special_ids]
    sep_ids: List[int] = raw_sep[:2] if raw_sep else []

    by_ch: Dict[int, List[Tuple[int, BookPassage]]] = {}
    for orig_idx, p in enumerate(passages):
        by_ch.setdefault(int(p.chapter_id), []).append((orig_idx, p))
    for ch_id in by_ch:
        by_ch[ch_id].sort(key=lambda pair: (int(pair[1].span_index_in_chapter), pair[0]))

    w_cap = max(int(window_tokens) - offset, 16)
    eff_left = max(0, min(int(min_left_tokens), w_cap // 2))

    d_model = 0
    means_arr: Dict[int, Optional[np.ndarray]] = {l: None for l in layer_list}
    ntoks = np.zeros((n_passages,), dtype=np.int64)
    left_ctx_toks = np.zeros((n_passages,), dtype=np.int64)
    n_forward_windows = 0

    for ch_id in sorted(by_ch.keys()):
        ch_items = by_ch[ch_id]
        ch_tokens: List[int] = []
        span_ranges: List[Tuple[int, int, int, str]] = []  # (orig_idx, tok_start, tok_end, text)

        for local_i, (orig_idx, p) in enumerate(ch_items):
            if local_i > 0 and sep_ids:
                ch_tokens.extend(sep_ids)
            s_ids = [t for t in _encode_no_special_ids(tokenizer, p.text) if t not in special_ids]
            if not s_ids:
                s_ids = [11, 12]
            t_start = len(ch_tokens)
            ch_tokens.extend(s_ids)
            t_end = len(ch_tokens)
            span_ranges.append((orig_idx, t_start, t_end, p.text))

        ch_len = len(ch_tokens)
        next_i = 0
        n_ch_spans = len(span_ranges)

        while next_i < n_ch_spans:
            _, s_start, s_end, _ = span_ranges[next_i]
            w_start = 0 if s_start == 0 else max(0, s_start - eff_left)
            w_end = min(ch_len, w_start + w_cap)
            if s_end > w_end and (s_end - s_start) <= w_cap:
                w_start = max(0, s_end - w_cap)
                w_end = min(ch_len, w_start + w_cap)

            # Determine context + assigned spans
            assigned: List[Tuple[int, int, int]] = []
            win_texts: List[str] = []
            # Include any earlier spans overlapping [w_start, s_start) for text fallback parity
            ctx_first_i = next_i
            while ctx_first_i > 0 and span_ranges[ctx_first_i - 1][2] > w_start:
                ctx_first_i -= 1
            for ci in range(ctx_first_i, next_i):
                win_texts.append(span_ranges[ci][3])

            k_i = next_i
            while k_i < n_ch_spans:
                o_idx, ks, ke, txt_k = span_ranges[k_i]
                if ke <= w_end:
                    assigned.append((o_idx, ks, ke))
                    win_texts.append(txt_k)
                    k_i += 1
                elif not assigned:
                    assigned.append((o_idx, ks, w_end))
                    win_texts.append(txt_k)
                    k_i += 1
                    break
                else:
                    break

            win_ids = ([bos_id] if bos_id is not None else []) + ch_tokens[w_start:w_end]
            win_text = "\n".join(win_texts)
            hs = _capture_window_hidden_multilayer(
                backend, model, tokenizer, win_ids, win_text, layer_list
            )
            n_forward_windows += 1

            seq_len = int(hs[layer_list[0]].shape[0])
            if d_model == 0:
                d_model = int(hs[layer_list[0]].shape[-1])
                for l_i in layer_list:
                    means_arr[l_i] = np.zeros((n_passages, d_model), dtype=np.float32)

            exact_align = seq_len == len(win_ids)
            no_bos_align = (offset == 1) and (seq_len == len(win_ids) - 1)
            eff_offset = offset if exact_align else (0 if no_bos_align else 0)
            eff_tok_ids: Optional[Sequence[int]] = (
                win_ids if exact_align else (win_ids[1:] if no_bos_align else None)
            )
            eff_skip = max(int(skip_prefix_positions), 1 if (exact_align and bos_id is not None) else 0)

            win_joint = _compute_window_sink_mask(
                seq_len,
                eff_tok_ids,
                hs,
                layer_list,
                special_token_ids=special_ids,
                outlier_multiplier=outlier_multiplier,
                skip_prefix_positions=eff_skip,
            )
            if eff_tok_ids is not None and special_ids:
                non_sp = np.asarray([int(tid) not in special_ids for tid in eff_tok_ids], dtype=bool)
            else:
                non_sp = np.ones((seq_len,), dtype=bool)

            win_tok_span = max(1, w_end - w_start)
            for o_idx, ks, ke in assigned:
                if exact_align or no_bos_align:
                    l_start = max(0, min(seq_len, eff_offset + (ks - w_start)))
                    l_end = max(l_start, min(seq_len, eff_offset + (ke - w_start)))
                else:
                    # Graceful proportional fallback for fixed-length synthetic mock backends
                    l_start = max(0, min(seq_len - 1, int(round((ks - w_start) / win_tok_span * seq_len))))
                    l_end = max(l_start + 1, min(seq_len, int(round((ke - w_start) / win_tok_span * seq_len))))

                span_mask = np.zeros((seq_len,), dtype=bool)
                span_mask[l_start:l_end] = True
                valid = span_mask & win_joint
                if not np.any(valid):
                    valid = span_mask & non_sp
                if not np.any(valid):
                    valid = span_mask if np.any(span_mask) else np.ones((seq_len,), dtype=bool)

                ntoks[o_idx] = int(np.sum(valid))
                left_ctx_toks[o_idx] = int(max(0, ks - w_start))
                for l_i in layer_list:
                    assert means_arr[l_i] is not None
                    means_arr[l_i][o_idx] = np.mean(hs[l_i][valid], axis=0).astype(np.float32)

            next_i = k_i

    out_dict: Dict[int, np.ndarray] = {
        l_i: (means_arr[l_i] if means_arr[l_i] is not None else np.zeros((n_passages, max(d_model, 1)), dtype=np.float32))
        for l_i in layer_list
    }
    if return_metadata:
        meta = {
            "n_forward_windows": int(n_forward_windows),
            "n_chapters": int(len(by_ch)),
            "mean_left_ctx_tokens": round(float(np.mean(left_ctx_toks)), 2) if n_passages > 0 else 0.0,
            "ntoks": [int(x) for x in ntoks.tolist()],
            "left_ctx_tokens": [int(x) for x in left_ctx_toks.tolist()],
        }
        return out_dict, meta
    return out_dict


# ---------------------------------------------------------------------------
# Shell Basis V_lit, Shrinkage CCS & Fit-Time L2-Normalized Sparse Activator
# ---------------------------------------------------------------------------


def _compute_shrinkage_covariance(
    X: np.ndarray,
    *,
    method: str = "ledoit_wolf",
    shrinkage_alpha: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """Closed-form Ledoit-Wolf (2004) or fixed shrinkage covariance in pure `float64`."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix [N, p], got {arr.shape}.")
    n, p = int(arr.shape[0]), int(arr.shape[1])
    if p == 0:
        return np.zeros((0, 0), dtype=np.float64), 1.0
    if n < 2:
        return np.eye(p, dtype=np.float64), 1.0

    xc = arr - np.mean(arr, axis=0, keepdims=True)
    S = (xc.T @ xc) / float(n)
    S = 0.5 * (S + S.T)
    mu = float(np.trace(S)) / float(p)
    F = mu * np.eye(p, dtype=np.float64)

    if shrinkage_alpha is not None or method == "fixed":
        alpha = float(np.clip(0.15 if shrinkage_alpha is None else shrinkage_alpha, 0.0, 1.0))
        Sigma = (1.0 - alpha) * S + alpha * F
        return 0.5 * (Sigma + Sigma.T), alpha

    s_frob2 = float(np.sum(S * S))
    delta2 = max(s_frob2 - float(p) * (mu * mu), 0.0)
    if delta2 <= 1e-18:
        return F, 1.0

    row_norm2 = np.sum(xc * xc, axis=1)
    sum_norm4 = float(np.sum(row_norm2 * row_norm2))
    beta2_bar = (sum_norm4 - float(n) * s_frob2) / float(n * n)
    beta2 = min(max(beta2_bar, 0.0), delta2)
    alpha = float(np.clip(beta2 / delta2, 0.0, 1.0))
    Sigma = (1.0 - alpha) * S + alpha * F
    return 0.5 * (Sigma + Sigma.T), alpha


def fit_shell_basis_v_lit(
    modern_lit_bg: np.ndarray,
    objective_bg: np.ndarray,
    scene_shell: Optional[Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]] = None,
    rank: int = 2,
) -> np.ndarray:
    """
    Estimate orthonormal literary/scene-shell basis `V_lit [D, r_eff]` in `float64`.

    - Rank 1: `unit_vector_f64(mean(modern_lit_bg) - mean(objective_bg))`.
    - Rank 2..rank: mean contrast of `scene_shell` (if `(long, short)` tuple or 2D delta matrix)
      and/or top residual SVD right singular vectors of centered `modern_lit_bg`.

    NOTE: `modern_lit_bg` is ONLY used here (and in CCS `Sigma_bg`) and MUST NEVER enter
    deadzone calibration (`tau_chat`, `tau_raw`, `mu_chat_obj`, `mu_raw_obj`).
    """
    ml = np.asarray(modern_lit_bg, dtype=np.float64)
    ob = np.asarray(objective_bg, dtype=np.float64)
    if ml.ndim == 1:
        ml = ml[None, :]
    if ob.ndim == 1:
        ob = ob[None, :]
    d_model = int(ml.shape[-1] if ml.size else ob.shape[-1])
    if int(rank) <= 0 or d_model == 0:
        return np.zeros((d_model, 0), dtype=np.float64)

    cols: List[np.ndarray] = []
    if ml.shape[0] > 0 and ob.shape[0] > 0:
        diff_lit = np.mean(ml, axis=0) - np.mean(ob, axis=0)
        if float(np.linalg.norm(diff_lit)) > 1e-10:
            cols.append(unit_vector_f64(diff_lit))

    if len(cols) < int(rank) and scene_shell is not None:
        diff_scene: Optional[np.ndarray] = None
        if isinstance(scene_shell, (tuple, list)) and len(scene_shell) == 2:
            sl = np.asarray(scene_shell[0], dtype=np.float64)
            ss = np.asarray(scene_shell[1], dtype=np.float64)
            if sl.size > 0 and ss.size > 0:
                if sl.ndim == 1:
                    sl = sl[None, :]
                if ss.ndim == 1:
                    ss = ss[None, :]
                n_pair = min(sl.shape[0], ss.shape[0])
                diff_scene = np.mean(sl[:n_pair] - ss[:n_pair], axis=0)
        else:
            sh = np.asarray(scene_shell, dtype=np.float64)
            if sh.size > 0:
                diff_scene = sh.reshape(-1) if sh.ndim == 1 else np.mean(sh, axis=0)
        if diff_scene is not None and float(np.linalg.norm(diff_scene)) > 1e-10:
            cols.append(unit_vector_f64(diff_scene))

    if len(cols) < int(rank) and ml.shape[0] >= 2:
        ml_c = ml - np.mean(ml, axis=0, keepdims=True)
        if cols:
            q_prev = orthonormalize_columns(np.stack(cols, axis=1))
            ml_c = project_out_orthonormal(ml_c, q_prev)
        _, svals, vt = np.linalg.svd(ml_c, full_matrices=False)
        for i in range(min(int(rank) - len(cols), int(vt.shape[0]))):
            if float(svals[i]) > 1e-8:
                cols.append(vt[i])

    if not cols:
        return np.zeros((d_model, 0), dtype=np.float64)
    return orthonormalize_columns(np.stack(cols[: int(rank)], axis=1))


@dataclass
class CCSSubspaceModel:
    """Closed-form Contrastive Covariance Subspace (`CCS`) model in ambient `R^D`."""

    d_model: int
    d_c: int
    pca_dim: int
    contrastive_lambda: float
    mu_bg: np.ndarray        # [D] float64
    V_lit: np.ndarray        # [D, r_lit] float64
    W_ccs: np.ndarray        # [D, d_c] float64, orthonormal & orthogonal to V_lit
    eigenvalues: np.ndarray  # [d_c] float64
    diagnostics: Dict[str, Any]

    def project(self, X: np.ndarray) -> np.ndarray:
        xc = project_out_orthonormal(np.asarray(X, dtype=np.float64) - self.mu_bg, self.V_lit)
        return np.ascontiguousarray(xc @ self.W_ccs, dtype=np.float64)


def fit_ccs_subspace(
    H_book: np.ndarray,
    H_lit: np.ndarray,
    H_obj: np.ndarray,
    *,
    V_lit: Optional[np.ndarray],
    d_c: int = 48,
    pca_dim: int = 96,
    contrastive_lambda: float = 0.5,
    lit_bg_weight: float = 0.75,
) -> CCSSubspaceModel:
    """
    Fit shrinkage-regularized Contrastive Covariance Subspace `W_ccs [D, d_c]` strictly
    orthogonal to `V_lit` via `(Sigma_book - contrastive_lambda * Sigma_bg) Q = Q Lambda`.
    """
    hb = np.asarray(H_book, dtype=np.float64)
    hl = np.asarray(H_lit, dtype=np.float64)
    ho = np.asarray(H_obj, dtype=np.float64)
    if hb.ndim != 2 or hb.shape[0] < 2:
        raise ValueError(f"H_book must be 2D with N >= 2, got {hb.shape}.")
    d_model = int(hb.shape[1])

    bg_parts = [a for a in (hl, ho) if a.ndim == 2 and a.shape[0] > 0]
    if not bg_parts:
        raise ValueError("At least one background matrix (H_lit or H_obj) must be non-empty.")
    mu_bg = np.mean(np.concatenate(bg_parts, axis=0), axis=0)

    V_shell = (
        np.zeros((d_model, 0), dtype=np.float64)
        if V_lit is None or np.asarray(V_lit).size == 0
        else orthonormalize_columns(V_lit)
    )

    Xb = project_out_orthonormal(hb - mu_bg[None, :], V_shell)
    Xl = project_out_orthonormal(hl - mu_bg[None, :], V_shell) if hl.shape[0] > 0 else np.zeros((0, d_model))
    Xo = project_out_orthonormal(ho - mu_bg[None, :], V_shell) if ho.shape[0] > 0 else np.zeros((0, d_model))

    X_pool = np.concatenate([a for a in (Xb, Xl, Xo) if a.shape[0] > 0], axis=0)
    X_pool_c = X_pool - np.mean(X_pool, axis=0, keepdims=True)
    max_rank = max(1, min(int(pca_dim), int(X_pool_c.shape[0]) - 1, d_model))
    _, s_pool, vt_pool = np.linalg.svd(X_pool_c, full_matrices=False)
    valid_pca = s_pool[:max_rank] > 1e-10
    if not np.any(valid_pca):
        U_pca = orthonormalize_columns(
            project_out_orthonormal(np.eye(d_model, min(d_model, max(1, int(d_c))), dtype=np.float64).T, V_shell).T
        )
    else:
        U_pca = vt_pool[:max_rank][valid_pca].T
    p_eff = int(U_pca.shape[1])

    Zb = Xb @ U_pca
    Zl = Xl @ U_pca if Xl.shape[0] > 0 else np.zeros((0, p_eff))
    Zo = Xo @ U_pca if Xo.shape[0] > 0 else np.zeros((0, p_eff))

    Sigma_book, alpha_book = _compute_shrinkage_covariance(Zb)
    if Zl.shape[0] >= 2 and Zo.shape[0] >= 2:
        Sigma_lit, alpha_lit = _compute_shrinkage_covariance(Zl)
        Sigma_obj, alpha_obj = _compute_shrinkage_covariance(Zo)
        w_l = float(np.clip(lit_bg_weight, 0.0, 1.0))
        Sigma_bg = w_l * Sigma_lit + (1.0 - w_l) * Sigma_obj
        alpha_bg = w_l * alpha_lit + (1.0 - w_l) * alpha_obj
    else:
        Z_bg = Zl if Zl.shape[0] >= 2 else Zo
        Sigma_bg, alpha_bg = _compute_shrinkage_covariance(Z_bg)

    M = Sigma_book - float(contrastive_lambda) * Sigma_bg
    M = 0.5 * (M + M.T)
    eigvals, eigvecs = np.linalg.eigh(M)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    d_c_eff = min(int(d_c), p_eff)
    W_raw = U_pca @ eigvecs[:, :d_c_eff]
    W_ccs = orthonormalize_columns(project_out_orthonormal(W_raw.T, V_shell).T)
    d_c_final = int(W_ccs.shape[1])
    top_eigs = eigvals[:d_c_final]

    book_fg_var = float(np.mean(np.sum((Xb @ W_ccs) ** 2, axis=-1)))
    bg_all_x = np.concatenate([a for a in (Xl, Xo) if a.shape[0] > 0], axis=0)
    bg_fg_var = float(np.mean(np.sum((bg_all_x @ W_ccs) ** 2, axis=-1)))
    max_vlit_err = (
        float(np.max(np.abs(W_ccs.T @ V_shell))) if (V_shell.shape[1] > 0 and W_ccs.shape[1] > 0) else 0.0
    )

    return CCSSubspaceModel(
        d_model=d_model,
        d_c=d_c_final,
        pca_dim=p_eff,
        contrastive_lambda=float(contrastive_lambda),
        mu_bg=mu_bg,
        V_lit=V_shell,
        W_ccs=W_ccs,
        eigenvalues=top_eigs,
        diagnostics={
            "n_positive_eigenvalues": int(np.sum(eigvals > 0.0)),
            "fg_energy_ratio_book_vs_bg": round(book_fg_var / max(bg_fg_var, 1e-12), 4),
            "max_vlit_orthogonality_error": round(max_vlit_err, 10),
            "shrinkage_book": round(float(alpha_book), 4),
            "shrinkage_bg": round(float(alpha_bg), 4),
        },
    )


def _init_atoms_kmeans_pp(Z_norm: np.ndarray, n_units: int, rng: np.random.Generator) -> np.ndarray:
    n, d_c = Z_norm.shape
    norms = np.linalg.norm(Z_norm, axis=1, keepdims=True)
    Zn = np.where(norms > 1e-10, Z_norm / np.maximum(norms, 1e-10), 0.0)
    cols: List[np.ndarray] = []
    if n > 0:
        first = int(rng.integers(0, n))
        v0 = unit_vector_f64(Zn[first])
        if float(np.linalg.norm(v0)) <= 1e-10:
            v0 = unit_vector_f64(rng.normal(size=(d_c,)))
        cols.append(v0)
        for _ in range(1, n_units):
            D_cur = np.stack(cols, axis=1)
            max_cos = np.max(np.abs(Zn @ D_cur), axis=1)
            weights = np.maximum(1.0 - max_cos, 0.0) ** 4
            w_sum = float(np.sum(weights))
            if w_sum > 1e-12 and n >= n_units:
                idx = int(rng.choice(n, p=weights / w_sum))
                cand = Zn[idx] + rng.normal(scale=0.04, size=(d_c,))
            else:
                cand = rng.normal(size=(d_c,))
            cols.append(unit_vector_f64(cand))
    else:
        for _ in range(n_units):
            cols.append(unit_vector_f64(rng.normal(size=(d_c,))))
    return np.ascontiguousarray(np.stack(cols, axis=1), dtype=np.float64)


def fit_bipolar_1d_activator(
    Z_book: np.ndarray,
    *,
    k: int = 32,
    fit_l2_normalize: bool = True,
    seed: int = 0,
    chapter_ids: Optional[np.ndarray] = None,
    Z_bg: Optional[np.ndarray] = None,
    top_m: int = 2,
    n_iters: int = 60,
    lr: float = 0.25,
    gamma_bg: float = 0.30,
    gamma_decorr: float = 0.40,
    gamma_disp: float = 0.30,
    overlap_cap: float = 0.55,
) -> Dict[str, Any]:
    """
    Deterministic pure-`float64` unit-L2-normalized sparse bipolar dictionary learner (zero SciPy).

    - When `fit_l2_normalize=True`: L2-normalizes every sample before k-means++ init, sparse
      coding, updates, re-seeding, and sign orientation so extreme-norm ultra-short sentences
      cannot hijack atoms.
    - Returns unnormalized `signed_raw` (`Z_book @ atoms`) and `activations` preserving
      `raw_energy` magnitude for downstream deadzone calibration and inference!
    """
    zb = np.asarray(Z_book, dtype=np.float64)
    if zb.ndim != 2 or zb.shape[0] < 1:
        raise ValueError(f"Z_book must be 2D [N, d_c] with N >= 1, got {zb.shape}.")
    n_b, d_c = int(zb.shape[0]), int(zb.shape[1])
    k_eff = max(1, int(k))
    m_eff = max(1, min(int(top_m), k_eff))
    rng = np.random.default_rng(int(seed))

    b_norms = np.linalg.norm(zb, axis=1, keepdims=True)
    zb_unit = zb / (b_norms + 1e-8)

    if fit_l2_normalize:
        zb_n = zb_unit
        med_scale = max(float(np.median(b_norms)), 1e-6)
        zg_n = (
            np.asarray(Z_bg, dtype=np.float64) / med_scale
            if (Z_bg is not None and np.asarray(Z_bg).shape[0] > 0)
            else np.zeros((0, d_c), dtype=np.float64)
        )
    else:
        scale_b = max(float(np.sqrt(np.mean(np.sum(zb * zb, axis=1)))), 1e-6)
        zb_n = zb / scale_b
        zg_n = (
            np.asarray(Z_bg, dtype=np.float64) / scale_b
            if (Z_bg is not None and np.asarray(Z_bg).shape[0] > 0)
            else np.zeros((0, d_c), dtype=np.float64)
        )

    Sigma_bg_n = (
        (zg_n.T @ zg_n) / float(max(zg_n.shape[0], 1))
        if zg_n.shape[0] > 0
        else np.zeros((d_c, d_c), dtype=np.float64)
    )

    if chapter_ids is not None and len(chapter_ids) == n_b:
        ch = np.asarray(chapter_ids, dtype=np.int64).reshape(-1)
        uniq_ch = sorted(int(c) for c in np.unique(ch))
        ch_masks = [ch == c for c in uniq_ch]
    else:
        ch_masks = []

    D = _init_atoms_kmeans_pp(zb_n, k_eff, rng)
    loss_hist: List[float] = []

    for it in range(int(n_iters)):
        proj = zb_n @ D
        abs_proj = np.abs(proj)
        A = np.zeros_like(proj)
        if m_eff < k_eff:
            top_idx = np.argpartition(abs_proj, kth=k_eff - m_eff, axis=1)[:, k_eff - m_eff :]
            rows = np.arange(n_b)[:, None]
            A[rows, top_idx] = proj[rows, top_idx]
        else:
            A = proj.copy()

        W_sample = np.ones((n_b, k_eff), dtype=np.float64)
        disp_penalty = 0.0
        if len(ch_masks) >= 2 and float(gamma_disp) > 0.0:
            abs_A = np.abs(A)
            n_ch = float(len(ch_masks))
            target = 1.0 / n_ch
            for j in range(k_eff):
                col = abs_A[:, j]
                tot = float(np.sum(col))
                if tot <= 1e-12:
                    continue
                ch_masses = np.array([float(np.sum(col[cm])) for cm in ch_masks], dtype=np.float64)
                probs = ch_masses / tot
                disp_penalty += float(np.sum(probs * probs)) - target
                for cm, pr in zip(ch_masks, probs):
                    W_sample[cm, j] = 1.0 / (1.0 + float(gamma_disp) * max(pr - target, 0.0) * n_ch)

        A_bal = A * W_sample
        resid = A_bal @ D.T - zb_n
        col_energy = np.maximum(np.sum(A_bal * A_bal, axis=0), 1e-3)
        grad_recon = (resid.T @ A_bal) / col_energy[None, :]
        grad_bg = float(gamma_bg) * (Sigma_bg_n @ D)

        G = D.T @ D
        np.fill_diagonal(G, 0.0)
        G_excess = np.sign(G) * np.maximum(np.abs(G) - float(overlap_cap), 0.0)
        grad_decorr = float(gamma_decorr) * (D @ G) + 1.8 * float(gamma_decorr) * (D @ G_excess)

        step = float(lr) * (0.97 ** it)
        D = D - step * (grad_recon + grad_bg + grad_decorr)

        col_norms = np.linalg.norm(D, axis=0)
        for j in range(k_eff):
            if col_norms[j] > 1e-8:
                D[:, j] = D[:, j] / col_norms[j]

        active_counts = np.sum(np.abs(A) > 1e-8, axis=0)
        resid_vec = zb_n - A @ D.T
        row_err = np.sum(resid_vec * resid_vec, axis=1)
        allow_reseed = it < max(int(n_iters) - 12, 1)
        for j in range(k_eff):
            is_dead = col_norms[j] <= 1e-8 or (allow_reseed and active_counts[j] == 0)
            is_dup = False
            if allow_reseed and not is_dead and j > 0:
                max_prev = float(np.max(np.abs(D[:, :j].T @ D[:, j])))
                is_dup = max_prev > 0.80
            if is_dead or is_dup:
                worst_i = int(np.argmax(row_err))
                sv = resid_vec[worst_i] if float(np.linalg.norm(resid_vec[worst_i])) > 1e-6 else zb_n[worst_i]
                D[:, j] = unit_vector_f64(sv + rng.normal(scale=0.04, size=(d_c,)))
                row_err[worst_i] *= 0.15
            elif j > 0:
                for prev_i in range(j):
                    c_ij = float(np.dot(D[:, prev_i], D[:, j]))
                    if abs(c_ij) > float(overlap_cap):
                        excess = c_ij - math.copysign(float(overlap_cap) * 0.92, c_ij)
                        D[:, j] = unit_vector_f64(D[:, j] - excess * D[:, prev_i])

        recon_loss = float(np.mean(np.sum((zb_n - A @ D.T) ** 2, axis=1)))
        bg_loss = float(np.mean(np.sum((zg_n @ D) ** 2, axis=1))) if zg_n.shape[0] > 0 else 0.0
        decorr_loss = float(np.sum(G * G)) / float(max(k_eff * (k_eff - 1), 1))
        loss_hist.append(
            round(recon_loss + float(gamma_bg) * bg_loss + float(gamma_decorr) * decorr_loss + float(gamma_disp) * disp_penalty / float(k_eff), 6)
        )

    # Ensure strictly unit-norm columns and deterministic sign orientation
    for j in range(k_eff):
        D[:, j] = unit_vector_f64(D[:, j])
        if float(np.linalg.norm(D[:, j])) <= 1e-10:
            D[:, j] = unit_vector_f64(rng.normal(size=(d_c,)))
    book_cos = zb_unit @ D
    for j in range(k_eff):
        idx_max = int(np.argmax(np.abs(book_cos[:, j])))
        if book_cos[idx_max, j] < 0.0:
            D[:, j] = -D[:, j]

    signed_cos = np.ascontiguousarray(zb_unit @ D, dtype=np.float64)
    signed_raw = np.ascontiguousarray(zb @ D, dtype=np.float64)
    abs_raw = np.abs(signed_raw)
    activations = np.zeros_like(signed_raw)
    if m_eff < k_eff:
        top_idx = np.argpartition(abs_raw, kth=k_eff - m_eff, axis=1)[:, k_eff - m_eff :]
        rows = np.arange(n_b)[:, None]
        activations[rows, top_idx] = signed_raw[rows, top_idx]
    else:
        activations = signed_raw.copy()

    return {
        "atoms": np.ascontiguousarray(D, dtype=np.float64),
        "signed_cos": signed_cos,
        "signed_raw": signed_raw,
        "activations": np.ascontiguousarray(activations, dtype=np.float64),
        "fit_l2_normalize": bool(fit_l2_normalize),
        "seed": int(seed),
        "top_m": m_eff,
        "loss_history": loss_hist,
    }


# ---------------------------------------------------------------------------
# Zero-Leakage Proper-Noun Substitution & Rule-3 + Cognitive/Plot Routing
# ---------------------------------------------------------------------------


_EN_PROP_RE = re.compile(r"(?<=[a-z,;:—–-]\s)\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*)\b|\b([A-Z]{2,}[0-9]+)\b")
_ZH_GENERIC_STOP = frozenset(
    {"我们", "你们", "他们", "她们", "自己", "什么", "这个", "那个", "这些", "那些", "因为", "所以", "但是", "如果", "没有", "已经", "就是", "不是", "还是", "时候", "事情", "东西", "地方", "一直", "现在", "以后", "以前", "知道", "觉得", "看到", "听到", "一个", "一样", "这样", "那样"}
)


def _auto_detect_book_entities(passages: Sequence[BookPassage], *, max_terms: int = 24) -> List[Tuple[str, str]]:
    """Heuristically extract recurring book-specific proper nouns purely from unlabeled book text."""
    en_counts: Counter[str] = Counter()
    zh_counts: Counter[str] = Counter()
    for p in passages:
        txt = p.text
        for m in _EN_PROP_RE.finditer(txt):
            term = (m.group(1) or m.group(2) or "").strip()
            if len(term) >= 3:
                en_counts[term] += 1
        # Quoted or title-marked CJK terms occurring across passages
        for qm in re.finditer(r"[“「『《]([\u4e00-\u9fff]{2,4})[”」』》]", txt):
            t = qm.group(1)
            if t not in _ZH_GENERIC_STOP:
                zh_counts[t] += 1

    subs: List[Tuple[str, str]] = []
    idx = 0
    for term, cnt in en_counts.most_common(max_terms):
        if cnt >= 2:
            subs.append((term, f"Entity{idx}"))
            idx += 1
    for term, cnt in zh_counts.most_common(max_terms):
        if cnt >= 2:
            subs.append((term, f"某物{idx}"))
            idx += 1
    return subs[:max_terms]


def build_proper_noun_substitution_pairs(
    passages: Sequence[BookPassage],
    entity_terms: Optional[Union[Sequence[str], Sequence[Tuple[str, str]], Mapping[str, str]]] = None,
    *,
    max_pairs: int = 64,
) -> List[Dict[str, Any]]:
    """
    Build zero-leakage `(original_text, substituted_text)` counterfactual pairs from unlabeled
    book passages to measure proper-noun invariance (`pn_invariance_cos`).
    """
    if entity_terms is None:
        subs = _auto_detect_book_entities(passages)
    elif isinstance(entity_terms, Mapping):
        subs = [(str(k), str(v)) for k, v in entity_terms.items() if str(k)]
    else:
        subs = []
        for idx, item in enumerate(entity_terms):
            if isinstance(item, (tuple, list)) and len(item) == 2:
                if str(item[0]):
                    subs.append((str(item[0]), str(item[1])))
            else:
                term = str(item).strip()
                if term:
                    placeholder = "某物" if any("\u4e00" <= c <= "\u9fff" for c in term) else f"Entity{idx}"
                    subs.append((term, placeholder))

    if not subs:
        return []
    ordered = sorted(subs, key=lambda kv: len(kv[0]), reverse=True)

    pairs: List[Dict[str, Any]] = []
    for idx, p in enumerate(passages):
        out = str(p.text)
        hits = 0
        for src, dst in ordered:
            if src in out:
                cnt = out.count(src)
                out = out.replace(src, dst)
                hits += cnt
        if hits > 0 and out != p.text:
            pairs.append(
                {
                    "book_index": int(idx),
                    "passage_id": p.passage_id,
                    "chapter_id": int(p.chapter_id),
                    "original_text": p.text,
                    "substituted_text": out,
                    "num_replacements": int(hits),
                }
            )
            if len(pairs) >= int(max_pairs):
                break
    return pairs


def _chapter_dispersion_metrics(
    unit_abs_scores: np.ndarray,
    chapter_ids: np.ndarray,
    *,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    s = np.maximum(np.asarray(unit_abs_scores, dtype=np.float64).reshape(-1), 0.0)
    ch = np.asarray(chapter_ids, dtype=np.int64).reshape(-1)
    uniq = sorted(int(c) for c in np.unique(ch))
    n_ch = len(uniq)
    if n_ch <= 1 or float(np.sum(s)) <= eps:
        return {
            "chapter_entropy_norm": 0.0,
            "chapter_coverage": 0,
            "n_chapters_total": n_ch,
            "max_chapter_share": 1.0 if float(np.sum(s)) > eps else 0.0,
            "herfindahl": 1.0 if float(np.sum(s)) > eps else 0.0,
        }
    masses = np.array([float(np.sum(s[ch == c])) for c in uniq], dtype=np.float64)
    tot = float(np.sum(masses))
    probs = masses / max(tot, eps)
    nz = probs[probs > 1e-12]
    ent = max(0.0, float(-np.sum(nz * np.log(nz))))
    ent_norm = max(0.0, float(ent / math.log(float(n_ch))))
    cov_thresh = min(0.05, 0.5 / float(n_ch))
    coverage = int(np.sum(probs >= cov_thresh))
    return {
        "chapter_entropy_norm": round(ent_norm, 4),
        "chapter_coverage": coverage,
        "n_chapters_total": n_ch,
        "max_chapter_share": round(float(np.max(probs)), 4),
        "herfindahl": round(float(np.sum(probs * probs)), 4),
    }


def _compute_per_unit_pn_invariance(
    atoms: np.ndarray,
    Z_pn_orig: np.ndarray,
    Z_pn_sub: np.ndarray,
) -> np.ndarray:
    k = int(atoms.shape[1])
    n = min(int(Z_pn_orig.shape[0]), int(Z_pn_sub.shape[0]))
    if n < 2:
        return np.ones((k,), dtype=np.float64)
    so = Z_pn_orig[:n] @ atoms
    ss = Z_pn_sub[:n] @ atoms
    out = np.ones((k,), dtype=np.float64)
    for u in range(k):
        vo, vs = so[:, u], ss[:, u]
        no, ns = float(np.linalg.norm(vo)), float(np.linalg.norm(vs))
        if no <= 1e-10 or ns <= 1e-10:
            out[u] = 0.0
        else:
            out[u] = float(np.clip(np.dot(vo, vs) / (no * ns), 0.0, 1.0))
    return out


def prune_and_route_book_facets(
    atoms: np.ndarray,
    Z_book: np.ndarray,
    passages: Sequence[BookPassage],
    *,
    Z_pn_orig: Optional[np.ndarray] = None,
    Z_pn_sub: Optional[np.ndarray] = None,
    filter_mode: str = "s2a_auto_cog_filtered",
    cog_keep_ratio: float = 0.55,
    max_single_chapter_share: float = 0.65,
    dup_cos_threshold: float = 0.85,
    min_keep: int = 2,
    top_m: int = 2,
    unit_mask: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """
    Rule 3 structural auto-pruning (`dead`, `single-chapter local`, `duplicate`) +
    zero-leakage cognitive-vs-plot facet routing.

    - `cog_score_u = chapter_entropy_norm_u * pn_invariance_cos_u`.
    - Strictly routes ONLY cross-chapter, proper-noun-invariant cognitive facets
      (`selected_unit_ids`) into Slot 2 `L18/20/22`.
    - Cleanly separates single-chapter / plot / local / non-cognitive facets into
      `plot_or_local_facets` (NEVER injected into Slot 2!).
    """
    if filter_mode not in LEGAL_BOOK_ACTIVATOR_FILTER_MODES:
        raise ValueError(
            f"Unsupported filter_mode '{filter_mode}'. Expected one of {LEGAL_BOOK_ACTIVATOR_FILTER_MODES}."
        )
    A = np.asarray(atoms, dtype=np.float64)
    Z = np.asarray(Z_book, dtype=np.float64)
    k = int(A.shape[1])
    n_b = int(Z.shape[0])
    ch_ids = np.asarray([int(p.chapter_id) for p in passages], dtype=np.int64)
    eff_min_keep = max(1, min(int(min_keep), k))

    # Normalize columns defensively for Gram computation
    A_unit = np.stack([unit_vector_f64(A[:, j]) for j in range(k)], axis=1)
    raw_scores = Z @ A_unit
    abs_scores = np.abs(raw_scores)
    m_eff = max(1, min(int(top_m), k))
    active_mat = np.zeros_like(abs_scores)
    if m_eff < k:
        top_idx = np.argpartition(abs_scores, kth=k - m_eff, axis=1)[:, k - m_eff :]
        rows = np.arange(n_b)[:, None]
        active_mat[rows, top_idx] = abs_scores[rows, top_idx]
    else:
        active_mat = abs_scores.copy()

    z_unit = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
    cos_mat = np.abs(z_unit @ A_unit)

    unit_stats: List[Dict[str, Any]] = []
    for u in range(k):
        u_act = active_mat[:, u]
        fire_mask = u_act > 1e-10
        n_fire = int(np.sum(fire_mask))
        disp = _chapter_dispersion_metrics(u_act, ch_ids)
        mean_cos = float(np.mean(cos_mat[fire_mask, u])) if n_fire > 0 else 0.0
        unit_stats.append(
            {
                "unit_id": int(u),
                "book_firing_count": n_fire,
                "mean_active_cos": round(mean_cos, 4),
                **disp,
            }
        )

    if Z_pn_orig is not None and Z_pn_sub is not None and np.asarray(Z_pn_orig).shape[0] >= 2:
        pn_inv = _compute_per_unit_pn_invariance(
            A_unit,
            np.asarray(Z_pn_orig, dtype=np.float64),
            np.asarray(Z_pn_sub, dtype=np.float64),
        )
    else:
        pn_inv = np.ones((k,), dtype=np.float64)

    cog_scores = np.array(
        [max(0.0, float(unit_stats[u]["chapter_entropy_norm"])) * float(pn_inv[u]) for u in range(k)],
        dtype=np.float64,
    )

    if filter_mode == "s2b_atlas_mask":
        if not unit_mask:
            raise ValueError("filter_mode='s2b_atlas_mask' requires non-empty unit_mask.")
        selected = sorted({int(i) for i in unit_mask if 0 <= int(i) < k})
        if not selected:
            raise ValueError(f"No valid unit indices in unit_mask={list(unit_mask)} for K={k}.")
        rule3_kept = list(selected)
        dead_ids: List[int] = []
        local_ids: List[int] = []
        dup_ids: List[int] = []
        reasons: Dict[int, str] = {u: ("selected_cognitive" if u in selected else "excluded_by_mask") for u in range(k)}
    else:
        dead_ids = []
        local_ids = []
        dup_ids = []
        reasons = {}
        n_ch_total = int(unit_stats[0]["n_chapters_total"]) if unit_stats else 1
        check_local = n_ch_total >= 3

        candidates: List[int] = []
        for u in range(k):
            st = unit_stats[u]
            if int(st["book_firing_count"]) <= 0:
                dead_ids.append(u)
                reasons[u] = "dead"
                continue
            if check_local and (
                int(st["chapter_coverage"]) <= 1
                or float(st["max_chapter_share"]) >= float(max_single_chapter_share)
            ):
                local_ids.append(u)
                reasons[u] = "single_chapter_local"
                continue
            candidates.append(u)

        candidates.sort(
            key=lambda u: (
                float(unit_stats[u]["chapter_entropy_norm"]),
                int(unit_stats[u]["book_firing_count"]),
                -u,
            ),
            reverse=True,
        )
        rule3_kept = []
        G_abs = np.abs(A_unit.T @ A_unit)
        for u in candidates:
            if any(float(G_abs[u, prev]) > float(dup_cos_threshold) for prev in rule3_kept):
                dup_ids.append(u)
                reasons[u] = "duplicate"
            else:
                rule3_kept.append(u)

        if len(rule3_kept) < eff_min_keep:
            ranked_fallback = sorted(
                range(k),
                key=lambda u: (
                    int(unit_stats[u]["book_firing_count"]) > 0,
                    float(unit_stats[u]["chapter_entropy_norm"]),
                    float(unit_stats[u]["mean_active_cos"]),
                    -u,
                ),
                reverse=True,
            )
            for u in ranked_fallback:
                if u not in rule3_kept:
                    rule3_kept.append(u)
                    reasons.pop(u, None)
                    if u in dead_ids:
                        dead_ids.remove(u)
                    if u in local_ids:
                        local_ids.remove(u)
                    if u in dup_ids:
                        dup_ids.remove(u)
                    if len(rule3_kept) >= eff_min_keep:
                        break
        rule3_kept = sorted(rule3_kept)

        if filter_mode == "s1_all_pruned":
            selected = list(rule3_kept)
        else:
            n_keep = max(
                eff_min_keep,
                int(math.ceil(len(rule3_kept) * float(np.clip(cog_keep_ratio, 0.1, 1.0)))),
            )
            n_keep = min(n_keep, len(rule3_kept))
            ranked_cog = sorted(rule3_kept, key=lambda u: (float(cog_scores[u]), -u), reverse=True)
            selected = sorted(ranked_cog[:n_keep])

        for u in rule3_kept:
            reasons[u] = "selected_cognitive" if u in selected else "plot_or_low_cog_score"

    unit_score_rows: List[Dict[str, Any]] = []
    plot_or_local_facets: List[Dict[str, Any]] = []
    for u in range(k):
        st = unit_stats[u]
        row = {
            "unit_id": int(u),
            "book_firing_count": int(st["book_firing_count"]),
            "chapter_coverage": int(st["chapter_coverage"]),
            "max_chapter_share": float(st["max_chapter_share"]),
            "chapter_entropy_norm": round(float(st["chapter_entropy_norm"]), 4),
            "pn_invariance_cos": round(float(pn_inv[u]), 4),
            "cog_score": round(float(cog_scores[u]), 4),
            "rule3_kept": int(u) in rule3_kept,
            "selected": int(u) in selected,
            "routing_reason": reasons.get(u, "plot_or_low_cog_score"),
        }
        unit_score_rows.append(row)
        if int(u) not in selected:
            plot_or_local_facets.append(dict(row))

    return {
        "filter_mode": filter_mode,
        "k_total": k,
        "rule3_kept": rule3_kept,
        "rule3_pruned": {
            "dead": sorted(dead_ids),
            "local": sorted(local_ids),
            "duplicate": sorted(dup_ids),
        },
        "selected_unit_ids": selected,
        "plot_or_local_facets": plot_or_local_facets,
        "cog_keep_ratio": float(cog_keep_ratio),
        "max_single_chapter_share": float(max_single_chapter_share),
        "dup_cos_threshold": float(dup_cos_threshold),
        "unit_scores": unit_score_rows,
    }


# ---------------------------------------------------------------------------
# Compiler & End-to-End Whole-Book Slot 2 Miner
# ---------------------------------------------------------------------------


def _assert_no_forbidden_deadzone_tags(tags: Sequence[str]) -> None:
    bad = set(str(t) for t in tags).intersection(FORBIDDEN_DEADZONE_TAGS)
    if bad:
        raise ValueError(
            f"Hard redline violation: literary/book tags {sorted(bad)} MUST NEVER enter "
            "deadzone calibration (mu_chat_obj / mu_raw_obj / tau_chat / tau_raw)."
        )


def compile_book_activator_slot2_bank(
    *,
    book_id: str,
    passages: Sequence[BookPassage],
    layers: Sequence[int],
    book_by_layer: Mapping[int, np.ndarray],
    lit_bg_by_layer: Mapping[int, np.ndarray],
    obj_raw_by_layer: Mapping[int, np.ndarray],
    chat_obj_by_layer: Mapping[int, np.ndarray],
    scene_shell_by_layer: Optional[Mapping[int, Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]]] = None,
    pn_orig_by_layer: Optional[Mapping[int, np.ndarray]] = None,
    pn_sub_by_layer: Optional[Mapping[int, np.ndarray]] = None,
    deadzone_source_tags: Sequence[str] = (
        "d_off_objective",
        "d_off_chat",
        "tier_a_wiki",
        "scene_shell_neutral",
    ),
    d_c: int = 48,
    pca_dim: int = 96,
    k: int = 32,
    top_m: int = 2,
    contrastive_lambda: float = 0.5,
    filter_mode: str = "s2a_auto_cog_filtered",
    cog_keep_ratio: float = 0.55,
    max_single_chapter_share: float = 0.65,
    dup_cos_threshold: float = 0.85,
    min_keep: int = 2,
    unit_mask: Optional[Sequence[int]] = None,
    score_mode: str = "subspace_energy",
    chat_gate_mode: str = "user_span_causal_mean_latch",
    chat_gate_quantile: float = 0.95,
    chat_gate_margin: float = 0.02,
    fit_l2_normalize: bool = True,
    min_fit_chars: int = 12,
    alpha_by_layer: Optional[Mapping[int, float]] = None,
    top_k: int = 2,
    ema_rho: float = 0.05,
    gate_warmup_tokens: int = 4,
    max_delta_ratio: float = DEFAULT_BOOK_ACTIVATOR_MAX_DELTA_RATIO,
    outlier_multiplier: float = DEFAULT_OUTLIER_MULTIPLIER,
    skip_prefix_positions: int = 1,
    n_iters_bipolar: int = 60,
    seed: int = 0,
    model_repo: str = "Qwen/Qwen3-8B",
    variant_name: str = "book_activator_slot2",
    metadata: Optional[Dict[str, Any]] = None,
) -> BookActivatorSlot2Bank:
    """
    Compile a native per-layer `BookActivatorSlot2Bank` in `float64` precision (stored `float32`).

    HARD REDLINES:
      - `lit_bg_by_layer` (`modern_lit_bg`) is ONLY used in `fit_shell_basis_v_lit` and CCS
        `Sigma_bg` — it **NEVER** enters `mu_chat_obj`, `mu_raw_obj`, `tau_chat`, or `tau_raw`!
      - Only cognitive facets passing cross-chapter dispersion & proper-noun invariance
        (`selected_unit_ids`) are compiled into `A_units`, `U_steer`, and `U_gate_basis`.
    """
    _assert_no_forbidden_deadzone_tags(deadzone_source_tags)
    ls = tuple(sorted({int(l) for l in layers}))
    if not ls:
        raise ValueError("layers must be non-empty.")
    if filter_mode not in LEGAL_BOOK_ACTIVATOR_FILTER_MODES:
        raise ValueError(f"Unsupported filter_mode '{filter_mode}'.")
    if score_mode not in LEGAL_BOOK_ACTIVATOR_SCORE_MODES:
        raise ValueError(f"Unsupported score_mode '{score_mode}'.")

    first_l = ls[0]
    d_model = int(np.asarray(book_by_layer[first_l]).shape[-1])
    n_book = int(np.asarray(book_by_layer[first_l]).shape[0])
    if n_book < 2:
        raise ValueError(f"BookActivator compilation requires >= 2 book passages, got {n_book}.")

    eff_d_c = max(1, min(int(d_c), d_model, max(1, n_book - 1)))
    eff_pca = max(1, min(int(pca_dim), d_model))
    eff_k = max(1, min(int(k), max(2, eff_d_c)))

    fit_mask = np.asarray(
        [len(p.text.strip()) >= int(min_fit_chars) for p in passages],
        dtype=bool,
    )
    if int(np.sum(fit_mask)) < min(4, n_book):
        fit_mask = np.ones((n_book,), dtype=bool)
    ch_ids = np.asarray([int(p.chapter_id) for p in passages], dtype=np.int64)

    sh_map = scene_shell_by_layer or {}

    # 1. Fused atlas for consistent facet IDs & Rule-3 + cognitive-vs-plot routing across layers
    H_book_f = np.mean(np.stack([np.asarray(book_by_layer[l], dtype=np.float64) for l in ls], axis=0), axis=0)
    H_lit_f = np.mean(np.stack([np.asarray(lit_bg_by_layer[l], dtype=np.float64) for l in ls], axis=0), axis=0)
    H_obj_f = np.mean(np.stack([np.asarray(obj_raw_by_layer[l], dtype=np.float64) for l in ls], axis=0), axis=0)

    scene_f: Optional[Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]] = None
    if all(l in sh_map for l in ls):
        sample0 = sh_map[first_l]
        if isinstance(sample0, (tuple, list)) and len(sample0) == 2:
            sl_f = np.mean(np.stack([np.asarray(sh_map[l][0], dtype=np.float64) for l in ls], axis=0), axis=0)
            ss_f = np.mean(np.stack([np.asarray(sh_map[l][1], dtype=np.float64) for l in ls], axis=0), axis=0)
            scene_f = (sl_f, ss_f)
        elif sample0 is not None and np.asarray(sample0).size > 0:
            scene_f = np.mean(np.stack([np.asarray(sh_map[l], dtype=np.float64) for l in ls], axis=0), axis=0)

    V_lit_f = fit_shell_basis_v_lit(H_lit_f, H_obj_f, scene_shell=scene_f, rank=2)
    ccs_f = fit_ccs_subspace(
        H_book_f,
        H_lit_f,
        H_obj_f,
        V_lit=V_lit_f,
        d_c=eff_d_c,
        pca_dim=eff_pca,
        contrastive_lambda=float(contrastive_lambda),
    )
    Z_book_f = ccs_f.project(H_book_f)
    Z_bg_f = ccs_f.project(np.concatenate([H_lit_f, H_obj_f], axis=0))

    fit_passages_mask = fit_mask
    Z_fit = Z_book_f[fit_passages_mask]
    ch_fit = ch_ids[fit_passages_mask]
    bipolar = fit_bipolar_1d_activator(
        Z_fit,
        k=eff_k,
        fit_l2_normalize=bool(fit_l2_normalize),
        seed=int(seed),
        chapter_ids=ch_fit,
        Z_bg=Z_bg_f,
        top_m=min(int(top_m), eff_k),
        n_iters=int(n_iters_bipolar),
    )
    atoms_f = bipolar["atoms"]  # [d_c_f, eff_k]

    Z_pn_orig_f: Optional[np.ndarray] = None
    Z_pn_sub_f: Optional[np.ndarray] = None
    if (
        pn_orig_by_layer
        and pn_sub_by_layer
        and all(l in pn_orig_by_layer and np.asarray(pn_orig_by_layer[l]).shape[0] > 0 for l in ls)
        and all(l in pn_sub_by_layer and np.asarray(pn_sub_by_layer[l]).shape[0] > 0 for l in ls)
    ):
        H_pno = np.mean(np.stack([np.asarray(pn_orig_by_layer[l], dtype=np.float64) for l in ls], axis=0), axis=0)
        H_pns = np.mean(np.stack([np.asarray(pn_sub_by_layer[l], dtype=np.float64) for l in ls], axis=0), axis=0)
        Z_pn_orig_f = ccs_f.project(H_pno)
        Z_pn_sub_f = ccs_f.project(H_pns)

    prune_audit = prune_and_route_book_facets(
        atoms_f,
        Z_book_f,
        passages,
        Z_pn_orig=Z_pn_orig_f,
        Z_pn_sub=Z_pn_sub_f,
        filter_mode=filter_mode,
        cog_keep_ratio=float(cog_keep_ratio),
        max_single_chapter_share=float(max_single_chapter_share),
        dup_cos_threshold=float(dup_cos_threshold),
        min_keep=min(int(min_keep), eff_k),
        top_m=min(int(top_m), eff_k),
        unit_mask=unit_mask,
    )
    selected_ids: Tuple[int, ...] = tuple(int(i) for i in prune_audit["selected_unit_ids"])

    zb_f_unit = Z_book_f / (np.linalg.norm(Z_book_f, axis=1, keepdims=True) + 1e-8)
    fused_cos_signed = zb_f_unit @ atoms_f  # [N_book, eff_k]
    fused_abs = np.abs(Z_book_f @ atoms_f)
    m_eff = min(int(top_m), eff_k)
    fused_act = np.zeros_like(fused_abs)
    if m_eff < eff_k:
        top_idx = np.argpartition(fused_abs, kth=eff_k - m_eff, axis=1)[:, eff_k - m_eff :]
        rows = np.arange(n_book)[:, None]
        fused_act[rows, top_idx] = fused_abs[rows, top_idx]
    else:
        fused_act = fused_abs.copy()

    # 2. Native per-layer geometry on each layer `l`
    layer_params: Dict[int, BookActivatorLayerParam] = {}
    for l_i in ls:
        Hb_l = np.asarray(book_by_layer[l_i], dtype=np.float64)
        Hl_l = np.asarray(lit_bg_by_layer[l_i], dtype=np.float64)
        Ho_l = np.asarray(obj_raw_by_layer[l_i], dtype=np.float64)
        Hc_l = np.asarray(chat_obj_by_layer[l_i], dtype=np.float64)

        obj_union = np.concatenate([a for a in (Ho_l, Hc_l) if a.shape[0] > 0], axis=0)
        rms_l = max(float(np.mean(np.linalg.norm(obj_union, axis=-1))), 1e-6)

        V_lit_l = fit_shell_basis_v_lit(Hl_l, Ho_l, scene_shell=sh_map.get(l_i), rank=2)
        ccs_l = fit_ccs_subspace(
            Hb_l,
            Hl_l,
            Ho_l,
            V_lit=V_lit_l,
            d_c=eff_d_c,
            pca_dim=eff_pca,
            contrastive_lambda=float(contrastive_lambda),
        )
        W_ccs_l = ccs_l.W_ccs
        d_c_l = int(W_ccs_l.shape[1])

        def _proj_l(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            xc = project_out_orthonormal(X - ccs_l.mu_bg[None, :], V_lit_l)
            return xc, np.ascontiguousarray(xc @ W_ccs_l, dtype=np.float64)

        _, Zb_l = _proj_l(Hb_l)
        Zb_l_unit = Zb_l / (np.linalg.norm(Zb_l, axis=1, keepdims=True) + 1e-8)
        mu_book_z_l = np.mean(Zb_l[fit_mask], axis=0)

        a_cols: List[np.ndarray] = []
        u_rows: List[np.ndarray] = []
        for u_id in selected_ids:
            s_col = fused_cos_signed[:, u_id]
            act_col = fused_act[:, u_id]
            fire_pos = np.where((act_col > 0.0) & fit_mask)[0]
            if fire_pos.size >= 3:
                member_idx = fire_pos
            else:
                valid_idx = np.where(fit_mask)[0]
                top_ord = np.argsort(np.abs(s_col[valid_idx]))[::-1][: min(8, valid_idx.size)]
                member_idx = valid_idx[top_ord]
            w_m = np.abs(s_col[member_idx]) ** 2

            pos_side = s_col[member_idx] >= 0.0
            neg_side = ~pos_side
            cand_vecs: List[np.ndarray] = []
            for side_mask in (pos_side, neg_side):
                if np.any(side_mask):
                    wm_s = w_m[side_mask]
                    zm_s = Zb_l_unit[member_idx[side_mask]]
                    v_s = unit_vector_f64(np.sum(zm_s * wm_s[:, None], axis=0))
                    if float(np.linalg.norm(v_s)) > 1e-10:
                        cand_vecs.append(v_s)
            if cand_vecs:
                a_k = max(cand_vecs, key=lambda v: float(np.dot(v, mu_book_z_l)))
                if float(np.dot(a_k, mu_book_z_l)) < 0.0:
                    a_k = -a_k
            else:
                a_k = unit_vector_f64(mu_book_z_l)
            a_k = unit_vector_f64(a_k)
            u_k = unit_vector_f64(project_out_orthonormal(W_ccs_l @ a_k, V_lit_l))
            if float(np.linalg.norm(u_k)) <= 1e-10:
                u_k = unit_vector_f64(W_ccs_l[:, 0])
            a_cols.append(a_k)
            u_rows.append(u_k)

        A_units_l = np.ascontiguousarray(np.stack(a_cols, axis=1), dtype=np.float64)
        U_steer_l = np.ascontiguousarray(np.stack(u_rows, axis=0), dtype=np.float64)
        U_gate_basis_l = orthonormalize_columns(A_units_l)

        # Dual-Center Calibration (HARD REDLINE: ZERO modern_lit_bg, ZERO eval prompts!)
        # 1) Chat mode: mu_chat_obj_l & tau_chat_l on clean user-span [u0:u1) d_off_chat + scene_shell
        H_chat_cal = Hc_l if Hc_l.shape[0] > 0 else Ho_l
        xc_chat, Z_chat_obj = _proj_l(H_chat_cal)
        mu_chat_obj_l = np.mean(Z_chat_obj, axis=0)
        chat_scores = compute_dual_center_gate_score_np(
            xc_chat, W_ccs_l, U_gate_basis_l, mu_chat_obj_l, score_mode=score_mode
        )
        q_chat = float(np.clip(chat_gate_quantile, 0.5, 1.0))
        tau_chat_l = float(np.quantile(np.abs(chat_scores), q_chat)) + float(chat_gate_margin)
        sat_chat_l = float(tau_chat_l + max(0.35 * tau_chat_l, 0.5 if score_mode == "subspace_energy" else 0.08))

        # 2) Raw mode: mu_raw_obj_l = 0 & tau_raw_l on pure raw d_off_objective + tier_a_wiki
        xc_raw, _ = _proj_l(Ho_l)
        mu_raw_obj_l = np.zeros((d_c_l,), dtype=np.float64)
        raw_scores = compute_dual_center_gate_score_np(
            xc_raw, W_ccs_l, U_gate_basis_l, mu_raw_obj_l, score_mode=score_mode
        )
        raw_margin_abs = 0.05 if score_mode == "subspace_energy" else 0.01
        tau_raw_l = float(np.max(np.abs(raw_scores))) * 1.05 + raw_margin_abs
        sat_raw_l = float(tau_raw_l + max(0.35 * tau_raw_l, 0.5 if score_mode == "subspace_energy" else 0.08))

        max_vlit_leak = float(np.max(np.abs(U_steer_l @ V_lit_l))) if V_lit_l.shape[1] > 0 else 0.0
        layer_params[l_i] = BookActivatorLayerParam(
            layer=l_i,
            rms=rms_l,
            mu_bg=ccs_l.mu_bg.astype(np.float32),
            V_lit=V_lit_l.astype(np.float32),
            W_ccs=W_ccs_l.astype(np.float32),
            A_units=A_units_l.astype(np.float32),
            U_steer=U_steer_l.astype(np.float32),
            U_gate_basis=U_gate_basis_l.astype(np.float32),
            mu_chat_obj=mu_chat_obj_l.astype(np.float32),
            mu_raw_obj=mu_raw_obj_l.astype(np.float32),
            tau_chat=tau_chat_l,
            sat_chat=sat_chat_l,
            tau_raw=tau_raw_l,
            sat_raw=sat_raw_l,
            selected_unit_ids=selected_ids,
            diagnostics={
                "ccs_fg_energy_ratio": ccs_l.diagnostics["fg_energy_ratio_book_vs_bg"],
                "max_vlit_orthogonality_error": round(max_vlit_leak, 8),
                "chat_calib_n": int(H_chat_cal.shape[0]),
                "raw_calib_n": int(Ho_l.shape[0]),
                "chat_calib_fpr": round(float(np.mean(chat_scores > tau_chat_l)), 4),
                "raw_calib_fpr": round(float(np.mean(raw_scores > tau_raw_l)), 4),
                "gate_subspace_rank": int(U_gate_basis_l.shape[1]),
            },
        )

    if alpha_by_layer is not None:
        eff_alphas = {
            l: float(alpha_by_layer.get(l, alpha_by_layer.get(str(l), DEFAULT_BOOK_ACTIVATOR_ALPHAS.get(l, 0.14))))  # type: ignore[arg-type]
            for l in ls
        }
    else:
        eff_alphas = {l: float(DEFAULT_BOOK_ACTIVATOR_ALPHAS.get(l, 0.14)) for l in ls}

    meta = dict(metadata or {})
    meta.update(
        {
            "num_units_raw": int(eff_k),
            "num_units_selected": len(selected_ids),
            "num_plot_or_local_facets": len(prune_audit["plot_or_local_facets"]),
            "fit_l2_normalize": bool(fit_l2_normalize),
            "min_fit_chars": int(min_fit_chars),
            "contrastive_lambda": float(contrastive_lambda),
            "chat_gate_quantile": float(chat_gate_quantile),
            "chat_gate_margin": float(chat_gate_margin),
            "deadzone_source_tags": list(deadzone_source_tags),
            "zero_eval_leakage": True,
            "zero_summary_whole_book": True,
            "tier_a_modern_lit_excluded_from_tau": True,
            "dual_center_zeroing": True,
        }
    )
    meta.setdefault("cohab_orthogonalized_against_slot3", False)

    return BookActivatorSlot2Bank(
        book_id=str(book_id),
        layer_params=layer_params,
        alpha_by_layer=eff_alphas,
        variant_name=str(variant_name),
        model_repo=str(model_repo),
        filter_mode=filter_mode,
        score_mode=score_mode,
        gate_mode="causal_ema",
        chat_gate_mode=chat_gate_mode,
        router_mode="topk_r2",
        top_k=int(top_k),
        ema_rho=float(ema_rho),
        gate_warmup_tokens=int(gate_warmup_tokens),
        max_delta_ratio=float(max_delta_ratio),
        outlier_multiplier=float(outlier_multiplier),
        skip_prefix_positions=max(1, int(skip_prefix_positions)),
        steer_prefill_mask_mode="exclude_spliced",
        apply_b_dec_to_input=False,
        softplus_floor=0.0,
        pruning_audit=prune_audit,
        metadata=meta,
    )


def _pool_seqs_with_outlier_guard(
    seqs: Sequence[np.ndarray],
    *,
    skip_prefix_positions: int = 1,
    outlier_multiplier: float = DEFAULT_OUTLIER_MULTIPLIER,
) -> np.ndarray:
    """Pool `[T_i, D]` sequences into `[N, D]` float64 means with sink & spike filtering."""
    means: List[np.ndarray] = []
    skip_k = max(0, int(skip_prefix_positions))
    mult = float(outlier_multiplier)
    for seq in seqs:
        s64 = np.asarray(seq, dtype=np.float64)
        if s64.ndim == 1:
            s64 = s64[None, :]
        trimmed = s64[skip_k:] if s64.shape[0] > skip_k else s64
        if trimmed.shape[0] == 0:
            continue
        if mult > 0.0 and trimmed.shape[0] >= 3:
            norms = np.linalg.norm(trimmed, axis=-1)
            med = float(np.median(norms))
            if med > 1e-12:
                keep = norms <= (mult * med)
                if np.any(keep):
                    trimmed = trimmed[keep]
        means.append(np.mean(trimmed, axis=0))
    if not means:
        return np.zeros((0, 0), dtype=np.float64)
    return np.stack(means, axis=0)


def mine_book_activator_slot2_bank(
    backend: Any,
    model: Any,
    tokenizer: Any,
    *,
    book_text: str,
    book_id: str,
    layers: Sequence[int] = DEFAULT_BOOK_ACTIVATOR_LAYERS,
    k: int = 32,
    cog_keep_ratio: float = 0.55,
    window_tokens: int = 1024,
    min_left_tokens: int = 256,
    fit_l2_normalize: bool = True,
    tier_a_wiki_gz: Optional[str] = None,
    tier_a_lit_gz: Optional[str] = None,
    entity_terms: Optional[Union[Sequence[str], Sequence[Tuple[str, str]], Mapping[str, str]]] = None,
    alpha_by_layer: Optional[Mapping[int, float]] = None,
    max_delta_ratio: float = DEFAULT_BOOK_ACTIVATOR_MAX_DELTA_RATIO,
    outlier_multiplier: float = DEFAULT_OUTLIER_MULTIPLIER,
    skip_prefix_positions: int = 1,
    d_c: int = 48,
    pca_dim: int = 96,
    contrastive_lambda: float = 0.5,
    filter_mode: str = "s2a_auto_cog_filtered",
    max_single_chapter_share: float = 0.65,
    dup_cos_threshold: float = 0.85,
    score_mode: str = "subspace_energy",
    chat_gate_mode: str = "user_span_causal_mean_latch",
    chat_gate_quantile: float = 0.95,
    chat_gate_margin: float = 0.02,
    lang: str = "zh",
    model_repo: str = "Qwen/Qwen3-8B",
    precision: Optional[str] = None,
    n_wiki: int = 60,
    n_modern_lit: int = 60,
    exclude_eval_texts: Optional[Sequence[str]] = None,
    min_chars: int = 24,
    max_chars: int = 260,
    min_fit_chars: int = 12,
    n_iters_bipolar: int = 60,
    seed: int = 42,
) -> Tuple[BookActivatorSlot2Bank, Dict[str, Any]]:
    """
    End-to-end zero-summary whole-book `BookActivator` Slot 2 mining & compilation pipeline.

    Returns `(bank, report)` matching `mine_slot2_multitopic_bank` convention.
    """
    if precision is not None:
        validate_v2_1_precision(str(precision))
    if backend is not None and getattr(backend, "precision", None):
        validate_v2_1_precision(str(getattr(backend, "precision")))
    validate_v2_1_precision(str(model_repo))

    ls = sorted({int(l) for l in layers})
    if not ls:
        raise ValueError("layers must be non-empty.")

    passages = extract_unlabeled_book_passages(
        book_text,
        min_chars=min_chars,
        max_chars=max_chars,
        book_stem=book_id,
    )
    if len(passages) < 2:
        raise ValueError(
            f"book_text yielded only {len(passages)} passages; need >= 2 passages to mine BookActivator."
        )

    eff_excl = list(STORY_WRAPPED_TECH_PROMPTS) + list(exclude_eval_texts or ())
    off_pools = load_slot2_off_domain_pools(
        lang=lang,
        tier_a_wiki_gz=tier_a_wiki_gz,
        tier_a_lit_gz=tier_a_lit_gz,
        n_wiki=n_wiki,
        n_modern_lit=n_modern_lit,
        seed=seed,
        exclude_eval_texts=eff_excl,
    )

    # 1. Whole-book chapter-sliding masked target-span activation capture
    book_by_layer, ctx_meta = capture_book_passages_with_chapter_context(
        backend,
        model,
        tokenizer,
        passages,
        ls,
        window_tokens=window_tokens,
        min_left_tokens=min_left_tokens,
        outlier_multiplier=outlier_multiplier,
        skip_prefix_positions=skip_prefix_positions,
        return_metadata=True,
    )

    # 2. Proper-noun substitution pairs (strictly book-internal, zero eval leakage)
    pn_pairs = build_proper_noun_substitution_pairs(passages, entity_terms=entity_terms)
    pn_orig_by_l: Optional[Dict[int, np.ndarray]] = None
    pn_sub_by_l: Optional[Dict[int, np.ndarray]] = None
    if len(pn_pairs) >= 2:
        pno_seqs = extract_multilayer_sequences(
            backend, model, tokenizer, [pr["original_text"] for pr in pn_pairs], ls
        )
        pns_seqs = extract_multilayer_sequences(
            backend, model, tokenizer, [pr["substituted_text"] for pr in pn_pairs], ls
        )
        pn_orig_by_l = {
            l: _pool_seqs_with_outlier_guard(
                pno_seqs[l], skip_prefix_positions=skip_prefix_positions, outlier_multiplier=outlier_multiplier
            )
            for l in ls
        }
        pn_sub_by_l = {
            l: _pool_seqs_with_outlier_guard(
                pns_seqs[l], skip_prefix_positions=skip_prefix_positions, outlier_multiplier=outlier_multiplier
            )
            for l in ls
        }

    # 3. Background & dual-center objective calibration pools (zero modern_lit in deadzone!)
    d_off_texts = list(off_pools["d_off_objective"])
    wiki_texts = list(off_pools["tier_a_wiki"])
    lit_texts = list(off_pools["tier_a_modern_lit"])
    scene_chat_texts = list(off_pools.get("d_off_scene_shell_chat") or ())
    if not scene_chat_texts:
        scene_chat_texts = list(
            _FALLBACK_SCENE_SHELL_OBJECTIVE_CHAT_ZH
            if str(lang).strip().lower() == "zh"
            else _FALLBACK_SCENE_SHELL_OBJECTIVE_CHAT_EN
        )

    raw_obj_texts = d_off_texts + wiki_texts
    chat_obj_texts = d_off_texts + scene_chat_texts

    lit_seqs = extract_multilayer_sequences(backend, model, tokenizer, lit_texts, ls)
    raw_obj_seqs = extract_multilayer_sequences(backend, model, tokenizer, raw_obj_texts, ls)
    # Token-0 stripped user-span [u0:u1) chat objective extraction (#055)
    chat_obj_seqs = extract_chat_user_span_sequences(
        backend,
        model,
        tokenizer,
        chat_obj_texts,
        ls,
        skip_prefix_positions=max(1, int(skip_prefix_positions)),
    )

    lit_bg_by_l = {
        l: _pool_seqs_with_outlier_guard(
            lit_seqs[l], skip_prefix_positions=skip_prefix_positions, outlier_multiplier=outlier_multiplier
        )
        for l in ls
    }
    obj_raw_by_l = {
        l: _pool_seqs_with_outlier_guard(
            raw_obj_seqs[l], skip_prefix_positions=skip_prefix_positions, outlier_multiplier=outlier_multiplier
        )
        for l in ls
    }
    # chat_obj_seqs are already strictly [u0:u1) user-span sliced -> skip_prefix_positions=0!
    chat_obj_by_l = {
        l: _pool_seqs_with_outlier_guard(
            chat_obj_seqs[l], skip_prefix_positions=0, outlier_multiplier=outlier_multiplier
        )
        for l in ls
    }

    bank = compile_book_activator_slot2_bank(
        book_id=book_id,
        passages=passages,
        layers=ls,
        book_by_layer=book_by_layer,
        lit_bg_by_layer=lit_bg_by_l,
        obj_raw_by_layer=obj_raw_by_l,
        chat_obj_by_layer=chat_obj_by_l,
        pn_orig_by_layer=pn_orig_by_l,
        pn_sub_by_layer=pn_sub_by_l,
        deadzone_source_tags=(
            "d_off_objective",
            "d_off_chat",
            "tier_a_wiki",
            "scene_shell_neutral",
        ),
        d_c=d_c,
        pca_dim=pca_dim,
        k=k,
        contrastive_lambda=contrastive_lambda,
        filter_mode=filter_mode,
        cog_keep_ratio=cog_keep_ratio,
        max_single_chapter_share=max_single_chapter_share,
        dup_cos_threshold=dup_cos_threshold,
        score_mode=score_mode,
        chat_gate_mode=chat_gate_mode,
        chat_gate_quantile=chat_gate_quantile,
        chat_gate_margin=chat_gate_margin,
        fit_l2_normalize=fit_l2_normalize,
        min_fit_chars=min_fit_chars,
        alpha_by_layer=alpha_by_layer,
        max_delta_ratio=max_delta_ratio,
        outlier_multiplier=outlier_multiplier,
        skip_prefix_positions=skip_prefix_positions,
        n_iters_bipolar=n_iters_bipolar,
        seed=seed,
        model_repo=model_repo,
        metadata={
            "eval_disjoint_verified": bool(off_pools["eval_disjoint_verified"]),
            "context_mode": "chapter_window",
            "window_tokens": int(window_tokens),
            "min_left_tokens": int(min_left_tokens),
            "n_forward_windows": int(ctx_meta["n_forward_windows"]),
            "mean_left_ctx_tokens": float(ctx_meta["mean_left_ctx_tokens"]),
            "pn_substitution_pairs": len(pn_pairs),
        },
    )

    report = {
        "book_id": book_id,
        "persona_id": bank.persona_id,
        "format_id": bank.format_id,
        "layers": list(bank.layers),
        "alpha_by_layer": dict(bank.alpha_by_layer),
        "max_delta_ratio": float(bank.max_delta_ratio),
        "filter_mode": bank.filter_mode,
        "score_mode": bank.score_mode,
        "chat_gate_mode": bank.chat_gate_mode,
        "dual_center_zeroing": True,
        "zero_summary_whole_book": True,
        "tier_a_modern_lit_excluded_from_tau": True,
        "eval_disjoint_verified": bool(off_pools["eval_disjoint_verified"]),
        "num_passages": len(passages),
        "num_chapters": int(ctx_meta["n_chapters"]),
        "n_forward_windows": int(ctx_meta["n_forward_windows"]),
        "mean_left_ctx_tokens": float(ctx_meta["mean_left_ctx_tokens"]),
        "pn_substitution_pairs": len(pn_pairs),
        "num_units_raw": int(bank.metadata["num_units_raw"]),
        "num_units_selected": int(bank.num_clusters),
        "num_plot_or_local_facets": len(bank.pruning_audit.get("plot_or_local_facets") or ()),
        "selected_unit_ids": list(bank.pruning_audit.get("selected_unit_ids") or ()),
        "off_pool_counts": {
            "d_off_objective": len(d_off_texts),
            "d_off_scene_shell_chat": len(scene_chat_texts),
            "tier_a_wiki": len(wiki_texts),
            "tier_a_modern_lit": len(lit_texts),
        },
        "layer_diagnostics": {
            str(l): {
                "rms": float(bank.layer_params[l].rms),
                "tau_chat": float(bank.layer_params[l].tau_chat),
                "sat_chat": float(bank.layer_params[l].sat_chat),
                "tau_raw": float(bank.layer_params[l].tau_raw),
                "sat_raw": float(bank.layer_params[l].sat_raw),
                **dict(bank.layer_params[l].diagnostics),
            }
            for l in bank.layers
        },
    }
    return bank, report


__all__ = [
    "BookPassage",
    "CCSSubspaceModel",
    "build_proper_noun_substitution_pairs",
    "capture_book_passages_with_chapter_context",
    "compile_book_activator_slot2_bank",
    "extract_unlabeled_book_passages",
    "fit_bipolar_1d_activator",
    "fit_ccs_subspace",
    "fit_shell_basis_v_lit",
    "mine_book_activator_slot2_bank",
    "prune_and_route_book_facets",
]
