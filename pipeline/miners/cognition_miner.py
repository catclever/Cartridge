"""
Cartridge v2.3 Slot 2 Direct Book-Grounded Contrastive Cognition Miner (`pipeline/miners/cognition_miner.py`).

Implements the 3-step Direct Book-Grounded Contrastive Cognition Miner (原著直采对冲法):
  1. Step 1 (`extract_cognition_pairs_from_book`): Chunks `book_text` via `_chunk_book_text`
     and prompts `LLMClient` to extract 3-5 passages per chunk showing everyday observation,
     metaphor, or causal attribution (explicitly skipping pure plot narration, conflict/dilemma
     value stances reserved for Slot 3 `Attitude`, and lore facts reserved for Slot 4 `Concepts`).
     Produces de-entitied `pos` (proper nouns replaced by everyday generic terms while keeping
     natural book phrasing), comparable-length/register pragmatic-adult `neg` on the same topic,
     and aggregated `entity_terms`.
  2. Step 2 (`filter_cognition_pairs` & `mine_cognition_slices_from_pairs`):
     - Deterministic filtering: zero entity leakage in `pos`/`neg` (boundary-aware regex for
       ASCII terms, exact match for CJK via `match_entity_aliases`), non-empty & non-identical,
       and length ratio check (`0.45 <= len(neg) / len(pos) <= 2.2`).
     - Tensor mining: extracts `L15` & `L18` (or configured layers) residual activations on
       `backend`, builds an entity blacklist via `find_entity_contaminated_features`, and calls
       `mine_bidirectional_slot_slice(role="cognition", num_pos=16, num_neg=12,
       include_sensitivity_G=False)` strictly on `Qwen-Scope W64K` / `B_content`
       (`apply_b_dec_to_input=False`, zero `softplus_floor`, NEVER touches PP-MSAE `B_delta`).
  3. Step 3 (Persistence & CLI): Saves/loads `cognition_pairs.json` and
     `cognition_mining_report.json`.
"""

import argparse
import asyncio
import json
import logging
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

if not __package__:
    _REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from pipeline.runtime.backend_abc import (
    CartridgeBackend,
    create_backend,
)
from pipeline.libs.config_loader import load_pipeline_config
from pipeline.libs.hf_resolver import validate_v2_1_precision
from pipeline.libs.llm_client import (
    LLMClient,
    call_chat_maybe_async,
    parse_llm_json_dict,
    run_coro_sync,
    strip_json_fences,
)
from pipeline.libs.sae_loader import PretrainedSAE, load_pretrained_sae
from pipeline.libs.text_utils import (
    chunk_book_text,
    dedup_terms,
    match_entity_aliases,
    resolve_book_language,
    resolve_book_path,
)
from pipeline.miners.soul_assembler import (
    find_entity_contaminated_features,
    mine_bidirectional_slot_slice,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("cognition_miner")

_COGNITION_SYSTEM_ZH = (
    "你是一位文学认知透镜分析专家。你的任务是从给定文本片段中提取「日常认知视角与思维方式」"
    "对比句对（Slot 2 Cognition），用于刻画作者/角色在平时无冲突时如何观察事物、使用何种隐喻直觉"
    "或如何进行因果归因。严格输出 JSON。"
)

_COGNITION_USER_ZH = """请阅读以下文本片段，提取 {min_pairs} 到 {max_pairs} 组展现「日常观察视角、比喻直觉或因果归因方式」的对比句对：

严格筛选边界：
- 只要：平时观察世界、理解事物、表达因果直觉或习惯性比喻的句子；
- 跳过：纯粹的剧情动作流水账（“他推开门走了出去”）；
- 跳过：重大道德冲突/两难价值抉择（留给第 3 槽 Attitude）；
- 跳过：作品专有世界观设定或人物百科事实（留给第 4 槽 Concepts）。

改写要求：
1. `pos`（去专名原著视角）：保留原著自然的认知表达与句法，将其中出现的专有名词/角色名/地名替换为平实通用的日常名词（如“老朋友”“那位邻居”“远处的小镇”），确保 `pos` 中不残留任何专有名词；
2. `neg`（务实成人对照）：围绕**完全相同的话题**，改写为长度相近（字数比约 0.6~1.6）、语域一致但思维方式务实理性、客观功利、去除了原著拟人/诗意/独特归因视角的现代成人表达（同样不得包含任何专有名词）；
3. `entity_terms`：列出本片段中出现的所有专有名词（人名、地名、星球名、独有设定词），用于后续去专名检验与特征黑名单过滤。

文本片段：
{text}

严格按以下 JSON 格式输出：
{{
  "pairs": [
    {{
      "pos": "去专名后的原著日常认知表达",
      "neg": "同话题、同长度、同语域的务实成人对照表达",
      "reason": "简要说明对比的认知维度（如：拟人直觉 vs 功能主义拆解）"
    }}
  ],
  "entity_terms": ["专有名词1", "专有名词2"]
}}"""

_COGNITION_SYSTEM_EN = (
    "You are an expert in literary cognitive framing. Your task is to extract everyday worldview "
    "and cognitive-lens contrastive pairs (Slot 2 Cognition) showing how the narrator or character "
    "habitually perceives ordinary things, uses metaphors, or attributes causality in calm, "
    "non-conflict moments. Output strict JSON only."
)

_COGNITION_USER_EN = """Read the following book excerpt and extract {min_pairs} to {max_pairs} contrastive pairs capturing everyday observation, metaphorical intuition, or habitual causal attribution:

Strict Slot Boundaries:
- INCLUDE: everyday ways of noticing, framing, reasoning, or imagining ordinary experiences;
- SKIP: bare plot narration (e.g., "He opened the door and walked down the hall");
- SKIP: moral dilemmas, value conflicts, or love/hate stances (reserved for Slot 3 Attitude);
- SKIP: proper-noun lore facts or character biographies (reserved for Slot 4 Concepts).

Pair Construction Rules:
1. `pos` (de-entitied book lens): Keep natural phrasing from the book's cognitive lens, replacing any proper nouns/character names/places with ordinary generic words (e.g., "a friend", "that town", "a small plant") so ZERO proper nouns remain in `pos`.
2. `neg` (pragmatic adult foil): On the **exact same topic**, write a comparable-length and comparable-register pragmatic, literal, matter-of-fact adult alternative (also containing ZERO proper nouns).
3. `entity_terms`: List all proper nouns, character names, place names, or lore terms found in the excerpt.

Excerpt:
{text}

Output strict JSON only:
{{
  "pairs": [
    {{
      "pos": "de-entitied everyday cognitive expression",
      "neg": "comparable-length pragmatic adult foil on the same topic",
      "reason": "brief note on cognitive contrast"
    }}
  ],
  "entity_terms": ["ProperNoun1", "ProperNoun2"]
}}"""


def resolve_cognition_language(text: str, language: str = "auto") -> str:
    """Resolve `'zh'` or `'en'` from explicit setting or text statistics."""
    return resolve_book_language(text, language=language, default="en")


_chunk_book_text = chunk_book_text
_dedup_terms = dedup_terms
_strip_json_fences = strip_json_fences
_parse_cognition_json = parse_llm_json_dict
_call_chat_maybe_async = call_chat_maybe_async
_run_coro_sync = run_coro_sync


def _trim_seq_prefix(arr: np.ndarray, skip_prefix: int) -> np.ndarray:
    h = np.asarray(arr, dtype=np.float32)
    n_skip = max(0, int(skip_prefix))
    if n_skip > 0 and h.shape[0] > n_skip:
        return h[n_skip:]
    return h


def filter_cognition_pairs(
    pairs: Sequence[Any],
    entity_terms: Sequence[str] = (),
    *,
    min_length_ratio: float = 0.45,
    max_length_ratio: float = 2.2,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """
    Deterministic quality & de-entitification filter for cognition pairs:
      1. Non-empty `pos` and `neg`, and `pos != neg`.
      2. Zero entity leakage in both `pos` and `neg` (boundary-aware regex for ASCII terms,
         exact substring match for CJK/non-Latin terms).
      3. Length parity check: `min_length_ratio <= len(neg) / len(pos) <= max_length_ratio`.
      4. Deduplication on `(pos, neg)`.
    """
    clean_entities = _dedup_terms(entity_terms)
    kept: List[Dict[str, str]] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    reasons: Dict[str, int] = {
        "empty_or_invalid": 0,
        "identical": 0,
        "entity_leakage": 0,
        "length_mismatch": 0,
        "duplicate": 0,
    }

    for item in pairs or ():
        if isinstance(item, Mapping):
            pos = str(item.get("pos") or item.get("positive") or "").strip()
            neg = str(item.get("neg") or item.get("negative") or "").strip()
            reason = str(item.get("reason", "")).strip()
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            pos = str(item[0] or "").strip()
            neg = str(item[1] or "").strip()
            reason = ""
        else:
            reasons["empty_or_invalid"] += 1
            continue

        if not pos or not neg:
            reasons["empty_or_invalid"] += 1
            continue

        if pos == neg:
            reasons["identical"] += 1
            continue

        if clean_entities and (
            match_entity_aliases(pos, clean_entities) or match_entity_aliases(neg, clean_entities)
        ):
            reasons["entity_leakage"] += 1
            continue

        ratio = len(neg) / float(max(1, len(pos)))
        if ratio < float(min_length_ratio) or ratio > float(max_length_ratio):
            reasons["length_mismatch"] += 1
            continue

        dedup_key = (pos, neg)
        if dedup_key in seen_pairs:
            reasons["duplicate"] += 1
            continue
        seen_pairs.add(dedup_key)

        kept.append({"pos": pos, "neg": neg, "reason": reason})

    report = {
        "input_count": len(pairs or ()),
        "kept_count": len(kept),
        "dropped_count": len(pairs or ()) - len(kept),
        "drop_reasons": reasons,
        "entity_terms_checked": len(clean_entities),
        "min_length_ratio": float(min_length_ratio),
        "max_length_ratio": float(max_length_ratio),
    }
    return kept, report


async def _extract_cognition_pairs_async(
    book_text: str,
    llm_client: Any,
    *,
    language: str = "auto",
    chunk_chars: int = 4500,
    chunk_overlap: int = 250,
    max_chunks: Optional[int] = None,
    max_pairs: int = 100,
    pairs_per_chunk: Tuple[int, int] = (3, 5),
    concurrency: int = 4,
    extra_entity_terms: Sequence[str] = (),
) -> Dict[str, Any]:
    lang = resolve_cognition_language(book_text, language)
    chunks = _chunk_book_text(
        book_text,
        chunk_chars=int(chunk_chars),
        chunk_overlap=int(chunk_overlap),
    )
    if max_chunks is not None and int(max_chunks) > 0:
        chunks = chunks[: int(max_chunks)]

    sem = asyncio.Semaphore(max(1, int(concurrency)))
    sys_prompt = _COGNITION_SYSTEM_ZH if lang == "zh" else _COGNITION_SYSTEM_EN
    usr_tmpl = _COGNITION_USER_ZH if lang == "zh" else _COGNITION_USER_EN
    min_p, max_p = int(pairs_per_chunk[0]), int(pairs_per_chunk[1])

    async def _extract_chunk(chunk_text: str) -> Tuple[List[Dict[str, str]], List[str]]:
        if not chunk_text.strip():
            return [], []
        async with sem:
            try:
                raw = await _call_chat_maybe_async(
                    llm_client,
                    [
                        {"role": "system", "content": sys_prompt},
                        {
                            "role": "user",
                            "content": usr_tmpl.format(
                                min_pairs=min_p,
                                max_pairs=max_p,
                                text=chunk_text,
                            ),
                        },
                    ],
                    temperature=0.25,
                    json_mode=True,
                )
                data = _parse_cognition_json(raw)
                raw_pairs = data.get("pairs") or data.get("items") or data.get("data") or []
                ents = data.get("entity_terms") or data.get("entities") or []
                parsed_pairs: List[Dict[str, str]] = []
                for entry in raw_pairs:
                    if not isinstance(entry, Mapping):
                        continue
                    pos = str(entry.get("pos") or entry.get("positive") or "").strip()
                    neg = str(entry.get("neg") or entry.get("negative") or "").strip()
                    reason = str(entry.get("reason") or entry.get("rationale") or "").strip()
                    if pos and neg:
                        parsed_pairs.append({"pos": pos, "neg": neg, "reason": reason})
                return parsed_pairs, [str(e).strip() for e in ents if str(e).strip()]
            except Exception as exc:
                logger.warning(f"Cognition extraction chunk failed: {exc}")
                return [], []

    results = await asyncio.gather(*(_extract_chunk(ch) for ch in chunks))

    raw_pairs: List[Dict[str, str]] = []
    raw_entities: List[str] = list(extra_entity_terms or ())
    for chunk_pairs, chunk_ents in results:
        raw_pairs.extend(chunk_pairs)
        raw_entities.extend(chunk_ents)

    entity_terms = _dedup_terms(raw_entities)
    filtered_pairs, filter_report = filter_cognition_pairs(
        raw_pairs,
        entity_terms=entity_terms,
    )
    if max_pairs is not None and int(max_pairs) > 0:
        filtered_pairs = filtered_pairs[: int(max_pairs)]

    return {
        "pairs": filtered_pairs,
        "entity_terms": entity_terms,
        "language": lang,
        "stats": {
            "num_chunks": len(chunks),
            "raw_pairs": len(raw_pairs),
            "kept_pairs": len(filtered_pairs),
            "filter_report": filter_report,
        },
    }


def extract_cognition_pairs_from_book(
    book_text: str,
    llm_client: Any,
    *,
    language: str = "auto",
    chunk_chars: int = 4500,
    chunk_overlap: int = 250,
    max_chunks: Optional[int] = None,
    max_pairs: int = 100,
    pairs_per_chunk: Tuple[int, int] = (3, 5),
    concurrency: int = 4,
    entity_terms: Sequence[str] = (),
) -> Dict[str, Any]:
    """
    Step 1: Direct book-grounded contrastive cognition extraction (`原著直采对冲法`).
    """
    if llm_client is None:
        raise ValueError("llm_client must be provided for extract_cognition_pairs_from_book.")
    return _run_coro_sync(
        _extract_cognition_pairs_async(
            book_text,
            llm_client,
            language=language,
            chunk_chars=chunk_chars,
            chunk_overlap=chunk_overlap,
            max_chunks=max_chunks,
            max_pairs=max_pairs,
            pairs_per_chunk=pairs_per_chunk,
            concurrency=concurrency,
            extra_entity_terms=entity_terms,
        )
    )


def mine_cognition_slices_from_pairs(
    backend: CartridgeBackend,
    model: Any,
    tokenizer: Any,
    pairs: Sequence[Any],
    sae_by_layer: Mapping[int, PretrainedSAE],
    *,
    entity_terms: Sequence[str] = (),
    num_pos: int = 16,
    num_neg: int = 12,
    band_sigma: float = 1.0,
    min_pos_rate: float = 0.03,
    max_neg_rate: float = 0.25,
    skip_prefix: int = 2,
) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[str, Any]]:
    """
    Step 2: Mine bidirectional `Cognition` SAE slices (`Qwen-Scope W64K` or `B_content [0, d_content)`)
    with `apply_b_dec_to_input` preserved from SAE metadata, zero `softplus_floor`,
    `include_sensitivity_G=False`, and entity-contaminated features blacklisted.
    """
    if not sae_by_layer:
        raise ValueError("sae_by_layer must be non-empty for mine_cognition_slices_from_pairs.")

    clean_pairs, filter_report = filter_cognition_pairs(pairs, entity_terms=entity_terms)
    if not clean_pairs:
        raise ValueError("No valid cognition pairs remain after deterministic filtering.")

    pos_texts = [p["pos"] for p in clean_pairs]
    neg_texts = [p["neg"] for p in clean_pairs]
    clean_entities = _dedup_terms(entity_terms)

    backend.remove_hooks(model)
    slices_by_layer: Dict[int, Dict[str, np.ndarray]] = {}
    layer_reports: Dict[str, Any] = {}

    for layer_idx in sorted(int(k) for k in sae_by_layer.keys()):
        sae = sae_by_layer[layer_idx]
        pos_items = backend.extract_layer_activations(
            model=model,
            tokenizer=tokenizer,
            texts=pos_texts,
            target_layer=layer_idx,
            exclude_special_tokens=True,
            pooling="none",
        )
        neg_items = backend.extract_layer_activations(
            model=model,
            tokenizer=tokenizer,
            texts=neg_texts,
            target_layer=layer_idx,
            exclude_special_tokens=True,
            pooling="none",
        )
        if not isinstance(pos_items, list) or not isinstance(neg_items, list):
            raise TypeError("extract_layer_activations(..., pooling='none') must return List[LayerActivationItem].")

        pos_seqs = [
            _trim_seq_prefix(it.hidden_states, skip_prefix)
            for it in pos_items
            if it.hidden_states.shape[0] > 0
        ]
        neg_seqs = [
            _trim_seq_prefix(it.hidden_states, skip_prefix)
            for it in neg_items
            if it.hidden_states.shape[0] > 0
        ]
        pos_seqs = [s for s in pos_seqs if s.shape[0] > 0]
        neg_seqs = [s for s in neg_seqs if s.shape[0] > 0]
        if not pos_seqs or not neg_seqs:
            raise ValueError(f"Layer {layer_idx} produced zero valid non-prefix cognition activations.")

        pos_acts = np.concatenate(pos_seqs, axis=0)
        neg_acts = np.concatenate(neg_seqs, axis=0)

        is_partitioned = 0 < int(sae.d_content) < int(sae.d_sae)
        part_range = (0, int(sae.d_content)) if is_partitioned else (0, int(sae.d_sae))
        forbidden: Set[int] = set()
        if clean_entities:
            forbidden = find_entity_contaminated_features(
                sae,
                list(pos_items) + list(neg_items),
                tokenizer,
                clean_entities,
                skip_prefix=skip_prefix,
                partition_range=part_range,
            )

        slice_tensors, rep = mine_bidirectional_slot_slice(
            sae,
            pos_acts,
            neg_acts,
            layer=layer_idx,
            role="cognition",
            num_pos=int(num_pos),
            num_neg=int(num_neg),
            band_sigma=float(band_sigma),
            include_sensitivity_G=False,
            min_pos_rate=float(min_pos_rate),
            max_neg_rate=float(max_neg_rate),
            forbidden_indices=forbidden,
        )
        rep["entity_terms_checked"] = len(clean_entities)
        rep["blacklisted_count"] = len(forbidden)
        slices_by_layer[layer_idx] = slice_tensors
        layer_reports[str(layer_idx)] = rep

    report: Dict[str, Any] = {
        "slot": "cognition",
        "num_pairs": len(clean_pairs),
        "filter_report": filter_report,
        "layers": sorted(slices_by_layer.keys()),
        "entity_terms": clean_entities,
        "by_layer": layer_reports,
    }
    return slices_by_layer, report


def save_cognition_pairs_json(
    path: str,
    payload: Mapping[str, Any],
    *,
    source: Optional[str] = None,
) -> str:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    out = {
        "meta": {
            "source": source or "",
            "language": str(payload.get("language", "auto")),
            "count": len(payload.get("pairs") or ()),
            "entity_terms": list(payload.get("entity_terms") or ()),
            "stats": dict(payload.get("stats") or {}),
        },
        "pairs": list(payload.get("pairs") or ()),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return path


def load_cognition_pairs_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
    pairs = raw.get("pairs") if isinstance(raw.get("pairs"), list) else raw.get("data", [])
    return {
        "pairs": list(pairs or ()),
        "entity_terms": list(meta.get("entity_terms") or raw.get("entity_terms") or ()),
        "language": str(meta.get("language") or raw.get("language") or "auto"),
        "stats": dict(meta.get("stats") or {}),
    }


def _parse_sae_map_spec(
    spec: Optional[Union[str, Mapping[int, Any]]],
    *,
    auto_download: bool = False,
) -> Dict[int, PretrainedSAE]:
    if not spec:
        return {}
    if isinstance(spec, Mapping):
        out: Dict[int, PretrainedSAE] = {}
        for k, v in spec.items():
            l_idx = int(k)
            if isinstance(v, PretrainedSAE):
                out[l_idx] = v
            elif isinstance(v, Mapping):
                out[l_idx] = load_pretrained_sae(
                    path_or_repo=str(v["path"]),
                    layer=int(v.get("layer", l_idx)),
                    filename=v.get("filename"),
                    local_files_only=not auto_download,
                )
            else:
                out[l_idx] = load_pretrained_sae(
                    path_or_repo=str(v),
                    layer=l_idx,
                    local_files_only=not auto_download,
                )
        return out

    raw = str(spec).strip()
    if os.path.isfile(raw):
        with open(raw, "r", encoding="utf-8") as f:
            return _parse_sae_map_spec(json.load(f), auto_download=auto_download)
    if raw.startswith("{"):
        return _parse_sae_map_spec(json.loads(raw), auto_download=auto_download)

    mapping: Dict[int, str] = {}
    for entry in raw.split(","):
        part = entry.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(
                f"Invalid SAE map entry '{part}'. Expected 'layer=path_or_repo' or JSON."
            )
        l_str, p_str = part.split("=", 1)
        mapping[int(l_str.strip())] = p_str.strip()
    return _parse_sae_map_spec(mapping, auto_download=auto_download)


_resolve_book_path = resolve_book_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cartridge v2.3 Direct Book-Grounded Contrastive Cognition Miner (Slot 2)"
    )
    parser.add_argument("--book", required=True, help="Book file path or filename under pipeline/input/")
    parser.add_argument(
        "--language",
        choices=["auto", "zh", "en"],
        default="auto",
        help="Book language ('auto' | 'zh' | 'en', default: auto)",
    )
    parser.add_argument(
        "--config",
        default="pipeline/config.yaml",
        help="Path to pipeline YAML config (default: pipeline/config.yaml)",
    )
    parser.add_argument(
        "--output_dir",
        default="pipeline/output",
        help="Output directory for cognition_pairs.json & cognition_mining_report.json",
    )
    parser.add_argument(
        "--step",
        choices=["extract", "mine", "all"],
        default="all",
        help="Pipeline step ('extract' | 'mine' | 'all', default: all)",
    )
    parser.add_argument("--chunk_chars", type=int, default=4500, help="Chunk size in chars (default: 4500)")
    parser.add_argument("--chunk_overlap", type=int, default=250, help="Chunk overlap in chars (default: 250)")
    parser.add_argument("--max_chunks", type=int, default=None, help="Optional cap on number of chunks")
    parser.add_argument("--max_pairs", type=int, default=100, help="Max pairs to keep (default: 100)")
    parser.add_argument(
        "--cognition_sae_map",
        default=None,
        help="Layer->SAE mapping ('15=path_or_repo,18=path_or_repo' or JSON) required for --step mine/all",
    )
    parser.add_argument("--backend", choices=["auto", "mlx", "torch"], default="auto")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Base model path or HF repo ID")
    parser.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp16", "8bit", "4bit"],
        default="auto",
    )
    parser.add_argument("--entity_terms", default=None, help="Optional comma-separated extra entity terms")
    parser.add_argument("--auto_download", action="store_true", help="Allow HF downloads if uncached")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    pairs_path = os.path.join(args.output_dir, "cognition_pairs.json")
    report_path = os.path.join(args.output_dir, "cognition_mining_report.json")

    extra_entities = (
        [t.strip() for t in str(args.entity_terms).split(",") if t.strip()]
        if args.entity_terms
        else []
    )

    payload: Dict[str, Any]
    if args.step in ("extract", "all"):
        book_path = _resolve_book_path(args.book)
        with open(book_path, "r", encoding="utf-8") as f:
            book_text = f.read()
        cfg = load_pipeline_config(args.config)
        llm_client = LLMClient(cfg.get("llm") or {})
        payload = extract_cognition_pairs_from_book(
            book_text,
            llm_client,
            language=args.language,
            chunk_chars=args.chunk_chars,
            chunk_overlap=args.chunk_overlap,
            max_chunks=args.max_chunks,
            max_pairs=args.max_pairs,
            entity_terms=extra_entities,
        )
        save_cognition_pairs_json(pairs_path, payload, source=book_path)
        logger.info(f"Saved {len(payload['pairs'])} cognition pairs -> {pairs_path}")
    else:
        payload = load_cognition_pairs_json(pairs_path)
        if extra_entities:
            payload["entity_terms"] = _dedup_terms(list(payload.get("entity_terms") or ()) + extra_entities)

    result: Dict[str, Any] = {"pairs_path": pairs_path, "pairs_count": len(payload.get("pairs") or ())}
    if args.step in ("mine", "all"):
        validate_v2_1_precision(args.precision)
        validate_v2_1_precision(args.model)
        sae_map = _parse_sae_map_spec(args.cognition_sae_map, auto_download=args.auto_download)
        if not sae_map:
            raise ValueError("--cognition_sae_map is required when running --step mine or all.")
        backend = create_backend(args.backend, precision=args.precision)
        model, tokenizer = backend.load_model_and_tokenizer(
            args.model, auto_download=args.auto_download
        )
        _, mining_report = mine_cognition_slices_from_pairs(
            backend,
            model,
            tokenizer,
            payload["pairs"],
            sae_map,
            entity_terms=payload.get("entity_terms") or (),
        )
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(mining_report, f, ensure_ascii=False, indent=2)
        result["report_path"] = report_path
        result["report"] = mining_report
        logger.info(f"Saved cognition mining report -> {report_path}")

    return result


__all__ = [
    "build_arg_parser",
    "extract_cognition_pairs_from_book",
    "filter_cognition_pairs",
    "load_cognition_pairs_json",
    "main",
    "mine_cognition_slices_from_pairs",
    "resolve_cognition_language",
    "save_cognition_pairs_json",
]

if __name__ == "__main__":
    main()
