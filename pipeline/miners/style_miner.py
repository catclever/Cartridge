"""
Book-Agnostic, Language-Aware Literary Style Miner (`pipeline/miners/style_miner.py`).

Supports:
  1. Arbitrary book file paths (`os.path.isfile(path)` or `pipeline/input/<filename>`) and
     language-agnostic overlapping chunking via `_chunk_book_text` (no `第X章` lock-in).
  2. Clean, book-agnostic, language-aware (`auto | zh | en`) style sentence selection &
     neutralization prompts using `load_pipeline_config` + `LLMClient` (zero raw YAML key leaks).
  3. Reusable library functions:
     - `mine_style_pairs_from_book(...) -> {"pairs", "entity_terms", "language", "stats"}`
     - `mine_style_slices_from_pairs(...) -> (style_slices_by_layer, report)` routing
       automatically between `mine_pp_msae_style_slice` (`B_delta` when `0 < d_content < d_sae`)
       and `mine_bidirectional_slot_slice(..., role="style", num_neg=0)` (`d_content == 0`).
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

if not __package__:
    _REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from pipeline.runtime.backend_abc import CartridgeBackend
from pipeline.runtime.slices import LayerActivationItem
from pipeline.libs.config_loader import load_pipeline_config
from pipeline.libs.llm_client import (
    LLMClient,
    call_chat_maybe_async,
    parse_llm_json_dict,
    run_coro_sync,
    strip_json_fences,
)
from pipeline.libs.sae_loader import PretrainedSAE
from pipeline.libs.text_utils import (
    chunk_book_text,
    dedup_terms,
    resolve_book_language,
    resolve_book_path,
)
from pipeline.miners.soul_assembler import (
    find_entity_contaminated_features,
    mine_bidirectional_slot_slice,
    mine_pp_msae_style_slice,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("style_miner")

_STYLE_SELECTION_SYSTEM_ZH = (
    "你是一位文学文体学分析专家。请从给定文本片段中筛选最能体现作者独特句法节奏、"
    "修辞质感与叙事腔调的代表性句子，并列出文本中出现的专有名词（人名、地名、书名或特定设定名）。"
    "严格输出 JSON。"
)

_STYLE_SELECTION_USER_ZH = """请阅读以下文本片段，完成两项提取：
1. `selected_sentences`：挑选 3 到 6 句最能体现文本独特表达质感、节奏韵律、句式留白或修辞特色的原句（保持原文，不要改写；优先选择非纯粹动作流水账的句子）。
2. `entity_terms`：提取本片段中出现的专有名词或虚构设定词（人名、地名、作品独有物件等），供后续去专名化黑名单使用。

文本片段：
{text}

严格按以下 JSON 格式输出：
{{
  "selected_sentences": ["原句1", "原句2"],
  "entity_terms": ["专有名词1"]
}}"""

_STYLE_SELECTION_SYSTEM_EN = (
    "You are an expert literary stylistician. Extract representative sentences that best exemplify "
    "the author's distinctive syntactic rhythm, rhetorical texture, and narrative cadence, along with "
    "proper nouns/book-specific entity terms appearing in the excerpt. Output strict JSON only."
)

_STYLE_SELECTION_USER_EN = """Read the following excerpt and extract:
1. `selected_sentences`: 3 to 6 verbatim sentences that best capture the author's distinctive cadence, syntax, imagery rhythm, or rhetorical voice (prefer expressive passages over bare plot narration).
2. `entity_terms`: proper nouns, character names, place names, or lore-specific terms appearing in the excerpt (for entity-contamination blacklisting).

Excerpt:
{text}

Output strict JSON only:
{{
  "selected_sentences": ["verbatim sentence 1", "verbatim sentence 2"],
  "entity_terms": ["ProperNoun1"]
}}"""

_STYLE_NEGATIVE_SYSTEM_ZH = (
    "你是一位语言风格改写专家。请将一句带有文学风格的原句改写为语义等价、长度相近、"
    "但文风完全中性平实的标准现代汉语表达，剥离作者特有的修辞与句法腔调。严格输出 JSON。"
)

_STYLE_NEGATIVE_USER_ZH = """请将下面这句话改写为语域中性、平实直白的同义表达：
- 保留核心意思与话题，长度与原句大致相当；
- 去除诗意修饰、特殊倒装、独白感叹等作者个人文风，改用平铺直叙的日常书面语。

原句：{sentence}

严格按以下 JSON 格式输出：
{{
  "negative": "改写后的中性平实句子",
  "reason": "简短说明剥离了哪些风格特征"
}}"""

_STYLE_NEGATIVE_SYSTEM_EN = (
    "You are an expert stylistic neutralizer. Rewrite a literary sentence into a plain, neutral, "
    "matter-of-fact standard English sentence of comparable length that preserves the literal meaning "
    "while stripping the author's distinctive cadence and rhetorical flourishes. Output strict JSON only."
)

_STYLE_NEGATIVE_USER_EN = """Rewrite the following sentence into plain, neutral, everyday standard English:
- Preserve the literal meaning and topic with comparable length;
- Strip poetic cadence, rhetorical inversion, and idiosyncratic voice into straightforward prose.

Original sentence: {sentence}

Output strict JSON only:
{{
  "negative": "neutral plain rewrite",
  "reason": "brief note on removed stylistic markers"
}}"""


_chunk_book_text = chunk_book_text
_resolve_book_path = resolve_book_path
_strip_json_fences = strip_json_fences
_parse_json_dict = parse_llm_json_dict
_dedup_terms = dedup_terms
_call_chat_maybe_async = call_chat_maybe_async
_run_coro_sync = run_coro_sync


def _trim_seq_prefix(arr: np.ndarray, skip_prefix: int) -> np.ndarray:
    h = np.asarray(arr, dtype=np.float32)
    n_skip = max(0, int(skip_prefix))
    if n_skip > 0 and h.shape[0] > n_skip:
        return h[n_skip:]
    return h


def _extract_pair_texts(pair: Any) -> Optional[Tuple[str, str]]:
    if isinstance(pair, Mapping):
        pos = str(pair.get("positive") or pair.get("pos") or "").strip()
        neg = str(pair.get("negative") or pair.get("neg") or "").strip()
    elif isinstance(pair, (tuple, list)) and len(pair) >= 2:
        pos = str(pair[0] or "").strip()
        neg = str(pair[1] or "").strip()
    else:
        return None
    if not pos or not neg:
        return None
    return pos, neg


async def _mine_style_pairs_async(
    book_text: str,
    llm_client: Any,
    *,
    language: str = "auto",
    chunk_chars: int = 4500,
    chunk_overlap: int = 250,
    max_chunks: Optional[int] = None,
    max_pairs: int = 100,
    concurrency: int = 4,
) -> Dict[str, Any]:
    lang = resolve_book_language(book_text, language)
    chunks = _chunk_book_text(
        book_text,
        chunk_chars=int(chunk_chars),
        chunk_overlap=int(chunk_overlap),
    )
    if max_chunks is not None and int(max_chunks) > 0:
        chunks = chunks[: int(max_chunks)]

    sem = asyncio.Semaphore(max(1, int(concurrency)))
    sys_sel = _STYLE_SELECTION_SYSTEM_ZH if lang == "zh" else _STYLE_SELECTION_SYSTEM_EN
    usr_sel_tmpl = _STYLE_SELECTION_USER_ZH if lang == "zh" else _STYLE_SELECTION_USER_EN

    async def _select_chunk(chunk_text: str) -> Tuple[List[str], List[str]]:
        if not chunk_text.strip():
            return [], []
        async with sem:
            try:
                raw = await _call_chat_maybe_async(
                    llm_client,
                    [
                        {"role": "system", "content": sys_sel},
                        {"role": "user", "content": usr_sel_tmpl.format(text=chunk_text)},
                    ],
                    temperature=0.2,
                    json_mode=True,
                )
                data = _parse_json_dict(raw)
                sents = data.get("selected_sentences") or data.get("sentences") or []
                ents = data.get("entity_terms") or data.get("entities") or []
                return (
                    [str(s).strip() for s in sents if str(s).strip()],
                    [str(e).strip() for e in ents if str(e).strip()],
                )
            except Exception as exc:
                logger.warning(f"Style chunk selection failed: {exc}")
                return [], []

    sel_results = await asyncio.gather(*(_select_chunk(ch) for ch in chunks))

    candidates: List[str] = []
    seen_sents: Set[str] = set()
    raw_entities: List[str] = []
    min_len = 8 if lang == "zh" else 16
    for sents, ents in sel_results:
        raw_entities.extend(ents)
        for s in sents:
            if len(s) >= min_len and s not in seen_sents:
                seen_sents.add(s)
                candidates.append(s)

    target_cap = max(1, int(max_pairs)) if (max_pairs is not None and int(max_pairs) > 0) else len(candidates)
    target_candidates = candidates[:target_cap]

    sys_neg = _STYLE_NEGATIVE_SYSTEM_ZH if lang == "zh" else _STYLE_NEGATIVE_SYSTEM_EN
    usr_neg_tmpl = _STYLE_NEGATIVE_USER_ZH if lang == "zh" else _STYLE_NEGATIVE_USER_EN

    async def _neutralize(sentence: str) -> Optional[Dict[str, str]]:
        async with sem:
            try:
                raw = await _call_chat_maybe_async(
                    llm_client,
                    [
                        {"role": "system", "content": sys_neg},
                        {"role": "user", "content": usr_neg_tmpl.format(sentence=sentence)},
                    ],
                    temperature=0.2,
                    json_mode=True,
                )
                data = _parse_json_dict(raw)
                neg = str(data.get("negative") or data.get("neutral") or data.get("neg") or "").strip()
                if not neg or neg == sentence:
                    return None
                return {
                    "positive": sentence,
                    "negative": neg,
                    "reason": str(data.get("reason", "")).strip(),
                }
            except Exception as exc:
                logger.warning(f"Style neutralization failed for '{sentence[:24]}...': {exc}")
                return None

    neg_results = await asyncio.gather(*(_neutralize(s) for s in target_candidates))
    pairs = [item for item in neg_results if item is not None]
    entity_terms = _dedup_terms(raw_entities)

    return {
        "pairs": pairs,
        "entity_terms": entity_terms,
        "language": lang,
        "stats": {
            "num_chunks": len(chunks),
            "num_candidates": len(candidates),
            "num_targeted": len(target_candidates),
            "num_pairs": len(pairs),
            "num_entity_terms": len(entity_terms),
        },
    }


def mine_style_pairs_from_book(
    book_text: str,
    llm_client: Any,
    *,
    language: str = "auto",
    chunk_chars: int = 4500,
    chunk_overlap: int = 250,
    max_chunks: Optional[int] = None,
    max_pairs: int = 100,
    concurrency: int = 4,
) -> Dict[str, Any]:
    """
    Mine book-grounded contrastive `(positive, negative)` style pairs and entity terms
    from arbitrary `book_text` using `_chunk_book_text` and `llm_client`.
    """
    if llm_client is None:
        raise ValueError("llm_client must be provided for mine_style_pairs_from_book.")
    return _run_coro_sync(
        _mine_style_pairs_async(
            book_text,
            llm_client,
            language=language,
            chunk_chars=chunk_chars,
            chunk_overlap=chunk_overlap,
            max_chunks=max_chunks,
            max_pairs=max_pairs,
            concurrency=concurrency,
        )
    )


def mine_style_slices_from_pairs(
    backend: CartridgeBackend,
    model: Any,
    tokenizer: Any,
    pairs: Sequence[Any],
    sae_by_layer: Mapping[int, PretrainedSAE],
    *,
    entity_terms: Sequence[str] = (),
    layer_roles: Optional[Mapping[int, str]] = None,
    num_features: int = 20,
    band_sigma: float = 1.0,
    min_pos_rate: float = 0.03,
    max_neg_rate: float = 0.25,
    skip_prefix: int = 2,
) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[str, Any]]:
    """
    Extract hidden activations on `backend` for contrastive style `pairs`, blacklist
    entity-contaminated features, and mine per-layer Style SAE slices:
      - Partitioned SAEs (`0 < sae.d_content < sae.d_sae`, e.g. PP-MSAE `B_delta`):
        calls `mine_pp_msae_style_slice`.
      - Full-partition SAEs (`sae.d_content == 0`, e.g. English `Qwen-Scope`):
        calls `mine_bidirectional_slot_slice(..., role="style", num_pos=num_features, num_neg=0, include_sensitivity_G=False)`.
    """
    if not sae_by_layer:
        raise ValueError("sae_by_layer must be non-empty for mine_style_slices_from_pairs.")

    clean_pairs: List[Tuple[str, str]] = []
    for p in pairs:
        extracted = _extract_pair_texts(p)
        if extracted is not None:
            clean_pairs.append(extracted)
    if not clean_pairs:
        raise ValueError("No valid (positive, negative) style pairs provided.")

    pos_texts = [p[0] for p in clean_pairs]
    neg_texts = [p[1] for p in clean_pairs]
    clean_entities = _dedup_terms(entity_terms)
    roles_cfg = {int(k): str(v).strip().lower() for k, v in (layer_roles or {}).items()}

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
            raise ValueError(f"Layer {layer_idx} produced zero valid non-prefix style activations.")

        pos_acts = np.concatenate(pos_seqs, axis=0)
        neg_acts = np.concatenate(neg_seqs, axis=0)

        is_partitioned = 0 < int(sae.d_content) < int(sae.d_sae)
        part_range = (int(sae.d_content), int(sae.d_sae)) if is_partitioned else (0, int(sae.d_sae))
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

        if is_partitioned:
            slice_tensors, rep = mine_pp_msae_style_slice(
                sae,
                pos_acts,
                neg_acts,
                num_features=int(num_features),
                band_sigma=float(band_sigma),
                min_pos_rate=float(min_pos_rate),
                max_neg_rate=float(max_neg_rate),
                forbidden_indices=forbidden,
            )
            rep["miner_path"] = "mine_pp_msae_style_slice"
        else:
            slice_tensors, rep = mine_bidirectional_slot_slice(
                sae,
                pos_acts,
                neg_acts,
                layer=layer_idx,
                role="style",
                num_pos=int(num_features),
                num_neg=0,
                band_sigma=float(band_sigma),
                include_sensitivity_G=False,
                min_pos_rate=float(min_pos_rate),
                max_neg_rate=float(max_neg_rate),
                forbidden_indices=forbidden,
            )
            rep["miner_path"] = "mine_bidirectional_slot_slice"

        rep["layer"] = int(layer_idx)
        rep["layer_role"] = roles_cfg.get(layer_idx, "style")
        rep["entity_terms_checked"] = len(clean_entities)
        rep["blacklisted_count"] = len(forbidden)
        slices_by_layer[layer_idx] = slice_tensors
        layer_reports[str(layer_idx)] = rep

    summary_report: Dict[str, Any] = {
        "slot": "style",
        "num_pairs": len(clean_pairs),
        "layers": sorted(slices_by_layer.keys()),
        "entity_terms": clean_entities,
        "by_layer": layer_reports,
    }
    return slices_by_layer, summary_report


class StyleMiner:
    def __init__(
        self,
        config_path: str = "pipeline/config.yaml",
        *,
        output_dir: str = "pipeline/output",
        language: str = "auto",
        chunk_chars: int = 4500,
        chunk_overlap: int = 250,
        max_chunks: Optional[int] = None,
        max_pairs: int = 100,
        llm_client: Optional[Any] = None,
    ):
        self.config = load_pipeline_config(config_path)
        self.llm = llm_client if llm_client is not None else LLMClient(self.config.get("llm") or {})
        self.output_dir = output_dir
        self.language = language
        self.chunk_chars = int(chunk_chars)
        self.chunk_overlap = int(chunk_overlap)
        self.max_chunks = max_chunks
        self.max_pairs = int(max_pairs)
        os.makedirs(self.output_dir, exist_ok=True)

    async def select_from_chapter(
        self,
        chapter_text: str,
        sem: asyncio.Semaphore,
        *,
        language: str = "zh",
    ) -> list:
        """Ask LLM to select top style sentences from a text chunk."""
        if not chapter_text.strip():
            return []
        sys_prompt = _STYLE_SELECTION_SYSTEM_ZH if language == "zh" else _STYLE_SELECTION_SYSTEM_EN
        usr_tmpl = _STYLE_SELECTION_USER_ZH if language == "zh" else _STYLE_SELECTION_USER_EN
        async with sem:
            try:
                content = await _call_chat_maybe_async(
                    self.llm,
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": usr_tmpl.format(text=chapter_text[:5000])},
                    ],
                    temperature=0.2,
                    json_mode=True,
                )
                data = _parse_json_dict(content)
                return data.get("selected_sentences", [])
            except Exception as exc:
                logger.error(f"Error extracting from chunk: {exc}")
                return []

    async def generate_negative(
        self,
        sentence: str,
        sem: asyncio.Semaphore,
        *,
        language: str = "zh",
    ) -> Optional[dict]:
        """Generate negative sample (neutralized version)."""
        sys_prompt = _STYLE_NEGATIVE_SYSTEM_ZH if language == "zh" else _STYLE_NEGATIVE_SYSTEM_EN
        usr_tmpl = _STYLE_NEGATIVE_USER_ZH if language == "zh" else _STYLE_NEGATIVE_USER_EN
        async with sem:
            try:
                content = await _call_chat_maybe_async(
                    self.llm,
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": usr_tmpl.format(sentence=sentence)},
                    ],
                    temperature=0.2,
                    json_mode=True,
                )
                data = _parse_json_dict(content)
                neg = str(data.get("negative") or data.get("neutral") or "").strip()
                if not neg:
                    return None
                return {
                    "positive": sentence,
                    "negative": neg,
                    "reason": str(data.get("reason", "")).strip(),
                }
            except Exception as exc:
                logger.error(f"Error generating negative for '{sentence[:20]}...': {exc}")
                return None

    async def run_selection(self, filename: str) -> str:
        """Step 1: Select candidates and save to intermediate file."""
        filepath = _resolve_book_path(filename)
        logger.info(f"Loading book: {filepath}")
        with open(filepath, "r", encoding="utf-8") as f:
            raw_text = f.read()

        lang = resolve_book_language(raw_text, self.language)
        chunks = _chunk_book_text(
            raw_text,
            chunk_chars=self.chunk_chars,
            chunk_overlap=self.chunk_overlap,
        )
        if self.max_chunks is not None and int(self.max_chunks) > 0:
            chunks = chunks[: int(self.max_chunks)]

        logger.info(f"Selecting sentences from {len(chunks)} chunks (language={lang})...")
        sem = asyncio.Semaphore(4)
        sys_sel = _STYLE_SELECTION_SYSTEM_ZH if lang == "zh" else _STYLE_SELECTION_SYSTEM_EN
        usr_sel = _STYLE_SELECTION_USER_ZH if lang == "zh" else _STYLE_SELECTION_USER_EN

        async def _sel_with_entities(ch: str) -> Tuple[List[str], List[str]]:
            if not ch.strip():
                return [], []
            async with sem:
                try:
                    raw = await _call_chat_maybe_async(
                        self.llm,
                        [
                            {"role": "system", "content": sys_sel},
                            {"role": "user", "content": usr_sel.format(text=ch)},
                        ],
                        temperature=0.2,
                        json_mode=True,
                    )
                    data = _parse_json_dict(raw)
                    sents = data.get("selected_sentences") or data.get("sentences") or []
                    ents = data.get("entity_terms") or data.get("entities") or []
                    return (
                        [str(s).strip() for s in sents if str(s).strip()],
                        [str(e).strip() for e in ents if str(e).strip()],
                    )
                except Exception as exc:
                    logger.error(f"Error selecting from chunk: {exc}")
                    return [], []

        results = await asyncio.gather(*(_sel_with_entities(ch) for ch in chunks))

        all_candidates: List[str] = []
        seen: Set[str] = set()
        raw_entities: List[str] = []
        min_len = 8 if lang == "zh" else 16
        for sents, ents in results:
            raw_entities.extend(ents)
            for s in sents:
                if len(s) >= min_len and s not in seen:
                    seen.add(s)
                    all_candidates.append(s)

        entity_terms = _dedup_terms(raw_entities)
        base_name = os.path.splitext(os.path.basename(filename))[0]
        content_out_dir = os.path.join(self.output_dir, base_name)
        os.makedirs(content_out_dir, exist_ok=True)
        candidate_file = os.path.join(content_out_dir, "candidates.json")

        with open(candidate_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "source": filepath,
                    "language": lang,
                    "count": len(all_candidates),
                    "candidates": all_candidates,
                    "entity_terms": entity_terms,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        logger.info(f"Selection Complete. Saved {len(all_candidates)} candidates to {candidate_file}")
        return candidate_file

    async def run_generation(self, candidate_file: str) -> str:
        """Step 2: Load candidates and generate negative samples."""
        if not os.path.exists(candidate_file):
            raise FileNotFoundError(f"Candidate file not found: {candidate_file}")

        with open(candidate_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        candidates = data.get("candidates", [])
        source_name = data.get("source", "unknown")
        lang = str(data.get("language") or resolve_book_language("\n".join(candidates[:10]), self.language))
        entity_terms = _dedup_terms(data.get("entity_terms") or [])
        cap = int(self.max_pairs) if (self.max_pairs is not None and int(self.max_pairs) > 0) else len(candidates)
        target_list = candidates[:cap]

        logger.info(f"Generating negative samples for {len(target_list)} sentences (language={lang})...")
        sem_gen = asyncio.Semaphore(5)
        gen_results = await asyncio.gather(
            *(self.generate_negative(s, sem_gen, language=lang) for s in target_list)
        )
        final_data = [x for x in gen_results if x and x.get("negative") and x["negative"] != x["positive"]]

        base_name = os.path.splitext(os.path.basename(source_name))[0]
        content_out_dir = os.path.join(self.output_dir, base_name)
        os.makedirs(content_out_dir, exist_ok=True)
        output_file = os.path.join(content_out_dir, "style_data.json")

        output_data = {
            "meta": {
                "source": source_name,
                "language": lang,
                "count": len(final_data),
                "entity_terms": entity_terms,
            },
            "data": final_data,
        }
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Generation Complete. Saved {len(final_data)} items to {output_file}")
        return output_file

    async def run(self, filename: str, step: str = "all") -> None:
        candidate_file = ""
        if step in ("selection", "all"):
            candidate_file = await self.run_selection(filename)

        if step in ("generation", "all"):
            if step == "generation":
                base_name = os.path.splitext(os.path.basename(filename))[0]
                content_out_dir = os.path.join(self.output_dir, base_name)
                os.makedirs(content_out_dir, exist_ok=True)
                candidate_file = os.path.join(content_out_dir, "candidates.json")
            await self.run_generation(candidate_file)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Book-Agnostic Literary Style Miner")
    parser.add_argument("filename", help="Book file path or filename under pipeline/input/")
    parser.add_argument(
        "--step",
        choices=["selection", "generation", "all"],
        default="all",
        help="Pipeline step to run (default: all)",
    )
    parser.add_argument(
        "--language",
        choices=["auto", "zh", "en"],
        default="auto",
        help="Book language ('auto', 'zh', or 'en', default: auto)",
    )
    parser.add_argument(
        "--config",
        default="pipeline/config.yaml",
        help="Path to pipeline YAML config (default: pipeline/config.yaml)",
    )
    parser.add_argument(
        "--output_dir",
        default="pipeline/output",
        help="Base directory for style mining outputs (default: pipeline/output)",
    )
    parser.add_argument("--chunk_chars", type=int, default=4500, help="Chunk size in chars (default: 4500)")
    parser.add_argument("--chunk_overlap", type=int, default=250, help="Chunk overlap in chars (default: 250)")
    parser.add_argument("--max_chunks", type=int, default=None, help="Optional cap on number of chunks")
    parser.add_argument("--max_pairs", type=int, default=100, help="Maximum style pairs to generate (default: 100)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    miner = StyleMiner(
        args.config,
        output_dir=args.output_dir,
        language=args.language,
        chunk_chars=args.chunk_chars,
        chunk_overlap=args.chunk_overlap,
        max_chunks=args.max_chunks,
        max_pairs=args.max_pairs,
    )
    asyncio.run(miner.run(args.filename, args.step))


__all__ = [
    "StyleMiner",
    "build_arg_parser",
    "main",
    "mine_style_pairs_from_book",
    "mine_style_slices_from_pairs",
    "resolve_book_language",
]

if __name__ == "__main__":
    main()
