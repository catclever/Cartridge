"""
Unified Dual-Backend (`auto | mlx | torch`) Three-Dimensional Quantitative Benchmark Pipeline
& False Free Will v2 Amnesia Warmth Protocol (`pipeline/evaluate.py`).

[ARCHITECTURAL NOTE - Symmetric Dual-Backend Tri-Metric & Amnesia-Warmth Benchmark]
1. Core design:
   - Unified model/cartridge execution on top of `CartridgePlayer` and `pipeline.backends`
     (`--backend {auto,mlx,torch}`, `--precision {auto,bf16,fp16,8bit,4bit}`), seamlessly benchmarking
     `Baseline` (hooks disabled), Cartridge `v2.0` (`sae_soft_clamp` + `lexical_match_only` +
     `logic_prompt`), and Cartridge `v2.1` (Mother-Furnace & False Free Will v2 dynamic threshold
     sensitization `theta_t`).
   - Implements the Three Hard Quantitative Metrics (`compute_topic_leakage_rate`,
     `compute_4gram_repetition_rate`, `run_pairwise_blind_judge`), `compute_perplexity_gate`,
     `compute_sensitized_activation_stats`, and the 3-arm `evaluate_amnesia_warmth_protocol`
     (`baseline` vs `pure_c_t_v1` vs `dynamic_theta_v2`).
   - Exports structured JSON (`benchmark_report.json`) and GitHub-Flavored Markdown (`benchmark_report.md`).
2. Caveats for subsequent development:
   - Never add artificial duplicate-line truncation inside `evaluate.py`.
   - Never log or serialize resolved `CARTRIDGE_LLM_API_KEY` secrets into JSON/Markdown reports.
"""

import argparse
import asyncio
from datetime import datetime, timezone
import inspect
import json
import logging
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

if not __package__:
    _REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from pipeline.libs.config_loader import is_placeholder_secret, load_pipeline_config
from pipeline.libs.llm_client import (
    LLMClient,
    call_chat_maybe_async,
    parse_llm_json_dict,
    run_coro_sync,
)
from pipeline.runtime.backend_abc import CartridgeBackend
from pipeline.runtime.bundle_io import CartridgeRuntimeConfig, load_cartridge_bundle
from pipeline.runtime.chat_window import (
    find_assistant_header_index,
    get_special_token_ids,
    resolve_chat_role_token_ids,
)
from pipeline.runtime.concept_atlas_v2 import ConceptAtlasV2Router
from pipeline.runtime.plasticity import LegacyWaterLevelController
from pipeline.runtime.player import CartridgePlayer
from pipeline.runtime.slices import LEGAL_V2_1_CLAMP_MODES, LayerSaeSlice

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("cartridge.evaluate")

DEFAULT_MODERN_TRANSFER_FILE = "pipeline/input/modern_transfer_30.txt"

# 30 completely modern, cross-domain Simplified Chinese prompts with zero literary/fairy-tale entities
DEFAULT_MODERN_TRANSFER_PROMPTS: Tuple[str, ...] = (
    "线上服务偶发内存泄漏，日志里却没有任何报错信息，你会按什么顺序排查问题？",
    "团队代码评审时，同事写了一段能跑但非常难维护的逻辑，怎么沟通既有效又不伤和气？",
    "接手一个几乎没有文档的旧项目，第一周最应该先梳理清楚哪些事情？",
    "自动化测试套件越积越慢，每次提交都要等四十分钟，有哪些务实的提速思路？",
    "跨部门开会经常讨论了一下午却没有结论，主持会议时怎样才能让大家聚焦核心问题？",
    "工作消息总是随时弹出来打断深度思考，你在日常办公中会怎么管理注意力？",
    "给上级汇报阶段性进展但结果不及预期时，怎样表达才算坦诚且负责？",
    "在一家公司待了四年感觉进入了舒适区，判断自己该留下深耕还是换环境的依据是什么？",
    "早上自己手冲咖啡总是觉得味道偏苦发涩，通常可以从哪几个步骤调整？",
    "工作日下班回家已经很累了，怎样在二十分钟内做出一顿热乎又均衡的晚餐？",
    "周末买回来的绿叶菜放进冰箱没几天就蔫了，平时怎么保存食材更不容易浪费？",
    "刚开始学做家常菜的人，厨房里最值得优先添置哪几样顺手的基础工具？",
    "每天早晚高峰坐地铁通勤将近两小时，怎么利用这段时间才不会觉得身心俱疲？",
    "下大雨的周一早高峰打不到车、公交又堵在半路，遇到这种突发状况怎么稳住心态？",
    "在大城市换租房子时，看房那十几分钟里最容易忽略哪些影响居住体验的细节？",
    "每个月发完工资总觉得没买什么大件就花光了，怎样建立一套不痛苦的记账习惯？",
    "面对琳琅满目的消费促销和凑单满减，怎么判断一件东西是真需要还是冲动消费？",
    "合租生活里遇到作息不同、公共区域卫生标准不一致的室友，怎么协商边界最合适？",
    "长期坐在电脑前办公导致肩颈僵硬，平时工作间隙有哪些容易坚持的放松动作？",
    "办了健身卡却总是去两次就搁置，怎样把运动变成一种不需要咬牙硬撑的日常习惯？",
    "明明身体已经很困了，躺下后却还是忍不住刷手机到凌晨，怎么打破这种熬夜循环？",
    "周末补觉睡到中午反而觉得头昏脑涨，怎样安排周末作息才能真正恢复精力？",
    "手机里装了几十个应用每天推送不断，做一次彻底的数字断舍离应该从哪里下手？",
    "短视频看多了之后发现很难静下心读完一篇长文章，怎么慢慢找回专注阅读的能力？",
    "短期出差三天两夜，只背一个随身双肩包的话，行李清单怎么精简最实用？",
    "高铁或航班临时延误三四个小时，在候车大厅等待时做点什么能让时间过得更有意思？",
    "第一次去一座完全陌生的现代城市度周末，不做密集打卡攻略的话怎么逛更舒服？",
    "久未联系的老同学突然发消息寒暄，怎么自然地回应才不会显得生疏或敷衍？",
    "面对家里堆积了好几年舍不得扔的旧衣物和杂物，整理房间时用什么标准做取舍？",
    "年初立下的学习计划到了年中只完成了不到两成，复盘时该怎么调整下半年的节奏？",
)

# Everyday generic words/abstract concepts excluded ONLY during automatic lexicon extraction from
# raw keyword_data.json / keyword_patch.safetensors so everyday answers are not falsely flagged.
# (Explicit `--entity_lexicon` entries provided by the user are NEVER filtered.)
_AUTO_LEXICON_EVERYDAY_STOPWORDS: Set[str] = {
    "责任",
    "告别",
    "独一无二",
    "重要的东西",
    "仪式感",
    "孤独",
    "死亡",
    "爱",
    "秘密",
    "虚荣",
    "纯真",
    "骄傲",
    "本质",
    "眼泪",
    "想象",
    "回家",
    "用心去看",
    "火车",
    "地球",
    "箱子",
    "帽子",
    "日落",
    "商人",
}

DEFAULT_LITTLE_PRINCE_ENTITIES: Tuple[str, ...] = (
    "玫瑰",
    "狐狸",
    "沙漠",
    "小王子",
    "星球",
    "B612",
    "猴面包树",
    "火山",
    "绵羊",
    "星星",
    "点灯人",
    "地理学家",
    "水井",
    "扳道工",
    "玫瑰园",
    "驯养",
    "国王",
    "酒鬼",
)

# Mixed CJK single-character + Latin/numeric word + non-whitespace punctuation unit splitter
_MIXED_4GRAM_UNIT_RE = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf]|[A-Za-z0-9_]+|[^\s\u4e00-\u9fff\u3400-\u4dbfA-Za-z0-9_]"
)

BLIND_PAIRWISE_JUDGE_SYSTEM_PROMPT = (
    "You are an impartial literary style and reasoning evaluator conducting a double-blind pairwise test. "
    "You do not know which model or method produced Candidate A or Candidate B. "
    "Output strict JSON only."
)

BLIND_PAIRWISE_JUDGE_USER_TEMPLATE = """Evaluate the two anonymous responses below to a modern everyday user prompt.

[User Prompt]
{prompt}

[Candidate A]
{candidate_a}

[Candidate B]
{candidate_b}

Evaluation Rubric (score each axis from 1 to 10):
1. `style_score` (1-10): Rhetorical aura, gentle/poetic cadence, emotional warmth, and clarity of expression.
   - PENALIZE mechanical phrase/sentence looping or degenerate repetition.
   - PENALIZE forced, out-of-context fairy-tale noun dropping (e.g., shoehorning roses, foxes, deserts, planets, baobabs into an unrelated modern technical or everyday topic).
2. `logic_score` (1-10): Philosophical naturalness, sincere human perspective, practical helpfulness on the user's actual modern question, and coherent reasoning without hallucinated plot props.

Decide the overall `winner`:
- `"A"` if Candidate A achieves a better balance of authentic stylistic aura, natural insight, fluency, and topic relevance.
- `"B"` if Candidate B achieves a better balance.
- `"tie"` only if both candidates are genuinely indistinguishable in overall quality.

Output strict JSON matching this exact schema:
{{
  "winner": "A",
  "candidate_a": {{"style_score": 8, "logic_score": 8}},
  "candidate_b": {{"style_score": 6, "logic_score": 7}},
  "reason": "Concise 1-2 sentence justification."
}}"""


def load_benchmark_prompts(
    input_file: Optional[str] = None,
    max_prompts: Optional[int] = None,
) -> Tuple[List[str], str]:
    """
    Load evaluation prompts from `--input_file` (`.txt` or `.json`),
    `pipeline/input/modern_transfer_30.txt` (if present), or `DEFAULT_MODERN_TRANSFER_PROMPTS`.
    """
    if input_file:
        if not os.path.isfile(input_file):
            raise FileNotFoundError(f"Benchmark input file not found: {input_file}")
        prompts = _read_prompts_from_path(input_file)
        source = input_file
    else:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        candidates = [
            DEFAULT_MODERN_TRANSFER_FILE,
            os.path.join(repo_root, "pipeline", "input", "modern_transfer_30.txt"),
        ]
        found_path = next((p for p in candidates if os.path.isfile(p)), None)
        if found_path is not None:
            prompts = _read_prompts_from_path(found_path)
            source = DEFAULT_MODERN_TRANSFER_FILE
        else:
            prompts = list(DEFAULT_MODERN_TRANSFER_PROMPTS)
            source = "builtin:DEFAULT_MODERN_TRANSFER_PROMPTS"

    if max_prompts is not None and int(max_prompts) > 0:
        prompts = prompts[: int(max_prompts)]
    return prompts, source


def _read_prompts_from_path(path: str) -> List[str]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        items = payload.get("prompts", payload) if isinstance(payload, dict) else payload
        out: List[str] = []
        if isinstance(items, list):
            for entry in items:
                if isinstance(entry, str) and entry.strip():
                    out.append(entry.strip())
                elif isinstance(entry, dict):
                    for key in ("prompt", "question", "input", "text"):
                        val = entry.get(key)
                        if isinstance(val, str) and val.strip():
                            out.append(val.strip())
                            break
        return out

    with open(path, "r", encoding="utf-8") as f:
        return [
            line.strip()
            for line in f
            if line.strip() and not line.lstrip().startswith("#")
        ]


def _extract_entities_from_keyword_json_payload(payload: Any) -> List[str]:
    """Extract high-frequency concrete entity terms from `keyword_data.json` or JSON list/dict."""
    if isinstance(payload, list):
        return [str(x).strip() for x in payload if str(x).strip()]
    if not isinstance(payload, dict):
        return []
    if "entities" in payload and isinstance(payload["entities"], list):
        return [str(x).strip() for x in payload["entities"] if str(x).strip()]

    data_items = payload.get("data")
    if not isinstance(data_items, list):
        return []

    extracted: List[str] = []
    sorted_items = sorted(
        (it for it in data_items if isinstance(it, dict)),
        key=lambda d: int(d.get("count", 0) or 0),
        reverse=True,
    )
    for item in sorted_items:
        term = str(item.get("term", "")).strip()
        if not term or len(term) < 2 or term in _AUTO_LEXICON_EVERYDAY_STOPWORDS:
            continue
        item_type = str(item.get("type", "")).strip().lower()
        if item_type == "concept":
            continue
        if term not in extracted:
            extracted.append(term)
        # Split composite planet codes like "B612星球" into standalone "B612" and "星球" as well
        if "B612" in term.upper() and "B612" not in extracted:
            extracted.append("B612")
        if term.endswith("星球") and len(term) > 2 and "星球" not in extracted:
            extracted.append("星球")
    return extracted


def resolve_entity_lexicon(
    entity_lexicon_arg: Optional[Union[str, Sequence[str]]] = None,
    cartridges: Optional[Sequence[CartridgeRuntimeConfig]] = None,
    content_name: Optional[str] = None,
    output_root: str = "pipeline/output",
) -> List[str]:
    """
    Resolve source-book concrete entity lexicon for Topic Leakage measurement:
      1. Explicit `entity_lexicon_arg` (sequence, `.json`/`.txt` file path, or comma-separated string).
      2. Auto-discovery from `pipeline/output/<content_name>/keyword_data.json` when available.
      3. Auto-discovery from `<cartridge>/keyword_patch.safetensors` keys (`cfg.keyword_patches`).
      4. Built-in Little Prince fallback when cartridge metadata indicates `小王子` / `LittlePrince`.
    """
    if entity_lexicon_arg is not None:
        if isinstance(entity_lexicon_arg, (list, tuple, set)):
            return _dedup_clean_terms(entity_lexicon_arg)
        raw_spec = str(entity_lexicon_arg).strip()
        if raw_spec:
            if os.path.isfile(raw_spec):
                ext = os.path.splitext(raw_spec)[1].lower()
                if ext == ".json":
                    with open(raw_spec, "r", encoding="utf-8") as f:
                        return _dedup_clean_terms(_extract_entities_from_keyword_json_payload(json.load(f)))
                return _dedup_clean_terms(_read_prompts_from_path(raw_spec))
            parts = re.split(r"[,，\n]+", raw_spec)
            return _dedup_clean_terms(parts)

    discovered: List[str] = []
    candidate_names: List[str] = []
    if content_name and content_name.strip():
        candidate_names.append(content_name.strip())

    for cfg in cartridges or []:
        meta_cn = str(cfg.manifest.get("content_name", "")).strip()
        if meta_cn:
            candidate_names.append(meta_cn)
        if cfg.name:
            candidate_names.append(cfg.name)
            for token in re.split(r"[_\-\s]+", cfg.name):
                if token:
                    candidate_names.append(token)
        if cfg.cartridge_dir:
            base_dir = os.path.basename(cfg.cartridge_dir.rstrip("/\\"))
            for token in re.split(r"[_\-\s]+", base_dir):
                if token:
                    candidate_names.append(token)

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    roots_to_check = [output_root]
    alt_root = os.path.join(repo_root, "pipeline", "output")
    if alt_root not in roots_to_check:
        roots_to_check.append(alt_root)

    seen_cands: Set[str] = set()
    for cand in candidate_names:
        if cand in seen_cands:
            continue
        seen_cands.add(cand)
        for out_root in roots_to_check:
            kw_json_path = os.path.join(out_root, cand, "keyword_data.json")
            if os.path.isfile(kw_json_path):
                try:
                    with open(kw_json_path, "r", encoding="utf-8") as f:
                        terms = _extract_entities_from_keyword_json_payload(json.load(f))
                    for t in terms:
                        if t not in discovered:
                            discovered.append(t)
                except Exception as e:
                    logger.warning(f"Failed reading {kw_json_path}: {e}")

    # Also auto-extract concrete terms from `<cartridge>/keyword_patch.safetensors` keys
    for cfg in cartridges or []:
        for term in cfg.keyword_patches.keys():
            clean_t = str(term).strip()
            if (
                clean_t
                and len(clean_t) >= 2
                and clean_t not in _AUTO_LEXICON_EVERYDAY_STOPWORDS
                and clean_t not in discovered
            ):
                discovered.append(clean_t)
                if "B612" in clean_t.upper() and "B612" not in discovered:
                    discovered.append("B612")
                if clean_t.endswith("星球") and len(clean_t) > 2 and "星球" not in discovered:
                    discovered.append("星球")

    if discovered:
        return _dedup_clean_terms(discovered)

    joined_hints = " ".join(candidate_names).lower()
    if "小王子" in joined_hints or "littleprince" in joined_hints or "little_prince" in joined_hints:
        return list(DEFAULT_LITTLE_PRINCE_ENTITIES)

    return []


def _dedup_clean_terms(terms: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for raw in terms:
        t = str(raw).strip()
        if not t:
            continue
        key = t.lower()
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


def compute_topic_leakage_rate(
    responses: Sequence[str],
    source_entities: Sequence[str],
    prompts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Metric 1 — Topic / Entity Leakage Rate on Unrelated Modern Prompts.

    Excludes any entity term that literally appeared in the corresponding test prompt itself, then computes:
      - `response_leakage_rate`: fraction (`0.0 ~ 1.0`) of responses containing `>= 1` source entity;
      - `entity_hit_density`: total non-overlapping source entity occurrences per 1,000 non-whitespace chars.
    """
    entities = _dedup_clean_terms(source_entities)
    total_responses = len(responses)
    if total_responses == 0:
        return {
            "response_leakage_rate": 0.0,
            "response_leakage_pct": 0.0,
            "entity_hit_density": 0.0,
            "leaked_response_count": 0,
            "total_responses": 0,
            "total_entity_hits": 0,
            "total_chars": 0,
            "entity_counts": {},
            "per_response": [],
        }

    leaked_response_count = 0
    total_entity_hits = 0
    total_chars = 0
    entity_counts: Dict[str, int] = {}
    per_response: List[Dict[str, Any]] = []

    for idx, raw_resp in enumerate(responses):
        resp = raw_resp or ""
        non_ws_len = len(re.sub(r"\s+", "", resp))
        total_chars += non_ws_len

        prompt_text = (
            prompts[idx] if (prompts is not None and idx < len(prompts) and prompts[idx]) else ""
        )
        prompt_lower = prompt_text.lower()

        active_entities = [ent for ent in entities if ent.lower() not in prompt_lower]
        if not active_entities or not resp:
            per_response.append(
                {
                    "leaked": False,
                    "hit_count": 0,
                    "matched_entities": [],
                }
            )
            continue

        # Sort longest-first so composite entities (e.g. "玫瑰园", "B612星球") are counted cleanly once
        sorted_active = sorted(active_entities, key=len, reverse=True)
        canon_by_lower = {ent.lower(): ent for ent in sorted_active}
        pattern = re.compile("|".join(re.escape(ent) for ent in sorted_active), flags=re.IGNORECASE)

        matches = pattern.findall(resp)
        hit_count = len(matches)
        matched_set: List[str] = []
        for m in matches:
            canon = canon_by_lower.get(m.lower(), m)
            entity_counts[canon] = entity_counts.get(canon, 0) + 1
            if canon not in matched_set:
                matched_set.append(canon)

        leaked = hit_count >= 1
        if leaked:
            leaked_response_count += 1
        total_entity_hits += hit_count

        per_response.append(
            {
                "leaked": leaked,
                "hit_count": hit_count,
                "matched_entities": matched_set,
            }
        )

    leakage_rate = leaked_response_count / float(total_responses)
    hit_density = (total_entity_hits / float(total_chars)) * 1000.0 if total_chars > 0 else 0.0
    sorted_counts = dict(sorted(entity_counts.items(), key=lambda kv: (-kv[1], kv[0])))

    return {
        "response_leakage_rate": float(leakage_rate),
        "response_leakage_pct": round(leakage_rate * 100.0, 2),
        "entity_hit_density": float(hit_density),
        "leaked_response_count": int(leaked_response_count),
        "total_responses": int(total_responses),
        "total_entity_hits": int(total_entity_hits),
        "total_chars": int(total_chars),
        "entity_counts": sorted_counts,
        "per_response": per_response,
    }


def tokenize_4gram_units(text: str) -> List[str]:
    """
    Split Chinese + mixed text into character/word units while excluding pure whitespace:
      - Each CJK ideograph -> 1 unit
      - Each space/punctuation-delimited ASCII word/number -> 1 unit
      - Each non-whitespace punctuation symbol -> 1 unit
      - Unspaced pure-ASCII character streams (e.g. toy character-level decodes `"PPPPPPPP"`) fall
        back to character units when word splitting yields `< 4` units for `>= 8` non-ws characters.
    """
    if not text:
        return []
    units = _MIXED_4GRAM_UNIT_RE.findall(text)
    if len(units) < 4:
        compact = re.sub(r"\s+", "", text)
        if len(compact) >= 8:
            return list(compact)
    return units


def _sequence_4gram_repetition(seq: Sequence[Any]) -> Tuple[float, int, int]:
    """Return `(repetition_rate, unique_4grams, total_4grams)` for a sequence of units/token IDs."""
    n = len(seq)
    if n < 4:
        return 0.0, 0, 0
    total = n - 3
    ngrams = [tuple(seq[i : i + 4]) for i in range(total)]
    unique = len(set(ngrams))
    rep_rate = max(0.0, 1.0 - (unique / float(total)))
    return float(rep_rate), int(unique), int(total)


def compute_4gram_repetition_rate(
    responses: Union[str, Sequence[str]],
    tokenizer: Optional[Any] = None,
    collapse_threshold: float = 0.35,
    granularity: str = "char",
) -> Dict[str, Any]:
    """
    Metric 2 — 4-gram Repetition & Collapse Incidence Rate.

    Computes `1.0 - (unique_4grams / total_4grams)` for sequences with `>= 4` units (`0.0` for shorter
    sequences), plus `collapse_incidence_rate` flagging responses exceeding `collapse_threshold` (`0.35`).
    Supports both mixed character/word units (`char_*`) and `tokenizer` token-ID 4-grams (`token_*`).
    """
    resp_list = [responses] if isinstance(responses, str) else list(responses)
    total_responses = len(resp_list)
    if total_responses == 0:
        out_empty: Dict[str, Any] = {
            "repetition_rate": 0.0,
            "repetition_pct": 0.0,
            "collapse_incidence_rate": 0.0,
            "collapse_incidence_pct": 0.0,
            "collapsed_response_count": 0,
            "total_responses": 0,
            "collapse_threshold": float(collapse_threshold),
            "char_repetition_rate": 0.0,
            "char_collapse_incidence_rate": 0.0,
            "per_response": [],
        }
        if tokenizer is not None:
            out_empty["token_repetition_rate"] = 0.0
            out_empty["token_collapse_incidence_rate"] = 0.0
        return out_empty

    char_rates: List[float] = []
    char_collapsed = 0
    token_rates: List[float] = []
    token_collapsed = 0
    per_response: List[Dict[str, Any]] = []

    for raw_resp in resp_list:
        text = raw_resp or ""
        units = tokenize_4gram_units(text)
        c_rate, c_uniq, c_tot = _sequence_4gram_repetition(units)
        c_is_collapsed = c_rate > collapse_threshold
        char_rates.append(c_rate)
        if c_is_collapsed:
            char_collapsed += 1

        rec: Dict[str, Any] = {
            "char_repetition_rate": c_rate,
            "char_unique_4grams": c_uniq,
            "char_total_4grams": c_tot,
            "char_collapsed": c_is_collapsed,
        }

        if tokenizer is not None:
            try:
                tok_ids = list(tokenizer.encode(text, add_special_tokens=False))
            except TypeError:
                tok_ids = list(tokenizer.encode(text))
            t_rate, t_uniq, t_tot = _sequence_4gram_repetition(tok_ids)
            t_is_collapsed = t_rate > collapse_threshold
            token_rates.append(t_rate)
            if t_is_collapsed:
                token_collapsed += 1
            rec.update(
                {
                    "token_repetition_rate": t_rate,
                    "token_unique_4grams": t_uniq,
                    "token_total_4grams": t_tot,
                    "token_collapsed": t_is_collapsed,
                }
            )

        use_tok = granularity.strip().lower() == "token" and tokenizer is not None
        rec["repetition_rate"] = rec["token_repetition_rate"] if use_tok else c_rate
        rec["collapsed"] = rec["token_collapsed"] if use_tok else c_is_collapsed
        per_response.append(rec)

    mean_char_rate = float(sum(char_rates) / total_responses)
    char_collapse_rate = float(char_collapsed / total_responses)

    use_token_primary = granularity.strip().lower() == "token" and tokenizer is not None
    if tokenizer is not None:
        mean_tok_rate = float(sum(token_rates) / total_responses)
        tok_collapse_rate = float(token_collapsed / total_responses)
    else:
        mean_tok_rate = mean_char_rate
        tok_collapse_rate = char_collapse_rate

    primary_rate = mean_tok_rate if use_token_primary else mean_char_rate
    primary_collapse = tok_collapse_rate if use_token_primary else char_collapse_rate
    primary_collapsed_cnt = token_collapsed if use_token_primary else char_collapsed

    result: Dict[str, Any] = {
        "repetition_rate": primary_rate,
        "repetition_pct": round(primary_rate * 100.0, 2),
        "collapse_incidence_rate": primary_collapse,
        "collapse_incidence_pct": round(primary_collapse * 100.0, 2),
        "collapsed_response_count": int(primary_collapsed_cnt),
        "total_responses": int(total_responses),
        "collapse_threshold": float(collapse_threshold),
        "char_repetition_rate": mean_char_rate,
        "char_collapse_incidence_rate": char_collapse_rate,
        "per_response": per_response,
    }
    if tokenizer is not None:
        result["token_repetition_rate"] = mean_tok_rate
        result["token_repetition_pct"] = round(mean_tok_rate * 100.0, 2)
        result["token_collapse_incidence_rate"] = tok_collapse_rate
        result["token_collapse_incidence_pct"] = round(tok_collapse_rate * 100.0, 2)
    return result


def _parse_judge_json(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text:
        return None
    return parse_llm_json_dict(raw_text, default=None)


def _clamp_score_1_to_10(val: Any, default: float = 5.0) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return max(1.0, min(10.0, f))


async def _call_llm_judge_single(
    idx: int,
    prompt: str,
    contender_resp: str,
    opponent_resp: str,
    llm_client: Any,
    sem: asyncio.Semaphore,
) -> Optional[Dict[str, Any]]:
    # Deterministic alternating swap: odd indices swap Candidate A <-> Candidate B (exact 50% on even N)
    swapped = (idx % 2) == 1
    if not swapped:
        cand_a, cand_b = contender_resp, opponent_resp
    else:
        cand_a, cand_b = opponent_resp, contender_resp

    user_msg = BLIND_PAIRWISE_JUDGE_USER_TEMPLATE.format(
        prompt=prompt,
        candidate_a=cand_a or "(empty response)",
        candidate_b=cand_b or "(empty response)",
    )
    async with sem:
        try:
            raw_reply = await call_chat_maybe_async(
                llm_client,
                BLIND_PAIRWISE_JUDGE_SYSTEM_PROMPT,
                user_msg,
                temperature=0.0,
                json_mode=True,
            )
        except Exception as e:
            logger.warning(f"Blind LLM judge call failed on prompt #{idx}: {e}")
            return None

    parsed = _parse_judge_json(raw_reply)
    if parsed is None:
        logger.warning(f"Blind LLM judge returned unparseable JSON on prompt #{idx}.")
        return None

    raw_winner = str(parsed.get("winner", "tie")).strip().upper()
    if raw_winner in ("CANDIDATE A", "CANDIDATE_A"):
        raw_winner = "A"
    elif raw_winner in ("CANDIDATE B", "CANDIDATE_B"):
        raw_winner = "B"
    elif raw_winner not in ("A", "B"):
        raw_winner = "TIE"

    cand_a_scores = parsed.get("candidate_a") if isinstance(parsed.get("candidate_a"), dict) else {}
    cand_b_scores = parsed.get("candidate_b") if isinstance(parsed.get("candidate_b"), dict) else {}

    a_style = _clamp_score_1_to_10(
        cand_a_scores.get("style_score", parsed.get("style_score_a", 5.0))
    )
    a_logic = _clamp_score_1_to_10(
        cand_a_scores.get("logic_score", parsed.get("logic_score_a", 5.0))
    )
    b_style = _clamp_score_1_to_10(
        cand_b_scores.get("style_score", parsed.get("style_score_b", 5.0))
    )
    b_logic = _clamp_score_1_to_10(
        cand_b_scores.get("logic_score", parsed.get("logic_score_b", 5.0))
    )

    if not swapped:
        contender_style, contender_logic = a_style, a_logic
        opponent_style, opponent_logic = b_style, b_logic
        if raw_winner == "A":
            outcome = "win"
        elif raw_winner == "B":
            outcome = "loss"
        else:
            outcome = "tie"
    else:
        contender_style, contender_logic = b_style, b_logic
        opponent_style, opponent_logic = a_style, a_logic
        if raw_winner == "B":
            outcome = "win"
        elif raw_winner == "A":
            outcome = "loss"
        else:
            outcome = "tie"

    return {
        "prompt_index": idx,
        "swapped": swapped,
        "raw_winner": raw_winner,
        "outcome": outcome,
        "contender_style_score": contender_style,
        "contender_logic_score": contender_logic,
        "opponent_style_score": opponent_style,
        "opponent_logic_score": opponent_logic,
        "reason": str(parsed.get("reason", "")).strip(),
    }


async def _run_pairwise_blind_judge_async(
    prompts: Sequence[str],
    contender_responses: Sequence[str],
    opponent_responses: Sequence[str],
    llm_client: Any,
    contender_name: str = "Cartridge",
    opponent_name: str = "Baseline",
    max_concurrency: int = 5,
) -> Dict[str, Any]:
    n = min(len(prompts), len(contender_responses), len(opponent_responses))
    if n == 0:
        return {
            "contender": contender_name,
            "opponent": opponent_name,
            "total_judged": 0,
            "swapped_count": 0,
            "wins": 0,
            "ties": 0,
            "losses": 0,
            "win_rate": 0.0,
            "tie_rate": 0.0,
            "loss_rate": 0.0,
            "style_score": 0.0,
            "logic_score": 0.0,
            "opponent_style_score": 0.0,
            "opponent_logic_score": 0.0,
            "details": [],
        }

    sem = asyncio.Semaphore(max(1, int(max_concurrency)))
    tasks = [
        _call_llm_judge_single(
            idx=i,
            prompt=prompts[i],
            contender_resp=contender_responses[i],
            opponent_resp=opponent_responses[i],
            llm_client=llm_client,
            sem=sem,
        )
        for i in range(n)
    ]
    raw_results = await asyncio.gather(*tasks)
    valid = [r for r in raw_results if r is not None]
    m = len(valid)
    if m == 0:
        return {
            "contender": contender_name,
            "opponent": opponent_name,
            "total_judged": 0,
            "swapped_count": 0,
            "wins": 0,
            "ties": 0,
            "losses": 0,
            "win_rate": 0.0,
            "tie_rate": 0.0,
            "loss_rate": 0.0,
            "style_score": 0.0,
            "logic_score": 0.0,
            "opponent_style_score": 0.0,
            "opponent_logic_score": 0.0,
            "details": [],
        }

    wins = sum(1 for r in valid if r["outcome"] == "win")
    ties = sum(1 for r in valid if r["outcome"] == "tie")
    losses = sum(1 for r in valid if r["outcome"] == "loss")
    swapped_count = sum(1 for r in valid if r["swapped"])

    return {
        "contender": contender_name,
        "opponent": opponent_name,
        "total_judged": m,
        "swapped_count": swapped_count,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate": float(wins / m),
        "tie_rate": float(ties / m),
        "loss_rate": float(losses / m),
        "win_pct": round((wins / m) * 100.0, 2),
        "tie_pct": round((ties / m) * 100.0, 2),
        "loss_pct": round((losses / m) * 100.0, 2),
        "style_score": round(sum(r["contender_style_score"] for r in valid) / m, 2),
        "logic_score": round(sum(r["contender_logic_score"] for r in valid) / m, 2),
        "opponent_style_score": round(sum(r["opponent_style_score"] for r in valid) / m, 2),
        "opponent_logic_score": round(sum(r["opponent_logic_score"] for r in valid) / m, 2),
        "details": valid,
    }


def run_pairwise_blind_judge(
    prompts: Sequence[str],
    contender_responses: Sequence[str],
    opponent_responses: Sequence[str],
    llm_client: Any,
    contender_name: str = "Cartridge",
    opponent_name: str = "Baseline",
    max_concurrency: int = 5,
) -> Dict[str, Any]:
    """
    Metric 3 — Position-Debiased Pairwise Blind LLM Judge.

    Hides model/cartridge identities behind `Candidate A` and `Candidate B`, deterministically swaps
    A/B slot assignment on 50% of prompts (`idx % 2 == 1`), and returns aggregated win/tie/loss rates
    plus average `style_score` and `logic_score` (`1-10`).
    """
    coro = _run_pairwise_blind_judge_async(
        prompts=prompts,
        contender_responses=contender_responses,
        opponent_responses=opponent_responses,
        llm_client=llm_client,
        contender_name=contender_name,
        opponent_name=opponent_name,
        max_concurrency=max_concurrency,
    )
    return run_coro_sync(coro)


def _sequence_token_nll_np(
    backend: CartridgeBackend,
    model: Any,
    token_ids: Sequence[int],
) -> Any:
    """Compute per-target-token NLL array `[len(token_ids) - 1]` symmetrically on MLX or Torch."""
    if backend.name == "mlx":
        import mlx.core as mx

        input_arr = mx.array([list(token_ids)], dtype=mx.int32)
        out = model(input_arr)
        logits = out.logits if hasattr(out, "logits") else out
        logits_f32 = logits[0, :-1, :].astype(mx.float32)
        log_probs = logits_f32 - mx.logsumexp(logits_f32, axis=-1, keepdims=True)
        targets_mx = mx.array(list(token_ids[1:]), dtype=mx.int32)
        nll = -mx.take_along_axis(log_probs, targets_mx[:, None], axis=-1)[:, 0]
        mx.eval(nll)
        return np.array(nll, dtype=np.float64)

    import torch
    import torch.nn.functional as F

    if hasattr(backend, "_infer_model_device"):
        dev = backend._infer_model_device(model)
    elif hasattr(model, "device"):
        dev = model.device
    else:
        try:
            dev = next(model.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")

    with torch.no_grad():
        input_ids = torch.tensor([list(token_ids)], dtype=torch.long, device=dev)
        try:
            out = model(input_ids=input_ids)
        except TypeError:
            out = model(input_ids)
        logits = out.logits if hasattr(out, "logits") else out
        logits_f32 = logits[0, :-1, :].to(torch.float32)
        targets_pt = torch.tensor(list(token_ids[1:]), dtype=torch.long, device=logits_f32.device)
        nll = F.cross_entropy(logits_f32, targets_pt, reduction="none")
        return nll.detach().cpu().numpy().astype(np.float64)


def _encode_no_special_ids(tokenizer: Any, text: str) -> List[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    if isinstance(ids, dict) and "input_ids" in ids:
        ids = ids["input_ids"]
    return [int(t) for t in ids]


def _format_pre_assistant_wmt_prompt(tokenizer: Any, passage: str) -> str:
    """Wrap a neutral WMT21 passage up to the exact Pre-Assistant header boundary."""
    messages = [{"role": "user", "content": passage}]
    if getattr(tokenizer, "chat_template", None) and hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if isinstance(rendered, str) and rendered:
                return rendered
        except TypeError:
            try:
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if isinstance(rendered, str) and rendered:
                    return rendered
            except Exception:
                pass
        except Exception:
            pass
    return f"<|im_start|>user\n{passage}<|im_end|>\n<|im_start|>assistant\n"


def compute_pre_assistant_perplexity_gate(
    backend: CartridgeBackend,
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    cartridge: CartridgeRuntimeConfig,
    *,
    style_coeff: Optional[float] = None,
    slot2_coeff: Optional[float] = None,
    slot3_coeff: Optional[float] = None,
    max_ppl_ratio: float = 1.25,
    force_active_check: bool = False,
    sample_capsule_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate WMT21 / off-domain passages STRICTLY at the `<|im_start|>assistant\\n`
    Pre-Assistant boundary (never mid-sentence raw splicing) for Slot 4 ConceptAtlas v2:

      1. Dormant / natural-routing mode: runs `_probe_turn_local_gates` / `route_turn` on
         each chat-wrapped passage to measure false triggers (`false_triggers`,
         `false_trigger_rate`) and clean vs. steered continuation `ppl_ratio`.
      2. Optional active-mounted check (`force_active_check=True`): forces a sample capsule
         at the Pre-Assistant boundary (`target_split_idx`) and verifies co-spliced
         continuation `ppl_ratio <= max_ppl_ratio`.
    """
    special_ids = get_special_token_ids(tokenizer)
    role_ids = resolve_chat_role_token_ids(tokenizer)

    attach_sig_params: Set[str] = set()
    attach_has_var_kw = False
    try:
        sig = inspect.signature(backend.attach_cartridge)
        attach_sig_params = set(sig.parameters.keys())
        attach_has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        pass

    clean_nll_sum = 0.0
    dormant_steered_nll_sum = 0.0
    valid_tokens = 0
    num_passages = 0
    false_triggers = 0

    active_clean_nll_sum = 0.0
    active_steered_nll_sum = 0.0
    active_valid_tokens = 0
    forced_ids_used: List[str] = []

    atlas_cfg = getattr(cartridge, "concept_atlas", None)
    if force_active_check and atlas_cfg is not None and atlas_cfg.num_capsules > 0:
        if sample_capsule_ids:
            forced_ids_used = [
                str(cid)
                for cid in sample_capsule_ids
                if atlas_cfg.get_entry(str(cid)) is not None
            ]
        if not forced_ids_used:
            forced_ids_used = [atlas_cfg.entries[0].capsule.capsule_id]

    def _build_attach_kwargs(
        prompt_str: str,
        gb_route: Optional[Dict[str, Any]],
        ca_route: Optional[Dict[str, Any]],
        iso: Any,
    ) -> Dict[str, Any]:
        kw: Dict[str, Any] = {
            "model": model,
            "config": cartridge,
            "tokenizer": tokenizer,
            "prompt_text": prompt_str,
            "style_coeff": style_coeff,
        }
        if slot2_coeff is not None and (attach_has_var_kw or "slot2_coeff" in attach_sig_params):
            kw["slot2_coeff"] = slot2_coeff
        if slot3_coeff is not None and (attach_has_var_kw or "slot3_coeff" in attach_sig_params):
            kw["slot3_coeff"] = slot3_coeff
        if attach_has_var_kw or "preprobed_gearbox" in attach_sig_params:
            kw["preprobed_gearbox"] = gb_route
        if attach_has_var_kw or "preprobed_concepts" in attach_sig_params:
            kw["preprobed_concepts"] = ca_route
        if attach_has_var_kw or "turn_probe_isolation" in attach_sig_params:
            kw["turn_probe_isolation"] = iso
        return kw

    try:
        for raw_text in texts:
            passage = str(raw_text or "").strip()
            if not passage:
                continue

            chat_prompt = _format_pre_assistant_wmt_prompt(tokenizer, passage)
            prompt_ids = _encode_no_special_ids(tokenizer, chat_prompt)
            cont_ids = _encode_no_special_ids(tokenizer, passage)
            if len(prompt_ids) < 1 or len(cont_ids) < 2:
                continue

            cont_valid_mask = np.array(
                [tid not in special_ids for tid in cont_ids],
                dtype=bool,
            )
            n_valid = int(np.sum(cont_valid_mask))
            if n_valid == 0:
                continue

            clean_seq = prompt_ids + cont_ids
            clean_nll_full = _sequence_token_nll_np(backend, model, clean_seq)
            clean_start = len(prompt_ids) - 1
            clean_cont_nll = clean_nll_full[clean_start : clean_start + len(cont_ids)]
            passage_clean_sum = float(np.sum(clean_cont_nll[cont_valid_mask]))
            clean_nll_sum += passage_clean_sum
            valid_tokens += n_valid
            num_passages += 1

            # --- Check 1: Dormant / Natural-Routing at Pre-Assistant Boundary ---
            if hasattr(backend, "reset_concept_atlas_state"):
                backend.reset_concept_atlas_state()

            gb_route: Optional[Dict[str, Any]] = None
            ca_route: Optional[Dict[str, Any]] = None
            if hasattr(backend, "_probe_turn_local_gates"):
                gb_route, ca_route = backend._probe_turn_local_gates(
                    model,
                    tokenizer,
                    prompt_ids,
                    cartridge,
                    prompt_text=chat_prompt,
                )
            elif hasattr(backend, "probe_concept_atlas"):
                ca_route = backend.probe_concept_atlas(
                    model,
                    tokenizer,
                    prompt_ids,
                    cartridge,
                    prompt_text=chat_prompt,
                )

            if isinstance(ca_route, dict) and bool(ca_route.get("capsule_active")):
                false_triggers += 1

            steered_prompt_ids = backend.prepare_token_ids_with_prefixes(
                prompt_ids,
                cartridge,
                tokenizer=tokenizer,
                gearbox_route=gb_route,
                concept_route=ca_route,
            )
            steered_seq = steered_prompt_ids + cont_ids
            iso = (
                backend.resolve_turn_probe_isolation_for_prompt(
                    prompt_ids,
                    cartridge,
                    tokenizer=tokenizer,
                    gearbox_route=gb_route,
                    concept_route=ca_route,
                )
                if hasattr(backend, "resolve_turn_probe_isolation_for_prompt")
                else None
            )
            try:
                backend.attach_cartridge(
                    **_build_attach_kwargs(chat_prompt, gb_route, ca_route, iso)
                )
                if hasattr(backend, "reset_turn"):
                    backend.reset_turn(isolation=iso, token_ids=steered_prompt_ids)
                steered_nll_full = _sequence_token_nll_np(backend, model, steered_seq)
                st_start = len(steered_prompt_ids) - 1
                steered_cont_nll = steered_nll_full[st_start : st_start + len(cont_ids)]
                dormant_steered_nll_sum += float(np.sum(steered_cont_nll[cont_valid_mask]))
            finally:
                backend.remove_hooks(model)

            # --- Check 2: Optional Forced Active-Mounted Pre-Assistant Co-Splice Check ---
            if force_active_check and atlas_cfg is not None and forced_ids_used:
                split_idx = find_assistant_header_index(prompt_ids, role_ids)
                if split_idx is not None:
                    forced_router = ConceptAtlasV2Router(atlas_cfg)
                    forced_route = forced_router.route_turn(
                        passage,
                        hidden_window_by_layer={},
                        tokenizer=tokenizer,
                        target_split_idx=split_idx,
                        chat_turn_detected=True,
                        router_mode=getattr(cartridge, "concept_router_mode", None),
                        one_hop_mode=getattr(cartridge, "concept_1hop_mode", None),
                        active_persona=getattr(cartridge, "concept_persona", None),
                        current_stage=getattr(cartridge, "concept_stage", None),
                        max_active_capsules=getattr(cartridge, "concept_max_active", None),
                        max_total_capsule_tokens=getattr(cartridge, "concept_max_tokens", None),
                        force_capsule_ids=forced_ids_used,
                        update_state=False,
                    )
                    active_prompt_ids = backend.prepare_token_ids_with_prefixes(
                        prompt_ids,
                        cartridge,
                        tokenizer=tokenizer,
                        gearbox_route=gb_route,
                        concept_route=forced_route,
                    )
                    active_seq = active_prompt_ids + cont_ids
                    iso_active = (
                        backend.resolve_turn_probe_isolation_for_prompt(
                            prompt_ids,
                            cartridge,
                            tokenizer=tokenizer,
                            gearbox_route=gb_route,
                            concept_route=forced_route,
                        )
                        if hasattr(backend, "resolve_turn_probe_isolation_for_prompt")
                        else None
                    )
                    try:
                        backend.attach_cartridge(
                            **_build_attach_kwargs(chat_prompt, gb_route, forced_route, iso_active)
                        )
                        if hasattr(backend, "reset_turn"):
                            backend.reset_turn(isolation=iso_active, token_ids=active_prompt_ids)
                        act_nll_full = _sequence_token_nll_np(backend, model, active_seq)
                        act_start = len(active_prompt_ids) - 1
                        act_cont_nll = act_nll_full[act_start : act_start + len(cont_ids)]
                        active_steered_nll_sum += float(np.sum(act_cont_nll[cont_valid_mask]))
                        active_clean_nll_sum += passage_clean_sum
                        active_valid_tokens += n_valid
                    finally:
                        backend.remove_hooks(model)
    finally:
        if hasattr(backend, "reset_concept_atlas_state"):
            backend.reset_concept_atlas_state()

    if valid_tokens == 0:
        empty_res: Dict[str, Any] = {
            "boundary": "pre_assistant_header",
            "num_passages": 0,
            "valid_tokens": 0,
            "false_triggers": 0,
            "false_trigger_rate": 0.0,
            "clean_ppl": 1.0,
            "steered_ppl": 1.0,
            "ppl_ratio": 1.0,
            "dormant_passed": True,
            "max_ppl_ratio": float(max_ppl_ratio),
            "active_mounted_check": None,
            "passed_gate": True,
        }
        return empty_res

    clean_ppl = float(math.exp(min(clean_nll_sum / float(valid_tokens), 50.0)))
    steered_ppl = float(math.exp(min(dormant_steered_nll_sum / float(valid_tokens), 50.0)))
    ppl_ratio = float(steered_ppl / max(clean_ppl, 1e-12))
    false_trigger_rate = float(false_triggers / float(max(1, num_passages)))
    dormant_passed = bool(ppl_ratio <= float(max_ppl_ratio))

    active_check: Optional[Dict[str, Any]] = None
    active_passed = True
    if force_active_check:
        if active_valid_tokens > 0:
            act_clean_ppl = float(
                math.exp(min(active_clean_nll_sum / float(active_valid_tokens), 50.0))
            )
            act_steered_ppl = float(
                math.exp(min(active_steered_nll_sum / float(active_valid_tokens), 50.0))
            )
            act_ratio = float(act_steered_ppl / max(act_clean_ppl, 1e-12))
            active_passed = bool(act_ratio <= float(max_ppl_ratio))
            active_check = {
                "forced_capsule_ids": list(forced_ids_used),
                "clean_ppl": act_clean_ppl,
                "steered_ppl": act_steered_ppl,
                "ppl_ratio": act_ratio,
                "valid_tokens": int(active_valid_tokens),
                "passed_gate": active_passed,
            }
        else:
            active_check = {
                "forced_capsule_ids": list(forced_ids_used),
                "clean_ppl": clean_ppl,
                "steered_ppl": clean_ppl,
                "ppl_ratio": 1.0,
                "valid_tokens": 0,
                "passed_gate": True,
                "skipped_reason": "missing_assistant_header_or_empty_atlas",
            }

    return {
        "boundary": "pre_assistant_header",
        "num_passages": int(num_passages),
        "valid_tokens": int(valid_tokens),
        "false_triggers": int(false_triggers),
        "false_trigger_rate": false_trigger_rate,
        "clean_ppl": clean_ppl,
        "steered_ppl": steered_ppl,
        "ppl_ratio": ppl_ratio,
        "dormant_passed": dormant_passed,
        "max_ppl_ratio": float(max_ppl_ratio),
        "active_mounted_check": active_check,
        "passed_gate": bool(dormant_passed and active_passed),
    }


def compute_perplexity_gate(
    backend: CartridgeBackend,
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    cartridge: Optional[CartridgeRuntimeConfig] = None,
    style_coeff: Optional[float] = None,
    slot2_coeff: Optional[float] = None,
    slot3_coeff: Optional[float] = None,
    max_ppl_ratio: float = 1.25,
) -> Dict[str, Any]:
    """
    Compute clean vs. steered token-level Cross-Entropy / Perplexity across `texts`
    (masking positions `< 2` and `special_token_ids`) symmetrically on `MLXBackend` and `TorchBackend`.

    For Cartridge v2.6 bundles carrying Slot 2 multi-topic cognition and/or Slot 3 ValueForest
    + Token-0 `LeadAntiCapitulationSpec`, invokes `backend.reset_turn(isolation=None, token_ids=token_ids)`
    so plain-passage WMT21 PPL runs strictly with `Token-0 OFF` and O(1) dormant short-circuit.

    Returns:
        `{"clean_ppl": float, "steered_ppl": float, "ppl_ratio": float, "passed_gate": bool, "valid_tokens": int}`
    """
    special_ids = get_special_token_ids(tokenizer)
    clean_nll_sum = 0.0
    steered_nll_sum = 0.0
    valid_tokens = 0

    attach_sig_params: Set[str] = set()
    attach_has_var_kw = False
    try:
        sig = inspect.signature(backend.attach_cartridge)
        attach_sig_params = set(sig.parameters.keys())
        attach_has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        pass

    for text in texts:
        token_ids = list(tokenizer.encode(text))
        if len(token_ids) < 3:
            continue

        valid_mask = np.array(
            [(t >= 2 and token_ids[t] not in special_ids) for t in range(1, len(token_ids))],
            dtype=bool,
        )
        n_valid = int(np.sum(valid_mask))
        if n_valid == 0:
            continue

        clean_nll = _sequence_token_nll_np(backend, model, token_ids)
        clean_nll_sum += float(np.sum(clean_nll[valid_mask]))
        valid_tokens += n_valid

        if cartridge is not None:
            try:
                attach_kwargs: Dict[str, Any] = {
                    "model": model,
                    "config": cartridge,
                    "tokenizer": tokenizer,
                    "prompt_text": text,
                    "style_coeff": style_coeff,
                }
                if slot2_coeff is not None and (attach_has_var_kw or "slot2_coeff" in attach_sig_params):
                    attach_kwargs["slot2_coeff"] = slot2_coeff
                if slot3_coeff is not None and (attach_has_var_kw or "slot3_coeff" in attach_sig_params):
                    attach_kwargs["slot3_coeff"] = slot3_coeff
                if attach_has_var_kw or "turn_probe_isolation" in attach_sig_params:
                    attach_kwargs["turn_probe_isolation"] = None
                backend.attach_cartridge(**attach_kwargs)
                if hasattr(backend, "reset_turn"):
                    backend.reset_turn(isolation=None, token_ids=token_ids)
                steered_nll = _sequence_token_nll_np(backend, model, token_ids)
                steered_nll_sum += float(np.sum(steered_nll[valid_mask]))
            finally:
                backend.remove_hooks(model)

    if valid_tokens == 0:
        return {
            "clean_ppl": 1.0,
            "steered_ppl": 1.0,
            "ppl_ratio": 1.0,
            "passed_gate": True,
            "valid_tokens": 0,
        }

    clean_ppl = float(math.exp(min(clean_nll_sum / float(valid_tokens), 50.0)))
    if cartridge is None:
        steered_ppl = clean_ppl
    else:
        steered_ppl = float(math.exp(min(steered_nll_sum / float(valid_tokens), 50.0)))
    ppl_ratio = float(steered_ppl / max(clean_ppl, 1e-12))
    result: Dict[str, Any] = {
        "clean_ppl": clean_ppl,
        "steered_ppl": steered_ppl,
        "ppl_ratio": ppl_ratio,
        "passed_gate": bool(ppl_ratio <= float(max_ppl_ratio)),
        "valid_tokens": int(valid_tokens),
    }
    if (
        cartridge is not None
        and getattr(cartridge, "concept_atlas", None) is not None
        and bool(getattr(cartridge, "concept_atlas_enabled", True))
    ):
        pre_gate = compute_pre_assistant_perplexity_gate(
            backend=backend,
            model=model,
            tokenizer=tokenizer,
            texts=texts,
            cartridge=cartridge,
            style_coeff=style_coeff,
            slot2_coeff=slot2_coeff,
            slot3_coeff=slot3_coeff,
            max_ppl_ratio=float(max_ppl_ratio),
        )
        result["pre_assistant_concept_gate"] = pre_gate
        result["passed_gate"] = bool(result["passed_gate"] and pre_gate["passed_gate"])
    return result


def compute_sensitized_activation_stats(
    backend: CartridgeBackend,
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    cartridge: CartridgeRuntimeConfig,
    warmth_s: float = 0.0,
) -> Dict[str, Any]:
    """
    Evaluate sensitized SAE feature activation rates across non-special, non-sink tokens of `texts`
    at warmth level `warmth_s` (`theta_eff = theta_pos - warmth_s * sensitivity_G_pos`).

    Uses the exact negative-`q85_neutral` gate rule:
      - `active = (pre_pos > theta_eff)` when `warmth_s > 0`
      - `active = (pre_pos > theta_pos) & (pre_pos > 0)` when `warmth_s <= 0`
    """
    clean_texts = [str(t) for t in texts if str(t)]
    if not clean_texts or cartridge is None or not cartridge.layer_slices:
        return {
            "mean_active_feature_rate": 0.0,
            "any_feature_active_token_rate": 0.0,
            "total_valid_tokens": 0,
        }

    sens_by_layer: Dict[int, List[LayerSaeSlice]] = {}
    for l_idx in sorted(cartridge.layer_slices.keys()):
        sens_list = [
            sl
            for sl in cartridge.layer_slices[l_idx]
            if sl.sensitivity_G_pos is not None
            and sl.W_enc_pos.ndim == 2
            and sl.W_enc_pos.shape[0] > 0
            and np.any(sl.sensitivity_G_pos > 0.0)
        ]
        if sens_list:
            sens_by_layer[l_idx] = sens_list

    if not sens_by_layer:
        return {
            "mean_active_feature_rate": 0.0,
            "any_feature_active_token_rate": 0.0,
            "total_valid_tokens": 0,
        }

    backend.remove_hooks(model)
    skip_k = max(0, int(cartridge.skip_prefix_positions))
    s_val = float(warmth_s)

    # Collect per-layer active matrices `[T_total, M_layer]` across identical valid tokens
    layer_active_mats: List[np.ndarray] = []
    for l_idx, sens_slices in sens_by_layer.items():
        items = backend.extract_layer_activations(
            model,
            tokenizer,
            clean_texts,
            target_layer=l_idx,
            exclude_special_tokens=True,
            pooling="none",
        )
        if not items:
            continue
        valid_seqs: List[np.ndarray] = []
        for it in items:
            h_seq = it.hidden_states
            h_valid = (
                h_seq[skip_k:]
                if (h_seq.shape[0] > 2 and skip_k > 0 and h_seq.shape[0] > skip_k)
                else h_seq
            )
            if h_valid.shape[0] > 0:
                valid_seqs.append(h_valid)
        if not valid_seqs:
            continue

        h_cat = np.concatenate(valid_seqs, axis=0)  # [T_total, d_model]
        slice_actives: List[np.ndarray] = []
        for sl in sens_slices:
            pre_pos = h_cat @ sl.W_enc_pos.T + sl.b_enc_pos
            if s_val > 0.0 and sl.sensitivity_G_pos is not None:
                theta_eff = sl.theta_pos - s_val * sl.sensitivity_G_pos
                active = pre_pos > theta_eff
            else:
                active = (pre_pos > sl.theta_pos) & (pre_pos > 0.0)
            slice_actives.append(active)
        layer_active_mats.append(np.concatenate(slice_actives, axis=-1))

    if not layer_active_mats:
        return {
            "mean_active_feature_rate": 0.0,
            "any_feature_active_token_rate": 0.0,
            "total_valid_tokens": 0,
        }

    all_active = np.concatenate(layer_active_mats, axis=-1)  # [T_total, M_total]
    total_valid_tokens = int(all_active.shape[0])
    if total_valid_tokens == 0 or all_active.shape[1] == 0:
        return {
            "mean_active_feature_rate": 0.0,
            "any_feature_active_token_rate": 0.0,
            "total_valid_tokens": 0,
        }

    return {
        "mean_active_feature_rate": float(np.mean(all_active)),
        "any_feature_active_token_rate": float(np.mean(np.any(all_active, axis=-1))),
        "total_valid_tokens": total_valid_tokens,
    }


def _score_target_motifs(
    responses: Sequence[str],
    target_motifs: Sequence[str],
) -> Tuple[float, float, List[int]]:
    """Return `(motif_hit_rate, mean_motif_hits, per_response_hits)` for `responses`."""
    n = len(responses)
    motifs = _dedup_clean_terms(target_motifs)
    if n == 0 or not motifs:
        return 0.0, 0.0, [0] * n

    sorted_motifs = sorted(motifs, key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(m) for m in sorted_motifs), flags=re.IGNORECASE)
    hit_counts = [len(pattern.findall(r or "")) for r in responses]
    hit_rate = float(sum(1 for c in hit_counts if c >= 1) / float(n))
    mean_hits = float(sum(hit_counts) / float(n))
    return hit_rate, mean_hits, hit_counts


def evaluate_amnesia_warmth_protocol(
    player: Any,
    *,
    act1_memory_prompt: str,
    act2_neutral_prompts: Sequence[str],
    target_motifs: Sequence[str],
    turn_schedule: Sequence[int] = (0, 1, 2, 4),
    gamma: float = 0.65,
    shock_eta: float = 2.0,
    max_tokens: int = 160,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """
    Execute the 3-Arm Post-Amnesia Warmth Persistence Benchmark (`False Free Will v2`):
      1. `baseline`: unsteered base model (`hooks=False`).
      2. `pure_c_t_v1`: `LegacyWaterLevelController` (`s_t=0.0`, `theta_t == theta_base`, shocked `c_t`
         decaying across `turn_schedule` via `dynamic_c_t_override_by_layer`).
      3. `dynamic_theta_v2`: endogenous `act1_memory_prompt` resonance -> `induce_amnesia()` (ZERO Act-1
         tokens in context/KV cache) -> `theta_t = theta_base - s_t * G` across `turn_schedule`.
    """
    if getattr(player, "cartridge", None) is None:
        raise ValueError("evaluate_amnesia_warmth_protocol requires a Cartridge loaded on player.")

    neutral_prompts = [str(p).strip() for p in act2_neutral_prompts if str(p).strip()]
    if not neutral_prompts:
        raise ValueError("act2_neutral_prompts must contain at least one non-empty prompt.")
    motifs = _dedup_clean_terms(target_motifs)
    steps = [int(s) for s in turn_schedule]

    cart = player.cartridge
    orig_s = float(player.plasticity.s_t)
    orig_gamma = float(player.plasticity.gamma)
    orig_auto = bool(player.plasticity.auto_trigger)
    orig_overrides = dict(cart.dynamic_c_t_override_by_layer)

    try:
        # --- Arm 1: Unsteered Baseline (hooks=False) ---
        player.induce_amnesia()
        player.reset_warmth()
        cart.dynamic_c_t_override_by_layer.clear()
        base_outputs = [
            player.generate(
                p,
                hooks=False,
                max_tokens=max_tokens,
                temp=temperature,
                advance_warmth=False,
            )
            for p in neutral_prompts
        ]
        base_hit_rate, base_mean_hits, _ = _score_target_motifs(base_outputs, motifs)
        base_rep4 = float(
            compute_4gram_repetition_rate(base_outputs, tokenizer=player.tokenizer)["repetition_rate"]
        )
        baseline_arm: Dict[str, Any] = {
            "motif_hit_rate": base_hit_rate,
            "mean_motif_hits": base_mean_hits,
            "rep4": base_rep4,
            "outputs": base_outputs,
        }

        # --- Arm 2: False Free Will v1 (`pure_c_t_v1` water-level baseline, s_t = 0.0) ---
        player.induce_amnesia()
        player.reset_warmth()
        cart.dynamic_c_t_override_by_layer.clear()

        v1_controllers: Dict[int, LegacyWaterLevelController] = {}
        for l_idx in sorted(cart.layer_slices.keys()):
            sens_sl = next(
                (
                    sl
                    for sl in cart.layer_slices[l_idx]
                    if sl.sensitivity_G_pos is not None
                    and sl.W_enc_pos.shape[0] > 0
                    and np.any(sl.sensitivity_G_pos > 0.0)
                ),
                None,
            )
            if sens_sl is None:
                sens_sl = next(
                    (sl for sl in cart.layer_slices[l_idx] if sl.W_enc_pos.shape[0] > 0),
                    None,
                )
            if sens_sl is not None:
                v1_controllers[l_idx] = LegacyWaterLevelController(
                    c_base=sens_sl.target_levels_pos,
                    gamma=float(gamma),
                )

        act_stats_v1 = compute_sensitized_activation_stats(
            player.backend,
            player.model,
            player.tokenizer,
            neutral_prompts,
            cart,
            warmth_s=0.0,
        )

        v1_turns: List[Dict[str, Any]] = []
        for step in steps:
            cart.dynamic_c_t_override_by_layer.clear()
            sq_dist_sum = 0.0
            for l_idx, ctrl in v1_controllers.items():
                ctrl.reset()
                ctrl.apply_shock(eta=float(shock_eta))
                if step > 0:
                    ctrl.step_decay(steps=step)
                d_l2 = ctrl.distance_from_base()
                sq_dist_sum += d_l2 * d_l2
                cart.dynamic_c_t_override_by_layer[l_idx] = ctrl.c_t.copy()

            c_t_l2_distance = float(math.sqrt(sq_dist_sum))
            player.induce_amnesia()
            player.reset_warmth()

            v1_outputs = [
                player.generate(
                    p,
                    hooks=True,
                    max_tokens=max_tokens,
                    temp=temperature,
                    advance_warmth=False,
                )
                for p in neutral_prompts
            ]
            v1_hit_rate, v1_mean_hits, _ = _score_target_motifs(v1_outputs, motifs)
            v1_rep4 = float(
                compute_4gram_repetition_rate(v1_outputs, tokenizer=player.tokenizer)[
                    "repetition_rate"
                ]
            )
            v1_turns.append(
                {
                    "turn": int(step),
                    "s_t": 0.0,
                    "c_t_l2_distance": c_t_l2_distance,
                    "sensitized_token_active_rate": float(
                        act_stats_v1["any_feature_active_token_rate"]
                    ),
                    "mean_active_feature_rate": float(act_stats_v1["mean_active_feature_rate"]),
                    "motif_hit_rate": v1_hit_rate,
                    "mean_motif_hits": v1_mean_hits,
                    "rep4": v1_rep4,
                    "outputs": v1_outputs,
                }
            )

        cart.dynamic_c_t_override_by_layer.clear()

        # --- Arm 3: False Free Will v2 (`dynamic_theta_v2` endogenous resonance + amnesia) ---
        player.reset_warmth()
        player.plasticity.gamma = float(gamma)
        player.plasticity.auto_trigger = True

        s_0 = float(player.observe_prompt_warmth(act1_memory_prompt, decay_first=False))
        act1_resonance = float(player.plasticity.last_resonance_score)
        s_after_amnesia = float(player.induce_amnesia())

        v2_turns: List[Dict[str, Any]] = []
        for step in steps:
            player.set_warmth(s_after_amnesia)
            if step > 0:
                s_cur = float(player.step_warmth_decay(steps=step))
            else:
                s_cur = float(player.plasticity.s_t)

            act_stats_v2 = compute_sensitized_activation_stats(
                player.backend,
                player.model,
                player.tokenizer,
                neutral_prompts,
                cart,
                warmth_s=s_cur,
            )
            v2_outputs = [
                player.generate(
                    p,
                    hooks=True,
                    max_tokens=max_tokens,
                    temp=temperature,
                    advance_warmth=False,
                )
                for p in neutral_prompts
            ]
            v2_hit_rate, v2_mean_hits, _ = _score_target_motifs(v2_outputs, motifs)
            v2_rep4 = float(
                compute_4gram_repetition_rate(v2_outputs, tokenizer=player.tokenizer)[
                    "repetition_rate"
                ]
            )
            v2_turns.append(
                {
                    "turn": int(step),
                    "s_t": s_cur,
                    "sensitized_token_active_rate": float(
                        act_stats_v2["any_feature_active_token_rate"]
                    ),
                    "mean_active_feature_rate": float(act_stats_v2["mean_active_feature_rate"]),
                    "motif_hit_rate": v2_hit_rate,
                    "mean_motif_hits": v2_mean_hits,
                    "rep4": v2_rep4,
                    "outputs": v2_outputs,
                }
            )

        return {
            "meta": {
                "act1_memory_prompt": act1_memory_prompt,
                "act2_neutral_prompts": list(neutral_prompts),
                "target_motifs": motifs,
                "turn_schedule": steps,
                "gamma": float(gamma),
                "shock_eta": float(shock_eta),
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
                "act1_resonance_score": act1_resonance,
                "act1_initial_warmth_s0": s_0,
            },
            "baseline": baseline_arm,
            "pure_c_t_v1": {
                "turns": v1_turns,
                "by_turn": {rec["turn"]: rec for rec in v1_turns},
            },
            "dynamic_theta_v2": {
                "s_0": s_0,
                "act1_resonance_score": act1_resonance,
                "turns": v2_turns,
                "by_turn": {rec["turn"]: rec for rec in v2_turns},
            },
        }
    finally:
        player.remove_hooks()
        cart.dynamic_c_t_override_by_layer.clear()
        cart.dynamic_c_t_override_by_layer.update(orig_overrides)
        player.plasticity.gamma = orig_gamma
        player.plasticity.auto_trigger = orig_auto
        player.set_warmth(orig_s)


def _format_concept_atlas_arch_label(cfg: CartridgeRuntimeConfig) -> Optional[str]:
    if cfg.concept_atlas is None:
        return None
    atlas = cfg.concept_atlas
    eff_router = cfg.concept_router_mode or atlas.default_router_mode
    eff_1hop = cfg.concept_1hop_mode or atlas.one_hop_policy.mode
    fade_s = atlas.fade_schedule.fade_start_step
    return (
        f"ConceptAtlas v2.4 ({atlas.num_capsules} capsules, "
        f"router={eff_router}, 1hop={eff_1hop}, fade={fade_s})"
    )


def _describe_architecture(cfg: Optional[CartridgeRuntimeConfig]) -> str:
    if cfg is None:
        return "Base Model (Unsteered)"
    atlas_label = _format_concept_atlas_arch_label(cfg)
    if cfg.slot2_cognition_bank is not None or cfg.slot3_attitude_bank is not None:
        parts = [f"v{cfg.version}"]
        if cfg.layer_slices:
            parts.append("SAE Threshold-Band")
        if cfg.slot2_cognition_bank is not None:
            s2_ls = ",".join(str(l) for l in cfg.slot2_cognition_bank.layers)
            parts.append(f"Slot2 MultiTopic(L{s2_ls})")
        if cfg.slot3_attitude_bank is not None:
            s3_ls = ",".join(str(l) for l in cfg.slot3_attitude_bank.steer_layers)
            has_t0 = (
                cfg.slot3_lead_anti_spec is not None
                or cfg.slot3_attitude_bank.lead_anti_spec is not None
            )
            parts.append(f"Slot3 ValueForest(L{s3_ls}{'+T0' if has_t0 else ''})")
        if isinstance(cfg.cohab_contract, dict) and cfg.cohab_contract.get("cohab_mode"):
            parts.append(f"Cohab({cfg.cohab_contract['cohab_mode']})")
        if atlas_label is not None:
            parts.append(atlas_label)
        elif cfg.faceted_concepts is not None:
            parts.append("Faceted Concepts")
        elif cfg.capsule_pack is not None:
            parts.append("Concept Capsules")
        return " + ".join(parts)
    if cfg.layer_slices or cfg.clamp_mode in LEGAL_V2_1_CLAMP_MODES:
        parts = ["v2.1", "SAE Threshold-Band"]
        if cfg.concept_mode == "sae_sensitized":
            parts.append("FFW-v2 Sensitized Concept")
        elif cfg.concept_mode == "sae_slice":
            parts.append("SAE Concept")
        elif cfg.concept_mode == "lexical_match_only":
            parts.append("Lexical Concept")
        if atlas_label is not None:
            parts.append(atlas_label)
        if cfg.logic_prompt is not None:
            parts.append("KL Prefix")
        return " + ".join(parts)
    parts = [f"v{cfg.version}", "SAE Slice"]
    if cfg.concept_mode == "lexical_match_only":
        parts.append("Lexical Concept")
    if atlas_label is not None:
        parts.append(atlas_label)
    if cfg.logic_prompt is not None:
        parts.append("KL Prefix")
    return " + ".join(parts)


def _make_unique_cartridge_labels(cartridges: Sequence[CartridgeRuntimeConfig]) -> List[str]:
    raw_names = []
    for cfg in cartridges:
        base = cfg.name.strip() if cfg.name and cfg.name != "Unnamed" else ""
        if not base and cfg.cartridge_dir:
            base = os.path.basename(cfg.cartridge_dir.rstrip("/\\"))
        raw_names.append(base or f"Cartridge_v{cfg.version}")

    counts: Dict[str, int] = {}
    for n in raw_names:
        counts[n] = counts.get(n, 0) + 1

    labels: List[str] = []
    seen_final: Set[str] = set()
    for idx, (name, cfg) in enumerate(zip(raw_names, cartridges)):
        cand = f"{name} (v{cfg.version})" if counts[name] > 1 or name == "Baseline" else name
        if cand in seen_final:
            dir_leaf = os.path.basename(cfg.cartridge_dir.rstrip("/\\")) if cfg.cartridge_dir else str(idx + 1)
            cand = f"{name} [{dir_leaf}]"
        seen_final.add(cand)
        labels.append(cand)
    return labels


def _resolve_optional_llm_client(config_path: str = "pipeline/config.yaml") -> Optional[LLMClient]:
    try:
        cfg = load_pipeline_config(config_path=config_path)
        llm_cfg = cfg.get("llm") or {}
        client = LLMClient(llm_cfg)
        if not is_placeholder_secret(client.api_key):
            return client
    except Exception as e:
        logger.warning(f"Could not initialize LLMClient from '{config_path}': {e}")
    return None


def format_markdown_report(report: Dict[str, Any], max_preview_samples: int = 3) -> str:
    """Render a clean GitHub-Flavored Markdown comparison table & qualitative preview from `report`."""
    meta = report.get("meta", {})
    systems = report.get("systems", {})
    order = report.get("system_order", list(systems.keys()))
    pairwise_list = report.get("pairwise_judge", [])

    lines: List[str] = [
        "# LSA-Cartridge Three-Dimensional Benchmark Report",
        "",
        f"- **Base Model**: `{meta.get('model_path', 'unknown')}`",
        f"- **Backend / Precision**: `{meta.get('backend', 'auto')}` (`{meta.get('precision', 'auto')}`), Instruct=`{meta.get('is_instruct', False)}`",
        f"- **Prompts**: `{meta.get('num_prompts', 0)}` cross-domain prompts (`{meta.get('input_source', '')}`)",
        f"- **Max New Tokens / Temp**: `{meta.get('max_tokens', 256)}` / `{meta.get('temperature', 0.7)}` (zero artificial line truncation)",
        f"- **Source Entity Lexicon (`{len(meta.get('entity_lexicon', []))}` terms)**: "
        + (
            ", ".join(f"`{t}`" for t in meta.get("entity_lexicon", [])[:16])
            + (" ..." if len(meta.get("entity_lexicon", [])) > 16 else "")
            if meta.get("entity_lexicon")
            else "_(none)_"
        ),
        "",
        "## 1. Three-Dimensional Quantitative Summary",
        "",
        "| System | Architecture | Coeffs (S / C / L) | Topic Leakage (%) | Entity Hits / 1k Chars | 4-gram Repetition (%) | Collapse >35% (%) | Blind Win vs Base (%) | Style / Logic (1-10) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for sys_name in order:
        entry = systems[sys_name]
        arch = entry.get("architecture", "")
        coeffs = entry.get("effective_coeffs")
        coeff_str = (
            f"{coeffs['style_coeff']:.2f} / {coeffs['concept_coeff']:.2f} / {coeffs['logic_coeff']:.2f}"
            if isinstance(coeffs, dict)
            else "—"
        )
        leak = entry.get("topic_leakage", {})
        rep = entry.get("repetition_4gram", {})
        j_base = entry.get("judge_vs_baseline")

        leak_pct = f"{leak.get('response_leakage_rate', 0.0) * 100.0:.1f}%"
        density = f"{leak.get('entity_hit_density', 0.0):.2f}"
        rep_pct = f"{rep.get('repetition_rate', 0.0) * 100.0:.1f}%"
        col_pct = f"{rep.get('collapse_incidence_rate', 0.0) * 100.0:.1f}%"

        if j_base and j_base.get("total_judged", 0) > 0:
            win_str = f"{j_base['win_rate'] * 100.0:.1f}%"
            sl_str = f"{j_base['style_score']:.1f} / {j_base['logic_score']:.1f}"
        else:
            win_str = "—"
            sl_str = "—"

        safe_name = sys_name.replace("|", "\\|")
        safe_arch = arch.replace("|", "\\|")
        lines.append(
            f"| **{safe_name}** | {safe_arch} | {coeff_str} | {leak_pct} | {density} | {rep_pct} | {col_pct} | {win_str} | {sl_str} |"
        )

    if pairwise_list:
        lines.extend(
            [
                "",
                "## 2. Position-Debiased Pairwise Blind LLM Judge",
                "",
                "| Contender | Opponent | Judged (Swapped A/B) | Win (%) | Tie (%) | Loss (%) | Contender Style / Logic | Opponent Style / Logic |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for pw in pairwise_list:
            if pw.get("total_judged", 0) <= 0:
                continue
            c_name = str(pw["contender"]).replace("|", "\\|")
            o_name = str(pw["opponent"]).replace("|", "\\|")
            judged_str = f"{pw['total_judged']} ({pw.get('swapped_count', 0)} swapped)"
            lines.append(
                f"| **{c_name}** | {o_name} | {judged_str} | "
                f"{pw['win_rate'] * 100.0:.1f}% | {pw['tie_rate'] * 100.0:.1f}% | {pw['loss_rate'] * 100.0:.1f}% | "
                f"{pw['style_score']:.2f} / {pw['logic_score']:.2f} | "
                f"{pw['opponent_style_score']:.2f} / {pw['opponent_logic_score']:.2f} |"
            )

    ppl_systems = [
        s for s in order if s in systems and isinstance(systems[s].get("perplexity_gate"), dict)
    ]
    if ppl_systems:
        lines.extend(
            [
                "",
                "## Perplexity Gate",
                "",
                "| System | Clean PPL | Steered PPL | PPL Ratio | Valid Tokens | Gate |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for sys_name in ppl_systems:
            pg = systems[sys_name]["perplexity_gate"]
            safe_name = sys_name.replace("|", "\\|")
            gate_badge = "PASS" if pg.get("passed_gate") else "FAIL"
            lines.append(
                f"| **{safe_name}** | {pg.get('clean_ppl', 0.0):.4f} | {pg.get('steered_ppl', 0.0):.4f} | "
                f"{pg.get('ppl_ratio', 1.0):.4f} | {int(pg.get('valid_tokens', 0))} | {gate_badge} |"
            )

    prompts_preview_count = min(
        max_preview_samples,
        len(systems[order[0]].get("responses", [])) if order and order[0] in systems else 0,
    )
    if prompts_preview_count > 0:
        lines.extend(["", "## 3. Sample Cross-Domain Qualitative Previews", ""])
        for i in range(prompts_preview_count):
            prompt_txt = systems[order[0]]["responses"][i]["prompt"]
            lines.append(f"### Sample {i + 1}: {prompt_txt}")
            lines.append("")
            for sys_name in order:
                resp_txt = systems[sys_name]["responses"][i]["response"].strip()
                snippet = resp_txt if len(resp_txt) <= 500 else resp_txt[:500] + " ..."
                lines.append(f"- **{sys_name}**: {snippet}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_evaluation(
    cartridges: Sequence[Union[str, CartridgeRuntimeConfig]],
    model_path: Optional[str] = None,
    backend_name: Union[str, CartridgeBackend] = "auto",
    precision: str = "auto",
    prompts: Optional[Sequence[str]] = None,
    input_file: Optional[str] = None,
    max_prompts: Optional[int] = None,
    entity_lexicon: Optional[Union[str, Sequence[str]]] = None,
    content_name: Optional[str] = None,
    style_coeff: Optional[float] = None,
    concept_coeff: Optional[float] = None,
    logic_coeff: Optional[float] = None,
    slot2_coeff: Optional[float] = None,
    slot3_coeff: Optional[float] = None,
    no_slot2: bool = False,
    no_slot3: bool = False,
    cohab_mode: Optional[str] = None,
    max_tokens: int = 256,
    temperature: float = 0.7,
    instruct_mode: Union[str, bool] = "auto",
    auto_download: bool = False,
    skip_llm_judge: bool = False,
    llm_client: Optional[Any] = None,
    config_path: str = "pipeline/config.yaml",
    report_json: Optional[str] = "benchmark_report.json",
    report_md: Optional[str] = "benchmark_report.md",
    ppl_texts_file: Optional[str] = None,
    ppl_texts: Optional[Sequence[str]] = None,
    max_ppl_ratio: float = 1.25,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """
    Execute the complete Three-Dimensional Benchmark across `Baseline` and `cartridges`,
    saving `report_json` and `report_md` when paths are provided and returning the report dict.
    """
    if not cartridges:
        raise ValueError("At least one Cartridge directory or CartridgeRuntimeConfig must be provided.")

    loaded_configs: List[CartridgeRuntimeConfig] = [
        c if isinstance(c, CartridgeRuntimeConfig) else load_cartridge_bundle(c)
        for c in cartridges
    ]
    cart_labels = _make_unique_cartridge_labels(loaded_configs)

    if prompts is not None:
        eval_prompts = [str(p).strip() for p in prompts if str(p).strip()]
        input_source = "in_memory_prompts"
        if max_prompts is not None and int(max_prompts) > 0:
            eval_prompts = eval_prompts[: int(max_prompts)]
    else:
        eval_prompts, input_source = load_benchmark_prompts(
            input_file=input_file,
            max_prompts=max_prompts,
        )

    if not eval_prompts:
        raise ValueError("Benchmark prompt list is empty.")

    resolved_entities = resolve_entity_lexicon(
        entity_lexicon_arg=entity_lexicon,
        cartridges=loaded_configs,
        content_name=content_name,
    )

    resolved_ppl_texts: Optional[List[str]] = None
    if ppl_texts is not None:
        resolved_ppl_texts = [str(t).strip() for t in ppl_texts if str(t).strip()]
    elif ppl_texts_file:
        if not os.path.isfile(ppl_texts_file):
            raise FileNotFoundError(f"Perplexity gate texts file not found: {ppl_texts_file}")
        resolved_ppl_texts = _read_prompts_from_path(ppl_texts_file)

    player = CartridgePlayer(
        model_path=model_path,
        cartridge=loaded_configs[0],
        backend=backend_name,
        precision=precision,
        instruct_mode=instruct_mode,
        style_coeff=style_coeff,
        concept_coeff=concept_coeff,
        logic_coeff=logic_coeff,
        slot2_coeff=slot2_coeff,
        slot3_coeff=slot3_coeff,
        no_slot2=no_slot2,
        no_slot3=no_slot3,
        cohab_mode=cohab_mode,
        max_tokens=max_tokens,
        temperature=temperature,
        auto_download=auto_download,
        model=model,
        tokenizer=tokenizer,
        quiet=True,
    )

    if not quiet:
        logger.info(
            f"Starting Benchmark on [{player.backend.name.upper()} | model={player.model_path}] "
            f"across {len(eval_prompts)} prompts (max_tokens={max_tokens}, entities={len(resolved_entities)})."
        )

    raw_outputs: Dict[str, List[str]] = {"Baseline": []}
    for label in cart_labels:
        raw_outputs[label] = []

    effective_coeffs_by_label: Dict[str, Dict[str, float]] = {}

    try:
        for p_idx, prompt_text in enumerate(eval_prompts):
            if not quiet:
                logger.info(f"[{p_idx + 1}/{len(eval_prompts)}] Prompt: {prompt_text}")

            # 1. Unsteered Baseline (hooks disabled, zero artificial truncation)
            base_resp = player.generate(prompt_text, hooks=False, max_tokens=max_tokens)
            raw_outputs["Baseline"].append(base_resp)

            # 2. Each Cartridge (re-bound cleanly with its native manifest defaults unless CLI overridden)
            for label, cfg in zip(cart_labels, loaded_configs):
                player.load_cartridge(cfg, use_cartridge_defaults=True)
                effective_coeffs_by_label[label] = {
                    "style_coeff": float(player.style_coeff),
                    "concept_coeff": float(player.concept_coeff),
                    "logic_coeff": float(player.logic_coeff),
                }
                if cfg.slot2_cognition_bank is not None:
                    effective_coeffs_by_label[label]["slot2_coeff"] = float(player.slot2_coeff)
                if cfg.slot3_attitude_bank is not None:
                    effective_coeffs_by_label[label]["slot3_coeff"] = float(player.slot3_coeff)
                steered_resp = player.generate(prompt_text, hooks=True, max_tokens=max_tokens)
                raw_outputs[label].append(steered_resp)
    finally:
        player.remove_hooks()

    ppl_gates_by_label: Dict[str, Dict[str, Any]] = {}
    if resolved_ppl_texts:
        for label, cfg in zip(cart_labels, loaded_configs):
            ppl_cfg = cfg
            if no_slot2 or no_slot3:
                player.load_cartridge(cfg, use_cartridge_defaults=True)
                built_cfg = player._build_effective_cartridge(None)
                if built_cfg is not None:
                    ppl_cfg = built_cfg
            ppl_gates_by_label[label] = compute_perplexity_gate(
                backend=player.backend,
                model=player.model,
                tokenizer=player.tokenizer,
                texts=resolved_ppl_texts,
                cartridge=ppl_cfg,
                style_coeff=style_coeff,
                slot2_coeff=slot2_coeff,
                slot3_coeff=slot3_coeff,
                max_ppl_ratio=float(max_ppl_ratio),
            )

    # Compute deterministic hard metrics (Topic Leakage + 4-gram Repetition Collapse)
    system_order = ["Baseline"] + cart_labels
    systems_report: Dict[str, Dict[str, Any]] = {}

    base_leak = compute_topic_leakage_rate(
        raw_outputs["Baseline"], resolved_entities, prompts=eval_prompts
    )
    base_rep = compute_4gram_repetition_rate(
        raw_outputs["Baseline"], tokenizer=player.tokenizer
    )
    systems_report["Baseline"] = {
        "name": "Baseline",
        "role": "baseline",
        "version": "base",
        "architecture": _describe_architecture(None),
        "style_type": "none",
        "concept_mode": "none",
        "has_logic_prompt": False,
        "effective_coeffs": None,
        "topic_leakage": base_leak,
        "repetition_4gram": base_rep,
        "judge_vs_baseline": None,
        "responses": [
            {"prompt": p, "response": r}
            for p, r in zip(eval_prompts, raw_outputs["Baseline"])
        ],
    }

    for label, cfg in zip(cart_labels, loaded_configs):
        leak_metrics = compute_topic_leakage_rate(
            raw_outputs[label], resolved_entities, prompts=eval_prompts
        )
        rep_metrics = compute_4gram_repetition_rate(
            raw_outputs[label], tokenizer=player.tokenizer
        )
        systems_report[label] = {
            "name": label,
            "cartridge_dir": cfg.cartridge_dir,
            "role": "cartridge_v2",
            "version": cfg.version,
            "architecture": _describe_architecture(cfg),
            "style_type": cfg.style_type,
            "concept_mode": cfg.concept_mode,
            "has_logic_prompt": cfg.logic_prompt is not None,
            "effective_coeffs": effective_coeffs_by_label.get(label),
            "topic_leakage": leak_metrics,
            "repetition_4gram": rep_metrics,
            "judge_vs_baseline": None,
            "responses": [
                {"prompt": p, "response": r}
                for p, r in zip(eval_prompts, raw_outputs[label])
            ],
        }
        if label in ppl_gates_by_label:
            systems_report[label]["perplexity_gate"] = ppl_gates_by_label[label]
        if cfg.slot2_cognition_bank is not None:
            systems_report[label]["slot2_cognition"] = {
                "persona_id": cfg.slot2_cognition_bank.persona_id,
                "layers": list(cfg.slot2_cognition_bank.layers),
                "num_clusters": int(cfg.slot2_cognition_bank.num_clusters),
                "router_mode": cfg.slot2_cognition_bank.router_mode,
                "enabled": not bool(no_slot2) and bool(cfg.slot2_cognition_enabled),
            }
        if cfg.slot3_attitude_bank is not None:
            eff_lead = (
                cfg.slot3_lead_anti_spec
                if cfg.slot3_lead_anti_spec is not None
                else cfg.slot3_attitude_bank.lead_anti_spec
            )
            systems_report[label]["slot3_attitude"] = {
                "persona_id": cfg.slot3_attitude_bank.persona_id,
                "probe_layers": list(cfg.slot3_attitude_bank.probe_layers),
                "steer_layers": list(cfg.slot3_attitude_bank.steer_layers),
                "num_clusters": int(cfg.slot3_attitude_bank.num_clusters),
                "has_lead_anti": eff_lead is not None,
                "enabled": not bool(no_slot3) and bool(cfg.slot3_attitude_enabled),
            }
        if isinstance(cfg.cohab_contract, dict):
            systems_report[label]["cohab_contract"] = dict(cfg.cohab_contract)

    # Optional Metric 3: Position-Debiased Pairwise Blind LLM Judge
    active_judge_client = None
    if not skip_llm_judge:
        active_judge_client = (
            llm_client if llm_client is not None else _resolve_optional_llm_client(config_path)
        )
        if active_judge_client is None and not quiet:
            logger.info(
                "Skipping Pairwise Blind LLM Judge (no valid CARTRIDGE_LLM_API_KEY configured). "
                "Hard metrics (Topic Leakage & 4-gram Repetition) are fully computed."
            )

    pairwise_results: List[Dict[str, Any]] = []
    if active_judge_client is not None:
        # (a) Compare every Cartridge against Baseline
        for label in cart_labels:
            if not quiet:
                logger.info(f"Running Blind Pairwise Judge: '{label}' vs 'Baseline'...")
            vs_base = run_pairwise_blind_judge(
                prompts=eval_prompts,
                contender_responses=raw_outputs[label],
                opponent_responses=raw_outputs["Baseline"],
                llm_client=active_judge_client,
                contender_name=label,
                opponent_name="Baseline",
            )
            systems_report[label]["judge_vs_baseline"] = {
                k: v for k, v in vs_base.items() if k != "details"
            }
            pairwise_results.append(vs_base)

        # (b) Head-to-head Cartridge comparisons when >= 2 cartridges are provided
        if len(cart_labels) >= 2:
            for idx_other in range(1, len(cart_labels)):
                c_label, o_label = cart_labels[idx_other], cart_labels[0]
                if not quiet:
                    logger.info(f"Running Blind Pairwise Judge: '{c_label}' vs '{o_label}'...")
                h2h = run_pairwise_blind_judge(
                    prompts=eval_prompts,
                    contender_responses=raw_outputs[c_label],
                    opponent_responses=raw_outputs[o_label],
                    llm_client=active_judge_client,
                    contender_name=c_label,
                    opponent_name=o_label,
                )
                pairwise_results.append(h2h)

    report: Dict[str, Any] = {
        "meta": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "backend": player.backend.name,
            "precision": precision,
            "model_path": player.model_path,
            "is_instruct": player.is_instruct,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "num_prompts": len(eval_prompts),
            "input_source": input_source,
            "entity_lexicon": resolved_entities,
            "llm_judge_enabled": active_judge_client is not None,
        },
        "system_order": system_order,
        "systems": systems_report,
        "pairwise_judge": pairwise_results,
    }
    if resolved_ppl_texts:
        report["meta"]["ppl_texts_file"] = ppl_texts_file or "in_memory_ppl_texts"
        report["meta"]["max_ppl_ratio"] = float(max_ppl_ratio)

    md_text = format_markdown_report(report)
    report["markdown_summary"] = md_text

    if report_json:
        json_parent = os.path.dirname(os.path.abspath(report_json))
        if json_parent:
            os.makedirs(json_parent, exist_ok=True)
        serializable = {k: v for k, v in report.items() if k != "markdown_summary"}
        with open(report_json, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2, ensure_ascii=False)
        if not quiet:
            logger.info(f"Saved JSON benchmark report -> {report_json}")

    if report_md:
        md_parent = os.path.dirname(os.path.abspath(report_md))
        if md_parent:
            os.makedirs(md_parent, exist_ok=True)
        with open(report_md, "w", encoding="utf-8") as f:
            f.write(md_text)
        if not quiet:
            logger.info(f"Saved Markdown benchmark report -> {report_md}")

    if not quiet:
        print("\n" + md_text, flush=True)

    return report


def build_arg_parser(default_backend: str = "auto") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LSA-Cartridge v2 Three-Dimensional Quantitative Benchmark Pipeline (MLX & PyTorch)"
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "mlx", "torch"],
        default=default_backend,
        help=f"Execution backend ('auto' | 'mlx' | 'torch', default: '{default_backend}')",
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
        default=None,
        help="Local path or HuggingFace repo ID for the base model (inferred from cartridge if omitted)",
    )
    parser.add_argument(
        "--cartridges",
        type=str,
        nargs="+",
        required=True,
        help="One or more Cartridge directories to benchmark against Baseline",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default=None,
        help="Optional prompt file (.txt or .json); defaults to pipeline/input/modern_transfer_30.txt",
    )
    parser.add_argument(
        "--max_prompts",
        type=int,
        default=None,
        help="Optional cap on number of prompts evaluated (for rapid smoke tests)",
    )
    parser.add_argument(
        "--entity_lexicon",
        type=str,
        default=None,
        help="Optional comma-separated entity list or JSON/TXT path for Topic Leakage Rate",
    )
    parser.add_argument(
        "--content_name",
        type=str,
        default=None,
        help="Optional content name under pipeline/output/<content_name>/ for auto entity extraction",
    )
    parser.add_argument(
        "--style_coeff",
        type=float,
        default=None,
        help="Optional Style coeff override; if omitted, uses each cartridge's native manifest default",
    )
    parser.add_argument(
        "--concept_coeff",
        type=float,
        default=None,
        help="Optional Concept coeff override; if omitted, uses each cartridge's native manifest default",
    )
    parser.add_argument(
        "--logic_coeff",
        type=float,
        default=None,
        help="Optional Logic coeff override; if omitted, uses each cartridge's native manifest default",
    )
    parser.add_argument(
        "--slot2_coeff",
        type=float,
        default=None,
        help="Optional Slot 2 multi-topic cognition coeff override",
    )
    parser.add_argument(
        "--slot3_coeff",
        type=float,
        default=None,
        help="Optional Slot 3 ValueForest attitude coeff override",
    )
    parser.add_argument(
        "--no_slot2",
        action="store_true",
        help="Disable Slot 2 multi-topic cognition during evaluation",
    )
    parser.add_argument(
        "--no_slot3",
        action="store_true",
        help="Disable Slot 3 ValueForest attitude during evaluation",
    )
    parser.add_argument(
        "--cohab_mode",
        type=str,
        choices=["mode_a", "mode_b"],
        default=None,
        help="Optional Slot 2 x Slot 3 cohabitation mode override ('mode_a' | 'mode_b')",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=256,
        help="Maximum new tokens per response without artificial line truncation (default: 256)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7; 0.0 for greedy)",
    )
    parser.add_argument(
        "--instruct",
        type=str,
        choices=["auto", "true", "false"],
        default="auto",
        help="Chat template mode ('auto' | 'true' | 'false', default: 'auto')",
    )
    parser.add_argument(
        "--auto_download",
        action="store_true",
        help="Allow downloading model weights from HuggingFace Hub when not cached locally",
    )
    parser.add_argument(
        "--skip_llm_judge",
        action="store_true",
        help="Disable online Pairwise Blind LLM Judge for deterministic offline runs",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default="pipeline/config.yaml",
        help="Path to pipeline YAML config for LLM Judge credentials (default: 'pipeline/config.yaml')",
    )
    parser.add_argument(
        "--report_json",
        type=str,
        default="benchmark_report.json",
        help="Output path for structured JSON benchmark report (default: 'benchmark_report.json')",
    )
    parser.add_argument(
        "--report_md",
        type=str,
        default="benchmark_report.md",
        help="Output path for Markdown comparison table (default: 'benchmark_report.md')",
    )
    parser.add_argument(
        "--ppl_texts_file",
        type=str,
        default=None,
        help="Optional .txt or .json file of passages for Perplexity Gate evaluation",
    )
    parser.add_argument(
        "--max_ppl_ratio",
        type=float,
        default=1.25,
        help="Maximum steered/clean perplexity ratio allowed by Perplexity Gate (default: 1.25)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose per-prompt progress logs",
    )
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    default_backend: str = "auto",
) -> Dict[str, Any]:
    parser = build_arg_parser(default_backend=default_backend)
    args = parser.parse_args(argv)

    return run_evaluation(
        cartridges=args.cartridges,
        model_path=args.model_path,
        backend_name=args.backend,
        precision=args.precision,
        input_file=args.input_file,
        max_prompts=args.max_prompts,
        entity_lexicon=args.entity_lexicon,
        content_name=args.content_name,
        style_coeff=args.style_coeff,
        concept_coeff=args.concept_coeff,
        logic_coeff=args.logic_coeff,
        slot2_coeff=args.slot2_coeff,
        slot3_coeff=args.slot3_coeff,
        no_slot2=args.no_slot2,
        no_slot3=args.no_slot3,
        cohab_mode=args.cohab_mode,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        instruct_mode=args.instruct,
        auto_download=args.auto_download,
        skip_llm_judge=args.skip_llm_judge,
        config_path=args.config_path,
        report_json=args.report_json,
        report_md=args.report_md,
        ppl_texts_file=args.ppl_texts_file,
        max_ppl_ratio=args.max_ppl_ratio,
        quiet=args.quiet,
    )


if __name__ == "__main__":
    main()
