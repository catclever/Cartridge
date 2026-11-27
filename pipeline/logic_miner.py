"""
Worldview Law Extraction & Proper-Noun-Free Daily Dilemma Augmentation (`pipeline/logic_miner.py`).

[ARCHITECTURAL UPGRADE & BUG FIX - Credential Hygiene & De-Named Worldview Augmentation]
1. Problem fixed: Legacy `logic_miner.py` read `pipeline/config.yaml` via raw `yaml.safe_load`
   (bypassing `CARTRIDGE_LLM_API_KEY` / `.env` resolution) and only extracted raw book-specific
   `premise -> conclusion` chains saturated with source-book proper nouns (e.g., "小王子", "玫瑰",
   "狐狸", "B612", "猴面包树"), causing Prefix-Tuning to overfit character/entity tokens rather
   than transferable philosophical reasoning.
2. Method / logic used:
   - Uses `load_pipeline_config(config_path)` for secret-hygienic configuration loading.
   - Preserves Step 1 (`extract_logic_chains`) for backward compatibility (`"data": unique_chains`)
     and adds Step 2 (`augment_daily_dilemmas`), which distills an abstract proper-noun-free
     `worldview_summary` and synthesizes `N` (`--num_questions`, default 150) diverse modern
     everyday dilemma questions (`daily_questions`) with programmatic proper-noun filtering.
3. Caveats for subsequent development:
   - Never inject source-book proper nouns or plot props into `worldview_summary` or `daily_questions`.
   - Use `--step augment --existing_logic_json <path>` to upgrade existing `logic_data.json` /
     `logic_store.json` files without re-mining raw book chapters.
"""

import argparse
import asyncio
import json
import logging
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Set

# Add current directory to path to allow direct script execution
if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())

from pipeline.libs.config_loader import load_pipeline_config
from pipeline.libs.llm_client import LLMClient
from pipeline.libs.prompts import LOGIC_EXTRACTION_PROMPT

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Defined locally in logic_miner.py per parallel isolation contract (do not touch prompts.py)
WORLDVIEW_DISTILLATION_PROMPT = """
You are a philosophical worldview distiller.
Given a list of raw reasoning chains extracted from a literary work, perform two strict tasks:

1. **Identify Source Proper Nouns (`forbidden_proper_nouns`)**:
   List EVERY character name, planet/place code, title-specific role, and iconic story prop appearing
   in the input chains (for example: "小王子", "玫瑰", "狐狸", "B612", "猴面包树", "飞行员", "蛇",
   "国王", "点灯人", "地理学家", "实业家", "酒鬼", "Little Prince", "Rose", "Fox", "Baobab", etc.).

2. **Distill Abstract Worldview Principles (`worldview_summary`)**:
   Synthesize 6 to 10 universal, transferable philosophical principles in **{language}** that capture
   the deep value system, epistemology, and emotional logic of these chains (e.g., how time investment
   creates irreplaceable bonds and responsibility, invisible essence vs. superficial metrics, meaning
   shaped by relational care, parting and enduring memory, preserving curiosity against rigid utilitarianism).
   - **STRICT DE-NAMING RULE**: `worldview_summary` MUST NOT contain ANY source-book character names,
     planet names, or iconic story props from `forbidden_proper_nouns`. Express every principle as a
     timeless human philosophy applicable to modern everyday life.

Input Logic Chains:
{logic_chains_json}

Output strict JSON:
{{
  "forbidden_proper_nouns": ["entity1", "entity2"],
  "worldview_summary": "Cohesive multi-point worldview summary in {language}, completely free of source-book proper nouns..."
}}

**CRITICAL RULE: WRITE `worldview_summary` STRICTLY IN {language}.**
"""

DAILY_DILEMMA_SYNTHESIS_PROMPT = """
You are an everyday human dilemma designer for philosophical reasoning alignment.
Based ONLY on the abstract Worldview Principles below, synthesize **{batch_count}** diverse, open-ended
**modern everyday dilemma questions** in **{language}**.

Abstract Worldview Principles:
{worldview_summary}

Target Contemporary Life Domains for This Batch:
{theme_focus}

Strict Constraints:
1. **ZERO SOURCE-BOOK PROPER NOUNS**: You are STRICTLY FORBIDDEN from using any source-book character
   names, planet codes, or story props (Forbidden list: {forbidden_terms}). Do NOT mention fairy-tale
   planets, talking animals, or book characters.
2. **Authentic Modern Scenarios**: Frame each question as a natural, first-person contemporary dilemma
   (e.g., friendships drifting apart, career KPI/salary vs. meaningful craft, committing time to a
   relationship or pet, coping with grief or long-distance parting, digital distraction & social media
   metrics, creative hobbies dismissed as "useless" by peers).
3. **Open-Ended & Reflective**: Questions must invite thoughtful philosophical guidance rather than
   yes/no factual lookups.
4. **Language**: Every `"question"` and `"law_ref"` MUST be written strictly in **{language}**.

Output strict JSON:
{{
  "daily_questions": [
    {{
      "question": "Modern everyday dilemma question in {language}...",
      "law_ref": "Brief proper-noun-free principle reference in {language}..."
    }}
  ]
}}
"""

MODERN_DILEMMA_THEME_BUCKETS: Sequence[str] = (
    "Friendship, emotional intimacy, vulnerability, and fear of building deep mutual dependence",
    "Career trade-offs, KPI/quantification obsession, salary metrics vs. unquantifiable inner meaning",
    "Time investment, patience, rituals in relationships, and responsibility toward commitments",
    "Grief, parting, graduation/relocation, long-distance separation, and keeping memories alive",
    "Digital distraction, endless busyness, social media validation vs. quiet presence and wonder",
    "Creativity, artistic curiosity, pet/garden care, and defending 'non-utilitarian' joys in adulthood",
)

# Baseline cross-lingual proper-noun blocklist for classic literary cartridges + extensible via LLM discovery
BASELINE_FORBIDDEN_PROPER_NOUNS: Sequence[str] = (
    "小王子",
    "B612",
    "b612",
    "B-612",
    "猴面包树",
    "圣埃克苏佩里",
    "圣-埃克苏佩里",
    "Little Prince",
    "Saint-Exupéry",
    "Baobab",
    "baobab",
)


def _parse_json_safely(raw_text: str) -> Dict[str, Any]:
    """Parse JSON object from LLM response, stripping optional markdown fences if present."""
    if not raw_text:
        return {}
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        nl = cleaned.find("\n")
        if nl != -1:
            cleaned = cleaned[nl + 1 :]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}


def _contains_forbidden_noun(text: str, forbidden_nouns: Sequence[str]) -> bool:
    if not text:
        return False
    lower_text = text.lower()
    for noun in forbidden_nouns:
        n = noun.strip()
        if not n:
            continue
        if n.isascii():
            if n.lower() in lower_text:
                return True
        else:
            if n in text:
                return True
    return False


def _scrub_forbidden_nouns(text: str, forbidden_nouns: Sequence[str]) -> str:
    """Fallback sanitizer if a forbidden proper noun ever leaks into summary/law_ref text."""
    out = text
    for noun in sorted((n.strip() for n in forbidden_nouns if n and n.strip()), key=len, reverse=True):
        if noun in out:
            out = out.replace(noun, "重要之物")
    return out


class LogicMiner:
    def __init__(
        self,
        config_path: str = "pipeline/config.yaml",
        output_dir: str = "pipeline/output",
        language: str = "Simplified Chinese",
        llm_client: Optional[LLMClient] = None,
    ):
        self.config_path = config_path
        self.output_dir = output_dir
        self.language = language
        os.makedirs(output_dir, exist_ok=True)

        if llm_client is not None:
            self.llm = llm_client
        else:
            config = load_pipeline_config(config_path)
            self.llm = LLMClient(config.get("llm") or {})
        logger.info(f"Initialized Logic Miner with Language: {language}")

    def load_book_chapters(self, filename: str) -> List[str]:
        """Load the source book text and split into ~3000-character chunks."""
        if not os.path.exists(filename):
            raise FileNotFoundError(f"Book file not found: {filename}")

        with open(filename, "r", encoding="utf-8") as f:
            content = f.read()

        chunk_size = 3000
        chunks = [content[i : i + chunk_size] for i in range(0, len(content), chunk_size)]
        logger.info(f"Loaded {filename} and split into {len(chunks)} chunks.")
        return chunks

    async def extract_logic_chains(self, chunk: str, sem: asyncio.Semaphore) -> List[Dict[str, str]]:
        """Ask LLM to extract premise-conclusion-reason logic chains from a text chunk."""
        async with sem:
            prompt = LOGIC_EXTRACTION_PROMPT.format(text=chunk, language=self.language)
            try:
                content = await self.llm.chat(
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                    json_mode=True,
                )
                if not content:
                    return []

                data = _parse_json_safely(content)
                chains = data.get("logic_chains", [])
                if not isinstance(chains, list):
                    return []

                valid_chains = [
                    {
                        "premise": str(c["premise"]).strip(),
                        "conclusion": str(c["conclusion"]).strip(),
                        "reason": str(c.get("reason", "")).strip(),
                    }
                    for c in chains
                    if isinstance(c, dict) and c.get("premise") and c.get("conclusion")
                ]
                return valid_chains
            except Exception as e:
                logger.error(f"Logic extraction failed: {e}")
                return []

    async def extract_all_from_book(
        self,
        filename: str,
        concurrency: int = 3,
    ) -> List[Dict[str, str]]:
        """Run Step 1 across all book chunks and deduplicate extracted logic chains."""
        chunks = self.load_book_chapters(filename)
        logger.info(f"Starting Logic Mining on {len(chunks)} chunks...")
        sem = asyncio.Semaphore(max(1, int(concurrency)))

        tasks = [self.extract_logic_chains(chunk, sem) for chunk in chunks]
        results = await asyncio.gather(*tasks)
        all_chains = [chain for batch in results for chain in batch]

        logger.info(f"Extracted {len(all_chains)} total logic chains. Deduplicating...")
        unique_chains: List[Dict[str, str]] = []
        seen_premises: Set[str] = set()
        for chain in all_chains:
            key = chain["premise"][:20]
            if key not in seen_premises:
                unique_chains.append(chain)
                seen_premises.add(key)

        logger.info(f"Final Count after deduplication: {len(unique_chains)}")
        return unique_chains

    @staticmethod
    def _build_fallback_worldview_summary(
        logic_chains: Sequence[Dict[str, Any]],
        forbidden_nouns: Sequence[str],
    ) -> str:
        """Deterministic proper-noun-scrubbed fallback summary if LLM distillation returns empty."""
        lines: List[str] = []
        for chain in logic_chains[:12]:
            conclusion = str(chain.get("conclusion", "")).strip()
            reason = str(chain.get("reason", "")).strip()
            piece = f"{conclusion}（{reason}）" if reason else conclusion
            piece = _scrub_forbidden_nouns(piece, forbidden_nouns).strip()
            if piece and piece not in lines:
                lines.append(piece)
        return "\n".join(f"{idx + 1}. {line}" for idx, line in enumerate(lines))

    async def augment_daily_dilemmas(
        self,
        logic_chains: Sequence[Dict[str, Any]],
        num_questions: int = 150,
        batch_size: int = 30,
        concurrency: int = 3,
        forbidden_nouns: Optional[Sequence[str]] = None,
        source_hint: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Step 2: Distill a proper-noun-free `worldview_summary` from `logic_chains` and synthesize
        `num_questions` modern everyday dilemma questions (`[{"question": ..., "law_ref": ...}]`).
        """
        target_n = max(1, int(num_questions))
        eff_batch_size = max(1, min(int(batch_size), target_n))

        forbidden_set: Set[str] = set(BASELINE_FORBIDDEN_PROPER_NOUNS)
        if forbidden_nouns:
            for n in forbidden_nouns:
                if n and str(n).strip():
                    forbidden_set.add(str(n).strip())
        if source_hint:
            stem = os.path.splitext(os.path.basename(source_hint))[0].strip()
            if len(stem) >= 2 and stem.lower() not in {"input", "book", "logic_data", "logic_store"}:
                forbidden_set.add(stem)

        # Sample up to 60 representative chains so prompt fits comfortably in context window
        sampled_chains = list(logic_chains[:60])
        chains_json = json.dumps(sampled_chains, ensure_ascii=False, indent=2)

        distill_prompt = WORLDVIEW_DISTILLATION_PROMPT.format(
            logic_chains_json=chains_json,
            language=self.language,
        )
        distill_raw = await self.llm.chat(
            messages=[{"role": "user", "content": distill_prompt}],
            temperature=0.3,
            json_mode=True,
        )
        distill_data = _parse_json_safely(distill_raw)

        llm_forbidden = distill_data.get("forbidden_proper_nouns", [])
        if isinstance(llm_forbidden, list):
            for item in llm_forbidden:
                if isinstance(item, str) and len(item.strip()) >= 1:
                    forbidden_set.add(item.strip())

        forbidden_list = sorted(forbidden_set)
        worldview_summary = str(distill_data.get("worldview_summary", "")).strip()
        if isinstance(distill_data.get("principles"), list) and not worldview_summary:
            worldview_summary = "\n".join(
                f"{i + 1}. {str(p).strip()}"
                for i, p in enumerate(distill_data["principles"])
                if str(p).strip()
            )
        if not worldview_summary:
            worldview_summary = self._build_fallback_worldview_summary(sampled_chains, forbidden_list)
        elif _contains_forbidden_noun(worldview_summary, forbidden_list):
            worldview_summary = _scrub_forbidden_nouns(worldview_summary, forbidden_list)

        collected: List[Dict[str, str]] = []
        seen_questions: Set[str] = set()

        def _ingest_candidates(raw_items: Any) -> int:
            if not isinstance(raw_items, list):
                return 0
            added = 0
            for entry in raw_items:
                if not isinstance(entry, dict):
                    continue
                q_text = str(entry.get("question", "")).strip()
                law_ref = str(entry.get("law_ref", entry.get("principle", ""))).strip()
                if not q_text:
                    continue
                if _contains_forbidden_noun(q_text, forbidden_list):
                    logger.debug(f"Filtered proper-noun-contaminated question: {q_text}")
                    continue
                if _contains_forbidden_noun(law_ref, forbidden_list):
                    law_ref = _scrub_forbidden_nouns(law_ref, forbidden_list)
                norm_key = "".join(q_text.split()).lower()
                if norm_key in seen_questions:
                    continue
                seen_questions.add(norm_key)
                collected.append(
                    {
                        "question": q_text,
                        "law_ref": law_ref or worldview_summary.splitlines()[0][:80],
                    }
                )
                added += 1
            return added

        # Accept pre-bundled questions if returned in single-shot mock/response
        if "daily_questions" in distill_data:
            _ingest_candidates(distill_data.get("daily_questions"))

        sem = asyncio.Semaphore(max(1, int(concurrency)))
        forbidden_str = ", ".join(forbidden_list) if forbidden_list else "any source-book names"

        async def _synthesize_batch(req_count: int, bucket_idx: int) -> List[Dict[str, Any]]:
            async with sem:
                theme_focus = MODERN_DILEMMA_THEME_BUCKETS[
                    bucket_idx % len(MODERN_DILEMMA_THEME_BUCKETS)
                ]
                # Request a ~10% buffer when req_count >= 10 to absorb dedup/filter drops
                ask_count = req_count + (max(2, req_count // 10) if req_count >= 10 else 0)
                prompt = DAILY_DILEMMA_SYNTHESIS_PROMPT.format(
                    batch_count=ask_count,
                    language=self.language,
                    worldview_summary=worldview_summary,
                    theme_focus=theme_focus,
                    forbidden_terms=forbidden_str,
                )
                try:
                    resp = await self.llm.chat(
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.7,
                        json_mode=True,
                    )
                    parsed = _parse_json_safely(resp)
                    items = parsed.get("daily_questions", parsed.get("questions", []))
                    return items if isinstance(items, list) else []
                except Exception as e:
                    logger.error(f"Daily dilemma synthesis batch failed: {e}")
                    return []

        bucket_cursor = 0
        max_rounds = 3
        for _round in range(max_rounds):
            remaining = target_n - len(collected)
            if remaining <= 0:
                break
            num_batches = math.ceil(remaining / eff_batch_size)
            batch_tasks = []
            for b in range(num_batches):
                cnt = min(eff_batch_size, remaining - b * eff_batch_size)
                if cnt <= 0:
                    break
                batch_tasks.append(_synthesize_batch(cnt, bucket_cursor))
                bucket_cursor += 1

            batch_outputs = await asyncio.gather(*batch_tasks)
            round_added = sum(_ingest_candidates(items) for items in batch_outputs)
            if round_added == 0:
                break

        daily_questions = collected[:target_n]
        logger.info(
            f"Augmented worldview summary ({len(worldview_summary)} chars) "
            f"and {len(daily_questions)}/{target_n} clean daily dilemma questions."
        )
        return {
            "worldview_summary": worldview_summary,
            "daily_questions": daily_questions,
        }

    async def run(
        self,
        filename: Optional[str] = None,
        step: str = "all",
        num_questions: int = 150,
        existing_logic_json: Optional[str] = None,
        output_json: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute Logic Mining pipeline:
          - `step == 'extract'`: Extract raw `logic_chains` from `filename`.
          - `step == 'augment'`: Distill `worldview_summary` + synthesize `daily_questions` from
            `existing_logic_json` (or `output_dir/<book>/logic_data.json`).
          - `step == 'all'`: Run Step 1 (`extract`) followed by Step 2 (`augment`).
        """
        step_mode = (step or "all").strip().lower()
        if step_mode not in ("extract", "augment", "all"):
            raise ValueError(f"Unsupported --step '{step}'. Expected 'extract', 'augment', or 'all'.")

        existing_payload: Dict[str, Any] = {}
        resolved_existing_path: Optional[str] = existing_logic_json

        if resolved_existing_path is None and step_mode == "augment" and filename:
            if filename.endswith(".json") and os.path.isfile(filename):
                resolved_existing_path = filename
            else:
                base_name = os.path.splitext(os.path.basename(filename))[0]
                cand = os.path.join(self.output_dir, base_name, "logic_data.json")
                if os.path.isfile(cand):
                    resolved_existing_path = cand

        if resolved_existing_path:
            if not os.path.isfile(resolved_existing_path):
                raise FileNotFoundError(f"Existing logic JSON not found: {resolved_existing_path}")
            with open(resolved_existing_path, "r", encoding="utf-8") as f:
                existing_payload = json.load(f)

        # Step 1: Extract or reuse logic_chains
        if step_mode in ("extract", "all") and not (step_mode == "all" and resolved_existing_path and not filename):
            if not filename:
                raise ValueError("`filename` is required when running `--step extract` or `--step all` without `--existing_logic_json`.")
            unique_chains = await self.extract_all_from_book(filename)
            source_ref = filename
        else:
            unique_chains = list(existing_payload.get("data", []))
            source_ref = str(
                existing_payload.get("meta", {}).get("source", filename or resolved_existing_path or "unknown")
            )

        meta: Dict[str, Any] = dict(existing_payload.get("meta") or {})
        meta.update(
            {
                "source": source_ref,
                "count": len(unique_chains),
                "language": self.language,
            }
        )

        final_dataset: Dict[str, Any] = {"meta": meta}

        # Step 2: Augment worldview summary + daily dilemma questions
        if step_mode in ("augment", "all"):
            augmented = await self.augment_daily_dilemmas(
                logic_chains=unique_chains,
                num_questions=num_questions,
                source_hint=source_ref,
            )
            final_dataset["worldview_summary"] = augmented["worldview_summary"]
            final_dataset["daily_questions"] = augmented["daily_questions"]
            final_dataset["meta"]["daily_questions_count"] = len(augmented["daily_questions"])
        else:
            if "worldview_summary" in existing_payload:
                final_dataset["worldview_summary"] = existing_payload["worldview_summary"]
            if "daily_questions" in existing_payload:
                final_dataset["daily_questions"] = existing_payload["daily_questions"]

        # Preserve v1 backward-compatible "data" key
        final_dataset["data"] = unique_chains

        # Determine output path
        if output_json:
            output_path = output_json
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        elif filename and not filename.endswith(".json"):
            base_name = os.path.splitext(os.path.basename(filename))[0]
            content_out_dir = os.path.join(self.output_dir, base_name)
            os.makedirs(content_out_dir, exist_ok=True)
            output_path = os.path.join(content_out_dir, "logic_data.json")
        elif resolved_existing_path:
            output_path = resolved_existing_path
        else:
            os.makedirs(self.output_dir, exist_ok=True)
            output_path = os.path.join(self.output_dir, "logic_data.json")

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(final_dataset, f, indent=2, ensure_ascii=False)

        logger.info(f"Logic Miner ({step_mode}) complete. Saved to {output_path}")
        return final_dataset


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Logic Miner v2: Worldview Law Extraction + De-Named Daily Dilemma Augmentation"
    )
    parser.add_argument(
        "filename",
        nargs="?",
        default=None,
        help="Path to input source book text file (optional when --step augment --existing_logic_json is used)",
    )
    parser.add_argument(
        "--language",
        default="Simplified Chinese",
        help="Target output language (e.g. 'Simplified Chinese', 'French', 'English')",
    )
    parser.add_argument(
        "--config",
        default="pipeline/config.yaml",
        help="Path to pipeline config YAML",
    )
    parser.add_argument(
        "--output_dir",
        default="pipeline/output",
        help="Root output directory for mined JSON artifacts",
    )
    parser.add_argument(
        "--step",
        choices=["extract", "augment", "all"],
        default="all",
        help="Pipeline stage to run: 'extract' (raw chains), 'augment' (worldview + daily dilemmas), or 'all'",
    )
    parser.add_argument(
        "--num_questions",
        type=int,
        default=150,
        help="Number of proper-noun-free modern everyday dilemma questions to synthesize (default: 150)",
    )
    parser.add_argument(
        "--existing_logic_json",
        type=str,
        default=None,
        help="Path to an already-mined logic_data.json / logic_store.json to augment without re-reading raw book",
    )
    return parser


if __name__ == "__main__":
    arg_parser = build_arg_parser()
    cli_args = arg_parser.parse_args()

    if cli_args.step in ("extract", "all") and not cli_args.filename and not cli_args.existing_logic_json:
        arg_parser.error("`filename` is required unless `--existing_logic_json` is provided.")

    miner = LogicMiner(
        config_path=cli_args.config,
        output_dir=cli_args.output_dir,
        language=cli_args.language,
    )
    asyncio.run(
        miner.run(
            filename=cli_args.filename,
            step=cli_args.step,
            num_questions=cli_args.num_questions,
            existing_logic_json=cli_args.existing_logic_json,
        )
    )
