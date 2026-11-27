import asyncio
import json
import logging
import yaml
import os
import sys

# Add current directory to path to allow imports
sys.path.append(os.getcwd())

from pipeline.libs.llm_client import LLMClient
from pipeline.libs.text_cleaner import clean_and_structure
from pipeline.libs.prompts import STYLE_SELECTION_PROMPT, NEGATIVE_GEN_PROMPT

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("style_miner")

class StyleMiner:
    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.llm = LLMClient(self.config['llm'])
        self.output_dir = "pipeline/output"
        os.makedirs(self.output_dir, exist_ok=True)

    async def select_from_chapter(self, chapter_text: str, sem: asyncio.Semaphore) -> list:
        """Ask LLM to select top sentences from a chapter chunk."""
        async with sem:
            # Limit chapter text length if necessary to avoid context overflow
            # GLM-4 has 128k context so 4000 chars is fine
            # We strip whitespace and ensure it's not empty
            if not chapter_text.strip():
                return []
                
            prompt = STYLE_SELECTION_PROMPT.format(text=chapter_text[:5000])
            
            try:
                content = await self.llm.chat(
                    messages=[{"role": "user", "content": prompt}],
                    json_mode=True
                )
                logger.info(f"Raw Selection Response: {content[:200]}...") # Changed to INFO to see it
                data = json.loads(content)
                return data.get("selected_sentences", [])
            except Exception as e:
                logger.error(f"Error extracting from chapter: {e}. Content: {content[:100] if 'content' in locals() else 'None'}")
                return []

    async def generate_negative(self, sentence: str, sem: asyncio.Semaphore) -> dict:
        """Generate negative sample (neutralized version)."""
        async with sem:
            prompt = NEGATIVE_GEN_PROMPT.format(sentence=sentence, language="Simplified Chinese")
            try:
                content = await self.llm.chat(
                    messages=[{"role": "user", "content": prompt}],
                    json_mode=True
                )
                logger.info(f"Raw Neg Gen Response: {content[:100]}...")
                data = json.loads(content)
                neg = data.get("negative") or data.get("neutral") or "" # Try fallback keys
                return {
                    "positive": sentence,
                    "negative": neg,
                    "reason": data.get("reason", "")
                }
            except Exception as e:
                logger.error(f"Error generating negative for '{sentence[:20]}...': {e}")
                return None

    async def run_selection(self, filename: str) -> str:
        """Step 1: Select candidates and save to intermediate file."""
        filepath = os.path.join("pipeline/input", filename)
        logger.info(f"Loading book: {filepath}")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            raw_text = f.read()

        logger.info("Splitting text into chapters...")
        book_data = clean_and_structure(raw_text)
        chapters = [ch['full_text'] for ch in book_data['chapters']]
        
        logger.info(f"Selecting sentences from {len(chapters)} chapters...")
        sem = asyncio.Semaphore(2) 
        tasks = [self.select_from_chapter(ch, sem) for ch in chapters]
        results = await asyncio.gather(*tasks)
        
        all_candidates = []
        seen = set()
        for res in results:
            for s in res:
                s_clean = s.strip()
                if len(s_clean) > 10 and s_clean not in seen:
                    seen.add(s_clean)
                    all_candidates.append(s_clean)

        logger.info(f"Total Unique Sentences Selected: {len(all_candidates)}")
        
        # Save intermediate
        base_name = os.path.splitext(os.path.basename(filename))[0]
        content_out_dir = os.path.join(self.output_dir, base_name)
        os.makedirs(content_out_dir, exist_ok=True)
        candidate_file = os.path.join(content_out_dir, "candidates.json")
        
        with open(candidate_file, 'w', encoding='utf-8') as f:
            json.dump({
                "source": filename,
                "count": len(all_candidates),
                "candidates": all_candidates
            }, f, indent=2, ensure_ascii=False)
            
        logger.info(f"Selection Complete. Saved {len(all_candidates)} candidates to {candidate_file}")
        return candidate_file

    async def run_generation(self, candidate_file: str):
        """Step 2: Load candidates and generate negative samples."""
        if not os.path.exists(candidate_file):
            logger.error(f"Candidate file not found: {candidate_file}")
            return

        with open(candidate_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        candidates = data.get("candidates", [])
        source_name = data.get("source", "unknown")
        
        # Limit to 100 for now
        target_list = candidates[:100]
        
        logger.info(f"Generating negative samples for {len(target_list)} sentences...")
        sem_gen = asyncio.Semaphore(5)
        
        gen_tasks = [self.generate_negative(s, sem_gen) for s in target_list]
        gen_results = await asyncio.gather(*gen_tasks)
        
        final_data = [x for x in gen_results if x and x['negative']]
        
        # Save Final
        # Save Final
        base_name = os.path.splitext(os.path.basename(source_name))[0]
        content_out_dir = os.path.join(self.output_dir, base_name)
        os.makedirs(content_out_dir, exist_ok=True)
        output_file = os.path.join(content_out_dir, "style_data.json") 
        # Check if we should append or overwrite. For now overwrite.
        
        output_data = {
            "meta": {
                "source": source_name,
                "count": len(final_data)
            },
            "data": final_data
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
            
        logger.info(f"Generation Complete. Saved {len(final_data)} items to {output_file}")

    async def run(self, filename: str, step: str = "all"):
        if step in ["selection", "all"]:
            candidate_file = await self.run_selection(filename)
            
        if step in ["generation", "all"]:
            if step == "generation":
                # Must determine candidate filename from input filename
                base_name = os.path.splitext(os.path.basename(filename))[0]
                content_out_dir = os.path.join(self.output_dir, base_name)
                os.makedirs(content_out_dir, exist_ok=True)
                candidate_file = os.path.join(content_out_dir, "candidates.json")
            
            await self.run_generation(candidate_file)


import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Style Miner Pipeline")
    parser.add_argument("filename", help="Input filename in pipeline/input")
    parser.add_argument("--step", choices=["selection", "generation", "all"], default="all", help="Pipeline step to run")
    
    args = parser.parse_args()
    
    miner = StyleMiner("pipeline/config.yaml")
    asyncio.run(miner.run(args.filename, args.step))
