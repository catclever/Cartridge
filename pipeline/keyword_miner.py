import asyncio
import json
import logging
import yaml
import os
import sys
from collections import Counter

# Add current directory to path
sys.path.append(os.getcwd())

from pipeline.libs.llm_client import LLMClient
from pipeline.libs.text_cleaner import clean_and_structure
from pipeline.libs.prompts import KEYWORD_DISCOVERY_PROMPT, CONTEXT_GEN_PROMPT, KEYWORD_REFINEMENT_PROMPT

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("keyword_miner")

class KeywordMiner:
    def __init__(self, config_path: str, language: str = "Simplified Chinese"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.llm = LLMClient(self.config['llm'])
        self.language = language
        self.input_dir = "pipeline/input"
        self.output_dir = "pipeline/output"
        os.makedirs(self.output_dir, exist_ok=True)
        # Add language to logger
        logger.info(f"Initialized Keyword Miner V2. Language: {language}")

    async def extract_keywords_from_chunk(self, chunk: str, semaphore: asyncio.Semaphore) -> list:
        async with semaphore:
            # We treat the chunk as a large context window
            prompt = KEYWORD_DISCOVERY_PROMPT.format(text=chunk[:4000], language=self.language) 
            
            try:
                response = await self.llm.chat(
                    messages=[{"role": "user", "content": prompt}],
                    json_mode=True
                )
                data = json.loads(response)
                return data.get("terms", [])
            except Exception as e:
                logger.error(f"Error extracting keywords: {e}")
                return []

    async def refine_terms(self, raw_counts: Counter) -> list:
        """Phase 1.5: Semantic Deduplication and Formatting"""
        logger.info("Refining terms with LLM...")
        
        # Format list for prompt: "Term (Count)"
        # We only take top N to fit in context window if needed, but 49 terms is small.
        # Let's say we had 300 candidates.
        sorted_candidates = raw_counts.most_common(200) 
        input_list_str = ", ".join([f"{term} ({count})" for term, count in sorted_candidates])
        
        prompt = KEYWORD_REFINEMENT_PROMPT.format(
            terms_list=input_list_str, 
            language=self.language
        )
        
        try:
            response = await self.llm.chat(
                messages=[{"role": "user", "content": prompt}],
                # model=self.llm.config['llm']['model'], # Fallback to default
                json_mode=True
            )
            data = json.loads(response)
            cleaned = data.get("cleaned_terms", [])
            logger.info(f"Refinement complete. Reduced {len(sorted_candidates)} -> {len(cleaned)} terms.")
            return cleaned
        except Exception as e:
            logger.error(f"Refinement failed: {e}")
            return []

    async def generate_contexts(self, term_obj: dict, semaphore: asyncio.Semaphore) -> dict:
        term = term_obj.get("term")
        async with semaphore:
            prompt = CONTEXT_GEN_PROMPT.format(term=term, language=self.language)
            try:
                response = await self.llm.chat(
                    messages=[{"role": "user", "content": prompt}],
                    json_mode=True
                )
                data = json.loads(response)
                return {
                    "term": term,
                    "count": term_obj.get("count", 1), # Pass through count
                    "type": term_obj.get("type", "Unknown"),
                    "book_style": data.get("book_style", ""),
                    "dictionary_style": data.get("dictionary_style", "")
                }
            except Exception as e:
                logger.error(f"Error generating context for {term}: {e}")
                return None

    def get_checkpoint_path(self, filename: str, suffix: str) -> str:
        base_name = os.path.splitext(os.path.basename(filename))[0]
        content_out_dir = os.path.join(self.output_dir, base_name)
        os.makedirs(content_out_dir, exist_ok=True)
        return os.path.join(content_out_dir, f".checkpoint_{suffix}.json")

    def load_checkpoint(self, filepath: str) -> dict:
        if os.path.exists(filepath):
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load checkpoint {filepath}: {e}")
        return {}

    def save_checkpoint(self, filepath: str, data: dict):
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Failed to save checkpoint {filepath}: {e}")

    async def run(self, filename: str):
        # 1. Load Data
        filepath = os.path.join(self.input_dir, filename)
        if not os.path.exists(filepath):
             # Try root if input dir fail
             filepath = filename

        with open(filepath, 'r', encoding='utf-8') as f:
            raw_text = f.read()
            
        # 2. Structure
        book_data = clean_and_structure(raw_text)
        chapters = [ch['full_text'] for ch in book_data['chapters']]
        
        logger.info(f"Mining keywords from {len(chapters)} chapters...")
        
        # --- Checkpoint 1: Discovery (Raw Counts) ---
        cp_discovery_path = self.get_checkpoint_path(filename, "discovery_v2")
        discovery_data = self.load_checkpoint(cp_discovery_path)
        
        raw_counts = Counter()
        
        if discovery_data and discovery_data.get('completed', False):
            logger.info("Loaded complete raw discovery from checkpoint.")
            raw_counts = Counter(discovery_data['counts'])
        else:
            sem = asyncio.Semaphore(3)
            discovery_tasks = [self.extract_keywords_from_chunk(ch, sem) for ch in chapters]
            results = await asyncio.gather(*discovery_tasks)
            
            for res in results:
                raw_counts.update(res)
            
            logger.info(f"Found {len(raw_counts)} unique raw candidates.")
            # Save checkpoint
            self.save_checkpoint(cp_discovery_path, {'counts': dict(raw_counts), 'completed': True})

        # --- Checkpoint 1.5: Refinement (New Step) ---
        cp_refined_path = self.get_checkpoint_path(filename, "refined_v2")
        refined_data = self.load_checkpoint(cp_refined_path)
        
        final_terms_list = [] # List of dicts {term, count, type}
        
        if refined_data and refined_data.get('completed', False):
            logger.info("Loaded refined terms from checkpoint.")
            final_terms_list = refined_data['terms']
        else:
            final_terms_list = await self.refine_terms(raw_counts)
            if not final_terms_list:
                logger.error("Refinement returned empty list. distinct extraction failed.")
                return 

            self.save_checkpoint(cp_refined_path, {'terms': final_terms_list, 'completed': True})

        # --- Checkpoint 2: Context Generation ---
        cp_context_path = self.get_checkpoint_path(filename, "context_v2")
        context_map = self.load_checkpoint(cp_context_path) # {term: result_dict}
        
        # Filter: ensure we only output contexts for terms in our final list
        target_terms_map = {item['term']: item for item in final_terms_list}
        pending_inputs = [item for item in final_terms_list if item['term'] not in context_map]
        
        logger.info(f"Generating contexts. Total Targets: {len(final_terms_list)}, Completed: {len(context_map)}, Pending: {len(pending_inputs)}")
        
        if pending_inputs:
            sem = asyncio.Semaphore(3) 
            
            batch_size = 5
            for i in range(0, len(pending_inputs), batch_size):
                batch = pending_inputs[i:i+batch_size]
                logger.info(f"Processing batch {i//batch_size + 1}...")
                
                tasks = [self.generate_contexts(item, sem) for item in batch]
                batch_results = await asyncio.gather(*tasks)
                
                for res in batch_results:
                    if res:
                        context_map[res['term']] = res
                
                self.save_checkpoint(cp_context_path, context_map)
        
        # 6. Save Final
        valid_data = list(context_map.values())
        # Sort by count descending
        valid_data.sort(key=lambda x: x.get('count', 0), reverse=True)
        
        output_data = {
            "meta": {
                "source": filename,
                "count": len(valid_data),
                "language": self.language
            },
            "data": valid_data
        }
        
        base_name = os.path.splitext(os.path.basename(filename))[0]
        content_out_dir = os.path.join(self.output_dir, base_name)
        os.makedirs(content_out_dir, exist_ok=True)
        output_path = os.path.join(content_out_dir, "keyword_data.json")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
            
        logger.info(f"Keyword mining V2 complete. Saved to {output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python pipeline/keyword_miner.py <filename> [--language <lang>]")
        sys.exit(1)
        
    filename = sys.argv[1]
    
    # Simple arg parsing
    language = "Simplified Chinese"
    if "--language" in sys.argv:
        idx = sys.argv.index("--language")
        if idx + 1 < len(sys.argv):
            language = sys.argv[idx + 1]
            
    # We strip args that are not filename if mixed (lazy approach)
    # Ideally use argparse but strictly keeping signature close to before
    
    miner = KeywordMiner("pipeline/config.yaml", language=language)
    asyncio.run(miner.run(filename))
