import os
import sys
import argparse
import asyncio
import json
import logging
import yaml
from typing import List, Dict

# Add current directory to path to allow imports
sys.path.append(os.getcwd())

from pipeline.libs.llm_client import LLMClient
from pipeline.libs.prompts import LOGIC_EXTRACTION_PROMPT

# Configure Logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class LogicMiner:
    def __init__(self, config_path: str = "pipeline/config.yaml", output_dir: str = "pipeline/output", language: str = "Simplified Chinese"):
        self.output_dir = output_dir
        self.language = language
        os.makedirs(output_dir, exist_ok=True)
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
            
        self.llm = LLMClient(config['llm'])
        logger.info(f"Initialized Logic Miner with Language: {language}")

    def load_book_chapters(self, filename: str) -> List[str]:
        """Loads the book and splits it into chapters (simple logic for now)."""
        if not os.path.exists(filename):
            raise FileNotFoundError(f"Book file not found: {filename}")
            
        with open(filename, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Simple splitting by "Chapter" or similar structure if possible.
        # For "The Little Prince" (Chinese), chapters might be marked by numbers or spacing.
        # We will fallback to fixed-size chunks if explicit chapter markers are unclear.
        # Given previous experience with style miner, simple chunking worked okay.
        # But prompts suggest "Chapter". Let's try to split by empty lines or just large chunks ~2000 chars.
        
        # Simple chunking approach (aligned with Keyword Miner strategy)
        chunk_size = 3000
        chunks = [content[i:i+chunk_size] for i in range(0, len(content), chunk_size)]
        
        logger.info(f"Loaded {filename} and split into {len(chunks)} chunks.")
        return chunks

    async def extract_logic_chains(self, chunk: str, sem: asyncio.Semaphore) -> List[Dict]:
        """Ask LLM to extract premise-conclusion logic chains from a text chunk."""
        async with sem:
            prompt = LOGIC_EXTRACTION_PROMPT.format(text=chunk, language=self.language)
            try:
                content = await self.llm.chat(
                    messages=[{"role": "user", "content": prompt}],
                    # model=self.llm.config['llm']['model'], # Use default from config
                    temperature=0.3, # Slightly lower temp for logic
                    json_mode=True
                )
                
                if not content:
                    return []
                
                data = json.loads(content)
                chains = data.get("logic_chains", [])
                
                # Basic validation
                valid_chains = [
                    c for c in chains 
                    if c.get("premise") and c.get("conclusion")
                ]
                
                return valid_chains

            except json.JSONDecodeError:
                logger.error("Failed to parse LLM JSON response for Logic extraction.")
                return []
            except Exception as e:
                logger.error(f"Logic extraction failed: {e}")
                return []

    async def run(self, filename: str):
        chunks = self.load_book_chapters(filename)
        
        logger.info(f"Starting Logic Mining on {len(chunks)} chunks...")
        
        # Concurrency control
        sem = asyncio.Semaphore(3) # Safe limit based on previous experience
        
        tasks = [self.extract_logic_chains(chunk, sem) for chunk in chunks]
        results = await asyncio.gather(*tasks)
        
        # Flatten results
        all_chains = [chain for batch in results for chain in batch]
        
        logger.info(f"Extracted {len(all_chains)} total logic chains. Deduplicating...")
        
        # Deduplication (Simple string matching on premise)
        unique_chains = []
        seen_premises = set()
        
        for chain in all_chains:
            # We use a simplified premise key for dedup
            key = chain['premise'][:20] 
            if key not in seen_premises:
                unique_chains.append(chain)
                seen_premises.add(key)
        
        logger.info(f"Final Count after deduplication: {len(unique_chains)}")
        
        # Save Output
        final_dataset = {
            "meta": {
                "source": filename,
                "count": len(unique_chains),
                "language": self.language
            },
            "data": unique_chains
        }
        
        base_name = os.path.splitext(os.path.basename(filename))[0]
        output_path = os.path.join(self.output_dir, f"{base_name}_logic_data.json")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(final_dataset, f, indent=2, ensure_ascii=False)
            
        logger.info(f"Logic extraction complete. Saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Logic Miner for Extraction Worldview/Reasoning Chains")
    parser.add_argument("filename", help="Path to input text file")
    parser.add_argument("--language", default="Simplified Chinese", help="Target output language (e.g. 'Simplified Chinese', 'French', 'English')")
    
    args = parser.parse_args()
    
    miner = LogicMiner(language=args.language)
    asyncio.run(miner.run(args.filename))
