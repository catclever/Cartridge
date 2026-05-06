import asyncio
import logging
import yaml
import sys
import os

# Ensure we can import from pipeline
sys.path.append(os.getcwd())

from pipeline.libs.llm_client import LLMClient

# Setup simple logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("debug")

async def test():
    with open("pipeline/config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    client = LLMClient(config["llm"])
    print(f"Testing format: {client.format} with URL: {client.base_url}")
    
    try:
        response = await client.chat([{"role": "user", "content": "Say hello in JSON format: {'msg': 'hello'}"}])
        print(f"Response: {response}")
    except Exception as e:
        print(f"Failed: {e}")

if __name__ == "__main__":
    asyncio.run(test())
