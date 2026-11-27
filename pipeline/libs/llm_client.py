import json
import logging
import os
from typing import Any, Dict, List, Optional

import httpx

try:
    from pipeline.libs.config_loader import (
        is_placeholder_secret,
        load_dotenv_if_present,
        resolve_secret_value,
    )
except ImportError:
    from .config_loader import (  # type: ignore
        is_placeholder_secret,
        load_dotenv_if_present,
        resolve_secret_value,
    )

logger = logging.getLogger("llm_client")


class BaseClient:
    def __init__(self, api_key: str, base_url: str, timeout: float = 60.0):
        self.api_key = api_key
        # Gemini often uses a different URL structure, so we handle base_url carefully
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _get_client(self, headers: Optional[Dict] = None) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=self.timeout, headers=headers)


# [SECURITY FIX - Automatic Env / .env Fallback in LLMClient & EmbeddingClient]
# 1. Problem fixed: Callers passing raw `yaml.safe_load("pipeline/config.yaml")["llm"]` got an empty
#    or placeholder `api_key` once hardcoded secrets were scrubbed from `pipeline/config.yaml`.
# 2. Method / logic used: Both `LLMClient` and `EmbeddingClient` automatically invoke
#    `load_dotenv_if_present()` and `resolve_secret_value()` to fall back to
#    `CARTRIDGE_LLM_API_KEY` / `CARTRIDGE_EMBEDDING_API_KEY` whenever `config.get("api_key")`
#    is empty, `"YOUR_API_KEY_HERE"`, or `${...}`.
# 3. Caveats: Explicit non-placeholder `api_key` passed in `config` still works for custom overrides;
#    pass `dotenv_path` if testing against a custom temporary `.env` file.
class LLMClient(BaseClient):
    """
    Client for Chat Completions (Generation).
    Supports: OpenAI, Anthropic, Gemini
    """

    def __init__(self, config: Dict[str, Any], dotenv_path: Optional[str] = ".env"):
        raw_key = config.get("api_key", "")
        if is_placeholder_secret(raw_key) and dotenv_path:
            load_dotenv_if_present(dotenv_path)
        resolved_key = resolve_secret_value(raw_key, "CARTRIDGE_LLM_API_KEY")
        if not resolved_key:
            resolved_key = os.environ.get("CARTRIDGE_LLM_API_KEY", "")

        super().__init__(
            api_key=resolved_key,
            base_url=config.get("base_url", ""),
            timeout=float(config.get("timeout", 60.0)),
        )
        self.format = config.get("format", "openai").lower()
        self.endpoint_suffix = config.get("endpoint_suffix", None)
        self.default_model = config.get("model", "gpt-4")
        self.default_temp = config.get("temperature", 0.7)
        self.default_max_tokens = config.get("max_tokens", 2000)

        # Set default base URLs if not provided
        if not self.base_url:
            if self.format == "openai":
                self.base_url = "https://api.openai.com/v1"
            elif self.format == "anthropic":
                self.base_url = "https://api.anthropic.com/v1"
            elif self.format == "gemini":
                self.base_url = "https://generativelanguage.googleapis.com/v1beta"

    async def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> str:
        target_model = model or self.default_model
        temp = temperature if temperature is not None else self.default_temp

        if self.format == "openai":
            return await self._chat_openai(messages, target_model, temp, json_mode)
        elif self.format == "anthropic":
            return await self._chat_anthropic(messages, target_model, temp, json_mode)
        elif self.format == "gemini":
            return await self._chat_gemini(messages, target_model, temp, json_mode)
        else:
            logger.error(f"Unsupported format: {self.format}")
            return ""

    async def _chat_openai(self, messages, model, temperature, json_mode):
        suffix = self.endpoint_suffix if self.endpoint_suffix is not None else "/chat/completions"
        url = f"{self.base_url}{suffix}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.default_max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        async with self._get_client(headers) as client:
            try:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                if json_mode:
                    content = self._clean_json(content)
                return content
            except Exception as e:
                logger.error(f"OpenAI Request Failed: {e}")
                return ""

    def _clean_json(self, content: str) -> str:
        """Strip markdown code blocks from JSON content."""
        content = content.strip()
        if content.startswith("```"):
            first_newline = content.find("\n")
            if first_newline != -1:
                content = content[first_newline + 1 :]
            if content.endswith("```"):
                content = content[:-3]
        return content.strip()

    async def _chat_anthropic(self, messages, model, temperature, json_mode):
        suffix = self.endpoint_suffix if self.endpoint_suffix is not None else "/v1/messages"
        url = f"{self.base_url}{suffix}"
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

        # Extract system prompt if present
        system = None
        filtered_msgs = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                filtered_msgs.append(m)

        payload = {
            "model": model,
            "messages": filtered_msgs,
            "max_tokens": self.default_max_tokens,
            "temperature": temperature,
        }
        if system:
            payload["system"] = system

        async with self._get_client(headers) as client:
            try:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                try:
                    content = data["content"][0]["text"]
                except (KeyError, IndexError) as e:
                    logger.error(f"Unexpected Anthropic Response Structure: {data}")
                    raise e

                if json_mode:
                    content = self._clean_json(content)

                return content
            except Exception as e:
                logger.error(f"Anthropic Request Failed: {e}")
                return ""

    async def _chat_gemini(self, messages, model, temperature, json_mode):
        url = f"{self.base_url}/models/{model}:generateContent?key={self.api_key}"
        headers = {"Content-Type": "application/json"}

        contents = []
        system_instruction = None

        for m in messages:
            if m["role"] == "system":
                system_instruction = {"parts": [{"text": m["content"]}]}
            else:
                role = "model" if m["role"] == "assistant" else "user"
                contents.append({"role": role, "parts": [{"text": m["content"]}]})

        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": self.default_max_tokens,
            },
        }
        if system_instruction:
            payload["systemInstruction"] = system_instruction
        if json_mode:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        async with self._get_client(headers) as client:
            try:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            except Exception as e:
                logger.error(f"Gemini Request Failed: {e}")
                return ""


class EmbeddingClient(BaseClient):
    """
    Client for Text Embeddings.
    Supports: OpenAI, Gemini
    """

    def __init__(self, config: Dict[str, Any], dotenv_path: Optional[str] = ".env"):
        raw_key = config.get("api_key", "")
        if is_placeholder_secret(raw_key) and dotenv_path:
            load_dotenv_if_present(dotenv_path)
        resolved_key = resolve_secret_value(raw_key, "CARTRIDGE_EMBEDDING_API_KEY")
        if not resolved_key:
            resolved_key = os.environ.get("CARTRIDGE_EMBEDDING_API_KEY", "")

        super().__init__(
            api_key=resolved_key,
            base_url=config.get("base_url", ""),
            timeout=float(config.get("timeout", 60.0)),
        )
        self.format = config.get("format", "openai").lower()
        self.default_model = config.get("model", "text-embedding-3-small")

        if not self.base_url:
            if self.format == "openai":
                self.base_url = "https://api.openai.com/v1"
            elif self.format == "gemini":
                self.base_url = "https://generativelanguage.googleapis.com/v1beta"

    async def get_embedding(self, text: str, model: Optional[str] = None) -> List[float]:
        target_model = model or self.default_model

        if self.format == "openai":
            return await self._get_openai_embedding(text, target_model)
        elif self.format == "gemini":
            return await self._get_gemini_embedding(text, target_model)
        else:
            logger.error(f"Unsupported format: {self.format}")
            return []

    async def _get_openai_embedding(self, text: str, model: str) -> List[float]:
        payload = {"input": text, "model": model}
        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async with self._get_client(headers) as client:
            try:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                return data["data"][0]["embedding"]
            except Exception as e:
                logger.error(f"Embedding Request Failed: {e}")
                return []

    async def _get_gemini_embedding(self, text: str, model: str) -> List[float]:
        url = f"{self.base_url}/models/{model}:embedContent?key={self.api_key}"
        headers = {"Content-Type": "application/json"}

        payload = {"content": {"parts": [{"text": text}]}}

        async with self._get_client(headers) as client:
            try:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                return data["embedding"]["values"]
            except Exception as e:
                logger.error(f"Gemini Embedding Request Failed: {e}")
                return []
