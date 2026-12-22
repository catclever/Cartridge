import asyncio
import concurrent.futures
import inspect
import json
import logging
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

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

_QUERY_SECRET_RE = re.compile(r"([?&](?:key|api_key)=)[^&\s'\"]+", re.IGNORECASE)
_URL_QUERY_RE = re.compile(r"(https?://[^\s?'\"#]+)\?[^\s'\"#]+", re.IGNORECASE)
_UNSET = object()


def _format_safe_error(exc: Exception, api_key: str = "") -> str:
    """Format HTTP/client exceptions without leaking URL query strings or API keys."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTPStatusError(status_code={exc.response.status_code})"
    msg = str(exc)
    msg = _QUERY_SECRET_RE.sub(r"\1***", msg)
    msg = _URL_QUERY_RE.sub(r"\1?***", msg)
    if api_key:
        msg = msg.replace(api_key, "***")
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


def strip_json_fences(raw: str) -> str:
    """Strip surrounding Markdown code fences (e.g. ```json ... ```) from raw LLM output."""
    cleaned = str(raw or "").strip()
    if cleaned.startswith("```"):
        nl = cleaned.find("\n")
        if nl != -1:
            cleaned = cleaned[nl + 1 :]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
    return cleaned


def parse_llm_json_dict(
    raw: str,
    *,
    default: Any = _UNSET,
    wrap_list_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resiliently parse a JSON dictionary from raw LLM text:
      1. Strips Markdown ```json fences via `strip_json_fences`.
      2. Attempts `json.loads` on the stripped payload, then falls back to the outer `{...}` span.
      3. Optionally wraps top-level JSON lists under `{wrap_list_key: obj}` when `wrap_list_key` is set.
      4. Returns `{}` on failure unless an explicit `default` (e.g. `default=None`) is supplied.
    """
    fallback = {} if default is _UNSET else default
    cleaned = strip_json_fences(raw)
    if not cleaned:
        return fallback

    candidates = [cleaned]
    b_start, b_end = cleaned.find("{"), cleaned.rfind("}")
    if b_start != -1 and b_end > b_start:
        brace_span = cleaned[b_start : b_end + 1]
        if brace_span != cleaned:
            candidates.append(brace_span)

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
        if wrap_list_key and isinstance(obj, list):
            return {wrap_list_key: obj}
    return fallback


def run_coro_sync(coro: Any) -> Any:
    """
    Execute an awaitable coroutine synchronously, safely bridging into a dedicated worker thread
    when an `asyncio` event loop is already running in the current thread, or returning
    non-awaitable values directly.
    """
    if not inspect.isawaitable(coro):
        return coro
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def call_chat_maybe_async(
    llm_client: Any,
    system_prompt: Union[str, Sequence[Mapping[str, str]]] = "",
    user_prompt: Optional[str] = None,
    *,
    messages: Optional[Sequence[Mapping[str, str]]] = None,
    temperature: float = 0.2,
    json_mode: bool = True,
    **kwargs: Any,
) -> str:
    """
    Invoke `llm_client.chat(...)` uniformly across async `LLMClient` instances and synchronous
    duck-typed test doubles. Accepts either `(llm_client, system_prompt, user_prompt, ...)` or
    `(llm_client, messages_list, ...)` / `messages=...`.
    """
    if messages is not None:
        resolved_messages: List[Dict[str, str]] = [dict(m) for m in messages]
    elif isinstance(system_prompt, (list, tuple)):
        resolved_messages = [dict(m) for m in system_prompt]
    else:
        resolved_messages = []
        sys_str = str(system_prompt or "")
        if sys_str:
            resolved_messages.append({"role": "system", "content": sys_str})
        resolved_messages.append({"role": "user", "content": str(user_prompt or "")})

    maybe_coro = llm_client.chat(
        messages=resolved_messages,
        temperature=temperature,
        json_mode=json_mode,
        **kwargs,
    )
    if inspect.isawaitable(maybe_coro):
        return str(await maybe_coro or "")
    return str(maybe_coro or "")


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

        timeout = 180.0 if config.get("timeout") is None else float(config["timeout"])
        super().__init__(
            api_key=resolved_key,
            base_url=config.get("base_url", ""),
            timeout=timeout,
        )
        self.format = config.get("format", "openai").lower()
        self.endpoint_suffix = config.get("endpoint_suffix", None)
        self.default_model = config.get("model", "gpt-4")
        self.default_temp = config.get("temperature", 0.7)
        self.default_max_tokens = config.get("max_tokens", 2000)
        self.max_retries = max(1, int(config.get("max_retries", 3)))
        self.retry_backoff = float(config.get("retry_backoff", 1.5))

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
                logger.error(f"OpenAI Request Failed: {_format_safe_error(e, self.api_key)}")
                return ""

    def _clean_json(self, content: str) -> str:
        """Strip markdown code blocks from JSON content."""
        return strip_json_fences(content)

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
                logger.error(f"Anthropic Request Failed: {_format_safe_error(e, self.api_key)}")
                return ""

    async def _chat_gemini(self, messages, model, temperature, json_mode):
        url = f"{self.base_url}/models/{model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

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
            for attempt in range(1, self.max_retries + 1):
                try:
                    resp = await client.post(url, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    candidates = data.get("candidates") or []
                    if not candidates:
                        raise ValueError("Gemini response returned no candidates")
                    content_obj = candidates[0].get("content") or {}
                    parts = content_obj.get("parts") or []
                    non_thought = [
                        p["text"]
                        for p in parts
                        if isinstance(p, dict) and p.get("text") and not p.get("thought")
                    ]
                    if non_thought:
                        return "".join(non_thought)
                    fallback_parts = [
                        p["text"] for p in parts if isinstance(p, dict) and p.get("text")
                    ]
                    if fallback_parts:
                        return "".join(fallback_parts)
                    finish_reason = candidates[0].get("finishReason", "UNKNOWN")
                    raise ValueError(f"Gemini response has empty parts (finishReason={finish_reason})")
                except Exception as e:
                    status = (
                        e.response.status_code
                        if isinstance(e, httpx.HTTPStatusError) and e.response is not None
                        else None
                    )
                    retryable = status in (429, 500, 502, 503, 504) or isinstance(
                        e, (httpx.TimeoutException, httpx.TransportError)
                    )
                    if retryable and attempt < self.max_retries:
                        delay = self.retry_backoff * (2 ** (attempt - 1))
                        logger.warning(
                            f"Gemini Request transient failure (attempt {attempt}/{self.max_retries}, "
                            f"retrying in {delay:.1f}s): {_format_safe_error(e, self.api_key)}"
                        )
                        await asyncio.sleep(delay)
                        continue
                    logger.error(f"Gemini Request Failed: {_format_safe_error(e, self.api_key)}")
                    return ""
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

        timeout = 60.0 if config.get("timeout") is None else float(config["timeout"])
        super().__init__(
            api_key=resolved_key,
            base_url=config.get("base_url", ""),
            timeout=timeout,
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
                logger.error(f"Embedding Request Failed: {_format_safe_error(e, self.api_key)}")
                return []

    async def _get_gemini_embedding(self, text: str, model: str) -> List[float]:
        url = f"{self.base_url}/models/{model}:embedContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        payload = {"content": {"parts": [{"text": text}]}}

        async with self._get_client(headers) as client:
            try:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                return data["embedding"]["values"]
            except Exception as e:
                logger.error(f"Gemini Embedding Request Failed: {_format_safe_error(e, self.api_key)}")
                return []


__all__ = [
    "BaseClient",
    "EmbeddingClient",
    "LLMClient",
    "call_chat_maybe_async",
    "parse_llm_json_dict",
    "run_coro_sync",
    "strip_json_fences",
]
