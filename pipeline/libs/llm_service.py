"""
LLM 服务层 - 使用 OpenAI 兼容接口（HTTP）
支持非流式和流式两种调用方式
"""
import logging
from typing import Optional, Dict, Any, List, AsyncGenerator

import httpx

logger = logging.getLogger(__name__)


class LLMService:
    """
    LLM 服务 - 通过 OpenAI 兼容接口调用 `/v1/chat/completions`
    - 使用通用环境：`API_KEY`, `BASE_URL`, `MODEL`
    - 不依赖 LiteLLM
    - 支持流式和非流式调用
    """

    def __init__(
        self,
        model: str = "gpt-4",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        streaming_enabled: bool = True,
    ):
        self.model = model
        self.api_key = api_key or ""
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.default_temperature = temperature
        self.default_max_tokens = max_tokens
        self.streaming_enabled = streaming_enabled
        self._client = httpx.AsyncClient(timeout=30.0)

        logger.info(
            f"LLMService initialized (OpenAI-compatible) model={self.model} base={self.base_url} streaming={streaming_enabled}"
        )

    async def _post_chat(self, messages: list, temperature: float, max_tokens: int, model: Optional[str] = None, request_timeout: Optional[float] = None) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model or self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        if request_timeout is not None:
            resp = await self._client.post(url, headers=headers, json=payload, timeout=request_timeout)
        else:
            resp = await self._client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            logger.error(f"LLM HTTP error {resp.status_code}: {resp.text}")
            return ""

        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            logger.error(f"Unexpected LLM response format: {e}; data={data}")
            return ""

    async def _post_chat_stream(
        self,
        messages: list,
        temperature: float,
        max_tokens: int,
        model: Optional[str] = None,
        request_timeout: Optional[float] = None
    ) -> AsyncGenerator[str, None]:
        """
        流式调用 LLM，逐个返回 token

        Args:
            messages: 消息列表
            temperature: 温度参数
            max_tokens: 最大 token 数
            model: 模型名称

        Yields:
            每个生成的 token 文本
        """
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model or self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,  # 启用流式响应
        }

        try:
            if request_timeout is not None:
                stream_ctx = self._client.stream("POST", url, headers=headers, json=payload, timeout=request_timeout)
            else:
                stream_ctx = self._client.stream("POST", url, headers=headers, json=payload)
            async with stream_ctx as resp:
                if resp.status_code >= 400:
                    logger.error(f"LLM HTTP error {resp.status_code}: {resp.text}")
                    return

                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line or line.startswith(":"):
                        # 忽略空行和心跳
                        continue

                    if line.startswith("data:"):
                        data_str = line.split(":", 1)[1].strip()

                        if data_str == "[DONE]":
                            # 流式完成标记
                            break

                        try:
                            import json
                            data = json.loads(data_str)
                            # 获取 delta 中的内容
                            if "choices" in data and len(data["choices"]) > 0:
                                delta = data["choices"][0].get("delta", {})
                                if "content" in delta:
                                    token = delta["content"]
                                    if token:
                                        yield token
                        except json.JSONDecodeError:
                            # 忽略非 JSON 行
                            logger.debug(f"Skipping non-JSON line: {data_str}")
                            continue

        except Exception as e:
            logger.error(f"Error in streaming LLM call: {e}")

    async def call(
        self,
        prompt: str,
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
        request_timeout: Optional[float] = None,
    ) -> str:
        """
        调用 LLM 生成回复（非流式）

        Args:
            prompt: 用户提示词
            temperature: 温度参数（可选）
            max_tokens: 最大令牌数（可选）
            model: 模型名称（可选）

        Returns:
            LLM 生成的文本
        """
        try:
            if not prompt:
                logger.warning("Empty prompt text for LLM call")
                return ""

            temp = self.default_temperature if temperature is None else temperature
            tokens = self.default_max_tokens if max_tokens is None else max_tokens

            messages = [{"role": "user", "content": prompt}]
            result = await self._post_chat(messages, temp, tokens, model, request_timeout=request_timeout)
            logger.info(f"LLM call completed for model: {model or self.model}")
            return result

        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            return ""

    async def call_stream(
        self,
        prompt: str,
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
        request_timeout: Optional[float] = None,
    ) -> AsyncGenerator[str, None]:
        """
        调用 LLM 生成回复（流式）
        逐个 token 返回，允许客户端实时显示生成过程

        Args:
            prompt: 用户提示词
            temperature: 温度参数（可选）
            max_tokens: 最大令牌数（可选）
            model: 模型名称（可选）

        Yields:
            LLM 生成的每个 token
        """
        try:
            if not prompt:
                logger.warning("Empty prompt text for LLM streaming call")
                return

            temp = self.default_temperature if temperature is None else temperature
            tokens = self.default_max_tokens if max_tokens is None else max_tokens

            messages = [{"role": "user", "content": prompt}]

            logger.info(f"Starting streaming LLM call for model: {model or self.model}")
            async for token in self._post_chat_stream(messages, temp, tokens, model, request_timeout=request_timeout):
                yield token

            logger.info(f"Streaming LLM call completed for model: {model or self.model}")

        except Exception as e:
            logger.error(f"LLM streaming call failed: {e}")

    async def call_with_system(
        self,
        system_prompt: str,
        user_prompt: Optional[str] = None,
        *,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
        request_timeout: Optional[float] = None,
    ) -> str:
        """
        使用 system prompt 调用 LLM（非流式）

        支持两种方式：
        1. 单轮对话：传入 user_prompt
        2. 多轮对话：传入 conversation_history（消息列表）

        Args:
            system_prompt: 系统提示词
            user_prompt: 单条用户消息（与 conversation_history 二选一）
            conversation_history: 多轮对话历史，格式为 [{"role": "user"|"assistant", "content": "..."}, ...]
            temperature: 温度参数
            max_tokens: 最大令牌数
            model: 模型名称

        Returns:
            LLM 生成的文本
        """
        try:
            temp = self.default_temperature if temperature is None else temperature
            tokens = self.default_max_tokens if max_tokens is None else max_tokens

            # 构建消息列表
            messages = [{"role": "system", "content": system_prompt}]

            # 支持两种输入方式
            if conversation_history:
                # 方式1：多轮对话历史
                if not isinstance(conversation_history, list):
                    logger.error(f"conversation_history must be a list, got {type(conversation_history)}")
                    return ""

                for msg in conversation_history:
                    if not isinstance(msg, dict) or "role" not in msg or "content" not in msg:
                        logger.error(f"Invalid message format in conversation_history: {msg}")
                        return ""
                    messages.append(msg)

                logger.debug(f"Using conversation history with {len(conversation_history)} messages")

            elif user_prompt:
                # 方式2：单条用户消息
                messages.append({"role": "user", "content": user_prompt})

            else:
                logger.warning("Neither user_prompt nor conversation_history provided")
                return ""

            result = await self._post_chat(messages, temp, tokens, model, request_timeout=request_timeout)
            logger.info(f"LLM call with system prompt completed for model: {model or self.model}")
            return result

        except Exception as e:
            logger.error(f"LLM call with system prompt failed: {e}")
            return ""

    async def call_with_system_stream(
        self,
        system_prompt: str,
        user_prompt: Optional[str] = None,
        *,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
        request_timeout: Optional[float] = None,
    ) -> AsyncGenerator[str, None]:
        """
        使用 system prompt 调用 LLM（流式）

        支持两种方式：
        1. 单轮对话：传入 user_prompt
        2. 多轮对话：传入 conversation_history（消息列表）

        Args:
            system_prompt: 系统提示词
            user_prompt: 单条用户消息（与 conversation_history 二选一）
            conversation_history: 多轮对话历史，格式为 [{"role": "user"|"assistant", "content": "..."}, ...]
            temperature: 温度参数
            max_tokens: 最大令牌数
            model: 模型名称

        Yields:
            LLM 生成的每个 token
        """
        try:
            temp = self.default_temperature if temperature is None else temperature
            tokens = self.default_max_tokens if max_tokens is None else max_tokens

            # 构建消息列表
            messages = [{"role": "system", "content": system_prompt}]

            # 支持两种输入方式
            if conversation_history:
                # 方式1：多轮对话历史
                if not isinstance(conversation_history, list):
                    logger.error(f"conversation_history must be a list, got {type(conversation_history)}")
                    return

                for msg in conversation_history:
                    if not isinstance(msg, dict) or "role" not in msg or "content" not in msg:
                        logger.error(f"Invalid message format in conversation_history: {msg}")
                        return
                    messages.append(msg)

                logger.debug(f"Using conversation history with {len(conversation_history)} messages")

            elif user_prompt:
                # 方式2：单条用户消息
                messages.append({"role": "user", "content": user_prompt})

            else:
                logger.warning("Neither user_prompt nor conversation_history provided")
                return

            logger.info(f"Starting streaming LLM call with system prompt for model: {model or self.model}")
            async for token in self._post_chat_stream(messages, temp, tokens, model, request_timeout=request_timeout):
                yield token

            logger.info(f"Streaming LLM call with system prompt completed for model: {model or self.model}")

        except Exception as e:
            logger.error(f"LLM call with system prompt streaming failed: {e}")

    async def aclose(self):
        try:
            await self._client.aclose()
        except Exception:
            pass

    async def get_embedding(self, text: str, model: Optional[str] = None, instruction: Optional[str] = None) -> List[float]:
        """
        获取文本的 Embedding 向量
        
        Args:
            text: 输入文本
            model: Embedding 模型名称（可选）
            instruction: 指令前缀（可选），用于支持指令的 Embedding 模型（如 BAAI/bge-m3）
            
        Returns:
            List[float]: 向量列表
        """
        # 如果提供了指令，拼接到文本前
        input_text = f"{instruction}{text}" if instruction else text

        url = f"{self.base_url}/embeddings"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "input": input_text,
            "model": model or self.model or "text-embedding-3-small"
        }

        try:
            resp = await self._client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                logger.error(f"Embedding HTTP error {resp.status_code}: {resp.text}")
                return []
            
            data = resp.json()
            return data["data"][0]["embedding"]
        except Exception as e:
            logger.error(f"Error getting embedding: {e}")
            return []
