"""
LLM abstractions and implementations.
"""

from __future__ import annotations

from typing import Any, Protocol

import requests

from arlc.config import EnvConfig


class LLM(Protocol):
    """Protocol for LLM implementations."""

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """Send chat request and return response text."""
        ...
    
    def stream_chat(self, messages: list[dict[str, str]], **kwargs: Any) -> list[str]:
        """Stream chat and return list of response chunks."""
        ...


class LMStudioLLM:
    """OpenAI-compatible LLM wrapper for LM Studio models."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        api_base: str,
        timeout: float,
        context_window: int,
        disable_thinking: bool = True,
        temperature: float = 0.1,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout
        self.context_window = context_window
        self.disable_thinking = disable_thinking
        self.temperature = temperature

    def _build_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _build_body(self, messages: list[dict[str, str]], stream: bool = False) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "stream": stream,
        }
        if self.disable_thinking:
            body["extra_body"] = {
                "chat_template_kwargs": {
                    "enable_thinking": False
                }
            }
        return body

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        response = requests.post(
            f"{self.api_base}/chat/completions",
            headers=self._build_headers(),
            json=self._build_body(messages, stream=False),
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        choices = payload.get("choices", [])
        if not choices:
            raise RuntimeError(f"No choices in response: {payload}")
        return choices[0].get("message", {}).get("content", "")

    def stream_chat(self, messages: list[dict[str, str]], **kwargs: Any) -> list[str]:
        response = requests.post(
            f"{self.api_base}/chat/completions",
            headers=self._build_headers(),
            json=self._build_body(messages, stream=True),
            timeout=self.timeout,
            stream=True,
        )
        response.raise_for_status()
        chunks: list[str] = []
        for line in response.iter_lines():
            if not line:
                continue
            decoded = line.decode("utf-8")
            if not decoded.startswith("data: "):
                continue
            data = decoded[6:].strip()
            if data == "[DONE]":
                break
            import json
            try:
                chunk_data = json.loads(data)
                delta = chunk_data.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    chunks.append(content)
            except Exception:
                continue
        return chunks


class OpenAILLM:
    """OpenAI LLM client."""

    def __init__(
        self,
        *,
        model: str = "gpt-4o-mini",
        api_key: str,
        api_base: str = "https://api.openai.com/v1",
        timeout: float = 60,
        temperature: float = 0.1,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature

    def _build_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        response = requests.post(
            f"{self.api_base}/chat/completions",
            headers=self._build_headers(),
            json={
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        choices = payload.get("choices", [])
        if not choices:
            raise RuntimeError(f"No choices in response: {payload}")
        return choices[0].get("message", {}).get("content", "")

    def stream_chat(self, messages: list[dict[str, str]], **kwargs: Any) -> list[str]:
        response = requests.post(
            f"{self.api_base}/chat/completions",
            headers=self._build_headers(),
            json={
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "stream": True,
            },
            timeout=self.timeout,
            stream=True,
        )
        response.raise_for_status()
        chunks: list[str] = []
        for line in response.iter_lines():
            if not line:
                continue
            decoded = line.decode("utf-8")
            if not decoded.startswith("data: "):
                continue
            data = decoded[6:].strip()
            if data == "[DONE]":
                break
            import json
            try:
                chunk_data = json.loads(data)
                delta = chunk_data.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    chunks.append(content)
            except Exception:
                continue
        return chunks


class OpenRouterLLM:
    """OpenRouter LLM client."""

    def __init__(
        self,
        *,
        model: str = "openai/gpt-4o-mini",
        api_key: str,
        api_base: str = "https://openrouter.ai/api/v1",
        timeout: float = 60,
        temperature: float = 0.1,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature

    def _build_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://agentic-challenge.ai",
        }

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        response = requests.post(
            f"{self.api_base}/chat/completions",
            headers=self._build_headers(),
            json={
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        choices = payload.get("choices", [])
        if not choices:
            raise RuntimeError(f"No choices in response: {payload}")
        return choices[0].get("message", {}).get("content", "")

    def stream_chat(self, messages: list[dict[str, str]], **kwargs: Any) -> list[str]:
        response = requests.post(
            f"{self.api_base}/chat/completions",
            headers=self._build_headers(),
            json={
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "stream": True,
            },
            timeout=self.timeout,
            stream=True,
        )
        response.raise_for_status()
        chunks: list[str] = []
        for line in response.iter_lines():
            if not line:
                continue
            decoded = line.decode("utf-8")
            if not decoded.startswith("data: "):
                continue
            data = decoded[6:].strip()
            if data == "[DONE]":
                break
            import json
            try:
                chunk_data = json.loads(data)
                delta = chunk_data.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    chunks.append(content)
            except Exception:
                continue
        return chunks


def create_llm(config: EnvConfig) -> LLM | None:
    """
    Create LLM based on config.
    
    Priority: LMStudio > OpenAI > OpenRouter
    """
    if config.lmstudio_llm_model:
        return LMStudioLLM(
            model=config.lmstudio_llm_model,
            api_key=config.lmstudio_api_key,
            api_base=config.lmstudio_openai_base_url,
            timeout=config.lmstudio_request_timeout,
            context_window=config.lmstudio_context_window,
            disable_thinking=config.lmstudio_disable_thinking,
            temperature=0.1,
        )
    
    if config.openai_api_key:
        return OpenAILLM(
            api_key=config.openai_api_key,
            timeout=60,
            temperature=0.1,
        )
    
    if config.openrouter_api_key:
        return OpenRouterLLM(
            api_key=config.openrouter_api_key,
            timeout=60,
            temperature=0.1,
        )
    
    return None
