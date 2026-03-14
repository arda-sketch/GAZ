"""
Embedding model abstractions and implementations.
"""

from __future__ import annotations

from typing import Protocol

import requests

from arlc.config import EnvConfig


class EmbeddingModel(Protocol):
    """Protocol for embedding models."""

    def get_text_embedding_batch(self, texts: list[str]) -> list[list[float]]:
        """Get embeddings for a batch of texts."""
        ...

    def get_query_embedding(self, text: str) -> list[float]:
        """Get embedding for a single query text."""
        ...


class LMStudioEmbedding:
    """OpenAI-compatible embeddings client for LM Studio models."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        api_base: str,
        timeout: float,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        response = requests.post(
            f"{self.api_base}/embeddings",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "input": inputs,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data")
        if not isinstance(data, list):
            raise RuntimeError(f"Unexpected embeddings response: {payload}")
        return [item["embedding"] for item in data]

    def get_text_embedding_batch(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def get_query_embedding(self, text: str) -> list[float]:
        return self._embed([text])[0]


class OpenAIEmbedding:
    """OpenAI embeddings client."""

    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        api_key: str,
        api_base: str = "https://api.openai.com/v1",
        timeout: float = 60,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        response = requests.post(
            f"{self.api_base}/embeddings",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "input": inputs,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data")
        if not isinstance(data, list):
            raise RuntimeError(f"Unexpected embeddings response: {payload}")
        return [item["embedding"] for item in data]

    def get_text_embedding_batch(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def get_query_embedding(self, text: str) -> list[float]:
        return self._embed([text])[0]


class OpenRouterEmbedding:
    """OpenRouter embeddings client."""

    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        api_key: str,
        api_base: str = "https://openrouter.ai/api/v1",
        timeout: float = 60,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        response = requests.post(
            f"{self.api_base}/embeddings",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://agentic-challenge.ai",
            },
            json={
                "model": self.model,
                "input": inputs,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data")
        if not isinstance(data, list):
            raise RuntimeError(f"Unexpected embeddings response: {payload}")
        return [item["embedding"] for item in data]

    def get_text_embedding_batch(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def get_query_embedding(self, text: str) -> list[float]:
        return self._embed([text])[0]


def create_embedding_model(config: EnvConfig) -> EmbeddingModel | None:
    """
    Create embedding model based on config.
    
    Returns None if no embedding model is configured (lexical-only retrieval).
    """
    if config.lmstudio_embed_model:
        return LMStudioEmbedding(
            model=config.lmstudio_embed_model,
            api_key=config.lmstudio_api_key,
            api_base=config.lmstudio_openai_base_url,
            timeout=config.lmstudio_request_timeout,
        )
    
    if config.openai_api_key:
        return OpenAIEmbedding(
            api_key=config.openai_api_key,
            timeout=60,
        )
    
    if config.openrouter_api_key:
        return OpenRouterEmbedding(
            api_key=config.openrouter_api_key,
            timeout=60,
        )
    
    return None
