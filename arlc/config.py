"""
Load settings from environment variables.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    _env_path = Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(_env_path)
except ImportError:
    pass
from dataclasses import dataclass


def _get(key: str, default: str = "") -> str:
    return (os.getenv(key) or default).strip()


@dataclass(frozen=True)
class EnvConfig:
    """Settings from env with defaults."""

    eval_api_key: str
    eval_base_url: str
    openai_api_key: str
    openrouter_api_key: str
    llm_api_base: str
    submission_path: Path
    code_archive_path: Path
    questions_path: Path
    docs_dir: str
    lmstudio_base_url: str
    lmstudio_openai_base_url: str
    lmstudio_api_key: str
    lmstudio_llm_model: str
    lmstudio_embed_model: str
    lmstudio_request_timeout: float
    lmstudio_context_window: int
    lmstudio_disable_thinking: bool
    chunking_strategy: str
    chunk_size: int
    chunk_overlap: int
    chunk_include_metadata: bool

    @classmethod
    def from_env(cls) -> "EnvConfig":
        """Load config from env. Defaults point to production platform."""
        eval_api_key = _get("EVAL_API_KEY")
        eval_base_url = _get(
            "EVAL_BASE_URL",
            "https://platform.agentic-challenge.ai/api/v1",
        )
        openai_api_key = _get("OPENAI_API_KEY")
        openrouter_api_key = _get("OPENROUTER_API_KEY")

        if openai_api_key:
            llm_api_base = _get("OPENAI_API_BASE", "https://api.openai.com/v1")
        else:
            llm_api_base = _get("OPENROUTER_API_BASE", "https://openrouter.ai/api/v1")

        submission_path = Path(_get("SUBMISSION_PATH", "submission.json"))
        code_archive_path = Path(_get("CODE_ARCHIVE_PATH", "code_archive.zip"))
        questions_path = Path(_get("QUESTIONS_PATH", "questions.json"))
        docs_dir = _get("DOCS_DIR", "docs_corpus")

        lmstudio_base_url = _get("LMSTUDIO_BASE_URL", "http://192.168.1.110:1234").rstrip("/")
        lmstudio_openai_base_url = _get("LMSTUDIO_OPENAI_BASE_URL", f"{lmstudio_base_url}/v1").rstrip("/")
        lmstudio_api_key = _get("LMSTUDIO_API_KEY", "qwen")
        lmstudio_llm_model = _get("LMSTUDIO_LLM_MODEL", "qwen/qwen3.5-9b")
        lmstudio_embed_model = _get("LMSTUDIO_EMBED_MODEL", "")
        lmstudio_request_timeout = float(_get("LMSTUDIO_REQUEST_TIMEOUT", "300"))
        lmstudio_context_window = int(_get("LMSTUDIO_CONTEXT_WINDOW", "8192"))
        lmstudio_disable_thinking = _get("LMSTUDIO_DISABLE_THINKING", "1") in ("1", "true", "yes", "on")

        chunking_strategy = _get("CHUNKING_STRATEGY", "legal")
        chunk_size = int(_get("CHUNK_SIZE", "768"))
        chunk_overlap = int(_get("CHUNK_OVERLAP", "100"))
        chunk_include_metadata = _get("CHUNK_INCLUDE_METADATA", "1") in ("1", "true", "yes", "on")

        return cls(
            eval_api_key=eval_api_key,
            eval_base_url=eval_base_url.rstrip("/"),
            openai_api_key=openai_api_key,
            openrouter_api_key=openrouter_api_key,
            llm_api_base=llm_api_base,
            submission_path=submission_path,
            code_archive_path=code_archive_path,
            questions_path=questions_path,
            docs_dir=docs_dir,
            lmstudio_base_url=lmstudio_base_url,
            lmstudio_openai_base_url=lmstudio_openai_base_url,
            lmstudio_api_key=lmstudio_api_key,
            lmstudio_llm_model=lmstudio_llm_model,
            lmstudio_embed_model=lmstudio_embed_model,
            lmstudio_request_timeout=lmstudio_request_timeout,
            lmstudio_context_window=lmstudio_context_window,
            lmstudio_disable_thinking=lmstudio_disable_thinking,
            chunking_strategy=chunking_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunk_include_metadata=chunk_include_metadata,
        )

    def get_llm_api_key(self) -> str:
        """API key for LLM: OpenAI or OpenRouter."""
        return self.openai_api_key or self.openrouter_api_key

    def get_embedding_api_key(self) -> str:
        """API key for embeddings: OpenAI or OpenRouter."""
        return self.openai_api_key or self.openrouter_api_key


def get_config() -> EnvConfig:
    """Get current config (always fresh, no caching)."""
    return EnvConfig.from_env()
