"""
Transparent framework for API access and submissions (AGENTIC RAG Legal Challenge).
"""

from arlc.client import EvaluationClient
from arlc.config import EnvConfig, get_config
from arlc.embeddings import (
    EmbeddingModel,
    LMStudioEmbedding,
    OpenAIEmbedding,
    OpenRouterEmbedding,
    create_embedding_model,
)
from arlc.legal_retrieval import LegalHybridRetriever
from arlc.llms import (
    LLM,
    LMStudioLLM,
    OpenAILLM,
    OpenRouterLLM,
    create_llm,
)
from arlc.query_reformulation import (
    MultiStepRetriever,
    QueryClassifier,
    QueryReformer,
    QueryType,
)
from arlc.submission import SubmissionAnswer, SubmissionBuilder
from arlc.telemetry import (
    RetrievalRef,
    Telemetry,
    TelemetryTimer,
    TimingMetrics,
    UsageMetrics,
    normalize_retrieved_pages,
)

__all__ = [
    "EnvConfig",
    "get_config",
    "EvaluationClient",
    "LegalHybridRetriever",
    "SubmissionAnswer",
    "SubmissionBuilder",
    "RetrievalRef",
    "Telemetry",
    "TelemetryTimer",
    "TimingMetrics",
    "UsageMetrics",
    "normalize_retrieved_pages",
    "EmbeddingModel",
    "LMStudioEmbedding",
    "OpenAIEmbedding",
    "OpenRouterEmbedding",
    "create_embedding_model",
    "LLM",
    "LMStudioLLM",
    "OpenAILLM",
    "OpenRouterLLM",
    "create_llm",
    "QueryClassifier",
    "QueryReformer",
    "QueryType",
    "MultiStepRetriever",
]
