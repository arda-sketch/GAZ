"""
Naive LlamaIndex RAG: download data, answer, submit
Now with LM Studio local model support
"""

from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile
import os

import requests
import tiktoken
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.base.llms.types import LLMMetadata, MessageRole
from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT_DIR))

from arlc import (  # noqa: E402
    EvaluationClient,
    RetrievalRef,
    SubmissionAnswer,
    SubmissionBuilder,
    Telemetry,
    TelemetryTimer,
    TimingMetrics,
    UsageMetrics,
    get_config,
    normalize_retrieved_pages,
)

CONFIG = get_config()
TOKENIZER = tiktoken.encoding_for_model("gpt-4o-mini")

# LM Studio Configuration
LMSTUDIO_BASE_URL = os.getenv("LMSTUDIO_BASE_URL", "http://192.168.1.110:1234").rstrip("/")
LMSTUDIO_OPENAI_BASE_URL = f"{LMSTUDIO_BASE_URL}/v1"
LMSTUDIO_API_KEY = os.getenv("LMSTUDIO_API_KEY", "qwen")
LMSTUDIO_LLM_MODEL = os.getenv("LMSTUDIO_LLM_MODEL", "qwen/qwen3.5-9b")
LMSTUDIO_EMBED_MODEL = os.getenv("LMSTUDIO_EMBED_MODEL", "").strip()
LMSTUDIO_REQUEST_TIMEOUT = float(os.getenv("LMSTUDIO_REQUEST_TIMEOUT", "300"))
LMSTUDIO_CONTEXT_WINDOW = int(os.getenv("LMSTUDIO_CONTEXT_WINDOW", "8192"))
USE_LMSTUDIO = os.getenv("USE_LMSTUDIO", "1").lower() in ("1", "true", "yes")


class LMStudioLLM(OpenAI):
    """OpenAI-compatible LLM wrapper that accepts non-OpenAI model IDs."""

    @property
    def _tokenizer(self):
        return TOKENIZER

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=LMSTUDIO_CONTEXT_WINDOW,
            num_output=self.max_tokens or -1,
            is_chat_model=True,
            is_function_calling_model=False,
            model_name=self.model,
            system_role=MessageRole.SYSTEM,
        )

    def _get_model_kwargs(self, **kwargs):
        """Inject chat_template_kwargs to disable thinking."""
        model_kwargs = super()._get_model_kwargs(**kwargs)
        model_kwargs["extra_body"] = {
            "chat_template_kwargs": {
                "enable_thinking": False
            }
        }
        return model_kwargs


class LMStudioEmbedding(BaseEmbedding):
    """OpenAI-compatible embeddings client for LM Studio."""

    _api_key: str = PrivateAttr()
    _api_base: str = PrivateAttr()
    _timeout: float = PrivateAttr()

    def __init__(
        self,
        model_name: str,
        api_key: str,
        api_base: str,
        timeout: float = 300.0,
        **kwargs
    ) -> None:
        super().__init__(model_name=model_name, **kwargs)
        self._api_key = api_key
        self._api_base = api_base.rstrip("/")
        self._timeout = timeout

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        response = requests.post(
            f"{self._api_base}/embeddings",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model_name,
                "input": inputs,
            },
            timeout=self._timeout,
        )
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data")
        if not isinstance(data, list):
            raise RuntimeError(f"Unexpected embeddings response: {payload}")
        return [item["embedding"] for item in data]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed([query])[0]

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed([text])[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._get_text_embedding(text)


# Configure LLM based on environment
if USE_LMSTUDIO:
    print(f"Using LM Studio at {LMSTUDIO_OPENAI_BASE_URL}")
    print(f"  LLM model: {LMSTUDIO_LLM_MODEL}")

    Settings.llm = LMStudioLLM(
        model=LMSTUDIO_LLM_MODEL,
        api_key=LMSTUDIO_API_KEY,
        api_base=LMSTUDIO_OPENAI_BASE_URL,
        temperature=0.1,
        timeout=LMSTUDIO_REQUEST_TIMEOUT,
    )
    MODEL_NAME = LMSTUDIO_LLM_MODEL

    # Configure embeddings
    if LMSTUDIO_EMBED_MODEL:
        print(f"  Embedding model: {LMSTUDIO_EMBED_MODEL}")
        Settings.embed_model = LMStudioEmbedding(
            model_name=LMSTUDIO_EMBED_MODEL,
            api_key=LMSTUDIO_API_KEY,
            api_base=LMSTUDIO_OPENAI_BASE_URL,
            timeout=LMSTUDIO_REQUEST_TIMEOUT,
        )
    else:
        print("  Embedding model: OpenAI text-embedding-ada-002 (using CONFIG keys)")
        Settings.embed_model = OpenAIEmbedding(
            model="text-embedding-ada-002",
            api_key=CONFIG.get_embedding_api_key(),
            api_base=CONFIG.embedding_api_base if hasattr(CONFIG, 'embedding_api_base') else None,
        )
else:
    print("Using OpenAI GPT-4o-mini")
    Settings.llm = OpenAI(
        model="gpt-4o-mini",
        api_key=CONFIG.get_llm_api_key(),
        api_base=CONFIG.llm_api_base,
        temperature=0.1,
    )
    MODEL_NAME = "gpt-4o-mini"

    Settings.embed_model = OpenAIEmbedding(
        model="text-embedding-ada-002",
        api_key=CONFIG.get_embedding_api_key(),
        api_base=CONFIG.embedding_api_base if hasattr(CONFIG, 'embedding_api_base') else None,
    )

Settings.chunk_size = 512
Settings.chunk_overlap = 50


def download_resources(client: EvaluationClient) -> list[dict]:
    """
    Download questions and documents via the API
    """
    print("Downloading questions...")
    questions = client.download_questions(target_path=CONFIG.questions_path)
    print("Downloading documents...")
    client.download_documents(CONFIG.docs_dir)
    print("Documents extracted")
    return questions


def extract_retrieval_refs(nodes: list) -> list[RetrievalRef]:
    """
    Build page references from LlamaIndex metadata.

    doc_id must match mapping.json keys (hash without .pdf extension).
    Page numbers must be 1-indexed per evaluation spec.
    Prefer page_label (usually 1-indexed); page/page_number are often 0-indexed.
    """
    raw_refs: list[RetrievalRef] = []
    for node in nodes:
        if not hasattr(node, "metadata"):
            continue
        metadata = node.metadata or {}
        source = metadata.get("file_name", "") or metadata.get("source", "") or metadata.get("file_path", "")
        if isinstance(source, Path):
            source = str(source)
        if not source:
            continue
        page_label = metadata.get("page_label")
        page_num = metadata.get("page") or metadata.get("page_number") or 0
        try:
            if page_label is not None:
                page_number = int(page_label)
            else:
                page_number = int(page_num) + 1
            if page_number < 1:
                continue
        except (TypeError, ValueError):
            continue
        doc_id = Path(source).stem if "." in Path(source).name else Path(source).name
        if not doc_id:
            continue
        raw_refs.append(RetrievalRef(doc_id=doc_id, page_numbers=[page_number]))
    return normalize_retrieved_pages(raw_refs)


def _parse_answer_by_type(raw: str, answer_type: str):
    """Parse streamed response according to answer_type."""
    text = (raw or "").strip()
    at = str(answer_type or "free_text").lower()
    if at == "number":
        try:
            return float(text.replace(",", "."))
        except (TypeError, ValueError):
            return text
    if at == "boolean":
        lower = text.lower()
        if lower in ("true", "yes", "1"):
            return True
        if lower in ("false", "no", "0"):
            return False
        return text
    if at == "date":
        return text
    if at == "names":
        parts = [p for p in (x.strip() for x in text.replace(",", ";").split(";")) if p]
        return parts if parts else [text]
    if at == "null":
        return None
    return text


_TYPE_INSTRUCTIONS: dict[str, str] = {
    "number":    "Return only the numeric value (integer or decimal). No units, no explanation.",
    "boolean":   "Return only 'true' or 'false'. No explanation.",
    "name":      "Return only the exact name or entity as it appears in the documents. No explanation.",
    "names":     "Return a semicolon-separated list of names only. No explanation.",
    "date":      "Return the date in YYYY-MM-DD format only. No explanation.",
    "free_text": "Answer in full sentences with reasoning grounded in the context.",
}


def build_prompt(context: str, question_text: str, answer_type: str = "free_text") -> str:
    """
    Build a prompt for the model, including answer-type formatting instructions.
    """
    instruction = _TYPE_INSTRUCTIONS.get(answer_type, _TYPE_INSTRUCTIONS["free_text"])
    return (
        f"Answer based on context. {instruction}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question_text}\n\n"
        "Answer:"
    )


# Directories generated at runtime inside starter_kit — skip when archiving
_EXCLUDE_DIRS = {"__pycache__", "docs_corpus", "storage", ".venv", "venv", "env"}
# Specific files generated at runtime — skip when archiving
_EXCLUDE_FILES = {".env", "submission.json", "questions.json", "code_archive.zip"}


def ensure_code_archive(archive_path: Path) -> Path:
    """Archive the entire starter_kit directory, excluding generated/runtime artifacts."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_resolved = archive_path.resolve()
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as zip_file:
        for file_path in ROOT_DIR.rglob("*"):
            if not file_path.is_file():
                continue
            if file_path.resolve() == archive_resolved:
                continue
            parts = set(file_path.relative_to(ROOT_DIR).parts)
            if parts & _EXCLUDE_DIRS:
                continue
            if file_path.name in _EXCLUDE_FILES:
                continue
            zip_file.write(file_path, file_path.relative_to(ROOT_DIR))
    return archive_path


def main() -> None:
    """
    Run the full pipeline and submit results
    """
    client = EvaluationClient.from_env()
    questions = download_resources(client)
    print(f"Loaded {len(questions)} questions")

    print("Loading documents...")
    documents = SimpleDirectoryReader(
        input_dir=CONFIG.docs_dir,
        required_exts=[".pdf"],
        recursive=True,
    ).load_data()
    print(f"Loaded {len(documents)} documents")

    print("Creating index...")
    index = VectorStoreIndex.from_documents(documents, show_progress=True)
    retriever = index.as_retriever(similarity_top_k=3)

    print("\nAnswering questions...")
    builder = SubmissionBuilder(
        architecture_summary=(
            f"LlamaIndex manual RAG with retriever, custom prompt, and {MODEL_NAME} streaming"
        ),
    )
    for index_number, question_item in enumerate(questions, 1):
        question_text = question_item["question"]
        question_id = question_item["id"]
        print(f"[{index_number}/{len(questions)}] {question_id}")

        nodes = retriever.retrieve(question_text)
        context = "\n\n".join([node.text for node in nodes])
        prompt = build_prompt(context, question_text, question_item.get("answer_type", "free_text"))

        telemetry_timer = TelemetryTimer()
        response_chunks: list[str] = []
        for chunk in Settings.llm.stream_complete(prompt):
            telemetry_timer.mark_token()
            response_chunks.append(chunk.delta)

        response_text = "".join(response_chunks)
        answer = _parse_answer_by_type(response_text, question_item.get("answer_type", "free_text"))
        timing = telemetry_timer.finish()
        retrieval_refs = extract_retrieval_refs(nodes)
        usage = UsageMetrics(
            input_tokens=len(TOKENIZER.encode(prompt)),
            output_tokens=len(TOKENIZER.encode(response_text)),
        )
        telemetry = Telemetry(
            timing=TimingMetrics(
                ttft_ms=timing.ttft_ms,
                tpot_ms=timing.tpot_ms,
                total_time_ms=timing.total_time_ms,
            ),
            retrieval=retrieval_refs,
            usage=usage,
            model_name=MODEL_NAME,
        )
        builder.add_answer(
            SubmissionAnswer(
                question_id=question_id,
                answer=answer,
                telemetry=telemetry,
            )
        )

    submission_path = builder.save(str(CONFIG.submission_path))
    code_archive_path = ensure_code_archive(CONFIG.code_archive_path)
    print("\nSaved submission.json")
    print(f"Using code archive: {code_archive_path}")
    print("Submitting...")
    response = client.submit_submission(submission_path, code_archive_path)
    print(response)


if __name__ == "__main__":
    main()