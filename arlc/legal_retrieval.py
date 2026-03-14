"""
Lightweight legal-document-aware retrieval helpers.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is normally available via example deps
    np = None

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - example requirements install pypdf
    PdfReader = None  # type: ignore[assignment]

from arlc.telemetry import RetrievalRef, normalize_retrieved_pages


_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[/.-][a-z0-9]+)*")
_CASE_REF_RE = re.compile(r"\b[A-Z]{2,5}\s*\d{1,4}/\d{4}\b")
_LAW_REF_RE = re.compile(r"\bDIFC LAW NO\.?\s*\d+\s+OF\s+\d{4}\b", re.IGNORECASE)
_ARTICLE_REF_RE = re.compile(r"\bARTICLE\s+\d+[A-Z]?(?:\(\d+\))?\b", re.IGNORECASE)
_SECTION_REF_RE = re.compile(r"\b(?:PART|CHAPTER|SCHEDULE)\s+[A-Z0-9-]+\b", re.IGNORECASE)
_LAW_NAME_RE = re.compile(r"\b[A-Z][A-Za-z&' -]+ Law\b")
_PART_RE = re.compile(r"^PART\s+[A-Z0-9-]+(?:\s*[:.-]\s*.*)?$", re.IGNORECASE)
_CHAPTER_RE = re.compile(r"^CHAPTER\s+[A-Z0-9-]+(?:\s*[-:]\s*.*)?$", re.IGNORECASE)
_SCHEDULE_RE = re.compile(r"^SCHEDULE\s+\d+(?:\s*[-:]\s*.*)?$", re.IGNORECASE)
_ARTICLE_HEADING_RE = re.compile(r"^\d+[A-Z]?\.\s+.{1,120}$")

_JUDGMENT_HEADINGS = {
    "background",
    "discussion",
    "conclusion",
    "introduction",
    "summary",
    "reasons",
    "schedule of reasons",
    "issues",
    "analysis",
}


@dataclass(frozen=True)
class QueryFeatures:
    """Signals extracted from a question for metadata-aware retrieval."""

    original: str
    normalized: str
    case_refs: tuple[str, ...]
    law_refs: tuple[str, ...]
    article_refs: tuple[str, ...]
    section_refs: tuple[str, ...]
    law_names: tuple[str, ...]
    prefers_first_page: bool


@dataclass(frozen=True)
class LegalPage:
    """Page-level retrieval unit with structure-aware metadata."""

    doc_id: str
    page_number: int
    text: str
    retrieval_text: str
    doc_title: str
    doc_type: str
    doc_reference: str
    section_path: tuple[str, ...]
    content_type: str
    metadata_blob: str


@dataclass(frozen=True)
class RetrievedPage:
    """Page returned by the retriever with debugging scores."""

    page: LegalPage
    score: float
    dense_rank: int | None = None
    lexical_rank: int | None = None


class _BM25Index:
    """Simple BM25 implementation with an inverted index."""

    def __init__(self, tokenized_docs: list[list[str]]) -> None:
        self._k1 = 1.5
        self._b = 0.75
        self._k2 = 1.2
        self._doc_lengths = [len(tokens) for tokens in tokenized_docs]
        self._avgdl = sum(self._doc_lengths) / len(self._doc_lengths) if tokenized_docs else 0.0
        self._idf: dict[str, float] = {}
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        doc_frequencies: Counter[str] = Counter()
        for doc_index, tokens in enumerate(tokenized_docs):
            term_frequencies = Counter(tokens)
            doc_frequencies.update(term_frequencies.keys())
            for term, frequency in term_frequencies.items():
                self._postings[term].append((doc_index, frequency))

        total_docs = len(tokenized_docs)
        for term, frequency in doc_frequencies.items():
            self._idf[term] = math.log(1 + (total_docs - frequency + 0.5) / (frequency + 0.5))

    def score(self, query_tokens: list[str]) -> list[float]:
        """Return BM25 scores for all docs."""
        if not self._doc_lengths:
            return []

        scores = [0.0] * len(self._doc_lengths)
        query_frequencies = Counter(token for token in query_tokens if token in self._idf)
        for term, qf in query_frequencies.items():
            idf = self._idf[term]
            for doc_index, frequency in self._postings.get(term, []):
                doc_length = self._doc_lengths[doc_index]
                denom = frequency + self._k1 * (1 - self._b + self._b * doc_length / max(self._avgdl, 1.0))
                tf = frequency * (self._k1 + 1) / max(denom, 1e-9)
                qtf = qf * (self._k2 + 1) / (qf + self._k2)
                scores[doc_index] += idf * tf * qtf
        return scores


class LegalHybridRetriever:
    """Hybrid dense + BM25 retriever tailored to legal PDFs."""

    def __init__(
        self,
        *,
        pages: list[LegalPage],
        embeddings: list[list[float]] | None,
        documents_indexed: int,
        rank_cutoff: int = 80,
        rrf_k: int = 20,
    ) -> None:
        self.pages = pages
        self.page_count = len(pages)
        self.document_count = documents_indexed
        self._rank_cutoff = rank_cutoff
        self._rrf_k = rrf_k
        self._bm25 = _BM25Index([_tokenize(page.retrieval_text) for page in pages])
        self._dense_embeddings = _normalize_embeddings(embeddings or [])

    @classmethod
    def from_pdf_dir(cls, input_dir: str | Path, embedding_model: Any | None) -> "LegalHybridRetriever":
        """Parse PDFs, build contextualized page units, and embed them once."""
        if PdfReader is None:
            raise ImportError("pypdf is required for LegalHybridRetriever.")

        pdf_paths = sorted(Path(input_dir).rglob("*.pdf"))
        pages: list[LegalPage] = []
        for pdf_path in pdf_paths:
            pages.extend(_extract_pages_from_pdf(pdf_path))

        retrieval_texts = [page.retrieval_text for page in pages]
        embeddings = _embed_documents(embedding_model, retrieval_texts) if embedding_model is not None else None
        return cls(pages=pages, embeddings=embeddings, documents_indexed=len(pdf_paths))

    def retrieve(
        self,
        question_text: str,
        *,
        embedding_model: Any,
        answer_type: str = "free_text",
        max_pages: int | None = None,
    ) -> list[RetrievedPage]:
        """Retrieve a small set of high-value pages for the question."""
        if not self.pages:
            return []

        features = _extract_query_features(question_text)
        query_tokens = _tokenize(features.normalized)
        lexical_scores = self._bm25.score(query_tokens)
        if embedding_model is not None and self._has_dense_embeddings:
            dense_scores = _dense_scores(self._dense_embeddings, _embed_query(embedding_model, question_text))
        else:
            dense_scores = [0.0] * len(self.pages)

        dense_top_indices = _top_indices(dense_scores, self._rank_cutoff)
        lexical_top_indices = _top_indices(lexical_scores, self._rank_cutoff)
        dense_ranks = {index: rank for rank, index in enumerate(dense_top_indices, start=1)}
        lexical_ranks = {index: rank for rank, index in enumerate(lexical_top_indices, start=1)}

        candidate_indices = set(dense_top_indices[: max(self._rank_cutoff // 2, 10)])
        candidate_indices.update(index for index in lexical_top_indices if lexical_scores[index] > 0)
        if not candidate_indices:
            candidate_indices.update(dense_top_indices[:5])

        scored_pages: list[RetrievedPage] = []
        for index in candidate_indices:
            page = self.pages[index]
            score = 0.0
            dense_rank = dense_ranks.get(index)
            lexical_rank = lexical_ranks.get(index)
            if dense_rank is not None and self._has_dense_embeddings:
                score += 0.62 / (self._rrf_k + dense_rank)
            if lexical_rank is not None and lexical_scores[index] > 0:
                score += 0.38 / (self._rrf_k + lexical_rank)
            elif not self._has_dense_embeddings and lexical_rank is not None:
                score += 0.65 / (self._rrf_k + lexical_rank)
            score += _metadata_bonus(features, page)
            if page.content_type == "toc":
                score -= 0.018
            scored_pages.append(
                RetrievedPage(
                    page=page,
                    score=score,
                    dense_rank=dense_rank,
                    lexical_rank=lexical_rank,
                )
            )

        scored_pages.sort(key=lambda item: item.score, reverse=True)
        return _select_pages(scored_pages, features, max_pages or _default_page_budget(answer_type))

    def build_context(self, retrieved_pages: list[RetrievedPage], *, max_chars: int = 14000) -> str:
        """Build compact context blocks from selected pages."""
        blocks: list[str] = []
        current_chars = 0
        for item in retrieved_pages:
            page = item.page
            header_parts = [
                f"Doc: {page.doc_title or page.doc_id}",
                f"Page: {page.page_number}",
            ]
            if page.doc_reference:
                header_parts.append(f"Ref: {page.doc_reference}")
            if page.section_path:
                header_parts.append(f"Section: {' > '.join(page.section_path)}")
            block = f"[{' | '.join(header_parts)}]\n{page.text}"
            if blocks and current_chars + len(block) > max_chars:
                break
            blocks.append(block)
            current_chars += len(block)
        return "\n\n".join(blocks)

    def to_retrieval_refs(self, retrieved_pages: list[RetrievedPage]) -> list[RetrievalRef]:
        """Convert retrieved pages into evaluator telemetry refs."""
        raw_refs = [
            RetrievalRef(doc_id=item.page.doc_id, page_numbers=[item.page.page_number]) for item in retrieved_pages
        ]
        return normalize_retrieved_pages(raw_refs)

    @property
    def _has_dense_embeddings(self) -> bool:
        if np is not None:
            return bool(getattr(self._dense_embeddings, "size", 0))
        return bool(self._dense_embeddings)


def _extract_pages_from_pdf(pdf_path: Path) -> list[LegalPage]:
    reader = PdfReader(str(pdf_path))
    pages: list[LegalPage] = []
    first_page_text = _normalize_text(reader.pages[0].extract_text() or "") if reader.pages else ""
    doc_title = _extract_document_title(reader, first_page_text, pdf_path.stem)
    doc_type = _detect_document_type(doc_title, first_page_text)
    doc_reference = _extract_document_reference(doc_title, first_page_text)
    section_path: tuple[str, ...] = ()

    for page_number, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        text = _normalize_text(raw_text)
        if not text:
            continue
        lines = _clean_lines(raw_text)
        content_type = "toc" if _is_toc_page(lines, text) else "body"
        section_path = _update_section_path(doc_type, section_path, lines, content_type)
        retrieval_text = _build_retrieval_text(
            doc_title=doc_title,
            doc_type=doc_type,
            doc_reference=doc_reference,
            section_path=section_path,
            page_number=page_number,
            content_type=content_type,
            body_text=text,
        )
        metadata_blob = " ".join(
            part
            for part in [
                doc_title.lower(),
                doc_reference.lower(),
                " ".join(section.lower() for section in section_path),
                content_type.lower(),
            ]
            if part
        )
        pages.append(
            LegalPage(
                doc_id=pdf_path.stem,
                page_number=page_number,
                text=text,
                retrieval_text=retrieval_text,
                doc_title=doc_title,
                doc_type=doc_type,
                doc_reference=doc_reference,
                section_path=section_path,
                content_type=content_type,
                metadata_blob=metadata_blob,
            )
        )
    return pages


def _extract_document_title(reader: Any, first_page_text: str, fallback: str) -> str:
    metadata = reader.metadata or {}
    title = str(metadata.get("/Title") or "").strip()
    if title:
        return _normalize_text(title)
    if first_page_text:
        first_line = first_page_text.split("\n", 1)[0].strip()
        if first_line:
            return first_line[:160]
    return fallback


def _extract_document_reference(doc_title: str, first_page_text: str) -> str:
    haystack = f"{doc_title}\n{first_page_text}".upper()
    for pattern in (_CASE_REF_RE, _LAW_REF_RE):
        match = pattern.search(haystack)
        if match:
            return _collapse_spaces(match.group(0))
    return ""


def _detect_document_type(doc_title: str, first_page_text: str) -> str:
    haystack = f"{doc_title}\n{first_page_text}".upper()
    if "LAW" in haystack or "SCHEDULE" in haystack:
        return "law"
    if "COURT" in haystack or _CASE_REF_RE.search(haystack):
        return "court"
    return "general"


def _clean_lines(raw_text: str) -> list[str]:
    lines: list[str] = []
    for raw_line in raw_text.splitlines():
        normalized = _collapse_spaces(_replace_ligatures(raw_line))
        if normalized:
            lines.append(normalized)
    return lines


def _normalize_text(text: str) -> str:
    normalized = _replace_ligatures(text)
    normalized = normalized.replace("\u00a0", " ")
    normalized = re.sub(r"-\s*\n\s*", "", normalized)
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _replace_ligatures(text: str) -> str:
    return (
        text.replace("ﬁ", "fi")
        .replace("ﬂ", "fl")
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("–", "-")
        .replace("—", "-")
    )


def _collapse_spaces(text: str) -> str:
    return " ".join(text.split())


def _is_toc_page(lines: list[str], text: str) -> bool:
    lowered_text = text.lower()
    dotted_lines = sum(1 for line in lines if re.search(r"\.{3,}\s*\d+\s*$", line))
    numbered_lines = sum(1 for line in lines if re.search(r"\b\d+\s*$", line) and len(line) < 140)
    if "contents" in lowered_text[:600] and (dotted_lines >= 2 or numbered_lines >= 8):
        return True
    return dotted_lines >= 4 or numbered_lines >= 12


def _update_section_path(
    doc_type: str,
    current_path: tuple[str, ...],
    lines: list[str],
    content_type: str,
) -> tuple[str, ...]:
    if content_type == "toc":
        return current_path
    if doc_type == "law":
        return _update_law_section_path(current_path, lines)
    if doc_type == "court":
        return _update_court_section_path(current_path, lines)
    return current_path


def _update_law_section_path(current_path: tuple[str, ...], lines: list[str]) -> tuple[str, ...]:
    part = _first_match(lines, _PART_RE)
    chapter = _first_match(lines, _CHAPTER_RE)
    schedule = _first_match(lines, _SCHEDULE_RE)
    article = next(
        (line for line in lines[:20] if _ARTICLE_HEADING_RE.match(line) and len(line.split()) <= 12),
        None,
    )

    sections = list(current_path)
    if schedule:
        sections = [schedule]
    elif part:
        sections = [part]
    if chapter:
        sections = [item for item in sections if not item.upper().startswith("SCHEDULE")]
        if not sections or not sections[0].upper().startswith("PART"):
            sections = []
        if sections and sections[-1].upper().startswith("CHAPTER"):
            sections[-1] = chapter
        else:
            sections.append(chapter)
    elif sections and sections[-1].upper().startswith("CHAPTER") and part:
        sections = [part]

    if article:
        sections = [item for item in sections if not re.match(r"^\d+[A-Z]?\.", item)]
        sections.append(article)
    return tuple(sections[:4])


def _update_court_section_path(current_path: tuple[str, ...], lines: list[str]) -> tuple[str, ...]:
    for line in lines[:25]:
        lowered = line.lower()
        if lowered in _JUDGMENT_HEADINGS or lowered.startswith("the claimant") or lowered.startswith("the defendant"):
            if any(keyword in lowered for keyword in ("submissions", "objections", "position", "case")):
                return (line,)
            if lowered in _JUDGMENT_HEADINGS:
                return (line,)
        if lowered.startswith("the appellant") or lowered.startswith("the respondent"):
            if any(keyword in lowered for keyword in ("submissions", "objections", "position", "case")):
                return (line,)
        if lowered in _JUDGMENT_HEADINGS:
            return (line,)
    return current_path


def _build_retrieval_text(
    *,
    doc_title: str,
    doc_type: str,
    doc_reference: str,
    section_path: tuple[str, ...],
    page_number: int,
    content_type: str,
    body_text: str,
) -> str:
    context_lines = [
        f"Document title: {doc_title}",
        f"Document type: {doc_type}",
        f"Page number: {page_number}",
    ]
    if doc_reference:
        context_lines.append(f"Document reference: {doc_reference}")
    if section_path:
        context_lines.append(f"Section path: {' > '.join(section_path)}")
    if content_type != "body":
        context_lines.append(f"Content type: {content_type}")
    context_lines.append(body_text[:5000])
    return "\n".join(context_lines)


def _extract_query_features(question_text: str) -> QueryFeatures:
    normalized = _normalize_text(question_text)
    uppercase = normalized.upper()
    case_refs = tuple(sorted({_collapse_spaces(match.group(0)) for match in _CASE_REF_RE.finditer(uppercase)}))
    law_refs = tuple(sorted({_collapse_spaces(match.group(0)) for match in _LAW_REF_RE.finditer(uppercase)}))
    article_refs = tuple(
        sorted({_collapse_spaces(match.group(0)).lower() for match in _ARTICLE_REF_RE.finditer(uppercase)})
    )
    section_refs = tuple(
        sorted({_collapse_spaces(match.group(0)).lower() for match in _SECTION_REF_RE.finditer(uppercase)})
    )
    law_names = tuple(sorted({match.group(0).lower() for match in _LAW_NAME_RE.finditer(question_text)}))
    prefers_first_page = any(
        phrase in normalized.lower()
        for phrase in (
            "title page",
            "date of issue",
            "issue date",
            "main party",
            "main parties",
            "claimant",
            "defendant",
            "appellant",
            "respondent",
            "applicant",
            "official difc law number",
        )
    )
    return QueryFeatures(
        original=question_text,
        normalized=normalized.lower(),
        case_refs=case_refs,
        law_refs=law_refs,
        article_refs=article_refs,
        section_refs=section_refs,
        law_names=law_names,
        prefers_first_page=prefers_first_page,
    )


def _metadata_bonus(features: QueryFeatures, page: LegalPage) -> float:
    bonus = 0.0
    metadata_blob = page.metadata_blob
    text_lower = page.text.lower()
    if features.case_refs and any(case_ref.lower() in metadata_blob or case_ref.lower() in text_lower for case_ref in features.case_refs):
        bonus += 0.028
    if features.law_refs and any(law_ref.lower() in metadata_blob or law_ref.lower() in text_lower for law_ref in features.law_refs):
        bonus += 0.024
    if features.law_names and any(law_name in metadata_blob or law_name in text_lower for law_name in features.law_names):
        bonus += 0.020
    if features.article_refs and any(article_ref in metadata_blob or article_ref in text_lower for article_ref in features.article_refs):
        bonus += 0.018
    if features.section_refs and any(section_ref in metadata_blob or section_ref in text_lower for section_ref in features.section_refs):
        bonus += 0.010
    if features.prefers_first_page and page.page_number == 1:
        bonus += 0.020
    return bonus


def _select_pages(scored_pages: list[RetrievedPage], features: QueryFeatures, max_pages: int) -> list[RetrievedPage]:
    preselected: list[RetrievedPage] = []
    selected_keys: set[tuple[str, int]] = set()

    # Comparison questions often mention multiple case references.
    # Force one high-scoring page per referenced case before general top-k selection.
    for case_ref in features.case_refs:
        for item in scored_pages:
            page = item.page
            haystack = f"{page.metadata_blob} {page.text.lower()}"
            if case_ref.lower() in haystack:
                key = (page.doc_id, page.page_number)
                if key not in selected_keys:
                    preselected.append(item)
                    selected_keys.add(key)
                break
        if len(preselected) >= max_pages:
            return preselected[:max_pages]

    selected: list[RetrievedPage] = []
    pages_per_doc: Counter[str] = Counter()
    for item in preselected:
        selected.append(item)
        pages_per_doc[item.page.doc_id] += 1

    for item in scored_pages:
        key = (item.page.doc_id, item.page.page_number)
        if key in selected_keys:
            continue
        if pages_per_doc[item.page.doc_id] >= 2 and len(selected) + 1 < max_pages:
            continue
        selected.append(item)
        selected_keys.add(key)
        pages_per_doc[item.page.doc_id] += 1
        if len(selected) >= max_pages:
            break
    return selected


def _default_page_budget(answer_type: str) -> int:
    answer_type = (answer_type or "free_text").lower()
    if answer_type in {"number", "boolean", "name", "date"}:
        return 2
    if answer_type == "names":
        return 3
    return 4


def _embed_documents(embedding_model: Any, texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    if hasattr(embedding_model, "get_text_embedding_batch"):
        embeddings: list[list[float]] = []
        for start_index in range(0, len(texts), 32):
            batch = texts[start_index : start_index + 32]
            embeddings.extend(embedding_model.get_text_embedding_batch(batch))
        return embeddings
    if hasattr(embedding_model, "embed_documents"):
        return embedding_model.embed_documents(texts)
    if hasattr(embedding_model, "get_text_embedding"):
        return [embedding_model.get_text_embedding(text) for text in texts]
    raise TypeError("Unsupported embedding model. Expected LlamaIndex or LangChain embeddings object.")


def _embed_query(embedding_model: Any, text: str) -> list[float]:
    if hasattr(embedding_model, "get_query_embedding"):
        return embedding_model.get_query_embedding(text)
    if hasattr(embedding_model, "embed_query"):
        return embedding_model.embed_query(text)
    if hasattr(embedding_model, "get_text_embedding"):
        return embedding_model.get_text_embedding(text)
    raise TypeError("Unsupported embedding model. Expected LlamaIndex or LangChain embeddings object.")


def _normalize_embeddings(embeddings: list[list[float]]) -> Any:
    if not embeddings:
        if np is None:
            return []
        return np.empty((0, 0), dtype=float)
    if np is None:
        return [_normalize_vector(vector) for vector in embeddings]
    matrix = np.asarray(embeddings, dtype=float)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _normalize_vector(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _dense_scores(embedding_matrix: Any, query_embedding: list[float]) -> list[float]:
    if np is not None:
        query_vector = np.asarray(query_embedding, dtype=float)
        query_norm = np.linalg.norm(query_vector) or 1.0
        return (embedding_matrix @ (query_vector / query_norm)).tolist()

    normalized_query = _normalize_vector(query_embedding)
    return [
        sum(doc_value * query_value for doc_value, query_value in zip(doc_vector, normalized_query))
        for doc_vector in embedding_matrix
    ]


def _top_indices(scores: list[float], limit: int) -> list[int]:
    if not scores:
        return []
    return sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)[:limit]


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _first_match(lines: list[str], pattern: re.Pattern[str]) -> str | None:
    return next((line for line in lines[:20] if pattern.match(line)), None)
