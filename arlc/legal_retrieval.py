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


@dataclass(frozen=True)
class LegalChunk:
    """Chunk-level retrieval unit within a page with enhanced legal metadata."""

    doc_id: str
    page_number: int
    chunk_index: int
    text: str
    retrieval_text: str
    doc_title: str
    doc_type: str
    doc_reference: str
    section_path: tuple[str, ...]
    content_type: str
    metadata_blob: str
    case_type: str
    case_number: str
    parties_claimant: str
    parties_defendant: str
    date_of_issue: str
    section_type: str
    is_first_chunk: bool
    is_last_chunk: bool


@dataclass(frozen=True)
class RetrievedChunk:
    """Chunk returned by the retriever with debugging scores."""

    chunk: LegalChunk
    score: float
    dense_rank: int | None = None
    lexical_rank: int | None = None


class ParagraphChunker:
    """Split pages into paragraph-based chunks."""

    def __init__(self, min_length: int = 50, max_length: int = 1024) -> None:
        self.min_length = min_length
        self.max_length = max_length

    def chunk_page(self, page: LegalPage) -> list[LegalChunk]:
        """Split a page into paragraph chunks."""
        chunks: list[LegalChunk] = []
        
        page_lines = page.text.split("\n")
        current_paragraph: list[str] = []
        
        for line in page_lines:
            stripped = line.strip()
            if not stripped:
                if current_paragraph:
                    chunk_text = " ".join(current_paragraph)
                    if len(chunk_text) >= self.min_length:
                        chunks.extend(self._create_chunks_from_text(chunk_text, page))
                    current_paragraph = []
            else:
                current_paragraph.append(stripped)
        
        if current_paragraph:
            chunk_text = " ".join(current_paragraph)
            if len(chunk_text) >= self.min_length:
                chunks.extend(self._create_chunks_from_text(chunk_text, page))
        
        if not chunks:
            chunks.extend(self._create_chunk_from_full_page(page))
        
        return chunks

    def _create_chunks_from_text(self, text: str, page: LegalPage) -> list[LegalChunk]:
        """Split text into chunks respecting max_length."""
        chunks: list[LegalChunk] = []
        
        if len(text) <= self.max_length:
            chunks.append(self._make_chunk(text, page, 0))
            return chunks
        
        sentences = self._split_sentences(text)
        current_chunk: list[str] = []
        current_length = 0
        chunk_index = 0
        
        for sentence in sentences:
            sentence_len = len(sentence)
            if current_length + sentence_len > self.max_length and current_chunk:
                chunk_text = " ".join(current_chunk)
                chunks.append(self._make_chunk(chunk_text, page, chunk_index))
                chunk_index += 1
                
                overlap_text = " ".join(current_chunk[-2:])
                current_chunk = [overlap_text, sentence] if overlap_text else [sentence]
                current_length = len(overlap_text) + len(sentence) + 1
            else:
                current_chunk.append(sentence)
                current_length += sentence_len + 1
        
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            chunks.append(self._make_chunk(chunk_text, page, chunk_index))
        
        return chunks

    def _make_chunk(self, text: str, page: LegalPage, chunk_index: int) -> LegalChunk:
        return LegalChunk(
            doc_id=page.doc_id,
            page_number=page.page_number,
            chunk_index=chunk_index,
            text=text,
            retrieval_text=text,
            doc_title=page.doc_title,
            doc_type=page.doc_type,
            doc_reference=page.doc_reference,
            section_path=page.section_path,
            content_type=page.content_type,
            metadata_blob=page.metadata_blob,
            case_type=page.doc_type,
            case_number=page.doc_reference,
            parties_claimant="",
            parties_defendant="",
            date_of_issue="",
            section_type="body",
            is_first_chunk=False,
            is_last_chunk=False,
        )

    def _create_chunk_from_full_page(self, page: LegalPage) -> list[LegalChunk]:
        """Create a single chunk from the full page text."""
        return [self._make_chunk(page.text[:self.max_length], page, 0)]

    def _split_sentences(self, text: str) -> list[str]:
        """Simple sentence splitting."""
        import re
        sentence_end = re.compile(r'(?<=[.!?])\s+')
        sentences = sentence_end.split(text)
        return [s.strip() for s in sentences if s.strip()]


class LegalDocumentChunker:
    """Chunk legal documents by structure with metadata enrichment.
    
    This chunker is designed for legal documents (court cases, laws, etc.)
    and respects:
    - Document structure (orders, schedules, sections)
    - Metadata enrichment (case info, parties, dates)
    - Smart overlap between chunks
    """

    _ORDER_RE = re.compile(r"IT IS HEREBY ORDERED THAT", re.IGNORECASE)
    _SCHEDULE_RE = re.compile(r"(?:^|\n)(?:SCHEDULE|Schedule)[\s]+(?:OF\s+)?(?:REASONS|REASON)", re.IGNORECASE)
    _INTRODUCTION_RE = re.compile(r"(?:^|\n)(?:INTRODUCTION|INTRODUCTION\.|Background|BACKGROUND)", re.IGNORECASE)
    _CONCLUSION_RE = re.compile(r"(?:^|\n)(?:CONCLUSION|CONCLUSION\.|Decision|DECISION|Ruling|RULING)", re.IGNORECASE)
    _ANALYSIS_RE = re.compile(r"(?:^|\n)(?:ANALYSIS|DISCUSSION|ISSUES|FINDINGS)", re.IGNORECASE)
    _DATE_RE = re.compile(r"Date of [Ii]ssue[:\s]*([A-Za-z0-9,\s]+?)(?:\n|$)")
    _CLAIMANT_RE = re.compile(r"(?i)(?:Claimant|Plaintiff|Applicant)[:\s]+([^\n]+?)(?=\n\s*(?:and|Defendant|vs|v\.|Respondent)|$)", re.IGNORECASE)
    _DEFENDANT_RE = re.compile(r"(?i)(?:Defendant|Respondent)[:\s]+([^\n]+?)(?=\n\s*(?:and|Claimant|vs|v\.)|$)", re.IGNORECASE)
    _NUMBERED_PARAGRAPH_RE = re.compile(r"(?:^|\n)(\d+[A-Z]?\.\s+.{10,200})", re.MULTILINE)

    def __init__(
        self,
        min_chunk_size: int = 100,
        max_chunk_size: int = 1024,
        include_metadata: bool = True,
        section_overlap: bool = True,
    ) -> None:
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.include_metadata = include_metadata
        self.section_overlap = section_overlap

    def extract_document_metadata(self, page: LegalPage) -> dict[str, str]:
        """Extract metadata from the first page of a document."""
        if page.page_number != 1:
            return {}
        
        text = page.text
        metadata: dict[str, str] = {
            "case_type": page.doc_type or "unknown",
            "case_number": page.doc_reference or "",
            "date_of_issue": "",
            "parties_claimant": "",
            "parties_defendant": "",
        }
        
        date_match = self._DATE_RE.search(text)
        if date_match:
            metadata["date_of_issue"] = date_match.group(1).strip()
        
        claimant_match = self._CLAIMANT_RE.search(text)
        if claimant_match:
            metadata["parties_claimant"] = claimant_match.group(1).strip()[:200]
        
        defendant_match = self._DEFENDANT_RE.search(text)
        if defendant_match:
            metadata["parties_defendant"] = defendant_match.group(1).strip()[:200]
        
        return metadata

    def detect_section_type(self, text: str, page_num: int) -> str:
        """Detect the type of section based on content."""
        if self._ORDER_RE.search(text):
            return "order"
        if self._SCHEDULE_RE.search(text):
            return "schedule"
        if page_num == 1:
            return "title"
        if self._INTRODUCTION_RE.search(text):
            return "introduction"
        if self._CONCLUSION_RE.search(text):
            return "conclusion"
        if self._ANALYSIS_RE.search(text):
            return "analysis"
        if self._NUMBERED_PARAGRAPH_RE.search(text):
            return "numbered_section"
        return "body"

    def chunk_page(
        self,
        page: LegalPage,
        doc_metadata: dict[str, str],
        is_first_page: bool = False,
        is_last_page: bool = False,
    ) -> list[LegalChunk]:
        """Split a page into legal-aware chunks."""
        chunks: list[LegalChunk] = []
        
        sections = self._split_into_sections(page.text)
        
        for section_idx, (section_type, section_text) in enumerate(sections):
            if not section_text.strip() or len(section_text.strip()) < self.min_chunk_size:
                continue
            
            section_chunks = self._chunk_text_by_size(
                section_text,
                page,
                doc_metadata,
                section_type,
                section_idx,
                is_first_page and section_idx == 0,
                is_last_page and section_idx == len(sections) - 1,
            )
            chunks.extend(section_chunks)
        
        if not chunks:
            chunks.append(self._create_chunk_from_text(
                page.text[:self.max_chunk_size],
                page,
                doc_metadata,
                "body",
                0,
                is_first_page,
                is_last_page,
            ))
        
        return chunks

    def _split_into_sections(self, text: str) -> list[tuple[str, str]]:
        """Split text into sections based on legal document markers."""
        sections: list[tuple[str, str]] = []
        
        order_match = self._ORDER_RE.search(text)
        schedule_match = self._SCHEDULE_RE.search(text)
        
        if order_match and schedule_match:
            if order_match.start() < schedule_match.start():
                sections.append(("order", text[:order_match.start()].strip()))
                sections.append(("order_items", text[order_match.start():].strip()))
            else:
                sections.append(("schedule", text[:schedule_match.start()].strip()))
                sections.append(("order_items", text[schedule_match.start():].strip()))
        elif order_match:
            sections.append(("order", text[order_match.start():].strip()))
        elif schedule_match:
            sections.append(("schedule", text[schedule_match.start():].strip()))
        else:
            sections.append(("body", text))
        
        if not sections:
            sections.append(("body", text))
        
        return sections

    def _chunk_text_by_size(
        self,
        text: str,
        page: LegalPage,
        doc_metadata: dict[str, str],
        section_type: str,
        section_index: int,
        is_first_chunk: bool,
        is_last_chunk: bool,
    ) -> list[LegalChunk]:
        """Split text into size-constrained chunks with overlap."""
        chunks: list[LegalChunk] = []
        
        if len(text) <= self.max_chunk_size:
            return [self._create_chunk_from_text(
                text, page, doc_metadata, section_type, section_index,
                is_first_chunk, is_last_chunk,
            )]
        
        paragraphs = self._split_into_paragraphs(text)
        current_chunk_parts: list[str] = []
        current_length = 0
        chunk_idx = 0
        
        for para in paragraphs:
            para_len = len(para)
            
            if current_length + para_len > self.max_chunk_size and current_chunk_parts:
                chunk_text = " ".join(current_chunk_parts)
                chunks.append(self._create_chunk_from_text(
                    chunk_text, page, doc_metadata, section_type, chunk_idx,
                    is_first_chunk and chunk_idx == 0, False,
                ))
                chunk_idx += 1
                
                if self.section_overlap and len(current_chunk_parts) >= 2:
                    overlap_text = " ".join(current_chunk_parts[-2:])
                    current_chunk_parts = [overlap_text, para]
                    current_length = len(overlap_text) + para_len + 1
                else:
                    current_chunk_parts = [para]
                    current_length = para_len
            else:
                current_chunk_parts.append(para)
                current_length += para_len + 1
        
        if current_chunk_parts:
            chunk_text = " ".join(current_chunk_parts)
            chunks.append(self._create_chunk_from_text(
                chunk_text, page, doc_metadata, section_type, chunk_idx,
                is_first_chunk and chunk_idx == 0, is_last_chunk,
            ))
        
        return chunks

    def _split_into_paragraphs(self, text: str) -> list[str]:
        """Split text into paragraphs."""
        lines = text.split("\n")
        paragraphs: list[str] = []
        current: list[str] = []
        
        for line in lines:
            stripped = line.strip()
            if not stripped:
                if current:
                    paragraphs.append(" ".join(current))
                    current = []
            else:
                current.append(stripped)
        
        if current:
            paragraphs.append(" ".join(current))
        
        if not paragraphs:
            paragraphs = [text]
        
        return paragraphs

    def _create_chunk_from_text(
        self,
        text: str,
        page: LegalPage,
        doc_metadata: dict[str, str],
        section_type: str,
        chunk_index: int,
        is_first: bool,
        is_last: bool,
    ) -> LegalChunk:
        """Create a LegalChunk with enriched metadata."""
        
        retrieval_text = text
        if self.include_metadata:
            prefix_parts = []
            
            if is_first and doc_metadata.get("case_number"):
                case_info = doc_metadata["case_number"]
                if doc_metadata.get("case_type"):
                    case_info = f"{doc_metadata['case_type']} - {case_info}"
                prefix_parts.append(f"[Case: {case_info}]")
            
            if doc_metadata.get("date_of_issue"):
                prefix_parts.append(f"[Date: {doc_metadata['date_of_issue']}]")
            
            if prefix_parts:
                retrieval_text = " ".join(prefix_parts) + " " + text
        
        metadata_blob = " ".join([
            page.doc_title.lower() if page.doc_title else "",
            page.doc_reference.lower() if page.doc_reference else "",
            doc_metadata.get("case_type", "").lower(),
            doc_metadata.get("date_of_issue", "").lower(),
            section_type,
        ])
        
        return LegalChunk(
            doc_id=page.doc_id,
            page_number=page.page_number,
            chunk_index=chunk_index,
            text=text,
            retrieval_text=retrieval_text,
            doc_title=page.doc_title,
            doc_type=page.doc_type or doc_metadata.get("case_type", ""),
            doc_reference=page.doc_reference or doc_metadata.get("case_number", ""),
            section_path=page.section_path,
            content_type=page.content_type,
            metadata_blob=metadata_blob,
            case_type=doc_metadata.get("case_type", page.doc_type or ""),
            case_number=doc_metadata.get("case_number", page.doc_reference or ""),
            parties_claimant=doc_metadata.get("parties_claimant", ""),
            parties_defendant=doc_metadata.get("parties_defendant", ""),
            date_of_issue=doc_metadata.get("date_of_issue", ""),
            section_type=section_type,
            is_first_chunk=is_first,
            is_last_chunk=is_last,
        )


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
        chunker: ParagraphChunker | LegalDocumentChunker | None = None,
        embedding_model: Any | None = None,
    ) -> None:
        self.pages = pages
        self.page_count = len(pages)
        self.document_count = documents_indexed
        self._rank_cutoff = rank_cutoff
        self._rrf_k = rrf_k
        self._chunker = chunker
        
        self.chunks: list[LegalChunk] = []
        self._bm25 = _BM25Index([_tokenize(page.retrieval_text) for page in pages])
        self._dense_embeddings = _normalize_embeddings(embeddings or [])
        
        if chunker and embedding_model:
            self._build_chunks(chunker, embedding_model)

    def _build_chunks(
        self,
        chunker: ParagraphChunker | LegalDocumentChunker,
        embedding_model: Any,
    ) -> None:
        """Build chunks from pages with legal-aware metadata extraction."""
        self.chunks = []
        
        is_legal_chunker = isinstance(chunker, LegalDocumentChunker)
        
        doc_metadata_cache: dict[str, dict[str, str]] = {}
        
        for page in self.pages:
            doc_id = page.doc_id
            
            if is_legal_chunker and page.page_number == 1:
                doc_metadata_cache[doc_id] = chunker.extract_document_metadata(page)
                page_chunks = chunker.chunk_page(
                    page,
                    doc_metadata_cache[doc_id],
                    is_first_page=True,
                    is_last_page=len([p for p in self.pages if p.doc_id == doc_id]) == 1,
                )
            elif is_legal_chunker:
                if doc_id not in doc_metadata_cache:
                    doc_metadata_cache[doc_id] = chunker.extract_document_metadata(page)
                doc_pages = [p for p in self.pages if p.doc_id == doc_id]
                is_last = page.page_number == len(doc_pages)
                page_chunks = chunker.chunk_page(
                    page,
                    doc_metadata_cache[doc_id],
                    is_first_page=False,
                    is_last_page=is_last,
                )
            else:
                page_chunks = chunker.chunk_page(page)
            
            self.chunks.extend(page_chunks)
        
        if self.chunks and embedding_model:
            chunk_texts = [chunk.retrieval_text for chunk in self.chunks]
            chunk_embeddings = _embed_documents(embedding_model, chunk_texts) if embedding_model else None
            self._chunk_embeddings = _normalize_embeddings(chunk_embeddings or [])
        else:
            self._chunk_embeddings = []

    @classmethod
    def from_pdf_dir(
        cls,
        input_dir: str | Path,
        embedding_model: Any | None,
        chunking_strategy: str = "paragraph",
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        chunk_include_metadata: bool = True,
    ) -> "LegalHybridRetriever":
        """Parse PDFs, build contextualized page units, and optionally chunk them.
        
        Args:
            input_dir: Directory containing PDF files
            embedding_model: Model to use for embeddings (optional)
            chunking_strategy: Strategy for chunking - "page", "paragraph", or "legal"
            chunk_size: Maximum size of chunks
            chunk_overlap: Overlap between chunks (for paragraph strategy)
            chunk_include_metadata: Whether to include metadata in chunks (for legal strategy)
        """
        if PdfReader is None:
            raise ImportError("pypdf is required for LegalHybridRetriever.")

        pdf_paths = sorted(Path(input_dir).rglob("*.pdf"))
        if not pdf_paths:
            raise ValueError(f"No PDF files found in {input_dir}")
        
        pages: list[LegalPage] = []
        for pdf_path in pdf_paths:
            pages.extend(_extract_pages_from_pdf(pdf_path))

        retrieval_texts = [page.retrieval_text for page in pages]
        embeddings = _embed_documents(embedding_model, retrieval_texts) if embedding_model is not None else None
        
        chunker: ParagraphChunker | LegalDocumentChunker | None = None
        
        if chunking_strategy == "paragraph":
            chunker = ParagraphChunker(min_length=chunk_size // 4, max_length=chunk_size)
        elif chunking_strategy == "legal":
            chunker = LegalDocumentChunker(
                min_chunk_size=chunk_size // 4,
                max_chunk_size=chunk_size,
                include_metadata=chunk_include_metadata,
                section_overlap=chunk_overlap > 0,
            )
        
        return cls(
            pages=pages,
            embeddings=embeddings,
            documents_indexed=len(pdf_paths),
            chunker=chunker,
            embedding_model=embedding_model,
        )

    def retrieve(
        self,
        question_text: str,
        *,
        embedding_model: Any,
        answer_type: str = "free_text",
        max_pages: int | None = None,
    ) -> list[RetrievedPage]:
        """Retrieve a small set of high-value pages for the question."""
        # P0 FIX: Use chunk-level retrieval when chunks are available
        chunk_embeds = getattr(self, '_chunk_embeddings', None)
        has_chunk_embeds = bool(len(chunk_embeds)) if chunk_embeds is not None else False
        
        if self.chunks and has_chunk_embeds:
            return self._retrieve_from_chunks(question_text, embedding_model, answer_type, max_pages)
        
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

    def build_context(self, retrieved_pages: list[RetrievedPage], *, max_chars: int = 25000) -> str:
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

    def _retrieve_from_chunks(
        self,
        question_text: str,
        embedding_model: Any,
        answer_type: str,
        max_pages: int | None,
    ) -> list[RetrievedPage]:
        """Retrieve using chunk-level embeddings for better precision."""
        chunk_embeds = getattr(self, '_chunk_embeddings', None)
        has_chunk_embeds = bool(len(chunk_embeds)) if chunk_embeds is not None else False
        
        if not self.chunks or not has_chunk_embeds:
            return self._retrieve_pages_fallback(question_text, embedding_model, answer_type, max_pages)
        
        features = _extract_query_features(question_text)
        query_tokens = _tokenize(features.normalized)
        
        # BM25 on chunks
        chunk_texts = [chunk.retrieval_text for chunk in self.chunks]
        chunk_bm25 = _BM25Index([_tokenize(text) for text in chunk_texts])
        lexical_scores = chunk_bm25.score(query_tokens)
        
        # Dense on chunks
        query_embedding = _embed_query(embedding_model, question_text)
        dense_scores = _dense_scores(self._chunk_embeddings, query_embedding)
        
        dense_top_indices = _top_indices(dense_scores, self._rank_cutoff)
        lexical_top_indices = _top_indices(lexical_scores, self._rank_cutoff)
        dense_ranks = {index: rank for rank, index in enumerate(dense_top_indices, start=1)}
        lexical_ranks = {index: rank for rank, index in enumerate(lexical_top_indices, start=1)}
        
        candidate_indices = set(dense_top_indices[: max(self._rank_cutoff // 2, 10)])
        candidate_indices.update(index for index in lexical_top_indices if lexical_scores[index] > 0)
        if not candidate_indices:
            candidate_indices.update(dense_top_indices[:5])
        
        scored_chunks: list[tuple[int, float, int | None, int | None]] = []
        for index in candidate_indices:
            chunk = self.chunks[index]
            score = 0.0
            dense_rank = dense_ranks.get(index)
            lexical_rank = lexical_ranks.get(index)
            
            # P2 FIX: Use 50/50 fusion weights
            if dense_rank is not None:
                score += 0.50 / (self._rrf_k + dense_rank)
            if lexical_rank is not None and lexical_scores[index] > 0:
                score += 0.50 / (self._rrf_k + lexical_rank)
            elif dense_rank is None:
                score += 0.65 / (self._rrf_k + (lexical_rank or 1))
            
            # P3 FIX: Increased metadata bonuses (2-3x)
            score += _metadata_bonus_chunks(features, chunk)
            
            scored_chunks.append((index, score, dense_rank, lexical_rank))
        
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        
        # Get unique pages from top chunks
        page_map: dict[tuple[str, int], tuple[LegalPage, float, int | None, int | None]] = {}
        for chunk_idx, score, dense_rank, lexical_rank in scored_chunks:
            chunk = self.chunks[chunk_idx]
            key = (chunk.doc_id, chunk.page_number)
            if key not in page_map or score > page_map[key][1]:
                # Find corresponding LegalPage
                page = next((p for p in self.pages if p.doc_id == chunk.doc_id and p.page_number == chunk.page_number), None)
                if page:
                    page_map[key] = (page, score, dense_rank, lexical_rank)
            if len(page_map) >= (max_pages or _default_page_budget(answer_type)) * 2:
                break
        
        retrieved_pages = [
            RetrievedPage(page=page, score=score, dense_rank=dr, lexical_rank=lr)
            for (page, score, dr, lr) in page_map.values()
        ]
        retrieved_pages.sort(key=lambda x: x.score, reverse=True)
        
        return _select_pages(retrieved_pages, features, max_pages or _default_page_budget(answer_type))

    def _retrieve_pages_fallback(
        self,
        question_text: str,
        embedding_model: Any,
        answer_type: str,
        max_pages: int | None,
    ) -> list[RetrievedPage]:
        """Fallback to page-level retrieval when chunks unavailable."""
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
            # P2 FIX: 50/50 fusion
            if dense_rank is not None and self._has_dense_embeddings:
                score += 0.50 / (self._rrf_k + dense_rank)
            if lexical_rank is not None and lexical_scores[index] > 0:
                score += 0.50 / (self._rrf_k + lexical_rank)
            elif not self._has_dense_embeddings and lexical_rank is not None:
                score += 0.65 / (self._rrf_k + lexical_rank)
            # P3 FIX: Increased bonuses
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


def _metadata_bonus_chunks(features: QueryFeatures, chunk: LegalChunk) -> float:
    """P3 FIX: Increased metadata bonuses for chunk-level retrieval (2-3x)."""
    bonus = 0.0
    metadata_parts = [
        chunk.case_type.lower() if chunk.case_type else "",
        chunk.case_number.lower() if chunk.case_number else "",
        chunk.parties_claimant.lower() if chunk.parties_claimant else "",
        chunk.parties_defendant.lower() if chunk.parties_defendant else "",
        chunk.date_of_issue.lower() if chunk.date_of_issue else "",
        chunk.section_type.lower() if chunk.section_type else "",
        chunk.metadata_blob,
    ]
    metadata_blob = " ".join(metadata_parts)
    text_lower = chunk.text.lower()
    
    if features.case_refs and any(case_ref.lower() in metadata_blob or case_ref.lower() in text_lower for case_ref in features.case_refs):
        bonus += 0.080  # 3x from 0.028
    if features.law_refs and any(law_ref.lower() in metadata_blob or law_ref.lower() in text_lower for law_ref in features.law_refs):
        bonus += 0.072  # 3x from 0.024
    if features.law_names and any(law_name in metadata_blob or law_name in text_lower for law_name in features.law_names):
        bonus += 0.060  # 3x from 0.020
    if features.article_refs and any(article_ref in metadata_blob or article_ref in text_lower for article_ref in features.article_refs):
        bonus += 0.054  # 3x from 0.018
    if features.section_refs and any(section_ref in metadata_blob or section_ref in text_lower for section_ref in features.section_refs):
        bonus += 0.030  # 3x from 0.010
    if features.prefers_first_page and chunk.is_first_chunk:
        bonus += 0.060  # 3x from 0.020
    
    # Extra bonus for order sections (critical in legal docs)
    if chunk.section_type == "order" or chunk.section_type == "order_items":
        bonus += 0.050
    if chunk.section_type == "title":
        bonus += 0.040
    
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
