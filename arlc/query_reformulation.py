"""
Query reformulation and multi-step retrieval for legal RAG.

This module handles:
- Query classification (single vs multi-step)
- Query reformulation for multi-case questions
- Multi-step retrieval pipeline
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any


class QueryType(Enum):
    """Types of queries requiring different retrieval strategies."""
    SINGLE_DOC = "single_doc"           # "Who is defendant in case X?"
    MULTI_CASE_COMPARE = "multi_compare" # "Do cases X and Y share parties?"
    CROSS_CASE_ANALYSIS = "cross_case"   # "Was there any judge in both X and Y?"
    DATE_COMPARE = "date_compare"       # "Which case has earlier date: X or Y?"
    CLAIM_COMPARE = "claim_compare"     # "Which case has higher claim: X or Y?"
    LAW_LOOKUP = "law_lookup"          # "Under Article X of Law Y..."
    SECTION_LOOKUP = "section_lookup"  # "From the conclusion section of case X..."
    GENERAL = "general"                  # Fallback


@dataclass
class QueryFeatures:
    """Features extracted from query for classification."""
    original: str
    case_refs: list[str]
    law_refs: list[str]
    article_refs: list[str]
    has_comparison: bool
    has_cross_case: bool
    has_date_keywords: bool
    has_claim_keywords: bool
    section_keywords: list[str]


_CASE_REF_RE = re.compile(r"\b[A-Z]{2,5}\s*\d{1,4}/\d{4}\b")
_LAW_REF_RE = re.compile(r"\bDIFC\s+LAW\s+NO\.?\s*\d+\s*OF\s+\d{4}\b", re.IGNORECASE)
_LAW_NAME_RE = re.compile(r"\b[A-Z][A-Za-z&' -]+ Law\b")
_ARTICLE_REF_RE = re.compile(r"\bARTICLE\s+\d+[A-Z]?(?:\(\d+\))?\b", re.IGNORECASE)

_COMPARISON_KEYWORDS = [
    "both", "between", "either", "or", "either...or", "compare",
    "earlier", "later", "higher", "lower", "greater", "smaller",
    "same", "common", "shared", "both", "different",
    "any", "was there", "were there", "do they", "does it",
]

_DATE_KEYWORDS = ["date of issue", "issued", "dated", "when", "earlier", "later"]
_CLAIM_KEYWORDS = ["claim", "value", "amount", "aed", "dirhams", "higher", "lower", "greater"]
_SECTION_KEYWORDS = {
    "title page", "title", "cover page", "first page",
    "last page", "conclusion", "introduction", "background",
    "analysis", "discussion", "reasons", "schedule of reasons",
    "it is hereby ordered", "ordered that", "judgment",
}

_CLASSIFICATION_PROMPT = """You are a legal query classifier. Classify the question into ONE of these types:

- SINGLE_DOC: Question about one specific case or law (e.g., "Who is defendant in case X?", "What does Article 5 say?")
- DATE_COMPARE: Compare dates between cases (e.g., "Which case has earlier date: A or B?", "When was X issued?")
- CLAIM_COMPARE: Compare monetary values between cases (e.g., "Which case has higher claim: A or B?", "What is the claim value?")
- CROSS_CASE: Find common elements across multiple cases (e.g., "Do cases A and B share parties?", "Was there a judge in both?")
- LAW_LOOKUP: Question about a law or article (e.g., "Under Article 8 of the Operating Law...", "What does the Law say about...")
- SECTION_LOOKUP: Look up specific section of a document (e.g., "From the conclusion section...", "According to the last page...")

Question: {question}

Return ONLY the type (e.g., SINGLE_DOC, DATE_COMPARE, etc.). No explanation."""


class QueryClassifier:
    """Classifies queries using LLM to determine retrieval strategy."""

    def __init__(self, llm: Any | None = None) -> None:
        self.llm = llm

    def classify(self, question: str) -> QueryType:
        """Classify a question into a QueryType using keyword fallback (faster)."""
        # Skip LLM for faster processing - use keyword-based classification
        return self._keyword_fallback(question)

    def _keyword_fallback(self, question: str) -> QueryType:
        """Fallback to keyword-based classification."""
        features = self._extract_features(question)
        
        # Section-specific lookup
        if features.section_keywords:
            return QueryType.SECTION_LOOKUP
        
        # Multi-case comparisons
        if len(features.case_refs) >= 2:
            if features.has_comparison or features.has_cross_case:
                if features.has_date_keywords:
                    return QueryType.DATE_COMPARE
                if features.has_claim_keywords:
                    return QueryType.CLAIM_COMPARE
                return QueryType.CROSS_CASE_ANALYSIS
            return QueryType.MULTI_CASE_COMPARE
        
        # Single case with comparison intent
        if features.has_comparison and features.has_date_keywords:
            return QueryType.DATE_COMPARE
        if features.has_comparison and features.has_claim_keywords:
            return QueryType.CLAIM_COMPARE
        
        # Law lookup
        if features.law_refs or features.article_refs:
            return QueryType.LAW_LOOKUP
        
        # Single document question
        if features.case_refs:
            return QueryType.SINGLE_DOC
        
        return QueryType.GENERAL

    def _extract_features(self, question: str) -> QueryFeatures:
        """Extract features from question text."""
        question_lower = question.lower()
        
        case_refs = list(set(_CASE_REF_RE.findall(question.upper())))
        
        law_refs = list(set(match.group(0) for match in _LAW_REF_RE.finditer(question)))
        
        article_refs = list(set(match.group(0).lower() for match in _ARTICLE_REF_RE.finditer(question)))
        
        has_comparison = any(kw in question_lower for kw in _COMPARISON_KEYWORDS)
        
        has_cross_case = any(kw in question_lower for kw in ["common", "same", "shared", "both", "any", "was there", "were there"])
        
        has_date_keywords = any(kw in question_lower for kw in _DATE_KEYWORDS)
        
        has_claim_keywords = any(kw in question_lower for kw in _CLAIM_KEYWORDS)
        
        section_keywords = [kw for kw in _SECTION_KEYWORDS if kw in question_lower]
        
        return QueryFeatures(
            original=question,
            case_refs=case_refs,
            law_refs=law_refs,
            article_refs=article_refs,
            has_comparison=has_comparison,
            has_cross_case=has_cross_case,
            has_date_keywords=has_date_keywords,
            has_claim_keywords=has_claim_keywords,
            section_keywords=section_keywords,
        )


class QueryReformer:
    """Reformulates queries for multi-step retrieval."""

    def __init__(self) -> None:
        self.classifier = QueryClassifier()

    def reformulate(self, question: str) -> list[str]:
        """Reformulate a question into sub-questions for multi-step retrieval."""
        query_type = self.classifier.classify(question)
        
        if query_type in {QueryType.SINGLE_DOC, QueryType.LAW_LOOKUP, QueryType.GENERAL}:
            return [question]
        
        if query_type == QueryType.MULTI_CASE_COMPARE:
            return self._reformulate_multi_case(question)
        
        if query_type == QueryType.CROSS_CASE_ANALYSIS:
            return self._reformulate_cross_case(question)
        
        if query_type == QueryType.DATE_COMPARE:
            return self._reformulate_date_compare(question)
        
        if query_type == QueryType.CLAIM_COMPARE:
            return self._reformulate_claim_compare(question)
        
        if query_type == QueryType.SECTION_LOOKUP:
            return self._reformulate_section(question)
        
        return [question]

    def _reformulate_multi_case(self, question: str) -> list[str]:
        """Reformulate multi-case question into separate retrievals."""
        features = self.classifier._extract_features(question)
        case_refs = features.case_refs
        
        if len(case_refs) < 2:
            return [question]
        
        sub_queries = []
        
        # Extract what we're looking for (parties, judges, dates, etc.)
        intent = self._extract_intent(question)
        
        for case_ref in case_refs:
            sub_q = f"What {intent} in case {case_ref}?"
            sub_queries.append(sub_q)
        
        return sub_queries

    def _reformulate_cross_case(self, question: str) -> list[str]:
        """Reformulate cross-case analysis question."""
        features = self.classifier._extract_features(question)
        case_refs = features.case_refs
        
        if len(case_refs) < 2:
            return [question]
        
        # Determine what to look for
        question_lower = question.lower()
        
        if any(kw in question_lower for kw in ["party", "parties", "claimant", "defendant", "appellant", "respondent", "main party"]):
            intent = "are the main parties listed as"
        elif "judge" in question_lower:
            intent = "is the judge or presiding officer in"
        elif "date" in question_lower or "issued" in question_lower:
            intent = "is the date of issue for"
        else:
            intent = "are the key details in"
        
        sub_queries = []
        for case_ref in case_refs:
            sub_queries.append(f"What {intent} case {case_ref}?")
        
        return sub_queries

    def _reformulate_date_compare(self, question: str) -> list[str]:
        """Reformulate date comparison question."""
        features = self.classifier._extract_features(question)
        case_refs = features.case_refs
        
        sub_queries = []
        for case_ref in case_refs:
            sub_queries.append(f"What is the Date of Issue for case {case_ref}?")
        
        return sub_queries

    def _reformulate_claim_compare(self, question: str) -> list[str]:
        """Reformulate claim/value comparison question."""
        features = self.classifier._extract_features(question)
        case_refs = features.case_refs
        
        sub_queries = []
        for case_ref in case_refs:
            sub_queries.append(f"What is the claim value or amount in case {case_ref}?")
        
        return sub_queries

    def _reformulate_section(self, question: str) -> list[str]:
        """Reformulate section-specific lookup question."""
        features = self.classifier._extract_features(question)
        
        # Extract section name
        section = "the relevant section"
        for kw in features.section_keywords:
            if kw in question.lower():
                if kw in ["title page", "cover page", "first page"]:
                    section = "the title or cover page"
                elif kw == "last page":
                    section = "the last page"
                elif kw in ["conclusion", "conclusion section"]:
                    section = "the conclusion section"
                elif kw in ["introduction", "background"]:
                    section = "the introduction or background section"
                elif kw in ["it is hereby ordered", "ordered that"]:
                    section = "the 'IT IS HEREBY ORDERED THAT' section"
                break
        
        if features.case_refs:
            sub_queries = []
            for case_ref in features.case_refs:
                sub_queries.append(f"What does {section} of case {case_ref} say?")
            return sub_queries
        
        return [question]

    def _extract_intent(self, question: str) -> str:
        """Extract what the question is asking for."""
        question_lower = question.lower()
        
        if "party" in question_lower or "parties" in question_lower:
            return "are the main parties (claimant, defendant, appellant, respondent) listed as"
        if "judge" in question_lower or "presided" in question_lower:
            return "is the judge or presiding officer in"
        if "date" in question_lower or "issued" in question_lower:
            return "is the date of issue of"
        if "result" in question_lower or "outcome" in question_lower or "ruling" in question_lower:
            return "is the result or outcome of"
        if "claim" in question_lower or "amount" in question_lower or "value" in question_lower:
            return "is the claim value or amount in"
        
        return "are the key details in"


class MultiStepRetriever:
    """Handles multi-step retrieval with query reformulation."""

    def __init__(
        self,
        base_retriever: Any,
        llm: Any | None = None,
    ) -> None:
        self.retriever = base_retriever
        self.llm = llm
        self.classifier = QueryClassifier(llm=llm)
        self.reformer = QueryReformer()

    def retrieve(self, question: str, *, embedding_model: Any, answer_type: str = "free_text") -> tuple[str, list[Any]]:
        """
        Retrieve with query reformulation.
        
        Returns:
            Tuple of (combined_context, retrieved_pages)
        """
        query_type = self.classifier.classify(question)
        
        # Single-doc queries go directly
        if query_type in {QueryType.SINGLE_DOC, QueryType.LAW_LOOKUP, QueryType.GENERAL}:
            pages = self.retriever.retrieve(
                question,
                embedding_model=embedding_model,
                answer_type=answer_type,
            )
            context = self.retriever.build_context(pages)
            return context, pages
        
        # Multi-step retrieval
        sub_queries = self.reformer.reformulate(question)
        
        print(f"    [Query Reformulation] Type: {query_type.value}")
        print(f"    [Query Reformulation] Sub-queries: {sub_queries}")
        
        if len(sub_queries) == 1:
            # Couldn't reformulate, use direct
            pages = self.retriever.retrieve(
                question,
                embedding_model=embedding_model,
                answer_type=answer_type,
            )
            context = self.retriever.build_context(pages)
            return context, pages
        
        # Execute sub-queries and combine contexts
        all_contexts = []
        all_pages = []
        
        for sub_q in sub_queries:
            pages = self.retriever.retrieve(
                sub_q,
                embedding_model=embedding_model,
                answer_type=answer_type,
            )
            context = self.retriever.build_context(pages)
            all_contexts.append(f"--- Query: {sub_q} ---\n{context}")
            all_pages.extend(pages)
        
        # Add comparison instructions based on query type
        comparison_instruction = ""
        if query_type == QueryType.DATE_COMPARE:
            comparison_instruction = "\n\nIMPORTANT: Compare the dates from each query above and state which case/document has the EARLIER date. Return ONLY the case name (e.g., 'SCT 295/2025')."
        elif query_type == QueryType.CLAIM_COMPARE:
            comparison_instruction = "\n\nIMPORTANT: Compare the claim values from each query above and state which case/document has the HIGHER value. Return ONLY the case name (e.g., 'SCT 295/2025')."
        elif query_type == QueryType.CROSS_CASE_ANALYSIS:
            comparison_instruction = "\n\nIMPORTANT: Analyze all the information above and determine if there are any common entities (parties, judges, etc.) across the cases. Answer based on the comparison."
        
        combined_context = "\n\n".join(all_contexts) + comparison_instruction
        
        return combined_context, all_pages
