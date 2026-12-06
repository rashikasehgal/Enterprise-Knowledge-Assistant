"""RAG agent — answers natural language questions from the document corpus.

Mirrors `agents.sql_agent.SQLAgent`'s shape and dependency-injection
pattern: takes an NL question, retrieves supporting context, calls
`llm.llm.generate()` for synthesis, and returns a structured result
with citations.

Pipeline:
    question
      -> EmbeddingModel.embed_query()   [BGE query-prefixed embedding]
      -> FAISSVectorStore.search()      [top-k chunks by cosine similarity]
      -> prompt built from retrieved chunks (text + section + page + doc)
      -> llm.generate()                 [LLM synthesis via llm/llm.py]
      -> RAGAgentResult(question, answer, citations, retrieved_chunks)

Citations are built directly from the retrieved chunk metadata (source
document + page range + section title). Each citation keeps the SAME
number its chunk had in the prompt, so an inline marker like "[2]" in
the answer always refers to citation number 2, and each citation records
whether the answer actually cited it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from typing import TYPE_CHECKING, Sequence

from config import RAG_MIN_RERANK_SCORE
from database.vector_store import FAISSVectorStore, SearchResult, VectorStoreError
from ingestion.embeddings import EmbeddingError, EmbeddingModel
from llm.llm import LLMError, generate
from utils.logger import get_logger

if TYPE_CHECKING:  # avoid importing rank_bm25/numpy-heavy module for type hints only
    from retrieval.hybrid_retriever import HybridRetriever, RetrievalOutcome

logger = get_logger(__name__)

_DEFAULT_TOP_K = 5

INSUFFICIENT_EVIDENCE_ANSWER = (
    "Insufficient evidence: I couldn't find relevant information in the annual "
    "reports to answer this question."
)

# Minimum similarity score (cosine, since embeddings are L2-normalized and
# the index uses inner product) below which a retrieved chunk is considered
# too weak to be worth including in the answer at all. This is a coarse
# relevance gate, not the Validator's confidence score — it just stops
# obviously irrelevant chunks (e.g. a question with no real match in the
# corpus) from being fed to the LLM as if they were good evidence.
_MIN_RELEVANCE_SCORE = 0.3

# Matches inline citation markers such as [1], [2, 3] or [1][4].
_CITATION_MARKER_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

# Some models (notably gpt-oss) emit their own citation style, e.g.
# "【1†L1-L9】", despite instructions. Normalized to "[1]" so the mapping
# between answer markers and citations still holds.
_ALT_CITATION_PATTERN = re.compile(r"【\s*(\d+)(?:†[^】]*)?\s*】")

_SYSTEM_INSTRUCTION = """\
You are a financial document assistant. Answer the user's question using \
ONLY the numbered source excerpts provided below. Do not use any outside \
knowledge.

Rules:
- Every claim in your answer must be traceable to one of the numbered \
sources. Refer to sources inline using their number in plain square \
brackets, like [1] or [2][3]. Do not use any other citation format \
(no line ranges, no special brackets).
- Each source is labelled with the fiscal year of the report it comes \
from. Reports also contain prior-year comparison figures, so read table \
column headers carefully and always state which fiscal year each figure \
belongs to. Keep the units the source uses (e.g. "$29,510 million").
- For questions about several years, give the figure for each year (one \
short line or sentence per year), then the overall change if asked.
- If the sources do not contain the information needed, start your reply \
with "Insufficient evidence:" and say briefly what is missing. If only part \
of the question can be answered (e.g. one of several years), answer that \
part and state exactly what is missing. Never fill gaps with outside \
knowledge or guesses.
- Be concise and direct. Do not repeat the question back.
- Do not fabricate figures, dates, or facts not present in the sources.
"""


def normalize_citation_markers(text: str) -> str:
    """Rewrite alternative citation styles (e.g. "【2†L1-L9】") to "[2]"."""
    return _ALT_CITATION_PATTERN.sub(r"[\1]", text)


def cited_source_numbers(text: str) -> set[int]:
    """Source numbers referenced by inline markers like [1], [2, 3] or [1][4]."""
    numbers: set[int] = set()
    for group in _CITATION_MARKER_PATTERN.findall(text):
        numbers.update(int(n) for n in group.split(","))
    return numbers


class RAGAgentError(Exception):
    """Raised when the RAG agent fails to answer a question."""


@dataclass
class Citation:
    """One retrieved source chunk that was shown to the LLM.

    Attributes:
        source_document: Filename/stem of the source PDF.
        section_title: Section the cited chunk belongs to.
        start_page: First page of the chunk's text.
        end_page: Last page of the chunk's text.
        score: Dense (cosine) similarity of this chunk to the question.
        number: The chunk's number in the synthesis prompt, i.e. the
            "n" in inline "[n]" markers in the answer.
        chunk_id: Identifier of the underlying chunk.
        text: The chunk text the LLM saw (the evidence).
        cited: True if the answer contains an inline marker for `number`.
        fiscal_year: Fiscal year of the source report.
        rerank_score: Cross-encoder relevance in [0, 1], if reranking ran.
    """

    source_document: str
    section_title: str
    start_page: int
    end_page: int
    score: float
    number: int = 0
    chunk_id: str = ""
    text: str = ""
    cited: bool = False
    fiscal_year: int | None = None
    rerank_score: float | None = None


@dataclass
class RAGAgentResult:
    """Result of answering one question via the RAG pipeline.

    Attributes:
        question: The original question.
        answer: The LLM-synthesized answer, or a fallback "cannot answer"
            message if no relevant chunks were retrieved.
        citations: One citation per chunk passed to the LLM, numbered as
            in the prompt (so "[n]" in the answer maps to `number == n`),
            with `cited` marking those the answer actually referenced.
        retrieved_chunks: The raw `SearchResult` objects used, for
            downstream use by the Validator (e.g. confidence scoring).
        retrieval: Trace from the hybrid retriever (strategy, fiscal
            years, stage counts), or None for the plain dense path.
    """

    question: str
    answer: str
    citations: list[Citation]
    retrieved_chunks: list[SearchResult]
    retrieval: "RetrievalOutcome | None" = None


class RAGAgent:
    """Answers questions by retrieving document chunks and synthesizing via LLM.

    Args:
        vector_store: Injected `FAISSVectorStore`, mainly for testing.
            Defaults to a real store loaded from the persisted index
            (loaded lazily on first use, not at construction time, so
            constructing an agent doesn't require the index to exist yet).
        embedding_model: Injected `EmbeddingModel`, mainly for testing.
            Defaults to a real instance (unused when `retriever` is given).
        top_k: Default number of chunks to retrieve per question (plain
            dense path; the hybrid retriever uses its own config).
        retriever: Hybrid BM25 + dense + rerank retriever. When given,
            it replaces the plain dense FAISS search (this is how the app
            runs; the plain path remains for tests and comparison).
    """

    def __init__(
        self,
        vector_store: FAISSVectorStore | None = None,
        embedding_model: EmbeddingModel | None = None,
        top_k: int = _DEFAULT_TOP_K,
        retriever: "HybridRetriever | None" = None,
    ) -> None:
        self._vector_store = vector_store
        self._retriever = retriever
        if embedding_model is None and retriever is None:
            embedding_model = EmbeddingModel()
        self._embedding_model = embedding_model
        self.top_k = top_k
        self._store_loaded = vector_store is not None

    def _get_vector_store(self) -> FAISSVectorStore:
        """Lazily load the persisted vector store on first use."""
        if self._vector_store is None:
            self._vector_store = FAISSVectorStore()
        if not self._store_loaded:
            try:
                self._vector_store.load()
            except VectorStoreError as exc:
                raise RAGAgentError(
                    f"No vector store available — has build_vector_store.py "
                    f"been run yet? ({exc})"
                ) from exc
            self._store_loaded = True
        return self._vector_store

    def answer(
        self,
        question: str,
        top_k: int | None = None,
        fiscal_years: Sequence[int] | None = None,
    ) -> RAGAgentResult:
        """Answer a natural language question from the document corpus.

        Args:
            question: The user's question.
            top_k: Override the default number of chunks to retrieve.
            fiscal_years: Fiscal years to focus retrieval on (hybrid
                retriever only). None/empty = detect from the question.

        Returns:
            An `RAGAgentResult` with the synthesized answer and citations.
            If no chunks clear the relevance threshold, `answer` is an
            explicit "Insufficient evidence" message rather than a guess.

        Raises:
            RAGAgentError: On embedding, retrieval, or LLM failure.
        """
        retrieval = None
        try:
            if self._retriever is not None:
                retrieval = self._retriever.retrieve(question, fiscal_years=fiscal_years or None, top_k=top_k)
                results = retrieval.results
                relevant = [
                    r for r in results
                    if r.rerank_score is None or r.rerank_score >= RAG_MIN_RERANK_SCORE
                ]
            else:
                store = self._get_vector_store()
                query_embedding = self._embedding_model.embed_query(question)
                results = store.search(query_embedding, top_k=top_k or self.top_k)
                relevant = [r for r in results if r.score >= _MIN_RELEVANCE_SCORE]
        except EmbeddingError as exc:
            raise RAGAgentError(f"Failed to embed question: {exc}") from exc
        except VectorStoreError as exc:
            raise RAGAgentError(f"Vector store search failed: {exc}") from exc

        if not relevant:
            logger.info("No chunks cleared the relevance threshold for question: %r", question)
            return RAGAgentResult(
                question=question,
                answer=INSUFFICIENT_EVIDENCE_ANSWER,
                citations=[],
                retrieved_chunks=results,
                retrieval=retrieval,
            )

        prompt = self._build_prompt(question, relevant)
        try:
            raw_answer = generate(prompt, system_instruction=_SYSTEM_INSTRUCTION)
        except LLMError as exc:
            raise RAGAgentError(f"LLM synthesis failed: {exc}") from exc

        answer = normalize_citation_markers(raw_answer.strip())
        citations = self._build_citations(relevant, answer)
        return RAGAgentResult(
            question=question,
            answer=answer,
            citations=citations,
            retrieved_chunks=results,
            retrieval=retrieval,
        )

    @staticmethod
    def _build_prompt(question: str, chunks: list[SearchResult]) -> str:
        """Build the synthesis prompt from retrieved chunks, numbered for citation."""
        source_blocks = []
        for i, chunk in enumerate(chunks, start=1):
            year = f"FY{chunk.fiscal_year} annual report, " if chunk.fiscal_year else ""
            source_blocks.append(
                f"[{i}] Source: {year}{chunk.source_document}, "
                f"Section: \"{chunk.section_title}\", "
                f"Pages {chunk.start_page}-{chunk.end_page}\n"
                f"{chunk.text}"
            )
        sources_text = "\n\n".join(source_blocks)
        return f"Sources:\n\n{sources_text}\n\nQuestion: {question}\n\nAnswer:"

    @staticmethod
    def _cited_numbers(answer: str) -> set[int]:
        return cited_source_numbers(answer)

    @classmethod
    def _build_citations(cls, chunks: list[SearchResult], answer: str = "") -> list[Citation]:
        """Build one citation per prompt chunk, numbered exactly as in the prompt.

        Deliberately NOT deduplicated: two chunks from the same section
        are different evidence with different numbers, and merging them
        would break the mapping between "[n]" markers and citations.
        """
        cited = cls._cited_numbers(answer)
        return [
            Citation(
                source_document=chunk.source_document,
                section_title=chunk.section_title,
                start_page=chunk.start_page,
                end_page=chunk.end_page,
                score=chunk.score,
                number=number,
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                cited=number in cited,
                fiscal_year=chunk.fiscal_year,
                rerank_score=chunk.rerank_score,
            )
            for number, chunk in enumerate(chunks, start=1)
        ]


# Hardcoded rather than user-input: this is a repeatable smoke test meant
# to be run unattended (e.g. after any change to chunking/parsing/prompting)
# and diffed against prior output, not an interactive query session. Spans
# different report years and different sections of the corpus so a single
# run gives a reasonable spot-check of retrieval quality across the board.
_SMOKE_TEST_QUESTIONS = [
    "What were Microsoft's total revenue and net income?",
    "What did Microsoft say about their AI strategy and investments?",
    "What are the main risk factors Microsoft identified?",
    "How much did Microsoft spend on research and development?",
    "What did Microsoft say about dividends and share repurchases?",
    "What is Microsoft's Intelligent Cloud segment and how did it perform?",
]


def _run_smoke_test(questions: list[str]) -> None:
    """Run the RAG agent against a fixed set of questions and print results.

    Args:
        questions: Questions to run sequentially through the same agent
            instance (so the model/index are only loaded once).
    """
    agent = RAGAgent()

    for i, question in enumerate(questions, start=1):
        print(f"{'=' * 80}")
        print(f"[{i}/{len(questions)}] Question: {question}")
        print(f"{'=' * 80}")

        try:
            result = agent.answer(question)
        except RAGAgentError as exc:
            print(f"ERROR: {exc}\n")
            continue

        print(f"\nAnswer:\n{result.answer}\n")
        print("Citations:")
        if not result.citations:
            print("  (none)")
        for c in result.citations:
            marker = "*" if c.cited else " "
            print(
                f"  [{c.number}]{marker} {c.source_document} | \"{c.section_title}\" | "
                f"pages {c.start_page}-{c.end_page} | score={c.score:.3f}"
            )
        print()


if __name__ == "__main__":
    # Manual smoke test: python -m agents.rag_agent
    # Requires a persisted vector store (run ingestion.build_vector_store first)
    # and a GROQ_API_KEY configured, per llm/llm.py.
    _run_smoke_test(_SMOKE_TEST_QUESTIONS)
