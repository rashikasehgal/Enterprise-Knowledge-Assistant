"""Hybrid document retrieval: BM25 + dense (BGE/FAISS) -> RRF -> cross-encoder rerank.

Stages (each can be switched off via `RetrievalConfig`, which is how the
evaluation in evaluation/run_retrieval_eval.py ablates them):

1. Candidate restriction (year-aware): fiscal years named in the question
   ("fiscal year 2024", "FY2023", "from 2022 to 2024", "latest") restrict
   candidates to those reports. Questions spanning several years are
   answered with PER-YEAR retrieval, merged round-robin, so every requested
   report contributes evidence instead of one year crowding out the others.
2. Dense retrieval: cosine similarity of BGE embeddings (existing FAISS index).
3. Sparse retrieval: Okapi BM25 over the same chunks (exact figures, names,
   and terms like "Intelligent Cloud" that embeddings blur).
4. Reciprocal Rank Fusion: score = sum over lists of 1 / (k + rank).
5. Cross-encoder reranking of the fused candidates: scores each
   (question, chunk) pair jointly — far more precise than either first-stage
   retriever. Its sigmoid score in [0, 1] is also a useful relevance signal
   for confidence.

No external framework: rank-bm25 for BM25, sentence-transformers'
CrossEncoder for reranking, numpy for the rest.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace
from typing import Protocol, Sequence

import numpy as np

from database.vector_store import FAISSVectorStore, SearchResult
from ingestion.chunking import contextual_text
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_STOPWORDS = frozenset(
    """a an and are as at be by did do does for from had has have how in is it its of on or
    our that the their them they this to was were what when which who will with
    microsoft microsoft's fiscal year years fy""".split()
)
# Tiny domain glossary for BM25 query expansion (dense retrieval handles
# paraphrase on its own). Mirrors how the SQL side uses a business glossary.
_QUERY_EXPANSIONS = {
    "r&d": "research and development",
    "headcount": "employees employed people full-time",
    "workforce": "employees employed people full-time",
    "staff": "employees employed people",
    "profit": "net income",
    "sales": "revenue",
}

_YEAR_RANGE = re.compile(
    r"\b(?:fy\s?|fiscal\s+(?:years?\s+)?)?(20\d{2})\s*(?:-|–|to|through|until|and)\s*(?:fy\s?|fiscal\s+(?:year\s+)?)?(20\d{2})\b",
    re.IGNORECASE,
)
_YEAR = re.compile(r"\b(?:fy\s?)?(20\d{2})\b", re.IGNORECASE)
_SHORT_FY = re.compile(r"\bfy\s?(\d{2})\b", re.IGNORECASE)
_LATEST = re.compile(r"\b(latest|most recent|newest|current|last)\b.{0,30}\b(year|report|filing|10-k)\b", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Lowercase word/number tokens; thousands separators dropped ("29,510" -> "29510")."""
    return [
        token.replace(",", "")
        for token in _TOKEN_PATTERN.findall(text.lower())
        if token not in _STOPWORDS
    ]


def expand_query(query: str) -> str:
    lowered = query.lower()
    extra = [expansion for term, expansion in _QUERY_EXPANSIONS.items() if term in lowered]
    return f"{query} {' '.join(extra)}" if extra else query


def extract_fiscal_years(text: str, available: Sequence[int]) -> list[int]:
    """Fiscal years a question refers to, limited to the years we have reports for.

    Handles "fiscal year 2024", "FY2023", "FY24", ranges ("from 2022 to 2024",
    "2022-2024" -> 2022, 2023, 2024 when the range has no 'and') and
    "latest/most recent ... year/report" -> the newest available year.
    Returns [] when no (available) year is mentioned.
    """
    available_set = set(available)
    years: set[int] = set()
    for match in _YEAR_RANGE.finditer(text):
        start, end = sorted((int(match.group(1)), int(match.group(2))))
        connector = text[match.start(): match.end()].lower()
        if " and " in connector:
            years.update({start, end})
        else:
            years.update(range(start, end + 1))
    years.update(int(y) for y in _YEAR.findall(text))
    years.update(2000 + int(y) for y in _SHORT_FY.findall(text))
    if not years and _LATEST.search(text) and available_set:
        years.add(max(available_set))
    return sorted(years & available_set)


class EmbeddingModelLike(Protocol):
    def embed_query(self, query: str) -> np.ndarray: ...


class CrossEncoderReranker:
    """Thin wrapper around a sentence-transformers CrossEncoder.

    Returns sigmoid relevance scores in [0, 1] (higher = more relevant).
    """

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL) -> None:
        from sentence_transformers import CrossEncoder  # lazy: heavy import

        self.model_name = model_name
        self._model = CrossEncoder(model_name, max_length=512)
        logger.info("Loaded cross-encoder reranker '%s'.", model_name)

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        raw = np.asarray(
            self._model.predict([(query, p) for p in passages], show_progress_bar=False),
            dtype=np.float32,
        )
        # Some CrossEncoder versions already apply a sigmoid; apply it only to raw logits.
        if raw.min() < 0.0 or raw.max() > 1.0:
            raw = 1.0 / (1.0 + np.exp(-raw))
        return raw


@dataclass
class RetrievalConfig:
    """Switches and sizes for each retrieval stage."""

    use_dense: bool = True
    use_bm25: bool = True
    use_reranker: bool = True
    year_aware: bool = True
    candidates_per_retriever: int = 30   # top-N from dense and from BM25 before fusion
    rerank_candidates: int = 30          # fused candidates sent to the cross-encoder
    rrf_k: int = 60                      # standard RRF constant
    top_k: int = 6                       # chunks returned to the answer generator
    min_per_year: int = 2                # multi-year: at least this many chunks per year
    # "replace": order purely by cross-encoder score.
    # "fuse":    RRF of the hybrid (dense+BM25) ranking and the cross-encoder
    #            ranking — the reranker can promote a chunk but not single-
    #            handedly bury one both first-stage retrievers agree on.
    rerank_mode: str = "fuse"


@dataclass
class RetrievalOutcome:
    """Retrieved chunks plus a trace of what each stage did (for the UI/debug view)."""

    results: list[SearchResult]
    fiscal_years: list[int] = field(default_factory=list)
    strategy: str = ""
    stage_counts: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0


class HybridRetriever:
    """Year-aware hybrid retriever over a loaded `FAISSVectorStore`.

    Args:
        vector_store: Loaded FAISS store (its metadata doubles as the BM25 corpus).
        embedding_model: Anything with `embed_query(str) -> (1, dim) array`.
        reranker: Optional cross-encoder; required when config.use_reranker.
        config: Stage switches and sizes.
    """

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        embedding_model: EmbeddingModelLike,
        reranker: CrossEncoderReranker | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        from rank_bm25 import BM25Okapi  # lazy: only needed when constructing

        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.reranker = reranker
        self.config = config if config is not None else RetrievalConfig()
        if self.config.use_reranker and reranker is None:
            raise ValueError("config.use_reranker is True but no reranker was given.")

        metadata = vector_store.metadata()
        self._results = [vector_store.result_for(i) for i in range(len(metadata))]
        self._contextual = [
            contextual_text(r.text, r.section_title, r.source_document, r.fiscal_year)
            for r in self._results
        ]
        self._years = np.array([r.fiscal_year or 0 for r in self._results])
        self.available_years = sorted({int(y) for y in self._years if y})
        self._bm25 = BM25Okapi([tokenize(t) for t in self._contextual])
        logger.info(
            "HybridRetriever ready: %d chunks, years=%s, config=%s",
            len(self._results),
            self.available_years,
            self.config,
        )

    # ------------------------------------------------------------------
    def retrieve(
        self,
        query: str,
        fiscal_years: Sequence[int] | None = None,
        top_k: int | None = None,
    ) -> RetrievalOutcome:
        """Retrieve the best chunks for `query`.

        Args:
            query: The (sub-)question.
            fiscal_years: Years to restrict to. None = detect from the query
                text (when year_aware); [] = no restriction.
            top_k: Override config.top_k.
        """
        started = time.perf_counter()
        k = top_k or self.config.top_k
        if not self.config.year_aware:
            years: list[int] = []
        elif fiscal_years is None:
            years = extract_fiscal_years(query, self.available_years)
        else:
            years = sorted(set(fiscal_years) & set(self.available_years))

        dense_all = self._dense_scores(query)
        bm25_all = self._bm25_scores(query)

        if len(years) <= 1:
            mask = self._years == years[0] if years else np.ones(len(self._results), bool)
            ranked, counts = self._retrieve_within(query, mask, k, dense_all, bm25_all)
            strategy = f"single report (FY{years[0]})" if years else "all reports"
        else:
            per_year = max(self.config.min_per_year, -(-k // len(years)))  # ceil
            lists: list[list[SearchResult]] = []
            counts = {}
            for year in years:
                year_ranked, year_counts = self._retrieve_within(
                    query, self._years == year, per_year, dense_all, bm25_all
                )
                lists.append(year_ranked)
                for name, value in year_counts.items():
                    counts[name] = counts.get(name, 0) + value
            # Round-robin merge so each year's best chunk comes first.
            ranked = [r for group in zip(*_pad(lists)) for r in group if r is not None]
            strategy = "per-report: " + ", ".join(f"FY{y}" for y in years)

        outcome = RetrievalOutcome(
            results=ranked,
            fiscal_years=years,
            strategy=strategy,
            stage_counts=counts,
            seconds=time.perf_counter() - started,
        )
        logger.info(
            "Retrieved %d chunk(s) for %r (%s) in %.2fs.", len(ranked), query, strategy, outcome.seconds
        )
        return outcome

    # ------------------------------------------------------------------
    def _dense_scores(self, query: str) -> np.ndarray | None:
        if not self.config.use_dense:
            return None
        return self.vector_store.dense_scores(self.embedding_model.embed_query(query))

    def _bm25_scores(self, query: str) -> np.ndarray | None:
        if not self.config.use_bm25:
            return None
        return np.asarray(self._bm25.get_scores(tokenize(expand_query(query))), dtype=np.float32)

    def _retrieve_within(
        self,
        query: str,
        mask: np.ndarray,
        k: int,
        dense_all: np.ndarray | None,
        bm25_all: np.ndarray | None,
    ) -> tuple[list[SearchResult], dict[str, int]]:
        """Run dense/BM25 -> RRF -> rerank over the chunks selected by `mask`."""
        allowed = np.flatnonzero(mask)
        n = self.config.candidates_per_retriever
        ranked_lists: list[np.ndarray] = []
        counts: dict[str, int] = {}
        if dense_all is not None:
            order = allowed[np.argsort(-dense_all[allowed], kind="stable")][:n]
            ranked_lists.append(order)
            counts["dense"] = len(order)
        if bm25_all is not None:
            positive = allowed[bm25_all[allowed] > 0]
            order = positive[np.argsort(-bm25_all[positive], kind="stable")][:n]
            ranked_lists.append(order)
            counts["bm25"] = len(order)

        fused: dict[int, float] = {}
        for ranked in ranked_lists:
            for rank, position in enumerate(ranked, start=1):
                fused[int(position)] = fused.get(int(position), 0.0) + 1.0 / (self.config.rrf_k + rank)
        candidates = sorted(fused, key=lambda p: -fused[p])
        counts["fused"] = len(candidates)

        rerank_scores: dict[int, float] = {}
        if self.config.use_reranker and self.reranker is not None and candidates:
            candidates = candidates[: self.config.rerank_candidates]
            scores = self.reranker.score(query, [self._contextual[p] for p in candidates])
            rerank_scores = {p: float(s) for p, s in zip(candidates, scores)}
            by_rerank = sorted(candidates, key=lambda p: -rerank_scores[p])
            if self.config.rerank_mode == "fuse":
                final: dict[int, float] = {}
                for ranked in (candidates, by_rerank):
                    for rank, position in enumerate(ranked, start=1):
                        final[position] = final.get(position, 0.0) + 1.0 / (self.config.rrf_k + rank)
                candidates = sorted(candidates, key=lambda p: -final[p])
            else:
                candidates = by_rerank
            counts["reranked"] = len(candidates)

        results = [
            replace(
                self._results[p],
                score=float(dense_all[p]) if dense_all is not None else 0.0,
                bm25_score=float(bm25_all[p]) if bm25_all is not None else None,
                rrf_score=fused[p],
                rerank_score=rerank_scores.get(p),
            )
            for p in candidates[:k]
        ]
        return results, counts


def _pad(lists: list[list[SearchResult]]) -> list[list[SearchResult | None]]:
    longest = max((len(x) for x in lists), default=0)
    return [x + [None] * (longest - len(x)) for x in lists]
