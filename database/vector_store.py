"""FAISS-backed vector store for the document retrieval pipeline.

Wraps a `faiss.IndexFlatIP` index (inner product) over L2-normalized
embeddings produced by `ingestion.embeddings.EmbeddingModel`, so that
inner-product search is equivalent to cosine similarity. Handles
building an index from `DocumentChunk` + embedding pairs, persisting
the index and chunk metadata to disk, loading a persisted index back,
and running top-k similarity search that returns fully hydrated
`SearchResult` objects (not just raw vectors/ids) so callers have
everything needed for citations without a second lookup.

FAISS itself only stores vectors and integer ids — it has no concept
of chunk metadata (text, section title, source document, page range).
This module keeps a parallel metadata list, indexed by FAISS's
internal row position, and persists it alongside the index as JSON.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from config import VECTOR_STORE_DIR
from ingestion.chunking import DocumentChunk, fiscal_year_from_filename
from utils.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_INDEX_FILENAME = "faiss_index.bin"
_DEFAULT_METADATA_FILENAME = "chunk_metadata.json"


class VectorStoreError(Exception):
    """Raised for any vector store failure (build, persist, load, search)."""


@dataclass
class SearchResult:
    """A single top-k search hit, hydrated with chunk metadata for citations.

    Attributes:
        chunk_id: Identifier of the matched chunk (format
            "{doc_stem}::{4-digit-index}", per ingestion.chunking).
        text: The chunk's text content.
        section_title: Detected section heading the chunk belongs to.
        source_document: Filename/stem of the source PDF.
        start_page: First page number covered by the chunk's section.
        end_page: Last page number covered by the chunk's section.
        score: Cosine similarity score (inner product on normalized
            vectors), higher is more similar. Range is roughly [-1, 1].
            Results produced by the hybrid retriever set this to the
            dense cosine of the chunk (0.0 if it was only found by BM25).
        fiscal_year: Fiscal year of the source report.
        bm25_score: BM25 keyword score (hybrid retrieval only).
        rrf_score: Reciprocal Rank Fusion score (hybrid retrieval only).
        rerank_score: Cross-encoder relevance probability in [0, 1]
            (hybrid retrieval with reranking only).
    """

    chunk_id: str
    text: str
    section_title: str
    source_document: str
    start_page: int
    end_page: int
    score: float
    fiscal_year: int | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class FAISSVectorStore:
    """Thin wrapper around a `faiss.IndexFlatIP` index plus chunk metadata.

    Args:
        dimension: Embedding vector dimension. Required when building a
            new index; not required when loading a persisted index (the
            dimension is inferred from the loaded index).
        index_path: Path to the FAISS index file on disk. Defaults to
            `VECTOR_STORE_DIR / "faiss_index.bin"`.
        metadata_path: Path to the JSON metadata sidecar file. Defaults
            to `VECTOR_STORE_DIR / "chunk_metadata.json"`.

    Raises:
        VectorStoreError: On any build/persist/load/search failure.
    """

    def __init__(
        self,
        dimension: int | None = None,
        index_path: Path | None = None,
        metadata_path: Path | None = None,
    ) -> None:
        self.dimension = dimension
        self.index_path = index_path or (VECTOR_STORE_DIR / _DEFAULT_INDEX_FILENAME)
        self.metadata_path = metadata_path or (
            VECTOR_STORE_DIR / _DEFAULT_METADATA_FILENAME
        )
        self._index: faiss.Index | None = None
        self._metadata: list[dict[str, Any]] = []

    def build_index(self, chunks: list[DocumentChunk], embeddings: np.ndarray) -> None:
        """Build a new FAISS index from chunks and their embeddings.

        Args:
            chunks: Document chunks, in the same order as `embeddings`.
            embeddings: L2-normalized embedding matrix of shape
                (len(chunks), dimension), as produced by
                `EmbeddingModel.embed_passages()`.

        Raises:
            VectorStoreError: If chunks/embeddings are empty, misaligned,
                or the embedding dimension doesn't match `self.dimension`
                (when one was provided at construction time).
        """
        if len(chunks) == 0 or embeddings.shape[0] == 0:
            raise VectorStoreError("Cannot build an index from zero chunks/embeddings.")
        if len(chunks) != embeddings.shape[0]:
            raise VectorStoreError(
                f"chunks/embeddings length mismatch: {len(chunks)} chunks vs "
                f"{embeddings.shape[0]} embedding rows."
            )

        embed_dim = embeddings.shape[1]
        if self.dimension is not None and embed_dim != self.dimension:
            raise VectorStoreError(
                f"Embedding dimension {embed_dim} does not match configured "
                f"dimension {self.dimension}."
            )
        self.dimension = embed_dim

        try:
            index = faiss.IndexFlatIP(self.dimension)
            index.add(np.ascontiguousarray(embeddings.astype(np.float32)))
        except Exception as exc:  # noqa: BLE001 - wrap any faiss/numpy failure
            raise VectorStoreError(f"Failed to build FAISS index: {exc}") from exc

        self._index = index
        self._metadata = [asdict(chunk) for chunk in chunks]
        logger.info(
            "Built FAISS index: %d vectors, dimension %d.", len(chunks), self.dimension
        )

    def save(self) -> None:
        """Persist the current index and chunk metadata to disk.

        Raises:
            VectorStoreError: If no index has been built/loaded yet, or
                writing to disk fails.
        """
        if self._index is None:
            raise VectorStoreError("No index to save — call build_index() or load() first.")

        try:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self._index, str(self.index_path))
            self.metadata_path.write_text(
                json.dumps(self._metadata, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Failed to persist vector store: {exc}") from exc

        logger.info(
            "Persisted vector store: index=%s metadata=%s", self.index_path, self.metadata_path
        )

    def load(self) -> None:
        """Load a previously persisted index and chunk metadata from disk.

        Raises:
            VectorStoreError: If either file is missing or fails to parse.
        """
        if not self.index_path.exists():
            raise VectorStoreError(f"Index file not found: {self.index_path}")
        if not self.metadata_path.exists():
            raise VectorStoreError(f"Metadata file not found: {self.metadata_path}")

        try:
            self._index = faiss.read_index(str(self.index_path))
            self._metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Failed to load vector store: {exc}") from exc

        self.dimension = self._index.d
        if self._index.ntotal != len(self._metadata):
            raise VectorStoreError(
                f"Loaded index/metadata size mismatch: {self._index.ntotal} vectors "
                f"vs {len(self._metadata)} metadata entries."
            )
        logger.info(
            "Loaded vector store: %d vectors, dimension %d.", self._index.ntotal, self.dimension
        )

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        """Run top-k cosine similarity search against the index.

        Args:
            query_embedding: L2-normalized query vector of shape
                (dimension,) or (1, dimension), as produced by
                `EmbeddingModel.embed_query()`.
            top_k: Number of results to return.

        Returns:
            Up to `top_k` `SearchResult` objects ordered by descending
            similarity score.

        Raises:
            VectorStoreError: If no index is loaded/built, or the search
                call fails.
        """
        if self._index is None:
            raise VectorStoreError("No index available — call build_index() or load() first.")
        if top_k < 1:
            raise VectorStoreError("top_k must be >= 1.")

        query = np.ascontiguousarray(query_embedding.astype(np.float32)).reshape(1, -1)
        if query.shape[1] != self.dimension:
            raise VectorStoreError(
                f"Query embedding dimension {query.shape[1]} does not match "
                f"index dimension {self.dimension}."
            )

        try:
            effective_k = min(top_k, self._index.ntotal)
            scores, indices = self._index.search(query, effective_k)
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"FAISS search failed: {exc}") from exc

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue  # FAISS pads with -1 when fewer than top_k matches exist
            results.append(self.result_for(int(idx), float(score)))
        return results

    def result_for(self, position: int, score: float = 0.0) -> SearchResult:
        """Hydrate the chunk at FAISS row `position` into a SearchResult."""
        meta = self._metadata[position]
        return SearchResult(
            chunk_id=meta["chunk_id"],
            text=meta["text"],
            section_title=meta["section_title"],
            source_document=meta["source_document"],
            start_page=meta["start_page"],
            end_page=meta["end_page"],
            score=score,
            fiscal_year=meta.get("fiscal_year") or fiscal_year_from_filename(meta["source_document"]),
        )

    def metadata(self) -> list[dict[str, Any]]:
        """Chunk metadata in FAISS row order (read-only use, e.g. building a BM25 index)."""
        return self._metadata

    def dense_scores(self, query_embedding: np.ndarray) -> np.ndarray:
        """Cosine similarity of the query to EVERY indexed chunk, in row order.

        The corpus is small (hundreds of chunks), so exhaustive scoring is
        cheap and lets callers filter (e.g. by fiscal year) before ranking.
        """
        if self._index is None:
            raise VectorStoreError("No index available — call build_index() or load() first.")
        query = np.ascontiguousarray(query_embedding.astype(np.float32)).reshape(1, -1)
        scores, indices = self._index.search(query, self._index.ntotal)
        ordered = np.zeros(self._index.ntotal, dtype=np.float32)
        ordered[indices[0]] = scores[0]
        return ordered

    def document_chunk_counts(self) -> dict[str, int]:
        """Number of indexed chunks per source document (empty if nothing loaded)."""
        counts: dict[str, int] = {}
        for meta in self._metadata:
            counts[meta["source_document"]] = counts.get(meta["source_document"], 0) + 1
        return dict(sorted(counts.items()))

    def __len__(self) -> int:
        """Number of vectors currently in the index (0 if none built/loaded)."""
        return 0 if self._index is None else self._index.ntotal


if __name__ == "__main__":
    # Manual smoke test using dummy chunks/vectors (no real embeddings needed) —
    # verifies build -> save -> load -> search round-trips correctly.
    # Writes to a throwaway temp directory so it can never overwrite the
    # real index in data/vector_store/.
    import tempfile

    from ingestion.chunking import DocumentChunk

    _tmp_dir = Path(tempfile.mkdtemp(prefix="eka_vector_store_smoke_"))

    dummy_chunks = [
        DocumentChunk(
            chunk_id=f"dummy_doc::{i:04d}",
            text=f"This is dummy chunk number {i} about Microsoft's revenue.",
            section_title="Financial Highlights" if i < 2 else "Risk Factors",
            source_document="dummy_doc.pdf",
            start_page=1 if i < 2 else 5,
            end_page=2 if i < 2 else 7,
        )
        for i in range(4)
    ]

    rng = np.random.default_rng(seed=42)
    dummy_vectors = rng.normal(size=(4, 768)).astype(np.float32)
    dummy_vectors /= np.linalg.norm(dummy_vectors, axis=1, keepdims=True)  # simulate L2 norm

    store = FAISSVectorStore(
        dimension=768,
        index_path=_tmp_dir / _DEFAULT_INDEX_FILENAME,
        metadata_path=_tmp_dir / _DEFAULT_METADATA_FILENAME,
    )
    store.build_index(dummy_chunks, dummy_vectors)
    store.save()

    reloaded = FAISSVectorStore(index_path=store.index_path, metadata_path=store.metadata_path)
    reloaded.load()

    query_vec = dummy_vectors[0]  # search using the first chunk's own vector
    hits = reloaded.search(query_vec, top_k=3)

    print(f"Index size: {len(reloaded)} (temp files in {_tmp_dir})")
    for hit in hits:
        print(f"  {hit.chunk_id} | score={hit.score:.4f} | section={hit.section_title}")
