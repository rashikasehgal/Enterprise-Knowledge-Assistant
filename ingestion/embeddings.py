"""
ingestion/embeddings.py

Generates vector embeddings for document chunks using BAAI/bge-base-en-v1.5
via sentence-transformers.

This module only handles embedding generation. Building and querying the
FAISS index lives in `database/vector_store.py` and
`ingestion/build_vector_store.py`.

BGE models expect a query-side instruction prefix for asymmetric search
("represent this sentence for searching relevant passages: ") but NOT for
the passages/documents being indexed. This module exposes both encode
paths so callers use the correct one for indexing vs. querying.
"""

from __future__ import annotations

import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)

_MODEL_NAME = "BAAI/bge-base-en-v1.5"

# BGE's recommended instruction prefix for query-side encoding only.
# Passages/documents are encoded WITHOUT this prefix.
_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class EmbeddingError(Exception):
    """Raised when embedding generation fails."""


class EmbeddingModel:
    """
    Thin wrapper around a sentence-transformers BGE model, providing
    separate methods for embedding passages (indexing) and queries
    (search), since BGE treats them asymmetrically.
    """

    def __init__(self, model_name: str = _MODEL_NAME) -> None:
        """
        Args:
            model_name: HuggingFace model identifier. Defaults to
                BAAI/bge-base-en-v1.5.

        Raises:
            EmbeddingError: If the model fails to load (e.g. no internet
                access on first run, since weights must be downloaded).
        """
        try:
            # Imported lazily so importing this module doesn't force a
            # slow sentence-transformers/torch import unless a model is
            # actually instantiated.
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(model_name)
            self.model_name = model_name
            get_dim = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
            self.embedding_dim = get_dim()
            logger.info(
                "Loaded embedding model '%s' (dim=%d)", model_name, self.embedding_dim
            )
        except Exception as exc:
            raise EmbeddingError(f"Failed to load embedding model '{model_name}': {exc}") from exc

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """
        Embed a batch of document passages/chunks for indexing.

        Args:
            texts: List of chunk text strings.

        Returns:
            A (len(texts), embedding_dim) float32 numpy array, L2-normalized
            (so inner product search is equivalent to cosine similarity).

        Raises:
            EmbeddingError: If encoding fails.
        """
        if not texts:
            raise ValueError("texts must be a non-empty list.")
        return self._encode(texts)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single search query, applying BGE's recommended query
        instruction prefix.

        Args:
            query: The natural language search query.

        Returns:
            A (1, embedding_dim) float32 numpy array, L2-normalized.

        Raises:
            EmbeddingError: If encoding fails.
        """
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string.")
        return self._encode([_QUERY_INSTRUCTION + query])

    def _encode(self, texts: list[str]) -> np.ndarray:
        try:
            embeddings = self._model.encode(
                texts,
                normalize_embeddings=True,  # so FAISS inner product == cosine similarity
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return embeddings.astype(np.float32)
        except Exception as exc:
            raise EmbeddingError(f"Failed to generate embeddings: {exc}") from exc


if __name__ == "__main__":
    # Manual smoke test: python -m ingestion.embeddings
    model = EmbeddingModel()
    passage_vecs = model.embed_passages(
        ["Microsoft's cloud revenue grew significantly in fiscal year 2023."]
    )
    query_vec = model.embed_query("How did Microsoft's cloud revenue perform?")
    print(f"Passage embedding shape: {passage_vecs.shape}")
    print(f"Query embedding shape: {query_vec.shape}")
    similarity = float(np.dot(passage_vecs[0], query_vec[0]))
    print(f"Cosine similarity (should be reasonably high): {similarity:.4f}")
