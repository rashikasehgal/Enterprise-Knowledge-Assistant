"""Ingestion pipeline: rebuilding the FAISS index honours injected paths."""

from __future__ import annotations

import shutil

import numpy as np

from agents.planner import Planner
from config import DOCUMENTS_DIR
from database.vector_store import FAISSVectorStore
from ingestion.build_vector_store import build_vector_store
from memory.conversation_memory import ConversationMemory


class RandomPassageEmbedder:
    def embed_passages(self, texts: list[str]) -> np.ndarray:
        vectors = np.random.default_rng(0).normal(size=(len(texts), 8)).astype(np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_build_writes_to_injected_empty_store(tmp_path):
    """Regression: an empty FAISSVectorStore has len() == 0 and is falsy, which
    used to make `vector_store or FAISSVectorStore()` silently write to the
    default data/vector_store/ instead of the injected paths."""
    docs = tmp_path / "docs"
    docs.mkdir()
    shutil.copy(DOCUMENTS_DIR / "NASDAQ_MSFT_2024.pdf", docs)
    store = FAISSVectorStore(
        index_path=tmp_path / "out" / "index.bin", metadata_path=tmp_path / "out" / "meta.json"
    )

    summary = build_vector_store(
        documents_dir=docs, embedding_model=RandomPassageEmbedder(), vector_store=store
    )

    assert summary.index_path == tmp_path / "out" / "index.bin"
    assert summary.index_path.exists() and summary.metadata_path.exists()
    assert summary.num_documents == 1 and summary.num_chunks == len(store) > 0


def test_planner_keeps_injected_empty_memory():
    memory = ConversationMemory()
    assert len(memory) == 0  # falsy, which used to be replaced by a new instance
    assert Planner(conversation_memory=memory).conversation_memory is memory
