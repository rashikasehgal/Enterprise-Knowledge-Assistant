"""Document ingestion pipeline orchestrator.

This is the document-side equivalent of `ingestion.ingest_sql`: it wires
together the already-built pieces (parser -> chunker -> embedder -> vector
store) into a single end-to-end pipeline that turns the raw PDFs in
`data/documents/` into a persisted FAISS index ready for the RAG agent.

Pipeline:
    for each PDF in DOCUMENTS_DIR:
        utils.parser.parse_pdf()            -> ParsedDocument
        ingestion.chunking.chunk_document()  -> list[DocumentChunk]
    all chunks across all documents
        ingestion.embeddings.EmbeddingModel.embed_passages() -> vectors
    database.vector_store.FAISSVectorStore.build_index() + .save()

Run directly as `python -m ingestion.build_vector_store` to (re)build the
index from whatever PDFs currently exist in `data/documents/`. This is
a full rebuild each time (no incremental/delta indexing) — appropriate
for the current scale of three annual report PDFs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from config import DOCUMENTS_DIR, PROJECT_ROOT
from database.vector_store import FAISSVectorStore, VectorStoreError
from ingestion.chunking import (
    DocumentChunk,
    chunk_document,
    chunk_document_legacy,
    contextual_text,
)
from ingestion.embeddings import EmbeddingError, EmbeddingModel
from utils.logger import get_logger
from utils.parser import PDFParsingError, parse_pdf

logger = get_logger(__name__)


class VectorStoreBuildError(Exception):
    """Raised when the end-to-end document ingestion pipeline fails."""


@dataclass
class BuildSummary:
    """Result of a full vector store build, for reporting/smoke-testing.

    Attributes:
        num_documents: Number of PDFs successfully processed.
        num_chunks: Total chunks produced across all documents.
        skipped_documents: Filenames that failed to parse and were skipped.
        index_path: Where the FAISS index was persisted.
        metadata_path: Where the chunk metadata JSON was persisted.
    """

    num_documents: int
    num_chunks: int
    skipped_documents: list[str]
    index_path: Path
    metadata_path: Path


def _discover_pdfs(documents_dir: Path) -> list[Path]:
    """Find all PDF files in the documents directory, sorted for determinism.

    Args:
        documents_dir: Directory to search (non-recursive).

    Returns:
        Sorted list of `.pdf` file paths.

    Raises:
        VectorStoreBuildError: If the directory has no PDF files at all.
    """
    pdf_paths = sorted(documents_dir.glob("*.pdf"))
    if not pdf_paths:
        raise VectorStoreBuildError(f"No PDF files found in {documents_dir}.")
    return pdf_paths


def _parse_and_chunk_all(
    pdf_paths: list[Path],
    chunker: Callable[..., list[DocumentChunk]] = chunk_document,
) -> tuple[list[DocumentChunk], list[str]]:
    """Parse and chunk every PDF, skipping (and logging) any that fail to parse.

    A single malformed PDF should not abort ingestion of the other two —
    each document is independent, so failures are collected and reported
    rather than raised immediately.

    Args:
        pdf_paths: PDF files to process.

    Returns:
        Tuple of (all chunks across all successfully-processed documents,
        list of filenames that were skipped due to parsing failures).
    """
    all_chunks: list[DocumentChunk] = []
    skipped: list[str] = []

    for pdf_path in pdf_paths:
        logger.info("Parsing %s ...", pdf_path.name)
        try:
            parsed = parse_pdf(pdf_path)
        except PDFParsingError as exc:
            logger.error("Skipping %s — parsing failed: %s", pdf_path.name, exc)
            skipped.append(pdf_path.name)
            continue

        chunks = chunker(parsed)
        logger.info("Chunked %s into %d chunk(s).", pdf_path.name, len(chunks))
        all_chunks.extend(chunks)

    return all_chunks, skipped


def build_vector_store(
    documents_dir: Path | None = None,
    embedding_model: EmbeddingModel | None = None,
    vector_store: FAISSVectorStore | None = None,
    legacy: bool = False,
) -> BuildSummary:
    """Run the full ingestion pipeline and persist a FAISS index.

    Args:
        documents_dir: Directory containing source PDFs. Defaults to
            `config.DOCUMENTS_DIR`.
        embedding_model: Injected embedding model, mainly for testing.
            Defaults to a real `EmbeddingModel()` instance.
        vector_store: Injected vector store, mainly for testing. Defaults
            to a real `FAISSVectorStore()` instance using config paths.
        legacy: Rebuild the ORIGINAL index (legacy chunker, raw chunk text
            embedded without the contextual header). Used only to
            reproduce the evaluation baseline.

    Returns:
        A `BuildSummary` describing what was built.

    Raises:
        VectorStoreBuildError: If no PDFs are found, if every PDF fails
            to parse, or if embedding/index-building fails.
    """
    documents_dir = documents_dir or DOCUMENTS_DIR
    embedding_model = embedding_model if embedding_model is not None else EmbeddingModel()
    vector_store = vector_store if vector_store is not None else FAISSVectorStore()

    pdf_paths = _discover_pdfs(documents_dir)
    logger.info("Found %d PDF(s) in %s.", len(pdf_paths), documents_dir)

    chunks, skipped = _parse_and_chunk_all(
        pdf_paths, chunker=chunk_document_legacy if legacy else chunk_document
    )
    if not chunks:
        raise VectorStoreBuildError(
            "No chunks were produced — every PDF failed to parse. "
            f"Skipped: {skipped}"
        )

    logger.info("Embedding %d chunk(s) ...", len(chunks))
    try:
        # Embed each chunk together with a short header (report, fiscal
        # year, section) — see ingestion.chunking.contextual_text.
        texts = (
            [c.text for c in chunks]
            if legacy
            else [
                contextual_text(c.text, c.section_title, c.source_document, c.fiscal_year)
                for c in chunks
            ]
        )
        embeddings = embedding_model.embed_passages(texts)
    except EmbeddingError as exc:
        raise VectorStoreBuildError(f"Failed to embed chunks: {exc}") from exc

    try:
        vector_store.build_index(chunks, embeddings)
        vector_store.save()
    except VectorStoreError as exc:
        raise VectorStoreBuildError(f"Failed to build/persist vector store: {exc}") from exc

    summary = BuildSummary(
        num_documents=len(pdf_paths) - len(skipped),
        num_chunks=len(chunks),
        skipped_documents=skipped,
        index_path=vector_store.index_path,
        metadata_path=vector_store.metadata_path,
    )
    logger.info(
        "Vector store build complete: %d document(s), %d chunk(s), %d skipped.",
        summary.num_documents,
        summary.num_chunks,
        len(summary.skipped_documents),
    )
    return summary


if __name__ == "__main__":
    # python -m ingestion.build_vector_store            -> data/vector_store/
    # python -m ingestion.build_vector_store --legacy   -> evaluation/baseline_index/
    parser = argparse.ArgumentParser(description="(Re)build the FAISS document index.")
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Rebuild the original (pre-improvement) index into evaluation/baseline_index/ "
        "for retrieval evaluation.",
    )
    args = parser.parse_args()
    store = None
    if args.legacy:
        baseline_dir = PROJECT_ROOT / "evaluation" / "baseline_index"
        store = FAISSVectorStore(
            index_path=baseline_dir / "faiss_index.bin",
            metadata_path=baseline_dir / "chunk_metadata.json",
        )
    result = build_vector_store(vector_store=store, legacy=args.legacy)

    print(f"Documents processed: {result.num_documents}")
    print(f"Chunks indexed:      {result.num_chunks}")
    if result.skipped_documents:
        print(f"Skipped (parse failures): {result.skipped_documents}")
    print(f"Index saved to:      {result.index_path}")
    print(f"Metadata saved to:   {result.metadata_path}")
