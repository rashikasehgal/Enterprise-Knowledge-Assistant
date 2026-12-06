"""Hybrid retriever, year extraction, chunking and evaluation metrics (offline)."""

from __future__ import annotations

import numpy as np
import pytest

from database.vector_store import FAISSVectorStore
from evaluation.metrics import EvidenceGroup, GoldQuestion, RetrievedItem, aggregate, score_question
from ingestion.chunking import (
    DocumentChunk,
    _pack_lines,
    _split_into_page_segments,
    chunk_document,
    contextual_text,
    fiscal_year_from_filename,
)
from retrieval.hybrid_retriever import (
    HybridRetriever,
    RetrievalConfig,
    expand_query,
    extract_fiscal_years,
    tokenize,
)
from utils.parser import Heading, ParsedDocument

YEARS = [2022, 2023, 2024]


# ----------------------------------------------------------------- year extraction
@pytest.mark.parametrize(
    "text, expected",
    [
        ("How much did Microsoft spend on R&D in fiscal year 2024?", [2024]),
        ("What was FY2023 revenue?", [2023]),
        ("Revenue in FY24?", [2024]),
        ("How did revenue change from fiscal year 2022 to fiscal year 2024?", [2022, 2023, 2024]),
        ("Compare 2022-2024 operating income", [2022, 2023, 2024]),
        ("between fiscal 2022 and fiscal 2024", [2022, 2024]),
        ("in fiscal years 2022, 2023 and 2024", [2022, 2023, 2024]),
        ("net income in the most recent fiscal year", [2024]),
        ("What did the latest report say about AI?", [2024]),
        ("What are Microsoft's main risk factors?", []),
        ("Revenue in 2019?", []),  # no report for that year -> no restriction
    ],
)
def test_extract_fiscal_years(text, expected):
    assert extract_fiscal_years(text, YEARS) == expected


def test_tokenize_keeps_numbers_and_drops_stopwords():
    assert tokenize("Research and development $ 29,510 in fiscal 2024") == [
        "research", "development", "29510", "2024",
    ]
    assert "research and development" in expand_query("R&D spend")


def test_fiscal_year_from_filename():
    assert fiscal_year_from_filename("NASDAQ_MSFT_2023.pdf") == 2023
    assert fiscal_year_from_filename("report.pdf") is None


# ----------------------------------------------------------------- chunking
def _parsed(pages: dict[int, str], headings: list[Heading]) -> ParsedDocument:
    from pathlib import Path

    return ParsedDocument(Path("NASDAQ_MSFT_2024.pdf"), pages, headings, [])


def test_sections_split_at_heading_position_not_whole_pages():
    parsed = _parsed(
        {1: "Intro text.\nBUSINESS\nWe build software.", 2: "More business.\nRISK FACTORS\nRisks here."},
        [Heading("BUSINESS", 1, 1, "font_heuristic"), Heading("RISK FACTORS", 2, 1, "font_heuristic")],
    )
    sections = _split_into_page_segments(parsed)
    assert [title for title, _ in sections] == ["Untitled", "BUSINESS", "RISK FACTORS"]
    business_text = "".join(text for _, text in sections[1][1])
    assert "Intro text" not in business_text and "Risks here" not in business_text
    assert "More business." in business_text


def test_chunks_have_exact_pages_and_fiscal_year():
    lines = "\n".join(f"Sentence number {i} about revenue." for i in range(60))
    parsed = _parsed({1: lines, 2: lines, 3: "33"}, [])
    chunks = chunk_document(parsed)
    assert len(chunks) > 2
    assert all(c.fiscal_year == 2024 for c in chunks)
    assert all(c.end_page - c.start_page <= 1 for c in chunks)
    assert all(len(c.text) <= 1400 for c in chunks)
    assert all(c.text.rstrip().endswith(".") for c in chunks[:-1])  # sentence boundaries
    assert not any(c.text.strip() == "33" for c in chunks)  # bare page numbers dropped


def test_pack_lines_overlaps_and_keeps_all_text():
    lines = [(1, f"Line {i} ends here.") for i in range(200)]
    packed = _pack_lines(lines)
    flattened = {line for chunk in packed for _, line in chunk}
    assert flattened == {line for _, line in lines}
    assert packed[0][-1] in packed[1]  # overlap carried into the next chunk


def test_contextual_text_names_year_and_section():
    text = contextual_text("R&D $ 29,510", "OPERATING EXPENSES", "NASDAQ_MSFT_2024.pdf", 2024)
    assert text.startswith("Microsoft fiscal year 2024 annual report (10-K). Section: OPERATING EXPENSES.")


# ----------------------------------------------------------------- retriever
class _KeywordEmbedding:
    """Embeds by keyword presence so dense scores are predictable."""

    VOCAB = ["revenue", "research", "employees", "cloud", "risk"]

    def vector(self, text: str) -> np.ndarray:
        v = np.array([1.0 if w in text.lower() else 0.0 for w in self.VOCAB] + [0.1], dtype=np.float32)
        return v / np.linalg.norm(v)

    def embed_query(self, query: str) -> np.ndarray:
        return self.vector(query).reshape(1, -1)


class _KeywordReranker:
    model_name = "fake"

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        q = set(tokenize(query))
        return np.array([len(q & set(tokenize(p))) / (len(q) or 1) for p in passages], dtype=np.float32)


@pytest.fixture
def store(tmp_path) -> FAISSVectorStore:
    texts = {
        2022: ["Revenue was $198,270 million.", "Research and development $ 24,512.", "Risk factors include cyberattacks."],
        2023: ["Revenue was $211,915 million.", "Research and development $ 27,195.", "Cloud revenue grew."],
        2024: ["Revenue was $245,122 million.", "Research and development $ 29,510.", "We employed 228,000 employees."],
    }
    chunks = [
        DocumentChunk(f"NASDAQ_MSFT_{y}::{i:04d}", t, "SECTION", f"NASDAQ_MSFT_{y}.pdf", 10 + i, 10 + i, y)
        for y, items in texts.items()
        for i, t in enumerate(items, start=1)
    ]
    embedder = _KeywordEmbedding()
    vectors = np.vstack([embedder.vector(c.text) for c in chunks])
    s = FAISSVectorStore(index_path=tmp_path / "i.bin", metadata_path=tmp_path / "m.json")
    s.build_index(chunks, vectors)
    return s


def _retriever(store, **config) -> HybridRetriever:
    return HybridRetriever(store, _KeywordEmbedding(), reranker=_KeywordReranker(), config=RetrievalConfig(**config))


def test_single_year_question_is_restricted_to_that_report(store):
    outcome = _retriever(store, top_k=3).retrieve("research and development spending in fiscal year 2024")
    assert outcome.fiscal_years == [2024]
    assert {r.fiscal_year for r in outcome.results} == {2024}
    assert "29,510" in outcome.results[0].text
    assert outcome.results[0].rerank_score is not None and outcome.results[0].rrf_score is not None


def test_multi_year_question_retrieves_every_report_round_robin(store):
    outcome = _retriever(store, top_k=6).retrieve("research and development in fiscal 2022, 2023 and 2024")
    assert outcome.fiscal_years == [2022, 2023, 2024]
    assert [r.fiscal_year for r in outcome.results[:3]] == [2022, 2023, 2024]
    assert all("Research and development" in r.text for r in outcome.results[:3])
    assert outcome.strategy.startswith("per-report")


def test_bm25_finds_exact_figures_dense_cannot(store):
    outcome = _retriever(store, use_dense=False, use_reranker=False, year_aware=False, top_k=1).retrieve("228,000")
    assert "228,000" in outcome.results[0].text


def test_year_awareness_can_be_disabled(store):
    outcome = _retriever(store, year_aware=False, top_k=9).retrieve("revenue in fiscal year 2024")
    assert outcome.fiscal_years == []
    assert {r.fiscal_year for r in outcome.results} == {2022, 2023, 2024}


def test_reranker_required_when_enabled(store):
    with pytest.raises(ValueError):
        HybridRetriever(store, _KeywordEmbedding(), reranker=None, config=RetrievalConfig())


# ----------------------------------------------------------------- metrics
def test_metrics_single_and_multi_evidence():
    q = GoldQuestion("q", "?", "multi_year", [EvidenceGroup(["A1"]), EvidenceGroup(["B2"], docs=[2024])])
    retrieved = [
        RetrievedItem("nothing", 2024),
        RetrievedItem("contains A1", 2022),
        RetrievedItem("contains B2", 2023),  # wrong report -> doesn't count
        RetrievedItem("contains  B2\nagain", 2024),  # whitespace-normalized match
    ]
    s = score_question(q, retrieved, ks=(1, 3, 5))
    assert s["rr"] == pytest.approx(0.5)
    assert (s["hit@1"], s["hit@3"], s["recall@3"], s["recall@5"], s["all@3"], s["all@5"]) == (0, 1, 0.5, 1, 0, 1)
    agg = aggregate([s, {k: 0.0 for k in s}])
    assert agg["MRR"] == pytest.approx(0.25) and agg["n"] == 2
