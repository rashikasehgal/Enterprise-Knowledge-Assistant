"""End-to-end AssistantPipeline runs: real DuckDB + agents, fake LLM (no network)."""

from __future__ import annotations

import json

import pytest

from agents.rag_agent import RAGAgent
from agents.retrieval_router import RetrievalRouter
from agents.sql_agent import SQLAgent
from agents.validator import Validator
from database.duckdb_manager import DuckDBManager
from pipeline import AssistantPipeline, PipelineError, SharedComponents
from tests.conftest import (
    FakeEmbeddingModel,
    FakeVectorStore,
    make_chunk,
    requires_data,
    scripted_responder,
)

pytestmark = requires_data


def _components(rag_agent: RAGAgent | None = None) -> SharedComponents:
    db = DuckDBManager(read_only=True)
    rag_agent = rag_agent or RAGAgent(
        vector_store=FakeVectorStore([make_chunk(1, 0.7), make_chunk(2, 0.62)]),
        embedding_model=FakeEmbeddingModel(),
    )
    return SharedComponents(
        router=RetrievalRouter(sql_agent=SQLAgent(db_manager=db), rag_agent=rag_agent),
        validator=Validator(),
        db_manager=db,
        vector_store=None,  # type: ignore[arg-type]
    )


def test_sql_question_end_to_end(fake_llm):
    pipeline = AssistantPipeline.from_components(_components())
    labels: list[str] = []
    result = pipeline.ask("What are our total sales by region?", on_step=labels.append)

    assert result.route == "sql"
    assert result.validator_result.confidence == "high"
    assert list(result.validator_result.sql_result_df["region"])[:1] == ["West"]
    assert [s.name.split(":")[0] for s in result.steps] == ["Planner", "SQL agent", "Validator"]
    assert result.llm_usage.calls == 3  # route, SQL generation, answer synthesis
    assert any("SQL" in label for label in labels)
    assert len(pipeline.conversation_memory) == 1


def test_follow_up_uses_previous_successful_turn(fake_llm):
    pipeline = AssistantPipeline.from_components(_components())
    pipeline.ask("What was total sales in the West region?")
    follow_up = pipeline.ask("What about the East region?")
    assert follow_up.planner_result.resolved_question == "What was total sales in the East region?"
    assert "region = 'East'" in follow_up.validator_result.sql_query


def test_rag_question_end_to_end(fake_llm):
    result = AssistantPipeline.from_components(_components()).ask(
        "What did Microsoft say about its AI strategy?"
    )
    assert result.route == "rag"
    assert [c.cited for c in result.validator_result.rag_citations] == [True, True]
    assert result.validator_result.sql_query is None


def test_hybrid_question_runs_both_agents(fake_llm):
    result = AssistantPipeline.from_components(_components()).ask(
        "How does our total sales compare to Microsoft's total revenue?"
    )
    routed = result.router_result
    assert result.route == "hybrid"
    assert routed.sql_question_used == "What is our total sales?"
    assert routed.rag_question_used == "What is Microsoft's total revenue?"
    assert routed.sql_result is not None and routed.rag_result is not None
    assert result.llm_usage.calls == 6  # + one claim-verification call
    assert result.validator_result.sql_query and result.validator_result.rag_citations


def test_failed_question_does_not_enter_memory(install_llm):
    def broken_planner(prompt, system, json_mode):
        if "routing classifier" in system:
            return "this is not json"
        return scripted_responder(prompt, system, json_mode)

    install_llm(broken_planner)
    pipeline = AssistantPipeline.from_components(_components())
    with pytest.raises(PipelineError) as excinfo:
        pipeline.ask("What are our total sales by region?")
    assert excinfo.value.stage == "planning"
    assert len(pipeline.conversation_memory) == 0


def test_reset_conversation_clears_memory(fake_llm):
    pipeline = AssistantPipeline.from_components(_components())
    pipeline.ask("What are our total sales by region?")
    pipeline.reset_conversation()
    assert len(pipeline.conversation_memory) == 0


def test_empty_question_is_rejected(fake_llm):
    with pytest.raises(ValueError):
        AssistantPipeline.from_components(_components()).ask("   ")


def test_real_dense_retrieval_with_real_embeddings(fake_llm):
    """Real BGE embeddings + the persisted FAISS index (LLM still faked)."""
    from database.vector_store import FAISSVectorStore
    from ingestion.embeddings import EmbeddingModel

    store = FAISSVectorStore()
    store.load()
    rag_agent = RAGAgent(vector_store=store, embedding_model=EmbeddingModel())
    result = AssistantPipeline.from_components(_components(rag_agent)).ask(
        "What did Microsoft say about its AI strategy?"
    )
    citations = result.validator_result.rag_citations
    assert citations, "expected relevant chunks from the real index"
    assert all(c.source_document.startswith("NASDAQ_MSFT_") for c in citations)
    assert citations[0].score >= 0.5
    assert json.dumps([c.number for c in citations]) == json.dumps(list(range(1, len(citations) + 1)))


def test_out_of_scope_question_skips_retrieval(install_llm):
    def respond(prompt, system, json_mode):
        if "routing classifier" in system:
            return json.dumps({"resolved_question": "What is Apple's revenue?", "route": "out_of_scope", "reasoning": "n/a"})
        raise AssertionError("no other LLM call expected")

    install_llm(respond)
    result = AssistantPipeline.from_components(_components()).ask("What is Apple's revenue?")
    assert result.route == "out_of_scope"
    assert result.router_result.sql_result is None and result.router_result.rag_result is None
    assert "outside those sources" in result.answer
    assert result.llm_usage.calls == 1


def test_failure_case_fy2024_rd_is_now_retrieved(fake_llm):
    """Regression: dense-only retrieval never surfaced FY2024 R&D ($29,510M);
    the hybrid, year-aware retriever must put it in the evidence."""
    from database.vector_store import FAISSVectorStore
    from ingestion.embeddings import EmbeddingModel
    from retrieval.hybrid_retriever import HybridRetriever, RetrievalConfig

    store = FAISSVectorStore()
    store.load()
    retriever = HybridRetriever(store, EmbeddingModel(), config=RetrievalConfig(use_reranker=False))
    rag_agent = RAGAgent(vector_store=store, retriever=retriever)
    result = rag_agent.answer("How much did Microsoft spend on research and development in fiscal year 2024?")
    assert result.retrieval is not None and result.retrieval.fiscal_years == [2024]
    assert {c.fiscal_year for c in result.citations} == {2024}
    assert any("29,510" in c.text for c in result.citations)
    assert all(c.end_page - c.start_page <= 2 for c in result.citations)  # page-precise citations
