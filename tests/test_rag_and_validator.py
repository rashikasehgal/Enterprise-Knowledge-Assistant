"""RAG citation numbering and Validator merging/confidence (fake LLM, fake store)."""

from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import pytest

from agents.rag_agent import RAGAgent
from agents.retrieval_router import RetrievalRouterResult
from agents.sql_agent import SQLAgentResult
from agents.validator import Validator
from config import SQL_MAX_ROWS_IN_PROMPT
from tests.conftest import FakeEmbeddingModel, FakeVectorStore, make_chunk, scripted_responder


def _rag_agent(chunks):
    return RAGAgent(vector_store=FakeVectorStore(chunks), embedding_model=FakeEmbeddingModel())


def test_citations_keep_prompt_numbering_and_mark_cited(fake_llm):
    # Two chunks from the SAME section must stay separate citations so
    # "[2]" still points at the second excerpt.
    chunks = [make_chunk(1, 0.71), make_chunk(2, 0.65), make_chunk(3, 0.5, section="RISK FACTORS")]
    result = _rag_agent(chunks).answer("What was Microsoft's revenue?")

    assert [c.number for c in result.citations] == [1, 2, 3]
    assert [c.cited for c in result.citations] == [True, True, False]
    assert result.citations[1].chunk_id == "NASDAQ_MSFT_2024::0002"
    assert "Excerpt 2" in result.citations[1].text
    assert "[2] Source: NASDAQ_MSFT_2024.pdf" in fake_llm.calls[0]["prompt"]


def test_cited_numbers_handles_grouped_markers():
    assert RAGAgent._cited_numbers("A [1][3], B [2, 4] and [10].") == {1, 2, 3, 4, 10}


def test_low_relevance_returns_fallback_without_llm_call(fake_llm):
    result = _rag_agent([make_chunk(1, 0.1)]).answer("Unrelated question?")
    assert result.citations == []
    assert "couldn't find" in result.answer
    assert fake_llm.calls == []


def _sql_result(df: pd.DataFrame, query: str = "SELECT 1") -> SQLAgentResult:
    return SQLAgentResult(question="q", sql_query=query, result_df=df, row_count=len(df))


def _router_result(route, sql=None, rag=None, **kwargs) -> RetrievalRouterResult:
    return RetrievalRouterResult(
        route=route,
        resolved_question=kwargs.pop("resolved", "How does our total sales compare to Microsoft's total revenue?"),
        sql_result=sql,
        rag_result=rag,
        sql_error=kwargs.pop("sql_error", None),
        rag_error=kwargs.pop("rag_error", None),
        **kwargs,
    )


def test_sql_only_answer_carries_query_and_table(fake_llm):
    df = pd.DataFrame({"total_sales": [2297201.07]})
    result = Validator().validate(_router_result("sql", sql=_sql_result(df, "SELECT SUM(sales)")))
    assert result.confidence == "high"
    assert result.sql_query == "SELECT SUM(sales)"
    assert result.sql_result_df is df


def test_sql_prompt_is_capped_but_full_table_is_kept(fake_llm):
    df = pd.DataFrame({"n": range(SQL_MAX_ROWS_IN_PROMPT + 25)})
    result = Validator().validate(_router_result("sql", sql=_sql_result(df)))
    prompt = fake_llm.calls[0]["prompt"]
    assert f"Showing the first {SQL_MAX_ROWS_IN_PROMPT} of {len(df)} rows" in prompt
    assert len(result.sql_result_df) == len(df)


def test_empty_sql_result_is_medium_confidence_without_llm(fake_llm):
    result = Validator().validate(_router_result("sql", sql=_sql_result(pd.DataFrame({"a": []}))))
    assert result.confidence == "medium"
    assert "Query returned zero rows." in result.warnings
    assert fake_llm.calls == []


def _verifier_responder(verdict: str, rag_answer: str):
    """Scripted LLM whose RAG answer and claim verdicts are fixed per test."""

    def respond(prompt, system, json_mode):
        if "strict fact-checker" in system:
            return json.dumps({"claims": [{"claim": "c", "sources": [1], "verdict": verdict}]})
        if "financial document assistant" in system:
            return rag_answer
        return scripted_responder(prompt, system, json_mode)

    return respond


def _with_rerank(chunks, score):
    return [replace(c, rerank_score=score) for c in chunks]


def test_high_cosine_alone_does_not_mean_high_confidence(install_llm):
    """A 0.9 cosine match whose claims the verifier rejects must be LOW."""
    install_llm(_verifier_responder("unsupported", "Revenue was $211,915 million [1]."))
    rag = _rag_agent([make_chunk(1, 0.9)]).answer("q")
    result = Validator().validate(_router_result("rag", rag=rag))
    assert result.confidence == "low"
    assert any("verifier could not find" in w for w in result.warnings)


@pytest.mark.parametrize("rerank, expected", [(0.9, "high"), (0.2, "medium"), (0.01, "low")])
def test_rag_confidence_uses_reranker_relevance(install_llm, rerank, expected):
    install_llm(_verifier_responder("supported", "Revenue was $211,915 million [1]."))
    rag = _rag_agent(_with_rerank([make_chunk(1, 0.5)], rerank)).answer("q")
    assert Validator().validate(_router_result("rag", rag=rag)).confidence == expected


def test_without_llm_verification_confidence_is_capped_at_medium(install_llm):
    fake = install_llm(_verifier_responder("supported", "Revenue was $211,915 million [1]."))
    rag = _rag_agent(_with_rerank([make_chunk(1, 0.5)], 0.9)).answer("q")
    result = Validator(enable_llm_verification=False).validate(_router_result("rag", rag=rag))
    assert result.confidence == "medium"
    assert not fake.calls_with("strict fact-checker")


def test_untraceable_figure_caps_confidence_and_warns(install_llm):
    install_llm(_verifier_responder("supported", "Revenue was $999,999 million [1]."))
    rag = _rag_agent(_with_rerank([make_chunk(1, 0.5)], 0.9)).answer("q")
    result = Validator().validate(_router_result("rag", rag=rag))
    assert result.confidence == "medium"
    assert any("999,999 million" in w for w in result.warnings)


def test_insufficient_evidence_answer_is_low_and_flagged(install_llm):
    install_llm(_verifier_responder("supported", "Insufficient evidence: the excerpts do not give FY2024 R&D."))
    rag = _rag_agent(_with_rerank([make_chunk(1, 0.5)], 0.9)).answer("q")
    result = Validator().validate(_router_result("rag", rag=rag))
    assert result.confidence == "low" and result.insufficient_evidence


def test_partial_answer_is_capped_at_medium(install_llm):
    answer = "FY2022 revenue was $211,915 million [1]. The sources do not contain FY2024 revenue."
    install_llm(_verifier_responder("supported", answer))
    rag = _rag_agent(_with_rerank([make_chunk(1, 0.5)], 0.9)).answer("q")
    result = Validator().validate(_router_result("rag", rag=rag))
    assert result.confidence == "medium"
    assert any("Only part of the question" in w for w in result.warnings)


def test_out_of_scope_route_answers_with_scope_notice(fake_llm):
    result = Validator().validate(_router_result("out_of_scope"))
    assert "outside those sources" in result.answer
    assert fake_llm.calls == []


def test_sql_answer_with_figure_not_in_table_is_medium(install_llm):
    def respond(prompt, system, json_mode):
        return "Total sales were $5,000,000." if "SQL query result into" in system else ""

    install_llm(respond)
    result = Validator().validate(_router_result("sql", sql=_sql_result(pd.DataFrame({"s": [2297201.07]}))))
    assert result.confidence == "medium"
    assert any("5,000,000" in w for w in result.warnings)


def test_hybrid_uses_sql_subquestion_and_weaker_confidence(fake_llm):
    sql = _sql_result(pd.DataFrame({"total_sales": [2297201.07]}))
    rag = _rag_agent([make_chunk(1, 0.45)]).answer("What is Microsoft's total revenue?")
    routed = _router_result(
        "hybrid", sql=sql, rag=rag, sql_question_used="What is our total sales?"
    )
    result = Validator().validate(routed)

    sql_synthesis = fake_llm.calls_with("SQL query result into")[0]
    assert "Original question: What is our total sales?" in sql_synthesis["prompt"]
    hybrid_call = fake_llm.calls_with("combine two partial answers")[0]
    assert "Keep those markers" in hybrid_call["system"]
    # SQL side high; RAG side has no reranker score but is verified -> high.
    assert result.confidence == "high"
    assert any("Periods differ" in w for w in result.warnings)
    assert "2014–2017" in hybrid_call["system"]
    assert result.sql_query and result.rag_citations
    # The RAG sub-answer cited [1] and [2]; the final hybrid answer keeps only [1].
    assert [c.cited for c in rag.citations] == [True]
    assert [c.cited for c in result.rag_citations] == [True]


def test_hybrid_cited_flags_follow_final_answer(fake_llm):
    sql = _sql_result(pd.DataFrame({"total_sales": [1.0]}))
    rag = _rag_agent([make_chunk(1, 0.7), make_chunk(2, 0.7)]).answer("q")
    assert [c.cited for c in rag.citations] == [True, True]
    result = Validator().validate(_router_result("hybrid", sql=sql, rag=rag))
    assert [c.cited for c in result.rag_citations] == [True, False]
    assert [c.cited for c in rag.citations] == [True, True]  # original not mutated


def test_hybrid_with_failed_sql_side_warns(fake_llm):
    rag = _rag_agent([make_chunk(1, 0.7)]).answer("q")
    result = Validator().validate(_router_result("hybrid", rag=rag, sql_error="boom"))
    assert any("SQL lookup failed" in w for w in result.warnings)
    assert any("SQL lookup did not contribute" in w for w in result.warnings)
    assert result.sql_query is None


def test_alternative_citation_style_is_normalized(install_llm):
    install_llm(lambda p, s, j: "AI is embedded across products【1†L1-L9】【3†L4】 and Copilot [2].")
    chunks = [make_chunk(1, 0.7), make_chunk(2, 0.7), make_chunk(3, 0.7)]
    result = _rag_agent(chunks).answer("q")
    assert result.answer == "AI is embedded across products[1][3] and Copilot [2]."
    assert [c.cited for c in result.citations] == [True, True, True]
