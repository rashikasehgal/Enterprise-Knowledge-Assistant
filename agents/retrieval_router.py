"""Retrieval Router — fixed rule, not a learned/dynamic component.

Per the scoped architecture, this is intentionally trivial: given a
`PlannerResult` (route already decided by the Planner), dispatch the
resolved question to the appropriate agent(s):

    "sql"    -> SQLAgent only
    "rag"    -> RAGAgent only
    "hybrid" -> both, independently
    "out_of_scope" -> nothing (the Validator answers with a scope notice)

There is no branching on *which* RAG strategy to use — RAGAgent already
handles all document retrieval in this scoped version (including the
structure-aware-chunked annual reports), so "rag" always means "call
RAGAgent". If a future version reintroduces multiple document-handling
strategies (e.g. real Vectorless RAG for TOC-based documents alongside
Vector RAG for others), that branching would live here.

This module does NOT merge or reconcile SQL + RAG outputs, and does NOT
compute confidence — it only dispatches and collects raw results. That
merging is the Validator's job (not yet built).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from agents.planner import PlannerResult, RouteType
from agents.rag_agent import RAGAgent, RAGAgentError, RAGAgentResult
from agents.sql_agent import SQLAgent, SQLAgentError, SQLAgentResult
from utils.logger import get_logger

logger = get_logger(__name__)


class RetrievalRouterError(Exception):
    """Raised only for invalid input — e.g. an unrecognized route value.

    Individual agent failures (SQLAgentError, RAGAgentError) are NOT
    raised as this — they're caught and recorded on the result so a
    hybrid question can still return a partial answer if one side
    fails. See `sql_error`/`rag_error` on `RetrievalRouterResult`.
    """


@dataclass
class RetrievalRouterResult:
    """Collected raw results from dispatching one routed question.

    Attributes:
        route: The route that was dispatched on ("sql", "rag", "hybrid").
        resolved_question: The overall self-contained question, as
            resolved by the Planner. For "sql"/"rag" routes this is
            also what was sent to the agent. For "hybrid" routes, the
            agents instead received the decomposed sub-questions below
            — this field is kept for context/final-answer synthesis.
        sql_result: Result from SQLAgent, if the route required it and
            it succeeded. None if not dispatched or if it failed.
        rag_result: Result from RAGAgent, if the route required it and
            it succeeded. None if not dispatched or if it failed.
        sql_error: Error message if SQLAgent was dispatched but failed.
            None if not dispatched or if it succeeded.
        rag_error: Error message if RAGAgent was dispatched but failed.
            None if not dispatched or if it succeeded.
        sql_question_used: The exact question text sent to SQLAgent —
            the Planner's `sql_subquestion` for hybrid routes, or
            `resolved_question` for a plain "sql" route. None if
            SQLAgent wasn't dispatched.
        rag_question_used: The exact question text sent to RAGAgent —
            the Planner's `rag_subquestion` for hybrid routes, or
            `resolved_question` for a plain "rag" route. None if
            RAGAgent wasn't dispatched.
        sql_seconds: Wall-clock time spent in SQLAgent, if dispatched.
        rag_seconds: Wall-clock time spent in RAGAgent, if dispatched.
    """

    route: RouteType
    resolved_question: str
    sql_result: SQLAgentResult | None
    rag_result: RAGAgentResult | None
    sql_error: str | None
    rag_error: str | None
    sql_question_used: str | None = None
    rag_question_used: str | None = None
    sql_seconds: float | None = None
    rag_seconds: float | None = None


class RetrievalRouter:
    """Dispatches a routed question to SQLAgent and/or RAGAgent.

    Args:
        sql_agent: Injected `SQLAgent`, mainly for testing. Defaults to
            a real instance.
        rag_agent: Injected `RAGAgent`, mainly for testing. Defaults to
            a real instance.
    """

    def __init__(
        self,
        sql_agent: SQLAgent | None = None,
        rag_agent: RAGAgent | None = None,
    ) -> None:
        self.sql_agent = sql_agent if sql_agent is not None else SQLAgent()
        self.rag_agent = rag_agent if rag_agent is not None else RAGAgent()

    def route(
        self,
        planner_result: PlannerResult,
        on_step: Callable[[str], None] | None = None,
    ) -> RetrievalRouterResult:
        """Dispatch a Planner-classified question to the right agent(s).

        Args:
            planner_result: Output of `Planner.classify()` — provides
                the resolved question and the route to dispatch on.
            on_step: Optional progress callback, called with a short
                human-readable label before each agent runs (used by the
                Streamlit UI's live status display).

        Returns:
            A `RetrievalRouterResult` with whichever of sql_result/
            rag_result were dispatched. An agent failure is captured in
            the corresponding `*_error` field rather than raised, so a
            hybrid question can still return a partial result.

        Raises:
            RetrievalRouterError: If `planner_result.route` is not one
                of "sql", "rag", "hybrid".
        """
        route = planner_result.route
        resolved_question = planner_result.resolved_question

        if route not in ("sql", "rag", "hybrid", "out_of_scope"):
            raise RetrievalRouterError(f"Unrecognized route: {route!r}")

        # For hybrid questions, each agent gets its own decomposed
        # sub-question (e.g. "What is our total sales?" rather than
        # "How does our total sales compare to Microsoft's total
        # revenue?") — sending the full combined question to a
        # single-source agent causes it to correctly reject the part
        # it can't answer, and reject the whole thing as a result.
        sql_question = (
            planner_result.sql_subquestion
            if route == "hybrid"
            else resolved_question
        )
        rag_question = (
            planner_result.rag_subquestion
            if route == "hybrid"
            else resolved_question
        )

        sql_result: SQLAgentResult | None = None
        rag_result: RAGAgentResult | None = None
        sql_error: str | None = None
        rag_error: str | None = None
        sql_seconds: float | None = None
        rag_seconds: float | None = None

        if route in ("sql", "hybrid"):
            if on_step:
                on_step("Generating and running SQL on the sales database...")
            started = time.perf_counter()
            try:
                sql_result = self.sql_agent.answer(sql_question)
            except SQLAgentError as exc:
                logger.warning("SQLAgent failed for %r: %s", sql_question, exc)
                sql_error = str(exc)
            sql_seconds = time.perf_counter() - started

        if route in ("rag", "hybrid"):
            if on_step:
                on_step("Searching the annual reports (BM25 + dense, year-aware)...")
            started = time.perf_counter()
            try:
                rag_result = self.rag_agent.answer(
                    rag_question, fiscal_years=planner_result.fiscal_years or None
                )
            except RAGAgentError as exc:
                logger.warning("RAGAgent failed for %r: %s", rag_question, exc)
                rag_error = str(exc)
            rag_seconds = time.perf_counter() - started

        return RetrievalRouterResult(
            route=route,
            resolved_question=resolved_question,
            sql_result=sql_result,
            rag_result=rag_result,
            sql_error=sql_error,
            rag_error=rag_error,
            sql_question_used=sql_question if route in ("sql", "hybrid") else None,
            rag_question_used=rag_question if route in ("rag", "hybrid") else None,
            sql_seconds=sql_seconds,
            rag_seconds=rag_seconds,
        )


if __name__ == "__main__":
    # Manual smoke test: python -m agents.retrieval_router
    # Requires a GROQ_API_KEY, a built DuckDB table, and a
    # persisted FAISS index (i.e. everything built so far, wired end to
    # end for the first time).
    from agents.planner import Planner

    planner = Planner()
    router = RetrievalRouter()

    questions = [
        "What was total sales in the West region?",
        "What did Microsoft say about their AI strategy?",
        "How does our total sales compare to Microsoft's total revenue?",
    ]

    for question in questions:
        planned = planner.classify(question)
        print(f"\nQuestion: {question}")
        print(f"  Route: {planned.route} | Resolved: {planned.resolved_question}")
        if planned.route == "hybrid":
            print(f"  SQL sub-question: {planned.sql_subquestion}")
            print(f"  RAG sub-question: {planned.rag_subquestion}")

        result = router.route(planned)

        if result.sql_result is not None:
            print(f"  SQL result ({result.sql_result.row_count} row(s)) for {result.sql_question_used!r}:")
            print(f"    Query: {result.sql_result.sql_query}")
            print(f"    Data:\n{result.sql_result.result_df.to_string(index=False)}")
        if result.sql_error:
            print(f"  SQL error for {result.sql_question_used!r}: {result.sql_error}")

        if result.rag_result is not None:
            print(f"  RAG answer for {result.rag_question_used!r}: {result.rag_result.answer[:200]}...")
        if result.rag_error:
            print(f"  RAG error for {result.rag_question_used!r}: {result.rag_error}")
