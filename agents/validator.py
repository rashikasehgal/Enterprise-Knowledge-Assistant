"""Validator Agent — merges SQL + RAG outputs into one final answer.

Lightweight by design, per the scoped architecture: confidence is a
HEURISTIC (not a learned/calibrated model) based on simple, explainable
signals — SQL executed without error, RAG retrieval similarity above a
threshold. This is the last stop before a final answer reaches the
user, so it's also responsible for the actual NL synthesis step for SQL
results (which arrive as a raw DataFrame, not prose) and for combining
SQL + RAG into one coherent answer on hybrid questions.

Confidence levels are intentionally coarse ("high" / "medium" / "low")
rather than a numeric score — a numeric-looking score would imply more
precision than a heuristic actually has, and risks being read as a
calibrated probability it isn't.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

from agents.planner import PlannerError
from agents.rag_agent import Citation
from agents.retrieval_router import RetrievalRouterError, RetrievalRouterResult
from agents.sql_agent import SQLAgentResult
from llm.llm import LLMError, generate
from utils.logger import get_logger

logger = get_logger(__name__)

ConfidenceLevel = Literal["high", "medium", "low"]

_SMOKE_TEST_DELAY_SECONDS = 3

# RAG confidence bands, reusing the cosine-similarity scale (embeddings
# are L2-normalized, index is inner-product). RAGAgent already floors
# out anything below 0.3 as "not relevant" before it even reaches here,
# so these bands only need to distinguish "solid match" from "marginal
# match" among what RAGAgent already considered usable.
_RAG_HIGH_CONFIDENCE_SCORE = 0.6
_RAG_MEDIUM_CONFIDENCE_SCORE = 0.3

_SQL_SYNTHESIS_SYSTEM_INSTRUCTION = """\
You turn a SQL query result into a short, direct natural-language answer \
to the user's original question. Use ONLY the data provided — do not add \
outside knowledge or make up figures. If the result is empty, say plainly \
that no matching data was found. Be concise; do not restate the question \
or the SQL query.
"""

_HYBRID_SYNTHESIS_SYSTEM_INSTRUCTION = """\
You combine two partial answers — one from an internal sales database, \
one from Microsoft's annual reports — into a single coherent, genuinely \
COMPARATIVE answer to the user's original question. Do not just restate \
each figure separately and call it a comparison — actually compare them.

Requirements:
- State both figures clearly, with correct units (e.g. distinguish plain \
dollars from figures reported in millions).
- Explicitly compare them: compute and state the relationship (e.g. how \
many times larger/smaller one is, or the numeric difference/ratio) — \
this is the part that must not be skipped.
- If the two figures are on very different scales (e.g. a small internal \
sales dataset vs. a large public company's reported revenue), say so \
plainly as a caveat — the comparison illustrates scale, it is not a \
meaningful benchmark between comparable businesses.
- Use ONLY the information given in both parts below; do not add outside \
knowledge or invent figures.
- If one part is missing or says no data/information was found, \
acknowledge that gap explicitly rather than glossing over it.
- Be concise and direct — 2-4 sentences is usually enough.
"""


class ValidatorError(Exception):
    """Raised when the Validator fails to produce a final answer."""


@dataclass
class ValidatorResult:
    """The final, user-facing answer produced by the pipeline.

    Attributes:
        question: The resolved question that was answered.
        answer: The final natural-language answer.
        confidence: Coarse heuristic confidence level.
        confidence_reason: One short sentence explaining the confidence
            level, for transparency/debugging.
        sql_citation: Description of the SQL source used, if any (e.g.
            the executed query). None if SQL wasn't part of the route.
        rag_citations: Document citations used, if any. Empty if RAG
            wasn't part of the route or nothing relevant was found.
        warnings: Any issues worth surfacing (e.g. one side of a hybrid
            question failed or returned nothing).
    """

    question: str
    answer: str
    confidence: ConfidenceLevel
    confidence_reason: str
    sql_citation: str | None
    rag_citations: list[Citation]
    warnings: list[str]


class Validator:
    """Merges RetrievalRouter output into one final, cited, confidence-scored answer."""

    def validate(self, router_result: RetrievalRouterResult) -> ValidatorResult:
        """Produce the final answer for a routed question.

        Args:
            router_result: Output of `RetrievalRouter.route()`.

        Returns:
            A `ValidatorResult` with the final answer, confidence, and
            citations.

        Raises:
            ValidatorError: If final answer synthesis fails, or if the
                route required a source that neither succeeded nor
                produced a usable failure explanation (should not
                normally happen — indicates a bug upstream).
        """
        warnings: list[str] = []
        if router_result.sql_error:
            warnings.append(f"SQL lookup failed: {router_result.sql_error}")
        if router_result.rag_error:
            warnings.append(f"Document lookup failed: {router_result.rag_error}")

        if router_result.route == "sql":
            return self._validate_sql_only(router_result, warnings)
        if router_result.route == "rag":
            return self._validate_rag_only(router_result, warnings)
        return self._validate_hybrid(router_result, warnings)

    def _validate_sql_only(
        self, router_result: RetrievalRouterResult, warnings: list[str]
    ) -> ValidatorResult:
        if router_result.sql_result is None:
            return ValidatorResult(
                question=router_result.resolved_question,
                answer="I couldn't retrieve an answer from the sales data due to a query error.",
                confidence="low",
                confidence_reason="SQL execution failed.",
                sql_citation=None,
                rag_citations=[],
                warnings=warnings,
            )

        sql_result = router_result.sql_result
        answer = self._synthesize_sql_answer(router_result.resolved_question, sql_result)

        if sql_result.row_count > 0:
            confidence: ConfidenceLevel = "high"
            reason = "SQL query executed successfully and returned data."
        else:
            confidence = "medium"
            reason = "SQL query executed successfully but returned no matching rows."
            warnings.append("Query returned zero rows.")

        return ValidatorResult(
            question=router_result.resolved_question,
            answer=answer,
            confidence=confidence,
            confidence_reason=reason,
            sql_citation=f"SQL query: {sql_result.sql_query}",
            rag_citations=[],
            warnings=warnings,
        )

    def _validate_rag_only(
        self, router_result: RetrievalRouterResult, warnings: list[str]
    ) -> ValidatorResult:
        if router_result.rag_result is None:
            return ValidatorResult(
                question=router_result.resolved_question,
                answer="I couldn't retrieve an answer from the documents due to a lookup error.",
                confidence="low",
                confidence_reason="RAG retrieval failed.",
                sql_citation=None,
                rag_citations=[],
                warnings=warnings,
            )

        rag_result = router_result.rag_result
        confidence, reason = self._score_rag_confidence(rag_result.citations)

        return ValidatorResult(
            question=router_result.resolved_question,
            answer=rag_result.answer,
            confidence=confidence,
            confidence_reason=reason,
            sql_citation=None,
            rag_citations=rag_result.citations,
            warnings=warnings,
        )

    def _validate_hybrid(
        self, router_result: RetrievalRouterResult, warnings: list[str]
    ) -> ValidatorResult:
        sql_result = router_result.sql_result
        rag_result = router_result.rag_result

        if sql_result is None and rag_result is None:
            return ValidatorResult(
                question=router_result.resolved_question,
                answer="I couldn't retrieve an answer from either the sales data or the documents.",
                confidence="low",
                confidence_reason="Both SQL and RAG lookups failed.",
                sql_citation=None,
                rag_citations=[],
                warnings=warnings,
            )

        sql_part = (
            self._synthesize_sql_answer(router_result.resolved_question, sql_result)
            if sql_result is not None
            else None
        )
        rag_part = rag_result.answer if rag_result is not None else None

        if sql_part is not None and rag_part is None:
            warnings.append("Document lookup did not contribute to this answer.")
        if rag_part is not None and sql_part is None:
            warnings.append("SQL lookup did not contribute to this answer.")

        answer = self._synthesize_hybrid_answer(
            router_result.resolved_question, sql_part, rag_part
        )

        sql_confidence: ConfidenceLevel | None = None
        if sql_result is not None:
            sql_confidence = "high" if sql_result.row_count > 0 else "medium"

        rag_confidence: ConfidenceLevel | None = None
        rag_reason = ""
        if rag_result is not None:
            rag_confidence, rag_reason = self._score_rag_confidence(rag_result.citations)

        confidence, reason = self._combine_confidence(sql_confidence, rag_confidence, rag_reason)

        return ValidatorResult(
            question=router_result.resolved_question,
            answer=answer,
            confidence=confidence,
            confidence_reason=reason,
            sql_citation=f"SQL query: {sql_result.sql_query}" if sql_result is not None else None,
            rag_citations=rag_result.citations if rag_result is not None else [],
            warnings=warnings,
        )

    @staticmethod
    def _score_rag_confidence(citations: list[Citation]) -> tuple[ConfidenceLevel, str]:
        """Score RAG confidence off the best citation's similarity score.

        Args:
            citations: Citations returned by RAGAgent (empty if nothing
                cleared RAGAgent's own relevance floor).

        Returns:
            (confidence level, one-sentence reason).
        """
        if not citations:
            return "low", "No relevant document content was found."

        best_score = max(c.score for c in citations)
        if best_score >= _RAG_HIGH_CONFIDENCE_SCORE:
            return "high", f"Top retrieval similarity was strong ({best_score:.2f})."
        if best_score >= _RAG_MEDIUM_CONFIDENCE_SCORE:
            return "medium", f"Top retrieval similarity was moderate ({best_score:.2f})."
        # RAGAgent already filters below 0.3, so this branch is a defensive
        # fallback rather than an expected path.
        return "low", f"Top retrieval similarity was weak ({best_score:.2f})."

    @staticmethod
    def _combine_confidence(
        sql_confidence: ConfidenceLevel | None,
        rag_confidence: ConfidenceLevel | None,
        rag_reason: str,
    ) -> tuple[ConfidenceLevel, str]:
        """Combine SQL + RAG confidence for a hybrid answer as the weaker of the two.

        A hybrid answer is only as trustworthy as its weakest contributing
        source — if one side is shaky, the combined answer shouldn't be
        reported as "high" confidence just because the other side is solid.
        """
        order: dict[ConfidenceLevel, int] = {"low": 0, "medium": 1, "high": 2}

        if sql_confidence is None:
            return rag_confidence or "low", f"RAG-only contribution. {rag_reason}".strip()
        if rag_confidence is None:
            return sql_confidence, "SQL-only contribution (document lookup failed)."

        weaker = min(sql_confidence, rag_confidence, key=lambda c: order[c])
        return weaker, f"Combined confidence limited by weaker source. {rag_reason}".strip()

    @staticmethod
    def _synthesize_sql_answer(question: str, sql_result: SQLAgentResult) -> str:
        """Turn a SQL result DataFrame into a short natural-language answer."""
        if sql_result.row_count == 0:
            return "No matching data was found in the sales database for this question."

        table_text = sql_result.result_df.to_string(index=False)
        prompt = (
            f"Original question: {question}\n\n"
            f"SQL query result ({sql_result.row_count} row(s)):\n{table_text}\n\n"
            f"Answer:"
        )
        try:
            return generate(prompt, system_instruction=_SQL_SYNTHESIS_SYSTEM_INSTRUCTION).strip()
        except LLMError as exc:
            raise ValidatorError(f"Failed to synthesize SQL answer: {exc}") from exc

    @staticmethod
    def _synthesize_hybrid_answer(
        question: str, sql_part: str | None, rag_part: str | None
    ) -> str:
        """Combine SQL + RAG partial answers into one coherent hybrid answer."""
        parts = []
        if sql_part is not None:
            parts.append(f"From internal sales data: {sql_part}")
        else:
            parts.append("From internal sales data: (lookup failed, no data available)")
        if rag_part is not None:
            parts.append(f"From Microsoft's annual reports: {rag_part}")
        else:
            parts.append("From Microsoft's annual reports: (lookup failed, no data available)")

        prompt = (
            f"Original question: {question}\n\n"
            + "\n\n".join(parts)
            + "\n\nWrite a direct, comparative answer (state the relationship "
            "between the two figures, not just each figure on its own):"
        )
        try:
            return generate(
                prompt, system_instruction=_HYBRID_SYNTHESIS_SYSTEM_INSTRUCTION
            ).strip()
        except LLMError as exc:
            raise ValidatorError(f"Failed to synthesize hybrid answer: {exc}") from exc


if __name__ == "__main__":
    # Manual smoke test: python -m agents.validator
    # First true end-to-end run: Planner -> RetrievalRouter -> Validator.
    from agents.planner import Planner
    from agents.retrieval_router import RetrievalRouter

    planner = Planner()
    router = RetrievalRouter()
    validator = Validator()

    questions = [
        "What was total sales in the West region?",
        "What did Microsoft say about their AI strategy?",
        "How does our total sales compare to Microsoft's total revenue?",
    ]

    for question in questions:
        print(f"\n{'=' * 80}")
        print(f"Question: {question}")

        try:
            planned = planner.classify(question)
            routed = router.route(planned)
            result = validator.validate(routed)
        except (PlannerError, RetrievalRouterError, ValidatorError) as exc:
            # Most commonly a Gemini free-tier rate limit (429) when running
            # several questions back-to-back — each question can involve 2-5
            # LLM calls (classify, SQL generation, SQL synthesis, RAG
            # synthesis), so a handful of questions in one run can exceed a
            # 5-requests-per-minute free-tier quota. Not a pipeline bug; if
            # you see repeated 429s, either space out questions further or
            # check your Gemini plan's rate limit.
            print(f"FAILED: {exc}")
            continue

        print(f"Route: {result.confidence} confidence ({result.confidence_reason})")
        print(f"\nAnswer:\n{result.answer}")
        if result.sql_citation:
            print(f"\nSQL citation: {result.sql_citation}")
        if result.rag_citations:
            print("\nRAG citations:")
            for c in result.rag_citations:
                print(f"  - {c.source_document} | \"{c.section_title}\" | score={c.score:.3f}")
        if result.warnings:
            print(f"\nWarnings: {result.warnings}")

        time.sleep(_SMOKE_TEST_DELAY_SECONDS)
