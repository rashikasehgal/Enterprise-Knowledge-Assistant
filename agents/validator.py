"""Validator Agent — merges SQL + RAG outputs into one final, grounded answer.

Responsibilities:
    * Natural-language synthesis for SQL results (which arrive as a table)
      and for hybrid SQL + document comparisons.
    * Grounding checks (agents/grounding.py): every figure in an answer is
      traced to the SQL result or the cited report excerpts; document
      answers optionally get LLM claim-by-claim verification; explicit
      "insufficient evidence" answers are recognised.
    * Confidence: a coarse, explainable level ("high" / "medium" / "low")
      built from those grounding signals plus reranker relevance — NOT from
      embedding similarity alone (cosine scores are high for almost any
      on-topic chunk, so they say little about whether an answer is right).
      Each answer carries the list of factors that set its level.

Confidence levels stay coarse on purpose: a numeric score would suggest a
calibrated probability that a heuristic doesn't have.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Literal

import pandas as pd

from agents.grounding import GroundingReport, check_rag_answer, unsupported_numbers
from agents.planner import PlannerError
from agents.rag_agent import Citation, RAGAgentResult, cited_source_numbers, normalize_citation_markers
from agents.retrieval_router import RetrievalRouterError, RetrievalRouterResult
from agents.sql_agent import SQLAgentResult
from config import ENABLE_LLM_VERIFICATION, SQL_MAX_ROWS_IN_PROMPT
from llm.llm import LLMError, generate
from utils.logger import get_logger

logger = get_logger(__name__)

ConfidenceLevel = Literal["high", "medium", "low"]
_ORDER: dict[str, int] = {"low": 0, "medium": 1, "high": 2}

_SMOKE_TEST_DELAY_SECONDS = 3

# Cross-encoder relevance (sigmoid, 0-1) of the best CITED chunk. Calibrated
# on the evaluation gold set: relevant evidence chunks typically score well
# above STRONG; chunks below WEAK were rarely the evidence.
_RERANK_STRONG = 0.5
_RERANK_WEAK = 0.05
# Share of LLM-verified claims judged supported (partially = half).
_GROUNDED_RATIO = 0.9
_PARTLY_GROUNDED_RATIO = 0.6

OUT_OF_SCOPE_ANSWER = (
    "I can only answer questions about our internal sales data (Superstore orders, "
    "2014–2017) and Microsoft's annual reports for fiscal years 2022–2024. This "
    "question is outside those sources, so I won't guess an answer."
)

HYBRID_PERIOD_NOTE = (
    "Periods differ: our sales data covers orders from 2014–2017, while Microsoft's "
    "figures are for fiscal years 2022–2024 (years ending June 30)."
)

_SQL_SYNTHESIS_SYSTEM_INSTRUCTION = """\
You turn a SQL query result into a short, direct natural-language answer \
to the user's original question. Use ONLY the data provided — do not add \
outside knowledge or make up figures. Quote figures exactly as they appear \
in the result (rounding to two decimals is fine). If the result is empty, \
say plainly that no matching data was found. Be concise; do not restate the \
question or the SQL query.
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
many times larger/smaller one is, or the numeric difference/ratio), and \
show the calculation briefly so it can be checked.
- The sources cover DIFFERENT PERIODS: the sales database has orders from \
2014–2017; Microsoft's reports cover fiscal years 2022–2024 (ending June \
30). Say so in one short clause — the comparison illustrates scale, not \
same-period performance.
- If the two figures are on very different scales, say so plainly as a \
caveat — it is not a meaningful benchmark between comparable businesses.
- Use ONLY the information given in both parts below; do not add outside \
knowledge or invent figures.
- If one part is missing or says no data/information was found, \
acknowledge that gap explicitly rather than glossing over it.
- The annual-report part may contain numbered source markers like [1] or \
[2]. Keep those markers, in that exact plain square-bracket form, \
attached to the facts they support; do not renumber, remove, invent, or \
reformat markers.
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
        confidence_reason: One short sentence summarising the confidence.
        sql_citation: Description of the SQL source used, if any.
        rag_citations: Document evidence shown to the LLM, numbered as in
            the answer's [n] markers, with `cited` flags for the final answer.
        warnings: Issues worth surfacing (failed lookups, unverified
            figures, period mismatch, missing evidence).
        sql_query: The executed SQL query, if SQL contributed.
        sql_result_df: The full SQL result table, if SQL contributed.
        grounding: Grounding checks on the final answer (None for
            out-of-scope answers).
        confidence_factors: Human-readable signals behind `confidence`.
        insufficient_evidence: The answer declines for lack of evidence.
    """

    question: str
    answer: str
    confidence: ConfidenceLevel
    confidence_reason: str
    sql_citation: str | None
    rag_citations: list[Citation]
    warnings: list[str]
    sql_query: str | None = None
    sql_result_df: pd.DataFrame | None = field(default=None, repr=False)
    grounding: GroundingReport | None = None
    confidence_factors: list[str] = field(default_factory=list)
    insufficient_evidence: bool = False


@dataclass
class _Assessment:
    level: ConfidenceLevel
    reason: str
    factors: list[str]


class Validator:
    """Merges RetrievalRouter output into one final, cited, grounded answer.

    Args:
        enable_llm_verification: Run the extra LLM claim-verification call
            for document-based answers (config: ENABLE_LLM_VERIFICATION).
    """

    def __init__(self, enable_llm_verification: bool = ENABLE_LLM_VERIFICATION) -> None:
        self.enable_llm_verification = enable_llm_verification

    def validate(self, router_result: RetrievalRouterResult) -> ValidatorResult:
        """Produce the final answer for a routed question.

        Raises:
            ValidatorError: If final answer synthesis fails.
        """
        warnings: list[str] = []
        if router_result.sql_error:
            warnings.append(f"SQL lookup failed: {router_result.sql_error}")
        if router_result.rag_error:
            warnings.append(f"Document lookup failed: {router_result.rag_error}")

        if router_result.route == "out_of_scope":
            return self._out_of_scope(router_result)
        if router_result.route == "sql":
            return self._validate_sql_only(router_result, warnings)
        if router_result.route == "rag":
            return self._validate_rag_only(router_result, warnings)
        return self._validate_hybrid(router_result, warnings)

    # ------------------------------------------------------------------ routes
    @staticmethod
    def _out_of_scope(router_result: RetrievalRouterResult) -> ValidatorResult:
        return ValidatorResult(
            question=router_result.resolved_question,
            answer=OUT_OF_SCOPE_ANSWER,
            confidence="high",
            confidence_reason="Outside the available data sources; no facts were asserted.",
            sql_citation=None,
            rag_citations=[],
            warnings=[],
            confidence_factors=["Planner classified the question as out of scope."],
        )

    def _validate_sql_only(self, router_result: RetrievalRouterResult, warnings: list[str]) -> ValidatorResult:
        if router_result.sql_result is None:
            return ValidatorResult(
                question=router_result.resolved_question,
                answer="I couldn't retrieve an answer from the sales data due to a query error.",
                confidence="low",
                confidence_reason="SQL execution failed.",
                sql_citation=None,
                rag_citations=[],
                warnings=warnings,
                confidence_factors=["SQL query failed to execute."],
            )

        sql_result = router_result.sql_result
        answer = self._synthesize_sql_answer(router_result.resolved_question, sql_result)
        grounding = self._check_sql_numbers(answer, sql_result)
        assessment = self._assess_sql(sql_result, grounding, warnings)

        return ValidatorResult(
            question=router_result.resolved_question,
            answer=answer,
            confidence=assessment.level,
            confidence_reason=assessment.reason,
            sql_citation=f"SQL query: {sql_result.sql_query}",
            rag_citations=[],
            warnings=warnings,
            sql_query=sql_result.sql_query,
            sql_result_df=sql_result.result_df,
            grounding=grounding,
            confidence_factors=assessment.factors,
        )

    def _validate_rag_only(self, router_result: RetrievalRouterResult, warnings: list[str]) -> ValidatorResult:
        if router_result.rag_result is None:
            return ValidatorResult(
                question=router_result.resolved_question,
                answer="I couldn't retrieve an answer from the documents due to a lookup error.",
                confidence="low",
                confidence_reason="Document retrieval failed.",
                sql_citation=None,
                rag_citations=[],
                warnings=warnings,
                confidence_factors=["Document retrieval failed."],
            )

        rag_result = router_result.rag_result
        grounding = check_rag_answer(rag_result.answer, rag_result.citations, self.enable_llm_verification)
        assessment = self._assess_rag(rag_result, grounding, warnings)

        return ValidatorResult(
            question=router_result.resolved_question,
            answer=rag_result.answer,
            confidence=assessment.level,
            confidence_reason=assessment.reason,
            sql_citation=None,
            rag_citations=rag_result.citations,
            warnings=warnings,
            grounding=grounding,
            confidence_factors=assessment.factors,
            insufficient_evidence=grounding.insufficient_evidence,
        )

    def _validate_hybrid(self, router_result: RetrievalRouterResult, warnings: list[str]) -> ValidatorResult:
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
                confidence_factors=["Both lookups failed."],
            )

        # Describe the SQL result against the SQL sub-question it actually
        # answers (e.g. "What is our total sales?"), not the comparative
        # question — otherwise the summarizer tends to complain that the
        # sales table has no Microsoft data.
        sql_part = (
            self._synthesize_sql_answer(router_result.sql_question_used or router_result.resolved_question, sql_result)
            if sql_result is not None
            else None
        )
        rag_part = rag_result.answer if rag_result is not None else None

        if sql_part is not None and rag_part is None:
            warnings.append("Document lookup did not contribute to this answer.")
        if rag_part is not None and sql_part is None:
            warnings.append("SQL lookup did not contribute to this answer.")

        answer = self._synthesize_hybrid_answer(router_result.resolved_question, sql_part, rag_part)

        # Per-side assessments: the hybrid answer is only as good as its weaker side.
        sides: list[_Assessment] = []
        side_warnings: list[str] = []
        if sql_result is not None:
            sides.append(self._assess_sql(sql_result, self._check_sql_numbers(sql_part or "", sql_result), side_warnings))
        rag_grounding: GroundingReport | None = None
        if rag_result is not None:
            rag_grounding = check_rag_answer(rag_result.answer, rag_result.citations, self.enable_llm_verification)
            sides.append(self._assess_rag(rag_result, rag_grounding, side_warnings))
        warnings.extend(side_warnings)

        # The final answer's figures — including computed ratios/differences —
        # must trace back to the SQL table or the report excerpts.
        evidence_texts = [c.text for c in rag_result.citations] if rag_result is not None else []
        table_numbers = _table_numbers(sql_result.result_df) if sql_result is not None else []
        checked, unsupported = unsupported_numbers(answer, evidence_texts, extra_numbers=table_numbers)
        final_grounding = replace(
            rag_grounding or GroundingReport(),
            numbers_checked=checked,
            unsupported_numbers=unsupported,
        )

        weakest = min(sides, key=lambda a: _ORDER[a.level])
        level: ConfidenceLevel = weakest.level
        factors = [f"SQL side: {sides[0].reason}"] if sql_result is not None else []
        if rag_result is not None:
            factors.append(f"Document side: {sides[-1].reason}")
        if unsupported:
            level = _cap(level, "medium")
            warnings.append("Figures in the combined answer not traceable to the evidence: " + ", ".join(unsupported))
            factors.append("Some figures in the combined answer could not be traced.")
        elif checked:
            factors.append("All figures in the combined answer trace to the SQL result or the reports.")
        if sql_result is not None and rag_result is not None:
            warnings.append(HYBRID_PERIOD_NOTE)

        # "cited" must describe the FINAL hybrid answer, which may keep
        # only some of the RAG sub-answer's [n] markers.
        final_cited = cited_source_numbers(answer)
        rag_citations = (
            [replace(c, cited=c.number in final_cited) for c in rag_result.citations] if rag_result is not None else []
        )

        return ValidatorResult(
            question=router_result.resolved_question,
            answer=answer,
            confidence=level,
            confidence_reason=f"Limited by the weaker source — {weakest.reason}",
            sql_citation=f"SQL query: {sql_result.sql_query}" if sql_result is not None else None,
            rag_citations=rag_citations,
            warnings=warnings,
            sql_query=sql_result.sql_query if sql_result is not None else None,
            sql_result_df=sql_result.result_df if sql_result is not None else None,
            grounding=final_grounding,
            confidence_factors=factors,
            insufficient_evidence=bool(rag_grounding and rag_grounding.insufficient_evidence and sql_result is None),
        )

    # ------------------------------------------------------------------ assessments
    @staticmethod
    def _check_sql_numbers(answer: str, sql_result: SQLAgentResult) -> GroundingReport:
        checked, unsupported = unsupported_numbers(answer, [], extra_numbers=_table_numbers(sql_result.result_df))
        return GroundingReport(numbers_checked=checked, unsupported_numbers=unsupported)

    @staticmethod
    def _assess_sql(sql_result: SQLAgentResult, grounding: GroundingReport, warnings: list[str]) -> _Assessment:
        factors = ["SQL query executed successfully against the sales database."]
        if sql_result.corrected_from:
            factors.append("The first query failed and was corrected automatically.")
        if sql_result.row_count == 0:
            warnings.append("Query returned zero rows.")
            return _Assessment("medium", "The SQL query ran but returned no matching rows.", factors + ["No rows returned."])
        factors.append(f"{sql_result.row_count} row(s) returned.")
        if grounding.unsupported_numbers:
            warnings.append("Figures in the answer not found in the SQL result: " + ", ".join(grounding.unsupported_numbers))
            return _Assessment("medium", "Some figures in the answer don't match the SQL result.", factors)
        if grounding.numbers_checked:
            factors.append("Every figure in the answer matches the SQL result.")
        return _Assessment("high", "SQL result retrieved and the answer's figures match it.", factors)

    @staticmethod
    def _assess_rag(rag_result: RAGAgentResult, grounding: GroundingReport, warnings: list[str]) -> _Assessment:
        citations = rag_result.citations
        if grounding.insufficient_evidence or not citations:
            warnings.append("The annual reports did not provide enough evidence to answer this.")
            return _Assessment(
                "low",
                "The reports didn't contain enough evidence; no answer was asserted.",
                ["Answer abstained: insufficient evidence in the retrieved excerpts."],
            )

        factors: list[str] = []
        level: ConfidenceLevel = "high"

        cited = [c for c in citations if c.cited]
        if not cited:
            level = _cap(level, "low")
            factors.append("The answer does not cite any source.")
        coverage = grounding.citation_coverage
        if coverage is not None:
            factors.append(f"{coverage:.0%} of factual sentences carry a citation.")
            if coverage < 0.5:
                level = _cap(level, "medium")

        rerank_scores = [c.rerank_score for c in (cited or citations) if c.rerank_score is not None]
        if rerank_scores:
            best = max(rerank_scores)
            if best >= _RERANK_STRONG:
                factors.append(f"Strong reranker relevance for the cited evidence ({best:.2f}).")
            elif best >= _RERANK_WEAK:
                factors.append(f"Moderate reranker relevance for the cited evidence ({best:.2f}).")
                level = _cap(level, "medium")
            else:
                factors.append(f"Weak reranker relevance for the cited evidence ({best:.2f}).")
                level = _cap(level, "low")
        else:
            factors.append("Reranker off: relevance is judged by claim verification and figure tracing, not by retrieval similarity.")

        if grounding.unsupported_numbers:
            level = _cap(level, "medium")
            warnings.append("Figures not found in the cited excerpts: " + ", ".join(grounding.unsupported_numbers))
            factors.append(f"{len(grounding.unsupported_numbers)} figure(s) not traceable to the cited excerpts.")
        elif grounding.numbers_checked:
            factors.append(f"All {len(grounding.numbers_checked)} figure(s) trace to the cited excerpts.")

        ratio = grounding.supported_ratio
        if grounding.llm_verified and ratio is not None:
            unsupported_claims = [c for c in grounding.claims if c.verdict == "unsupported"]
            factors.append(f"Claim verification: {ratio:.0%} of {len(grounding.claims)} claim(s) supported.")
            if ratio < _PARTLY_GROUNDED_RATIO:
                level = _cap(level, "low")
            elif ratio < _GROUNDED_RATIO:
                level = _cap(level, "medium")
            if unsupported_claims:
                warnings.append(
                    "Claims the verifier could not find in the sources: "
                    + "; ".join(c.claim for c in unsupported_claims[:3])
                )
        else:
            factors.append("LLM claim verification not run; confidence capped at medium.")
            level = _cap(level, "medium")

        if grounding.partial_answer:
            level = _cap(level, "medium")
            warnings.append("Only part of the question could be answered from the reports.")
            factors.append("The answer states that part of the requested information is missing.")

        reasons = {
            "high": "Answer is backed by cited, verified evidence from the reports.",
            "medium": "Answer is supported by the reports, but some checks were weaker or incomplete.",
            "low": "Weak or unverified support in the retrieved report excerpts.",
        }
        return _Assessment(level, reasons[level], factors)

    # ------------------------------------------------------------------ synthesis
    @staticmethod
    def _synthesize_sql_answer(question: str, sql_result: SQLAgentResult) -> str:
        """Turn a SQL result DataFrame into a short natural-language answer."""
        if sql_result.row_count == 0:
            return "No matching data was found in the sales database for this question."

        # Cap the rows the LLM sees so a broad query (e.g. "list all
        # orders") can't blow past the model's token limits.
        shown_df = sql_result.result_df.head(SQL_MAX_ROWS_IN_PROMPT)
        table_text = shown_df.to_string(index=False)
        truncation_note = (
            f"\n(Showing the first {len(shown_df)} of {sql_result.row_count} rows; "
            "say so if it matters for the answer.)"
            if sql_result.row_count > len(shown_df)
            else ""
        )
        prompt = (
            f"Original question: {question}\n\n"
            f"SQL query result ({sql_result.row_count} row(s)):\n{table_text}{truncation_note}\n\n"
            f"Answer:"
        )
        try:
            return generate(prompt, system_instruction=_SQL_SYNTHESIS_SYSTEM_INSTRUCTION).strip()
        except LLMError as exc:
            raise ValidatorError(f"Failed to synthesize SQL answer: {exc}") from exc

    @staticmethod
    def _synthesize_hybrid_answer(question: str, sql_part: str | None, rag_part: str | None) -> str:
        """Combine SQL + RAG partial answers into one coherent hybrid answer."""
        parts = [
            f"From internal sales data: {sql_part}" if sql_part is not None
            else "From internal sales data: (lookup failed, no data available)",
            f"From Microsoft's annual reports: {rag_part}" if rag_part is not None
            else "From Microsoft's annual reports: (lookup failed, no data available)",
        ]
        prompt = (
            f"Original question: {question}\n\n"
            + "\n\n".join(parts)
            + "\n\nWrite a direct, comparative answer (state the relationship "
            "between the two figures, not just each figure on its own):"
        )
        try:
            return normalize_citation_markers(
                generate(prompt, system_instruction=_HYBRID_SYNTHESIS_SYSTEM_INSTRUCTION).strip()
            )
        except LLMError as exc:
            raise ValidatorError(f"Failed to synthesize hybrid answer: {exc}") from exc


def _cap(level: ConfidenceLevel, ceiling: ConfidenceLevel) -> ConfidenceLevel:
    return level if _ORDER[level] <= _ORDER[ceiling] else ceiling


def _table_numbers(df: pd.DataFrame) -> list[float]:
    """All numeric cells of a (capped) result table, for tracing figures in answers."""
    values: list[float] = []
    for column in df.columns:
        series = df[column].head(500)
        if pd.api.types.is_numeric_dtype(series):
            values.extend(float(v) for v in series.dropna())
    return values


if __name__ == "__main__":
    # Manual smoke test: python -m agents.validator   (needs GROQ_API_KEY)
    from agents.planner import Planner
    from pipeline import build_shared_components

    components = build_shared_components()
    planner = Planner()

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
            routed = components.router.route(planned)
            result = components.validator.validate(routed)
        except (PlannerError, RetrievalRouterError, ValidatorError) as exc:
            print(f"FAILED: {exc}")
            continue

        print(f"Confidence: {result.confidence} ({result.confidence_reason})")
        print(f"\nAnswer:\n{result.answer}")
        for factor in result.confidence_factors:
            print(f"  - {factor}")
        if result.warnings:
            print(f"\nWarnings: {result.warnings}")
        time.sleep(_SMOKE_TEST_DELAY_SECONDS)
