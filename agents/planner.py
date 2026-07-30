"""Planner agent — routes questions and resolves conversational follow-ups.

Prompt-based (few-shot) classifier only. It does NOT answer questions —
it decides which downstream agent(s) should, and rewrites the question
into a fully self-contained form first if it depends on prior turns
(e.g. "what about 2023?" -> "What was Microsoft's total revenue in 2023?").

Routing categories:
    "sql"    — answerable purely from the structured Superstore data.
    "rag"    — answerable purely from the MSFT annual report documents.
    "hybrid" — requires combining both (e.g. "compare our sales growth
               to Microsoft's revenue growth over the same period").

The Retrieval Router (a fixed rule, not learned) and Validator (merge +
heuristic confidence) are separate, not-yet-built components — this
module's only job is classify + resolve, per the scoped architecture.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

from llm.llm import LLMError, generate
from memory.conversation_memory import ConversationMemory
from utils.logger import get_logger

logger = get_logger(__name__)

RouteType = Literal["sql", "rag", "hybrid"]
_VALID_ROUTES = {"sql", "rag", "hybrid"}

_SYSTEM_INSTRUCTION = """\
You are a routing classifier for an enterprise knowledge assistant. The \
assistant has access to two data sources:

1. STRUCTURED (SQL): A retail sales database (Superstore) with orders, \
customers, products, categories, sales, profit, region, and state — \
covering the company's own retail sales performance.
2. DOCUMENTS (RAG): Microsoft's annual reports (10-K filings) for fiscal \
years 2022, 2023, and 2024 — covering Microsoft's revenue, net income, \
business segments, risk factors, and strategy.

Given a user question and (optionally) recent conversation history, do \
two things:

1. RESOLVE: If the question depends on prior conversation turns (uses \
pronouns like "it"/"that", or is an elliptical follow-up like "what \
about 2023?"), rewrite it into a fully self-contained question using \
the conversation history. If the question is already self-contained, \
copy it unchanged.
2. ROUTE: Classify the RESOLVED question into exactly one of:
   - "sql": answerable purely from the Superstore retail sales data.
   - "rag": answerable purely from Microsoft's annual reports.
   - "hybrid": requires combining both sources (e.g. comparing "our" \
sales figures to Microsoft's figures).
3. DECOMPOSE (hybrid only): If route is "hybrid", split the resolved \
question into two independent, self-contained sub-questions:
   - "sql_subquestion": the part answerable purely from the Superstore \
data alone, phrased as a standalone question with NO mention of \
Microsoft or anything outside the sales database.
   - "rag_subquestion": the part answerable purely from Microsoft's \
annual reports alone, phrased as a standalone question with NO mention \
of "our"/internal sales data.
   Each sub-question must be answerable in complete isolation by a \
system that only has access to its one data source — do not reference \
the other source or the comparison itself inside either sub-question. \
For "sql"/"rag" routes, omit sql_subquestion/rag_subquestion entirely.

Respond with ONLY a JSON object, no markdown fences, no explanation \
outside the JSON. For "sql"/"rag" routes use this shape:
{"resolved_question": "...", "route": "sql" | "rag", "reasoning": "..."}
For "hybrid" routes, also include the two sub-questions:
{"resolved_question": "...", "route": "hybrid", "reasoning": "...", \
"sql_subquestion": "...", "rag_subquestion": "..."}

The "reasoning" field should be one short sentence.
"""

_FEW_SHOT_EXAMPLES = """\
Example 1:
Question: "What are our total sales by region?"
Conversation history: (none)
Output: {"resolved_question": "What are our total sales by region?", \
"route": "sql", "reasoning": "Purely about internal Superstore sales data."}

Example 2:
Question: "What did Microsoft say about their AI strategy in the latest report?"
Conversation history: (none)
Output: {"resolved_question": "What did Microsoft say about their AI \
strategy in the latest report?", "route": "rag", "reasoning": "Requires \
Microsoft's annual report content."}

Example 3 (hybrid — note the decomposition):
Question: "How does our profit margin compare to Microsoft's?"
Conversation history: (none)
Output: {"resolved_question": "How does our profit margin compare to \
Microsoft's profit margin?", "route": "hybrid", "reasoning": "Needs our \
SQL profit margin and Microsoft's reported margin.", "sql_subquestion": \
"What is our profit margin?", "rag_subquestion": "What is Microsoft's \
profit margin?"}

Example 3b (hybrid — another decomposition example):
Question: "How does our total sales compare to Microsoft's total revenue?"
Conversation history: (none)
Output: {"resolved_question": "How does our total sales compare to \
Microsoft's total revenue?", "route": "hybrid", "reasoning": "Needs our \
SQL total sales and Microsoft's reported total revenue.", \
"sql_subquestion": "What is our total sales?", "rag_subquestion": \
"What is Microsoft's total revenue?"}

Example 4 (follow-up resolution):
Question: "What about in the East region?"
Conversation history:
1. User asked: "What was total sales in the West region?" (routed: sql)
Output: {"resolved_question": "What was total sales in the East \
region?", "route": "sql", "reasoning": "Follow-up to a prior SQL \
question, same data source."}
"""


class PlannerError(Exception):
    """Raised when the Planner fails to classify/resolve a question."""


@dataclass
class PlannerResult:
    """Result of routing one question.

    Attributes:
        original_question: The question exactly as the user typed it.
        resolved_question: Self-contained version of the question, with
            any conversational references resolved.
        route: One of "sql", "rag", "hybrid".
        reasoning: Short LLM-provided rationale, useful for debugging.
        sql_subquestion: For "hybrid" routes, the SQL-answerable portion
            of the question, decomposed into a standalone question with
            no reference to the other source. None for "sql"/"rag"
            routes (the resolved_question is already fully scoped to
            one source in those cases).
        rag_subquestion: For "hybrid" routes, the RAG-answerable portion
            of the question, decomposed the same way. None for
            "sql"/"rag" routes.
    """

    original_question: str
    resolved_question: str
    route: RouteType
    reasoning: str
    sql_subquestion: str | None = None
    rag_subquestion: str | None = None


class Planner:
    """Classifies questions into SQL/RAG/Hybrid and resolves follow-ups.

    Args:
        conversation_memory: Injected `ConversationMemory`, mainly for
            testing. Defaults to a fresh instance, meaning a new
            `Planner()` starts with no conversation history.
    """

    def __init__(self, conversation_memory: ConversationMemory | None = None) -> None:
        self.conversation_memory = conversation_memory or ConversationMemory()

    def classify(self, question: str) -> PlannerResult:
        """Resolve references and classify a question's route.

        Args:
            question: The user's raw question.

        Returns:
            A `PlannerResult`. The turn is automatically recorded into
            `self.conversation_memory` so subsequent calls can resolve
            follow-ups against it.

        Raises:
            PlannerError: If the LLM response can't be parsed into a
                valid route, or the LLM call itself fails.
        """
        history_context = self.conversation_memory.as_prompt_context()
        history_block = (
            f"Conversation history:\n{history_context}"
            if history_context
            else "Conversation history: (none)"
        )

        prompt = (
            f"{_FEW_SHOT_EXAMPLES}\n"
            f"Now classify this one:\n"
            f'Question: "{question}"\n'
            f"{history_block}\n"
            f"Output:"
        )

        try:
            raw_response = generate(prompt, system_instruction=_SYSTEM_INSTRUCTION)
        except LLMError as exc:
            raise PlannerError(f"LLM call failed during planning: {exc}") from exc

        parsed = self._parse_response(raw_response, question)

        self.conversation_memory.add_turn(
            original_question=question,
            resolved_question=parsed.resolved_question,
            route=parsed.route,
        )
        return parsed

    @staticmethod
    def _parse_response(raw_response: str, original_question: str) -> PlannerResult:
        """Parse and validate the LLM's JSON routing response.

        Args:
            raw_response: Raw LLM output, expected to be JSON (markdown
                fences are stripped defensively in case the model adds
                them despite instructions not to).
            original_question: The original user question, for the
                returned `PlannerResult` and for error messages.

        Returns:
            A validated `PlannerResult`.

        Raises:
            PlannerError: If the response isn't valid JSON, is missing
                required fields, or has an invalid route value.
        """
        cleaned = raw_response.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:]
            cleaned = cleaned.strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise PlannerError(
                f"Planner LLM did not return valid JSON: {raw_response!r}"
            ) from exc

        missing = {"resolved_question", "route"} - data.keys()
        if missing:
            raise PlannerError(f"Planner response missing required field(s): {missing}")

        route = str(data["route"]).strip().lower()
        if route not in _VALID_ROUTES:
            raise PlannerError(
                f"Planner returned an invalid route {route!r} — must be one of {_VALID_ROUTES}."
            )

        resolved_question = str(data["resolved_question"]).strip()
        sql_subquestion: str | None = None
        rag_subquestion: str | None = None

        if route == "hybrid":
            sql_subquestion = data.get("sql_subquestion")
            rag_subquestion = data.get("rag_subquestion")
            if not sql_subquestion:
                logger.warning(
                    "Planner returned hybrid route without sql_subquestion — "
                    "falling back to the full resolved question, which may "
                    "cause the SQL agent to reject it. Question: %r",
                    original_question,
                )
                sql_subquestion = resolved_question
            if not rag_subquestion:
                logger.warning(
                    "Planner returned hybrid route without rag_subquestion — "
                    "falling back to the full resolved question. Question: %r",
                    original_question,
                )
                rag_subquestion = resolved_question
            sql_subquestion = str(sql_subquestion).strip()
            rag_subquestion = str(rag_subquestion).strip()

        return PlannerResult(
            original_question=original_question,
            resolved_question=resolved_question,
            route=route,  # type: ignore[arg-type]
            reasoning=str(data.get("reasoning", "")).strip(),
            sql_subquestion=sql_subquestion,
            rag_subquestion=rag_subquestion,
        )


if __name__ == "__main__":
    # Manual smoke test: python -m agents.planner
    # Requires a real Gemini API key configured, per llm/llm.py.
    planner = Planner()

    q1 = "What was total sales in the West region?"
    r1 = planner.classify(q1)
    print(f"Q1: {q1}")
    print(f"  -> route={r1.route} resolved={r1.resolved_question!r} reasoning={r1.reasoning!r}\n")

    q2 = "What about in the East?"
    r2 = planner.classify(q2)
    print(f"Q2: {q2}")
    print(f"  -> route={r2.route} resolved={r2.resolved_question!r} reasoning={r2.reasoning!r}\n")

    q3 = "How does that compare to Microsoft's total revenue?"
    r3 = planner.classify(q3)
    print(f"Q3: {q3}")
    print(f"  -> route={r3.route} resolved={r3.resolved_question!r} reasoning={r3.reasoning!r}")
    if r3.route == "hybrid":
        print(f"  -> sql_subquestion={r3.sql_subquestion!r}")
        print(f"  -> rag_subquestion={r3.rag_subquestion!r}")
