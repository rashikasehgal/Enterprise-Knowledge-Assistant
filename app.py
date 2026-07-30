"""Enterprise Knowledge Assistant — CLI entry point.

Interactive loop: ask a question, get a routed/validated/cited answer,
ask a follow-up, repeat. Conversation history persists for the lifetime
of the session (held by the single `Planner` instance's
`ConversationMemory`), so follow-ups like "what about in 2023?" resolve
correctly across turns — exiting and restarting the app starts a fresh,
empty history, per the scoped (session-only, non-persistent) design.

Wires together every module built so far:
    Planner -> RetrievalRouter -> Validator

Usage:
    python app.py
"""

from __future__ import annotations

from agents.planner import Planner, PlannerError
from agents.rag_agent import RAGAgent
from agents.retrieval_router import RetrievalRouter, RetrievalRouterError
from agents.sql_agent import SQLAgent
from agents.validator import Validator, ValidatorError, ValidatorResult
from utils.logger import get_logger

logger = get_logger(__name__)

_EXIT_COMMANDS = {"exit", "quit", "q"}

_WELCOME_BANNER = """\
================================================================================
Enterprise Knowledge Assistant
================================================================================
Ask about internal sales data, Microsoft's annual reports (FY2022-2024),
or questions comparing the two. Follow-up questions ("what about in the
East?") are resolved using this session's conversation history.

Note: each answer can involve several LLM calls, paced to stay under the
API rate limit — a single question may take anywhere from a few seconds
to ~30-40s, longer for hybrid questions.

Type 'exit', 'quit', or 'q' to stop.
================================================================================
"""


def _print_result(result: ValidatorResult) -> None:
    """Print a ValidatorResult in a readable CLI format.

    Args:
        result: The final validated answer to display.
    """
    print(f"\n[{result.confidence.upper()} CONFIDENCE] {result.confidence_reason}")
    print(f"\n{result.answer}")

    if result.sql_citation:
        print(f"\nSource (SQL): {result.sql_citation}")
    if result.rag_citations:
        print("\nSources (documents):")
        for c in result.rag_citations:
            print(
                f"  - {c.source_document} | \"{c.section_title}\" | "
                f"pages {c.start_page}-{c.end_page} | score={c.score:.2f}"
            )
    if result.warnings:
        print("\nNote:")
        for w in result.warnings:
            print(f"  - {w}")


def run() -> None:
    """Run the interactive question-answer loop until the user exits."""
    print(_WELCOME_BANNER)
    print("Loading agents (this can take a moment the first time)...")

    # Built once, shared across the whole session: this is what lets a
    # follow-up question resolve against everything asked earlier, and
    # avoids reloading the embedding model / vector store / DuckDB
    # connection on every single question.
    planner = Planner()
    router = RetrievalRouter(sql_agent=SQLAgent(), rag_agent=RAGAgent())
    validator = Validator()

    print("Ready.\n")

    while True:
        try:
            question = input("Ask a question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break

        if not question:
            continue
        if question.lower() in _EXIT_COMMANDS:
            print("Goodbye.")
            break

        try:
            planned = planner.classify(question)
            if planned.resolved_question != planned.original_question:
                print(f"(Resolved to: {planned.resolved_question})")

            routed = router.route(planned)
            result = validator.validate(routed)
        except (PlannerError, RetrievalRouterError, ValidatorError) as exc:
            # A failure here shouldn't end the session — the user should
            # be able to just try a different question. Most commonly a
            # transient LLM/API issue (see llm/llm.py's retry+throttle
            # logic) or a genuinely unanswerable question.
            logger.warning("Failed to answer question %r: %s", question, exc)
            print(f"\nSorry, I couldn't answer that: {exc}")
            continue

        _print_result(result)
        print()  # blank line before the next prompt


if __name__ == "__main__":
    run()
