"""Enterprise Knowledge Assistant — CLI entry point.

Interactive loop: ask a question, get a routed/validated/cited answer,
ask a follow-up, repeat. Conversation history persists for the lifetime
of the session (held by the `AssistantPipeline`'s Planner memory), so
follow-ups like "what about in 2023?" resolve correctly across turns —
exiting and restarting the app starts a fresh, empty history, per the
scoped (session-only, non-persistent) design.

All wiring (Planner -> RetrievalRouter -> Validator) lives in
`pipeline.py`, shared with the Streamlit UI (`streamlit_app.py`).

Usage:
    python app.py
"""

from __future__ import annotations

import sys

from agents.validator import ValidatorResult
from pipeline import AssistantPipeline, PipelineError, PipelineSetupError, build_shared_components
from utils.logger import get_logger

logger = get_logger(__name__)

_EXIT_COMMANDS = {"exit", "quit", "q"}

_WELCOME_BANNER = """\
================================================================================
Enterprise Knowledge Assistant
================================================================================
Ask about internal sales data (2014-2017), Microsoft's annual reports (FY2022-2024),
or questions comparing the two. Follow-up questions ("what about in the
East?") are resolved using this session's conversation history.

Each answer involves 2-6 LLM calls (routing, SQL generation, synthesis,
claim verification), so a question typically takes a few seconds.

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
        print("\nSources (documents)  [* = cited in the answer]:")
        for c in result.rag_citations:
            marker = "*" if c.cited else " "
            pages = f"p. {c.start_page}" if c.start_page == c.end_page else f"pp. {c.start_page}-{c.end_page}"
            year = f"FY{c.fiscal_year} " if c.fiscal_year else ""
            print(f"  [{c.number}]{marker} {year}{c.source_document} | \"{c.section_title}\" | {pages}")

    grounding = result.grounding
    if grounding is not None and (grounding.claims or grounding.numbers_checked):
        parts = []
        if grounding.claims:
            supported = sum(1 for c in grounding.claims if c.verdict == "supported")
            parts.append(f"{supported}/{len(grounding.claims)} claims verified")
        if grounding.numbers_checked:
            traced = len(grounding.numbers_checked) - len(grounding.unsupported_numbers)
            parts.append(f"{traced}/{len(grounding.numbers_checked)} figures traced to evidence")
        print(f"\nVerification: {', '.join(parts)}")
    if result.confidence_factors:
        print("Why this confidence:")
        for factor in result.confidence_factors:
            print(f"  - {factor}")
    if result.warnings:
        print("\nNote:")
        for w in result.warnings:
            print(f"  - {w}")


def _make_stdout_unicode_safe() -> None:
    """Never crash on characters the console can't encode.

    LLM answers often contain typographic Unicode (narrow no-break spaces,
    en dashes, curly quotes). On Windows, a redirected/piped stdout uses the
    legacy cp1252 code page, where printing those raises UnicodeEncodeError.
    Unencodable characters are replaced instead.
    """
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")


def run() -> None:
    """Run the interactive question-answer loop until the user exits."""
    _make_stdout_unicode_safe()
    print(_WELCOME_BANNER)
    print("Loading agents (this can take a moment the first time)...")

    # Built once, shared across the whole session: this is what lets a
    # follow-up question resolve against everything asked earlier, and
    # avoids reloading the embedding model / vector store / DuckDB
    # connection on every single question.
    try:
        pipeline = AssistantPipeline.from_components(build_shared_components())
    except PipelineSetupError as exc:
        print(f"\nCould not start: {exc}")
        return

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
            answered = pipeline.ask(question)
        except PipelineError as exc:
            # A failure here shouldn't end the session — the user should
            # be able to just try a different question. Most commonly a
            # transient LLM/API issue (see llm/llm.py's retry logic) or a
            # genuinely unanswerable question.
            logger.warning("Failed to answer question %r: %s", question, exc)
            print(f"\nSorry, I couldn't answer that: {exc}")
            continue

        planned = answered.planner_result
        if planned.resolved_question != planned.original_question:
            print(f"(Resolved to: {planned.resolved_question})")

        _print_result(answered.validator_result)
        print()  # blank line before the next prompt


if __name__ == "__main__":
    run()
