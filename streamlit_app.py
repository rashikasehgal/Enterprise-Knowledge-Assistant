"""Streamlit chat UI for the Enterprise Knowledge Assistant.

Run from the project root:
    streamlit run streamlit_app.py

Uses the same `pipeline.AssistantPipeline` as the CLI (`app.py`):
    - Heavy components (embedding model, FAISS index, read-only DuckDB,
      agents, LLM client) are built once per server process via
      `st.cache_resource` and shared by every browser session.
    - Each browser session gets its own `AssistantPipeline` (and therefore
      its own conversation memory) in `st.session_state`, so follow-up
      questions resolve per user, never across users.

For every answer the UI shows the route (SQL / RAG / Hybrid), the
confidence level and reason, numbered document evidence matching the
answer's [n] markers, the generated SQL with its result table, and an
optional pipeline/debug view (planner decision, timings, LLM usage,
retrieval scores).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import ENABLE_LLM_VERIFICATION, ENABLE_RERANKER, LLM_MODEL_NAME, SUPERSTORE_TABLE_NAME
from pipeline import (
    AssistantPipeline,
    PipelineError,
    PipelineResult,
    PipelineSetupError,
    SharedComponents,
    build_shared_components,
)

st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon=":material/insights:",
    layout="wide",
)

_ROUTE_BADGES = {
    "sql": ("SQL", "blue", ":material/database:"),
    "rag": ("RAG", "violet", ":material/description:"),
    "hybrid": ("Hybrid SQL + RAG", "orange", ":material/merge:"),
    "out_of_scope": ("Out of scope", "gray", ":material/block:"),
}
_CONFIDENCE_COLORS = {"high": "green", "medium": "orange", "low": "red"}
_VERDICT_ICONS = {"supported": "✅", "partially_supported": "🟡", "unsupported": "❌"}

_EXAMPLE_QUESTIONS = [
    "What are our total sales by region?",
    "How much did Microsoft spend on research and development in fiscal year 2024?",
    "How did Microsoft's total revenue change from fiscal year 2022 to 2024?",
    "What did Microsoft say about its AI strategy?",
    "How does our total sales compare to Microsoft's total revenue?",
    "What is Apple's revenue this year?",
]


# ---------------------------------------------------------------------------
# Shared resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading data stores, embedding model and LLM client...")
def get_shared_components() -> SharedComponents:
    """Built once per server process; exceptions are not cached, so a fixed
    setup (e.g. a rebuilt index) is picked up on the next rerun."""
    return build_shared_components()


@st.cache_data(show_spinner=False)
def get_data_overview() -> dict:
    """Small summary of both data sources for the sidebar."""
    components = get_shared_components()
    stats = components.db_manager.execute_query(
        f"SELECT COUNT(*) AS row_count, MIN(order_date) AS first_order, "
        f"MAX(order_date) AS last_order FROM {SUPERSTORE_TABLE_NAME}"
    ).iloc[0]
    return {
        "row_count": int(stats["row_count"]),
        "first_order": pd.Timestamp(stats["first_order"]).date().isoformat(),
        "last_order": pd.Timestamp(stats["last_order"]).date().isoformat(),
        "documents": components.vector_store.document_chunk_counts(),
        "chunk_count": len(components.vector_store),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def md(text: str) -> str:
    """Escape '$' so currency figures aren't rendered as LaTeX math by st.markdown."""
    return text.replace("$", "\\$")


def _set_pending_question(question: str) -> None:
    st.session_state.pending_question = question


def _clear_conversation() -> None:
    st.session_state.messages = []
    if "pipeline" in st.session_state:
        st.session_state.pipeline.reset_conversation()


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def render_answer(result: PipelineResult, show_debug: bool, key: str) -> None:
    """Render one assistant answer with route, confidence, grounding, evidence and SQL."""
    planned = result.planner_result
    validated = result.validator_result
    grounding = validated.grounding

    route_label, route_color, route_icon = _ROUTE_BADGES.get(
        planned.route, (planned.route.upper(), "gray", ":material/help:")
    )
    confidence_color = _CONFIDENCE_COLORS.get(validated.confidence, "gray")
    badges = [
        f":{route_color}-badge[{route_icon} {route_label}]",
        f":{confidence_color}-badge[:material/verified: {validated.confidence.capitalize()} confidence]",
    ]
    if grounding is not None and grounding.llm_verified and grounding.claims:
        supported = sum(1 for c in grounding.claims if c.verdict == "supported")
        color = "green" if supported == len(grounding.claims) else "orange"
        badges.append(f":{color}-badge[:material/fact_check: {supported}/{len(grounding.claims)} claims verified]")
    if grounding is not None and grounding.numbers_checked:
        traced = len(grounding.numbers_checked) - len(grounding.unsupported_numbers)
        color = "green" if not grounding.unsupported_numbers else "orange"
        badges.append(f":{color}-badge[:material/pin: {traced}/{len(grounding.numbers_checked)} figures traced]")
    if validated.rag_citations:
        cited_count = sum(1 for c in validated.rag_citations if c.cited)
        badges.append(f":gray-badge[:material/format_quote: {cited_count} of {len(validated.rag_citations)} sources cited]")
    if validated.sql_query:
        badges.append(":gray-badge[:material/table: SQL result attached]")
    st.markdown(" ".join(badges))

    if planned.resolved_question != planned.original_question:
        st.caption(f"Interpreted as: {md(planned.resolved_question)}")

    if validated.insufficient_evidence:
        st.info(md(validated.answer), icon=":material/search_off:")
    else:
        st.markdown(md(validated.answer))

    with st.expander(f"Why {validated.confidence} confidence? — {md(validated.confidence_reason)}", icon=":material/help:"):
        for factor in validated.confidence_factors:
            st.markdown(f"- {md(factor)}")

    for warning in validated.warnings:
        st.warning(md(warning), icon=":material/warning:")

    tab_names: list[str] = []
    if validated.rag_citations:
        tab_names.append(f"Evidence ({len(validated.rag_citations)})")
    if grounding is not None and (grounding.claims or grounding.numbers_checked):
        tab_names.append("Verification")
    if validated.sql_query:
        tab_names.append("SQL")
    if show_debug:
        tab_names.append("Pipeline")
    if not tab_names:
        return

    tabs = dict(zip(tab_names, st.tabs(tab_names)))
    for name, tab in tabs.items():
        with tab:
            if name.startswith("Evidence"):
                _render_evidence(result)
            elif name == "Verification":
                _render_verification(result, key)
            elif name == "SQL":
                _render_sql(result, key)
            else:
                _render_pipeline(result, key)


def _pages(start: int, end: int) -> str:
    return f"p. {start}" if start == end else f"pp. {start}–{end}"


def _render_evidence(result: PipelineResult) -> None:
    validated = result.validator_result
    routed = result.router_result
    if routed.rag_question_used and result.route == "hybrid":
        st.caption(f"Question sent to document search: {md(routed.rag_question_used)}")
    retrieval = routed.rag_result.retrieval if routed.rag_result is not None else None
    if retrieval is not None:
        st.caption(f"Retrieval: hybrid BM25 + dense (RRF), {md(retrieval.strategy)}.")
    for citation in validated.rag_citations:
        status = "cited in answer" if citation.cited else "retrieved, not cited"
        year = f"FY{citation.fiscal_year} · " if citation.fiscal_year else ""
        relevance = (
            f"rerank {citation.rerank_score:.2f}" if citation.rerank_score is not None
            else f"similarity {citation.score:.2f}"
        )
        label = (
            f"**[{citation.number}]** {year}{md(citation.source_document)} · "
            f"{md(citation.section_title)} · {_pages(citation.start_page, citation.end_page)} · "
            f"{relevance} · *{status}*"
        )
        with st.expander(label, icon=":material/check_circle:" if citation.cited else ":material/radio_button_unchecked:"):
            st.caption(f"Chunk {citation.chunk_id}")
            st.code(citation.text, language=None, wrap_lines=True)


def _render_verification(result: PipelineResult, key: str) -> None:
    grounding = result.validator_result.grounding
    if grounding is None:
        return
    if grounding.claims:
        st.markdown("**Claim-by-claim check against the cited sources** (LLM verifier)")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Verdict": f"{_VERDICT_ICONS.get(c.verdict, '')} {c.verdict.replace('_', ' ')}",
                        "Claim": c.claim,
                        "Sources": ", ".join(f"[{n}]" for n in c.sources) or "-",
                        "Explanation": c.explanation,
                    }
                    for c in grounding.claims
                ]
            ),
            hide_index=True,
            width="stretch",
            key=f"claims_{key}",
        )
    elif result.route in ("rag", "hybrid"):
        st.caption("LLM claim verification was not run (disabled or unavailable).")
    if grounding.numbers_checked:
        st.markdown("**Figures in the answer traced to the evidence** (deterministic check)")
        unsupported = set(grounding.unsupported_numbers)
        st.dataframe(
            pd.DataFrame(
                [
                    {"Figure": n, "Traced to evidence": "❌ not found" if n in unsupported else "✅ yes"}
                    for n in grounding.numbers_checked
                ]
            ),
            hide_index=True,
            width="stretch",
            key=f"numbers_{key}",
        )
    if grounding.citation_coverage is not None:
        st.caption(f"{grounding.citation_coverage:.0%} of factual sentences carry a citation.")


def _render_sql(result: PipelineResult, key: str) -> None:
    validated = result.validator_result
    routed = result.router_result
    if routed.sql_question_used:
        st.caption(f"Question sent to the SQL agent: {md(routed.sql_question_used)}")
    st.code(validated.sql_query or "", language="sql")
    sql_result = routed.sql_result
    if sql_result is not None and sql_result.corrected_from:
        with st.expander("The first query failed and was corrected automatically", icon=":material/build:"):
            st.code(sql_result.corrected_from, language="sql")
            st.caption(f"DuckDB error: {md(sql_result.correction_error or '')}")
    df = validated.sql_result_df
    if df is not None:
        st.dataframe(df, hide_index=True, width="stretch", key=f"sql_df_{key}")
        st.caption(f"{len(df)} row(s) returned from `{SUPERSTORE_TABLE_NAME}`.")


def _render_pipeline(result: PipelineResult, key: str) -> None:
    planned = result.planner_result
    routed = result.router_result

    col1, col2, col3 = st.columns(3)
    col1.metric("Total time", f"{result.total_seconds:.1f}s")
    col2.metric("LLM calls", result.llm_usage.calls)
    col3.metric("LLM tokens", f"{result.llm_usage.total_tokens:,}")

    st.markdown("**Planner decision**")
    planner_rows = [
        ("Route", planned.route),
        ("Reasoning", planned.reasoning or "-"),
        ("Original question", planned.original_question),
        ("Resolved question", planned.resolved_question),
        ("Fiscal years (planner)", ", ".join(map(str, planned.fiscal_years)) or "-"),
    ]
    if planned.route == "hybrid":
        planner_rows += [
            ("SQL sub-question", planned.sql_subquestion or "-"),
            ("RAG sub-question", planned.rag_subquestion or "-"),
        ]
    st.dataframe(pd.DataFrame(planner_rows, columns=["Field", "Value"]), hide_index=True, width="stretch", key=f"planner_{key}")

    st.markdown("**Steps**")
    st.dataframe(
        pd.DataFrame([(s.name, round(s.seconds, 2)) for s in result.steps], columns=["Step", "Seconds"]),
        hide_index=True,
        width="stretch",
        key=f"steps_{key}",
    )

    rag_result = routed.rag_result
    if rag_result is not None and rag_result.retrieved_chunks:
        retrieval = rag_result.retrieval
        if retrieval is not None:
            stages = ", ".join(f"{name}: {count}" for name, count in retrieval.stage_counts.items())
            st.markdown(
                f"**Retrieval** — {md(retrieval.strategy)}; fiscal years used: "
                f"{', '.join(map(str, retrieval.fiscal_years)) or 'all'}; candidates ({stages}); "
                f"{retrieval.seconds:.2f}s"
            )
        else:
            st.markdown("**Retrieved chunks (dense FAISS search)**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Rank": rank,
                        "Chunk": chunk.chunk_id,
                        "FY": chunk.fiscal_year,
                        "Section": chunk.section_title,
                        "Pages": f"{chunk.start_page}-{chunk.end_page}",
                        "Dense cosine": round(chunk.score, 3),
                        "BM25": None if chunk.bm25_score is None else round(chunk.bm25_score, 2),
                        "RRF": None if chunk.rrf_score is None else round(chunk.rrf_score, 4),
                        "Rerank": None if chunk.rerank_score is None else round(chunk.rerank_score, 3),
                    }
                    for rank, chunk in enumerate(rag_result.retrieved_chunks, start=1)
                ]
            ),
            hide_index=True,
            width="stretch",
            key=f"chunks_{key}",
        )

    if routed.sql_error:
        st.error(f"SQL agent error: {md(routed.sql_error)}")
    if routed.rag_error:
        st.error(f"RAG agent error: {md(routed.rag_error)}")


def _render_assistant_body(message: dict, show_debug: bool, index: int) -> None:
    if message.get("result") is not None:
        render_answer(message["result"], show_debug, key=str(index))
    else:
        st.error(md(message.get("error", "Something went wrong.")), icon=":material/error:")


def render_message(message: dict, show_debug: bool, index: int) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(md(message["content"]))
        else:
            _render_assistant_body(message, show_debug, index)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def main() -> None:
    try:
        components = get_shared_components()
    except PipelineSetupError as exc:
        st.title("Enterprise Knowledge Assistant")
        st.error(f"The assistant could not start: {md(str(exc))}", icon=":material/error:")
        st.info(
            "Fix the issue above (see README.md → Setup), then restart with "
            "`streamlit run streamlit_app.py`."
        )
        st.stop()

    if "pipeline" not in st.session_state:
        st.session_state.pipeline = AssistantPipeline.from_components(components)
    if "messages" not in st.session_state:
        st.session_state.messages = []
    pipeline: AssistantPipeline = st.session_state.pipeline

    # ----- Sidebar -----
    with st.sidebar:
        st.header("Knowledge Assistant")
        st.caption(f"LLM: `{LLM_MODEL_NAME}` via Groq")
        st.caption(
            "Retrieval: BM25 + dense (BGE/FAISS) fused with RRF, fiscal-year aware"
            + (" + cross-encoder rerank" if ENABLE_RERANKER else "")
            + ". Verification: "
            + ("LLM claim check + figure tracing" if ENABLE_LLM_VERIFICATION else "figure tracing only")
            + "."
        )

        show_debug = st.toggle(
            "Show pipeline details",
            value=False,
            help="Planner decision, timings, LLM usage and raw retrieval scores.",
        )

        st.subheader("Try a question")
        for i, example in enumerate(_EXAMPLE_QUESTIONS):
            st.button(
                example,
                key=f"example_{i}",
                on_click=_set_pending_question,
                args=(example,),
                width="stretch",
            )
        st.caption("Follow-ups work too, e.g. “What about the East region?”")

        st.subheader("Data sources")
        try:
            overview = get_data_overview()
            st.markdown(
                f":material/database: **Sales database** — `{SUPERSTORE_TABLE_NAME}`, "
                f"{overview['row_count']:,} order lines, "
                f"{overview['first_order']} to {overview['last_order']}"
            )
            docs = ", ".join(
                f"{name.removesuffix('.pdf')} ({count})"
                for name, count in overview["documents"].items()
            )
            st.markdown(
                f":material/description: **Microsoft 10-K reports** — "
                f"{overview['chunk_count']} indexed chunks: {docs}"
            )
        except Exception as exc:  # noqa: BLE001 - sidebar info is non-essential
            st.caption(f"Data overview unavailable: {exc}")

        st.divider()
        st.button(
            "Clear conversation",
            icon=":material/delete_sweep:",
            on_click=_clear_conversation,
            width="stretch",
        )

    # ----- Main chat area -----
    st.title("Enterprise Knowledge Assistant")
    st.caption(
        "Ask about internal sales data (SQL), Microsoft's FY2022–FY2024 annual reports "
        "(RAG), or questions that combine both (Hybrid)."
    )

    if not st.session_state.messages:
        st.info(
            "Each answer shows which route was used, how confident the assistant is, "
            "and the evidence behind it: numbered report excerpts matching the [n] "
            "markers in the answer, or the SQL query and its result table.",
            icon=":material/info:",
        )

    for index, message in enumerate(st.session_state.messages):
        render_message(message, show_debug, index)

    typed = st.chat_input("Ask about sales data or Microsoft's annual reports...")
    question = typed or st.session_state.pop("pending_question", None)
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    render_message(st.session_state.messages[-1], show_debug, len(st.session_state.messages) - 1)

    with st.chat_message("assistant"):
        status = st.status("Thinking...", expanded=False)
        with status:

            def on_step(label: str) -> None:
                status.update(label=label)
                st.write(label)

            try:
                result = pipeline.ask(question, on_step=on_step)
            except PipelineError as exc:
                status.update(label="Could not answer", state="error")
                message = {
                    "role": "assistant",
                    "error": f"Sorry, I couldn't answer that ({exc.stage} failed): {exc}",
                }
            else:
                status.update(
                    label=f"Answered in {result.total_seconds:.1f}s · "
                    f"{result.llm_usage.calls} LLM call(s)",
                    state="complete",
                )
                message = {"role": "assistant", "result": result}

        st.session_state.messages.append(message)
        # The new answer goes under the status box, in the same chat bubble.
        _render_assistant_body(message, show_debug, len(st.session_state.messages) - 1)


main()
