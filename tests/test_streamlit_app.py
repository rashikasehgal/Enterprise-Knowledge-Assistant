"""Streamlit UI smoke tests via streamlit.testing (headless, fake LLM)."""

from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import pipeline as pipeline_module
from agents.rag_agent import RAGAgent
from agents.retrieval_router import RetrievalRouter
from agents.sql_agent import SQLAgent
from agents.validator import Validator
from database.duckdb_manager import DuckDBManager
from database.vector_store import FAISSVectorStore
from pipeline import PipelineSetupError, SharedComponents
from tests.conftest import FakeEmbeddingModel, requires_data

APP_PATH = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


@pytest.fixture(autouse=True)
def _clear_streamlit_caches():
    st.cache_resource.clear()
    st.cache_data.clear()
    yield
    st.cache_resource.clear()
    st.cache_data.clear()


def _all_markdown(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def _all_labels(node) -> list[str]:
    """Labels of every element under `node`, recursively."""
    labels: list[str] = []
    for child in getattr(node, "children", {}).values():
        labels.append(str(getattr(child, "label", "")))
        labels.extend(_all_labels(child))
    return labels


def _child_labels(node) -> list[str]:
    """Labels of direct children (AppTest reports expanders with an icon as 'Status')."""
    return [str(getattr(child, "label", "")) for child in node.children.values()]


def test_setup_error_is_shown(monkeypatch):
    def failing_build():
        raise PipelineSetupError("GROQ_API_KEY is not set. Add it to your .env file.")

    monkeypatch.setattr(pipeline_module, "build_shared_components", failing_build)
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not at.exception
    assert "GROQ_API_KEY" in at.error[0].value


@requires_data
def test_chat_flow_sql_rag_debug_and_clear(monkeypatch, fake_llm):
    store = FAISSVectorStore()
    store.load()
    # Query vector = an indexed chunk's own vector, so retrieval is real
    # FAISS search without loading the embedding model.
    query_vector = store._index.reconstruct(0)

    def build_with_fakes() -> SharedComponents:
        db = DuckDBManager(read_only=True)
        rag = RAGAgent(vector_store=store, embedding_model=FakeEmbeddingModel(query_vector))
        return SharedComponents(
            router=RetrievalRouter(sql_agent=SQLAgent(db_manager=db), rag_agent=rag),
            validator=Validator(),
            db_manager=db,
            vector_store=store,
        )

    monkeypatch.setattr(pipeline_module, "build_shared_components", build_with_fakes)

    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "Enterprise Knowledge Assistant"
    sidebar_text = "\n".join(m.value for m in at.sidebar.markdown)
    assert "9,994 order lines" in sidebar_text and " indexed chunks: NASDAQ_MSFT_2022" in sidebar_text

    # --- SQL question typed into the chat box
    at.chat_input[0].set_value("What are our total sales by region?").run()
    assert not at.exception
    assert "SQL" in _all_markdown(at)
    assert any("GROUP BY region" in code.value for code in at.code)
    assert len(at.dataframe) >= 1
    assert [t.label for t in at.tabs] == ["Verification", "SQL"]  # figures traced to the table
    assert any(label.startswith("Why high confidence?") for label in _all_labels(at.main))

    # --- Debug toggle adds the Pipeline tab to existing answers
    at.toggle[0].set_value(True).run()
    assert "Pipeline" in [t.label for t in at.tabs]

    # --- RAG question via an example button: numbered evidence
    at.button(key="example_2").click().run()
    assert not at.exception
    assert "RAG" in _all_markdown(at)
    evidence_tab = next(t for t in at.tabs if t.label.startswith("Evidence ("))
    evidence_labels = _child_labels(evidence_tab)
    assert evidence_labels[0].startswith("**[1]**") and "*cited in answer*" in evidence_labels[0]
    assert any("retrieved, not cited" in label for label in evidence_labels)
    assert "\\$211,915" in _all_markdown(at)  # '$' escaped so it isn't rendered as LaTeX
    assert "Verification" in [t.label for t in at.tabs]

    # --- Out-of-scope question: scope notice, no evidence tabs
    at.button(key="example_5").click().run()
    assert not at.exception
    assert "Out of scope" in _all_markdown(at)
    assert "outside those sources" in _all_markdown(at)

    # --- Clear conversation empties the chat and the memory
    next(b for b in at.button if b.label == "Clear conversation").click().run()
    assert len(at.chat_message) == 0
    assert len(at.session_state.pipeline.conversation_memory) == 0
