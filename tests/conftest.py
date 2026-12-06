"""Shared test fixtures.

No test makes a network call: the LLM is replaced by `FakeLLM`, a scripted
stand-in installed as the shared client via `llm.llm.set_llm_client`, so
every agent (which all go through llm/llm.py) uses it automatically.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pytest

from config import DUCKDB_PATH, VECTOR_STORE_DIR
from database.vector_store import SearchResult
from llm import llm as llm_module
from llm.llm import LLMUsage

Responder = Callable[[str, str, bool], str]


@dataclass
class FakeLLM:
    """Records calls and answers them with a scripted `responder(prompt, system, json_mode)`."""

    responder: Responder
    calls: list[dict] = field(default_factory=list)
    _usage: LLMUsage = field(default_factory=LLMUsage)

    def generate(self, prompt, system_instruction=None, temperature=None, json_mode=False):
        self.calls.append(
            {"prompt": prompt, "system": system_instruction or "", "json_mode": json_mode}
        )
        self._usage.calls += 1
        self._usage.prompt_tokens += len(prompt) // 4
        response = self.responder(prompt, system_instruction or "", json_mode)
        self._usage.completion_tokens += len(response) // 4
        return response

    def usage_snapshot(self) -> LLMUsage:
        return LLMUsage(self._usage.calls, self._usage.prompt_tokens, self._usage.completion_tokens)

    def calls_with(self, system_fragment: str) -> list[dict]:
        return [c for c in self.calls if system_fragment in c["system"]]


def _quoted_question(prompt: str) -> str:
    """The question in the planner prompt ('Now classify this one: Question: "..."')."""
    tail = prompt.split("Now classify this one:", 1)[1]
    return re.search(r'Question: "(.*)"', tail).group(1)


def _last_question_line(prompt: str) -> str:
    matches = re.findall(r"^(?:Original question|Question): (.*)$", prompt, re.MULTILINE)
    return matches[-1] if matches else ""


def scripted_responder(prompt: str, system: str, json_mode: bool) -> str:
    """A deterministic 'LLM' good enough to drive the whole pipeline."""
    if "routing classifier" in system:
        question = _quoted_question(prompt)
        lower = question.lower()
        if lower.startswith("what about") and "West region" in prompt:
            resolved = "What was total sales in the East region?"
            return json.dumps({"resolved_question": resolved, "route": "sql", "reasoning": "Follow-up."})
        if "apple" in lower or "weather" in lower:
            return json.dumps({"resolved_question": question, "route": "out_of_scope", "reasoning": "Not covered."})
        if "microsoft" in lower and "our" in lower:
            return json.dumps(
                {
                    "resolved_question": question,
                    "route": "hybrid",
                    "reasoning": "Needs both sources.",
                    "sql_subquestion": "What is our total sales?",
                    "rag_subquestion": "What is Microsoft's total revenue?",
                }
            )
        if "microsoft" in lower:
            return json.dumps({"resolved_question": question, "route": "rag", "reasoning": "Docs."})
        return json.dumps({"resolved_question": question, "route": "sql", "reasoning": "Sales data."})

    if "SQL generation assistant" in system:
        question = _last_question_line(prompt).lower()
        if "by region" in question:
            return "```sql\nSELECT region, SUM(sales) AS total_sales FROM superstore_sales GROUP BY region ORDER BY total_sales DESC;\n```"
        for region in ("east", "west"):
            if region in question:
                return f"SELECT SUM(sales) AS total_sales FROM superstore_sales WHERE region = '{region.title()}'"
        if "total sales" in question:
            return "SELECT SUM(sales) AS total_sales FROM superstore_sales"
        return "NO_QUERY_POSSIBLE"

    if "financial document assistant" in system:
        return "Microsoft reported $211,915 million of revenue [1], driven by cloud growth [2]."
    if "SQL query result into" in system:
        # Echo the first data row so figures really come from the table.
        table = prompt.split("row(s)):\n", 1)[1].splitlines()
        return f"The result is: {table[1].strip()}." if len(table) > 1 else "No data."
    if "strict fact-checker" in system:
        answer = prompt.split("Answer to check:\n", 1)[1].split("\n\nReturn the JSON", 1)[0]
        return json.dumps({"claims": [{"claim": answer[:80], "sources": [1], "verdict": "supported"}]})
    if "combine two partial answers" in system:
        return "Our sales ($2.3M) are a tiny fraction of Microsoft's revenue [1]."
    raise AssertionError(f"Unexpected LLM call. System: {system[:80]!r}")


@pytest.fixture
def install_llm():
    """Install a FakeLLM as the shared client; always restored afterwards."""

    def _install(responder: Responder = scripted_responder) -> FakeLLM:
        fake = FakeLLM(responder)
        llm_module.set_llm_client(fake)  # type: ignore[arg-type]
        return fake

    yield _install
    llm_module.set_llm_client(None)


@pytest.fixture
def fake_llm(install_llm) -> FakeLLM:
    return install_llm()


class FakeEmbeddingModel:
    """Returns a fixed unit vector — no model download needed."""

    def __init__(self, vector: np.ndarray | None = None, dim: int = 768) -> None:
        if vector is None:
            vector = np.ones(dim, dtype=np.float32)
        self.vector = (vector / np.linalg.norm(vector)).astype(np.float32).reshape(1, -1)

    def embed_query(self, query: str) -> np.ndarray:
        return self.vector


class FakeVectorStore:
    """Returns pre-baked search results, ignoring the query vector."""

    def __init__(self, results: list[SearchResult]) -> None:
        self.results = results

    def search(self, query_embedding, top_k: int = 5) -> list[SearchResult]:
        return self.results[:top_k]


def make_chunk(n: int, score: float, section: str = "BUSINESS", doc: str = "NASDAQ_MSFT_2024.pdf") -> SearchResult:
    return SearchResult(
        chunk_id=f"NASDAQ_MSFT_2024::{n:04d}",
        text=f"Excerpt {n}: Microsoft revenue was $211,915 million.",
        section_title=section,
        source_document=doc,
        start_page=10,
        end_page=20,
        score=score,
    )


requires_data = pytest.mark.skipif(
    not (DUCKDB_PATH.exists() and (VECTOR_STORE_DIR / "faiss_index.bin").exists()),
    reason="Needs the built DuckDB database and FAISS index (see README).",
)
