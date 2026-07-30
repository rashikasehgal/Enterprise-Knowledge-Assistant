"""
agents/sql_agent.py

Converts a natural language question into a SQL query grounded in the
semantic layer, executes it against DuckDB, and returns both the query
and its results.

This agent does not decide whether a question needs SQL at all — that
is the Planner's job (module 3). Given a question, SQLAgent always
attempts to answer it via SQL.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from database.duckdb_manager import DuckDBManager, DuckDBQueryError
from ingestion.semantic_layer import SemanticLayer, load_semantic_layer
from llm.llm import LLMClient, LLMError
from utils.logger import get_logger

logger = get_logger(__name__)

_SYSTEM_INSTRUCTION = (
    "You are a SQL generation assistant for a DuckDB database. Given a "
    "table schema, business terminology, and a natural language question, "
    "respond with ONLY a single valid, read-only SQL query (SELECT/WITH) "
    "that answers the question. Do not include explanations, markdown "
    "code fences, or any text other than the SQL query itself. Use only "
    "the columns and standard metric expressions provided in the schema. "
    "If the question cannot be answered with the given schema, respond "
    "with exactly: NO_QUERY_POSSIBLE"
)

_SQL_CODE_FENCE_RE = re.compile(r"^```(?:sql)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


class SQLAgentError(Exception):
    """Raised when a question cannot be converted into a valid SQL query."""


@dataclass
class SQLAgentResult:
    """
    Result of running a natural language question through the SQL Agent.

    Attributes:
        question: The original natural language question.
        sql_query: The SQL query that was generated and executed.
        result_df: The query results as a DataFrame.
        row_count: Number of rows returned.
    """

    question: str
    sql_query: str
    result_df: pd.DataFrame
    row_count: int


class SQLAgent:
    """
    Translates natural language questions into SQL, grounded by the
    static business glossary, and executes them against DuckDB.
    """

    def __init__(
        self,
        db_manager: DuckDBManager | None = None,
        semantic_layer: SemanticLayer | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        """
        Args:
            db_manager: DuckDBManager instance. A new one is created if
                not provided.
            semantic_layer: Preloaded SemanticLayer. Loaded from the YAML
                glossary if not provided.
            llm_client: LLMClient instance. A new one is created if not
                provided (requires GEMINI_API_KEY to be set).
        """
        self.db_manager = db_manager or DuckDBManager()
        self.semantic_layer = semantic_layer or load_semantic_layer()
        self.llm_client = llm_client or LLMClient()
        logger.info("SQLAgent initialized for table '%s'", self.semantic_layer.table_name)

    def answer(self, question: str) -> SQLAgentResult:
        """
        Answer a natural language question by generating and executing SQL.

        Args:
            question: The user's natural language question.

        Returns:
            An SQLAgentResult containing the generated SQL and its results.

        Raises:
            SQLAgentError: If the LLM cannot produce a usable query, or
                the generated query fails validation/execution.
        """
        if not question or not question.strip():
            raise ValueError("question must be a non-empty string.")

        sql_query = self._generate_sql(question)
        logger.info("Generated SQL for question %r: %s", question, sql_query)

        try:
            result_df = self.db_manager.execute_query(sql_query)
        except DuckDBQueryError as exc:
            raise SQLAgentError(
                f"Generated SQL failed to execute: {exc}\nSQL: {sql_query}"
            ) from exc

        return SQLAgentResult(
            question=question,
            sql_query=sql_query,
            result_df=result_df,
            row_count=len(result_df),
        )

    def _generate_sql(self, question: str) -> str:
        """
        Build the NL -> SQL prompt (schema + question) and call the LLM.

        Args:
            question: The user's natural language question.

        Returns:
            A cleaned, single SQL statement.

        Raises:
            SQLAgentError: If the LLM declines to answer, or returns
                something that isn't a usable read-only SQL statement.
        """
        schema_context = self.semantic_layer.as_prompt_context()
        prompt = (
            f"{schema_context}\n\n"
            f"Question: {question}\n\n"
            "SQL query:"
        )

        try:
            raw_response = self.llm_client.generate(
                prompt, system_instruction=_SYSTEM_INSTRUCTION
            )
        except LLMError as exc:
            raise SQLAgentError(f"LLM call failed during SQL generation: {exc}") from exc

        sql_query = self._clean_sql_response(raw_response)

        if sql_query.upper() == "NO_QUERY_POSSIBLE":
            raise SQLAgentError(
                f"The question cannot be answered using the available "
                f"schema: {question!r}"
            )

        if not sql_query.strip().lower().startswith(("select", "with")):
            raise SQLAgentError(
                f"LLM did not return a valid SELECT/WITH query. Got: {sql_query!r}"
            )

        return sql_query

    @staticmethod
    def _clean_sql_response(raw_response: str) -> str:
        """Strip markdown code fences and surrounding whitespace from the LLM's response."""
        cleaned = _SQL_CODE_FENCE_RE.sub("", raw_response).strip()
        # If the LLM returned multiple statements, keep only the first —
        # execute_query() is single-statement and read-only by design.
        if ";" in cleaned:
            cleaned = cleaned.split(";")[0].strip()
        return cleaned


if __name__ == "__main__":
    # Manual smoke test: python -m agents.sql_agent
    # Requires the DuckDB table to already be ingested (module 1, step 1)
    # and GEMINI_API_KEY set in .env.
    agent = SQLAgent()
    test_question = "What are the total sales by region, highest first?"
    result = agent.answer(test_question)
    print(f"Question: {result.question}")
    print(f"SQL: {result.sql_query}")
    print(result.result_df)
