"""DuckDB read-only guards and the SQL agent (real database, fake LLM)."""

from __future__ import annotations

import duckdb
import pandas as pd
import pytest

from agents.sql_agent import SQLAgent, SQLAgentError
from database.duckdb_manager import DuckDBManager, DuckDBQueryError
from tests.conftest import requires_data


def test_clean_sql_response_strips_fences_and_extra_statements():
    raw = "```sql\nSELECT 1;\nDROP TABLE x;\n```"
    assert SQLAgent._clean_sql_response(raw) == "SELECT 1"


@pytest.mark.parametrize("sql", ["DROP TABLE t", "DELETE FROM t", "insert into t values (1)"])
def test_statement_guard_rejects_writes(sql):
    with pytest.raises(DuckDBQueryError, match="read-only"):
        DuckDBManager._validate_read_only(sql)


def test_read_write_manager_loads_and_queries(tmp_path):
    with DuckDBManager(tmp_path / "test.duckdb") as db:
        db.load_dataframe(pd.DataFrame({"a": [1, 2, 3]}), "t")
        assert db.execute_query("SELECT SUM(a) AS s FROM t")["s"].iloc[0] == 6


def test_read_only_connection_refuses_writes_at_database_level(tmp_path):
    path = tmp_path / "test.duckdb"
    with DuckDBManager(path) as db:
        db.load_dataframe(pd.DataFrame({"a": [1]}), "t")
    with DuckDBManager(path, read_only=True) as db:
        assert len(db.execute_query("SELECT * FROM t")) == 1
        with pytest.raises(duckdb.Error):
            db.connection.execute("CREATE TABLE u (b INTEGER)")


def test_missing_database_reports_ingestion_hint(tmp_path):
    with pytest.raises(DuckDBQueryError, match="ingest_sql"):
        _ = DuckDBManager(tmp_path / "missing.duckdb", read_only=True).connection


@requires_data
def test_sql_agent_answers_against_real_table(fake_llm):
    db = DuckDBManager(read_only=True)
    agent = SQLAgent(db_manager=db)
    result = agent.answer("What was total sales in the West region?")
    expected = db.execute_query(
        "SELECT SUM(sales) AS s FROM superstore_sales WHERE region = 'West'"
    )["s"].iloc[0]
    assert result.row_count == 1
    assert result.result_df.iloc[0, 0] == pytest.approx(expected)
    assert "superstore_sales" in fake_llm.calls[0]["prompt"]  # glossary was in the prompt


@requires_data
def test_sql_agent_reports_unanswerable_questions(fake_llm):
    agent = SQLAgent(db_manager=DuckDBManager(read_only=True))
    with pytest.raises(SQLAgentError, match="cannot be answered"):
        agent.answer("What is the weather today?")


def test_semicolon_inside_string_literal_is_kept():
    raw = "SELECT * FROM t WHERE name = 'a;b'; DROP TABLE t"
    assert SQLAgent._clean_sql_response(raw) == "SELECT * FROM t WHERE name = 'a;b'"


@requires_data
def test_sql_agent_self_corrects_once(install_llm):
    attempts: list[str] = []

    def respond(prompt, system, json_mode):
        attempts.append(prompt)
        if "failed with this DuckDB error" in prompt:
            return "SELECT SUM(sales) AS total_sales FROM superstore_sales"
        return "SELECT SUM(revenue_amount) FROM superstore_sales"  # wrong column

    install_llm(respond)
    result = SQLAgent(db_manager=DuckDBManager(read_only=True)).answer("What is our total sales?")
    assert len(attempts) == 2
    assert result.corrected_from == "SELECT SUM(revenue_amount) FROM superstore_sales"
    assert "revenue_amount" in result.correction_error
    assert result.row_count == 1
