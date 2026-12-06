"""
database/duckdb_manager.py

Owns all direct interaction with the DuckDB database file. Every other
module (ingestion, SQL agent, etc.) should go through `DuckDBManager`
rather than opening its own `duckdb.connect()` — this keeps connection
handling, error handling, and query-safety checks in a single place.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from config import DUCKDB_PATH
from utils.logger import get_logger

logger = get_logger(__name__)

# Only these statement types are considered safe to execute on demand
# (e.g. from an LLM-generated query). Anything else is rejected before
# it reaches DuckDB.
_ALLOWED_READ_ONLY_PREFIXES = ("select", "with", "explain", "describe", "show")


class DuckDBQueryError(Exception):
    """Raised when a query is rejected or fails to execute."""


class DuckDBManager:
    """
    Thin, safety-conscious wrapper around a DuckDB connection.

    Responsibilities:
        - Open and hold a single connection to the project's DuckDB file.
        - Load pandas DataFrames into DuckDB tables.
        - Execute read-only SQL queries and return results as DataFrames.
        - Expose schema introspection helpers used by the semantic layer
          and, later, the SQL Agent.
    """

    def __init__(self, db_path: Path | str = DUCKDB_PATH, read_only: bool = False) -> None:
        """
        Args:
            db_path: Path to the DuckDB database file. Defaults to the
                path configured in `config.py`.
            read_only: Open the database file in read-only mode. Used for
                query-time access (SQL Agent, CLI, Streamlit): the database
                itself then refuses any write, which is a stronger guard
                than the statement-prefix check alone, and several
                processes (e.g. CLI + Streamlit) can read the file at the
                same time. Ingestion uses the default read-write mode.
        """
        self.db_path = Path(db_path)
        self.read_only = read_only
        if not read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection: duckdb.DuckDBPyConnection | None = None
        logger.info(
            "DuckDBManager initialized with db_path=%s (read_only=%s)", self.db_path, read_only
        )

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------
    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        """Lazily open (or return the existing) DuckDB connection."""
        if self._connection is None:
            try:
                self._connection = duckdb.connect(
                    database=str(self.db_path), read_only=self.read_only
                )
            except duckdb.Error as exc:
                raise DuckDBQueryError(
                    f"Could not open DuckDB database at {self.db_path}: {exc}. "
                    "Has `python -m ingestion.ingest_sql` been run?"
                ) from exc
            logger.info("Opened DuckDB connection at %s", self.db_path)
        return self._connection

    def close(self) -> None:
        """Close the underlying DuckDB connection, if open."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None
            logger.info("Closed DuckDB connection at %s", self.db_path)

    def __enter__(self) -> "DuckDBManager":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    def load_dataframe(
        self, df: pd.DataFrame, table_name: str, replace: bool = True
    ) -> None:
        """
        Load a pandas DataFrame into DuckDB as a table.

        Args:
            df: The DataFrame to load.
            table_name: Name of the resulting DuckDB table.
            replace: If True, drop and recreate the table if it already
                exists. If False, raise if the table already exists.

        Raises:
            DuckDBQueryError: If the table exists and `replace` is False,
                or if the underlying DuckDB operation fails.
        """
        if not replace and self.table_exists(table_name):
            raise DuckDBQueryError(
                f"Table '{table_name}' already exists and replace=False."
            )

        try:
            # DuckDB can register a DataFrame directly and materialize it
            # into a real table via CREATE TABLE ... AS SELECT.
            self.connection.register("_tmp_df", df)
            verb = "CREATE OR REPLACE TABLE" if replace else "CREATE TABLE"
            self.connection.execute(
                f"{verb} {table_name} AS SELECT * FROM _tmp_df"
            )
            self.connection.unregister("_tmp_df")
            logger.info(
                "Loaded DataFrame into table '%s' (%d rows, %d columns)",
                table_name,
                len(df),
                len(df.columns),
            )
        except duckdb.Error as exc:
            logger.exception("Failed to load DataFrame into '%s'", table_name)
            raise DuckDBQueryError(str(exc)) from exc

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------
    def execute_query(self, sql: str) -> pd.DataFrame:
        """
        Execute a read-only SQL query and return the result as a DataFrame.

        Only SELECT / WITH / EXPLAIN / DESCRIBE / SHOW statements are
        permitted — this is a deliberate guardrail since queries may
        eventually be LLM-generated (NL → SQL) and must never mutate data.

        Args:
            sql: The SQL statement to execute.

        Returns:
            Query results as a pandas DataFrame.

        Raises:
            DuckDBQueryError: If the statement is not read-only, or if
                execution fails.
        """
        self._validate_read_only(sql)
        try:
            # A cursor is a lightweight duplicate connection; using one per
            # query makes concurrent queries from different threads (e.g.
            # several Streamlit sessions) safe on a shared manager.
            with self.connection.cursor() as cursor:
                result = cursor.execute(sql).fetchdf()
            logger.info(
                "Executed query successfully (%d rows returned): %s",
                len(result),
                self._truncate_for_log(sql),
            )
            return result
        except duckdb.Error as exc:
            logger.error(
                "Query execution failed: %s | SQL: %s",
                exc,
                self._truncate_for_log(sql),
            )
            raise DuckDBQueryError(str(exc)) from exc

    def table_exists(self, table_name: str) -> bool:
        """Return True if a table with the given name exists."""
        tables = self.connection.execute("SHOW TABLES").fetchdf()
        return table_name in tables["name"].values

    def get_schema(self, table_name: str) -> pd.DataFrame:
        """
        Return column name / type information for a table.

        Args:
            table_name: Name of the table to describe.

        Returns:
            DataFrame with columns like `column_name`, `column_type`.
        """
        if not self.table_exists(table_name):
            raise DuckDBQueryError(f"Table '{table_name}' does not exist.")
        return self.connection.execute(f"DESCRIBE {table_name}").fetchdf()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_read_only(sql: str) -> None:
        """Raise if the SQL statement is not a recognized read-only query."""
        normalized = sql.strip().lower()
        if not normalized.startswith(_ALLOWED_READ_ONLY_PREFIXES):
            raise DuckDBQueryError(
                "Only read-only statements (SELECT/WITH/EXPLAIN/DESCRIBE/"
                f"SHOW) are permitted. Rejected statement: {sql[:100]!r}"
            )

    @staticmethod
    def _truncate_for_log(sql: str, max_len: int = 200) -> str:
        sql_oneline = " ".join(sql.split())
        return sql_oneline if len(sql_oneline) <= max_len else sql_oneline[:max_len] + "..."
