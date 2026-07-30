"""
ingestion/ingest_sql.py

Loads the Sample Superstore CSV into DuckDB as a clean, query-ready table.

Responsibilities:
    - Read the raw CSV.
    - Perform light, defensible cleaning (column name normalization,
      duplicate removal, basic type coercion) — not heavy transformation,
      since the SQL Agent should work against a schema that still
      resembles the source data.
    - Load the cleaned data into DuckDB via `DuckDBManager`.

Run directly to (re)build the database:
    python -m ingestion.ingest_sql
"""

from __future__ import annotations

import re

import pandas as pd

from config import SUPERSTORE_CSV_PATH, SUPERSTORE_TABLE_NAME
from database.duckdb_manager import DuckDBManager, DuckDBQueryError
from utils.logger import get_logger

logger = get_logger(__name__)


class SuperstoreIngestionError(Exception):
    """Raised when the Superstore CSV cannot be read or ingested."""


def _normalize_column_name(column: str) -> str:
    """
    Convert a raw CSV header into a SQL-friendly snake_case column name.

    Example: "Sub-Category" -> "sub_category", "Row ID" -> "row_id"
    """
    column = column.strip()
    column = re.sub(r"[^0-9a-zA-Z]+", "_", column)
    column = re.sub(r"_+", "_", column).strip("_")
    return column.lower()


def load_superstore_csv(csv_path=SUPERSTORE_CSV_PATH) -> pd.DataFrame:
    """
    Read the Superstore CSV and apply light cleaning.

    Args:
        csv_path: Path to the source CSV file.

    Returns:
        A cleaned pandas DataFrame ready to load into DuckDB.

    Raises:
        SuperstoreIngestionError: If the file is missing or cannot be
            parsed.
    """
    if not csv_path.exists():
        raise SuperstoreIngestionError(
            f"Superstore CSV not found at {csv_path}. Place the Kaggle "
            "'Sample Superstore' CSV there before running ingestion."
        )

    try:
        # encoding="latin-1" because this Kaggle dataset commonly contains
        # non-UTF-8 characters (e.g. in customer names).
        df = pd.read_csv(csv_path, encoding="latin-1")
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        raise SuperstoreIngestionError(f"Failed to read CSV: {exc}") from exc

    original_shape = df.shape

    # Normalize column names to snake_case for predictable SQL generation.
    df.columns = [_normalize_column_name(c) for c in df.columns]

    # Drop exact duplicate rows.
    df = df.drop_duplicates()

    # Parse known date columns if present, without failing the whole
    # ingestion if a column is named differently in some CSV variants.
    for date_col in ("order_date", "ship_date"):
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    # Strip leading/trailing whitespace from text columns. Checked per
    # column (rather than via select_dtypes(include="object")) so this
    # behaves consistently across pandas versions that differ in how
    # they classify string vs. object dtype.
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == "object":
            df[col] = df[col].str.strip()

    logger.info(
        "Loaded Superstore CSV: %s -> cleaned shape %s (from %s)",
        csv_path,
        df.shape,
        original_shape,
    )
    return df


def ingest_superstore(csv_path=SUPERSTORE_CSV_PATH, replace: bool = True) -> None:
    """
    End-to-end ingestion: read CSV, clean it, and load it into DuckDB.

    Args:
        csv_path: Path to the source CSV file.
        replace: Whether to replace the table if it already exists.
    """
    df = load_superstore_csv(csv_path)

    with DuckDBManager() as db:
        try:
            db.load_dataframe(df, table_name=SUPERSTORE_TABLE_NAME, replace=replace)
        except DuckDBQueryError as exc:
            raise SuperstoreIngestionError(
                f"Failed to load data into DuckDB: {exc}"
            ) from exc

        schema = db.get_schema(SUPERSTORE_TABLE_NAME)
        logger.info(
            "Ingestion complete. Table '%s' schema:\n%s",
            SUPERSTORE_TABLE_NAME,
            schema.to_string(index=False),
        )


if __name__ == "__main__":
    ingest_superstore()
