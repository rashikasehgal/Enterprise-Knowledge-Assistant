"""
config.py

Central configuration for the Enterprise Knowledge Assistant.

All paths and model/setting constants live here so that other modules
never hardcode file locations or model names directly. Keeping this in
one place makes the project portable across machines (Windows/Linux)
and easy to reconfigure without touching business logic.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load variables from a .env file in the project root (e.g. GEMINI_API_KEY)
# into the process environment. Safe to call even if no .env file exists.
load_dotenv()

# ---------------------------------------------------------------------------
# Project root — resolved relative to this file so it works regardless of
# the current working directory the scripts are launched from.
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Data locations
# ---------------------------------------------------------------------------
DATA_DIR: Path = PROJECT_ROOT / "data"
STRUCTURED_DATA_DIR: Path = DATA_DIR / "structured"
DOCUMENTS_DIR: Path = DATA_DIR / "documents"
DUCKDB_DIR: Path = DATA_DIR / "duckdb"
VECTOR_STORE_DIR: Path = DATA_DIR / "vector_store"

# Source CSV for the structured (Superstore) dataset.
SUPERSTORE_CSV_PATH: Path = STRUCTURED_DATA_DIR / "SampleSuperstore.csv"

# DuckDB database file.
DUCKDB_PATH: Path = DUCKDB_DIR / "superstore.duckdb"

# Name of the main table created inside DuckDB from the CSV.
SUPERSTORE_TABLE_NAME: str = "superstore_sales"

# ---------------------------------------------------------------------------
# Semantic layer
# ---------------------------------------------------------------------------
SEMANTIC_DIR: Path = PROJECT_ROOT / "semantic"
BUSINESS_GLOSSARY_PATH: Path = SEMANTIC_DIR / "business_glossary.yaml"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: str = "INFO"
LOG_DIR: Path = PROJECT_ROOT / "logs"
LOG_FILE_PATH: Path = LOG_DIR / "app.log"

# ---------------------------------------------------------------------------
# LLM settings (used later by agents/planner, sql_agent, rag_agent, etc.)
# Kept here now so downstream modules can import from a single source
# of truth, even though module 1 does not use the LLM yet.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# LLM settings — Gemini via the Google AI API.
#
# The API key is read from the environment (populated from a local .env
# file via load_dotenv() above) and must never be hardcoded here or
# committed to source control. All LLM access goes through llm/llm.py;
# no other module should import the Gemini SDK directly.
# ---------------------------------------------------------------------------
GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")
LLM_MODEL_NAME: str = os.getenv("LLM_MODEL_NAME", "gemini-2.5-flash")
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.0"))  # deterministic for SQL generation
LLM_MAX_OUTPUT_TOKENS: int = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "2048"))
LLM_MAX_RETRIES: int = int(os.getenv("LLM_MAX_RETRIES", "3"))

# ---------------------------------------------------------------------------
# Ensure required directories exist at import time.
# This keeps ingestion scripts free of repetitive "mkdir if not exists"
# boilerplate.
# ---------------------------------------------------------------------------
for _directory in (
    STRUCTURED_DATA_DIR,
    DOCUMENTS_DIR,
    DUCKDB_DIR,
    VECTOR_STORE_DIR,
    SEMANTIC_DIR,
    LOG_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)
