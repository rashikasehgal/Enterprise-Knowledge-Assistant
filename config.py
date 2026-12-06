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
# LLM settings — Groq (OpenAI-compatible chat completions API).
#
# The API key is read from the environment (populated from a local .env
# file via load_dotenv() above) and must never be hardcoded here or
# committed to source control. All LLM access goes through llm/llm.py;
# no other module should import the Groq SDK directly.
# ---------------------------------------------------------------------------
GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")
# Default: OpenAI's open-weight gpt-oss-120b served by Groq (Llama 3.3 70B
# is no longer offered to this account). Any Groq chat model id works,
# e.g. "qwen/qwen3.8-27b" for a faster, smaller alternative.
LLM_MODEL_NAME: str = os.getenv("LLM_MODEL_NAME", "openai/gpt-oss-120b")
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.0"))  # deterministic for SQL generation
# Upper bound on generated tokens per call. For reasoning models this
# budget includes the hidden reasoning tokens, so keep it generous.
LLM_MAX_OUTPUT_TOKENS: int = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "4096"))

# Reasoning effort for reasoning models such as gpt-oss ("low" | "medium" |
# "high"). Low keeps latency and token use down; empty = don't send it
# (use for models that reject the parameter).
LLM_REASONING_EFFORT: str = os.getenv("LLM_REASONING_EFFORT", "low").strip()

# Total attempts per LLM call (1 = no retries). Retries only happen for
# transient failures: rate limits (429), server errors (5xx), timeouts.
LLM_MAX_RETRIES: int = int(os.getenv("LLM_MAX_RETRIES", "3"))

# If Groq asks us to wait longer than this before retrying (e.g. a daily
# token quota is exhausted), fail fast with a clear error instead of
# blocking the user for minutes.
LLM_MAX_RETRY_WAIT_SECONDS: float = float(os.getenv("LLM_MAX_RETRY_WAIT_SECONDS", "30"))

# Per-request timeout for the HTTP call to Groq.
LLM_TIMEOUT_SECONDS: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))

# Optional proactive spacing between calls. 0 = disabled (Groq's limits
# are high enough that reacting to 429s with retry-after is sufficient);
# raise it only if you keep hitting per-minute limits.
LLM_MIN_SECONDS_BETWEEN_CALLS: float = float(os.getenv("LLM_MIN_SECONDS_BETWEEN_CALLS", "0"))

# ---------------------------------------------------------------------------
# Retrieval (see retrieval/hybrid_retriever.py and evaluation/)
# ---------------------------------------------------------------------------
def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


# Chunks passed to the answer generator per question.
RETRIEVAL_TOP_K: int = int(os.getenv("RETRIEVAL_TOP_K", "6"))
# Cross-encoder reranking of the fused BM25 + dense candidates (fused with
# the hybrid ranking). Off by default: on the evaluation gold set it did not
# clearly beat hybrid RRF + year-aware retrieval (see
# evaluation/results/retrieval_eval.md) while adding ~6 s per query on CPU.
ENABLE_RERANKER: bool = _env_bool("ENABLE_RERANKER", False)
RERANKER_MODEL_NAME: str = os.getenv("RERANKER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2")
# Chunks whose cross-encoder score falls below this are not shown to the
# LLM (if none pass, the answer is "Insufficient evidence"). Calibrated on
# the evaluation gold set — see evaluation/results/.
RAG_MIN_RERANK_SCORE: float = float(os.getenv("RAG_MIN_RERANK_SCORE", "0.01"))

# ---------------------------------------------------------------------------
# Grounding / verification (see agents/grounding.py)
# ---------------------------------------------------------------------------
# One extra LLM call per document-based answer that checks each claim
# against its cited sources. Deterministic number checks always run.
ENABLE_LLM_VERIFICATION: bool = _env_bool("ENABLE_LLM_VERIFICATION", True)

# Max SQL result rows rendered into the answer-synthesis prompt. The
# full result is still returned to the caller/UI; this only caps what
# the LLM sees, to keep prompts within token limits.
SQL_MAX_ROWS_IN_PROMPT: int = int(os.getenv("SQL_MAX_ROWS_IN_PROMPT", "50"))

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
