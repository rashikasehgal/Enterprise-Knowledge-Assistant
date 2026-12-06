# Enterprise Knowledge Assistant

A hybrid **Text-to-SQL + RAG** assistant that answers questions about:

- **internal sales data**: the Sample Superstore dataset in DuckDB (9,994 order lines, 2014–2017), via LLM-generated SQL;
- **Microsoft's annual reports**: the FY2022, FY2023 and FY2024 10-K PDFs, via year-aware hybrid retrieval;
- **questions that need both sources**, e.g. *"How does our total sales compare to Microsoft's total revenue in fiscal year 2024?"*.

Every answer shows its route, its evidence (the SQL query and result table, or numbered report excerpts with fiscal year and page), a verification of its claims and figures, and an explained **high / medium / low** confidence. When the evidence is missing, the assistant says so instead of guessing.

> A detailed explanation of the architecture, mechanisms and evaluation is in **[PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)**.

## Key features

- **LLM planner:** routes each question to SQL, RAG, Hybrid or Out of scope (Groq JSON mode). It also resolves follow-up questions and splits hybrid questions into one sub-question per source.
- **Text-to-SQL:** prompts are grounded in a YAML business glossary; queries run on a **read-only** DuckDB, with one automatic self-correction retry if a query fails.
- **Hybrid retrieval:**
  - BM25 + BGE/FAISS dense search, merged with **Reciprocal Rank Fusion**;
  - **fiscal-year-aware**: questions about a year search that year's report, and multi-year questions search each report separately;
  - an optional cross-encoder reranker (off by default).
- **Page-accurate chunks:** each chunk carries its fiscal year and exact pages, so citations point to 1–3 pages.
- **Grounding checks:** every figure is traced to the SQL table or the cited excerpts (unit conversions and computed ratios included), and an optional LLM verifier checks each claim.
- **Explainable confidence**, plus explicit **insufficient-evidence** and **out-of-scope** handling.
- **Interfaces:** a Streamlit chat UI (evidence, SQL, verification and pipeline/debug tabs) and a CLI.
- **Tests and evaluation:** 114 offline tests, a retrieval evaluation and a live smoke test.

## Architecture

```
User ─► Planner (LLM, JSON) ─► Router ─┬─ sql ────► SQL Agent ─► DuckDB (read-only) ─────────┐
          ▲ memory (5 turns)            ├─ rag ────► RAG Agent ─► Hybrid retriever ─► LLM ─────┤
          │                             │              (BM25 + dense ─► RRF, year-aware)       │
          │                             ├─ hybrid ─► both, using decomposed sub-questions ─────┤
          │                             └─ out_of_scope ───────────────────────────────────────┤
          │                                                                                    ▼
          └─ turn saved on success ◄─ Streamlit / CLI ◄─ confidence ◄─ grounding checks ◄─ Validator
```

`pipeline.py` (`AssistantPipeline.ask`) is the single entry point used by both `streamlit_app.py` and `app.py`.

## Technology stack

| Component | Technology |
|---|---|
| LLM | Groq API, default model `openai/gpt-oss-120b` |
| Structured data | DuckDB, pandas, YAML business glossary |
| PDF parsing | PyMuPDF |
| Embeddings | `BAAI/bge-base-en-v1.5` (sentence-transformers, runs locally on CPU) |
| Vector index | FAISS (`IndexFlatIP`) |
| Lexical retrieval | rank-bm25 |
| Optional reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| UI | Streamlit |
| Tests | pytest |

## Project structure

```
app.py                  CLI
streamlit_app.py        Streamlit UI
pipeline.py             Orchestration (shared by CLI and UI)
config.py               Settings (overridable from .env)
agents/                 planner, retrieval_router, sql_agent, rag_agent, grounding, validator
retrieval/              hybrid_retriever.py (BM25 + dense + RRF + optional reranker, year-aware)
database/               duckdb_manager.py, vector_store.py (FAISS)
ingestion/              ingest_sql.py, chunking.py, embeddings.py, build_vector_store.py, semantic_layer.py
llm/llm.py              The only Groq client (retries, JSON mode, usage tracking)
memory/                 Conversation memory
semantic/               business_glossary.yaml
evaluation/             gold_set.yaml, run_retrieval_eval.py, run_live_smoke.py, results/
data/documents/         NASDAQ_MSFT_2022/2023/2024.pdf
data/structured/        SampleSuperstore.csv
data/duckdb/            superstore.duckdb
data/vector_store/      FAISS index (generated; not in git)
tests/                  Offline test suite
```

## Prerequisites

- **Python 3.10+**
- A **Groq API key** (https://console.groq.com/keys)
- Internet access on first run, to download the embedding model (about 440 MB) from Hugging Face
- About 2 GB of free disk space (PyTorch, models, index)

## Installation

```powershell
git clone <your-repo-url> EnterpriseKnowledgeAssistant
cd EnterpriseKnowledgeAssistant
python -m venv .venv
.venv\Scripts\activate             # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Environment setup (`.env`)

```powershell
copy .env.example .env             # macOS/Linux: cp .env.example .env
```

Edit `.env` and set your key:

```
GROQ_API_KEY=your-groq-key
```

`.env` is git-ignored. Never commit API keys.

Optional settings (defaults shown; all are read in `config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `LLM_MODEL_NAME` | `openai/gpt-oss-120b` | Any Groq chat model id |
| `LLM_REASONING_EFFORT` | `low` | `low` / `medium` / `high` for reasoning models; leave empty for models that don't support it |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature |
| `LLM_MAX_OUTPUT_TOKENS` | `4096` | Includes hidden reasoning tokens |
| `LLM_MAX_RETRIES` | `3` | Total attempts for 429 / 5xx / timeouts |
| `LLM_MAX_RETRY_WAIT_SECONDS` | `30` | If Groq asks to wait longer than this (e.g. daily quota used up), fail fast |
| `LLM_TIMEOUT_SECONDS` | `60` | HTTP timeout per call |
| `LLM_MIN_SECONDS_BETWEEN_CALLS` | `0` | Optional pacing between calls |
| `RETRIEVAL_TOP_K` | `6` | Report excerpts sent to the LLM |
| `ENABLE_RERANKER` | `false` | Cross-encoder reranking (adds about 6 s per query on CPU) |
| `RERANKER_MODEL_NAME` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker model |
| `RAG_MIN_RERANK_SCORE` | `0.01` | When the reranker is on: excerpts below this score are not sent to the LLM |
| `ENABLE_LLM_VERIFICATION` | `true` | One extra LLM call per document answer to check each claim |
| `SQL_MAX_ROWS_IN_PROMPT` | `50` | SQL rows shown to the LLM (the UI shows all rows) |

### Groq notes

- The default model is `openai/gpt-oss-120b`. List the models your key can use with `python -c "import groq,os;from dotenv import load_dotenv;load_dotenv();print([m.id for m in groq.Groq(api_key=os.environ['GROQ_API_KEY']).models.list().data])"`, then set `LLM_MODEL_NAME` if you want another one.
- Rate limits (HTTP 429) are retried automatically after the wait Groq suggests. Free-tier limits can make a hybrid answer take tens of seconds.
- If you change `.env`, restart the app; settings are read at startup.

## Data and index setup

The repository includes the source data (`data/documents/*.pdf`, `data/structured/SampleSuperstore.csv`) and the DuckDB file. The **FAISS index is generated**, so build it once after cloning:

```powershell
python -m ingestion.build_vector_store
```

This parses the 3 PDFs, creates 763 page-accurate chunks, embeds them with BGE, and writes `data/vector_store/faiss_index.bin` and `chunk_metadata.json`. It takes a few minutes on CPU.

Optional rebuilds:

```powershell
python -m ingestion.ingest_sql                       # rebuild DuckDB from the CSV (stop the app first)
python -m ingestion.build_vector_store --legacy      # rebuild the ORIGINAL index used as the evaluation baseline
```

Rebuild the FAISS index whenever you change PDFs in `data/documents/` or the chunking code. File names must contain the fiscal year (e.g. `NASDAQ_MSFT_2024.pdf`), and the available years are listed in `AVAILABLE_FISCAL_YEARS` in `agents/planner.py`.

## Run the Streamlit app

```powershell
streamlit run streamlit_app.py
```

Then open http://localhost:8501.

- **Sidebar:** example questions, data-source summary, a **Show pipeline details** toggle, and **Clear conversation**.
- **Each answer shows:**
  - route and confidence badges, plus "x/y claims verified" and "x/y figures traced";
  - the answer, with `[n]` citations, and a **Why … confidence?** expander;
  - **Evidence** tab: numbered excerpts with fiscal year, section, page(s) and cited/not cited;
  - **Verification** tab: claim verdicts and figures traced;
  - **SQL** tab: query, any self-correction, full result table;
  - **Pipeline** tab (when the toggle is on): planner decision, timings, LLM usage, retrieval scores.

## Run the CLI

```powershell
python app.py
```

Type questions; follow-ups use the session's history. Type `exit`, `quit` or `q` to stop.

## Run the tests

```powershell
python -m pytest
```

114 offline tests. They use a scripted fake LLM, so no API key or network is needed. Tests that use the real DuckDB file or FAISS index skip themselves if those are missing.

## Run the evaluation (optional)

```powershell
python -m evaluation.run_retrieval_eval            # retrieval: baseline vs improved (no LLM; needs both indexes)
python -m evaluation.run_retrieval_eval --quick    # skip the slow reranker configurations
python -m evaluation.run_live_smoke                # 9 live end-to-end checks against Groq (uses API quota)
```

The retrieval evaluation needs `evaluation/baseline_index/`; create it with `python -m ingestion.build_vector_store --legacy` if it is missing. Results are written to `evaluation/results/`.

Saved retrieval results (25 verified gold questions, from `evaluation/results/retrieval_eval.md`):

| Configuration | hit@5 | recall@5 | MRR |
|---|---|---|---|
| Original (legacy chunks, dense only) | 0.320 | 0.307 | 0.180 |
| **Final (new chunks, BM25 + dense, RRF, year-aware)** | **0.960** | **0.893** | **0.658** |

## Example questions

| Type | Question |
|---|---|
| SQL | What are our total sales by region? |
| SQL follow-up | What about profit for those regions? |
| SQL with a year | What were our total sales in 2017? |
| RAG | How much did Microsoft spend on research and development in fiscal year 2024? |
| RAG (implicit year) | How many full-time employees did Microsoft have in the most recent fiscal year? |
| Multi-year / multi-document | How did Microsoft's total revenue change from fiscal year 2022 to fiscal year 2024? |
| Hybrid | How does our total sales compare to Microsoft's total revenue in fiscal year 2024? |
| Insufficient evidence | How many Surface devices did Microsoft sell in fiscal year 2024? |
| Out of scope | What is Apple's revenue this year? |

## Troubleshooting

| Problem | Fix |
|---|---|
| `GROQ_API_KEY is not set` | Create `.env` from `.env.example`, add the key, restart the app |
| `Groq rejected the API key (401)` | Check the key in `.env` (no quotes or spaces) |
| `Groq model ... not found (404)` | Your account doesn't have that model; list your models (see Groq notes) and set `LLM_MODEL_NAME` |
| `Groq rate limit reached ... Try again in about Ns` | A per-minute or daily quota was reached; wait, or raise `LLM_MAX_RETRY_WAIT_SECONDS` |
| `The FAISS index could not be loaded` | Run `python -m ingestion.build_vector_store` |
| `Could not open DuckDB database ...` | Run `python -m ingestion.ingest_sql` |
| `ingest_sql` fails with a lock error | Stop the Streamlit app or CLI first (they keep the database open read-only) |
| Embedding model download fails | The first run needs internet access to Hugging Face; retry, or set `HF_TOKEN` to avoid rate limits |
| Hugging Face "symlinks" warning on Windows | Harmless; caching still works |
| Odd characters in the Windows console | Harmless; the CLI replaces characters the console can't display |
| Answers are slow | Usually Groq rate-limit retries; keep `ENABLE_RERANKER=false`, or set `ENABLE_LLM_VERIFICATION=false` to save one call per document answer |
