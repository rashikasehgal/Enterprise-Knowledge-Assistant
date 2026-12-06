# Enterprise Knowledge Assistant — Technical Project Documentation

A hybrid **Text-to-SQL + Retrieval-Augmented Generation (RAG)** assistant with grounding verification, built for a Generative AI course.

This document describes the **final working version** of the codebase. Every number quoted is taken from the saved evaluation files in `evaluation/results/` or from the code and configuration. Nothing is estimated.

---

## Table of contents

1. [Project overview](#1-project-overview)
2. [Final system architecture](#2-final-system-architecture)
3. [Major components and mechanisms](#3-major-components-and-mechanisms)
4. [Complete query flows](#4-complete-query-flows)
5. [Evaluation](#5-evaluation)
6. [Hallucination prevention, grounding and confidence](#6-hallucination-prevention-grounding-and-confidence)
7. [Streamlit application](#7-streamlit-application)
8. [Technology stack](#8-technology-stack)
9. [Final project structure](#9-final-project-structure)
10. [GenAI concepts demonstrated](#10-genai-concepts-demonstrated)
11. [Limitations and future work](#11-limitations-and-future-work)

---

## 1. Project overview

### 1.1 Problem statement

Enterprise knowledge usually lives in two very different forms:

| Kind of data | Example in this project | Best way to query it |
|---|---|---|
| **Structured** (tables) | Internal retail sales: the Superstore dataset, 9,994 order lines from 2014-01-03 to 2017-12-30 | Exact aggregation with SQL |
| **Unstructured** (documents) | Microsoft's annual reports (10-K) for fiscal years 2022, 2023 and 2024: three PDFs of 93, 85 and 91 pages | Semantic search plus reading the text (RAG) |

A plain chatbot can do neither reliably. It can't compute "total sales by region" from a database, and if it answers financial questions from its own training memory it may invent figures. Many real questions also need **both** sources at once, for example: *"How does our total sales compare to Microsoft's total revenue?"*

### 1.2 Objective

Build an assistant that:

1. decides, for each question, which source(s) can answer it;
2. answers numeric questions about the sales data by **generating and executing SQL**;
3. answers questions about the reports by **retrieving the relevant passages and generating an answer that cites them**;
4. combines both for hybrid questions;
5. **checks its own answers** against the evidence, explains how confident it is, and **refuses rather than guesses** when the evidence is missing;
6. is usable through a chat UI (Streamlit) and a command-line interface.

### 1.3 Target users and use cases

- **Business analysts:** quick aggregate questions about sales ("Which region has the highest profit?").
- **Finance / strategy staff:** questions about a public company's filings ("How did Microsoft's R&D spending change from FY2022 to FY2024?").
- **Management:** benchmark-style comparisons across the two sources.
- **Students and reviewers:** the UI exposes the full pipeline (route, SQL, retrieved evidence, verification, confidence), so the system works as a teaching tool for Hybrid RAG.

### 1.4 What the final system does

For every question the system:

- resolves follow-ups from the conversation (e.g. "What about the East region?");
- routes the question to **SQL**, **RAG**, **Hybrid** or **Out of scope**;
- for SQL, generates a read-only DuckDB query from a business glossary, executes it, and retries once with the database error if it fails;
- for RAG, runs **year-aware hybrid retrieval** (BM25 + dense BGE/FAISS, merged with Reciprocal Rank Fusion), then generates an answer with numbered `[n]` citations;
- for Hybrid, splits the question into one SQL sub-question and one RAG sub-question, answers both, and writes a comparative answer;
- **verifies** the answer: every figure is traced to the SQL table or the cited excerpts, and an optional LLM claim checker judges each claim;
- assigns a **high / medium / low confidence** with an explicit list of reasons;
- shows everything in Streamlit (answer, route, SQL and results, evidence with fiscal year and pages, verification tables, confidence explanation, optional debug trace).

### 1.5 Why Hybrid SQL + RAG is needed

| Question | SQL only | RAG only | Hybrid |
|---|---|---|---|
| "Total sales by region?" | ✅ exact aggregation over 9,994 rows | ❌ documents don't contain our data | — |
| "Microsoft's R&D in FY2024?" | ❌ not in the database | ✅ retrieves the 10-K table | — |
| "Our total sales vs Microsoft's revenue?" | ❌ half missing | ❌ half missing | ✅ SQL for our figure, RAG for theirs, then compare |

RAG is poor at aggregation: summing thousands of rows from text chunks would be unreliable. SQL can't read prose. Hybrid routing uses each technique where it is strong.

---

## 2. Final system architecture

### 2.1 Architecture diagram

```mermaid
flowchart TD
    U[User question<br/>Streamlit chat or CLI] --> P[AssistantPipeline.ask<br/>pipeline.py]
    P --> PL[Planner<br/>LLM, JSON mode<br/>resolve follow-ups · route · decompose · fiscal years]
    MEM[(Conversation memory<br/>last 5 resolved turns)] -.context.-> PL
    PL --> R{RetrievalRouter}
    R -- sql --> SQLA[SQL Agent<br/>glossary prompt → SQL → DuckDB<br/>1 self-correction retry]
    R -- rag --> RAGA[RAG Agent]
    R -- hybrid --> SQLA
    R -- hybrid --> RAGA
    R -- out_of_scope --> V
    SQLA --> DB[(DuckDB<br/>read-only<br/>superstore_sales)]
    RAGA --> HR[HybridRetriever<br/>year filter / per-report retrieval]
    HR --> D[Dense: BGE + FAISS]
    HR --> B[BM25 keyword index]
    D --> F[Reciprocal Rank Fusion]
    B --> F
    F -. optional, off by default .-> CE[Cross-encoder rerank]
    F --> GEN[LLM answer with numbered citations]
    CE -.-> GEN
    SQLA --> V[Validator]
    GEN --> V
    V --> G[Grounding checks<br/>figure tracing · citation coverage ·<br/>abstention detection · LLM claim verification]
    G --> C[Confidence: high / medium / low<br/>+ reasons + warnings]
    C --> OUT[PipelineResult]
    OUT --> UI[Streamlit UI / CLI output]
    P -. records turn only on success .-> MEM
```

The same flow as plain text:

```
User ─► Planner (LLM, JSON) ─► Router ─┬─ sql ─────► SQL Agent ─► DuckDB (read-only) ──────┐
          ▲ memory                      ├─ rag ─────► RAG Agent ─► HybridRetriever ─► LLM ───┤
          │                             ├─ hybrid ──► both of the above (sub-questions) ─────┤
          │                             └─ out_of_scope ─────────────────────────────────────┤
          │                                                                                  ▼
          └──── turn recorded on success ◄── Streamlit / CLI ◄── Confidence ◄── Grounding ◄── Validator
```

### 2.2 Stage-by-stage flow

| Stage | Module | LLM call? | Output |
|---|---|---|---|
| 1. Planning | `agents/planner.py` | yes (JSON mode) | `PlannerResult`: resolved question, route, reasoning, sub-questions, fiscal years |
| 2. Routing | `agents/retrieval_router.py` | no | Calls SQL and/or RAG agent; captures errors per side; timings |
| 3a. SQL execution | `agents/sql_agent.py` + `database/duckdb_manager.py` | yes (1, or 2 on self-correction) | SQL query + result DataFrame |
| 3b. Retrieval + generation | `retrieval/hybrid_retriever.py` + `agents/rag_agent.py` | yes (1) | Answer with `[n]` markers + numbered citations |
| 4. Synthesis | `agents/validator.py` | yes (SQL → prose; hybrid merge) | Final answer text |
| 5. Grounding | `agents/grounding.py` | optional (1 for claim verification) | `GroundingReport` |
| 6. Confidence | `agents/validator.py` | no | Level, reason, factors, warnings |
| 7. Presentation | `streamlit_app.py`, `app.py` | no | UI / terminal output |

LLM calls per question, as measured in the live smoke test (`evaluation/results/live_smoke.md`):

| Route | Calls |
|---|---|
| SQL | 3 (planner, SQL generation, SQL→prose) |
| RAG | 3 (planner, answer, verification) |
| Hybrid | 6 (planner, SQL generation, RAG answer, SQL→prose, hybrid merge, verification) |
| Out of scope | 1 (planner) |

---

## 3. Major components and mechanisms

Each mechanism is described as **What → Why → How (in this project)**.

### 3.1 Planner and routing (`agents/planner.py`)

- **What:** an LLM-based classifier that turns the raw user question into a routing decision.
- **Why:** each source can only answer some questions; sending a question to the wrong agent produces errors or hallucinations.
- **How:**
  - A system prompt describes both sources and their **coverage**: sales orders 2014–2017; Microsoft 10-Ks FY2022–FY2024, where the fiscal year ends June 30.
  - Seven few-shot examples cover SQL, RAG, multi-year RAG, two hybrid decompositions, follow-up resolution and out-of-scope.
  - The model is called in **Groq JSON mode** and must return `{"resolved_question", "route", "reasoning", ...}`.
  - Routes: `sql`, `rag`, `hybrid`, `out_of_scope`.
  - `_parse_response` validates the JSON: it strips markdown fences defensively, checks required fields and the route value, and keeps fiscal years only if they are integers in `AVAILABLE_FISCAL_YEARS = (2022, 2023, 2024)`.
  - An invalid response raises `PlannerError`, which the pipeline reports as a failure at the planning stage. The question is then **not** stored in memory.

### 3.2 Query decomposition (hybrid)

- **What:** splitting a comparative question into one sub-question per source.
- **Why:** each agent can only see its own source. If the SQL agent received "compare our sales to Microsoft's revenue", it would correctly answer "not possible" and fail the whole question.
- **How:**
  - For `hybrid` the planner also returns `sql_subquestion` (no mention of Microsoft) and `rag_subquestion` (no mention of "our" data). For example, "How does our total sales compare to Microsoft's total revenue?" becomes "What is our total sales?" + "What is Microsoft's total revenue?".
  - If a sub-question is missing, the full resolved question is used as a fallback, and a warning is logged.

### 3.3 SQL Agent (`agents/sql_agent.py`)

- **What:** Text-to-SQL. The LLM writes one read-only SQL statement, which is executed against DuckDB.
- **Why:** exact aggregation (sums, averages, group-bys) over thousands of rows is what SQL is for. An LLM writing the query, rather than computing the answer, keeps the numbers exact.
- **How:**
  1. The prompt is the semantic layer rendered as text (table, columns with types, descriptions, synonyms and example values, standard metric expressions, business terms), followed by the question.
  2. The system instruction requires a single `SELECT`/`WITH` statement, or the literal `NO_QUERY_POSSIBLE`.
  3. `_clean_sql_response` strips code fences and keeps only the first statement. It splits on `;` only **outside** single-quoted string literals.
  4. **Self-correction:** if DuckDB raises an error, the agent sends the failed SQL and the DuckDB error back to the LLM once ("Write a corrected query"). The result records `corrected_from` and `correction_error`, and both are shown in the UI.
  5. A second failure raises `SQLAgentError`. The router records it as `sql_error`, so a hybrid question can still return the document half.

### 3.4 DuckDB (`database/duckdb_manager.py`, `ingestion/ingest_sql.py`)

- **What:** an embedded analytical SQL database stored in one file (`data/duckdb/superstore.duckdb`).
- **Why:** no server is needed, it's fast for analytical queries, and it supports a true read-only mode.
- **How:**
  - `ingest_sql.py` loads `SampleSuperstore.csv` (latin-1 encoding), normalises column names to snake_case, drops duplicates, parses dates, strips whitespace, and writes the table `superstore_sales`. The table has 21 columns.
  - At query time the database is opened **read-only** (`DuckDBManager(read_only=True)`), so writes are impossible at the database level. A statement-prefix guard adds a second layer: only `SELECT`, `WITH`, `EXPLAIN`, `DESCRIBE` and `SHOW` are allowed.
  - Each query runs on its own `cursor()`, so concurrent Streamlit sessions can share one manager safely.

### 3.5 Semantic layer / business glossary (`semantic/business_glossary.yaml`, `ingestion/semantic_layer.py`)

- **What:** a hand-written YAML file describing the table in business language.
- **Why:** the LLM can't see the data. Without real column names, valid values and agreed metric definitions it would guess, for example treating `postal_code` as a number to sum, or computing "margin" inconsistently.
- **How:** the file contains:
  - **21 column definitions:** type, description, synonyms such as revenue → `sales`, and example values such as regions West/East/Central/South.
  - **7 metrics:**
    - `total_sales = SUM(sales)`
    - `total_profit = SUM(profit)`
    - `profit_margin = SUM(profit)/NULLIF(SUM(sales),0)`
    - `average_discount = AVG(discount)`
    - `order_count = COUNT(DISTINCT order_id)`
    - `units_sold = SUM(quantity)`
    - `order_year = YEAR(order_date)`
  - **7 business-term mappings**, e.g. "loss making orders" → `profit < 0`.
  - The table description states the **date coverage** (2014-01-03 to 2017-12-30), so the model knows that other years have no rows.

  `SemanticLayer.as_prompt_context()` renders all of this as plain text for the prompt.

### 3.6 RAG Agent (`agents/rag_agent.py`)

- **What:** retrieves report passages and generates an answer that cites them.
- **Why:** the reports are long (269 pages in total) and can't fit in one prompt. Retrieval selects the few relevant passages, and generation is restricted to those passages.
- **How:**
  1. Calls the `HybridRetriever` (section 3.13), passing the planner's fiscal years if it found any. Otherwise the retriever extracts years from the question text.
  2. Builds a prompt of **numbered sources**, each labelled with fiscal year, file, section and pages, e.g. `[2] Source: FY2024 annual report, NASDAQ_MSFT_2024.pdf, Section: "OPERATING EXPENSES", Pages 33-34`.
  3. The system instruction requires:
     - only the given sources may be used;
     - inline `[n]` citations;
     - the fiscal year of each figure, keeping the source's units;
     - one line per year for multi-year questions;
     - starting with **"Insufficient evidence:"** if the sources don't contain the answer, or answering the available part and saying exactly what is missing.
  4. Output is post-processed:
     - `normalize_citation_markers` rewrites model-specific citation styles such as `【1†L1-L9】` (produced by gpt-oss) to `[1]`;
     - `Citation` objects are built **one per prompt chunk, in prompt order**, so `[n]` in the answer always maps to citation number n;
     - each citation is flagged `cited=True` if the answer contains its marker (`[1]`, `[2, 3]` and `[1][4]` are all recognised).
  5. The legacy dense-only path is kept for comparison. It is used when no retriever is injected, with a cosine floor of 0.3.

### 3.7 PDF parsing (`utils/parser.py`)

- **What:** text and structure extraction from the 10-K PDFs using PyMuPDF.
- **Why:** sections and headings are needed both to split documents at meaningful boundaries and to label citations.
- **How:**
  - Extracts the text of every page, plus every text span with its font size and bold flag.
  - **Headings:** embedded PDF bookmarks are used if present. These PDFs have none, so a **font heuristic** applies: the most common font size among the first 200 spans is taken as body text, and a heading is a span that is **bold**, at most 120 characters, and at least `max(11.0 pt, body + 1.5 pt)`.
  - The 11 pt floor was tuned with `diagnose_pdf_fonts.py`: body text in these PDFs is 10 pt and real section headings are 12 pt bold.

### 3.8 Final chunking strategy (`ingestion/chunking.py`)

- **What:** splitting each report into retrieval units ("chunks").
- **Why:** chunk design determines both retrieval quality and citation precision. The original chunker used fixed 1,800-character windows and gave every sub-chunk its whole section's page range, which averaged 23.16 pages per chunk. Citations were therefore almost meaningless, and windows cut sentences and tables in half.
- **How (current `chunk_document`):**

| Step | Exact behaviour |
|---|---|
| Section boundaries | Headings are located at their **actual position in the page text** (`text.find(title, cursor)`). A page shared by two sections is split between them instead of duplicated. Text before the first heading becomes section "Untitled" (cover page, table of contents). |
| Line units | Each section's text is split into lines. Empty lines and bare page-number lines (1–3 digits) are dropped. Each line keeps its page number. |
| Packing | Lines are appended to the current chunk. The chunk is closed when its size reaches **1,000 characters at a line ending a sentence** (the line ends with `.` `:` `;` `%` or `)`), or unconditionally at **1,400 characters**. |
| Overlap | The next chunk starts with the trailing lines of the previous one, up to **150 characters**. A tail that is only overlap is not emitted as its own chunk. |
| Pages | `start_page` / `end_page` are the pages of the chunk's **own first and last line**. |
| Fiscal year | Parsed from the file name (`NASDAQ_MSFT_2024.pdf` → 2024). |

Measured result (from the session that built the index):

| | Legacy chunker | Final chunker |
|---|---|---|
| Chunks (3 reports) | 611 | **763** (258 / 252 / 253) |
| Average pages per chunk | 23.16 | **1.32** |
| Max pages per chunk | 43 | 3 |
| Max BGE tokens per chunk (with header) | — | 496 (none above the 512-token limit) |

The legacy chunker is kept unchanged as `chunk_document_legacy`, so the evaluation baseline can be rebuilt exactly.

### 3.9 Metadata and fiscal-year handling

- **What:** every chunk carries `chunk_id`, `text`, `section_title`, `source_document`, `start_page`, `end_page` and `fiscal_year`.
- **Why:** 10-K tables often show figures for several years side by side, and a chunk like "Research and development $ 29,510 $ 27,195" doesn't say which report or year it belongs to.
- **How:**
  - **Contextual header:** before embedding and BM25 indexing, each chunk is prefixed with `Microsoft fiscal year {Y} annual report (10-K). Section: {title}.` (`contextual_text()`). The stored chunk text, which the LLM sees and the UI displays, stays unprefixed.
  - Fiscal year is stored in `chunk_metadata.json`. For the legacy index it is derived from the file name at search time.
  - Fiscal year drives year filtering (section 3.13), and it labels sources in prompts, the UI and the CLI.

### 3.10 BGE embeddings (`ingestion/embeddings.py`)

- **What:** `BAAI/bge-base-en-v1.5` via sentence-transformers: 768-dimensional dense vectors.
- **Why:** a strong open retrieval embedding model that runs locally on CPU at no API cost.
- **How:**
  - Passages are embedded **without** a prefix. Queries get BGE's instruction prefix, "Represent this sentence for searching relevant passages: ", because BGE retrieval is asymmetric.
  - All vectors are L2-normalised, so the inner product equals cosine similarity.

### 3.11 FAISS (`database/vector_store.py`)

- **What:** `faiss.IndexFlatIP`, an exact inner-product index, stored in `data/vector_store/faiss_index.bin`. Chunk metadata is kept in a parallel JSON file, `chunk_metadata.json`.
- **Why:** fast vector search with a simple on-disk format. With 763 vectors, exact search is instant, so no approximate index is needed.
- **How:**
  - `build_index` / `save` / `load` keep vectors and metadata aligned by row, and loading fails on any size mismatch.
  - `dense_scores()` returns the cosine of the query to **every** chunk, which lets the retriever filter by fiscal year before ranking.
  - `result_for()` turns a row back into a `SearchResult`.
  - The index is **generated, not committed**. Rebuilding it from the PDFs was verified to reproduce an identical index.

### 3.12 BM25, dense vs lexical retrieval, and Reciprocal Rank Fusion (`retrieval/hybrid_retriever.py`)

**BM25**
- **What:** Okapi BM25 keyword ranking (`rank-bm25`), computed over the same contextual chunk texts.
- **Why:** dense embeddings capture meaning but blur exact tokens such as specific figures ("29,510"), product names ("Intelligent Cloud") or rare terms. Lexical matching recovers them.
- **How:**
  - **Tokenizer:** lowercase word and number tokens, with thousands separators dropped ("29,510" → "29510"). Stopwords are removed, including the corpus-wide terms "microsoft", "fiscal", "year" and "fy", which don't help distinguish chunks.
  - **Query expansion** from a small domain glossary, applied for BM25 only:

    | Query term | Expanded to |
    |---|---|
    | r&d | research and development |
    | headcount / workforce / staff | employees employed people … |
    | profit | net income |
    | sales | revenue |

**Dense vs lexical, measured on the gold set** (recall@5 by category, `retrieval_eval.md`):

| | failure_case | implicit_year | multi_year | paraphrase | single |
|---|---|---|---|---|---|
| dense | 0.000 | 1.000 | 0.556 | 0.333 | 0.857 |
| bm25 | 1.000 | 0.000 | 0.556 | 0.333 | 0.714 |

Each method finds things the other misses. The FY2024 R&D failure case is found only by BM25, and the implicit-year question only by dense retrieval. That complementarity is why they are fused.

**Reciprocal Rank Fusion (RRF)**
- **What:** a rank-based merge: `score(chunk) = Σ over lists 1 / (k + rank)`, with `k = 60`.
- **Why:** dense cosines and BM25 scores are on incomparable scales. RRF only uses ranks, needs no tuning, and rewards chunks that both retrievers rank highly.
- **How:** the top 30 dense and the top 30 BM25 candidates (BM25 scores > 0), within the allowed fiscal-year subset, are fused. The top `top_k` (6 in the app) are returned with their dense, BM25 and RRF scores attached for the debug view.

### 3.13 Year-aware retrieval and multi-document reasoning

- **What:** restricting or splitting retrieval by fiscal-year report.
- **Why:** each 10-K also contains prior-year comparison figures, and similar wording repeats every year. Without year awareness, a question about FY2024 can retrieve the FY2022 report, and a 3-year question can be crowded out by one year's chunks.
- **How:**
  - **Year detection:** the planner returns `fiscal_years`; if it doesn't, `extract_fiscal_years()` parses the question text, limited to the available years 2022–2024:
    - `fiscal year 2024`, `FY2023`, `FY24`;
    - ranges `2022 to 2024`, `2022-2024`, `through` → every year in between;
    - `between 2022 and 2024` → only the endpoints;
    - `latest/most recent/current … year/report` → the newest year (2024).
  - **No year:** search all reports.
  - **One year:** hard filter to that year's report.
  - **Several years:** **per-report retrieval**. The full hybrid pipeline runs once per year, with `max(2, ceil(top_k / n_years))` chunks per year. Results are merged **round-robin** (best FY2022, best FY2023, best FY2024, second-best FY2022, …), so every requested report contributes evidence. The answer prompt then asks for one line per year.
  - The strategy is recorded on `RetrievalOutcome` (e.g. `per-report: FY2022, FY2023, FY2024`) and shown in the UI.

### 3.14 Cross-encoder reranker — and why it is disabled by default

- **What:** `cross-encoder/ms-marco-MiniLM-L-6-v2` scores each (question, chunk) pair jointly; a sigmoid gives a score in [0, 1]. It reranks the top 30 fused candidates.
- **Modes:**
  - `replace`: order by reranker score only.
  - `fuse` (default when enabled): a second RRF of the hybrid ranking and the reranker ranking, so the reranker can promote a chunk but can't by itself bury one that both first-stage retrievers agree on.
- **Why it is disabled by default** (`ENABLE_RERANKER=false`), from the saved evaluation:

| Config | hit@1 | hit@5 | recall@5 | all@5 | MRR | s/query |
|---|---|---|---|---|---|---|
| hybrid_rrf_year (**app default**) | 0.480 | **0.960** | **0.893** | 0.800 | 0.658 | **0.08** |
| rerank_replace | 0.520 | 0.880 | 0.787 | 0.720 | 0.658 | 5.84 |
| rerank_fuse | 0.520 | 0.920 | 0.880 | **0.840** | **0.673** | 6.00 |

  - In `replace` mode the reranker **hurt** multi-year retrieval (multi_year recall@5: 0.444 vs 0.722). This MS-MARCO model was trained on web search passages and handles 10-K tables poorly.
  - `fuse` mode avoided that damage, but compared with the default it is not a clear win. hit@1, all@5 and MRR are slightly better; hit@5 and recall@5 are slightly worse. With 25 questions these differences are about one question each. It also costs about **6 s more per query on CPU**.
  - The reranker therefore remains implemented, evaluated and switchable (`ENABLE_RERANKER=true`), but is off by default. When enabled, its scores also feed the confidence calculation (section 6.6).

### 3.15 Hybrid SQL + RAG reasoning (`agents/validator.py`)

- **What:** combining the SQL answer and the document answer into one **comparative** answer.
- **Why:** reporting two figures side by side isn't a comparison, and the two sources cover **different periods**.
- **How:**
  1. The SQL result is turned into prose against the **SQL sub-question** (not the comparative question), so the summariser doesn't complain that the sales table lacks Microsoft data.
  2. A merge prompt requires: both figures with correct units (dollars vs "in millions"); an explicit computed relationship with the calculation shown; a note that the periods differ (sales 2014–2017 vs Microsoft FY2022–2024); a caveat about scale; no outside knowledge; and `[n]` markers kept exactly as they are.
  3. Grounding: the SQL side and the document side are each assessed, and **the weaker side sets the level**. Every figure in the merged answer, **including computed ratios and differences**, is then traced to the SQL table or the cited excerpts (section 6.3).
  4. A fixed period-mismatch warning is attached whenever both sides contributed. If one side failed, the other still answers, with a warning that it "did not contribute".

### 3.16 Conversation memory and follow-ups (`memory/conversation_memory.py`)

- **What:** a bounded, session-only buffer of the last **5** turns (original question, resolved question, route).
- **Why:** to resolve elliptical follow-ups ("What about the East region?", "What about profit for those regions?").
- **How:**
  - The planner prompt includes the history as `1. User asked: "<resolved question>" (routed: sql)`, and the planner rewrites the new question into a self-contained one.
  - The pipeline calls `classify(..., record_turn=False)` and records the turn **only after the whole question succeeds**, so failed questions never pollute the context.
  - Memory isn't persisted. In Streamlit each browser session has its own pipeline, and therefore its own memory, so users never share context.
  - "Clear conversation" empties it.

### 3.17 Citations

- **What:** numbered references `[n]` from answer sentences to the exact chunks the LLM saw.
- **Why:** they let the user, and the verifier, check every claim.
- **How:**
  - Numbering is fixed at prompt construction, and citations are **not deduplicated**, so `[n]` always means chunk n.
  - Each `Citation` carries `number`, `chunk_id`, `text`, `source_document`, `fiscal_year`, `section_title`, `start_page`/`end_page` (page-precise with the final chunker), the dense `score`, `rerank_score` when the reranker is on, and `cited`.
  - For hybrid answers, `cited` is recomputed against the **final merged answer**, because the merge may keep only some markers.

### 3.18 Grounding, claim verification and numerical verification (`agents/grounding.py`)

See section 6 for the full description. In brief:

- **Figure tracing** (deterministic, always on): every number in the answer must equal, or be derivable from, numbers in the evidence.
- **Citation coverage**: the share of factual sentences carrying an `[n]` marker.
- **Abstention detection**: whether the answer says "Insufficient evidence", or says part of the information is missing.
- **LLM claim verification** (`ENABLE_LLM_VERIFICATION`, on by default): one JSON-mode call judges each atomic claim as supported, partially supported or unsupported.

### 3.19 Confidence calculation

High / medium / low, built from grounding signals rather than similarity scores. The full rule table is in section 6.6.

### 3.20 Insufficient-evidence handling

- **What:** explicit abstention when the reports don't contain the answer.
- **How:**
  - If no retrieved chunk passes the relevance filter, the RAG agent returns a fixed `Insufficient evidence: …` message without calling the LLM. The filter only applies when the reranker is on; with the reranker off every retrieved chunk is passed on, and the answer prompt is what makes the LLM abstain.
  - Otherwise the answer prompt makes the LLM start with "Insufficient evidence:" when the sources lack the information.
  - The validator detects this, sets `insufficient_evidence=True` and confidence **low**, and adds a warning. Streamlit shows the answer in an info box rather than as a normal answer.

### 3.21 Out-of-scope handling

- **What:** a dedicated `out_of_scope` route for questions neither source covers: other companies, general knowledge, small talk.
- **How:**
  - The router dispatches nothing.
  - The validator returns a fixed scope notice ("I can only answer questions about our internal sales data … and Microsoft's annual reports for fiscal years 2022–2024 … I won't guess an answer"), with **no further LLM calls**. Only 1 call is made in total: the planner.
  - Confidence is "high", with the reason "Outside the available data sources; no facts were asserted." This expresses confidence in the refusal, not in any fact.

### 3.22 Groq API and `openai/gpt-oss-120b` (`llm/llm.py`, `config.py`)

- **What:** every LLM call goes through one module and one shared, thread-safe `LLMClient` for the Groq chat-completions API. The default model is `openai/gpt-oss-120b`.
- **Why this model:** `llama-3.3-70b-versatile`, the original plan, returned *model not found* for the project's Groq account. `gpt-oss-120b` was the strongest general model available to it. Any Groq model can be set with `LLM_MODEL_NAME`.
- **How:**

| Feature | Implementation |
|---|---|
| Determinism | `temperature = 0.0` |
| Output budget | `max_tokens = 4096`, which includes gpt-oss hidden reasoning tokens |
| Reasoning | `reasoning_effort = "low"` (configurable; empty = not sent). Reasoning comes back separately from `message.content`, so answers stay clean. |
| JSON mode | `response_format={"type":"json_object"}`. If no message mentions "json" (which Groq requires), a short system message is added. `generate_json()` parses the result and requires a JSON object. |
| Rate limits (429) | Waits as long as Groq asks, taken from the `retry-after` header or the "try again in 7.66s / 1m23s" text. If that wait exceeds `LLM_MAX_RETRY_WAIT_SECONDS` (30 s), as with an exhausted daily quota, it fails fast with `LLMRateLimitError`. |
| Transient errors | 5xx, 498 and timeouts / connection errors retry with backoff (1 s, 2 s, …), up to `LLM_MAX_RETRIES = 3` attempts in total. |
| Non-retryable | 401 → "key rejected" and 404 → "model not found" (both `LLMConfigurationError`). Other 4xx errors fail immediately. A 400 `json_validate_failed` is retried. |
| Text normalisation | Narrow and other no-break spaces → normal space; non-breaking hyphen → "-". gpt-oss emits these inside numbers. |
| Usage accounting | Per-thread counters (calls, prompt and completion tokens), so concurrent Streamlit sessions don't mix their numbers. |
| Optional pacing | `LLM_MIN_SECONDS_BETWEEN_CALLS` (0 = off) |

### 3.23 Shared pipeline / orchestration (`pipeline.py`)

- **What:** `AssistantPipeline.ask(question, on_step)` is the **single entry point** used by both front ends.
- **How:**
  - `build_shared_components()` loads the expensive, stateless parts once: the LLM client (failing early if the key is missing), the read-only DuckDB, the FAISS store, the BGE model, the `HybridRetriever` (plus the reranker if enabled), the SQL and RAG agents, the router and the validator.
  - Setup failures become a readable `PipelineSetupError`, for example "build the index with …".
  - Each conversation gets its own `AssistantPipeline`, with its own planner and memory, via `from_components()`.
  - `ask()` runs plan → route → validate. It emits progress labels through `on_step`, times each step, measures LLM usage for this question, records the turn only on success, and returns a `PipelineResult`. Failures become `PipelineError(stage="planning" | "retrieval" | "synthesis")`.

### 3.24 Streamlit UI (`streamlit_app.py`)

Described in section 7.

---

## 4. Complete query flows

The components named are the ones actually activated. Figures are from the live run saved in `evaluation/results/live_smoke.md`, unless marked "illustrative".

### 4.1 SQL query: "What are our total sales by region?"

```
Planner (LLM, JSON) ──► route=sql
Router ──► SQL Agent ──► LLM writes:  SELECT region, SUM(sales) ... GROUP BY region
           DuckDB (read-only) ──► 4 rows
Validator ──► LLM turns table into prose ──► figure tracing vs table ✓
Confidence: HIGH ("SQL result retrieved and the answer's figures match it")
UI: SQL badge · answer · Verification tab (figures traced) · SQL tab (query + table)
```

Live result: route `sql`, confidence `high`, 3 LLM calls; the answer contains West = 725,457.82. That figure was independently checked in DuckDB.

### 4.2 RAG query (the original failure case): "How much did Microsoft spend on research and development in fiscal year 2024?"

```
Planner ──► route=rag, fiscal_years=[2024]
RAG Agent ──► HybridRetriever: single report (FY2024)
              dense top-30 ∪ BM25 top-30 (query expanded) ──► RRF ──► top 6 chunks
          ──► LLM answer with [n] citations
Validator ──► figure tracing ✓ · citation coverage 100% · LLM claim check 1/1 supported
Confidence: HIGH
```

Live answer: *"Microsoft's research and development expense was $29,510 million in fiscal year 2024[4]."* Citation [4] = FY2024, pages 33–34.

Before the improvements, dense-only retrieval never placed this chunk in the top 10, and the live model answered that the sources didn't contain it (section 5.6).

### 4.3 Hybrid query: "How does our total sales compare to Microsoft's total revenue in fiscal year 2024?"

```
Planner ──► route=hybrid
            sql_subquestion="What is our total sales?"
            rag_subquestion="What is Microsoft's total revenue ...?"
Router ──► SQL Agent (DuckDB)  and  RAG Agent (HybridRetriever, FY2024)
Validator ──► SQL prose (vs sub-question) ──► hybrid merge prompt (compute ratio, state period mismatch)
          ──► SQL side: HIGH · Document side: verified, HIGH
          ──► final figures traced (incl. computed ratio) ✓ · period warning added
Confidence: HIGH (weaker of the two sides)
```

Live answer: ours 2,297,200.86 vs Microsoft FY2024 revenue of $245,122 million, *"≈ 106,735 times larger"*, with a note that the periods differ (2014–2017 vs FY2022–2024). 6 LLM calls.

### 4.4 Conversational follow-up: "What about profit for those regions?" (after 4.1)

```
Memory: 1. User asked: "What are our total sales by region?" (routed: sql)
Planner ──► resolved_question="What is the profit by region?" route=sql
...same as 4.1...
UI: "Interpreted as: What is the profit by region?"
```

Live result: route `sql`, confidence `high`; the answer contains West profit 108,418.45, checked in DuckDB.

### 4.5 Multi-year / multi-document query: "How did Microsoft's total revenue change from fiscal year 2022 to fiscal year 2024?"

```
Planner ──► route=rag, fiscal_years=[2022, 2023, 2024]   ("to" ⇒ inclusive range)
HybridRetriever ──► per-report retrieval: 2 chunks each from FY2022, FY2023, FY2024
                ──► round-robin merge (FY22, FY23, FY24, FY22, FY23, FY24)
LLM ──► one line per year, then the change
Validator ──► 3 figures traced (incl. the computed difference) · 3/3 claims supported
Confidence: HIGH
```

Live answer: FY2022 $198,270 million; FY2024 $245,122 million; an increase of $46,852 million.

### 4.6 Insufficient-evidence query: "How many Surface devices did Microsoft sell in fiscal year 2024?"

```
Planner ──► route=rag, FY2024
HybridRetriever ──► 6 FY2024 chunks (none states unit sales)
LLM ──► "Insufficient evidence: the provided excerpts do not contain the number of
         Surface devices sold in fiscal year 2024."
Validator ──► abstention detected ──► LOW, insufficient_evidence=True, warning
UI: answer shown in an info box (no figures asserted)
```

This case was run live **once, individually** (output shown above: route `rag`, confidence `low`, `insufficient_evidence=True`). That run was not written to a results file; see section 5.8.

### 4.7 Out-of-scope query: "What is Apple's revenue this year?"

```
Planner ──► route=out_of_scope
Router ──► nothing dispatched
Validator ──► fixed scope notice (no LLM call)
Confidence: HIGH ("no facts were asserted") · 1 LLM call in total
```

---

## 5. Evaluation

### 5.1 Retrieval evaluation setup

- **Script:** `python -m evaluation.run_retrieval_eval`. Deterministic, with **no LLM involved**.
- **Gold set:** `evaluation/gold_set.yaml`, **25 questions**:

| Category | n | Purpose |
|---|---|---|
| single | 14 | one fact from one report |
| multi_year | 6 | one fact per year, 2–3 reports |
| paraphrase | 3 | wording without the report's keywords ("workforce", "profit", "R&D") |
| implicit_year | 1 | "most recent fiscal year" |
| failure_case | 1 | FY2024 R&D, which failed in live use with the original pipeline |

- **Ground truth:** every answer string (e.g. `Research and development $ 29,510`) was verified against the PDF text, with page numbers noted in the YAML. The runner also refuses to run if any pattern is missing from the indexed corpus.
- **Relevance is text-based:** a retrieved chunk is relevant to an evidence group if its whitespace-normalised text contains one of the group's patterns. Different chunking strategies are therefore judged identically, independent of chunk ids or page ranges.
- **Multi-year questions** have one evidence group per year.
- **Configurations compared:**

| Name | Description |
|---|---|
| `baseline_dense` | **Original system**: legacy 1,800-character chunks (snapshot in `evaluation/baseline_index/`, reproducible with `--legacy`), BGE/FAISS cosine only |
| `dense` | New page-accurate contextual chunks, dense only |
| `bm25` | New chunks, BM25 only |
| `hybrid_rrf` | Dense + BM25 with RRF |
| `hybrid_rrf_year` | + year-aware / per-report retrieval: **the application default** |
| `rerank_replace` | + MiniLM cross-encoder, order by reranker |
| `rerank_fuse` | + MiniLM cross-encoder, RRF-fused with the hybrid order |

### 5.2 Metrics

For each question, over the top 10 retrieved chunks:

| Metric | Meaning |
|---|---|
| **hit@k** | 1 if *any* required evidence is in the top k. For single-fact questions this equals recall@k. |
| **recall@k** | Fraction of required evidence groups found in the top k (e.g. 2 of 3 years = 0.667) |
| **all@k** | 1 only if *every* required group is in the top k. This is the strict multi-document metric. |
| **MRR** | Mean over questions of 1 / (rank of the first relevant chunk); 0 if none is in the top 10. It rewards putting evidence first. |
| **s/query** | Mean retrieval latency (excluding the LLM) |

Scores are averaged over the 25 questions. @5 is the most relevant cut-off, since the app sends 6 chunks to the LLM.

### 5.3 Results (`evaluation/results/retrieval_eval.md`)

| Config | hit@1 | hit@3 | hit@5 | recall@5 | all@5 | recall@10 | MRR | s/query |
|---|---|---|---|---|---|---|---|---|
| baseline_dense | 0.080 | 0.160 | 0.320 | 0.307 | 0.280 | 0.540 | 0.180 | 0.12 |
| dense | 0.440 | 0.560 | 0.760 | 0.693 | 0.640 | 0.853 | 0.560 | 0.08 |
| bm25 | 0.280 | 0.520 | 0.640 | 0.613 | 0.560 | 0.827 | 0.440 | 0.00 |
| hybrid_rrf | 0.400 | 0.800 | 0.920 | 0.853 | 0.760 | 0.907 | 0.608 | 0.09 |
| **hybrid_rrf_year (final)** | **0.480** | **0.840** | **0.960** | **0.893** | **0.800** | **0.967** | **0.658** | **0.08** |
| rerank_replace | 0.520 | 0.760 | 0.880 | 0.787 | 0.720 | 0.947 | 0.658 | 5.84 |
| rerank_fuse | 0.520 | 0.840 | 0.920 | 0.880 | 0.840 | 0.987 | 0.673 | 6.00 |

**Baseline → final:** hit@5 0.320 → 0.960; recall@5 0.307 → 0.893; all@5 0.280 → 0.800; MRR 0.180 → 0.658.

recall@5 by category:

| Config | failure_case | implicit_year | multi_year | paraphrase | single |
|---|---|---|---|---|---|
| baseline_dense | 0.000 | 0.000 | 0.278 | 0.333 | 0.357 |
| dense | 0.000 | 1.000 | 0.556 | 0.333 | 0.857 |
| bm25 | 1.000 | 0.000 | 0.556 | 0.333 | 0.714 |
| hybrid_rrf | 1.000 | 1.000 | 0.722 | 0.667 | 0.929 |
| hybrid_rrf_year | 1.000 | 1.000 | 0.722 | 1.000 | 0.929 |
| rerank_replace | 1.000 | 1.000 | 0.444 | 0.667 | 0.929 |
| rerank_fuse | 1.000 | 1.000 | 0.500 | 1.000 | 1.000 |

### 5.4 Interpretation of the retrieval experiments

1. **Chunking alone gave the largest single jump.** Baseline → `dense` on the same embedding model: hit@5 0.32 → 0.76, MRR 0.18 → 0.56. Smaller, sentence-aligned, contextual chunks are far more retrievable than 1,800-character windows.
2. **Dense and BM25 are complementary.** Neither alone exceeds hit@5 0.76; fused with RRF they reach 0.92.
3. **Year awareness** adds further gains: hit@5 0.96, paraphrase recall@5 0.667 → 1.000, MRR 0.608 → 0.658, at no extra cost.
4. **Reranking (MiniLM):** `replace` mode lowered multi-year recall@5 from 0.722 to 0.444. `fuse` mode didn't clearly beat the default and added about 6 s per query. The reranker is therefore **off by default** (section 3.14).
5. **Remaining weak spot:** multi-year completeness. all@5 = 0.800; multi_year recall@5 = 0.722. The per-question ranks show, for example, `rd_three_years` finding FY2022 and FY2023 but not the FY2024 chunk within the top 10 (`2,2,—`), and `linkedin_trend` missing the FY2023 figure (`5,—`).

### 5.5 Per-question view: important cases (first relevant rank, — = not in top 10)

| Question | baseline_dense | dense | bm25 | hybrid_rrf | **hybrid_rrf_year** |
|---|---|---|---|---|---|
| `rd_fy2024` (failure case) | — | — | 3 | 5 | **4** |
| `net_income_fy2023` | — | 5 | — | 1 | **1** |
| `profit_paraphrase` | — | 6 | 7 | 1 | **1** |
| `revenue_trend` (FY22, FY24) | —,— | 1,1 | 1,3 | 2,2 | **3,3** |
| `rd_three_years` | —,—,— | 7,7,— | 3,3,— | 2,2,— | **2,2,—** |

### 5.6 The FY2024 R&D failure case

- **Before:** with the original dense-only pipeline, the live model (gpt-oss-120b) answered *"The provided sources do not contain information on Microsoft's research and development spending for fiscal year 2024"*, while the original confidence logic still reported **HIGH** confidence, based on cosine 0.68. In the baseline evaluation the evidence chunk is not in the top 10.
- **After:** the chunk is at rank 4 (`hybrid_rrf_year`). The live answer gives $29,510 million with a page-precise citation (FY2024, pp. 33–34), the figure is traced, and the claim is verified. An offline regression test (`test_failure_case_fy2024_rd_is_now_retrieved`) asserts that the real index returns this chunk, restricted to FY2024, with citations spanning at most 3 pages.

### 5.7 Offline testing

`python -m pytest`: **114 tests, all passing** in the final run. No network is used. The LLM is replaced by a scripted `FakeLLM` installed as the shared client (`tests/conftest.py`).

| Test module | Covers |
|---|---|
| `test_llm.py` | Groq request building, JSON mode, reasoning effort, 429 retry-after handling (header and message), fail-fast on long waits, 401/404, 5xx backoff, connection retries, text normalisation, usage accounting |
| `test_planner_and_memory.py` | JSON parsing and validation, hybrid fallback, fiscal-year validation, out-of-scope, follow-up resolution, memory recorded only on success, eviction |
| `test_sql.py` | Read-only guards (statement prefix and database-level), semicolons in string literals, SQL agent on the real DuckDB, unanswerable questions, **self-correction** |
| `test_retrieval.py` | Year extraction (11 phrasings), tokenizer and expansion, section splitting at heading position, page-accurate chunks, overlap, contextual header, single-year filtering, per-report round-robin, BM25 exact-figure matching, metric maths |
| `test_grounding.py` | Figure extraction, unit conversion, derived values, untraceable figures, abstention detection, citation coverage, verifier parsing and failure fallback |
| `test_rag_and_validator.py` | Citation numbering and `cited` flags, `【n†…】` normalisation, high cosine ≠ high confidence, rerank-based levels, verification off ⇒ capped at medium, untraceable figures, abstention, partial answers, out-of-scope, SQL figure mismatch, hybrid weaker-side rule and period note |
| `test_pipeline.py` | End-to-end runs (SQL, follow-up, RAG, hybrid, out-of-scope, failure leaves memory untouched), real BGE + FAISS retrieval, **FY2024 R&D regression** |
| `test_ingestion.py` | Index build honours injected paths (a regression test for a truthiness bug), injected empty memory kept |
| `test_streamlit_app.py` | Headless Streamlit `AppTest`: setup-error screen; SQL → Verification + SQL tabs; confidence expander; debug Pipeline tab; RAG evidence numbering; `$` escaping; out-of-scope; clear conversation |

### 5.8 Live Groq testing

`python -m evaluation.run_live_smoke` runs a fixed 9-question conversation through the real pipeline and checks the route and key figures. The saved report (`evaluation/results/live_smoke.md`; model `openai/gpt-oss-120b`, reranker off, LLM verification on) records **8/9 checks passed**:

| Case | Pass | Route | Confidence | LLM calls | Seconds |
|---|---|---|---|---|---|
| SQL aggregate | ✅ | sql | high | 3 | 1.5 |
| SQL follow-up | ✅ | sql | high | 3 | 0.9 |
| SQL with year (2017) | ✅ | sql | high | 3 | 0.9 |
| RAG failure case (FY2024 R&D) | ✅ | rag | high | 3 | 14.4 |
| RAG multi-year | ✅ | rag | high | 3 | 36.5 |
| RAG implicit year | ✅ | rag | high | 3 | 46.0 |
| Hybrid comparison | ✅ | hybrid | high | 6 | 55.7 |
| Out of scope | ✅ | out_of_scope | high | 1 | 10.8 |
| Insufficient evidence | ❌ | out_of_scope | high | 1 | 12.8 |

Notes:

- **The one failure was a test-design issue.** The question then used, "What revenue does Microsoft forecast for fiscal year 2030?", was reasonably classified **out of scope** by the planner, since no FY2030 report exists, so the insufficient-evidence path wasn't exercised. The case in `run_live_smoke.py` was afterwards replaced with "How many Surface devices did Microsoft sell in fiscal year 2024?". A full rerun with the new question was **stopped before completion**, so `live_smoke.md` still shows the old run. The new case was then run **once, individually** against Groq. It returned route `rag`, confidence `low`, `insufficient_evidence=True`, and the answer *"Insufficient evidence: the provided excerpts do not contain the number of Surface devices sold in fiscal year 2024."* That single run was not written to a results file.
- **Seconds** include Groq rate-limit waits. The account's per-minute limits caused 429 retries during the run, which is why some RAG and hybrid cases took 14–56 s.
- LLM output varies between runs; this is a smoke test, not a benchmark.

---

## 6. Hallucination prevention, grounding and confidence

### 6.1 Three different things that are easy to confuse

| Concept | Question it answers | Signals in this project | Where |
|---|---|---|---|
| **Retrieval relevance** | "Did we fetch passages related to the question?" | Dense cosine, BM25 score, RRF score, cross-encoder score (if enabled) | `HybridRetriever`, shown in the Pipeline tab |
| **Answer groundedness** | "Is each statement in the answer actually supported by the evidence?" | Figure tracing, citation coverage, LLM claim verdicts, abstention detection | `agents/grounding.py`, shown in the Verification tab |
| **Final confidence** | "How much should the user trust this answer?" | A rule-based combination of groundedness (primary) and relevance (secondary, only from the reranker), per source; hybrid takes the weaker side | `Validator`, shown in the badge and "Why … confidence?" |

The original system reported confidence straight from the top cosine similarity. That signal is high for almost any on-topic chunk; the FY2024 R&D case had HIGH confidence with an answer that said "not in the sources". The final system **never** derives confidence from cosine similarity alone. A unit test (`test_high_cosine_alone_does_not_mean_high_confidence`) checks that a 0.9-cosine answer whose claims are rejected comes out **low**.

### 6.2 How answers are grounded (prevention)

1. **Restricted generation:** the RAG and synthesis prompts allow only the provided sources or data, require citations, ban invented figures, and require stating the fiscal year of each figure and keeping its units.
2. **Exact computation in SQL**, not in the LLM. The LLM only phrases the numbers DuckDB returned. At most 50 result rows go into the prompt, and the UI shows the full table.
3. **Precise evidence:** page-accurate, fiscal-year-labelled chunks and per-year retrieval reduce the chance of mixing up years.
4. **Routing:** questions outside the data are refused instead of answered from model memory.

### 6.3 Numerical verification (deterministic, always on)

`unsupported_numbers(answer, evidence_texts, extra_numbers)`:

- **Extracts figures** from the answer: integers, decimals, comma-grouped numbers, %, and scale words (thousand, million, billion, trillion, k / m / bn).
- **Ignores** citation markers, plain years (1990–2100), small plain integers ≤ 12 (e.g. "3 segments"), and document names like "10-K".
- **Evidence numbers:** every number in the cited excerpts (or all excerpts if none is cited), plus, for SQL and hybrid answers, every numeric cell of the result table.
- **A figure is traced if:**
  - it matches an evidence number within **0.6 %** relative tolerance, also allowing ×1,000 / ×10⁶ / ×10⁹ and ÷1,000 / ÷10⁶ unit shifts. So "$29.5 billion" matches "29,510" in a table stated in millions; or
  - it matches a value **derived** from two evidence numbers: ratio, difference or percentage change (up to 150 distinct evidence numbers). This covers computed comparisons like "≈ 106,735 times larger" or "+$46,852 million"; or
  - it matches the above rounded to 2–3 significant digits.
- Untraceable figures are listed as warnings, cap confidence at **medium**, and are shown with ❌ in the Verification tab.

### 6.4 Claim verification (LLM, configurable)

`llm_verify_claims(answer, citations)`: one JSON-mode call with a strict fact-checker prompt.

- Split the answer into at most 8 atomic claims.
- For each claim, list its sources and give a verdict: `supported` (rounding, unit conversion and simple arithmetic on source figures allowed), `partially_supported` or `unsupported`, with a short explanation.
- `supported_ratio` = (supported + 0.5 × partial) / claims.
- If the call fails or returns malformed JSON, the system falls back to deterministic checks only (`llm_verified=False`). Confidence is then capped at medium.
- It can be turned off with `ENABLE_LLM_VERIFICATION=false`, saving one call per document answer.

### 6.5 Citation checking and abstention detection

- **Citation coverage:** sentences are split, and a "factual sentence" is one containing at least three consecutive letters. Coverage is the share of those sentences containing an `[n]` marker.
- **`cited` flags** show which retrieved chunks the answer actually used. An answer citing nothing is capped at low.
- **Insufficient evidence:** the answer starts with "Insufficient evidence", or it contains phrases like "sources do not contain/include…" or "cannot answer/determine" **and cites nothing**.
- **Partial answer:** the same phrases **with** citations, for example one year answered and another missing.

### 6.6 Confidence calculation (exact rules)

**Document (RAG) answers.** Start at HIGH, then apply caps:

| Condition | Effect |
|---|---|
| Insufficient evidence, or no citations available | **LOW** (abstained) |
| Answer cites no source | ≤ LOW |
| Citation coverage < 50 % | ≤ MEDIUM |
| Reranker enabled: best cited score ≥ 0.5 | no cap (strong) |
| Reranker enabled: 0.05 ≤ score < 0.5 | ≤ MEDIUM |
| Reranker enabled: score < 0.05 | ≤ LOW |
| Reranker off | no relevance cap; noted as a factor |
| Any untraceable figure | ≤ MEDIUM |
| LLM verification ran: supported ratio < 0.6 | ≤ LOW |
| LLM verification ran: 0.6 ≤ ratio < 0.9 | ≤ MEDIUM |
| LLM verification not run or failed | ≤ MEDIUM |
| Partial answer | ≤ MEDIUM |

**SQL answers:**

| Condition | Level |
|---|---|
| Query failed (also after self-correction) | LOW |
| 0 rows returned | MEDIUM |
| A figure in the answer isn't in the result table | MEDIUM |
| Otherwise | HIGH |

**Hybrid answers:** the minimum of the SQL-side and document-side levels; then ≤ MEDIUM if any figure in the merged answer is untraceable; plus the period-mismatch warning.

**Out of scope:** HIGH (refusal; no facts asserted).

Every answer carries `confidence_factors`, a human-readable list such as "Claim verification: 100% of 3 claim(s) supported." or "All 3 figure(s) trace to the cited excerpts.", and `warnings`. Both are displayed.

Levels are deliberately coarse, and no numeric probability is shown, because these are explainable heuristics, not a calibrated model.

---

## 7. Streamlit application

Run with `streamlit run streamlit_app.py`.

```
┌ Sidebar ───────────────────────┐ ┌ Main area ─────────────────────────────────────────────┐
│ Knowledge Assistant            │ │ Enterprise Knowledge Assistant                         │
│ LLM: openai/gpt-oss-120b (Groq)│ │ [user] How much did Microsoft spend on R&D in FY2024?  │
│ Retrieval / verification mode  │ │ [assistant] ✓ Answered in …s · 3 LLM call(s)           │
│ ☐ Show pipeline details        │ │  [RAG] [High confidence] [1/1 claims verified]         │
│ Try a question (6 examples)    │ │  [1/1 figures traced] [1 of 6 sources cited]           │
│ Data sources: 9,994 order lines│ │  Answer text with [4]                                  │
│  2014-01-03 → 2017-12-30;      │ │  ▸ Why high confidence? — …                            │
│  10-K chunks per report        │ │  Tabs: Evidence (6) | Verification | (SQL) | (Pipeline)│
│ [Clear conversation]           │ │ [ Ask about sales data or Microsoft's reports…    ]    │
└────────────────────────────────┘ └────────────────────────────────────────────────────────┘
```

| Element | What it shows |
|---|---|
| **Chat & history** | `st.chat_message` bubbles. The whole conversation is kept in `st.session_state` and re-rendered on each interaction. Each browser session has its own pipeline and memory. |
| **Live status** | A collapsible status box that updates while answering ("Understanding the question…", "Generating and running SQL…", "Searching the annual reports (BM25 + dense, year-aware)…", "Writing the answer and checking it against the evidence…"), then "Answered in X s · N LLM call(s)". |
| **Route badge** | SQL (blue) / RAG (violet) / Hybrid SQL + RAG (orange) / Out of scope (grey) |
| **Confidence badge** | High (green) / Medium (orange) / Low (red) |
| **Grounding badges** | "x/y claims verified", "x/y figures traced", "n of m sources cited", "SQL result attached" |
| **Interpreted as** | Shown when a follow-up was rewritten by the planner |
| **Answer** | Markdown. `$` is escaped so currency isn't rendered as LaTeX. Insufficient-evidence answers appear in an info box. |
| **Why … confidence?** | Expander listing every confidence factor |
| **Warnings** | Untraceable figures, unsupported claims, partial answers, failed lookups, the hybrid period mismatch |
| **Evidence tab** | Retrieval strategy (e.g. "per-report: FY2022, FY2023, FY2024"); one expander per source labelled `[n] FY2024 · file · section · p. 34 · similarity/rerank · cited/not cited`, containing the chunk id and full chunk text |
| **Verification tab** | Table of LLM claim verdicts (✅ / 🟡 / ❌, claim, sources, explanation); table of every figure and whether it was traced; citation coverage |
| **SQL tab** | The sub-question sent (hybrid), the generated SQL, the self-correction trace (failed query + DuckDB error) if used, and the full result table with row count |
| **Pipeline tab** (toggle) | Total time, LLM calls and tokens; planner decision (route, reasoning, original/resolved question, planner fiscal years, sub-questions); step timings; retrieval strategy, fiscal years used, candidate counts per stage; table of retrieved chunks with FY, section, pages, dense cosine, BM25, RRF and rerank scores; agent errors |
| **Sidebar** | Model, retrieval and verification modes, 6 example questions (SQL, RAG failure case, multi-year, RAG strategy, hybrid, out-of-scope), data-source summary, Clear conversation |
| **Setup errors** | A readable message (missing key, missing index, …) instead of a stack trace |

---

## 8. Technology stack

| Technology / model / library | Role | Why it is used |
|---|---|---|
| Python 3.10 | Implementation language | Ecosystem for ML, data and LLM tooling |
| **Groq API** (`groq` SDK) | LLM inference | Fast hosted inference, OpenAI-compatible API, JSON mode |
| **openai/gpt-oss-120b** | Planner, SQL generation, answer synthesis, claim verification | Strongest general model available to the project's Groq account; separate reasoning channel |
| **DuckDB** | Structured data store and SQL engine | Embedded, fast analytics, true read-only mode |
| pandas | Data loading and result tables | Standard tabular tooling; DuckDB → DataFrame |
| PyYAML | Business glossary | Human-editable semantic layer |
| **PyMuPDF (fitz)** | PDF text and font extraction | Fast, gives font size/bold for heading detection |
| **BAAI/bge-base-en-v1.5** (sentence-transformers) | Dense embeddings (768-d) | Strong open retrieval model, runs locally on CPU |
| **FAISS** (`faiss-cpu`, IndexFlatIP) | Vector index | Exact, fast similarity search, simple persistence |
| **rank-bm25** | BM25 lexical retrieval | Exact keyword and number matching that complements embeddings |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | Optional reranker | Evaluated; off by default (section 3.14) |
| NumPy | Score arrays, fusion | Vectorised scoring |
| **Streamlit** | Chat UI | Rapid interactive data apps; `AppTest` for headless UI tests |
| python-dotenv | `.env` loading | Keeps the API key out of code |
| pytest | Offline test suite | 114 tests with a scripted fake LLM |

---

## 9. Final project structure

```
EnterpriseKnowledgeAssistant/
├── app.py                     CLI chat front end (uses pipeline.py)
├── streamlit_app.py           Streamlit chat UI (uses pipeline.py)
├── pipeline.py                AssistantPipeline + build_shared_components (single orchestration point)
├── config.py                  All paths and settings (env-overridable)
├── requirements.txt · pytest.ini · .env.example · .gitignore
├── agents/
│   ├── planner.py             LLM routing (sql/rag/hybrid/out_of_scope), follow-up resolution,
│   │                          decomposition, fiscal years; JSON validation
│   ├── retrieval_router.py    Dispatches to SQL/RAG agents; per-side errors; timings; progress
│   ├── sql_agent.py           Text-to-SQL with glossary, cleaning, one self-correction retry
│   ├── rag_agent.py           Hybrid retrieval → numbered-source prompt → cited answer; Citation model
│   ├── grounding.py           Figure tracing, citation coverage, abstention, LLM claim verification
│   └── validator.py           SQL/hybrid synthesis, grounding, confidence rules, ValidatorResult
├── retrieval/
│   └── hybrid_retriever.py    BM25 + dense + RRF (+ optional cross-encoder), year extraction,
│                              per-report retrieval
├── database/
│   ├── duckdb_manager.py      DuckDB access (read-only mode, guards, cursor per query)
│   └── vector_store.py        FAISS index + metadata, dense scoring, SearchResult
├── ingestion/
│   ├── ingest_sql.py          CSV → DuckDB table
│   ├── semantic_layer.py      Loads the glossary, renders it for prompts
│   ├── chunking.py            Final page-accurate chunker + legacy chunker + contextual header
│   ├── embeddings.py          BGE embedding wrapper (query prefix, normalisation)
│   └── build_vector_store.py  PDFs → chunks → embeddings → FAISS (--legacy for the baseline)
├── llm/llm.py                 The only Groq client: retries, JSON mode, normalisation, usage
├── memory/conversation_memory.py   Session memory (last 5 turns)
├── utils/parser.py            PDF parsing + heading detection;  utils/logger.py  logging
├── semantic/business_glossary.yaml Semantic layer for text-to-SQL
├── evaluation/
│   ├── gold_set.yaml          25 verified retrieval questions
│   ├── metrics.py             hit@k, recall@k, all@k, MRR
│   ├── run_retrieval_eval.py  Retrieval comparison (no LLM)
│   ├── run_live_smoke.py      Live end-to-end checks against Groq
│   ├── baseline_index/        (generated, git-ignored) original index for the baseline
│   └── results/               retrieval_eval.md/.json, live_smoke.md
├── data/
│   ├── documents/             NASDAQ_MSFT_2022/2023/2024.pdf
│   ├── structured/            SampleSuperstore.csv
│   ├── duckdb/                superstore.duckdb
│   └── vector_store/          (generated, git-ignored) faiss_index.bin, chunk_metadata.json
├── tests/                     114 offline tests (conftest.py provides FakeLLM)
└── diagnose_pdf_fonts.py      Helper used to tune the heading-detection thresholds
```

---

## 10. GenAI concepts demonstrated

| Concept | Where / how |
|---|---|
| **Retrieval-Augmented Generation** | `rag_agent.py`: the answer is generated only from retrieved report excerpts |
| **Hybrid retrieval (dense + sparse)** | `hybrid_retriever.py`: BGE/FAISS + BM25 |
| **Rank fusion** | Reciprocal Rank Fusion of the dense and BM25 lists (and optionally the reranker list) |
| **Cross-encoder reranking** | Optional MiniLM reranker, evaluated against the baseline (section 3.14) |
| **Embeddings & vector search** | BGE asymmetric query/passage encoding, normalised vectors, FAISS inner product |
| **Chunking strategy & contextual chunk headers** | Page-accurate, sentence-aligned chunks prefixed with company, year and section |
| **Metadata filtering / structured retrieval** | Fiscal-year filters and per-report retrieval |
| **Multi-document reasoning** | Round-robin evidence from several reports; one-line-per-year answers |
| **Text-to-SQL** with a **semantic layer** | `sql_agent.py` + `business_glossary.yaml` |
| **Self-correction / reflection** | SQL retried with the database error message |
| **LLM-based routing (agentic orchestration)** | Planner chooses the tool(s): SQL, RAG, both or none |
| **Query rewriting & decomposition** | Follow-up resolution; hybrid sub-questions |
| **Prompt engineering** | System prompts with explicit rules; few-shot examples in the planner |
| **Structured output (JSON mode)** | Planner and claim verifier use Groq `response_format=json_object` with validation |
| **Conversational memory** | Bounded session memory recorded only on success |
| **Grounding & citation** | `[n]` markers mapped to exact chunks; coverage measured |
| **Hallucination detection / LLM-as-judge** | Claim-by-claim verification by a second LLM call |
| **Deterministic output validation** | Figure tracing incl. unit conversion and derived values |
| **Abstention / refusal** | "Insufficient evidence" answers; out-of-scope route |
| **Confidence estimation** | Explainable rule-based levels from grounding signals |
| **Reasoning models** | gpt-oss with `reasoning_effort`; reasoning kept separate from the answer |
| **Retrieval evaluation** | Gold set, hit@k / recall@k / all@k / MRR, ablations, failure-case analysis |
| **LLM reliability engineering** | Rate-limit-aware retries, fail-fast, JSON-mode retry, provider abstraction |

---

## 11. Limitations and future work

**Limitations (genuine, in the final implementation):**

1. **Small evaluation set.** 25 retrieval questions; differences of 0.04 correspond to one question. Answer-level quality is checked only by a 9-case live smoke test, not a scored benchmark.
2. **Multi-year completeness.** all@5 = 0.800 and multi_year recall@5 = 0.722. Some year-specific evidence (e.g. FY2024 in `rd_three_years`, FY2023 in `linkedin_trend`) is still missed, so such answers may be partial. The system then reports them as partial, with confidence capped at medium.
3. **Heading detection is heuristic** (font size + bold) and tuned to these PDFs; other documents may need retuning with `diagnose_pdf_fonts.py`. 77 of the 763 chunks fall under "Untitled" (content before the first detected heading).
4. **Tables are flattened to text.** PyMuPDF extracts table cells line by line; column headers and figures can be separated, which is why prompts tell the model to read headers carefully.
5. **Confidence is heuristic, not calibrated.** The thresholds (0.9 / 0.6 claim ratios; 0.5 / 0.05 rerank) are reasoned defaults, not fitted to labelled data. With the reranker off, there is no retrieval-relevance cap; groundedness carries the judgment.
6. **LLM verifier limits.** The verifier is the same model family as the generator and can share its blind spots. It costs one extra call per document answer.
7. **Number tracing is permissive** for derived values (any ratio/difference of evidence numbers within 0.6 %), so it can occasionally accept a coincidental match. It is a detector of clearly untraceable figures, not a proof of correctness.
8. **Single-table SQL** over a sample dataset whose period (2014–2017) doesn't overlap the reports (FY2022–2024). Hybrid comparisons therefore illustrate scale, not same-period benchmarking. The system states this.
9. **Session-only memory** of 5 turns that stores questions, not answers. Follow-ups that refer to a previous *answer value* rely on the planner rewriting the question.
10. **Latency and rate limits.** Free-tier Groq limits caused 429 retries; live RAG and hybrid answers took up to about 56 s in the smoke run. Calls are sequential.
11. **Reranker off by default.** The general-purpose MiniLM cross-encoder didn't help on 10-K data; no domain-tuned reranker was evaluated.
12. **Corpus is fixed.** New PDFs require a full index rebuild. Available fiscal years are configured in `AVAILABLE_FISCAL_YEARS`, and the routing prompt describes the current sources.

**Future work:**

- Larger gold set, including answer-level scoring (exact-match on figures, faithfulness) over many runs.
- Table-aware PDF extraction (keeping row/column structure) and table-specific chunks.
- A finance-tuned or larger reranker, evaluated on the same gold set; adaptive per-year depth for multi-year questions.
- Calibrating confidence thresholds on labelled answers.
- Deterministic computation of hybrid comparisons (extract both figures as structured JSON, compute in Python).
- Persistent, per-user conversation memory that includes answer summaries.
- Incremental indexing and automatic discovery of available fiscal years.
- Parallel SQL and RAG execution for hybrid questions when rate limits allow.
