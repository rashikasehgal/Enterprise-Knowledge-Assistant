"""Retrieval evaluation: original dense-only pipeline vs. the improved stages.

Usage (from the project root):
    python -m evaluation.run_retrieval_eval            # all configurations
    python -m evaluation.run_retrieval_eval --quick    # skip the reranker configs

Prerequisites:
    * data/vector_store/        improved index  (python -m ingestion.build_vector_store)
    * evaluation/baseline_index original index  (python -m ingestion.build_vector_store --legacy)

No LLM is involved — results are deterministic and cost nothing to rerun.
Writes evaluation/results/retrieval_eval.json and retrieval_eval.md.

Configurations
    baseline_dense     ORIGINAL system: legacy chunks (1,800-char windows,
                       section-wide page ranges) + BGE/FAISS cosine top-k.
    dense              new page-accurate contextual chunks, dense only
    bm25               new chunks, BM25 only
    hybrid_rrf         dense + BM25 fused with Reciprocal Rank Fusion
    hybrid_rrf_year    + year-aware / per-report retrieval   (APP DEFAULT)
    rerank_replace     + cross-encoder (MiniLM), order by reranker only
    rerank_fuse        + cross-encoder (MiniLM), RRF of hybrid and reranker
                       rankings  (optional: ENABLE_RERANKER=true)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import yaml

from config import PROJECT_ROOT, VECTOR_STORE_DIR
from database.vector_store import FAISSVectorStore
from evaluation.metrics import (
    EvidenceGroup,
    GoldQuestion,
    RetrievedItem,
    aggregate,
    first_match_ranks,
    normalize,
    score_question,
)
from ingestion.embeddings import EmbeddingModel
from retrieval.hybrid_retriever import CrossEncoderReranker, HybridRetriever, RetrievalConfig

EVAL_DIR = PROJECT_ROOT / "evaluation"
GOLD_PATH = EVAL_DIR / "gold_set.yaml"
BASELINE_DIR = EVAL_DIR / "baseline_index"
RESULTS_DIR = EVAL_DIR / "results"
KS = (1, 3, 5, 10)
RETRIEVE_K = 10


@dataclass
class EvalConfig:
    name: str
    description: str
    index_dir: Path
    retrieval: RetrievalConfig


def load_gold(path: Path = GOLD_PATH) -> list[GoldQuestion]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))["questions"]
    return [
        GoldQuestion(
            id=q["id"],
            question=q["question"],
            category=q["category"],
            fiscal_years=q.get("fiscal_years", []),
            evidence=[
                EvidenceGroup(patterns=g["patterns"], docs=g.get("docs", []), note=g.get("note", ""))
                for g in q["evidence"]
            ],
        )
        for q in raw
    ]


def check_gold_answerable(gold: list[GoldQuestion], store: FAISSVectorStore) -> None:
    """Fail loudly if any evidence pattern doesn't occur in any chunk of the index."""
    texts = [normalize(m["text"]) for m in store.metadata()]
    missing = [
        (q.id, p)
        for q in gold
        for g in q.evidence
        for p in g.patterns[:1]
        if not any(normalize(p) in t for t in texts)
    ]
    if missing:
        raise SystemExit(f"Gold patterns not found in the indexed corpus: {missing}")


def configurations(include_reranker: bool) -> list[EvalConfig]:
    off = dict(use_reranker=False, year_aware=False, top_k=RETRIEVE_K)
    configs = [
        EvalConfig("baseline_dense", "Original: legacy chunks, dense only", BASELINE_DIR,
                   RetrievalConfig(use_bm25=False, **off)),
        EvalConfig("dense", "New chunks, dense only", VECTOR_STORE_DIR,
                   RetrievalConfig(use_bm25=False, **off)),
        EvalConfig("bm25", "New chunks, BM25 only", VECTOR_STORE_DIR,
                   RetrievalConfig(use_dense=False, **off)),
        EvalConfig("hybrid_rrf", "Dense + BM25, RRF", VECTOR_STORE_DIR, RetrievalConfig(**off)),
        EvalConfig("hybrid_rrf_year", "Dense + BM25, RRF, year-aware (app default)", VECTOR_STORE_DIR,
                   RetrievalConfig(use_reranker=False, top_k=RETRIEVE_K)),
    ]
    if include_reranker:
        configs += [
            EvalConfig("rerank_replace", "+ MiniLM cross-encoder, reranker order only", VECTOR_STORE_DIR,
                       RetrievalConfig(rerank_mode="replace", top_k=RETRIEVE_K)),
            EvalConfig("rerank_fuse", "+ MiniLM cross-encoder, fused with hybrid order", VECTOR_STORE_DIR,
                       RetrievalConfig(rerank_mode="fuse", top_k=RETRIEVE_K)),
        ]
    return configs


def evaluate(
    gold: list[GoldQuestion],
    configs: list[EvalConfig],
    embedding_model: EmbeddingModel,
    reranker: CrossEncoderReranker | None,
) -> dict:
    stores: dict[Path, FAISSVectorStore] = {}
    report: dict = {"configs": {}, "questions": {q.id: {"question": q.question, "category": q.category} for q in gold}}
    for cfg in configs:
        if cfg.index_dir not in stores:
            store = FAISSVectorStore(
                index_path=cfg.index_dir / "faiss_index.bin",
                metadata_path=cfg.index_dir / "chunk_metadata.json",
            )
            store.load()
            check_gold_answerable(gold, store)
            stores[cfg.index_dir] = store
        retriever = HybridRetriever(
            stores[cfg.index_dir],
            embedding_model,
            reranker=reranker if cfg.retrieval.use_reranker else None,
            config=cfg.retrieval,
        )
        per_question, timings = [], []
        for q in gold:
            started = time.perf_counter()
            outcome = retriever.retrieve(q.question)
            timings.append(time.perf_counter() - started)
            items = [RetrievedItem(r.text, r.fiscal_year, r.chunk_id) for r in outcome.results[:RETRIEVE_K]]
            scores = score_question(q, items, KS)
            per_question.append(scores)
            report["questions"][q.id][cfg.name] = {
                "first_relevant_ranks": first_match_ranks(q, items),
                "years_used": outcome.fiscal_years,
                **scores,
            }
        by_category: dict[str, dict] = {}
        for category in sorted({q.category for q in gold}):
            rows = [s for q, s in zip(gold, per_question) if q.category == category]
            by_category[category] = aggregate(rows)
        report["configs"][cfg.name] = {
            "description": cfg.description,
            "overall": aggregate(per_question),
            "by_category": by_category,
            "mean_seconds_per_query": mean(timings),
        }
        overall = report["configs"][cfg.name]["overall"]
        print(
            f"{cfg.name:18} hit@1={overall['hit@1']:.3f} hit@5={overall['hit@5']:.3f} "
            f"recall@5={overall['recall@5']:.3f} all@5={overall['all@5']:.3f} "
            f"MRR={overall['MRR']:.3f}  ({mean(timings):.2f}s/query)"
        )
    return report


def to_markdown(report: dict, gold: list[GoldQuestion]) -> str:
    names = list(report["configs"])
    lines = [
        "# Retrieval evaluation",
        "",
        f"{len(gold)} gold questions (evaluation/gold_set.yaml). Relevance = the chunk text contains the",
        "verified answer string. recall@k = share of required evidence (one per fiscal year for",
        "multi-year questions) found in the top k; all@k = every required piece found; MRR over top 10.",
        "",
        "## Overall",
        "",
        "| Config | Description | hit@1 | hit@3 | hit@5 | recall@5 | all@5 | recall@10 | MRR | s/query |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for n in names:
        c = report["configs"][n]
        o = c["overall"]
        lines.append(
            f"| {n} | {c['description']} | {o['hit@1']:.3f} | {o['hit@3']:.3f} | {o['hit@5']:.3f} | "
            f"{o['recall@5']:.3f} | {o['all@5']:.3f} | {o['recall@10']:.3f} | {o['MRR']:.3f} | "
            f"{c['mean_seconds_per_query']:.2f} |"
        )
    lines += ["", "## recall@5 by category", ""]
    categories = sorted({q.category for q in gold})
    lines.append("| Config | " + " | ".join(f"{c} (n={sum(q.category == c for q in gold)})" for c in categories) + " |")
    lines.append("|---|" + "---|" * len(categories))
    for n in names:
        row = report["configs"][n]["by_category"]
        lines.append(f"| {n} | " + " | ".join(f"{row[c]['recall@5']:.3f}" for c in categories) + " |")
    lines += [
        "",
        "## First relevant rank per question (— = not in top 10; multi-year lists one rank per year)",
        "",
        "| Question | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for q in gold:
        cells = []
        for n in names:
            ranks = report["questions"][q.id][n]["first_relevant_ranks"]
            cells.append(",".join("—" if r is None else str(r) for r in ranks))
        lines.append(f"| `{q.id}` ({q.category}) | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    sys.stdout.reconfigure(errors="replace", line_buffering=True)  # type: ignore[attr-defined]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="Skip the cross-encoder configurations.")
    args = parser.parse_args()

    if not (BASELINE_DIR / "faiss_index.bin").exists():
        raise SystemExit(
            "Baseline index missing. Build it with: python -m ingestion.build_vector_store --legacy"
        )
    gold = load_gold()
    embedding_model = EmbeddingModel()
    reranker = None if args.quick else CrossEncoderReranker()
    report = evaluate(gold, configurations(include_reranker=not args.quick), embedding_model, reranker)
    report["reranker_model"] = reranker.model_name if reranker else None

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "retrieval_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RESULTS_DIR / "retrieval_eval.md").write_text(to_markdown(report, gold), encoding="utf-8")
    print(f"\nWrote {RESULTS_DIR / 'retrieval_eval.md'}")


if __name__ == "__main__":
    main()
