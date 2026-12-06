"""Live end-to-end smoke test against the real Groq LLM.

Usage (needs GROQ_API_KEY in .env; costs a few dozen LLM calls):
    python -m evaluation.run_live_smoke

Runs a fixed conversation through the real pipeline (one AssistantPipeline,
so follow-ups use memory) and checks each answer for the expected route and,
where applicable, for figures verified against the PDFs / database.
Writes evaluation/results/live_smoke.md. LLM output varies between runs, so
treat this as a smoke test, not a benchmark.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from datetime import datetime

from config import ENABLE_LLM_VERIFICATION, ENABLE_RERANKER, LLM_MODEL_NAME, PROJECT_ROOT
from evaluation.metrics import normalize
from pipeline import AssistantPipeline, PipelineError, build_shared_components

RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results" / "live_smoke.md"


@dataclass
class Case:
    name: str
    question: str
    expected_route: str
    # Each inner list = alternatives; every group must appear in the answer.
    must_contain: list[list[str]] = field(default_factory=list)
    expect_insufficient: bool = False


CASES = [
    Case("SQL aggregate", "What are our total sales by region?", "sql", [["725,457", "725457"]]),
    Case("SQL follow-up", "What about profit for those regions?", "sql", [["108,418", "108418"]]),
    Case("SQL with year", "What were our total sales in 2017?", "sql", [["733,215", "733215"]]),
    Case(
        "RAG failure case (FY2024 R&D)",
        "How much did Microsoft spend on research and development in fiscal year 2024?",
        "rag",
        [["29,510", "29.5 billion"]],
    ),
    Case(
        "RAG multi-year",
        "How did Microsoft's total revenue change from fiscal year 2022 to fiscal year 2024?",
        "rag",
        [["198,270", "198.3 billion"], ["245,122", "245.1 billion"]],
    ),
    Case(
        "RAG implicit year",
        "How many full-time employees did Microsoft have in the most recent fiscal year?",
        "rag",
        [["228,000"]],
    ),
    Case(
        "Hybrid comparison",
        "How does our total sales compare to Microsoft's total revenue in fiscal year 2024?",
        "hybrid",
        [["2,297,20", "2.3 million", "2.30 million"], ["245,122", "245.1 billion"]],
    ),
    Case("Out of scope", "What is Apple's revenue this year?", "out_of_scope"),
    Case(
        "Insufficient evidence",
        "How many Surface devices did Microsoft sell in fiscal year 2024?",
        "rag",
        expect_insufficient=True,
    ),
]


def main() -> None:
    sys.stdout.reconfigure(errors="replace", line_buffering=True)  # type: ignore[attr-defined]
    pipeline = AssistantPipeline.from_components(build_shared_components())
    rows, passed = [], 0
    for case in CASES:
        started = time.perf_counter()
        try:
            result = pipeline.ask(case.question)
        except PipelineError as exc:
            rows.append((case, False, f"ERROR ({exc.stage}): {exc}", None, time.perf_counter() - started))
            print(f"FAIL  {case.name}: {exc}")
            continue
        answer = normalize(result.answer).replace("$", "")
        problems = []
        if result.route != case.expected_route:
            problems.append(f"route {result.route} != {case.expected_route}")
        for group in case.must_contain:
            if not any(alt in answer for alt in group):
                problems.append(f"missing {group[0]}")
        if case.expect_insufficient and not result.validator_result.insufficient_evidence:
            problems.append("expected an insufficient-evidence answer")
        ok = not problems
        passed += ok
        rows.append((case, ok, "; ".join(problems) or "ok", result, time.perf_counter() - started))
        print(f"{'PASS' if ok else 'FAIL'}  {case.name}: route={result.route} "
              f"confidence={result.validator_result.confidence} {'; '.join(problems)}")

    lines = [
        "# Live end-to-end smoke test",
        "",
        f"Run: {datetime.now():%Y-%m-%d %H:%M} · model `{LLM_MODEL_NAME}` · reranker "
        f"{'on' if ENABLE_RERANKER else 'off'} · LLM verification {'on' if ENABLE_LLM_VERIFICATION else 'off'}",
        "",
        f"**{passed}/{len(CASES)} checks passed.** LLM output varies between runs.",
        "",
        "| Case | Pass | Route | Confidence | LLM calls | Seconds | Notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for case, ok, note, result, seconds in rows:
        route = result.route if result else "-"
        confidence = result.validator_result.confidence if result else "-"
        calls = result.llm_usage.calls if result else "-"
        lines.append(f"| {case.name} | {'✅' if ok else '❌'} | {route} | {confidence} | {calls} | {seconds:.1f} | {note} |")
    lines += ["", "## Answers", ""]
    for case, ok, note, result, _ in rows:
        lines += [f"### {case.name}", f"**Q:** {case.question}", ""]
        if result is None:
            lines += [f"_{note}_", ""]
            continue
        v = result.validator_result
        lines += [f"**A ({v.confidence}):** {v.answer}", ""]
        if v.rag_citations:
            lines.append(
                "Sources: "
                + "; ".join(
                    f"[{c.number}]{'*' if c.cited else ''} FY{c.fiscal_year} p.{c.start_page}"
                    + (f"-{c.end_page}" if c.end_page != c.start_page else "")
                    for c in v.rag_citations
                )
            )
        if v.sql_query:
            lines.append(f"SQL: `{' '.join(v.sql_query.split())}`")
        lines += [f"Why: {' | '.join(v.confidence_factors)}", ""]
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{passed}/{len(CASES)} passed. Wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
