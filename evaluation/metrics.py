"""Retrieval metrics for the gold set (pure functions, no I/O).

Relevance is text-based (see evaluation/gold_set.yaml): a retrieved chunk
satisfies an evidence group if its whitespace-normalized text contains one of
the group's patterns, and — when the group lists `docs` — it comes from one of
those fiscal-year reports.

Metrics per question (ranks are 1-based, over the retrieved list):
    hit@k         1 if ANY evidence group is satisfied within the top k
    recall@k      fraction of evidence groups satisfied within the top k
                  (equals hit@k for single-fact questions)
    all@k         1 if EVERY evidence group is satisfied within the top k
    rr            reciprocal rank of the first relevant chunk (0 if none)
Means of `rr` over questions give MRR.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from statistics import mean
from typing import Iterable, Sequence

_WHITESPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Collapse all whitespace runs to single spaces (PDF line breaks vary by chunker)."""
    return _WHITESPACE.sub(" ", text).strip()


@dataclass
class EvidenceGroup:
    patterns: list[str]
    docs: list[int] = field(default_factory=list)
    note: str = ""

    def matches(self, text: str, fiscal_year: int | None) -> bool:
        if self.docs and fiscal_year not in self.docs:
            return False
        normalized = normalize(text)
        return any(normalize(p) in normalized for p in self.patterns)


@dataclass
class GoldQuestion:
    id: str
    question: str
    category: str
    evidence: list[EvidenceGroup]
    fiscal_years: list[int] = field(default_factory=list)


@dataclass
class RetrievedItem:
    """Minimal view of a retrieved chunk needed for scoring."""

    text: str
    fiscal_year: int | None
    chunk_id: str = ""


def first_match_ranks(question: GoldQuestion, retrieved: Sequence[RetrievedItem]) -> list[int | None]:
    """For each evidence group, the 1-based rank of the first matching chunk (None if absent)."""
    ranks: list[int | None] = []
    for group in question.evidence:
        rank = next(
            (i for i, item in enumerate(retrieved, start=1) if group.matches(item.text, item.fiscal_year)),
            None,
        )
        ranks.append(rank)
    return ranks


def score_question(
    question: GoldQuestion, retrieved: Sequence[RetrievedItem], ks: Iterable[int]
) -> dict[str, float]:
    ranks = first_match_ranks(question, retrieved)
    found = [r for r in ranks if r is not None]
    scores: dict[str, float] = {"rr": 1.0 / min(found) if found else 0.0}
    for k in ks:
        within = [r is not None and r <= k for r in ranks]
        scores[f"hit@{k}"] = float(any(within))
        scores[f"recall@{k}"] = sum(within) / len(within)
        scores[f"all@{k}"] = float(all(within))
    return scores


def aggregate(per_question: list[dict[str, float]]) -> dict[str, float]:
    """Mean of every metric across questions (rr -> MRR)."""
    if not per_question:
        return {}
    keys = per_question[0].keys()
    result = {("MRR" if k == "rr" else k): mean(q[k] for q in per_question) for k in keys}
    result["n"] = float(len(per_question))
    return result
