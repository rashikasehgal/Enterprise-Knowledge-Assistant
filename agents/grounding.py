"""Grounding checks: does an answer actually follow from its evidence?

Two complementary, explainable checks feed the Validator's confidence:

1. Deterministic number check (always on, free):
   every figure in the answer must be traceable to the evidence — equal to
   an evidence number (allowing rounding and million/billion unit changes),
   or DERIVED from two evidence numbers (ratio, difference, percent change),
   which covers the comparisons hybrid answers compute. Years and citation
   markers are ignored.

2. LLM claim verification (configurable: ENABLE_LLM_VERIFICATION):
   one extra JSON-mode call splits the answer into atomic claims and judges
   each against the numbered sources it cites: supported / partially
   supported / unsupported. Catches unsupported non-numeric statements the
   number check can't see.

Plus citation coverage: the share of factual sentences carrying an [n]
marker, and detection of explicit "insufficient evidence" answers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import combinations
from typing import Iterable, Literal, Sequence

from agents.rag_agent import Citation, cited_source_numbers
from llm.llm import LLMError, generate
from utils.logger import get_logger

logger = get_logger(__name__)

Verdict = Literal["supported", "partially_supported", "unsupported"]

INSUFFICIENT_EVIDENCE_PREFIX = "Insufficient evidence"

# Numbers like 245,122 | 29.5 | 1,234.56 | 23% | $137.4 billion (scale captured separately).
_NUMBER = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(%|percent|thousand|million|billion|trillion|[mbk]n?\b)?",
    re.IGNORECASE,
)
_CITATION_MARKER = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "mn": 1e6, "billion": 1e9, "b": 1e9, "bn": 1e9, "trillion": 1e12}
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z$])")
_INSUFFICIENT_PATTERNS = re.compile(
    r"^\s*insufficient evidence|(?:sources|excerpts|documents|data)\s+(?:provided\s+)?(?:do|does)\s+not\s+(?:contain|include|mention|provide)|"
    r"(?:cannot|can't|unable to)\s+(?:be\s+)?(?:answer|determine|find)",
    re.IGNORECASE,
)
_RELATIVE_TOLERANCE = 0.006  # ~0.6%: allows "245.1 billion" for 245,122 million


@dataclass
class ClaimCheck:
    claim: str
    sources: list[int]
    verdict: Verdict
    explanation: str = ""


@dataclass
class GroundingReport:
    """Outcome of the grounding checks for one answer.

    Attributes:
        insufficient_evidence: The answer itself says the evidence doesn't
            answer the question.
        partial_answer: The answer cites evidence for part of the question
            but states that something (e.g. one year) is missing.
        numbers_checked: Figures found in the answer (years/markers excluded).
        unsupported_numbers: Figures not traceable to the evidence.
        citation_coverage: Share of factual sentences with an [n] marker
            (None when not applicable, e.g. SQL answers).
        claims: LLM claim verdicts (empty if LLM verification is off/failed).
        llm_verified: Whether LLM verification ran successfully.
    """

    insufficient_evidence: bool = False
    partial_answer: bool = False
    numbers_checked: list[str] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)
    citation_coverage: float | None = None
    claims: list[ClaimCheck] = field(default_factory=list)
    llm_verified: bool = False

    @property
    def supported_ratio(self) -> float | None:
        """Share of claims judged supported (partial counts half); None without LLM verification."""
        if not self.claims:
            return None
        score = sum(1.0 if c.verdict == "supported" else 0.5 if c.verdict == "partially_supported" else 0.0 for c in self.claims)
        return score / len(self.claims)

    @property
    def numbers_ok(self) -> bool:
        return not self.unsupported_numbers


# ----------------------------------------------------------------------------- numbers
def extract_numbers(text: str, ignore_years: bool = True) -> list[tuple[str, float]]:
    """(surface form, value) for each figure in `text`; citation markers and years skipped."""
    cleaned = _CITATION_MARKER.sub(" ", text)
    found: list[tuple[str, float]] = []
    for match in _NUMBER.finditer(cleaned):
        raw, unit = match.group(1), (match.group(2) or "").lower()
        value = float(raw.replace(",", ""))
        if cleaned[match.end(1): match.end(1) + 2].upper() in ("-K", "-Q"):
            continue  # "10-K" / "10-Q" are document names, not figures
        plain_integer = not unit and "," not in raw and "." not in raw
        if ignore_years and plain_integer and (1990 <= value <= 2100 or value <= 12):
            continue  # years, and small counts like "3 segments" / "Item 7"
        if unit in _SCALE:
            value *= _SCALE[unit]
        found.append((match.group(0).strip(), value))
    return found


def _close(a: float, b: float) -> bool:
    if a == b:
        return True
    return abs(a - b) <= _RELATIVE_TOLERANCE * max(abs(a), abs(b))


def _candidate_values(evidence_numbers: Iterable[float]) -> set[float]:
    """Evidence numbers, plus unit-shifted variants (tables are often 'in millions')."""
    values: set[float] = set()
    for n in evidence_numbers:
        values.update({n, n * 1e3, n * 1e6, n * 1e9, n / 1e3, n / 1e6})
    return values


def _derived_values(evidence_numbers: Sequence[float]) -> set[float]:
    """Ratios, differences and percent changes between pairs of evidence numbers."""
    unique = sorted({abs(n) for n in evidence_numbers if n})[:150]
    derived: set[float] = set()
    for a, b in combinations(unique, 2):
        small, large = (a, b) if a < b else (b, a)
        derived.update({large / small, small / large, large - small})
        derived.update({100 * (large - small) / small, 100 * (large - small) / large, 100 * small / large})
    return derived


def unsupported_numbers(answer: str, evidence_texts: Iterable[str], extra_numbers: Iterable[float] = ()) -> tuple[list[str], list[str]]:
    """Check every figure in `answer` against numbers appearing in the evidence.

    Returns:
        (all figures checked, figures that are neither present in nor derivable from the evidence)
    """
    evidence_numbers = [v for text in evidence_texts for _, v in extract_numbers(text, ignore_years=False)]
    evidence_numbers += list(extra_numbers)
    direct = _candidate_values(evidence_numbers)
    derived: set[float] | None = None

    checked, unsupported = [], []
    for surface, value in extract_numbers(answer):
        checked.append(surface)
        if any(_close(value, v) for v in direct):
            continue
        if derived is None:
            derived = _candidate_values(_derived_values(evidence_numbers))
        if any(_close(value, v) for v in derived):
            continue
        # Rounded figures ("about 106,000 times", "$2.3 million") — accept 2-significant-digit rounding.
        if any(_close(_round_sig(v, 2), value) or _close(_round_sig(v, 3), value) for v in direct | derived):
            continue
        unsupported.append(surface)
    return checked, unsupported


def _round_sig(value: float, digits: int) -> float:
    if value == 0:
        return 0.0
    from math import floor, log10

    return round(value, -int(floor(log10(abs(value)))) + digits - 1)


# ----------------------------------------------------------------------------- citations
def is_insufficient_evidence(answer: str) -> bool:
    """The answer declines to answer: starts with "Insufficient evidence", or says the
    sources lack the information without citing anything."""
    if answer.strip().lower().startswith(INSUFFICIENT_EVIDENCE_PREFIX.lower()):
        return True
    return bool(_INSUFFICIENT_PATTERNS.search(answer)) and not cited_source_numbers(answer)


def is_partial_answer(answer: str) -> bool:
    """The answer cites evidence for part of the question but says something is missing."""
    return (
        not is_insufficient_evidence(answer)
        and bool(_INSUFFICIENT_PATTERNS.search(answer))
        and bool(cited_source_numbers(answer))
    )


def citation_coverage(answer: str) -> float:
    """Share of factual sentences (containing a letter, not just a heading) that carry an [n] marker."""
    sentences = [s for s in _SENTENCE_SPLIT.split(answer.strip()) if re.search(r"[A-Za-z]{3}", s)]
    if not sentences:
        return 0.0
    return sum(1 for s in sentences if cited_source_numbers(s)) / len(sentences)


# ----------------------------------------------------------------------------- LLM verification
_VERIFY_SYSTEM_INSTRUCTION = """\
You are a strict fact-checker. You receive numbered source excerpts and an \
answer that cites them with markers like [1]. Split the answer into its \
atomic factual claims (at most 8; ignore hedges and pure restatements of the \
question). For each claim decide, using ONLY the sources:
- "supported": the cited source(s) (or, if none are cited, any source) state it, \
  allowing rounding and unit conversion (e.g. 245,122 million = 245.1 billion) \
  and simple arithmetic on figures that appear in the sources.
- "partially_supported": part is supported, part is not stated.
- "unsupported": not stated in the sources or contradicted by them.
Respond with JSON only: {"claims": [{"claim": "...", "sources": [1], \
"verdict": "supported|partially_supported|unsupported", "explanation": "short reason"}]}
"""


def llm_verify_claims(answer: str, citations: Sequence[Citation]) -> list[ClaimCheck]:
    """One JSON-mode LLM call judging each claim of `answer` against `citations`.

    Raises:
        LLMError: If the call fails or returns malformed JSON.
    """
    sources = "\n\n".join(
        f"[{c.number}] {c.source_document}, p.{c.start_page}-{c.end_page}:\n{c.text}" for c in citations
    )
    prompt = f"Sources:\n\n{sources}\n\nAnswer to check:\n{answer}\n\nReturn the JSON verdicts."
    import json

    raw = generate(prompt, system_instruction=_VERIFY_SYSTEM_INSTRUCTION, json_mode=True)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMError(f"Verifier returned invalid JSON: {raw[:200]!r}") from exc
    checks: list[ClaimCheck] = []
    for item in data.get("claims", []) if isinstance(data, dict) else []:
        verdict = str(item.get("verdict", "")).strip().lower().replace(" ", "_")
        if verdict not in ("supported", "partially_supported", "unsupported"):
            verdict = "unsupported"
        checks.append(
            ClaimCheck(
                claim=str(item.get("claim", "")).strip(),
                sources=[int(s) for s in item.get("sources", []) if str(s).isdigit()],
                verdict=verdict,  # type: ignore[arg-type]
                explanation=str(item.get("explanation", "")).strip(),
            )
        )
    return checks


def check_rag_answer(answer: str, citations: Sequence[Citation], use_llm: bool) -> GroundingReport:
    """Grounding report for a document-based answer."""
    report = GroundingReport(
        insufficient_evidence=is_insufficient_evidence(answer),
        partial_answer=is_partial_answer(answer),
    )
    if report.insufficient_evidence or not citations:
        return report
    cited = [c for c in citations if c.cited] or list(citations)
    report.numbers_checked, report.unsupported_numbers = unsupported_numbers(answer, [c.text for c in cited])
    report.citation_coverage = citation_coverage(answer)
    if use_llm:
        try:
            report.claims = llm_verify_claims(answer, citations)
            report.llm_verified = bool(report.claims)
        except LLMError as exc:
            logger.warning("LLM claim verification failed; using deterministic checks only: %s", exc)
    return report
