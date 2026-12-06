"""Grounding checks: number tracing, citation coverage, abstention, LLM verifier parsing."""

from __future__ import annotations

import json

import pytest

from agents.grounding import (
    check_rag_answer,
    citation_coverage,
    extract_numbers,
    is_insufficient_evidence,
    unsupported_numbers,
)
from agents.rag_agent import Citation

SOURCE = "Research and development $ 29,510 $ 27,195 9% As a percent of revenue 12% 13%"


def _citation(n: int, text: str = SOURCE, cited: bool = True) -> Citation:
    return Citation("NASDAQ_MSFT_2024.pdf", "OPERATING EXPENSES", 34, 34, 0.9, n, f"c{n}", text, cited)


def test_extract_numbers_skips_years_markers_and_doc_names():
    numbers = [s for s, _ in extract_numbers("In fiscal 2024 [1] the 10-K shows $29,510 million, up 9% across 3 segments.")]
    assert numbers == ["29,510 million", "9%"]


@pytest.mark.parametrize(
    "answer",
    [
        "R&D was $29,510 million [1].",
        "R&D was about $29.5 billion [1].",  # unit conversion + rounding
        "R&D grew 9% to $29,510 million [1].",
        "R&D rose by $2,315 million [1].",  # derived: 29,510 - 27,195
        "R&D was 1.09 times the prior year [1].",  # derived ratio
    ],
)
def test_supported_numbers(answer):
    _, unsupported = unsupported_numbers(answer, [SOURCE])
    assert unsupported == []


def test_unsupported_number_is_flagged():
    _, unsupported = unsupported_numbers("R&D was $31,400 million [1].", [SOURCE])
    assert unsupported == ["31,400 million"]


def test_sql_style_check_with_extra_numbers():
    _, unsupported = unsupported_numbers("Total sales were $2,297,200.86.", [], extra_numbers=[2297200.8603])
    assert unsupported == []


def test_insufficient_evidence_detection():
    assert is_insufficient_evidence("Insufficient evidence: the excerpts do not state FY2024 R&D.")
    assert is_insufficient_evidence("The provided sources do not contain information on R&D.")
    assert not is_insufficient_evidence("R&D was $29,510 million [1].")


def test_citation_coverage():
    assert citation_coverage("Revenue grew [1]. Costs rose. Margin fell [2].") == pytest.approx(2 / 3)
    assert citation_coverage("") == 0.0


def test_check_rag_answer_uses_llm_verdicts(install_llm):
    def verifier(prompt, system, json_mode):
        assert json_mode and "fact-checker" in system
        return json.dumps(
            {
                "claims": [
                    {"claim": "R&D was $29,510M", "sources": [1], "verdict": "supported"},
                    {"claim": "It doubled", "sources": [1], "verdict": "Unsupported"},
                ]
            }
        )

    install_llm(verifier)
    report = check_rag_answer("R&D was $29,510 million [1]. It doubled [1].", [_citation(1)], use_llm=True)
    assert report.llm_verified
    assert [c.verdict for c in report.claims] == ["supported", "unsupported"]
    assert report.supported_ratio == pytest.approx(0.5)
    assert report.numbers_ok and report.citation_coverage == 1.0


def test_check_rag_answer_survives_verifier_failure(install_llm):
    install_llm(lambda p, s, j: "not json")
    report = check_rag_answer("R&D was $29,510 million [1].", [_citation(1)], use_llm=True)
    assert not report.llm_verified and report.supported_ratio is None
    assert report.numbers_ok


def test_check_rag_answer_skips_checks_for_abstentions(fake_llm):
    report = check_rag_answer("Insufficient evidence: not in the excerpts.", [_citation(1)], use_llm=True)
    assert report.insufficient_evidence
    assert fake_llm.calls == []
