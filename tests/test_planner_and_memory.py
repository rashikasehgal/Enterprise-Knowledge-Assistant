"""Planner parsing/routing behaviour and conversation memory."""

from __future__ import annotations

import json

import pytest

from agents.planner import Planner, PlannerError
from memory.conversation_memory import ConversationMemory, ConversationMemoryError


def test_parse_valid_sql_route():
    result = Planner._parse_response(
        '{"resolved_question": "Total sales?", "route": "SQL", "reasoning": "r"}', "Total sales?"
    )
    assert result.route == "sql"
    assert result.sql_subquestion is None and result.rag_subquestion is None


def test_parse_strips_markdown_fences():
    raw = '```json\n{"resolved_question": "q", "route": "rag"}\n```'
    assert Planner._parse_response(raw, "q").route == "rag"


def test_parse_hybrid_falls_back_to_resolved_question():
    raw = json.dumps({"resolved_question": "Compare X", "route": "hybrid", "sql_subquestion": "Our X?"})
    result = Planner._parse_response(raw, "Compare X")
    assert result.sql_subquestion == "Our X?"
    assert result.rag_subquestion == "Compare X"


@pytest.mark.parametrize(
    "raw",
    ["not json", '{"route": "sql"}', '{"resolved_question": "q", "route": "web"}'],
)
def test_parse_rejects_invalid_responses(raw):
    with pytest.raises(PlannerError):
        Planner._parse_response(raw, "q")


def test_classify_uses_json_mode_and_records_turn_by_default(fake_llm):
    planner = Planner()
    result = planner.classify("What was total sales in the West region?")
    assert result.route == "sql"
    assert fake_llm.calls[0]["json_mode"] is True
    assert len(planner.conversation_memory) == 1


def test_classify_without_recording_then_record_turn(fake_llm):
    planner = Planner()
    result = planner.classify("What was total sales in the West region?", record_turn=False)
    assert len(planner.conversation_memory) == 0
    planner.record_turn(result)
    assert planner.conversation_memory.get_recent_turns()[0].route == "sql"


def test_follow_up_is_resolved_from_history(fake_llm):
    planner = Planner()
    planner.classify("What was total sales in the West region?")
    follow_up = planner.classify("What about the East region?")
    assert follow_up.resolved_question == "What was total sales in the East region?"
    assert "West region" in fake_llm.calls[-1]["prompt"]


def test_memory_evicts_oldest_and_renders_context():
    memory = ConversationMemory(max_turns=2)
    for i in range(3):
        memory.add_turn(f"q{i}", f"resolved {i}", "sql")
    assert [t.resolved_question for t in memory.get_recent_turns()] == ["resolved 1", "resolved 2"]
    assert memory.as_prompt_context().startswith('1. User asked: "resolved 1"')
    memory.clear()
    assert memory.as_prompt_context() == ""


def test_memory_rejects_invalid_size():
    with pytest.raises(ConversationMemoryError):
        ConversationMemory(max_turns=0)


def test_parse_fiscal_years_validated_against_available_reports():
    raw = json.dumps({"resolved_question": "q", "route": "rag", "fiscal_years": [2024, "2022", 2019, "x"]})
    assert Planner._parse_response(raw, "q").fiscal_years == [2022, 2024]


def test_parse_out_of_scope_route_has_no_years():
    raw = json.dumps({"resolved_question": "Apple revenue?", "route": "out_of_scope", "fiscal_years": [2024]})
    result = Planner._parse_response(raw, "Apple revenue?")
    assert result.route == "out_of_scope" and result.fiscal_years == []
