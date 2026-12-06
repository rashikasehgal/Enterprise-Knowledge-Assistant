"""LLMClient: Groq request building, retry/rate-limit handling, JSON mode, usage."""

from __future__ import annotations

from types import SimpleNamespace

import groq
import httpx
import pytest

from llm import llm as llm_module
from llm.llm import (
    LLMClient,
    LLMConfigurationError,
    LLMError,
    LLMRateLimitError,
    _parse_duration_seconds,
)

_REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def _response(text: str, prompt_tokens: int = 10, completion_tokens: int = 5):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


def _status_error(cls, status: int, message: str = "error", headers: dict | None = None):
    response = httpx.Response(status, headers=headers or {}, request=_REQUEST)
    return cls(message, response=response, body=None)


class FakeSDK:
    """Mimics `groq.Groq().chat.completions.create`, replaying scripted outcomes."""

    def __init__(self, outcomes: list) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def sleeps(monkeypatch) -> list[float]:
    recorded: list[float] = []
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: recorded.append(s))
    return recorded


def _client(outcomes: list, **kwargs) -> tuple[LLMClient, FakeSDK]:
    sdk = FakeSDK(outcomes)
    return LLMClient(sdk_client=sdk, api_key=None, **kwargs), sdk


def test_missing_api_key_raises_configuration_error():
    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        LLMClient(api_key=None)


def test_generate_builds_chat_request_and_records_usage():
    client, sdk = _client([_response("  hello  ", 12, 3)], model_name="openai/gpt-oss-120b")
    assert client.generate("Hi", system_instruction="Be brief.") == "hello"

    request = sdk.requests[0]
    assert request["model"] == "openai/gpt-oss-120b"
    assert request["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
    ]
    assert "response_format" not in request
    usage = client.usage_snapshot()
    assert (usage.calls, usage.prompt_tokens, usage.completion_tokens) == (1, 12, 3)


@pytest.mark.parametrize("effort, sent", [("low", True), ("", False)])
def test_reasoning_effort_is_optional(effort, sent):
    client, sdk = _client([_response("ok")], reasoning_effort=effort)
    client.generate("Hi")
    assert ("reasoning_effort" in sdk.requests[0]) is sent


def test_json_mode_sets_response_format_and_mentions_json():
    client, sdk = _client([_response('{"ok": true}')])
    assert client.generate_json("Say ok") == {"ok": True}
    request = sdk.requests[0]
    assert request["response_format"] == {"type": "json_object"}
    # Groq requires the word "json" somewhere in the messages for JSON mode.
    assert any("json" in m["content"].lower() for m in request["messages"])


def test_generate_json_rejects_non_object():
    client, _ = _client([_response("[1, 2]")])
    with pytest.raises(LLMError, match="not an object"):
        client.generate_json("Return JSON")


def test_rate_limit_retries_after_suggested_delay(sleeps):
    rate_limited = _status_error(groq.RateLimitError, 429, headers={"retry-after": "2"})
    client, sdk = _client([rate_limited, _response("ok")])
    assert client.generate("Hi") == "ok"
    assert len(sdk.requests) == 2
    assert sleeps and sleeps[0] == pytest.approx(2.25)


def test_rate_limit_uses_message_delay_when_header_missing(sleeps):
    rate_limited = _status_error(groq.RateLimitError, 429, "Please try again in 1.5s.")
    client, _ = _client([rate_limited, _response("ok")])
    assert client.generate("Hi") == "ok"
    assert sleeps[0] == pytest.approx(1.75)


def test_rate_limit_with_long_wait_fails_fast(sleeps):
    exhausted = _status_error(groq.RateLimitError, 429, "Please try again in 7m12s.")
    client, sdk = _client([exhausted], max_retry_wait_seconds=30)
    with pytest.raises(LLMRateLimitError, match="Try again in about 432s"):
        client.generate("Hi")
    assert len(sdk.requests) == 1 and sleeps == []


def test_auth_error_is_not_retried(sleeps):
    client, sdk = _client([_status_error(groq.AuthenticationError, 401)])
    with pytest.raises(LLMConfigurationError, match="401"):
        client.generate("Hi")
    assert len(sdk.requests) == 1 and sleeps == []


def test_server_errors_retry_then_give_up(sleeps):
    errors = [_status_error(groq.InternalServerError, 503) for _ in range(3)]
    client, sdk = _client(errors, max_retries=3)
    with pytest.raises(LLMError, match="503"):
        client.generate("Hi")
    assert len(sdk.requests) == 3
    assert sleeps == [1.0, 2.0]


def test_connection_error_is_retried(sleeps):
    client, sdk = _client([groq.APIConnectionError(request=_REQUEST), _response("ok")])
    assert client.generate("Hi") == "ok"
    assert len(sdk.requests) == 2


def test_empty_response_raises():
    client, _ = _client([_response("   ")])
    with pytest.raises(LLMError, match="empty response"):
        client.generate("Hi")


def test_chat_maps_legacy_model_role():
    client, sdk = _client([_response("ok")])
    client.chat([{"role": "user", "content": "a"}, {"role": "model", "content": "b"}])
    assert [m["role"] for m in sdk.requests[0]["messages"]] == ["user", "assistant"]


@pytest.mark.parametrize(
    "text, seconds",
    [("7.66s", 7.66), ("1m23.5s", 83.5), ("450ms", 0.45), ("1h2m", 3720.0)],
)
def test_parse_duration(text, seconds):
    assert _parse_duration_seconds(text) == pytest.approx(seconds)


def test_shared_client_can_be_injected_and_reset():
    client, _ = _client([_response("ok")])
    llm_module.set_llm_client(client)
    try:
        assert llm_module.get_llm_client() is client
        assert llm_module.generate("Hi") == "ok"
    finally:
        llm_module.set_llm_client(None)


def test_typographic_spaces_and_hyphens_are_normalized():
    client, _ = _client([_response("$2.3\u202fmillion, AI\u2011powered,\u00a0ok")])
    assert client.generate("Hi") == "$2.3 million, AI-powered, ok"
