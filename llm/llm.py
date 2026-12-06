"""
llm/llm.py

The single point of contact between the application and the underlying
LLM provider (currently Groq, default model openai/gpt-oss-120b).

Every agent (Planner, SQL Agent, RAG Agent, Validator) must call the LLM
only through `LLMClient` (or the module-level `generate()` /
`generate_json()` convenience functions) defined here — never import the
Groq SDK anywhere else in the codebase. This is what lets the underlying
model or provider be swapped later by editing only this file.

All agents share ONE client instance (`get_llm_client()`), so retry
handling, optional pacing, and usage accounting are process-wide rather
than per agent.

Usage:
    from llm.llm import generate, generate_json

    answer = generate("What is 2 + 2?")
    data = generate_json('Reply with JSON: {"ok": true}')
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

import groq

from config import (
    GROQ_API_KEY,
    LLM_MAX_OUTPUT_TOKENS,
    LLM_MAX_RETRIES,
    LLM_MAX_RETRY_WAIT_SECONDS,
    LLM_MIN_SECONDS_BETWEEN_CALLS,
    LLM_MODEL_NAME,
    LLM_REASONING_EFFORT,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
)
from utils.logger import get_logger

logger = get_logger(__name__)

# Transient HTTP statuses worth retrying. 498 is Groq's "capacity
# exceeded" status for flex-tier requests. Client errors (400 bad
# request, 401 auth, 404 unknown model) are NOT retried, since retrying
# them would just fail again identically.
_RETRYABLE_STATUS_CODES = {429, 498, 500, 502, 503, 504}

# Groq's 429 error message says e.g. "Please try again in 7.66s" or
# "... in 1m23.5s" or "... in 450ms". Used as a fallback when the
# `retry-after` header is absent.
_TRY_AGAIN_PATTERN = re.compile(r"try again in\s+((?:\d+(?:\.\d+)?(?:h|ms|m|s))+)", re.IGNORECASE)
_DURATION_PART_PATTERN = re.compile(r"(\d+(?:\.\d+)?)(h|ms|m|s)")
_DURATION_UNIT_SECONDS = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}


class LLMError(Exception):
    """Raised when the LLM cannot be reached or returns an unusable response."""


class LLMConfigurationError(LLMError):
    """Raised when the LLM client is misconfigured (missing/invalid API key, unknown model)."""


class LLMRateLimitError(LLMError):
    """Raised when the provider's rate limit is hit and retrying isn't worthwhile."""


@dataclass
class LLMUsage:
    """Cumulative LLM usage counters (per thread — see `LLMClient.usage_snapshot`)."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def minus(self, earlier: "LLMUsage") -> "LLMUsage":
        """Usage accrued since an earlier snapshot."""
        return LLMUsage(
            calls=self.calls - earlier.calls,
            prompt_tokens=self.prompt_tokens - earlier.prompt_tokens,
            completion_tokens=self.completion_tokens - earlier.completion_tokens,
        )

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


# Typographic characters some models (e.g. gpt-oss) use inside numbers and
# words — "$2.3 million", "AI‑powered" — mapped to plain
# equivalents so answers display and copy cleanly everywhere (including
# legacy Windows consoles) and numbers stay easy to match.
_TEXT_NORMALIZATION = str.maketrans(
    {
        " ": " ",  # no-break space
        " ": " ",  # figure space
        " ": " ",  # thin space
        " ": " ",  # narrow no-break space
        "‑": "-",  # non-breaking hyphen
    }
)


def _normalize_text(text: str) -> str:
    return text.translate(_TEXT_NORMALIZATION).strip()


def _parse_duration_seconds(text: str) -> float | None:
    """Parse a Groq-style duration such as "7.66s", "1m23.5s" or "450ms"."""
    parts = _DURATION_PART_PATTERN.findall(text)
    if not parts:
        return None
    return sum(float(value) * _DURATION_UNIT_SECONDS[unit] for value, unit in parts)


def _suggested_retry_seconds(exc: groq.APIStatusError) -> float | None:
    """Best-effort extraction of how long the API asks us to wait.

    Prefers the standard `retry-after` header (seconds), then falls back
    to the "try again in ..." phrase in Groq's error message.
    """
    retry_after = exc.response.headers.get("retry-after") if exc.response is not None else None
    if retry_after:
        try:
            return float(retry_after)
        except ValueError:
            pass
    match = _TRY_AGAIN_PATTERN.search(str(exc))
    if match:
        return _parse_duration_seconds(match.group(1))
    return None


class LLMClient:
    """
    Thin wrapper around the Groq chat-completions API exposing a minimal,
    provider-agnostic interface: `generate` (single prompt), `generate_json`
    (JSON-mode output parsed to a dict) and `chat` (multi-turn messages).

    Thread-safe: one instance is shared by all agents and, in the
    Streamlit app, by all browser sessions.
    """

    def __init__(
        self,
        model_name: str = LLM_MODEL_NAME,
        temperature: float = LLM_TEMPERATURE,
        max_output_tokens: int = LLM_MAX_OUTPUT_TOKENS,
        max_retries: int = LLM_MAX_RETRIES,
        api_key: Optional[str] = GROQ_API_KEY,
        min_seconds_between_calls: float = LLM_MIN_SECONDS_BETWEEN_CALLS,
        max_retry_wait_seconds: float = LLM_MAX_RETRY_WAIT_SECONDS,
        timeout_seconds: float = LLM_TIMEOUT_SECONDS,
        reasoning_effort: str = LLM_REASONING_EFFORT,
        sdk_client: Any | None = None,
    ) -> None:
        """
        Args:
            model_name: Groq model identifier, e.g. "openai/gpt-oss-120b".
            temperature: Default sampling temperature. 0.0 = deterministic,
                preferred for SQL generation and grounded synthesis.
            max_output_tokens: Upper bound on generated tokens per call.
            max_retries: Total attempts per call (transient errors only).
            api_key: Groq API key. Defaults to GROQ_API_KEY from config
                (loaded from .env).
            min_seconds_between_calls: Optional proactive spacing between
                the start of consecutive calls. 0 disables it.
            max_retry_wait_seconds: Longest provider-suggested wait we're
                willing to sleep through before retrying; longer waits
                (e.g. an exhausted daily quota) fail fast instead.
            timeout_seconds: Per-request HTTP timeout.
            reasoning_effort: "low" | "medium" | "high" for reasoning
                models (gpt-oss); empty string = parameter not sent.
            sdk_client: Injected Groq SDK client, for testing only.

        Raises:
            LLMConfigurationError: If no API key is available.
        """
        if sdk_client is None and not api_key:
            raise LLMConfigurationError(
                "GROQ_API_KEY is not set. Add it to your .env file "
                "(see .env.example) before using the LLM client."
            )

        self.model_name = model_name
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_retries = max(1, max_retries)
        self.min_seconds_between_calls = min_seconds_between_calls
        self.max_retry_wait_seconds = max_retry_wait_seconds
        self.reasoning_effort = reasoning_effort

        # SDK-level retries are disabled so retry policy lives in one
        # place (this class) and is visible in our logs.
        self._client = sdk_client or groq.Groq(
            api_key=api_key, max_retries=0, timeout=timeout_seconds
        )

        self._throttle_lock = threading.Lock()
        self._last_call_time: float | None = None
        self._usage_local = threading.local()

        logger.info(
            "LLMClient initialized (provider=groq, model=%s, temperature=%s, "
            "reasoning_effort=%s, min_seconds_between_calls=%s)",
            self.model_name,
            self.temperature,
            self.reasoning_effort or "-",
            self.min_seconds_between_calls,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> str:
        """
        Generate a single text completion for the given prompt.

        Args:
            prompt: The user-facing prompt text.
            system_instruction: Optional system message that shapes the
                model's behavior.
            temperature: Optional per-call override of the default
                sampling temperature.
            json_mode: If True, constrain the output to a single valid
                JSON object (Groq `response_format={"type": "json_object"}`).

        Returns:
            The model's text response, stripped of surrounding whitespace.

        Raises:
            LLMError: If the request fails after all retries or returns
                no usable text.
        """
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be a non-empty string.")

        messages: list[dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        return self._complete(messages, temperature=temperature, json_mode=json_mode)

    def generate_json(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> dict[str, Any]:
        """Generate a JSON object (JSON mode) and parse it into a dict.

        Raises:
            LLMError: If the call fails or the output isn't a JSON object.
        """
        raw = self.generate(
            prompt, system_instruction=system_instruction, temperature=temperature, json_mode=True
        )
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMError(f"LLM did not return valid JSON: {raw[:200]!r}") from exc
        if not isinstance(data, dict):
            raise LLMError(f"LLM returned JSON that is not an object: {raw[:200]!r}")
        return data

    def chat(
        self,
        messages: list[dict[str, str]],
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> str:
        """Multi-turn completion.

        Args:
            messages: List of {"role": "user"|"assistant", "content": str}.
                The legacy role name "model" is accepted as "assistant".
            system_instruction: Optional system message prepended to the turns.
            temperature: Optional per-call temperature override.
            json_mode: Constrain output to a JSON object.
        """
        if not messages:
            raise ValueError("messages must be a non-empty list.")
        converted: list[dict[str, str]] = []
        if system_instruction:
            converted.append({"role": "system", "content": system_instruction})
        for message in messages:
            role = "assistant" if message["role"] == "model" else message["role"]
            converted.append({"role": role, "content": message["content"]})
        return self._complete(converted, temperature=temperature, json_mode=json_mode)

    def usage_snapshot(self) -> LLMUsage:
        """Cumulative usage for the CURRENT thread.

        Per-thread so concurrent Streamlit sessions don't pollute each
        other's numbers: take a snapshot before and after a pipeline run
        and diff them with `LLMUsage.minus`.
        """
        usage: LLMUsage = getattr(self._usage_local, "usage", None) or LLMUsage()
        return LLMUsage(usage.calls, usage.prompt_tokens, usage.completion_tokens)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _record_usage(self, response: Any) -> None:
        usage: LLMUsage | None = getattr(self._usage_local, "usage", None)
        if usage is None:
            usage = LLMUsage()
            self._usage_local.usage = usage
        usage.calls += 1
        response_usage = getattr(response, "usage", None)
        if response_usage is not None:
            usage.prompt_tokens += int(getattr(response_usage, "prompt_tokens", 0) or 0)
            usage.completion_tokens += int(getattr(response_usage, "completion_tokens", 0) or 0)

    def _throttle(self) -> None:
        """Optional proactive spacing between calls (disabled when 0)."""
        if self.min_seconds_between_calls <= 0:
            return
        with self._throttle_lock:
            if self._last_call_time is not None:
                remaining = self.min_seconds_between_calls - (time.monotonic() - self._last_call_time)
                if remaining > 0:
                    logger.info("Throttling: waiting %.1fs between LLM calls.", remaining)
                    time.sleep(remaining)
            self._last_call_time = time.monotonic()

    def _backoff_seconds(self, attempt: int) -> float:
        return float(min(2 ** (attempt - 1), self.max_retry_wait_seconds))  # 1s, 2s, 4s, ...

    def _complete(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float],
        json_mode: bool,
    ) -> str:
        if json_mode and not any("json" in m["content"].lower() for m in messages):
            # Groq rejects JSON mode unless the prompt mentions JSON.
            messages = [{"role": "system", "content": "Respond with a single JSON object."}, *messages]

        request: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_output_tokens,
        }
        if json_mode:
            request["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            # Reasoning models return their reasoning separately from
            # `message.content`, so answers stay clean.
            request["reasoning_effort"] = self.reasoning_effort

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                response = self._client.chat.completions.create(**request)
            except groq.RateLimitError as exc:
                last_error = exc
                suggested = _suggested_retry_seconds(exc)
                wait_seconds = suggested if suggested is not None else self._backoff_seconds(attempt)
                if attempt >= self.max_retries or wait_seconds > self.max_retry_wait_seconds:
                    logger.error("Groq rate limit hit (suggested wait=%s): %s", suggested, exc)
                    hint = f" Try again in about {wait_seconds:.0f}s." if suggested else ""
                    raise LLMRateLimitError(
                        f"Groq rate limit reached for model {self.model_name}.{hint}"
                    ) from exc
                self._log_retry("rate limit (429)", attempt, wait_seconds, suggested is not None)
                time.sleep(wait_seconds + 0.25)
                continue
            except groq.APIConnectionError as exc:  # includes APITimeoutError
                last_error = exc
                if attempt >= self.max_retries:
                    break
                wait_seconds = self._backoff_seconds(attempt)
                self._log_retry(type(exc).__name__, attempt, wait_seconds, False)
                time.sleep(wait_seconds)
                continue
            except groq.APIStatusError as exc:
                last_error = exc
                status = exc.status_code
                if status == 401:
                    raise LLMConfigurationError(
                        "Groq rejected the API key (401). Check GROQ_API_KEY in your .env file."
                    ) from exc
                if status == 404:
                    raise LLMConfigurationError(
                        f"Groq model {self.model_name!r} not found (404). Check LLM_MODEL_NAME."
                    ) from exc
                # JSON mode: Groq returns 400 json_validate_failed if the model
                # produced malformed JSON — a fresh sample usually fixes it.
                json_failure = status == 400 and "json_validate_failed" in str(exc)
                if (status in _RETRYABLE_STATUS_CODES or json_failure) and attempt < self.max_retries:
                    wait_seconds = _suggested_retry_seconds(exc) or self._backoff_seconds(attempt)
                    wait_seconds = min(wait_seconds, self.max_retry_wait_seconds)
                    self._log_retry(f"status={status}", attempt, wait_seconds, False)
                    time.sleep(wait_seconds)
                    continue
                logger.error("Groq call failed (status=%s): %s", status, exc)
                raise LLMError(f"Groq API error (status={status}): {exc}") from exc

            self._record_usage(response)
            choice = response.choices[0] if response.choices else None
            text = choice.message.content if choice is not None else None
            if not text or not text.strip():
                raise LLMError(
                    "LLM returned an empty response "
                    f"(finish_reason={getattr(choice, 'finish_reason', None)!r})."
                )
            logger.info(
                "LLM generation succeeded on attempt %d/%d (model=%s, json_mode=%s, "
                "response_len=%d)",
                attempt,
                self.max_retries,
                self.model_name,
                json_mode,
                len(text),
            )
            return _normalize_text(text)

        raise LLMError(f"LLM generation failed after {self.max_retries} attempts: {last_error}")

    def _log_retry(self, reason: str, attempt: int, wait_seconds: float, api_suggested: bool) -> None:
        logger.warning(
            "Transient LLM error (%s) on attempt %d/%d; retrying in %.1fs (%s).",
            reason,
            attempt,
            self.max_retries,
            wait_seconds,
            "API-suggested" if api_suggested else "backoff",
        )


# ---------------------------------------------------------------------------
# Shared, lazily-created client used by every agent.
# ---------------------------------------------------------------------------
_default_client: Optional[LLMClient] = None
_default_client_lock = threading.Lock()


def get_llm_client() -> LLMClient:
    """Return the process-wide shared `LLMClient`, creating it on first use.

    Raises:
        LLMConfigurationError: If GROQ_API_KEY is not configured.
    """
    global _default_client
    if _default_client is None:
        with _default_client_lock:
            if _default_client is None:
                _default_client = LLMClient()
    return _default_client


def set_llm_client(client: Optional[LLMClient]) -> None:
    """Replace (or with None, reset) the shared client — for tests/injection."""
    global _default_client
    with _default_client_lock:
        _default_client = client


def generate(
    prompt: str,
    system_instruction: Optional[str] = None,
    json_mode: bool = False,
) -> str:
    """Generate a completion using the shared client."""
    return get_llm_client().generate(
        prompt, system_instruction=system_instruction, json_mode=json_mode
    )


def generate_json(prompt: str, system_instruction: Optional[str] = None) -> dict[str, Any]:
    """Generate and parse a JSON object using the shared client."""
    return get_llm_client().generate_json(prompt, system_instruction=system_instruction)


if __name__ == "__main__":
    # Manual smoke test: python -m llm.llm
    # Requires a valid GROQ_API_KEY in .env.
    client = get_llm_client()
    print(client.generate("Reply with exactly the word: OK"))
    print(client.generate_json('Reply with the JSON object {"status": "ok"}'))
    print(client.usage_snapshot())
