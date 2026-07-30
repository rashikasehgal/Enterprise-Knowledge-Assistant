"""
llm/llm.py

The single point of contact between the application and the underlying
LLM provider (currently Gemini 2.5 Flash via the Google AI API).

Every agent (Planner, SQL Agent, RAG Agent, Validator) must call the LLM
only through `LLMClient` (or the module-level `generate()` convenience
function) defined here — never import the Gemini SDK anywhere else in
the codebase. This is what lets the underlying model be swapped later
(different Gemini model, a local model, another provider) by editing
only this file.

Usage:
    from llm.llm import LLMClient

    llm = LLMClient()
    answer = llm.generate("What is 2 + 2?")

    # Or, for a one-off call without managing an instance:
    from llm.llm import generate
    answer = generate("What is 2 + 2?")
"""

from __future__ import annotations

import re
import time
from typing import Optional

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from config import (
    GEMINI_API_KEY,
    LLM_MAX_OUTPUT_TOKENS,
    LLM_MAX_RETRIES,
    LLM_MODEL_NAME,
    LLM_TEMPERATURE,
)
from utils.logger import get_logger

logger = get_logger(__name__)

# Transient errors worth retrying (rate limits, server-side hiccups).
# Client errors (bad request, auth failure) are NOT retried since retrying
# them will just fail again identically.
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

# Gemini free-tier caps gemini-2.5-flash at 5 requests/minute. A single
# hybrid question can fire 5+ LLM calls across Planner -> SQL/RAG agents
# -> Validator synthesis, so without proactive pacing, later calls in the
# SAME question routinely 429 even though each call is individually
# legitimate. 12.5s gives >=5 req/min headroom with a small safety margin.
# TODO: move to config.py as LLM_MIN_SECONDS_BETWEEN_CALLS once you're
# ready to make this tunable per environment (e.g. lower on a paid tier).
_DEFAULT_MIN_SECONDS_BETWEEN_CALLS = 12.5

# Gemini's 429 response body includes a structured retryDelay (e.g. "11s")
# telling the caller exactly how long until the quota window resets. This
# is far more reliable than guessing with fixed exponential backoff, which
# can retry well before the per-minute window has actually reset. The
# google-genai SDK's exact attribute name for this isn't guaranteed stable
# across versions, so this defensively parses the exception's string
# representation rather than depending on an internal attribute.
_RETRY_DELAY_PATTERN = re.compile(r"retryDelay['\"]?\s*:\s*['\"](\d+(?:\.\d+)?)s['\"]")


def _extract_retry_delay_seconds(exc: Exception) -> float | None:
    """Best-effort extraction of the API's suggested retry delay, if present.

    Args:
        exc: The caught API exception.

    Returns:
        Suggested delay in seconds, or None if not found (caller should
        fall back to exponential backoff in that case).
    """
    match = _RETRY_DELAY_PATTERN.search(str(exc))
    return float(match.group(1)) if match else None


class LLMError(Exception):
    """Raised when the LLM cannot be reached or returns an unusable response."""


class LLMConfigurationError(LLMError):
    """Raised when the LLM client is misconfigured (e.g. missing API key)."""


class LLMClient:
    """
    Thin wrapper around the Gemini API exposing a minimal, provider-agnostic
    interface for text generation.

    This class deliberately exposes very little surface area
    (`generate`, and `chat` as a placeholder for future multi-turn use) so
    that swapping providers later only requires reimplementing this class,
    not touching any agent code.
    """

    def __init__(
        self,
        model_name: str = LLM_MODEL_NAME,
        temperature: float = LLM_TEMPERATURE,
        max_output_tokens: int = LLM_MAX_OUTPUT_TOKENS,
        max_retries: int = LLM_MAX_RETRIES,
        api_key: Optional[str] = GEMINI_API_KEY,
        min_seconds_between_calls: float = _DEFAULT_MIN_SECONDS_BETWEEN_CALLS,
    ) -> None:
        """
        Args:
            model_name: Gemini model identifier, e.g. "gemini-2.5-flash".
            temperature: Sampling temperature. 0.0 = deterministic, which
                is preferred for SQL generation and grounded synthesis.
            max_output_tokens: Upper bound on generated tokens per call.
            max_retries: Number of retry attempts for transient errors.
            api_key: Google AI API key. Defaults to GEMINI_API_KEY from
                config (loaded from .env).
            min_seconds_between_calls: Minimum time between the START of
                consecutive `generate()` calls on this client, enforced
                proactively before the request is even sent. Paces calls
                to stay under provider rate limits rather than reacting
                to 429s after the fact. Set to 0 to disable (e.g. once
                on a paid tier with a much higher quota).

        Raises:
            LLMConfigurationError: If no API key is available.
        """
        if not api_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is not set. Add it to your .env file "
                "(see .env.example) before using the LLM client."
            )

        self.model_name = model_name
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_retries = max_retries
        self.min_seconds_between_calls = min_seconds_between_calls
        self._last_call_time: float | None = None

        self._client = genai.Client(api_key=api_key)
        logger.info(
            "LLMClient initialized (model=%s, temperature=%s, min_seconds_between_calls=%s)",
            self.model_name,
            self.temperature,
            self.min_seconds_between_calls,
        )

    def _throttle(self) -> None:
        """Proactively wait out the remainder of the min-call-interval, if any."""
        if self._last_call_time is None or self.min_seconds_between_calls <= 0:
            return
        elapsed = time.monotonic() - self._last_call_time
        remaining = self.min_seconds_between_calls - elapsed
        if remaining > 0:
            logger.info("Throttling: waiting %.1fs to stay under the rate limit.", remaining)
            time.sleep(remaining)

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """
        Generate a single text completion for the given prompt.

        Args:
            prompt: The user-facing prompt text.
            system_instruction: Optional system-level instruction that
                shapes the model's behavior (e.g. "You are a SQL
                generation assistant. Respond with SQL only.").
            temperature: Optional per-call override of the default
                sampling temperature.

        Returns:
            The model's text response, stripped of leading/trailing
            whitespace.

        Raises:
            LLMError: If the request fails after all retries, or the
                response contains no usable text (e.g. blocked by
                safety filters).
        """
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be a non-empty string.")

        generation_config = genai_types.GenerateContentConfig(
            temperature=temperature if temperature is not None else self.temperature,
            max_output_tokens=self.max_output_tokens,
            system_instruction=system_instruction,
        )

        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            self._last_call_time = time.monotonic()
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=generation_config,
                )
                text = getattr(response, "text", None)
                if not text or not text.strip():
                    raise LLMError(
                        "LLM returned an empty response (possibly blocked "
                        "by safety filters or an unsupported request)."
                    )
                logger.info(
                    "LLM generation succeeded on attempt %d/%d (prompt_len=%d, response_len=%d)",
                    attempt,
                    self.max_retries,
                    len(prompt),
                    len(text),
                )
                return text.strip()

            except genai_errors.APIError as exc:
                last_error = exc
                status_code = getattr(exc, "code", None)
                if status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    api_suggested_delay = _extract_retry_delay_seconds(exc)
                    if api_suggested_delay is not None:
                        wait_seconds = api_suggested_delay + 0.5  # small safety margin
                        delay_source = "API-suggested"
                    else:
                        wait_seconds = 2 ** (attempt - 1)  # 1s, 2s, 4s, ... fallback
                        delay_source = "exponential backoff"
                    logger.warning(
                        "Transient LLM error (status=%s) on attempt %d/%d; "
                        "retrying in %.1fs (%s).",
                        status_code,
                        attempt,
                        self.max_retries,
                        wait_seconds,
                        delay_source,
                    )
                    time.sleep(wait_seconds)
                    continue
                logger.error("LLM call failed (status=%s): %s", status_code, exc)
                raise LLMError(f"Gemini API error (status={status_code}): {exc}") from exc

        raise LLMError(
            f"LLM generation failed after {self.max_retries} attempts: {last_error}"
        )

    def chat(self, messages: list[dict[str, str]]) -> str:
        """
        Placeholder multi-turn interface for future use (e.g. by
        memory/conversation_memory.py once conversational context needs
        to be sent as structured turns rather than a flattened prompt).

        Args:
            messages: List of {"role": "user"|"model", "content": str}.

        Raises:
            NotImplementedError: Not yet implemented in module 1.
        """
        raise NotImplementedError(
            "chat() is a placeholder for future multi-turn support. "
            "Use generate() for now."
        )


# ---------------------------------------------------------------------------
# Module-level convenience function backed by a lazily-created singleton
# client, for callers that don't need to manage an LLMClient instance
# themselves.
# ---------------------------------------------------------------------------
_default_client: Optional[LLMClient] = None


def generate(prompt: str, system_instruction: Optional[str] = None) -> str:
    """
    Convenience function: generate a completion using a shared default
    LLMClient instance, created on first use.

    Args:
        prompt: The prompt text.
        system_instruction: Optional system instruction.

    Returns:
        The model's text response.
    """
    global _default_client
    if _default_client is None:
        _default_client = LLMClient()
    return _default_client.generate(prompt, system_instruction=system_instruction)


if __name__ == "__main__":
    # Manual smoke test: python -m llm.llm
    # Requires a valid GEMINI_API_KEY in .env.
    client = LLMClient()
    print(client.generate("Reply with exactly the word: OK"))
