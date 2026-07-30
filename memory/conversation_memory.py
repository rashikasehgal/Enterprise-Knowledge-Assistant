"""In-memory conversation history buffer.

Scoped-down per project design: a plain in-memory list of turns, no
persistence, no summarization/decomposition beyond simple pronoun and
reference resolution. Used exclusively by `agents.planner.Planner` to
give the classifier LLM enough recent context to resolve follow-ups
like "what about in 2023?" or "how does that compare to their profit
margin?".

Session-scoped only — a new `ConversationMemory` instance starts empty
and is expected to live for the lifetime of one CLI/app session, not
be persisted across runs.
"""

from __future__ import annotations

from dataclasses import dataclass

from utils.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_MAX_TURNS = 5


class ConversationMemoryError(Exception):
    """Raised for invalid conversation memory operations."""


@dataclass
class ConversationTurn:
    """One resolved question/route pair from a past turn.

    Attributes:
        original_question: The question exactly as the user typed it.
        resolved_question: The question after the Planner resolved any
            pronouns/references against prior turns (identical to
            `original_question` if no resolution was needed).
        route: The route the Planner assigned ("sql", "rag", or "hybrid").
    """

    original_question: str
    resolved_question: str
    route: str


class ConversationMemory:
    """A bounded, session-scoped buffer of recent conversation turns.

    Args:
        max_turns: Maximum number of most-recent turns retained. Older
            turns are dropped once this limit is exceeded — keeps the
            context injected into the Planner's prompt small and
            relevant rather than growing unbounded over a long session.
    """

    def __init__(self, max_turns: int = _DEFAULT_MAX_TURNS) -> None:
        if max_turns < 1:
            raise ConversationMemoryError("max_turns must be >= 1.")
        self.max_turns = max_turns
        self._turns: list[ConversationTurn] = []

    def add_turn(self, original_question: str, resolved_question: str, route: str) -> None:
        """Record a completed turn, evicting the oldest if over capacity.

        Args:
            original_question: The question as the user typed it.
            resolved_question: The question after reference resolution.
            route: The route assigned to this question.
        """
        self._turns.append(
            ConversationTurn(
                original_question=original_question,
                resolved_question=resolved_question,
                route=route,
            )
        )
        if len(self._turns) > self.max_turns:
            self._turns.pop(0)

    def get_recent_turns(self) -> list[ConversationTurn]:
        """Return recent turns, oldest first."""
        return list(self._turns)

    def as_prompt_context(self) -> str:
        """Render recent turns as plain text for injection into a prompt.

        Returns:
            A formatted block of recent Q&A-routing history, or an empty
            string if there's no history yet (callers should treat an
            empty string as "no prior context" and omit the section
            entirely rather than injecting an empty header).
        """
        if not self._turns:
            return ""

        lines = []
        for i, turn in enumerate(self._turns, start=1):
            lines.append(f"{i}. User asked: \"{turn.resolved_question}\" (routed: {turn.route})")
        return "\n".join(lines)

    def clear(self) -> None:
        """Discard all stored turns."""
        self._turns.clear()

    def __len__(self) -> int:
        return len(self._turns)


if __name__ == "__main__":
    # Manual smoke test: python -m memory.conversation_memory
    memory = ConversationMemory(max_turns=3)
    memory.add_turn("What was total sales in the West region?", "What was total sales in the West region?", "sql")
    memory.add_turn("What about in the East?", "What was total sales in the East region?", "sql")

    print("Context after 2 turns:")
    print(memory.as_prompt_context())

    memory.add_turn("What did Microsoft say about AI investment?", "What did Microsoft say about AI investment?", "rag")
    memory.add_turn("How does that compare to their R&D spend?", "How does Microsoft's AI investment compare to their R&D spend?", "hybrid")

    print(f"\nBuffer size after 4 turns (max_turns=3): {len(memory)}")
    print("Context after eviction:")
    print(memory.as_prompt_context())
