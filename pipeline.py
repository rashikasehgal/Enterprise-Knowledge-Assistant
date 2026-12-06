"""pipeline.py — the single question-answering entry point.

Both front ends (the CLI in `app.py` and the Streamlit UI in
`streamlit_app.py`) call `AssistantPipeline.ask()`, so the
Planner -> RetrievalRouter -> Validator wiring lives in exactly one place.

`ask()` returns a `PipelineResult` that bundles the final answer with
everything a UI may want to show: the planner's routing decision, the
raw SQL/RAG agent outputs, per-step timings, and LLM usage.

Heavy, stateless components (embedding model, FAISS index, DuckDB
connection, agents) are built once by `build_shared_components()` and
can be shared; the `Planner` holds per-conversation memory, so each
conversation (CLI session, Streamlit browser session) gets its own
`AssistantPipeline`.

Conversation memory is only updated after a question has been answered
successfully, so a failed question never pollutes follow-up resolution.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from agents.planner import Planner, PlannerError, PlannerResult
from agents.rag_agent import RAGAgent
from agents.retrieval_router import RetrievalRouter, RetrievalRouterError, RetrievalRouterResult
from agents.sql_agent import SQLAgent
from agents.validator import Validator, ValidatorError, ValidatorResult
from database.duckdb_manager import DuckDBManager
from database.vector_store import FAISSVectorStore
from config import ENABLE_RERANKER, RERANKER_MODEL_NAME, RETRIEVAL_TOP_K
from ingestion.embeddings import EmbeddingModel
from llm.llm import LLMError, LLMUsage, get_llm_client
from retrieval.hybrid_retriever import CrossEncoderReranker, HybridRetriever, RetrievalConfig
from memory.conversation_memory import ConversationMemory
from utils.logger import get_logger

logger = get_logger(__name__)

StepCallback = Callable[[str], None]


class PipelineError(Exception):
    """Raised when a question can't be answered.

    Attributes:
        stage: Where it failed: "planning", "retrieval" or "synthesis".
    """

    def __init__(self, message: str, stage: str) -> None:
        super().__init__(message)
        self.stage = stage


class PipelineSetupError(Exception):
    """Raised when shared components (data stores, models, LLM) can't be initialized."""


@dataclass
class PipelineStep:
    """One timed stage of a pipeline run, for display/debugging."""

    name: str
    seconds: float


@dataclass
class PipelineResult:
    """Everything produced while answering one question.

    Attributes:
        question: The question exactly as the user asked it.
        planner_result: Routing decision, resolved question, sub-questions.
        router_result: Raw SQL / RAG agent outputs and errors.
        validator_result: The final answer, confidence and citations.
        steps: Timed stages, in execution order.
        total_seconds: End-to-end wall-clock time.
        llm_usage: LLM calls and tokens used for this question.
    """

    question: str
    planner_result: PlannerResult
    router_result: RetrievalRouterResult
    validator_result: ValidatorResult
    steps: list[PipelineStep] = field(default_factory=list)
    total_seconds: float = 0.0
    llm_usage: LLMUsage = field(default_factory=LLMUsage)

    @property
    def route(self) -> str:
        return self.planner_result.route

    @property
    def answer(self) -> str:
        return self.validator_result.answer


@dataclass
class SharedComponents:
    """Stateless, expensive-to-build components safe to share across conversations."""

    router: RetrievalRouter
    validator: Validator
    db_manager: DuckDBManager
    vector_store: FAISSVectorStore
    retriever: HybridRetriever | None = None


def build_shared_components() -> SharedComponents:
    """Load the data stores, embedding model and LLM client once.

    Raises:
        PipelineSetupError: With a human-readable explanation if the
            LLM key, DuckDB database, or FAISS index isn't available.
    """
    try:
        get_llm_client()  # fail early, with a clear message, if GROQ_API_KEY is missing
        db_manager = DuckDBManager(read_only=True)
        _ = db_manager.connection  # open now so a missing DB is reported at startup
        vector_store = FAISSVectorStore()
        vector_store.load()
        sql_agent = SQLAgent(db_manager=db_manager)
        retriever = HybridRetriever(
            vector_store,
            EmbeddingModel(),
            reranker=CrossEncoderReranker(RERANKER_MODEL_NAME) if ENABLE_RERANKER else None,
            config=RetrievalConfig(use_reranker=ENABLE_RERANKER, top_k=RETRIEVAL_TOP_K),
        )
        rag_agent = RAGAgent(vector_store=vector_store, retriever=retriever)
    except Exception as exc:  # noqa: BLE001 - surfaced to the user as a setup message
        raise PipelineSetupError(_setup_hint(exc)) from exc

    return SharedComponents(
        router=RetrievalRouter(sql_agent=sql_agent, rag_agent=rag_agent),
        validator=Validator(),
        db_manager=db_manager,
        vector_store=vector_store,
        retriever=retriever,
    )


def _setup_hint(exc: Exception) -> str:
    """Turn a setup failure into an actionable message."""
    name = type(exc).__name__
    if name == "LLMConfigurationError":
        return f"{exc}"
    if name == "VectorStoreError":
        return (
            f"The FAISS index could not be loaded ({exc}). Build it with: "
            "python -m ingestion.build_vector_store"
        )
    if name == "DuckDBQueryError":
        return f"{exc}"
    if name == "EmbeddingError":
        return (
            f"The embedding model could not be loaded ({exc}). The first run needs "
            "internet access to download BAAI/bge-base-en-v1.5."
        )
    return f"Initialization failed ({name}): {exc}"


class AssistantPipeline:
    """Answers questions end to end for ONE conversation.

    Args:
        planner: Per-conversation planner (owns the conversation memory).
            Defaults to a fresh `Planner()`.
        router: Retrieval router (usually shared). Defaults to a new one.
        validator: Validator (stateless, usually shared). Defaults to a new one.
    """

    def __init__(
        self,
        planner: Planner | None = None,
        router: RetrievalRouter | None = None,
        validator: Validator | None = None,
    ) -> None:
        self.planner = planner if planner is not None else Planner()
        self.router = router if router is not None else RetrievalRouter()
        self.validator = validator if validator is not None else Validator()

    @classmethod
    def from_components(cls, components: SharedComponents) -> "AssistantPipeline":
        """New conversation (fresh memory) reusing shared components."""
        return cls(planner=Planner(), router=components.router, validator=components.validator)

    @property
    def conversation_memory(self) -> ConversationMemory:
        return self.planner.conversation_memory

    def reset_conversation(self) -> None:
        """Forget all previous turns (follow-ups start fresh)."""
        self.planner.conversation_memory.clear()

    def ask(self, question: str, on_step: StepCallback | None = None) -> PipelineResult:
        """Answer one question.

        Args:
            question: The user's question (may be a follow-up).
            on_step: Optional progress callback receiving short labels
                such as "Searching the annual reports..." as stages start.

        Returns:
            A `PipelineResult`.

        Raises:
            ValueError: If the question is empty.
            PipelineError: If planning, dispatch or synthesis fails. The
                conversation memory is left unchanged in that case.
        """
        question = question.strip()
        if not question:
            raise ValueError("question must be a non-empty string.")

        def emit(label: str) -> None:
            if on_step is not None:
                on_step(label)

        usage_before = _usage_snapshot()
        started = time.perf_counter()
        steps: list[PipelineStep] = []

        emit("Understanding the question and choosing a route...")
        step_started = time.perf_counter()
        try:
            planned = self.planner.classify(question, record_turn=False)
        except PlannerError as exc:
            raise PipelineError(str(exc), stage="planning") from exc
        steps.append(PipelineStep("Planner: resolve + route", time.perf_counter() - step_started))

        try:
            routed = self.router.route(planned, on_step=emit)
        except RetrievalRouterError as exc:
            raise PipelineError(str(exc), stage="retrieval") from exc
        if routed.sql_seconds is not None:
            steps.append(PipelineStep("SQL agent: generate + execute", routed.sql_seconds))
        if routed.rag_seconds is not None:
            steps.append(PipelineStep("RAG agent: retrieve + answer", routed.rag_seconds))

        emit("Writing the answer and checking it against the evidence...")
        step_started = time.perf_counter()
        try:
            validated = self.validator.validate(routed)
        except ValidatorError as exc:
            raise PipelineError(str(exc), stage="synthesis") from exc
        steps.append(PipelineStep("Validator: synthesize + score", time.perf_counter() - step_started))

        # Only now that the question was answered does it become context
        # for resolving follow-ups.
        self.planner.record_turn(planned)

        result = PipelineResult(
            question=question,
            planner_result=planned,
            router_result=routed,
            validator_result=validated,
            steps=steps,
            total_seconds=time.perf_counter() - started,
            llm_usage=_usage_snapshot().minus(usage_before),
        )
        logger.info(
            "Answered question (route=%s, confidence=%s, %.1fs, %d LLM call(s)).",
            result.route,
            validated.confidence,
            result.total_seconds,
            result.llm_usage.calls,
        )
        return result


def _usage_snapshot() -> LLMUsage:
    """Current thread's LLM usage, or zeros if unavailable (e.g. a test double)."""
    try:
        return get_llm_client().usage_snapshot()
    except (LLMError, AttributeError):
        return LLMUsage()
