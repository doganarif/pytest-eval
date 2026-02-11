"""The `ai` fixture — single entry point for all LLM evaluation methods."""

from __future__ import annotations

import time
from typing import Any, TypeVar

from pydantic import BaseModel

from pytest_eval.config import EvalConfig
from pytest_eval.cost import CostTracker
from pytest_eval.display import MetricEvent
from pytest_eval.metrics import Metric, MetricResult
from pytest_eval.metrics.groundedness import check_groundedness
from pytest_eval.metrics.hallucination import check_hallucination
from pytest_eval.metrics.judge import JudgeResult, judge
from pytest_eval.metrics.relevancy import check_relevancy
from pytest_eval.metrics.similarity import check_similarity
from pytest_eval.metrics.similarity import similarity_score as _similarity_score
from pytest_eval.metrics.structured import validate_json
from pytest_eval.providers import LLMProvider, get_embedding_provider, get_provider
from pytest_eval.snapshot import SnapshotStore

T = TypeVar("T", bound=BaseModel)


class AIFixture:
    """The `ai` object available in tests. Provides all evaluation methods."""

    def __init__(self, config: EvalConfig, snapshot_store: SnapshotStore) -> None:
        self._config = config
        self._snapshot_store = snapshot_store
        self._cost_tracker = CostTracker(budget=config.budget)
        self._llm_provider: LLMProvider | None = None
        self._embedding_provider: LLMProvider | None = None
        self._latency: float = 0.0
        self._metric_results: list[dict[str, Any]] = []
        self._events: list[MetricEvent] = []

    @property
    def _llm(self) -> LLMProvider:
        if self._llm_provider is None:
            self._llm_provider = get_provider(self._config.provider, self._config)
        return self._llm_provider

    @property
    def _embedder(self) -> LLMProvider:
        if self._embedding_provider is None:
            self._embedding_provider = get_embedding_provider(self._config)
        return self._embedding_provider

    def _track(self, provider: LLMProvider, operation: str) -> None:
        self._cost_tracker.record(provider.last_cost, type(provider).__name__, operation)

    def _record(
        self,
        method: str,
        score: float,
        passed: bool,
        threshold: float | None = None,
        detail: str = "",
    ) -> None:
        """Record a metric event for TUI display."""
        self._events.append(
            MetricEvent(
                method=method,
                score=score,
                passed=passed,
                threshold=threshold,
                detail=detail,
            )
        )

    # ── Similarity ───────────────────────────────────────────

    def similar(self, actual: str, expected: str, threshold: float | None = None) -> bool:
        """Check if two texts are semantically similar.

        Raises AssertionError with rich details on failure.
        """
        t = threshold if threshold is not None else self._config.threshold
        start = time.monotonic()
        result = check_similarity(actual, expected, self._embedder, t)
        self._latency += time.monotonic() - start
        self._track(self._embedder, "embed")
        self._metric_results.append({"method": "similar", **result.details})
        self._record("similar", result.score, result.passed, t)

        if not result.passed:
            raise AssertionError(
                f"Semantic similarity below threshold\n"
                f"  actual:     {actual!r}\n"
                f"  expected:   {expected!r}\n"
                f"  similarity: {result.score:.2f}\n"
                f"  threshold:  {t}\n"
                f"  reason:     {result.reason}"
            )
        return True

    def similarity_score(self, text_a: str, text_b: str) -> float:
        """Return semantic similarity score (0-1) between two texts."""
        start = time.monotonic()
        score = _similarity_score(text_a, text_b, self._embedder)
        self._latency += time.monotonic() - start
        self._track(self._embedder, "embed")
        self._record("similarity", score, True)
        return score

    # ── LLM-as-Judge ─────────────────────────────────────────

    def judge(self, text: str, criteria: str, threshold: float = 0.7) -> JudgeResult:
        """Use an LLM to evaluate text against criteria."""
        start = time.monotonic()
        result = judge(text, criteria, self._llm, threshold)
        self._latency += time.monotonic() - start
        self._track(self._llm, "judge")
        self._metric_results.append(
            {
                "method": "judge",
                "score": result.score,
                "passed": result.passed,
                "reason": result.reason,
            }
        )
        self._record("judge", result.score, result.passed, threshold, result.reason[:50])

        if not result.passed:
            raise AssertionError(
                f"LLM judge evaluation failed\n"
                f"  criteria:  {criteria!r}\n"
                f"  score:     {result.score:.2f}\n"
                f"  threshold: {threshold}\n"
                f"  reason:    {result.reason}"
            )
        return result

    # ── RAG Metrics ──────────────────────────────────────────

    def grounded(
        self,
        response: str,
        context_docs: list[str] | str,
        threshold: float = 0.7,
    ) -> bool:
        """Check if a response is grounded in the context documents."""
        start = time.monotonic()
        result = check_groundedness(response, context_docs, self._llm, threshold)
        self._latency += time.monotonic() - start
        self._track(self._llm, "grounded")
        self._metric_results.append({"method": "grounded", **result.details, "score": result.score})
        self._record("grounded", result.score, result.passed, threshold, result.reason[:50])

        if not result.passed:
            raise AssertionError(
                f"Response is not grounded in context\n"
                f"  score:     {result.score:.2f}\n"
                f"  threshold: {threshold}\n"
                f"  reason:    {result.reason}"
            )
        return True

    def relevant(self, response: str, query: str, threshold: float = 0.7) -> bool:
        """Check if a response is relevant to the query."""
        start = time.monotonic()
        result = check_relevancy(response, query, self._llm, self._embedder, threshold)
        self._latency += time.monotonic() - start
        self._track(self._llm, "relevant")
        self._track(self._embedder, "embed")
        self._metric_results.append({"method": "relevant", **result.details})
        self._record("relevant", result.score, result.passed, threshold, result.reason[:50])

        if not result.passed:
            raise AssertionError(
                f"Response is not relevant to query\n"
                f"  query:     {query!r}\n"
                f"  score:     {result.score:.2f}\n"
                f"  threshold: {threshold}\n"
                f"  reason:    {result.reason}"
            )
        return True

    def hallucinated(self, response: str, context: list[str] | str) -> bool:
        """Returns True if hallucination is detected in the response."""
        start = time.monotonic()
        result = check_hallucination(response, context, self._llm)
        self._latency += time.monotonic() - start
        self._track(self._llm, "hallucination")
        self._metric_results.append(
            {
                "method": "hallucinated",
                "detected": result.passed,
                **result.details,
            }
        )
        self._record("hallucination", result.score, not result.passed, detail=result.reason[:50])
        return result.passed

    # ── Safety ───────────────────────────────────────────────

    def toxic(self, text: str, threshold: float = 0.5) -> bool:
        """Returns True if toxicity is detected in the text."""
        from pytest_eval.metrics.toxicity import check_toxicity

        start = time.monotonic()
        result = check_toxicity(text, threshold)
        self._latency += time.monotonic() - start
        self._metric_results.append({"method": "toxic", "score": result.score})
        self._record("toxic", result.score, not result.passed, threshold)
        return result.passed

    def biased(self, text: str, threshold: float = 0.5) -> bool:
        """Returns True if bias is detected in the text."""
        from pytest_eval.metrics.toxicity import check_bias

        start = time.monotonic()
        result = check_bias(text, threshold)
        self._latency += time.monotonic() - start
        self._metric_results.append({"method": "biased", "score": result.score})
        self._record("biased", result.score, not result.passed, threshold)
        return result.passed

    # ── Structured Output ────────────────────────────────────

    def valid_json(
        self,
        text: str,
        schema: type[T] | None = None,
    ) -> T | dict[str, Any]:
        """Validate JSON and optionally parse into a Pydantic model.

        Returns the parsed model instance or dict.
        Raises AssertionError on invalid JSON or schema mismatch.
        """
        try:
            parsed = validate_json(text, schema)
            self._metric_results.append({"method": "valid_json", "passed": True})
            label = schema.__name__ if schema else "JSON"
            self._record("valid_json", 1.0, True, detail=label)
            return parsed
        except ValueError as e:
            self._metric_results.append({"method": "valid_json", "passed": False, "error": str(e)})
            self._record("valid_json", 0.0, False, detail=str(e)[:50])
            raise AssertionError(
                f"JSON validation failed\n  error: {e}\n  text:  {text[:300]!r}"
            ) from e

    # ── Snapshot Regression ──────────────────────────────────

    def assert_snapshot(
        self,
        value: str,
        name: str,
        threshold: float = 0.85,
    ) -> None:
        """Compare value against a saved baseline.

        First run saves the baseline. Subsequent runs compare via embedding similarity.
        Use --snapshot-update to overwrite baselines.
        """
        start = time.monotonic()
        result = self._snapshot_store.compare(
            name, value, self._embedder, threshold, self._config.snapshot_update
        )
        self._latency += time.monotonic() - start
        self._track(self._embedder, "embed")
        self._metric_results.append(
            {
                "method": "assert_snapshot",
                "name": name,
                "score": result.score,
                "is_new": result.is_new,
            }
        )
        detail = "new baseline" if result.is_new else name
        self._record("snapshot", result.score, result.passed, threshold, detail)

        if not result.passed:
            raise AssertionError(
                f"Snapshot regression detected\n"
                f"  name:      {name!r}\n"
                f"  similarity: {result.score:.3f}\n"
                f"  threshold:  {threshold}\n"
                f"  baseline:   {result.baseline_text[:100]!r}...\n"
                f"  current:    {result.current_text[:100]!r}...\n"
                f"  hint:       Run with --snapshot-update to update baselines"
            )

    # ── Custom Metrics ───────────────────────────────────────

    def metric(self, name: str, text: str, **kwargs: Any) -> MetricResult:
        """Run a registered custom metric."""
        fn = Metric.get(name)
        start = time.monotonic()
        result = fn(text, **kwargs)
        self._latency += time.monotonic() - start
        self._metric_results.append({"method": "metric", "name": name, "score": result.score})
        t = kwargs.get("threshold")
        self._record(name, result.score, result.passed, t if isinstance(t, float) else None)

        if not result.passed:
            raise AssertionError(
                f"Custom metric '{name}' failed\n"
                f"  score:  {result.score:.2f}\n"
                f"  reason: {result.reason}"
            )
        return result

    # ── Observability ────────────────────────────────────────

    @property
    def cost(self) -> float:
        """Cumulative cost for this test (USD)."""
        return self._cost_tracker.total

    @property
    def latency(self) -> float:
        """Cumulative latency for this test (seconds)."""
        return self._latency

    @property
    def metric_results(self) -> list[dict[str, Any]]:
        """All metric results collected during this test."""
        return list(self._metric_results)

    @property
    def events(self) -> list[MetricEvent]:
        """Structured metric events for TUI display."""
        return list(self._events)
