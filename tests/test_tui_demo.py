"""Visual demo tests — run with `pytest tests/test_tui_demo.py -v` to see the TUI.

These tests use mock providers so they work without API keys.
They exist to verify the TUI renders correctly in the terminal.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from pytest_eval.metrics import MetricResult

# ── Mock providers ───────────────────────────────────────


class MockEmbedder:
    """Deterministic mock embeddings for visual testing."""

    _last_cost = 0.0

    def complete(self, prompt: str, **kw: object) -> str:
        raise NotImplementedError

    def embed(self, texts: list[str]) -> list[list[float]]:
        result = []
        for text in texts:
            # Produce deterministic embeddings based on text hash
            h = hash(text) & 0xFFFFFF
            result.append(
                [
                    ((h >> 0) & 0xFF) / 255.0,
                    ((h >> 8) & 0xFF) / 255.0,
                    ((h >> 16) & 0xFF) / 255.0,
                ]
            )
        self._last_cost = 0.0
        return result

    @property
    def last_cost(self) -> float:
        return self._last_cost


class MockLLM:
    """Mock LLM that returns canned judge responses."""

    _last_cost = 0.001

    def complete(self, prompt: str, **kw: object) -> str:
        return '{"score": 0.91, "passed": true, "reason": "Polite and helpful response"}'

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    @property
    def last_cost(self) -> float:
        return self._last_cost


# ── Tests ────────────────────────────────────────────────


@pytest.mark.ai
def test_similarity_pass(ai):
    """Demonstrates a passing similarity check with score bar."""
    with patch.object(ai, "_embedding_provider", MockEmbedder()):
        assert ai.similar(
            "The capital of France is Paris",
            "The capital of France is Paris",
            threshold=0.5,
        )


@pytest.mark.ai
def test_similarity_fail(ai):
    """Demonstrates a failing similarity check with red score bar."""
    with patch.object(ai, "_embedding_provider", MockEmbedder()):
        with pytest.raises(AssertionError, match="Semantic similarity below threshold"):
            ai.similar(
                "The capital of France is Paris",
                "Dogs are great pets",
                threshold=0.99,
            )


@pytest.mark.ai
def test_valid_json_pass(ai):
    """Demonstrates valid_json with a Pydantic schema."""
    from pydantic import BaseModel

    class City(BaseModel):
        name: str
        country: str

    result = ai.valid_json('{"name": "Paris", "country": "France"}', City)
    assert result.name == "Paris"


@pytest.mark.ai
def test_judge_pass(ai):
    """Demonstrates LLM-as-judge with a passing evaluation."""
    with patch.object(ai, "_llm_provider", MockLLM()):
        result = ai.judge(
            "Thank you for reaching out! I'd be happy to help you with that.",
            "Response is polite and offers assistance",
        )
        assert result.passed


@pytest.mark.ai
def test_custom_metric(ai):
    """Demonstrates a custom metric with score bar."""
    from pytest_eval.metrics import Metric

    @Metric.register("_demo_quality")
    def demo_quality(text: str, **kwargs: object) -> MetricResult:
        words = len(text.split())
        score = min(words / 20, 1.0)
        threshold = kwargs.get("threshold", 0.5)
        return MetricResult(
            score=score,
            passed=score >= threshold,  # type: ignore[operator]
            reason=f"{words} words",
        )

    try:
        result = ai.metric(
            "_demo_quality",
            "This is a well-crafted response that demonstrates quality output.",
            threshold=0.3,
        )
        assert result.passed
    finally:
        del Metric._registry["_demo_quality"]
