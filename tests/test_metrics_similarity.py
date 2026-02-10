"""Tests for similarity metrics (unit tests with mock embeddings)."""

from __future__ import annotations

import math

from pytest_eval.metrics.similarity import check_similarity, cosine_similarity, similarity_score


class MockEmbeddingProvider:
    """Deterministic mock that returns simple unit vectors."""

    def __init__(self) -> None:
        self._last_cost = 0.0
        self._embeddings: dict[str, list[float]] = {
            "paris": [1.0, 0.0, 0.0],
            "the capital of france is paris": [0.95, 0.31, 0.0],
            "the capital of france is lyon": [0.6, 0.8, 0.0],
            "completely unrelated text about dogs": [0.0, 0.0, 1.0],
        }

    def complete(self, prompt: str, **kwargs: object) -> str:
        raise NotImplementedError

    def embed(self, texts: list[str]) -> list[list[float]]:
        result = []
        for text in texts:
            text_lower = text.lower()
            if text_lower in self._embeddings:
                result.append(self._embeddings[text_lower])
            else:
                # Default: random-ish vector
                result.append([0.5, 0.5, 0.5])
        self._last_cost = 0.0
        return result

    @property
    def last_cost(self) -> float:
        return self._last_cost


def test_cosine_similarity_identical():
    a = [1.0, 0.0, 0.0]
    assert cosine_similarity(a, a) == 1.0


def test_cosine_similarity_orthogonal():
    a = [1.0, 0.0, 0.0]
    b = [0.0, 1.0, 0.0]
    assert cosine_similarity(a, b) == 0.0


def test_cosine_similarity_zero_vector():
    assert cosine_similarity([0, 0, 0], [1, 0, 0]) == 0.0


def test_similarity_score_with_mock():
    provider = MockEmbeddingProvider()
    score = similarity_score("Paris", "The capital of France is Paris", provider)
    assert 0.0 <= score <= 1.0
    assert score > 0.5  # Related texts should have decent similarity


def test_check_similarity_pass():
    provider = MockEmbeddingProvider()
    result = check_similarity(
        "The capital of France is Paris",
        "The capital of France is Paris",
        provider,
        threshold=0.8,
    )
    assert result.passed
    assert result.score == 1.0


def test_check_similarity_fail():
    provider = MockEmbeddingProvider()
    result = check_similarity(
        "The capital of France is Paris",
        "completely unrelated text about dogs",
        provider,
        threshold=0.8,
    )
    assert not result.passed
    assert result.score < 0.8
    assert "below threshold" in result.reason
