"""Embedding-based semantic similarity."""

from __future__ import annotations

import math

from pytest_eval.metrics import MetricResult
from pytest_eval.providers import LLMProvider


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def similarity_score(
    text_a: str,
    text_b: str,
    embedding_provider: LLMProvider,
) -> float:
    """Compute semantic similarity between two texts. Returns float 0-1."""
    embeddings = embedding_provider.embed([text_a, text_b])
    return cosine_similarity(embeddings[0], embeddings[1])


def check_similarity(
    text_a: str,
    text_b: str,
    embedding_provider: LLMProvider,
    threshold: float = 0.8,
) -> MetricResult:
    """Check if two texts are semantically similar above a threshold."""
    score = similarity_score(text_a, text_b, embedding_provider)
    passed = score >= threshold
    reason = ""
    if not passed:
        reason = (
            f"Semantic similarity {score:.2f} is below threshold {threshold:.2f}. "
            f"The texts may convey different meanings."
        )
    return MetricResult(
        score=score,
        passed=passed,
        reason=reason,
        details={
            "actual": text_a,
            "expected": text_b,
            "similarity": score,
            "threshold": threshold,
        },
    )
