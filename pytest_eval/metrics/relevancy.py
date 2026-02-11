"""Answer relevancy — checks if a response answers the query."""

from __future__ import annotations

import json
import re

from pytest_eval.metrics import MetricResult
from pytest_eval.metrics.similarity import similarity_score
from pytest_eval.providers import LLMProvider

_RELEVANCY_PROMPT = """\
You are an expert evaluator. Determine whether the RESPONSE adequately answers the QUERY.

QUERY:
{query}

RESPONSE:
{response}

Respond with a JSON object containing exactly these fields:
- "score": a float between 0.0 and 1.0 \
(1.0 = perfectly relevant answer, 0.0 = completely irrelevant)
- "passed": boolean (true if score >= {threshold})
- "reason": brief explanation of your evaluation

Respond ONLY with the JSON object, no other text."""


def check_relevancy(
    response: str,
    query: str,
    llm_provider: LLMProvider,
    embedding_provider: LLMProvider,
    threshold: float = 0.7,
) -> MetricResult:
    """Check if a response is relevant to a query using embedding similarity + LLM judgment."""
    # Compute embedding similarity as a baseline signal
    embed_score = similarity_score(response, query, embedding_provider)

    # Use LLM for deeper judgment
    prompt = _RELEVANCY_PROMPT.format(query=query, response=response, threshold=threshold)
    raw = llm_provider.complete(prompt)

    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{[^}]+\}", raw, re.DOTALL)
        if match:
            data = json.loads(match.group())
        else:
            return MetricResult(
                score=embed_score,
                passed=embed_score >= threshold,
                reason=f"LLM judge failed; using embedding similarity only ({embed_score:.2f})",
            )

    llm_score = float(data.get("score", 0.0))
    # Combine: weight LLM judgment higher since it understands semantics
    combined = 0.7 * llm_score + 0.3 * embed_score

    return MetricResult(
        score=combined,
        passed=data.get("passed", combined >= threshold),
        reason=data.get("reason", ""),
        details={
            "llm_score": llm_score,
            "embedding_score": embed_score,
            "combined_score": combined,
            "query": query,
            "threshold": threshold,
        },
    )
