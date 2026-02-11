"""RAG faithfulness — checks if a response is grounded in context documents."""

from __future__ import annotations

import json
import re

from pytest_eval.metrics import MetricResult
from pytest_eval.providers import LLMProvider

_GROUNDED_PROMPT = """\
You are an expert fact-checker. Determine whether the RESPONSE is fully \
supported by the CONTEXT documents.

CONTEXT:
{context}

RESPONSE:
{response}

Evaluate whether every claim in the response can be traced back to the context documents.

Respond with a JSON object containing exactly these fields:
- "score": a float between 0.0 and 1.0 \
(1.0 = every claim is supported, 0.0 = no claims are supported)
- "passed": boolean (true if score >= {threshold})
- "reason": brief explanation identifying any unsupported claims

Respond ONLY with the JSON object, no other text."""


def check_groundedness(
    response: str,
    context_docs: list[str] | str,
    llm_provider: LLMProvider,
    threshold: float = 0.7,
) -> MetricResult:
    """Check if a response is grounded in the provided context documents."""
    if isinstance(context_docs, list):
        context = "\n\n---\n\n".join(context_docs)
    else:
        context = context_docs

    prompt = _GROUNDED_PROMPT.format(context=context, response=response, threshold=threshold)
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
            msg = f"Failed to parse response: {raw[:200]}"
            return MetricResult(score=0.0, passed=False, reason=msg)

    score = float(data.get("score", 0.0))
    return MetricResult(
        score=score,
        passed=data.get("passed", score >= threshold),
        reason=data.get("reason", ""),
        details={"response": response, "threshold": threshold},
    )
