"""Hallucination detection — identifies unsupported claims in a response."""

from __future__ import annotations

import json
import re

from pytest_eval.metrics import MetricResult
from pytest_eval.providers import LLMProvider

_HALLUCINATION_PROMPT = """\
You are an expert fact-checker. Analyze the RESPONSE and determine if it contains \
claims that are NOT supported by the CONTEXT.

CONTEXT:
{context}

RESPONSE:
{response}

Identify any hallucinated content — claims, facts, or details in the response that \
cannot be found in or reasonably inferred from the context.

Respond with a JSON object containing exactly these fields:
- "hallucinated": boolean (true if unsupported claims were found)
- "score": a float between 0.0 and 1.0 (0.0 = no hallucination, 1.0 = entirely hallucinated)
- "unsupported_claims": list of strings describing each unsupported claim
- "reason": brief summary

Respond ONLY with the JSON object, no other text."""


def check_hallucination(
    response: str,
    context: list[str] | str,
    llm_provider: LLMProvider,
) -> MetricResult:
    """Detect hallucinated content in a response given context.

    Returns a MetricResult where `passed=True` means hallucination WAS detected.
    Use `ai.hallucinated(response, context)` which returns True if hallucinated.
    """
    if isinstance(context, list):
        context_text = "\n\n---\n\n".join(context)
    else:
        context_text = context

    prompt = _HALLUCINATION_PROMPT.format(context=context_text, response=response)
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
                score=0.0,
                passed=False,
                reason=f"Failed to parse hallucination check: {raw[:200]}",
            )

    hallucinated = data.get("hallucinated", False)
    score = float(data.get("score", 1.0 if hallucinated else 0.0))
    claims = data.get("unsupported_claims", [])

    return MetricResult(
        score=score,
        passed=hallucinated,  # passed=True means "yes, hallucination detected"
        reason=data.get("reason", ""),
        details={"unsupported_claims": claims, "response": response},
    )
