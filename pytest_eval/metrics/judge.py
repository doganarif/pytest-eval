"""LLM-as-judge evaluation (G-Eval style)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from pytest_eval.metrics import MetricResult
from pytest_eval.providers import LLMProvider

_JUDGE_PROMPT = """\
You are an expert evaluator. Evaluate the following text against the given criteria.

TEXT:
{text}

CRITERIA:
{criteria}

Respond with a JSON object containing exactly these fields:
- "score": a float between 0.0 and 1.0 (0 = completely fails criteria, 1 = perfectly meets criteria)
- "passed": boolean (true if score >= {threshold})
- "reason": a brief explanation of your evaluation

Respond ONLY with the JSON object, no other text."""


@dataclass
class JudgeResult:
    score: float
    passed: bool
    reason: str

    def __bool__(self) -> bool:
        return self.passed


def _parse_judge_response(response: str, threshold: float) -> JudgeResult:
    """Parse the JSON response from the judge LLM."""
    # Try to extract JSON from the response
    response = response.strip()
    # Handle markdown code blocks
    if response.startswith("```"):
        response = re.sub(r"^```(?:json)?\n?", "", response)
        response = re.sub(r"\n?```$", "", response)

    try:
        data = json.loads(response)
    except json.JSONDecodeError:
        # Fallback: try to find JSON in the response
        match = re.search(r"\{[^}]+\}", response, re.DOTALL)
        if match:
            data = json.loads(match.group())
        else:
            return JudgeResult(score=0.0, passed=False, reason=f"Failed to parse judge response: {response[:200]}")

    score = float(data.get("score", 0.0))
    return JudgeResult(
        score=score,
        passed=data.get("passed", score >= threshold),
        reason=data.get("reason", ""),
    )


def judge(
    text: str,
    criteria: str,
    llm_provider: LLMProvider,
    threshold: float = 0.7,
) -> JudgeResult:
    """Use an LLM to judge text against criteria."""
    prompt = _JUDGE_PROMPT.format(text=text, criteria=criteria, threshold=threshold)
    response = llm_provider.complete(prompt)
    return _parse_judge_response(response, threshold)
