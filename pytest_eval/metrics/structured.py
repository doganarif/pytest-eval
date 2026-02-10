"""JSON validation with optional Pydantic model parsing."""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from pytest_eval.metrics import MetricResult

T = TypeVar("T", bound=BaseModel)


def extract_json(text: str) -> str:
    """Extract JSON from text, handling markdown code blocks."""
    text = text.strip()
    # Handle markdown code blocks
    if "```" in text:
        match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
        if match:
            text = match.group(1).strip()
    return text


def validate_json(
    text: str,
    schema: type[T] | None = None,
) -> T | dict[str, Any]:
    """Validate text as JSON, optionally parsing into a Pydantic model.

    Returns the parsed Pydantic model instance if schema is provided,
    otherwise returns the parsed dict.

    Raises ValueError on invalid JSON or schema validation failure.
    """
    cleaned = extract_json(text)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON: {e}") from e

    if schema is not None:
        try:
            return schema.model_validate(parsed)
        except ValidationError as e:
            raise ValueError(f"Schema validation failed: {e}") from e

    result: dict[str, Any] = parsed
    return result


def check_json(
    text: str,
    schema: type[T] | None = None,
) -> MetricResult:
    """Check if text contains valid JSON, optionally matching a Pydantic schema.

    Returns MetricResult with the parsed object in details["parsed"].
    """
    try:
        parsed = validate_json(text, schema)
        return MetricResult(
            score=1.0,
            passed=True,
            reason="Valid JSON" + (f" matching {schema.__name__}" if schema else ""),
            details={"parsed": parsed},
        )
    except ValueError as e:
        return MetricResult(
            score=0.0,
            passed=False,
            reason=str(e),
            details={"raw_text": text[:500]},
        )
