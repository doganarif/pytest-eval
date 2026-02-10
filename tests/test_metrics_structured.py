"""Tests for structured output validation."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from pytest_eval.metrics.structured import check_json, extract_json, validate_json


class City(BaseModel):
    name: str
    country: str
    population: int | None = None


def test_extract_json_plain():
    assert extract_json('{"a": 1}') == '{"a": 1}'


def test_extract_json_from_code_block():
    text = '```json\n{"a": 1}\n```'
    assert extract_json(text) == '{"a": 1}'


def test_extract_json_from_bare_code_block():
    text = '```\n{"a": 1}\n```'
    assert extract_json(text) == '{"a": 1}'


def test_validate_json_dict():
    result = validate_json('{"name": "Paris", "country": "France"}')
    assert result == {"name": "Paris", "country": "France"}


def test_validate_json_with_schema():
    result = validate_json('{"name": "Paris", "country": "France"}', City)
    assert isinstance(result, City)
    assert result.name == "Paris"
    assert result.country == "France"


def test_validate_json_invalid():
    with pytest.raises(ValueError, match="Invalid JSON"):
        validate_json("not json at all")


def test_validate_json_schema_mismatch():
    with pytest.raises(ValueError, match="Schema validation failed"):
        validate_json('{"wrong_field": 123}', City)


def test_check_json_pass():
    result = check_json('{"name": "Paris", "country": "France"}', City)
    assert result.passed
    assert result.score == 1.0
    assert isinstance(result.details["parsed"], City)


def test_check_json_fail():
    result = check_json("not json")
    assert not result.passed
    assert result.score == 0.0
