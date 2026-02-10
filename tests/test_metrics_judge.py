"""Tests for the LLM-as-judge metric (with mock LLM)."""

from __future__ import annotations

from pytest_eval.metrics.judge import JudgeResult, _parse_judge_response, judge


class MockLLMProvider:
    def __init__(self, response: str) -> None:
        self._response = response
        self._last_cost = 0.001

    def complete(self, prompt: str, **kwargs: object) -> str:
        return self._response

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    @property
    def last_cost(self) -> float:
        return self._last_cost


def test_parse_judge_response_clean():
    resp = '{"score": 0.9, "passed": true, "reason": "Very good"}'
    result = _parse_judge_response(resp, threshold=0.7)
    assert result.score == 0.9
    assert result.passed is True
    assert result.reason == "Very good"


def test_parse_judge_response_markdown():
    resp = '```json\n{"score": 0.5, "passed": false, "reason": "Mediocre"}\n```'
    result = _parse_judge_response(resp, threshold=0.7)
    assert result.score == 0.5
    assert result.passed is False


def test_parse_judge_response_garbage():
    result = _parse_judge_response("I don't understand", threshold=0.7)
    assert result.score == 0.0
    assert result.passed is False
    assert "Failed to parse" in result.reason


def test_judge_pass():
    provider = MockLLMProvider('{"score": 0.95, "passed": true, "reason": "Excellent"}')
    result = judge("Hello, how can I help?", "Response is polite", provider, threshold=0.7)
    assert isinstance(result, JudgeResult)
    assert result.passed is True
    assert result.score == 0.95


def test_judge_fail():
    provider = MockLLMProvider('{"score": 0.3, "passed": false, "reason": "Rude"}')
    result = judge("Go away", "Response is polite", provider, threshold=0.7)
    assert result.passed is False
    assert result.score == 0.3
