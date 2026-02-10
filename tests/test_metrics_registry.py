"""Tests for the custom metric registry."""

from __future__ import annotations

import pytest

from pytest_eval.metrics import Metric, MetricResult


def test_register_and_get():
    @Metric.register("test_custom")
    def my_metric(text: str, **kwargs: object) -> MetricResult:
        return MetricResult(score=1.0, passed=True, reason="always passes")

    fn = Metric.get("test_custom")
    result = fn("hello")
    assert result.passed
    assert result.score == 1.0

    # Cleanup
    del Metric._registry["test_custom"]


def test_get_unknown():
    with pytest.raises(KeyError, match="not registered"):
        Metric.get("nonexistent_metric_xyz")


def test_metric_result_bool():
    assert MetricResult(score=1.0, passed=True)
    assert not MetricResult(score=0.0, passed=False)
