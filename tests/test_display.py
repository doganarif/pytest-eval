"""Tests for TUI display rendering."""

from __future__ import annotations

from pytest_eval.display import (
    EvalDisplay,
    MetricEvent,
    format_metric_line,
    format_summary,
    format_test_detail,
    score_bar,
    vlen,
    vpad,
    vrpad,
)


def test_vlen_plain():
    assert vlen("hello") == 5


def test_vlen_with_ansi():
    colored = "\033[32mhello\033[0m"
    assert vlen(colored) == 5


def test_vpad():
    result = vpad("hi", 10)
    assert vlen(result) == 10
    assert result.startswith("hi")


def test_vrpad():
    result = vrpad("hi", 10)
    assert vlen(result) == 10
    assert result.endswith("hi")


def test_score_bar_length():
    bar = score_bar(0.75, threshold=0.5, width=15)
    # Bar should be 15 visible chars (ignoring ANSI codes)
    assert vlen(bar) == 15


def test_score_bar_zero():
    bar = score_bar(0.0, width=10)
    assert vlen(bar) == 10


def test_score_bar_one():
    bar = score_bar(1.0, width=10)
    assert vlen(bar) == 10


def test_format_metric_line_pass():
    ev = MetricEvent(method="similar", score=0.92, passed=True, threshold=0.8)
    line = format_metric_line(ev)
    assert "similar" in line
    assert "0.92" in line
    assert "0.80" in line


def test_format_metric_line_fail():
    ev = MetricEvent(
        method="grounded", score=0.42, passed=False, threshold=0.7, detail="unsupported"
    )
    line = format_metric_line(ev)
    assert "grounded" in line
    assert "0.42" in line
    assert "unsupported" in line


def test_format_test_detail():
    td = EvalDisplay(
        nodeid="tests/test_foo.py::test_bar",
        passed=True,
        events=[
            MetricEvent(method="similar", score=0.92, passed=True, threshold=0.8),
            MetricEvent(method="judge", score=0.88, passed=True, threshold=0.7),
        ],
        cost=0.0012,
        latency=1.5,
    )
    output = format_test_detail(td)
    assert "similar" in output
    assert "judge" in output
    assert "$0.0012" in output
    assert "1.50s" in output


def test_format_summary_empty():
    assert format_summary([]) == ""


def test_format_summary_with_results():
    results = [
        EvalDisplay(
            nodeid="tests/test_a.py::test_capital",
            passed=True,
            events=[MetricEvent("similar", 0.92, True, 0.8)],
            cost=0.0012,
            latency=0.5,
        ),
        EvalDisplay(
            nodeid="tests/test_b.py::test_json",
            passed=True,
            events=[MetricEvent("valid_json", 1.0, True)],
            cost=0.0,
            latency=0.01,
        ),
        EvalDisplay(
            nodeid="tests/test_c.py::test_grounded",
            passed=False,
            events=[MetricEvent("grounded", 0.42, False, 0.7)],
            cost=0.0034,
            latency=2.1,
        ),
    ]
    output = format_summary(results)

    # Verify key content is present
    assert "pytest-eval" in output
    assert "test_capital" in output
    assert "test_json" in output
    assert "test_grounded" in output
    assert "3 tests" in output
    assert "2 passed" in output
    assert "1 failed" in output


def test_format_summary_no_color(monkeypatch):
    """Verify rendering works with NO_COLOR set."""
    monkeypatch.setenv("NO_COLOR", "1")
    # Re-import to pick up env change
    import pytest_eval.display as d

    original = d._COLOR
    d._COLOR = False
    try:
        results = [
            EvalDisplay("test_a", True, [MetricEvent("similar", 0.9, True, 0.8)], 0.0, 0.1),
        ]
        output = format_summary(results)
        # Should not contain ANSI escape codes
        assert "\033[" not in output
        assert "test_a" in output
    finally:
        d._COLOR = original
