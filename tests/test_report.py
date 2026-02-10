"""Tests for report generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pytest_eval.report import EvalTestResult, ReportCollector


def test_report_collector():
    collector = ReportCollector()
    collector.add(EvalTestResult(test_name="test_a", passed=True, cost=0.001, latency=0.5))
    collector.add(EvalTestResult(test_name="test_b", passed=False, cost=0.002, latency=1.0))

    assert collector.total_tests == 2
    assert collector.passed_tests == 1
    assert collector.total_cost == pytest.approx(0.003)


def test_report_to_dict():
    collector = ReportCollector()
    collector.add(EvalTestResult(test_name="test_a", passed=True, cost=0.001))

    data = collector.to_dict()
    assert data["summary"]["total"] == 1
    assert data["summary"]["passed"] == 1
    assert len(data["tests"]) == 1
    assert data["tests"][0]["name"] == "test_a"


def test_report_write_json(tmp_path: Path):
    collector = ReportCollector()
    collector.add(EvalTestResult(test_name="test_a", passed=True))

    path = tmp_path / "report.json"
    collector.write_json(path)

    data = json.loads(path.read_text())
    assert data["summary"]["total"] == 1
