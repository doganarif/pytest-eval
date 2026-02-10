"""Tests for cost tracking."""

from __future__ import annotations

import pytest

from pytest_eval.cost import BudgetExceededError, CostTracker


def test_cost_tracking():
    tracker = CostTracker()
    tracker.record(0.001, "openai", "complete")
    tracker.record(0.0005, "openai", "embed")
    assert tracker.total == pytest.approx(0.0015)
    assert len(tracker.entries) == 2


def test_budget_enforcement():
    tracker = CostTracker(budget=0.01)
    tracker.record(0.005, "openai", "complete")  # OK

    with pytest.raises(BudgetExceededError, match="Budget of \\$0.01 exceeded"):
        tracker.record(0.006, "openai", "complete")  # Over budget


def test_reset():
    tracker = CostTracker()
    tracker.record(1.0, "openai", "complete")
    assert tracker.total == 1.0
    tracker.reset()
    assert tracker.total == 0.0
    assert len(tracker.entries) == 0
