"""JSON report generation for test results."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EvalTestResult:
    test_name: str
    passed: bool
    metrics: list[dict[str, Any]] = field(default_factory=list)
    cost: float = 0.0
    latency: float = 0.0


@dataclass
class ReportCollector:
    """Collects test results and generates a report."""

    results: list[EvalTestResult] = field(default_factory=list)

    def add(self, result: EvalTestResult) -> None:
        self.results.append(result)

    @property
    def total_cost(self) -> float:
        return sum(r.cost for r in self.results)

    @property
    def total_tests(self) -> int:
        return len(self.results)

    @property
    def passed_tests(self) -> int:
        return sum(1 for r in self.results if r.passed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": {
                "total": self.total_tests,
                "passed": self.passed_tests,
                "failed": self.total_tests - self.passed_tests,
                "total_cost": round(self.total_cost, 6),
            },
            "tests": [
                {
                    "name": r.test_name,
                    "passed": r.passed,
                    "cost": round(r.cost, 6),
                    "latency": round(r.latency, 3),
                    "metrics": r.metrics,
                }
                for r in self.results
            ],
        }

    def write_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))
