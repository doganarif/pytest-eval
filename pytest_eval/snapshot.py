"""Snapshot regression testing — save baselines and compare against them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pytest_eval.metrics.similarity import cosine_similarity
from pytest_eval.providers import LLMProvider


class SnapshotStore:
    """Manages snapshot baselines for regression testing."""

    def __init__(self, snapshot_dir: str | Path) -> None:
        self.snapshot_dir = Path(snapshot_dir)

    def _path(self, name: str) -> Path:
        return self.snapshot_dir / f"{name}.json"

    def exists(self, name: str) -> bool:
        return self._path(name).is_file()

    def save(self, name: str, text: str, embedding: list[float]) -> None:
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        data = {"text": text, "embedding": embedding}
        self._path(name).write_text(json.dumps(data, indent=2))

    def load(self, name: str) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(self._path(name).read_text())
        return data

    def compare(
        self,
        name: str,
        current_text: str,
        embedding_provider: LLMProvider,
        threshold: float = 0.85,
        update: bool = False,
    ) -> SnapshotResult:
        """Compare current output against saved baseline.

        On first run (no baseline exists), saves the current value and passes.
        On subsequent runs, compares via embedding similarity.
        If update=True, overwrites the baseline.
        """
        current_embedding = embedding_provider.embed([current_text])[0]

        is_new = not self.exists(name)
        if update or is_new:
            self.save(name, current_text, current_embedding)
            return SnapshotResult(
                score=1.0,
                passed=True,
                is_new=True,
                baseline_text=current_text,
                current_text=current_text,
                reason="Baseline saved." if is_new else "Baseline updated.",
            )

        baseline = self.load(name)
        baseline_embedding = baseline["embedding"]
        baseline_text = baseline["text"]

        baseline_vec: list[float] = [float(x) for x in baseline_embedding]
        score = cosine_similarity(current_embedding, baseline_vec)
        passed = score >= threshold

        reason = ""
        if not passed:
            reason = (
                f"Snapshot regression: similarity {score:.3f} < threshold {threshold}. "
                f"Baseline: {str(baseline_text)[:100]}... "
                f"Current: {current_text[:100]}..."
            )

        return SnapshotResult(
            score=score,
            passed=passed,
            is_new=False,
            baseline_text=str(baseline_text),
            current_text=current_text,
            reason=reason,
        )


class SnapshotResult:
    def __init__(
        self,
        score: float,
        passed: bool,
        is_new: bool,
        baseline_text: str,
        current_text: str,
        reason: str = "",
    ) -> None:
        self.score = score
        self.passed = passed
        self.is_new = is_new
        self.baseline_text = baseline_text
        self.current_text = current_text
        self.reason = reason

    def __bool__(self) -> bool:
        return self.passed
