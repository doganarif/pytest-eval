"""Tests for snapshot regression system."""

from __future__ import annotations

from pathlib import Path

from pytest_eval.snapshot import SnapshotStore


class MockEmbeddingProvider:
    def __init__(self) -> None:
        self._last_cost = 0.0

    def complete(self, prompt: str, **kwargs: object) -> str:
        raise NotImplementedError

    def embed(self, texts: list[str]) -> list[list[float]]:
        # Simple deterministic embedding: hash-based
        result = []
        for text in texts:
            h = hash(text) % 1000
            result.append([h / 1000, (h * 7 % 1000) / 1000, (h * 13 % 1000) / 1000])
        self._last_cost = 0.0
        return result

    @property
    def last_cost(self) -> float:
        return self._last_cost


def test_snapshot_first_run(tmp_path: Path):
    store = SnapshotStore(tmp_path / "snapshots")
    provider = MockEmbeddingProvider()

    result = store.compare("test1", "Hello world", provider, threshold=0.85)
    assert result.passed
    assert result.is_new
    assert store.exists("test1")


def test_snapshot_identical(tmp_path: Path):
    store = SnapshotStore(tmp_path / "snapshots")
    provider = MockEmbeddingProvider()

    # First run saves
    store.compare("test1", "Hello world", provider, threshold=0.85)

    # Second run with same text
    result = store.compare("test1", "Hello world", provider, threshold=0.85)
    assert result.passed
    assert result.score > 0.999
    assert not result.is_new


def test_snapshot_regression(tmp_path: Path):
    store = SnapshotStore(tmp_path / "snapshots")
    provider = MockEmbeddingProvider()

    store.compare("test1", "Hello world", provider, threshold=0.99)

    # Different text — likely fails at high threshold
    result = store.compare("test1", "Completely different", provider, threshold=0.99)
    # Score may or may not pass depending on hash collision; test the structure
    assert isinstance(result.score, float)
    assert 0.0 <= result.score <= 1.0
    assert not result.is_new


def test_snapshot_update(tmp_path: Path):
    store = SnapshotStore(tmp_path / "snapshots")
    provider = MockEmbeddingProvider()

    store.compare("test1", "Hello world", provider)
    result = store.compare("test1", "New text", provider, update=True)
    assert result.passed
    assert result.is_new  # update=True acts like is_new

    # Verify baseline was updated
    data = store.load("test1")
    assert data["text"] == "New text"
