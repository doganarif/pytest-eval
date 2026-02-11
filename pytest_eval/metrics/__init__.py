"""Metric registry and base types."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MetricResult:
    """Result of a metric evaluation."""

    score: float
    passed: bool
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.passed


class Metric:
    """Registry for custom metrics."""

    _registry: dict[str, Callable[..., MetricResult]] = {}

    @classmethod
    def register(
        cls, name: str
    ) -> Callable[[Callable[..., MetricResult]], Callable[..., MetricResult]]:
        """Register a custom metric function.

        Usage:
            @Metric.register("brand_voice")
            def brand_voice(text: str, **kwargs) -> MetricResult:
                ...
        """

        def decorator(fn: Callable[..., MetricResult]) -> Callable[..., MetricResult]:
            cls._registry[name] = fn
            return fn

        return decorator

    @classmethod
    def get(cls, name: str) -> Callable[..., MetricResult]:
        if name not in cls._registry:
            raise KeyError(
                f"Metric {name!r} not registered. Available: {list(cls._registry.keys())}"
            )
        return cls._registry[name]

    @classmethod
    def available(cls) -> list[str]:
        return list(cls._registry.keys())
