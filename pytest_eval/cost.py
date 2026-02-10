"""Cost tracking per test and per session."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CostEntry:
    amount: float
    provider: str
    operation: str


@dataclass
class CostTracker:
    entries: list[CostEntry] = field(default_factory=list)
    budget: float | None = None

    def record(self, amount: float, provider: str, operation: str) -> None:
        self.entries.append(CostEntry(amount=amount, provider=provider, operation=operation))
        if self.budget is not None and self.total > self.budget:
            raise BudgetExceededError(
                f"Budget of ${self.budget:.2f} exceeded (spent ${self.total:.2f})"
            )

    @property
    def total(self) -> float:
        return sum(e.amount for e in self.entries)

    def reset(self) -> None:
        self.entries.clear()


class BudgetExceededError(RuntimeError):
    pass
