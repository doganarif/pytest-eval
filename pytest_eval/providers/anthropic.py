"""Anthropic provider for completions."""

from __future__ import annotations

import os
from typing import Any

_COMPLETION_COSTS: dict[str, tuple[float, float]] = {
    # (input_per_1m, output_per_1m)
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "claude-3-5-sonnet-20241022": (3.00, 15.00),
    "claude-3-haiku-20240307": (0.25, 1.25),
    "claude-3-opus-20240229": (15.00, 75.00),
}


class AnthropicProvider:
    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key: str | None = None,
    ) -> None:
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self._model = model
        self._last_cost: float = 0.0

    def complete(self, prompt: str, **kwargs: Any) -> str:
        model = kwargs.pop("model", self._model)
        max_tokens = kwargs.pop("max_tokens", 1024)
        response = self._client.messages.create(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        usage = response.usage
        self._last_cost = self._calc_cost(model, usage)
        text: str = response.content[0].text
        return text

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError(
            "Anthropic does not provide an embeddings API. "
            "Use embedding_model='local' (default) for embeddings."
        )

    @property
    def last_cost(self) -> float:
        return self._last_cost

    def _calc_cost(self, model: str, usage: Any) -> float:
        rates = _COMPLETION_COSTS.get(model, (3.00, 15.00))
        input_cost: float = (usage.input_tokens / 1_000_000) * rates[0]
        output_cost: float = (usage.output_tokens / 1_000_000) * rates[1]
        return input_cost + output_cost
