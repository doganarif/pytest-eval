"""OpenAI provider for completions and embeddings."""

from __future__ import annotations

import os
from typing import Any

# Approximate costs per 1M tokens (USD) — kept minimal for tracking
_COMPLETION_COSTS: dict[str, tuple[float, float]] = {
    # (input_per_1m, output_per_1m)
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4-turbo": (10.00, 30.00),
    "gpt-3.5-turbo": (0.50, 1.50),
}

_EMBEDDING_COSTS: dict[str, float] = {
    # input_per_1m
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
    "text-embedding-ada-002": 0.10,
}


class OpenAIProvider:
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        embedding_model: str = "text-embedding-3-small",
    ) -> None:
        import openai

        self._client = openai.OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self._model = model
        self._embedding_model = embedding_model
        self._last_cost: float = 0.0

    def complete(self, prompt: str, **kwargs: Any) -> str:
        model = kwargs.pop("model", self._model)
        response = self._client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        usage = response.usage
        self._last_cost = self._calc_completion_cost(model, usage) if usage else 0.0
        content = response.choices[0].message.content
        return content or ""

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(model=self._embedding_model, input=texts)
        usage = response.usage
        self._last_cost = self._calc_embedding_cost(self._embedding_model, usage) if usage else 0.0
        return [item.embedding for item in response.data]

    @property
    def last_cost(self) -> float:
        return self._last_cost

    def _calc_completion_cost(self, model: str, usage: Any) -> float:
        rates = _COMPLETION_COSTS.get(model, (0.50, 1.50))  # fallback to cheap estimate
        input_cost: float = (usage.prompt_tokens / 1_000_000) * rates[0]
        output_cost: float = (usage.completion_tokens / 1_000_000) * rates[1]
        return input_cost + output_cost

    def _calc_embedding_cost(self, model: str, usage: Any) -> float:
        rate = _EMBEDDING_COSTS.get(model, 0.02)
        result: float = (usage.total_tokens / 1_000_000) * rate
        return result
