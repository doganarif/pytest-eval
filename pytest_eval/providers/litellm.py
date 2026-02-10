"""LiteLLM passthrough provider — supports 100+ LLM providers."""

from __future__ import annotations

from typing import Any


class LiteLLMProvider:
    def __init__(self, model: str = "gpt-4o-mini") -> None:
        import litellm  # noqa: F401 — verify installed

        self._model = model
        self._last_cost: float = 0.0

    def complete(self, prompt: str, **kwargs: Any) -> str:
        import litellm

        model = kwargs.pop("model", self._model)
        response = litellm.completion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        # litellm tracks cost via response._hidden_params or completion_cost
        try:
            self._last_cost = litellm.completion_cost(completion_response=response)
        except Exception:
            self._last_cost = 0.0
        content: str = response.choices[0].message.content or ""
        return content

    def embed(self, texts: list[str]) -> list[list[float]]:
        import litellm

        response = litellm.embedding(model="text-embedding-3-small", input=texts)
        try:
            self._last_cost = litellm.completion_cost(completion_response=response)
        except Exception:
            self._last_cost = 0.0
        result: list[list[float]] = [item["embedding"] for item in response.data]
        return result

    @property
    def last_cost(self) -> float:
        return self._last_cost
