"""Local embeddings via sentence-transformers. No API key needed."""

from __future__ import annotations

from typing import Any


class LocalProvider:
    """Provides local embedding via sentence-transformers. Does not support completion."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self._model_name = model_name
        self._model: Any = None
        self._last_cost: float = 0.0

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def complete(self, prompt: str, **kwargs: object) -> str:
        raise NotImplementedError(
            "Local provider does not support text completion. "
            "Configure an LLM provider (e.g. 'openai') for judge-based metrics."
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        embeddings = model.encode(texts, show_progress_bar=False)
        self._last_cost = 0.0
        return embeddings.tolist()  # type: ignore[no-any-return]

    @property
    def last_cost(self) -> float:
        return self._last_cost
