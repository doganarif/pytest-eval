"""LLM provider protocol and registry."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pytest_eval.config import EvalConfig


@runtime_checkable
class LLMProvider(Protocol):
    def complete(self, prompt: str, **kwargs: object) -> str: ...
    def embed(self, texts: list[str]) -> list[list[float]]: ...

    @property
    def last_cost(self) -> float: ...


def get_provider(name: str, config: EvalConfig) -> LLMProvider:
    """Instantiate a provider by name."""
    if name == "openai":
        from pytest_eval.providers.openai import OpenAIProvider

        return OpenAIProvider(model=config.model)
    if name == "anthropic":
        from pytest_eval.providers.anthropic import AnthropicProvider

        return AnthropicProvider(model=config.model)
    if name == "litellm":
        from pytest_eval.providers.litellm import LiteLLMProvider

        return LiteLLMProvider(model=config.model)
    if name == "local":
        from pytest_eval.providers.local import LocalProvider

        return LocalProvider()
    raise ValueError(
        f"Unknown provider: {name!r}. Use 'openai', 'anthropic', 'litellm', or 'local'."
    )


def get_embedding_provider(config: EvalConfig) -> LLMProvider:
    """Get the provider used for embeddings (usually local)."""
    if config.embedding_model == "local":
        from pytest_eval.providers.local import LocalProvider

        return LocalProvider()
    return get_provider(config.embedding_model, config)
