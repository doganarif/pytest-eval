"""Tests for configuration loading."""

from __future__ import annotations

import os
from unittest.mock import MagicMock

from pytest_eval.config import EvalConfig, load_config


def test_default_config():
    config = load_config()
    assert config.provider == "openai"
    assert config.model == "gpt-4o-mini"
    assert config.embedding_model == "local"
    assert config.threshold == 0.8
    assert config.budget is None
    assert config.snapshot_update is False


def test_env_var_override(monkeypatch):
    monkeypatch.setenv("PYTEST_EVAL_PROVIDER", "anthropic")
    monkeypatch.setenv("PYTEST_EVAL_MODEL", "claude-sonnet-4-20250514")
    monkeypatch.setenv("PYTEST_EVAL_THRESHOLD", "0.9")
    monkeypatch.setenv("PYTEST_EVAL_BUDGET", "10.0")

    config = load_config()
    assert config.provider == "anthropic"
    assert config.model == "claude-sonnet-4-20250514"
    assert config.threshold == 0.9
    assert config.budget == 10.0


def test_cli_overrides_env(monkeypatch):
    monkeypatch.setenv("PYTEST_EVAL_PROVIDER", "anthropic")

    mock_pytestconfig = MagicMock()
    mock_pytestconfig.getoption.side_effect = lambda key, default=None: {
        "ai_provider": "litellm",
        "ai_model": None,
        "ai_threshold": None,
        "ai_budget": None,
        "ai_report": None,
        "ai_verbose": None,
        "snapshot_update": None,
    }.get(key, default)

    config = load_config(mock_pytestconfig)
    assert config.provider == "litellm"  # CLI wins over env
