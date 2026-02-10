"""Configuration loading with precedence: CLI > env vars > pyproject.toml > defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:
    tomllib = None  # type: ignore[assignment]  # noqa: F811


@dataclass
class EvalConfig:
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    embedding_model: str = "local"
    threshold: float = 0.8
    budget: float | None = None
    snapshot_dir: str = ".pytest_eval_snapshots"
    report: str | None = None
    snapshot_update: bool = False
    verbose: bool = False


_FIELD_MAP: dict[str, str] = {
    "ai_provider": "provider",
    "ai_model": "model",
    "ai_embedding_model": "embedding_model",
    "ai_threshold": "threshold",
    "ai_budget": "budget",
    "ai_snapshot_dir": "snapshot_dir",
}

_ENV_MAP: dict[str, str] = {
    "PYTEST_EVAL_PROVIDER": "provider",
    "PYTEST_EVAL_MODEL": "model",
    "PYTEST_EVAL_EMBEDDING_MODEL": "embedding_model",
    "PYTEST_EVAL_THRESHOLD": "threshold",
    "PYTEST_EVAL_BUDGET": "budget",
    "PYTEST_EVAL_SNAPSHOT_DIR": "snapshot_dir",
}

_CLI_MAP: dict[str, str] = {
    "ai_provider": "provider",
    "ai_model": "model",
    "ai_threshold": "threshold",
    "ai_budget": "budget",
    "ai_report": "report",
    "ai_verbose": "verbose",
}

_FLOAT_FIELDS = {"threshold", "budget"}
_BOOL_FIELDS = {"snapshot_update", "verbose"}


def _coerce(field_name: str, value: Any) -> Any:
    if value is None:
        return None
    if field_name in _FLOAT_FIELDS:
        return float(value)
    if field_name in _BOOL_FIELDS:
        return bool(value)
    return value


def _load_pyproject(config: EvalConfig) -> None:
    if tomllib is None:
        return
    pyproject = Path.cwd() / "pyproject.toml"
    if not pyproject.exists():
        return
    with open(pyproject, "rb") as f:
        data = tomllib.load(f)
    ini_options = data.get("tool", {}).get("pytest", {}).get("ini_options", {})
    for toml_key, attr in _FIELD_MAP.items():
        if toml_key in ini_options:
            setattr(config, attr, _coerce(attr, ini_options[toml_key]))


def _load_env(config: EvalConfig) -> None:
    for env_key, attr in _ENV_MAP.items():
        value = os.environ.get(env_key)
        if value is not None:
            setattr(config, attr, _coerce(attr, value))


def _load_cli(config: EvalConfig, pytestconfig: Any) -> None:
    for cli_key, attr in _CLI_MAP.items():
        value = pytestconfig.getoption(cli_key, default=None)
        if value is not None:
            setattr(config, attr, _coerce(attr, value))
    if pytestconfig.getoption("snapshot_update", default=None):
        config.snapshot_update = True


def load_config(pytestconfig: Any | None = None) -> EvalConfig:
    config = EvalConfig()
    _load_pyproject(config)
    _load_env(config)
    if pytestconfig is not None:
        _load_cli(config, pytestconfig)
    return config
