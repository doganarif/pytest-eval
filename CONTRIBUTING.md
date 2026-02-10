# Contributing to pytest-eval

## Setup

```bash
git clone https://github.com/doganarif/pytest-eval.git
cd pytest-eval
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Development

```bash
# Run tests
pytest tests/ -v

# Type checking
mypy pytest_eval/ --ignore-missing-imports

# Lint
ruff check pytest_eval/ tests/
ruff format pytest_eval/ tests/
```

## Tests

All tests must pass before submitting a PR:

```bash
pytest tests/ -v
mypy pytest_eval/ --ignore-missing-imports
```

Unit tests use mock providers — no API keys needed to run the test suite.

## Architecture

```
pytest_eval/
    plugin.py        # pytest hooks, fixtures, CLI options
    fixture.py       # AIFixture (the `ai` object)
    display.py       # TUI rendering (score bars, summary table)
    config.py        # Config loading (CLI > env > pyproject.toml)
    cost.py          # Cost tracking with budget enforcement
    snapshot.py      # Snapshot regression testing
    report.py        # JSON report generation
    metrics/         # Evaluation metrics
    providers/       # LLM provider implementations
```

## Pull Requests

- Keep changes focused — one feature or fix per PR
- Add tests for new functionality
- Run the full test suite before submitting
- Follow existing code style (ruff handles formatting)
