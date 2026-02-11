"""pytest plugin — hooks, fixtures, markers, CLI options, and TUI display."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

import pytest

from pytest_eval.config import EvalConfig, load_config
from pytest_eval.display import EvalDisplay, format_summary, format_test_detail
from pytest_eval.fixture import AIFixture
from pytest_eval.report import EvalTestResult, ReportCollector
from pytest_eval.snapshot import SnapshotStore

# ── CLI Options ──────────────────────────────────────────


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("ai", "pytest-eval: LLM testing for humans")
    group.addoption(
        "--ai-provider",
        dest="ai_provider",
        default=None,
        help="LLM provider (openai, anthropic, litellm, local). Default: openai",
    )
    group.addoption(
        "--ai-model",
        dest="ai_model",
        default=None,
        help="LLM model name. Default: gpt-4o-mini",
    )
    group.addoption(
        "--ai-threshold",
        dest="ai_threshold",
        type=float,
        default=None,
        help="Default similarity threshold (0-1). Default: 0.8",
    )
    group.addoption(
        "--ai-budget",
        dest="ai_budget",
        type=float,
        default=None,
        help="Maximum budget in USD per test run.",
    )
    group.addoption(
        "--ai-report",
        dest="ai_report",
        default=None,
        help="Path to write JSON report (e.g. report.json).",
    )
    group.addoption(
        "--ai-verbose",
        dest="ai_verbose",
        action="store_true",
        default=None,
        help="Show metric detail lines for every test (not just failures).",
    )
    group.addoption(
        "--snapshot-update",
        dest="snapshot_update",
        action="store_true",
        default=False,
        help="Update snapshot baselines.",
    )


# ── Stash keys ───────────────────────────────────────────

_config_key = pytest.StashKey[EvalConfig]()
_report_key = pytest.StashKey[ReportCollector]()
_fixture_key = pytest.StashKey[AIFixture | None]()
_displays_key = pytest.StashKey[list[EvalDisplay]]()

# Module-level ref for hooks that don't receive config directly
_pytest_config: pytest.Config | None = None


# ── Plugin setup ─────────────────────────────────────────


def pytest_configure(config: pytest.Config) -> None:
    global _pytest_config
    _pytest_config = config

    config.addinivalue_line("markers", "ai: mark test as an AI evaluation test")
    config.addinivalue_line("markers", "ai(cost='high'): mark AI test with cost level")

    eval_config = load_config(config)
    config.stash[_config_key] = eval_config
    config.stash[_report_key] = ReportCollector()
    config.stash[_displays_key] = []


# ── Fixture ──────────────────────────────────────────────


@pytest.fixture
def ai(request: pytest.FixtureRequest) -> AIFixture:
    """The pytest-eval AI fixture. Provides all evaluation methods."""
    config: EvalConfig = request.config.stash[_config_key]
    snapshot_store = SnapshotStore(config.snapshot_dir)
    fixture = AIFixture(config=config, snapshot_store=snapshot_store)
    request.config.stash[_fixture_key] = fixture
    return fixture


# ── Test result capture ──────────────────────────────────


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, Any, None]:
    """Capture test results, record display data, attach to report."""
    outcome = yield
    report = outcome.get_result()

    if call.when != "call":
        return

    config = item.config
    fixture: AIFixture | None = config.stash.get(_fixture_key, None)
    if fixture is None:
        return

    report_collector: ReportCollector = config.stash[_report_key]
    displays: list[EvalDisplay] = config.stash[_displays_key]

    # Build structured display data
    td = EvalDisplay(
        nodeid=item.nodeid,
        passed=report.passed,
        events=fixture.events,
        cost=fixture.cost,
        latency=fixture.latency,
    )
    displays.append(td)

    # Store on the report for per-test rendering
    report.eval_display = td  # type: ignore[attr-defined]

    # JSON report
    report_collector.add(
        EvalTestResult(
            test_name=item.nodeid,
            passed=report.passed,
            metrics=fixture.metric_results,
            cost=fixture.cost,
            latency=fixture.latency,
        )
    )

    # Clear fixture reference for next test
    config.stash[_fixture_key] = None


# ── Per-test TUI output ─────────────────────────────────


@pytest.hookimpl(trylast=True)
def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Print metric detail lines after each test."""
    if report.when != "call":
        return

    td: EvalDisplay | None = getattr(report, "eval_display", None)
    if td is None or not td.events:
        return

    config = _pytest_config
    show_detail = not report.passed

    if not show_detail and config is not None:
        eval_config: EvalConfig = config.stash.get(_config_key, EvalConfig())  # type: ignore[arg-type]
        show_detail = bool(eval_config.verbose) or config.option.verbose > 0

    if show_detail:
        tw = _get_terminal_writer(config)
        if tw is not None:
            try:
                tw.write(format_test_detail(td) + "\n")
            except ValueError:
                pass  # terminal writer closed (e.g. piped output)


def _get_terminal_writer(config: Any) -> Any:
    """Try to get pytest's terminal writer."""
    if config is None:
        return None
    try:
        reporter = config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            return reporter._tw
    except Exception:
        pass
    return None


# ── Session summary ──────────────────────────────────────


def pytest_terminal_summary(
    terminalreporter: Any,
    exitstatus: int,
    config: pytest.Config,
) -> None:
    """Print the TUI summary table and write report file if requested."""
    displays: list[EvalDisplay] = config.stash[_displays_key]
    eval_config: EvalConfig = config.stash[_config_key]
    report_collector: ReportCollector = config.stash[_report_key]

    if not displays:
        return

    # Render and print the summary table
    table = format_summary(displays)
    terminalreporter._tw.write(table + "\n")

    # Write JSON report if requested
    if eval_config.report:
        report_collector.write_json(eval_config.report)
        terminalreporter.write_line(f"  report written to: {eval_config.report}")
