"""Terminal UI rendering — score bars, metric lines, summary table.

Uses ANSI escape codes + Unicode. No external dependencies.
Respects NO_COLOR (https://no-color.org/) and dumb terminals.
"""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field


# ── Color support detection ─────────────────────────────

def _supports_color() -> bool:
    if os.environ.get("NO_COLOR") is not None:
        return False
    if os.environ.get("FORCE_COLOR") is not None:
        return True
    term = os.environ.get("TERM", "")
    if term == "dumb":
        return False
    return hasattr(os, "isatty") and os.isatty(1)


_COLOR = _supports_color()


def _c(code: str, text: str) -> str:
    if not _COLOR:
        return text
    return f"\033[{code}m{text}\033[0m"


def green(t: str) -> str:
    return _c("32", t)


def red(t: str) -> str:
    return _c("31", t)


def yellow(t: str) -> str:
    return _c("33", t)


def cyan(t: str) -> str:
    return _c("36", t)


def dim(t: str) -> str:
    return _c("2", t)


def bold(t: str) -> str:
    return _c("1", t)


def bold_cyan(t: str) -> str:
    if not _COLOR:
        return t
    return f"\033[1;36m{t}\033[0m"


def bold_green(t: str) -> str:
    if not _COLOR:
        return t
    return f"\033[1;32m{t}\033[0m"


def bold_red(t: str) -> str:
    if not _COLOR:
        return t
    return f"\033[1;31m{t}\033[0m"


# ── Visible-width helpers (ANSI-aware) ──────────────────

_ANSI_RE = re.compile(r"\033\[[0-9;]*m")


def vlen(s: str) -> int:
    """Visible length of a string, excluding ANSI escape codes."""
    return len(_ANSI_RE.sub("", s))


def vpad(s: str, width: int) -> str:
    """Left-align string to `width`, accounting for ANSI codes."""
    return s + " " * max(0, width - vlen(s))


def vrpad(s: str, width: int) -> str:
    """Right-align string to `width`, accounting for ANSI codes."""
    return " " * max(0, width - vlen(s)) + s


def vcenter(s: str, width: int) -> str:
    """Center string to `width`, accounting for ANSI codes."""
    gap = max(0, width - vlen(s))
    left = gap // 2
    right = gap - left
    return " " * left + s + " " * right


# ── Data structures ─────────────────────────────────────

@dataclass
class MetricEvent:
    """A single metric evaluation recorded during a test."""

    method: str
    score: float
    passed: bool
    threshold: float | None = None
    detail: str = ""


@dataclass
class EvalDisplay:
    """Aggregated display data for one test."""

    nodeid: str
    passed: bool
    events: list[MetricEvent] = field(default_factory=list)
    cost: float = 0.0
    latency: float = 0.0


# ── Score bar ───────────────────────────────────────────

_BAR_CHARS = " ▏▎▍▌▋▊▉█"


def score_bar(score: float, threshold: float = 0.5, width: int = 15) -> str:
    """Render a colored score bar using fractional block elements.

    Example: ████████████░░░░  0.82
    """
    score = max(0.0, min(1.0, score))
    filled_exact = score * width
    full_blocks = int(filled_exact)
    fraction = filled_exact - full_blocks
    frac_idx = int(fraction * (len(_BAR_CHARS) - 1))

    bar = "█" * full_blocks
    if full_blocks < width:
        bar += _BAR_CHARS[frac_idx]
        bar += "░" * (width - full_blocks - 1)

    if score >= threshold:
        return green(bar)
    return red(bar)


# ── Per-metric line ─────────────────────────────────────

def format_metric_line(event: MetricEvent) -> str:
    """Format a single metric result as a terminal line.

    Example:
      ✓ similar       ██████████████░░  0.92  ≥0.80
      ✗ grounded      ████████░░░░░░░░  0.42  ≥0.70  unsupported claims
    """
    icon = green("✓") if event.passed else red("✗")
    method = cyan(vpad(event.method, 14))
    bar = score_bar(event.score, event.threshold or 0.5)
    score_str = f"{event.score:.2f}"

    parts = [f"    {icon} {method} {bar}  {score_str}"]
    if event.threshold is not None:
        parts.append(dim(f"≥{event.threshold:.2f}"))
    if event.detail:
        parts.append(dim(event.detail[:50]))
    return "  ".join(parts)


# ── Per-test detail block ──────────────────────────────

def format_test_detail(td: EvalDisplay) -> str:
    """Format the metric detail lines shown below a test result."""
    lines: list[str] = []
    for ev in td.events:
        lines.append(format_metric_line(ev))

    # Cost/latency footer
    cost_str = f"${td.cost:.4f}" if td.cost > 0 else dim("$0")
    footer = dim(f"    {cost_str}  │  {td.latency:.2f}s")
    lines.append(footer)
    return "\n".join(lines)


# ── Summary table ───────────────────────────────────────

def _short_name(nodeid: str) -> str:
    """Shorten node ID: 'tests/test_foo.py::TestClass::test_bar' → 'test_bar'."""
    if "::" in nodeid:
        return nodeid.split("::")[-1]
    return nodeid


def _term_width() -> int:
    return shutil.get_terminal_size((80, 24)).columns


def format_summary(results: list[EvalDisplay]) -> str:
    """Render the full summary table shown at session end.

    ──────────────────────────────────────────────────────────────
      pytest-eval                                         v0.1.0
    ──────────────────────────────────────────────────────────────

      Test                    Result   Score               Cost
     ─────────────────────────────────────────────────────────────
      test_capital              ✓     █████████████░░  0.92  $0.00
      test_json                 ✓     ███████████████  1.00     $0
      test_grounded             ✗     ████████░░░░░░░  0.42  $0.00
     ─────────────────────────────────────────────────────────────
      3 tests  │  2 passed  │  1 failed  │  $0.0046 total
    ──────────────────────────────────────────────────────────────
    """
    if not results:
        return ""

    names = [_short_name(r.nodeid) for r in results]
    name_w = max(max(len(n) for n in names), 4)
    name_w = min(name_w, 36)

    bar_w = 15
    # Total table inner width
    table_w = name_w + 2 + 8 + bar_w + 2 + 5 + 2 + 8
    # Clamp to terminal
    tw = max(table_w, 50)

    lines: list[str] = []

    # ── Header ──────────────────────────────────────────
    rule = bold_cyan("─" * tw)
    lines.append("")
    lines.append(f"  {rule}")
    title = bold_cyan("pytest-eval")
    version = dim("v0.1.0")
    gap = tw - vlen(title) - vlen(version)
    lines.append(f"  {title}{' ' * gap}{version}")
    lines.append(f"  {rule}")
    lines.append("")

    # ── Column headers ──────────────────────────────────
    hdr_test = bold(vpad("Test", name_w))
    hdr_result = bold(vcenter("Result", 8))
    hdr_score = bold(vpad("Score", bar_w + 2 + 5))
    hdr_cost = bold(vrpad("Cost", 8))
    lines.append(f"    {hdr_test}  {hdr_result}{hdr_score}  {hdr_cost}")

    thin_rule = dim("─" * tw)
    lines.append(f"  {thin_rule}")

    # ── Rows ────────────────────────────────────────────
    for result, name in zip(results, names):
        name_cell = vpad(name[:name_w], name_w)

        status_icon = green("  ✓   ") if result.passed else red("  ✗   ")
        status_cell = status_icon

        # Best representative score: min across events (worst = test-determining)
        if result.events:
            scores = [e.score for e in result.events]
            repr_score = min(scores)
            avg_threshold = 0.5
            for e in result.events:
                if e.threshold is not None:
                    avg_threshold = e.threshold
                    break
        else:
            repr_score = 1.0
            avg_threshold = 0.5

        bar = score_bar(repr_score, avg_threshold, bar_w)
        score_str = f"{repr_score:.2f}"

        if result.cost > 0:
            cost_str = vrpad(f"${result.cost:.4f}", 8)
        else:
            cost_str = vrpad(dim("$0"), 8)

        lines.append(
            f"    {name_cell}  {status_cell}{bar}  {score_str}  {cost_str}"
        )

    lines.append(f"  {thin_rule}")

    # ── Footer totals ───────────────────────────────────
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    failed = total - passed
    total_cost = sum(r.cost for r in results)

    parts: list[str] = []
    parts.append(bold(f"{total} tests"))
    parts.append(bold_green(f"{passed} passed"))
    if failed:
        parts.append(bold_red(f"{failed} failed"))
    parts.append(f"${total_cost:.4f} total")

    lines.append(f"    {'  │  '.join(parts)}")
    lines.append(f"  {rule}")
    lines.append("")

    return "\n".join(lines)
