"""Tests for the pytest plugin integration."""

from __future__ import annotations


def test_plugin_registers(pytester):
    """Verify the plugin is loaded and the ai fixture is available."""
    pytester.makepyfile(
        """
        def test_ai_fixture_exists(ai):
            assert ai is not None
            assert hasattr(ai, 'similar')
            assert hasattr(ai, 'judge')
            assert hasattr(ai, 'valid_json')
            assert hasattr(ai, 'cost')
            assert hasattr(ai, 'latency')
        """
    )
    result = pytester.runpytest("-v")
    result.assert_outcomes(passed=1)


def test_ai_marker_registered(pytester):
    """Verify the @pytest.mark.ai marker is registered."""
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.ai
        def test_marked(ai):
            assert ai is not None
        """
    )
    result = pytester.runpytest("-v", "-m", "ai")
    result.assert_outcomes(passed=1)


def test_cli_options_registered(pytester):
    """Verify CLI options are available."""
    result = pytester.runpytest("--help")
    result.stdout.fnmatch_lines(["*--ai-provider*", "*--ai-model*", "*--ai-threshold*"])


def test_valid_json_integration(pytester):
    """Test valid_json works end-to-end through the plugin."""
    pytester.makepyfile(
        """
        def test_json(ai):
            result = ai.valid_json('{"name": "Paris", "country": "France"}')
            assert result["name"] == "Paris"
        """
    )
    result = pytester.runpytest("-v")
    result.assert_outcomes(passed=1)


def test_valid_json_failure(pytester):
    """Test valid_json raises AssertionError on invalid JSON."""
    pytester.makepyfile(
        """
        def test_bad_json(ai):
            ai.valid_json("not json")
        """
    )
    result = pytester.runpytest("-v")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*JSON validation failed*"])


def test_tui_summary_rendered(pytester):
    """Verify the TUI summary table appears in output."""
    pytester.makepyfile(
        """
        def test_json_a(ai):
            ai.valid_json('{"a": 1}')

        def test_json_b(ai):
            ai.valid_json('{"b": 2}')
        """
    )
    result = pytester.runpytest("-v")
    result.assert_outcomes(passed=2)
    result.stdout.fnmatch_lines(
        [
            "*pytest-eval*",
            "*test_json_a*",
            "*test_json_b*",
            "*2 tests*2 passed*",
        ]
    )


def test_tui_metric_detail_on_failure(pytester):
    """Verify metric detail lines appear for failed tests."""
    pytester.makepyfile(
        """
        def test_bad(ai):
            ai.valid_json("not json")
        """
    )
    result = pytester.runpytest("-v")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(
        [
            "*valid_json*0.00*",
        ]
    )
