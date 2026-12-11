"""Tests for the decision-rule script.

The script must never quietly substitute a different comparison for the
pre-registered one, and it must never use a post-hoc metric to decide.
Those two properties are what make the result citable, so they are the
ones tested here.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from apply_decision_rule import (  # noqa: E402
    MINIMUM_MARGIN_POINTS,
    _compare,
    _has_verified_metric,
)


def _summary(short: str, kind: str, success: float, ci: list[float]) -> dict:
    return {
        "arm": short,
        "short": short,
        "kind": kind,
        "verified_success": success,
        "verified_success_ci95": ci,
    }


def test_a_single_turn_arm_has_no_verified_metric() -> None:
    """Arm C never executed a tool, so the rule's metric does not exist for it."""
    assert not _has_verified_metric(
        _summary("C", "single", 0.0, [0.0, 0.0])
    )
    assert _has_verified_metric(_summary("D", "multi", 0.327, [0.083, 0.700]))


def test_a_larger_margin_with_overlapping_cis_does_not_satisfy_the_rule() -> None:
    """Both preconditions are required."""
    challenger = _summary("E", "multi", 0.615, [0.0, 1.0])
    baseline = _summary("D", "multi", 0.327, [0.083, 0.700])
    comparison = _compare(challenger, baseline)
    assert comparison["margin_points"] > MINIMUM_MARGIN_POINTS
    assert comparison["confidence_intervals_overlap"] is True
    assert comparison["rule_satisfied"] is False


def test_a_separated_comparison_satisfies_the_rule() -> None:
    challenger = _summary("B", "multi", 0.600, [0.500, 0.700])
    baseline = _summary("D", "multi", 0.327, [0.083, 0.300])
    comparison = _compare(challenger, baseline)
    assert comparison["margin_at_least_15_points"] is True
    assert comparison["confidence_intervals_overlap"] is False
    assert comparison["rule_satisfied"] is True


def test_a_smaller_margin_with_separated_cis_does_not_satisfy_the_rule() -> None:
    challenger = _summary("B", "multi", 0.400, [0.350, 0.450])
    baseline = _summary("D", "multi", 0.327, [0.083, 0.300])
    comparison = _compare(challenger, baseline)
    assert comparison["confidence_intervals_overlap"] is False
    assert comparison["margin_at_least_15_points"] is False
    assert comparison["rule_satisfied"] is False
