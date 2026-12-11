"""Tests for the headline-findings script.

The script assembles the programme's summary from the recorded artifacts.
Two things could silently corrupt it:

1. the **fix-regression** profile, which must count a model as having
   "reached the fix" only when it actually got a *fitting* calibration
   with `R` held fixed — not merely when it mentioned `fixed_params`;
2. the **per-family** breakdown, which must count calibration outcomes
   per family rather than in aggregate, because the three families have
   completely different difficulty.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from headline_findings import (  # noqa: E402
    _by_family,
    _fix_regression_profile,
    _load,
    _tool_profile,
)


def test_a_failed_calibration_does_not_count_as_reaching_the_fix() -> None:
    """The fix requires a *fitting* calibration with `R` held fixed."""
    records = [
        {
            "decision": "inconclusive",
            "steps_taken": 2,
            "steps": [
                {
                    "action": "calibration",
                    "status": "Failed",
                    "arguments": {"fixed_params": {}},
                },
                {
                    "action": "calibration",
                    "status": "Failed",
                    "arguments": {"fixed_params": {"R": 8.314}},
                },
            ],
        }
    ]
    profile = _fix_regression_profile(records)
    assert profile["reached_a_fitting_calibration_with_R_fixed"] == 0
    assert profile["then_regressed"] == 0
    assert profile["then_held"] == 0


def test_dropping_the_fix_after_finding_it_is_a_regression() -> None:
    records = [
        {
            "decision": "inconclusive",
            "steps_taken": 2,
            "steps": [
                {
                    "action": "calibration",
                    "status": "Warning",
                    "arguments": {"fixed_params": {"R": 8.314}},
                },
                {
                    "action": "calibration",
                    "status": "Failed",
                    "arguments": {"fixed_params": {}},
                },
            ],
        }
    ]
    profile = _fix_regression_profile(records)
    assert profile["reached_a_fitting_calibration_with_R_fixed"] == 1
    assert profile["then_regressed"] == 1
    assert profile["then_held"] == 0


def test_keeping_the_fix_is_not_a_regression() -> None:
    records = [
        {
            "decision": "accepted",
            "steps_taken": 2,
            "steps": [
                {
                    "action": "calibration",
                    "status": "Warning",
                    "arguments": {"fixed_params": {"R": 8.314}},
                },
                {
                    "action": "calibration",
                    "status": "Passed",
                    "arguments": {"fixed_params": {"R": 8.314}},
                },
            ],
        }
    ]
    profile = _fix_regression_profile(records)
    assert profile["reached_a_fitting_calibration_with_R_fixed"] == 1
    assert profile["then_regressed"] == 0
    assert profile["then_held"] == 1


def test_the_tool_profile_counts_distinct_actions_and_converged_fits() -> None:
    records = [
        {
            "decision": "accepted",
            "steps_taken": 2,
            "parse_failures": 0,
            "tool_calls_failed": 0,
            "steps": [
                {
                    "action": "dimensional_analysis",
                    "status": "Passed",
                    "arguments": {},
                    "result_summary": {},
                },
                {
                    "action": "calibration",
                    "status": "Warning",
                    "arguments": {},
                    "result_summary": {"converged": True, "r2": 0.99},
                },
            ],
        }
    ]
    profile = _tool_profile(records)
    assert profile["distinct_actions"] == 2
    assert profile["calibration_calls"] == 1
    assert profile["calibrations_converged"] == 1
    assert profile["items_with_good_fit"] == 1


def test_the_per_family_breakdown_is_kept_separate() -> None:
    records = [
        {
            "seed_id": "a",
            "decision": "accepted",
            "steps": [{"action": "calibration", "status": "Passed", "arguments": {}}],
        },
        {
            "seed_id": "a",
            "decision": "inconclusive",
            "steps": [{"action": "calibration", "status": "Warning", "arguments": {}}],
        },
        {
            "seed_id": "b",
            "decision": "inconclusive",
            "steps": [{"action": "simulation", "status": "Passed", "arguments": {}}],
        },
    ]
    families = _by_family(records)
    assert families["a"]["n"] == 2
    assert families["a"]["accepted"] == 1
    assert families["a"]["calibration_statuses"] == {"Passed": 1, "Warning": 1}
    assert families["b"]["n"] == 1
    assert families["b"]["accepted"] == 0
    assert families["b"]["calibration_statuses"] == {}


def test_the_recorded_arm_b_run_reaches_one_tool_on_arrhenius() -> None:
    """The load-bearing claim of §13.6.9.2, checked against the artifact."""
    records = _load("bench_agent_base.jsonl")
    if not records:
        return
    families = _by_family(records)
    arrhenius = families.get("arrhenius_001")
    assert arrhenius is not None
    assert len(arrhenius["actions"]) == 1
    assert set(arrhenius["actions"]) == {"calibration"}
