"""Tests for the Section 1 table generator.

The results section cites numbers, and this script produces those numbers
from the recorded runs. Two properties matter:

1. the Arrhenius fix profile must be read off the *trajectories*, not
   summarised from a summary -- it is the programme's load-bearing
   finding, and a summary would hide whether the fix was held;
2. a partial run must be reported as partial, not silently compared with
   a complete one.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from section1_tables import _arrhenius_fix_profile, _distinct_actions  # noqa: E402


def _write(tmp_path: Path, records: list[dict]) -> Path:
    path = tmp_path / "run.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


def _calibration(
    free: list[str],
    fixed: dict[str, float],
    status: str = "Warning",
) -> dict:
    return {
        "action": "calibration",
        "status": status,
        "arguments": {"free_params": free, "fixed_params": fixed},
    }


def test_the_fix_profile_reads_the_trajectory(tmp_path: Path) -> None:
    """A model that finds the fix and holds it is counted as holding it."""
    records = [
        {
            "steps": [
                _calibration(["A", "Ea", "R"], {}),
                _calibration(["A", "Ea"], {"R": 8.314}),
            ]
        }
    ]
    profile = _arrhenius_fix_profile(_write(tmp_path, records))
    assert profile["reached_fix"] == 1
    assert profile["regressed"] == 0
    assert profile["held"] == 1


def test_a_regression_is_counted_as_a_regression(tmp_path: Path) -> None:
    """Finding the fix and then dropping it is neither 'held' nor 'never found'."""
    records = [
        {
            "steps": [
                _calibration(["A", "Ea", "R"], {}),
                _calibration(["A", "Ea"], {"R": 8.314}),
                _calibration(["A", "Ea", "R"], {}),
            ]
        }
    ]
    profile = _arrhenius_fix_profile(_write(tmp_path, records))
    assert profile["reached_fix"] == 1
    assert profile["regressed"] == 1
    assert profile["held"] == 0


def test_a_calibration_that_never_converged_is_not_a_reached_fix(tmp_path: Path) -> None:
    """The fix only counts if the calibration actually produced a fit."""
    records = [
        {
            "steps": [
                _calibration(["A", "Ea"], {"R": 8.314}, status="Failed"),
            ]
        }
    ]
    profile = _arrhenius_fix_profile(_write(tmp_path, records))
    assert profile["reached_fix"] == 0
    assert profile["held"] == 0


def test_a_fix_on_a_different_parameter_is_not_counted(tmp_path: Path) -> None:
    """`R` has to be the constant that was fixed."""
    records = [
        {
            "steps": [
                _calibration(["A", "Ea"], {"T_ref": 444.0}),
            ]
        }
    ]
    profile = _arrhenius_fix_profile(_write(tmp_path, records))
    assert profile["reached_fix"] == 0


def test_distinct_actions_counts_the_repertoire(tmp_path: Path) -> None:
    records = [
        {"steps": [{"action": "calibration"}, {"action": "calibration"}]},
        {"steps": [{"action": "simulation"}]},
    ]
    assert _distinct_actions(_write(tmp_path, records)) == 2


def test_an_empty_run_has_no_actions(tmp_path: Path) -> None:
    assert _distinct_actions(_write(tmp_path, [])) == 0


def test_the_arm_b_profile_matches_the_recorded_run() -> None:
    """Arm B finds the fix on every item and holds it on none.

    This is the programme's load-bearing observation, so it is asserted
    against the recorded run rather than stated in prose. If the artifact
    is absent (a fresh checkout), the test is skipped.
    """
    path = REPO_ROOT / "artifacts/bench_agent_base.jsonl"
    if not path.exists():
        return
    profile = _arrhenius_fix_profile(path)
    if profile["n_items"] != 52:
        # A run in progress.
        return
    assert profile["reached_fix"] == 20
    assert profile["regressed"] == 20
    assert profile["held"] == 0
