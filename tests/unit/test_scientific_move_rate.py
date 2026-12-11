"""Tests for the secondary scientific-move metric.

The metric separates three outcomes that `verified_success` collapses
into one:

1. the trajectory was **wrong** -- the fit did not converge, the
   parameters were not recovered, or the parameterisation was rank
   deficient;
2. the trajectory was **threshold-limited** -- converged, recovered, full
   rank, and rejected only by Rosolver's correlation cutoff;
3. the trajectory was **accepted**.

Case 2 is the one that matters for the arm comparison, because Rosolver
applies a hard `corr_threshold = 0.98` and the large untrained model's
correct Arrhenius parameterisation lands at max|corr| = 0.9719-0.9868.
A metric that treated "not jointly identifiable" as a scientific failure
would have reported 2/19 for arm D when the model made the correct move
on 18 of 19 items.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from scientific_move_rate import (  # noqa: E402
    _scientific_move,
    _threshold_limited,
)


def _record(
    *,
    converged: bool = True,
    recovered: bool = True,
    max_relative_error: float = 0.04,
    dimensionally_consistent: bool = True,
    identifiable: bool = True,
    numerical_rank: int = 2,
    n_params: int = 2,
    max_abs_correlation: float = 0.97,
) -> dict:
    return {
        "evaluation": {
            "calibration": {"converged": converged, "r2": 0.99},
            "equation_recovery": {
                "recovered": recovered,
                "max_relative_error": max_relative_error,
            },
            "physical_validation": {"dimensionally_consistent": dimensionally_consistent},
            "uncertainty": {
                "identifiability": {
                    "identifiable": identifiable,
                    "numerical_rank": numerical_rank,
                    "n_params": n_params,
                    "max_abs_correlation": max_abs_correlation,
                }
            },
        }
    }


def test_a_correct_full_rank_fit_is_a_scientific_move() -> None:
    reached, reasons = _scientific_move(_record())
    assert reached
    assert reasons == []


def test_a_threshold_limited_fit_is_still_a_scientific_move() -> None:
    """Full rank, converged, recovered -- rejected only by the cutoff."""
    record = _record(identifiable=False, max_abs_correlation=0.9811)
    reached, reasons = _scientific_move(record)
    assert reached, reasons
    assert reasons == []


def test_a_threshold_limited_fit_is_counted_as_threshold_limited() -> None:
    record = _record(identifiable=False, max_abs_correlation=0.9811)
    assert _threshold_limited(record)


def test_a_rank_deficient_fit_is_not_a_scientific_move() -> None:
    """Rank 2 of 3 is structural: no threshold rescues it."""
    record = _record(
        identifiable=False, numerical_rank=2, n_params=3, max_abs_correlation=1.0
    )
    reached, reasons = _scientific_move(record)
    assert not reached
    assert any("rank deficient" in reason for reason in reasons)


def test_a_rank_deficient_fit_is_not_threshold_limited() -> None:
    """It is a wrong answer, not a threshold artifact."""
    record = _record(
        identifiable=False, numerical_rank=2, n_params=3, max_abs_correlation=1.0
    )
    assert not _threshold_limited(record)


def test_a_non_converged_fit_is_not_a_scientific_move() -> None:
    reached, reasons = _scientific_move(_record(converged=False))
    assert not reached
    assert any("converge" in reason for reason in reasons)


def test_an_unrecovered_fit_is_not_a_scientific_move() -> None:
    reached, reasons = _scientific_move(_record(recovered=False))
    assert not reached
    assert any("not recovered" in reason for reason in reasons)


def test_a_fit_beyond_the_recovery_tolerance_is_not_a_scientific_move() -> None:
    reached, reasons = _scientific_move(_record(max_relative_error=0.4))
    assert not reached
    assert any("parameter error" in reason for reason in reasons)


def test_a_record_with_no_evaluation_is_not_a_scientific_move() -> None:
    reached, reasons = _scientific_move({})
    assert not reached
    assert reasons == ["no evaluation recorded"]
