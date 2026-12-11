"""Tests for the identifiability threshold sensitivity analysis.

The distinction that matters, and that this file pins:

- a **structural** rank deficiency (rank < n_params, max|corr| = 1.0) is
  a property of the parameterisation and no threshold can rescue it;
- a **numerical** near-collinearity (rank = n_params, max|corr| slightly
  above the cutoff) is a property of the data and the threshold decides
  the verdict.

The arm D run showed the large untrained model finding the fix that
removes the structural case on its own, with the residual difference
between arms coming from the threshold. These tests make sure the
analysis that claims that is pinned to the actual behaviour.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from identifiability_sensitivity import (  # noqa: E402
    ARRHENIUS_ALL_FREE,
    ARRHENIUS_FIXED_R,
    _verdict_at,
)


def test_a_rank_deficient_fit_is_not_rescued_by_a_looser_threshold() -> None:
    """Rank 2 of 3 is structural: the verdict cannot change."""
    ident = {"numerical_rank": 2, "n_params": 3, "max_abs_correlation": 1.0}
    for threshold in (0.98, 0.985, 0.99, 0.999):
        verdict = _verdict_at({"identifiability": ident}, threshold)
        assert verdict == "rank_deficient", f"threshold {threshold} changed the verdict"


def test_a_full_rank_fit_below_the_threshold_is_identifiable() -> None:
    ident = {"numerical_rank": 2, "n_params": 2, "max_abs_correlation": 0.9719}
    assert _verdict_at({"identifiability": ident}, 0.98) == "identifiable"


def test_a_full_rank_fit_just_above_the_threshold_is_collinear() -> None:
    """r = 0.9811 against a cutoff of 0.98 -- a margin of 0.0011."""
    ident = {"numerical_rank": 2, "n_params": 2, "max_abs_correlation": 0.9811}
    assert _verdict_at({"identifiability": ident}, 0.98) == "collinear"
    assert _verdict_at({"identifiability": ident}, 0.985) == "identifiable"


def test_the_model_fix_and_the_corpus_form_differ_structurally() -> None:
    """The two parameterisations the analysis compares.

    The model's fix drops ``R`` from the free parameters and fixes it at
    the physical gas constant; the corpus as posed fits all three. The
    first is full rank, the second is rank deficient.
    """
    assert ARRHENIUS_FIXED_R["free_params"] == ["A", "Ea"]
    assert ARRHENIUS_FIXED_R["fixed_params"] == {"R": 8.314}
    assert ARRHENIUS_ALL_FREE["free_params"] == ["A", "Ea", "R"]
    assert "fixed_params" not in ARRHENIUS_ALL_FREE


def test_a_missing_identifiability_block_is_reported_as_unknown() -> None:
    """Never guess a verdict from a result that carries no identifiability."""
    assert _verdict_at({}, 0.98) == "unknown"
    assert _verdict_at({"identifiability": {}}, 0.98) == "unknown"
