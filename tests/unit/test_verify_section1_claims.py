"""Tests for the Section 1 claim verifier.

The verifier's whole purpose is to catch a prose number that has drifted
from the artifact. A verifier that silently passes everything would be
worse than none, so the test deliberately corrupts a claim and checks
that the verifier notices.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import verify_section1_claims as verifier  # noqa: E402


def test_the_real_claims_all_match() -> None:
    """Every claim §13.6.13 makes must match the recorded artifacts."""
    assert verifier.main() == 0


def test_a_wrong_claim_is_caught() -> None:
    """A drifted claim must fail the verifier."""
    original = list(verifier.FAMILY_CLAIMS)
    try:
        # Claim arm B accepted 5 items on Arrhenius. It accepted 0.
        verifier.FAMILY_CLAIMS = [
            ("B", "arrhenius_001", 5, 20),
            *(
                claim
                for claim in original
                if claim[:2] != ("B", "arrhenius_001")
            ),
        ]
        assert verifier.main() == 1
    finally:
        verifier.FAMILY_CLAIMS = original


def test_a_wrong_fix_profile_is_caught() -> None:
    """A drifted Arrhenius-fix number must fail the verifier."""
    original = dict(verifier.FIX_CLAIMS)
    try:
        verifier.FIX_CLAIMS = {
            "B": {"reached_fix": 19, "regressed": 20, "held": 0},
            "D": original["D"],
        }
        assert verifier.main() == 1
    finally:
        verifier.FIX_CLAIMS = original


def test_a_wrong_calibration_count_is_caught() -> None:
    """A drifted calibration-call number must fail the verifier."""
    original = dict(verifier.CALIBRATION_CLAIMS)
    try:
        verifier.CALIBRATION_CLAIMS = {
            "E": original["E"],
            "D": {**original["D"], "calls": 99},
        }
        assert verifier.main() == 1
    finally:
        verifier.CALIBRATION_CLAIMS = original


def test_the_loop_collapse_claim_is_checked() -> None:
    """The kinetics loop-collapse must be asserted, not assumed.

    A verifier that quietly stopped checking the loop would let the
    §13.6.13.3a claim rot. Tightening the threshold to zero distinct
    actions must make it fail.
    """
    original = verifier.MAX_LOOP_DISTINCT
    try:
        verifier.MAX_LOOP_DISTINCT = 0
        assert verifier.main() == 1
    finally:
        verifier.MAX_LOOP_DISTINCT = original
