"""Verify that the numbers cited in §13.6.13 match the recorded artifacts.

The results section cites numbers in prose. A prose number cannot be
regenerated, so it can silently drift. This script extracts the
*checkable* claims — the ones with a defined value in the artifacts — and
asserts them against the data.

What it checks:

- the per-family accepted counts for every arm;
- the Arrhenius fix profile for arms B and D;
- the distinct action counts;
- the protocol-cost counters;
- the Arm E single-turn family breakdown (52/52 action_match including
  20/20 on Arrhenius) -- the nuance that the trained model's gap is in
  multi-step execution, not in action selection.

Usage:
    .venv/bin/python scripts/verify_section1_claims.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from final_arm_table import _item_experiments, summarise  # noqa: E402
from section1_tables import _arrhenius_fix_profile, _distinct_actions  # noqa: E402

# A complete arm run has all 52 items. A partial run means the benchmark
# is still going and the numbers in the table are provisional.
COMPLETE_ITEMS = 52

# The claims §13.6.13 makes, as (arm short name, family, accepted, n).
FAMILY_CLAIMS = [
    ("B", "arrhenius_001", 0, 20),
    ("B", "first_order_kinetics_ode_001", 0, 12),
    ("B", "kinematics_velocity_001", 0, 20),
    ("D", "arrhenius_001", 2, 20),
    ("D", "first_order_kinetics_ode_001", 1, 12),
    ("D", "kinematics_velocity_001", 14, 20),
]

# The claims §13.6.13.2 makes about the Arrhenius fix.
FIX_CLAIMS = {
    "B": {"reached_fix": 20, "regressed": 20, "held": 0},
    "D": {"reached_fix": 19, "regressed": 8, "held": 11},
}

# The claims §13.6.13.2 and §13.6.10.2 make about the repertoire.
DISTINCT_CLAIMS = {"B": 4, "D": 8}

# The protocol-cost row in §13.6.10.2.
PROTOCOL_CLAIMS = {
    "B": {"parse_failures": 0, "tool_failures": 259, "schema_normalised": 264},
    "D": {"parse_failures": 12, "tool_failures": 66, "schema_normalised": 135},
    "E": {"parse_failures": 0, "tool_failures": 100, "schema_normalised": 110},
}

ARM_PATHS = {
    "B": "artifacts/bench_agent_base.jsonl",
    "D": "artifacts/bench_subq_agent_test.jsonl",
    "E": "artifacts/bench_agent_sft.jsonl",
}

# The single-turn arm E, measured with the schema absent from the prompt.
SINGLE_TURN_E = "artifacts/bench_sft_full_pure_test.jsonl"

# The §13.6.13.3 mechanism table: how the calibration calls differ.
# These are counted off the recorded trajectories.
CALIBRATION_CLAIMS = {
    "E": {
        "calls": 60,
        "with_free_params": 35,
        "with_fixed_params": 0,
        "passed": 20,
        "warning": 5,
        "failed": 35,
    },
    "D": {
        "calls": 108,
        "with_free_params": 107,
        "with_fixed_params": 63,
        "passed": 31,
        "warning": 74,
        "failed": 3,
    },
}

# The §13.6.13.3a loop-collapse claim: on the kinetics family both arms
# fill the whole step budget with a tiny repertoire. The claim is about
# the *shape* of the trajectory, so it is asserted as a shape and not as
# a count: every item reaches the step budget, and the number of
# distinct actions is at most three (arm B uses two or three, arm E uses
# one).
LOOP_CLAIM_FAMILIES = {
    "B": "first_order_kinetics_ode_001",
    "E": "first_order_kinetics_ode_001",
}
MAX_LOOP_DISTINCT = 3


def _records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]


def main() -> int:
    mapping = _item_experiments()
    failures: list[str] = []

    # --- The per-family claims -------------------------------------------
    print("Per-family accepted counts (the §13.6.13.3 table):")
    for short, family, accepted, n in FAMILY_CLAIMS:
        path = REPO_ROOT / ARM_PATHS[short]
        records = _records(path)
        if not records:
            print(f"  skip  arm {short} -- no artifact")
            continue
        family_records = [r for r in records if r.get("seed_id") == family]
        got_n = len(family_records)
        got_accepted = sum(1 for r in family_records if r.get("decision") == "accepted")
        ok = got_accepted == accepted and got_n == n
        mark = "ok  " if ok else "FAIL"
        print(f"  {mark}  arm {short} {family}: {got_accepted}/{got_n} (claimed {accepted}/{n})")
        if not ok:
            failures.append(
                f"arm {short} {family}: claimed {accepted}/{n}, artifact has {got_accepted}/{got_n}"
            )

    # --- The Arrhenius fix claims -----------------------------------------
    print("\nThe Arrhenius fix profile (the §13.6.13.2 table):")
    for short, expected in FIX_CLAIMS.items():
        path = REPO_ROOT / ARM_PATHS[short]
        if not path.exists():
            print(f"  skip  arm {short} -- no artifact")
            continue
        profile = _arrhenius_fix_profile(path)
        for key, value in expected.items():
            got = profile[key]
            ok = got == value
            mark = "ok  " if ok else "FAIL"
            print(f"  {mark}  arm {short} {key}: {got} (claimed {value})")
            if not ok:
                failures.append(f"arm {short} {key}: claimed {value}, artifact has {got}")

    # --- The repertoire claims --------------------------------------------
    print("\nDistinct action types (the §13.6.13.2 table):")
    for short, expected in DISTINCT_CLAIMS.items():
        path = REPO_ROOT / ARM_PATHS[short]
        if not path.exists():
            continue
        got = _distinct_actions(path)
        ok = got == expected
        mark = "ok  " if ok else "FAIL"
        print(f"  {mark}  arm {short}: {got} (claimed {expected})")
        if not ok:
            failures.append(f"arm {short} distinct actions: claimed {expected}, artifact has {got}")

    # --- The protocol-cost claims -----------------------------------------
    print("\nProtocol cost (the §13.6.10.2 table):")
    for short, expected in PROTOCOL_CLAIMS.items():
        path = REPO_ROOT / ARM_PATHS[short]
        if not path.exists():
            continue
        summary = summarise(f"arm {short}", short, path, "multi", mapping)
        if summary is None:
            continue
        for key, value in expected.items():
            got = summary[key]
            ok = got == value
            mark = "ok  " if ok else "FAIL"
            print(f"  {mark}  arm {short} {key}: {got} (claimed {value})")
            if not ok:
                failures.append(f"arm {short} {key}: claimed {value}, artifact has {got}")

    # --- The single-turn arm E nuance -------------------------------------
    print("\nSingle-turn arm E by family (the §13.6.13.3 nuance):")
    records = _records(REPO_ROOT / SINGLE_TURN_E)
    if not records:
        print("  skip  -- no artifact")
    else:
        by_family: dict[str, list[dict]] = defaultdict(list)
        for record in records:
            by_family[str(record.get("seed_id"))].append(record)
        expected = {
            "arrhenius_001": (20, 20),
            "first_order_kinetics_ode_001": (12, 12),
            "kinematics_velocity_001": (20, 20),
        }
        for family, (accepted, n) in expected.items():
            group = by_family.get(family, [])
            got_accepted = sum(1 for r in group if r.get("action_match"))
            got_n = len(group)
            ok = got_accepted == accepted and got_n == n
            mark = "ok  " if ok else "FAIL"
            print(
                f"  {mark}  {family}: {got_accepted}/{got_n} action_match "
                f"(claimed {accepted}/{n})"
            )
            if not ok:
                failures.append(
                    f"single-turn arm E {family}: claimed {accepted}/{n}, "
                    f"artifact has {got_accepted}/{got_n}"
                )

    # --- The calibration-call mechanism table ------------------------------
    # These are counted off the recorded trajectories. The arm E run is
    # still in progress, so its row is only checked once the artifact is
    # a complete 52-item run; a partial run's counters are provisional
    # and asserting them would fail on a moving target.
    print("\nCalibration-call mechanism (the §13.6.13.3 table):")
    for short, expected in CALIBRATION_CLAIMS.items():
        path = REPO_ROOT / ARM_PATHS[short]
        if not path.exists():
            print(f"  skip  arm {short} -- no artifact")
            continue
        records = _records(path)
        complete = len(records) == COMPLETE_ITEMS
        if short == "E" and not complete:
            print(
                f"  skip  arm E -- {len(records)}/{COMPLETE_ITEMS} items, "
                "the run is still in progress"
            )
            continue
        calls = [
            step
            for record in records
            for step in (record.get("steps") or [])
            if step.get("action") == "calibration"
        ]
        got = {
            "calls": len(calls),
            "with_free_params": sum(
                1 for s in calls if (s.get("arguments") or {}).get("free_params")
            ),
            "with_fixed_params": sum(
                1 for s in calls if (s.get("arguments") or {}).get("fixed_params")
            ),
            "passed": sum(1 for s in calls if s.get("status") == "Passed"),
            "warning": sum(1 for s in calls if s.get("status") == "Warning"),
            "failed": sum(1 for s in calls if s.get("status") == "Failed"),
        }
        for key, value in expected.items():
            ok = got[key] == value
            mark = "ok  " if ok else "FAIL"
            print(f"  {mark}  arm {short} {key}: {got[key]} (claimed {value})")
            if not ok:
                failures.append(
                    f"arm {short} calibration {key}: claimed {value}, "
                    f"artifact has {got[key]}"
                )

    # --- The loop-collapse claim (the §13.6.13.3a table) -------------------
    # Both arms repeat one action for the whole step budget on the
    # kinetics family. Arm B alternates between two, arm E repeats a
    # single successful call; the *shape* of the collapse is what the
    # claim is about.
    print("\nKinetics loop-collapse (the §13.6.13.3a claim):")
    for short, family in LOOP_CLAIM_FAMILIES.items():
        path = REPO_ROOT / ARM_PATHS[short]
        if not path.exists():
            print(f"  skip  arm {short} -- no artifact")
            continue
        records = _records(path)
        complete = len(records) == COMPLETE_ITEMS
        if short == "E" and not complete:
            print(
                f"  skip  arm E -- {len(records)}/{COMPLETE_ITEMS} items, "
                "the run is still in progress"
            )
            continue
        group = [r for r in records if r.get("seed_id") == family]
        if not group:
            print(f"  skip  arm {short} -- no {family} items")
            continue
        distinct = set()
        repeated = 0
        for record in group:
            actions = [s.get("action") for s in (record.get("steps") or [])]
            distinct.update(actions)
            # Does the trajectory repeat one action for the whole budget?
            if len(actions) >= 2 and len(set(actions)) == 1:
                repeated += 1
        # Arm B alternates, so it does not repeat a *single* action; the
        # claim is that it uses at most two and fills the whole budget.
        max_distinct = max(
            len({s.get("action") for s in (r.get("steps") or [])}) for r in group
        )
        full_budget = sum(
            1
            for r in group
            if len(r.get("steps") or []) == (r.get("max_steps") or len(r.get("steps") or []))
        )
        ok = max_distinct <= MAX_LOOP_DISTINCT and full_budget == len(group)
        mark = "ok  " if ok else "FAIL"
        print(
            f"  {mark}  arm {short} {family}: {len(group)} items, "
            f"max {max_distinct} distinct action(s), "
            f"{full_budget} at the step budget, "
            f"{repeated} repeating a single action"
        )
        if not ok:
            failures.append(
                f"arm {short} loop-collapse on {family}: max {max_distinct} "
                f"distinct actions, {full_budget}/{len(group)} at the budget"
            )

    print()
    if failures:
        print(f"{len(failures)} claim(s) in §13.6.13 do not match the artifacts:")
        for failure in failures:
            print(f"  {failure}")
        return 1
    print("Every checkable §13.6.13 claim matches the recorded artifacts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
