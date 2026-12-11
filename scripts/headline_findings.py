"""The headline findings, assembled from the artifacts.

This script exists so the summary in ``docs/SECTION1_ADAPTER_NOTES.md`` can be
regenerated from the recorded runs rather than transcribed by hand. It
answers four questions, each of which the programme was designed to
answer:

1. **Does the small trained model beat the large untrained model?** The
   central hypothesis (§13.4). The answer is reported per experiment, not
   per item, because the 52-item split holds only 12 distinct
   experiments.

2. **What did the untrained large model actually do?** Its trajectory
   profile: how many distinct tools it reached, how many calibration calls
   converged, how many of its failures were threshold artefacts rather
   than mistakes.

3. **What did the small untrained model actually do?** Its trajectory
   profile, with the single finding that matters: it gets the science
   right and then cannot decide what to do next.

4. **Does the fast policy add anything?** The arm D vs arm D + System One
   comparison, which is the cleanest test of the ROADMAP's architecture.

Every number is read from a recorded artifact. Nothing is hard-coded.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

ARTIFACTS = REPO_ROOT / "artifacts"


def _load(name: str) -> list[dict[str, Any]]:
    path = ARTIFACTS / name
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]


def _accepted(records: list[dict[str, Any]]) -> int:
    return sum(1 for r in records if r.get("decision") == "accepted")


def _tool_profile(records: list[dict[str, Any]]) -> dict[str, Any]:
    """What the arm's trajectories look like, independent of the verdict."""
    actions: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    calibrations = 0
    calibrations_converged = 0
    items_with_good_fit = 0

    for record in records:
        good_fit = False
        for step in record.get("steps") or []:
            action = str(step.get("action") or "unknown")
            actions[action] += 1
            statuses[f"{action}:{step.get('status')}"] += 1
            if action == "calibration":
                calibrations += 1
                digest = step.get("result_summary") or {}
                if digest.get("converged"):
                    calibrations_converged += 1
                    r2 = digest.get("r2")
                    if isinstance(r2, (int, float)) and r2 >= 0.90:
                        good_fit = True
        items_with_good_fit += int(good_fit)

    return {
        "n_items": len(records),
        "accepted": _accepted(records),
        "distinct_actions": len(actions),
        "action_histogram": dict(actions.most_common()),
        "calibration_calls": calibrations,
        "calibrations_converged": calibrations_converged,
        "items_with_good_fit": items_with_good_fit,
        "mean_steps": (
            sum(int(r.get("steps_taken") or 0) for r in records) / len(records)
            if records
            else 0.0
        ),
        "parse_failures": sum(int(r.get("parse_failures") or 0) for r in records),
        "tool_failures": sum(int(r.get("tool_calls_failed") or 0) for r in records),
    }


def _fix_regression_profile(records: list[dict[str, Any]]) -> dict[str, int]:
    """Did the model find the identifiability fix, and did it keep it?

    The Arrhenius identifiability problem is the sharpest case: a correct
    parameterisation fixes ``R`` at its known value, and a fit that
    converges with ``R`` free is structurally degenerate. A model that
    finds the fix and then drops it has the science and lacks the
    strategy.
    """
    reached = regressed = held = 0
    for record in records:
        calibrations = [
            s for s in (record.get("steps") or []) if s.get("action") == "calibration"
        ]
        good = None
        for index, step in enumerate(calibrations):
            fixed = bool((step.get("arguments") or {}).get("fixed_params"))
            if fixed and step.get("status") in ("Warning", "Passed"):
                good = index
                break
        if good is None:
            continue
        reached += 1
        after = calibrations[good + 1 :]
        if any(
            not (s.get("arguments") or {}).get("fixed_params") for s in after
        ):
            regressed += 1
        else:
            held += 1
    return {
        "reached_a_fitting_calibration_with_R_fixed": reached,
        "then_regressed": regressed,
        "then_held": held,
    }


def _by_family(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per seed family: verdict, tools reached, and calibration outcomes.

    The three families differ sharply in difficulty, and the per-family
    view is the cleanest like-for-like comparison because every arm meets
    the same experiments within a family.
    """
    families: dict[str, dict[str, Any]] = {}
    for record in records:
        family = str(record.get("seed_id") or "unknown")
        entry = families.setdefault(
            family,
            {
                "n": 0,
                "accepted": 0,
                "actions": Counter(),
                "calibration_statuses": Counter(),
            },
        )
        entry["n"] += 1
        entry["accepted"] += int(record.get("decision") == "accepted")
        for step in record.get("steps") or []:
            action = str(step.get("action") or "unknown")
            entry["actions"][action] += 1
            if action == "calibration":
                entry["calibration_statuses"][str(step.get("status"))] += 1
    return families


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    arms = {
        "arm B  1.5B base + harness": "bench_agent_base.jsonl",
        "arm D  large untrained + harness": "bench_subq_agent_test.jsonl",
        "arm E  1.5B + SFT + harness": "bench_agent_sft.jsonl",
        "arm D + System One": "bench_subq_agent_sys1_test.jsonl",
    }

    profiles: dict[str, dict[str, Any]] = {}
    for label, filename in arms.items():
        records = _load(filename)
        if not records:
            print(f"[missing] {label}: artifacts/{filename}")
            continue
        profile = _tool_profile(records)
        profile["fix_regression"] = _fix_regression_profile(records)
        profiles[label] = profile

    print("=" * 100)
    print("TRAJECTORY PROFILES -- what each arm did, independent of the verdict")
    print("=" * 100)
    header = (
        f"{'arm':38s} {'items':>10s} {'accepted':>10s} {'distinct tools':>15s} "
        f"{'calib calls':>12s} {'converged':>10s} {'good fit':>10s}"
    )
    print(header)
    print("-" * len(header))
    for label, profile in profiles.items():
        print(
            f"{label:38s} "
            f"{profile['accepted']:4d}/{profile['n_items']:<5d} "
            f"{profile['distinct_actions']:15d} "
            f"{profile['calibration_calls']:12d} "
            f"{profile['calibrations_converged']:10d} "
            f"{profile['items_with_good_fit']:10d}"
        )

    print()
    print("=" * 100)
    print("THE IDENTIFIABILITY FIX -- did the model find it, and did it keep it?")
    print("=" * 100)
    print(
        f"{'arm':38s} {'reached a fitting calibration with R fixed':>48s} "
        f"{'regressed':>12s} {'held':>8s}"
    )
    print("-" * 100)
    for label, profile in profiles.items():
        fix = profile["fix_regression"]
        print(
            f"{label:38s} {fix['reached_a_fitting_calibration_with_R_fixed']:48d} "
            f"{fix['then_regressed']:12d} {fix['then_held']:8d}"
        )

    print()
    print("=" * 100)
    print("ACTION HISTOGRAMS -- a planner reaches many tools; a repeater does not")
    print("=" * 100)
    for label, profile in profiles.items():
        print(f"{label}:")
        for action, count in profile["action_histogram"].items():
            print(f"    {action:24s} {count:6d}")

    print()
    print("=" * 100)
    print("PER FAMILY -- verdict, tools reached, and calibration outcomes")
    print("=" * 100)
    for label, filename in arms.items():
        records = _load(filename)
        if not records:
            continue
        print(f"{label}:")
        for family, entry in sorted(_by_family(records).items()):
            print(
                f"    {family:34s} {entry['accepted']:3d}/{entry['n']:<3d} "
                f"tools={len(entry['actions'])} "
                f"calib={dict(entry['calibration_statuses']) or '-'}"
            )

    if args.json_out:
        out = Path(args.json_out)
        if not out.is_absolute():
            out = REPO_ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(profiles, indent=2) + "\n")
        print()
        print(f"wrote {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
