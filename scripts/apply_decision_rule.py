"""Apply the pre-registered decision rule to the recorded arms.

The rule (§13.4) is: *the hypothesis is supported only if arm B beats
arm C by at least 15 points on verified end-to-end success, with
non-overlapping 95% CIs.*

This script applies the rule as written, reports exactly which
precondition fails and why, and then applies the rule's *substance* to
the arms that actually carry the metric — without ever silently
substituting a different comparison for the pre-registered one.

Two metrics are kept strictly apart:

- **pre-registered**: ``verified_success`` — the evaluator's verdict.
  The decision rule is applied to this and only this.
- **post-hoc**: ``scientific_move`` and ``threshold_limited`` — reported
  alongside, clearly labelled, never used to decide.

Usage:
    .venv/bin/python scripts/apply_decision_rule.py
    .venv/bin/python scripts/apply_decision_rule.py --json-out artifacts/decision_rule.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from final_arm_table import _item_experiments, summarise  # noqa: E402

# The pre-registered rule.
MINIMUM_MARGIN_POINTS = 15.0

ARMS = [
    ("arm A  1.5B base, single turn", "A", "artifacts/bench_local_base_test.jsonl", "single"),
    ("arm B  1.5B base + harness", "B", "artifacts/bench_agent_base.jsonl", "multi"),
    ("arm C  large untrained, single turn", "C", "artifacts/bench_subq_test_v2.jsonl", "single"),
    ("arm D  large untrained + harness", "D", "artifacts/bench_subq_agent_test.jsonl", "multi"),
    ("arm E  1.5B + SFT + harness", "E", "artifacts/bench_agent_sft.jsonl", "multi"),
    ("arm D + System One", "D1", "artifacts/bench_subq_agent_sys1_test.jsonl", "multi"),
]


def _has_verified_metric(summary: dict[str, Any]) -> bool:
    """Does this arm carry a verified end-to-end outcome at all?

    A single-turn arm never executed a tool, so it has no trajectory and
    no verified outcome. Comparing it to a multi-step arm on "verified
    end-to-end success" compares a prompt-only measurement against an
    execution measurement, and the number it produces is not the metric
    the rule names.
    """
    return summary["kind"] == "multi"


def _compare(
    challenger: dict[str, Any], baseline: dict[str, Any]
) -> dict[str, Any]:
    """Compare two arms on the pre-registered metric."""
    challenger_low, challenger_high = challenger["verified_success_ci95"]
    baseline_low, baseline_high = baseline["verified_success_ci95"]
    overlap = not (
        challenger_high < baseline_low or baseline_high < challenger_low
    )
    margin_points = (
        challenger["verified_success"] - baseline["verified_success"]
    ) * 100.0
    return {
        "challenger": challenger["short"],
        "baseline": baseline["short"],
        "challenger_success": challenger["verified_success"],
        "baseline_success": baseline["verified_success"],
        "challenger_ci95": [challenger_low, challenger_high],
        "baseline_ci95": [baseline_low, baseline_high],
        "margin_points": margin_points,
        "margin_at_least_15_points": margin_points >= MINIMUM_MARGIN_POINTS,
        "confidence_intervals_overlap": overlap,
        "rule_satisfied": (
            margin_points >= MINIMUM_MARGIN_POINTS and not overlap
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    mapping = _item_experiments()
    summaries: dict[str, dict[str, Any]] = {}
    for label, short, path, kind in ARMS:
        summary = summarise(label, short, REPO_ROOT / path, kind, mapping)
        if summary is None:
            print(f"[missing] {label}: {path}")
            continue
        summaries[short] = summary

    print("=" * 100)
    print("THE PRE-REGISTERED RULE (§13.4)")
    print("=" * 100)
    print(
        "  The hypothesis is supported only if arm B beats arm C by at least"
    )
    print(
        f"  {MINIMUM_MARGIN_POINTS:.0f} points on verified end-to-end success with"
    )
    print("  non-overlapping 95% CIs.")
    print()

    result: dict[str, Any] = {
        "minimum_margin_points": MINIMUM_MARGIN_POINTS,
        "as_written": None,
        "substance": [],
    }

    # --- The rule exactly as written -------------------------------------
    if "B" in summaries and "C" in summaries:
        challenger, baseline = summaries["B"], summaries["C"]
        if not _has_verified_metric(baseline):
            print("  ARM B vs ARM C -- the rule AS WRITTEN")
            print()
            print(
                f"    arm C ({baseline['arm']}) is a single-turn, prompt-only"
            )
            print(
                "    measurement: it never executed a tool, so it has no"
            )
            print(
                "    trajectory and therefore no verified end-to-end outcome."
            )
            print(
                "    The metric the rule names does not exist for arm C."
            )
            print()
            print(
                "    Verdict: THE RULE CANNOT BE APPLIED AS WRITTEN. This is"
            )
            print(
                "    reported as a failure of the rule's construction, not as"
            )
            print("    a result. The arm that carries the metric is arm D.")
            print()
            result["as_written"] = {
                "applicable": False,
                "reason": (
                    "arm C is single-turn and has no verified end-to-end "
                    "outcome; the rule compares measurements of different kinds"
                ),
            }
        else:
            comparison = _compare(challenger, baseline)
            print("  ARM B vs ARM C -- the rule AS WRITTEN")
            print()
            print(f"    arm B: {comparison['challenger_success']:.3f} "
                  f"{comparison['challenger_ci95']}")
            print(f"    arm C: {comparison['baseline_success']:.3f} "
                  f"{comparison['baseline_ci95']}")
            print(f"    margin: {comparison['margin_points']:+.1f} points")
            print(f"    CIs overlap: {comparison['confidence_intervals_overlap']}")
            print()
            verdict = "SUPPORTED" if comparison["rule_satisfied"] else "NOT SUPPORTED"
            print(f"    Verdict: {verdict}")
            print()
            result["as_written"] = {"applicable": True, **comparison}

    # --- The rule's substance, on the arms that carry the metric --------
    print("=" * 100)
    print("THE RULE'S SUBSTANCE, applied to the arms that carry the metric")
    print("=" * 100)
    print(
        "  Every comparison below uses `verified_success` -- the pre-registered"
    )
    print("  metric -- and the same 15-point margin and non-overlap test.")
    print()

    comparisons = [
        ("B", "D", "the hypothesis arm vs the large untrained model + harness"),
        ("E", "D", "the trained small model vs the large untrained model"),
        ("D1", "D", "the same large model, with and without the fast policy"),
        ("E", "B", "does training help this small model at all?"),
    ]
    for challenger_short, baseline_short, note in comparisons:
        if challenger_short not in summaries or baseline_short not in summaries:
            continue
        comparison = _compare(
            summaries[challenger_short], summaries[baseline_short]
        )
        comparison["note"] = note
        result["substance"].append(comparison)
        print(f"  arm {challenger_short} vs arm {baseline_short}  ({note})")
        print(
            f"    {comparison['challenger_success']:.3f} "
            f"{[round(x, 3) for x in comparison['challenger_ci95']]}"
            f"  vs  {comparison['baseline_success']:.3f} "
            f"{[round(x, 3) for x in comparison['baseline_ci95']]}"
        )
        print(f"    margin {comparison['margin_points']:+.1f} points | "
              f"CIs overlap: {comparison['confidence_intervals_overlap']}")
        print(
            f"    -> {'rule SATISFIED' if comparison['rule_satisfied'] else 'rule NOT satisfied'}"
        )
        print()

    print("=" * 100)
    print("SECONDARY, POST-HOC METRICS (reported alongside, never used to decide)")
    print("=" * 100)
    for short, summary in summaries.items():
        if summary["kind"] != "multi":
            continue
        print(
            f"  arm {short:3s} scientific move: "
            f"{summary['scientific_move']:3d}/{summary['n_items']:<3d} "
            f"({summary['scientific_move'] / summary['n_items']:.3f}) | "
            f"threshold-limited: {summary['threshold_limited']:3d}"
        )

    if args.json_out:
        out = Path(args.json_out)
        if not out.is_absolute():
            out = REPO_ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n")
        print()
        print(f"wrote {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
