"""A threshold-free secondary metric: the *scientific move* rate.

`verified_success` is the pre-registered metric (§13.4). On the
Arrhenius section it cannot separate the arms, because Rosolver's
identifiability check applies a hard `corr_threshold = 0.98` and the
large untrained model's correct parameterisation lands at
max|corr| = 0.9719-0.9868 — three of four Arrhenius experiments are
called non-identifiable by a margin of 0.0011-0.0068, with converged
fits and r2 above 0.985.

This module computes the metric that *does* separate them, from the same
recorded trajectories: did the trajectory reach the scientifically
correct outcome, judged by the evaluator's own numbers rather than by
the threshold that judged them?

A trajectory reached the scientific outcome when all of the following
hold:

- the fit **converged**;
- the parameters are **jointly identifiable** at the reported
  correlation, i.e. `numerical_rank == n_params` — the structural
  degeneracy is gone;
- the parameters were **recovered** against the ground truth, within the
  evaluator's tolerance;
- the dimensions are **consistent**.

The identifiability block is read from the trajectory's own recorded
evaluation, so the metric never re-runs a fit and never invents a
verdict. It only reports the evaluator's numbers at full resolution
rather than the thresholded tier.

**This is a secondary, post-hoc metric.** It was not pre-registered, so
it cannot be the metric the decision rule is applied to. It exists to
explain why the arms land where they do.

Usage:
    .venv/bin/python scripts/scientific_move_rate.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

SPLIT = REPO_ROOT / "data/curated/sft.test.jsonl"

RUNS = {
    "arm B: 1.5B base + harness": "artifacts/bench_agent_base.jsonl",
    "arm D: large untrained + harness": "artifacts/bench_subq_agent_test.jsonl",
    "arm E: 1.5B + SFT + harness": "artifacts/bench_agent_sft.jsonl",
    "System One, original corpus": "artifacts/bench_agent_sys1_arrhenius.jsonl",
    "System One, centred corpus": "artifacts/bench_agent_sft_arrhenius_centred.jsonl",
}

MAX_PARAMETER_RELATIVE_ERROR = 0.25


def _load(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]


def _item_experiments() -> dict[str, str]:
    import hashlib

    from eval_adapter_section1 import load_split

    items = load_split(SPLIT, ["tool_selection"], 52)
    out: dict[str, str] = {}
    for item in items:
        item_id = str(
            item.get("sample_id")
            or hashlib.sha1(json.dumps(item, sort_keys=True).encode()).hexdigest()[:16]
        )
        experiment_id = str((item.get("provenance") or {}).get("experiment_id") or "")
        if experiment_id:
            out[item_id] = experiment_id
    return out


def _scientific_move(record: dict[str, Any]) -> tuple[bool, list[str]]:
    """Did this trajectory reach the scientifically correct outcome?

    Returns ``(reached, reasons_it_did_not)``. The reasons are the
    missing conditions, so a failure is diagnosable rather than a bare
    false.

    **The threshold is deliberately not counted as a failure.** The
    evaluator's `identifiable` flag applies Rosolver's hard
    `corr_threshold = 0.98`. A fit that is *full rank* with a
    near-collinear pair is scientifically sound -- the parameters are
    separately estimable, just correlated -- and the threshold is what
    rejects it. So a rank-deficient fit fails, and a full-rank fit with
    a high correlation is reported as a **threshold-limited** outcome
    rather than a wrong one. That distinction is the entire point of
    this metric.
    """
    evaluation = record.get("evaluation") or {}
    if not isinstance(evaluation, dict) or not evaluation:
        return False, ["no evaluation recorded"]

    reasons: list[str] = []

    recovery = evaluation.get("equation_recovery") or {}
    uncertainty = evaluation.get("uncertainty") or {}
    calibration = evaluation.get("calibration") or {}
    physical = evaluation.get("physical_validation") or {}

    if not calibration.get("converged"):
        reasons.append("fit did not converge")
    if not recovery.get("recovered"):
        reasons.append("parameters were not recovered")
    else:
        worst = recovery.get("max_relative_error")
        if isinstance(worst, (int, float)) and float(worst) > MAX_PARAMETER_RELATIVE_ERROR:
            reasons.append(
                f"parameter error {float(worst):.4f} exceeds "
                f"{MAX_PARAMETER_RELATIVE_ERROR}"
            )
    if physical.get("dimensionally_consistent") is False:
        reasons.append("dimensions inconsistent")

    identifiability = uncertainty.get("identifiability") or {}
    if not isinstance(identifiability, dict) or not identifiability:
        reasons.append("no identifiability block")
    else:
        rank = identifiability.get("numerical_rank")
        params = identifiability.get("n_params")
        if rank is not None and params is not None and int(rank) < int(params):
            # Structural: no threshold makes this identifiable.
            reasons.append(f"rank deficient ({rank}/{params})")

    return (not reasons), reasons


def _threshold_limited(record: dict[str, Any]) -> bool:
    """Was this trajectory correct, but rejected by the threshold alone?

    True when the fit is full rank, converged, and the parameters were
    recovered, but Rosolver's `identifiable` flag is False -- i.e. the
    only thing standing between the trajectory and an `accepted` verdict
    is the correlation cutoff.
    """
    evaluation = record.get("evaluation") or {}
    if not isinstance(evaluation, dict) or not evaluation:
        return False
    recovery = evaluation.get("equation_recovery") or {}
    calibration = evaluation.get("calibration") or {}
    uncertainty = evaluation.get("uncertainty") or {}
    identifiability = uncertainty.get("identifiability") or {}
    if not isinstance(identifiability, dict) or not identifiability:
        return False
    if identifiability.get("identifiable") is not False:
        return False
    rank = identifiability.get("numerical_rank")
    params = identifiability.get("n_params")
    if rank is None or params is None or int(rank) < int(params):
        return False  # structural, not threshold-limited
    return bool(calibration.get("converged")) and bool(recovery.get("recovered"))


def _run_summary(name: str, path: Path, mapping: dict[str, str]) -> dict[str, Any] | None:
    records = _load(path)
    if not records:
        return None

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_experiment: dict[str, list[dict[str, Any]]] = defaultdict(list)
    reached = 0
    threshold_limited = 0
    reasons: Counter[str] = Counter()
    for record in records:
        ok, why = _scientific_move(record)
        reached += int(ok)
        threshold_limited += int(_threshold_limited(record))
        for reason in why:
            reasons[reason] += 1
        by_family[str(record.get("seed_id") or "unknown")].append(record)
        by_experiment[mapping.get(str(record.get("item_id")), "")].append(record)

    accepted_experiments = 0
    for group in by_experiment.values():
        if group and all(r.get("decision") == "accepted" for r in group):
            accepted_experiments += 1

    return {
        "arm": name,
        "path": str(path.relative_to(REPO_ROOT)) if path.is_absolute() else str(path),
        "n_items": len(records),
        "verified_accepted": sum(1 for r in records if r.get("decision") == "accepted"),
        "scientific_move": reached,
        "scientific_move_rate": reached / len(records),
        "threshold_limited": threshold_limited,
        "accepted_experiments": accepted_experiments,
        "n_experiments": len([e for e in by_experiment if e]),
        "families": sorted(by_family),
        "reasons": dict(reasons),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    mapping = _item_experiments()
    summaries = []
    for name, path in RUNS.items():
        summary = _run_summary(name, REPO_ROOT / path, mapping)
        if summary is None:
            print(f"[missing] {name}: {path}")
            continue
        summaries.append(summary)

    if not summaries:
        print("no runs found")
        return 1

    print("=" * 100)
    print("Secondary (post-hoc) metric: the scientific move rate")
    print("=" * 100)
    header = (
        f"{'arm':34s} {'items':>10s} {'verified accepted':>17s} "
        f"{'scientific move':>16s} {'threshold-limited':>18s} {'experiments':>12s}"
    )
    print(header)
    print("-" * len(header))
    for summary in summaries:
        print(
            f"{summary['arm']:34s} "
            f"{summary['n_items']:10d} "
            f"{summary['verified_accepted']:17d} "
            f"{summary['scientific_move']:8d} ({summary['scientific_move_rate']:.3f})"
            f"{'':5s}"
            f"{summary['threshold_limited']:18d} "
            f"{summary['accepted_experiments']:5d}/{summary['n_experiments']:<6d}"
        )

    print()
    print(
        "'threshold-limited' counts trajectories that converged, recovered their"
    )
    print(
        "parameters, and were full rank -- and were rejected only by Rosolver's"
    )
    print(
        "correlation cutoff. They are scientifically correct and not `accepted`."
    )

    print()
    print("Why trajectories did not reach the scientific outcome")
    for summary in summaries:
        if not summary["reasons"]:
            continue
        print(f"  {summary['arm']}:")
        for reason, count in sorted(summary["reasons"].items(), key=lambda kv: -kv[1]):
            print(f"      {count:4d}  {reason}")

    print()
    print(
        "This metric is SECONDARY and POST-HOC. It was not pre-registered, so the"
    )
    print(
        "decision rule in §13.4 is still applied to `verified_success`. This metric"
    )
    print(
        "exists to explain the gap between the two columns, not to replace it."
    )

    if args.json_out:
        out = Path(args.json_out)
        if not out.is_absolute():
            out = REPO_ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summaries, indent=2) + "\n")
        print()
        print(f"wrote {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
