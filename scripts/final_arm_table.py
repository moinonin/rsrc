"""The final arm table: every arm, every metric, in one place.

This is the script that produces the results table in
``docs/SECTION1_ADAPTER_NOTES.md``. It reads only the recorded
artifacts, so it can be re-run at any time to check the table against
the files rather than against a memory of them.

What it reports, per arm:

- the **pre-registered** metric: ``verified_success`` (an item was
  accepted by the deterministic evaluator), with a seed-clustered 95%
  bootstrap CI;
- the per-experiment count, because the test split holds 52 items but
  only 12 distinct experiments, and an item fraction overstates the
  independence of the evidence;
- the per-seed-family breakdown, which is the cleanest like-for-like
  view because the three families differ sharply in difficulty;
- the **secondary, post-hoc** metric: the scientific-move rate and the
  threshold-limited count (§13.6.8.4);
- the protocol cost: parse failures, tool failures, schema
  normalisations, and mean steps.

Usage:
    .venv/bin/python scripts/final_arm_table.py
    .venv/bin/python scripts/final_arm_table.py --json-out artifacts/final_arm_table.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

SPLIT = REPO_ROOT / "data/curated/sft.test.jsonl"

# An arm's recorded run can be measured on a *different* harness from the
# others, which makes the comparison not like-for-like. The caveat travels
# with the arm so it cannot be lost when a table is copied.
#
# The caveat is *conditional on the artifact*: once arm E has been re-run
# on the repaired harness its row no longer carries it, so the table cannot
# claim a like-for-like comparison it does not have -- and cannot keep a
# stale warning on an arm that now is like-for-like. The check is on the
# run's own recorded prompt, not on a date.
CAVEATS: dict[str, str] = {
    "E": (
        "measured with the tool schema absent from the prompt, which "
        "favoured it: the SFT adapter had memorised the protocol the prompt "
        "omitted (being re-run on the repaired harness)"
    ),
    "Sys1": (
        "the Arrhenius family only (20 items, 4 experiments) -- the policy "
        "was exercised on the family it repairs, not on the whole split"
    ),
}

ARMS: list[tuple[str, str, str, str]] = [
    # (label, short name, artifact, kind)
    ("arm A  1.5B base, single turn", "A", "artifacts/bench_local_base_test.jsonl", "single"),
    ("arm B  1.5B base + harness", "B", "artifacts/bench_agent_base.jsonl", "multi"),
    ("arm C  large untrained, single turn", "C", "artifacts/bench_subq_test_v2.jsonl", "single"),
    ("arm D  large untrained + harness", "D", "artifacts/bench_subq_agent_test.jsonl", "multi"),
    ("arm E  1.5B + SFT + harness", "E", "artifacts/bench_agent_sft.jsonl", "multi"),
    ("System One, original corpus", "Sys1", "artifacts/bench_agent_sys1_arrhenius.jsonl", "multi"),
    ("arm D + System One", "D1", "artifacts/bench_subq_agent_sys1_test.jsonl", "multi"),
]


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


def _clustered_ci(
    values: list[float], clusters: list[str], n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """A bootstrap CI that resamples seed clusters, not items."""
    if not values:
        return (float("nan"), float("nan"))
    by_cluster: dict[str, list[float]] = defaultdict(list)
    for value, cluster in zip(values, clusters, strict=False):
        by_cluster[cluster].append(value)
    keys = list(by_cluster)
    if len(keys) == 1:
        mean = sum(values) / len(values)
        return (mean, mean)
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        picked = [rng.choice(keys) for _ in keys]
        sample = [v for key in picked for v in by_cluster[key]]
        means.append(sum(sample) / len(sample))
    means.sort()
    return (means[int(0.025 * n_boot)], means[min(n_boot - 1, int(0.975 * n_boot))])


def _scientific_move(record: dict[str, Any]) -> bool:
    from scientific_move_rate import _scientific_move as reached

    return reached(record)[0]


def _threshold_limited(record: dict[str, Any]) -> bool:
    from scientific_move_rate import _threshold_limited as limited

    return limited(record)


def _rescore_action_match(record: dict[str, Any]) -> int:
    from eval_adapter_section1 import score

    generated = str(record.get("generated") or "")
    target = str(record.get("target") or "")
    if not generated or not target:
        return 0
    return int(bool(score(generated, target).get("action_match")))


def _has_repaired_prompt(records: list[dict[str, Any]]) -> bool:
    """Does this run's recorded prompt carry the repaired harness's blocks?

    The repaired harness adds two blocks to the agent prompt: the tool
    schemas derived from Rosolver's own ``TOOL_SPECIFICATIONS``, and the
    reply-format instruction. A run on the original harness could not
    produce a schema-normalised call at all -- the normalisation layer did
    not exist -- so **a run that normalised anything is a run on the
    repaired harness**.

    The check is on the run's own recorded counters rather than on a date,
    so the caveat cannot go stale in either direction: a re-run clears it,
    and an old artifact keeps it.
    """
    return any(int(r.get("schema_normalised") or 0) for r in records)


def summarise(
    label: str, short: str, path: Path, kind: str, mapping: dict[str, str]
) -> dict[str, Any] | None:
    records = _load(path)
    if not records:
        return None

    by_family: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "accepted": 0})
    by_experiment: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        family = str(record.get("seed_id") or "unknown")
        by_family[family]["n"] += 1
        by_family[family]["accepted"] += int(record.get("decision") == "accepted")
        by_experiment[mapping.get(str(record.get("item_id")), "")].append(record)

    # A run on the *original* harness is not like-for-like with the others.
    # The harness distinguishes itself in the run's own recorded counters:
    # a run on the original harness could not produce a schema-normalised
    # call at all -- the normalisation layer did not exist -- so **a run
    # that normalised anything is a run on the repaired harness**.
    # Checking the run's own counters rather than a date means the caveat
    # cannot go stale in either direction: a re-run clears it, and an old
    # artifact keeps it.
    caveat = CAVEATS.get(short, "")
    if caveat and _has_repaired_prompt(records):
        # Only the caveats that are about the *harness* clear on a repaired
        # run. A caveat about the split (the System One run covers the
        # Arrhenius family only) is a property of the data, not of the
        # harness, and it stays.
        if "harness" in caveat or "schema" in caveat:
            caveat = ""

    accepted_experiments = 0
    for group in by_experiment.values():
        if group and all(r.get("decision") == "accepted" for r in group):
            accepted_experiments += 1

    values = [1.0 if r.get("decision") == "accepted" else 0.0 for r in records]
    clusters = [str(r.get("seed_id") or "unknown") for r in records]
    low, high = _clustered_ci(values, clusters)

    if kind == "multi":
        scientific = sum(1 for r in records if _scientific_move(r))
        limited = sum(1 for r in records if _threshold_limited(r))
        parse_failures = sum(int(r.get("parse_failures") or 0) for r in records)
        tool_failures = sum(int(r.get("tool_calls_failed") or 0) for r in records)
        normalised = sum(int(r.get("schema_normalised") or 0) for r in records)
        mean_steps = sum(int(r.get("steps_taken") or 0) for r in records) / len(records)
        # How many *distinct* actions the arm used. This is the clearest
        # single number separating a planner from a repeater: an arm that
        # only ever calls `calibration` is not executing a workflow.
        action_use: Counter[str] = Counter()
        for record in records:
            for step in record.get("steps") or []:
                action_use[str(step.get("action") or "unknown")] += 1
        distinct_actions = len(action_use)
        action_histogram = dict(action_use.most_common())
    else:
        scientific = limited = 0
        parse_failures = tool_failures = normalised = 0
        mean_steps = 0.0
        distinct_actions = 0
        action_histogram = {}

    action_matches = 0
    if kind == "single":
        for record in records:
            if record.get("action_match") is True:
                action_matches += 1
            elif record.get("generated"):
                action_matches += _rescore_action_match(record)

    accepted_items = sum(1 for r in records if r.get("decision") == "accepted")
    return {
        "arm": label,
        "short": short,
        "kind": kind,
        "caveat": caveat,
        "path": str(path.relative_to(REPO_ROOT)),
        "n_items": len(records),
        "accepted_items": accepted_items,
        "verified_success": accepted_items / len(records),
        "verified_success_ci95": [low, high],
        "n_experiments": len([e for e in by_experiment if e]),
        "accepted_experiments": accepted_experiments,
        "per_family": dict(by_family),
        "action_matches": action_matches,
        "scientific_move": scientific,
        "threshold_limited": limited,
        "parse_failures": parse_failures,
        "tool_failures": tool_failures,
        "schema_normalised": normalised,
        "mean_steps": mean_steps,
        "distinct_actions": distinct_actions,
        "action_histogram": action_histogram,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    mapping = _item_experiments()
    summaries = []
    for label, short, path, kind in ARMS:
        summary = summarise(label, short, REPO_ROOT / path, kind, mapping)
        if summary is None:
            print(f"[missing] {label}: {path}")
            continue
        summaries.append(summary)

    if not summaries:
        print("no runs found")
        return 1

    multi = [s for s in summaries if s["kind"] == "multi"]
    single = [s for s in summaries if s["kind"] == "single"]

    print("=" * 108)
    print("MULTI-STEP ARMS -- verified end-to-end success (the pre-registered metric)")
    print("=" * 108)
    header = (
        f"{'arm':38s} {'items':>10s} {'experiments':>12s} {'success':>9s} "
        f"{'95% CI (clustered)':>22s} {'scientific':>12s} {'thresh-limited':>15s}"
    )
    print(header)
    print("-" * len(header))
    for summary in multi:
        low, high = summary["verified_success_ci95"]
        print(
            f"{summary['arm']:38s} "
            f"{summary['accepted_items']:4d}/{summary['n_items']:<5d} "
            f"{summary['accepted_experiments']:5d}/{summary['n_experiments']:<6d} "
            f"{summary['verified_success']:9.3f} "
            f"{f'[{low:.3f}, {high:.3f}]':>22s} "
            f"{summary['scientific_move']:5d} ({summary['scientific_move'] / summary['n_items']:.3f})"
            f"{'':5s}"
            f"{summary['threshold_limited']:15d}"
        )

    if multi:
        print()
        print("Per seed family (accepted / n items) -- the like-for-like view")
        families = sorted({f for s in multi for f in s["per_family"]})
        header2 = f"{'family':34s}" + "".join(
            f"{s['short']:>10s}" for s in multi
        )
        print(header2)
        print("-" * len(header2))
        for family in families:
            row = f"{family:34s}"
            for summary in multi:
                entry = summary["per_family"].get(family)
                cell = (
                    "{} / {}".format(entry["accepted"], entry["n"]) if entry else "-"
                )
                row += f"{cell:>10s}"
            print(row)
        print()
        print("Protocol cost")
        header3 = (
            f"{'arm':38s} {'parse fails':>12s} {'tool fails':>11s} "
            f"{'schema fixes':>13s} {'mean steps':>11s} {'distinct actions':>17s}"
        )
        print(header3)
        print("-" * len(header3))
        for summary in multi:
            print(
                f"{summary['arm']:38s} {summary['parse_failures']:12d} "
                f"{summary['tool_failures']:11d} {summary['schema_normalised']:13d} "
                f"{summary['mean_steps']:11.2f} {summary['distinct_actions']:17d}"
            )

    if single:
        print()
        print("=" * 108)
        print("SINGLE-TURN ARMS -- action match (not a verified-success measurement)")
        print("=" * 108)
        for summary in single:
            print(
                f"{summary['arm']:38s} action_match "
                f"{summary['action_matches']:3d}/{summary['n_items']:<4d} "
                f"({summary['action_matches'] / summary['n_items']:.3f})"
            )

    print()
    print(
        "'scientific' and 'thresh-limited' are SECONDARY and POST-HOC metrics"
    )
    print(
        "(§13.6.8.4). The decision rule in §13.4 is applied to `verified_success`."
    )

    caveats = [s for s in summaries if s.get("caveat")]
    if caveats:
        print()
        print("CAVEATS -- an arm measured on a different harness is not like-for-like")
        for summary in caveats:
            print(f"  arm {summary['short']}: {summary['caveat']}")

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
