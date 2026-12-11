"""Compare the four multi-step arms per experiment, not per item.

This answers the question the research plan was written to answer
(`docs/SECTION1_ADAPTER_NOTES.md` §13.4): does a small trained model plus
the harness beat a large untrained model plus the same harness, on
verified end-to-end success?

The arms:

- ``arm_b``  -- 1.5B base, agent loop, **no** SFT
                 (``artifacts/bench_agent_base.jsonl``)
- ``arm_c``  -- large untrained model, single turn, no tool execution
                 (``artifacts/bench_subq_test_v2.jsonl``)
- ``arm_d``  -- large untrained model, agent loop (**the load-bearing arm**)
                 (``artifacts/bench_subq_agent_test.jsonl``)
- ``arm_e``  -- 1.5B + SFT, agent loop
                 (``artifacts/bench_agent_sft.jsonl``)

**Why per experiment and not per item.** The test split holds 52 items but
only **12 distinct experiments**: each experiment is instantiated with
several seeds. An item fraction therefore counts the same experiment more
than once and overstates the independence of the evidence. The pre-
registered decision rule (§13.4) compares verified end-to-end success with
non-overlapping 95% CIs, and those CIs are clustered by seed family --
so the number of independent units is 3, not 52.

The experiment identity comes from the curated item's
``provenance.experiment_id``; the seed family comes from ``seed_id``.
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


def _load(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]


def _item_experiments() -> dict[str, str]:
    """``item_id`` -> ``experiment_id`` from the curated split."""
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


def _experiment_of(record: dict[str, Any], mapping: dict[str, str]) -> str:
    """The experiment a record belongs to.

    The curated item's ``provenance.experiment_id`` is the experiment. The
    seed family (``seed_id``) is a coarser grouping -- three families for
    twelve experiments -- and is used for the clustered bootstrap.
    """
    return mapping.get(str(record.get("item_id")), str(record.get("item_id")))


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
    low = means[int(0.025 * n_boot)]
    high = means[min(n_boot - 1, int(0.975 * n_boot))]
    return (low, high)


def _rescore_action_match(record: dict[str, Any]) -> int:
    """Does the stored generation match the gold action, under the current scorer?

    The recorded arm C number (26/52) was obtained by rescoring the
    stored generations offline after the scorer fixes of §13.6.4. The
    stored `action_match` flag predates those fixes, so the comparison
    uses the benchmark's own `score` function -- the same thing
    `--rescore` does.
    """
    from eval_adapter_section1 import score

    generated = str(record.get("generated") or "")
    target = str(record.get("target") or "")
    if not generated or not target:
        return 0
    return int(bool(score(generated, target).get("action_match")))


def summarise(
    name: str, path: Path, mapping: dict[str, str], *, end_to_end: bool = True
) -> dict[str, Any] | None:
    """Summarise one arm.

    ``end_to_end`` distinguishes the arms that actually executed tools
    from arm C, which is a single-turn prompt-only measurement: it has
    no trajectory and therefore no verified end-to-end outcome. Arm C is
    reported with its action-match rate instead, and is not comparable
    on the decision rule's metric.
    """
    records = _load(path)
    if not records:
        return None

    decisions = Counter(str(r.get("decision")) for r in records)
    by_experiment: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_experiment[_experiment_of(record, mapping)].append(record)

    accepted_experiments = 0
    per_experiment: dict[str, dict[str, Any]] = {}
    for experiment, group in sorted(by_experiment.items()):
        group_decisions = Counter(str(r.get("decision")) for r in group)
        accepted = group_decisions.get("accepted", 0)
        fully_accepted = accepted == len(group)
        accepted_experiments += int(fully_accepted)
        per_experiment[experiment] = {
            "n": len(group),
            "accepted": accepted,
            "fully_accepted": fully_accepted,
            "decisions": dict(group_decisions),
        }

    values = [1.0 if r.get("decision") == "accepted" else 0.0 for r in records]
    clusters = [str(r.get("seed_id") or "unknown") for r in records]
    low, high = _clustered_ci(values, clusters)

    # Per seed family. The three families are the cleanest like-for-like
    # comparison, because each arm meets the same experiments within a
    # family and the families have very different difficulty.
    by_family: dict[str, dict[str, Any]] = {}
    for record in records:
        family = str(record.get("seed_id") or "unknown")
        entry = by_family.setdefault(family, {"n": 0, "accepted": 0})
        entry["n"] += 1
        entry["accepted"] += int(record.get("decision") == "accepted")

    # The single-turn arm records an action match, not a trajectory
    # outcome. It is reported separately so it is never read as a
    # verified-success number.
    #
    # The stored `action_match` flag predates the scorer fixes of
    # §13.6.4, so the match is recomputed from the stored generation
    # with the current scorer -- the same thing `--rescore` does.
    action_matches = 0
    for record in records:
        if record.get("action_match") is True:
            action_matches += 1
        elif record.get("generated"):
            action_matches += _rescore_action_match(record)

    return {
        "arm": name,
        "end_to_end": end_to_end,
        "path": str(path.relative_to(REPO_ROOT)) if path.is_absolute() else str(path),
        "n_items": len(records),
        "decisions": dict(decisions),
        "accepted_items": decisions.get("accepted", 0),
        "n_experiments": len(by_experiment),
        "accepted_experiments": accepted_experiments,
        "verified_success": sum(values) / len(values),
        "verified_success_ci95": [low, high],
        "action_matches": action_matches,
        "per_experiment": per_experiment,
        "per_family": by_family,
        "parse_failures": sum(int(r.get("parse_failures") or 0) for r in records),
        "tool_failures": sum(int(r.get("tool_calls_failed") or 0) for r in records),
        "schema_normalised": sum(int(r.get("schema_normalised") or 0) for r in records),
        "repairs_applied": sum(int(r.get("repairs_applied") or 0) for r in records),
        "action_overrides": sum(int(r.get("action_overrides") or 0) for r in records),
        "mean_steps": sum(int(r.get("steps_taken") or 0) for r in records) / len(records),
        "mean_gen_tokens": sum(int(r.get("gen_tokens") or 0) for r in records) / len(records),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-b", default="artifacts/bench_agent_base.jsonl")
    parser.add_argument("--arm-c", default="artifacts/bench_subq_test_v2.jsonl")
    parser.add_argument("--arm-d", default="artifacts/bench_subq_agent_test.jsonl")
    parser.add_argument("--arm-e", default="artifacts/bench_agent_sft.jsonl")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    mapping = _item_experiments()
    arms = [
        ("arm B: 1.5B base + harness", Path(args.arm_b), True),
        ("arm C: large untrained, single turn", Path(args.arm_c), False),
        ("arm D: large untrained + harness", Path(args.arm_d), True),
        ("arm E: 1.5B + SFT + harness", Path(args.arm_e), True),
    ]

    summaries = []
    for name, path, end_to_end in arms:
        summary = summarise(name, path, mapping, end_to_end=end_to_end)
        if summary is None:
            print(f"[missing] {name}: {path} not found or empty")
            continue
        summaries.append(summary)

    if not summaries:
        print("no runs found")
        return 1

    print("=" * 96)
    print("Multi-step arms -- verified end-to-end success, per experiment")
    print("=" * 96)
    header = (
        f"{'arm':34s} {'items':>10s} {'experiments':>13s} "
        f"{'success':>8s} {'95% CI (clustered)':>24s}"
    )
    print(header)
    print("-" * len(header))
    for summary in summaries:
        low, high = summary["verified_success_ci95"]
        print(
            f"{summary['arm']:34s} "
            f"{summary['accepted_items']:4d}/{summary['n_items']:<5d} "
            f"{summary['accepted_experiments']:5d}/{summary['n_experiments']:<6d} "
            f"{summary['verified_success']:8.3f} "
            f"{f'[{low:.3f}, {high:.3f}]':>24s}"
        )
    print()
    print(
        "Arm C is a single-turn prompt-only measurement: it never executed a "
        "tool, so its"
    )
    print(
        "0/52 is not a verified-success result and is not comparable on the "
        "decision rule."
    )
    print(
        f"Its action-match rate is {summaries[1]['action_matches']}/"
        f"{summaries[1]['n_items']}."
        if len(summaries) > 1 and not summaries[1]["end_to_end"]
        else ""
    )

    print()
    print("Protocol cost")
    header2 = (
        f"{'arm':34s} {'parse fails':>12s} {'tool fails':>11s} "
        f"{'schema fixes':>13s} {'mean steps':>11s}"
    )
    print(header2)
    print("-" * len(header2))
    for summary in summaries:
        print(
            f"{summary['arm']:34s} "
            f"{summary['parse_failures']:12d} "
            f"{summary['tool_failures']:11d} "
            f"{summary['schema_normalised']:13d} "
            f"{summary['mean_steps']:11.2f}"
        )

    # Per-experiment detail, so a single failing experiment is visible.
    experiments = sorted(
        {e for s in summaries for e in s["per_experiment"]},
    )
    if experiments:
        print()
        print("Per experiment (accepted / n seeds)")
        header3 = f"{'experiment':28s}" + "".join(
            f"{s['arm'].split(':')[0]:>12s}" for s in summaries
        )
        print(header3)
        print("-" * len(header3))
        for experiment in experiments:
            row = f"{experiment:28s}"
            for summary in summaries:
                entry = summary["per_experiment"].get(experiment)
                if entry:
                    cell = "{} / {}".format(entry["accepted"], entry["n"])
                else:
                    cell = "-"
                row += f"{cell:>12s}"
            print(row)

    # Per-family detail: the cleanest like-for-like comparison, because
    # each arm meets the same experiments within a family and the three
    # families differ sharply in difficulty.
    families = sorted({f for s in summaries for f in s["per_family"]})
    if families:
        print()
        print("Per seed family (accepted / n items) -- the like-for-like view")
        header4 = f"{'family':32s}" + "".join(
            f"{s['arm'].split(':')[0]:>12s}" for s in summaries
        )
        print(header4)
        print("-" * len(header4))
        for family in families:
            row = f"{family:32s}"
            for summary in summaries:
                entry = summary["per_family"].get(family)
                if entry:
                    cell = "{} / {}".format(entry["accepted"], entry["n"])
                else:
                    cell = "-"
                row += f"{cell:>12s}"
            print(row)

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
