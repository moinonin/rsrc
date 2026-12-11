"""Compare the System One run against the other recorded arms.

The question this answers is narrow and specific: does the fast policy plus
the 1.5B SFT model reach the same verified outcome as the model alone, on
the same items?

Runs compared (all on the same 20 Arrhenius items of the test split):

- ``arm_e``        -- 1.5B + SFT, agent loop, **no** System One
                       (``artifacts/bench_agent_sft.jsonl``)
- ``arm_e_centred``-- 1.5B + SFT, agent loop, centred curriculum
                       (``artifacts/bench_agent_sft_arrhenius_centred.jsonl``)
- ``system_one``   -- 1.5B + SFT, agent loop, System One enforcing
                       action selection, **original** curriculum
                       (``artifacts/bench_agent_sys1_arrhenius.jsonl``)

The `system_one` arm is the load-bearing one: it runs against the *original*
corpus, so the policy's own reparameterisation is exercised end to end rather
than the curriculum's.

Reported per experiment, not just as an item fraction: the 20 items are
5 seeds of the same 4 experiments, so an item fraction overstates the
independence of the evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def _load(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _experiment_of(record: dict[str, Any]) -> str:
    """The experiment a record belongs to, if the record names one."""
    for key in ("experiment_id", "seed_id"):
        value = record.get(key)
        if value:
            return str(value)
    provenance = record.get("provenance") or {}
    if isinstance(provenance, dict) and provenance.get("experiment_id"):
        return str(provenance["experiment_id"])
    return str(record.get("item_id") or "unknown")


def summarise(name: str, path: Path) -> dict[str, Any] | None:
    records = _load(path)
    if not records:
        return None

    decisions = Counter(str(r.get("decision")) for r in records)
    by_experiment: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_experiment[_experiment_of(record)].append(record)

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

    return {
        "arm": name,
        "path": str(path.relative_to(REPO_ROOT)) if path.is_absolute() else str(path),
        "n_items": len(records),
        "decisions": dict(decisions),
        "accepted_items": decisions.get("accepted", 0),
        "n_experiments": len(by_experiment),
        "accepted_experiments": accepted_experiments,
        "per_experiment": per_experiment,
        "repairs_applied": sum(int(r.get("repairs_applied") or 0) for r in records),
        "action_overrides": sum(int(r.get("action_overrides") or 0) for r in records),
        "parse_failures": sum(int(r.get("parse_failures") or 0) for r in records),
        "tool_failures": sum(int(r.get("tool_calls_failed") or 0) for r in records),
        "mean_steps": (
            sum(int(r.get("steps_taken") or 0) for r in records) / len(records)
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--system-one",
        default="artifacts/bench_agent_sys1_arrhenius.jsonl",
        help="System One run (the load-bearing arm)",
    )
    parser.add_argument(
        "--arm-e",
        default="artifacts/bench_agent_sft.jsonl",
        help="arm E run (1.5B + SFT, no System One, original corpus)",
    )
    parser.add_argument(
        "--arm-e-centred",
        default="artifacts/bench_agent_sft_arrhenius_centred.jsonl",
        help="arm E run against the centred curriculum",
    )
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    arms = [
        ("arm_e (no system one)", Path(args.arm_e)),
        ("arm_e (centred curriculum)", Path(args.arm_e_centred)),
        ("system_one (enforced)", Path(args.system_one)),
    ]

    summaries = []
    for name, path in arms:
        summary = summarise(name, path)
        if summary is None:
            print(f"[missing] {name}: {path} not found or empty")
            continue
        summaries.append(summary)

    if not summaries:
        print("no runs found")
        return 1

    print("=" * 78)
    print("System One vs the recorded arms -- Arrhenius section of the test split")
    print("=" * 78)
    header = f"{'arm':32s} {'items':>10s} {'experiments':>14s} {'repairs':>9s} {'overrides':>10s}"
    print(header)
    print("-" * len(header))
    for summary in summaries:
        print(
            f"{summary['arm']:32s} "
            f"{summary['accepted_items']:4d}/{summary['n_items']:<5d} "
            f"{summary['accepted_experiments']:6d}/{summary['n_experiments']:<7d} "
            f"{summary['repairs_applied']:9d} "
            f"{summary['action_overrides']:10d}"
        )

    print()
    for summary in summaries:
        print(f"--- {summary['arm']} ---")
        print(f"  decisions    : {summary['decisions']}")
        print(
            f"  parse fails  : {summary['parse_failures']}"
            f" | tool fails: {summary['tool_failures']}"
            f" | mean steps: {summary['mean_steps']:.1f}"
        )
        for experiment, block in summary["per_experiment"].items():
            flag = "ok " if block["fully_accepted"] else "-- "
            print(
                f"  {flag}{experiment:26s} {block['accepted']}/{block['n']}"
                f"  {block['decisions']}"
            )
        print()

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summaries, indent=2) + "\n")
        print(f"wrote {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
