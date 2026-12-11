"""Emit the §13.6.13 comparison tables as Markdown, straight from the artifacts.

The results section cites numbers. This script produces those numbers from
the recorded runs so that the section can be checked against the data
rather than against a memory of it.

Every table is derived; nothing is hard-coded. The output is Markdown, so
it can be pasted into `docs/SECTION1_ADAPTER_NOTES.md` and diffed.

Usage:
    .venv/bin/python scripts/section1_tables.py
    .venv/bin/python scripts/section1_tables.py --json-out artifacts/section1_tables.json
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

from final_arm_table import _item_experiments, summarise  # noqa: E402

ARMS = [
    ("arm B  1.5B base + harness", "B", "artifacts/bench_agent_base.jsonl", "multi"),
    ("arm D  large untrained + harness", "D", "artifacts/bench_subq_agent_test.jsonl", "multi"),
    ("arm E  1.5B + SFT + harness", "E", "artifacts/bench_agent_sft.jsonl", "multi"),
    ("arm D + System One", "D1", "artifacts/bench_subq_agent_sys1_test.jsonl", "multi"),
]


def _load(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]


def _arrhenius_fix_profile(path: Path) -> dict[str, Any]:
    """Did the model find the `R` fix, and did it hold it?

    The three numbers that separate the arms on the Arrhenius family:

    - ``reached_fix`` -- a calibration call that fitted `A` and `Ea` with
      `R` held fixed, and that converged (reported a fit).
    - ``regressed`` -- a later calibration call on the same item with
      `R` no longer fixed.
    - ``held`` -- reached the fix and never dropped it afterwards.

    These are read off the recorded trajectories, so they are the model's
    behaviour and not a summary of a summary.
    """
    records = _load(path)
    reached = regressed = held = 0
    with_fix_items = 0
    for record in records:
        fixed = False
        item_reached = False
        item_regressed = False
        for step in record.get("steps") or []:
            if step.get("action") != "calibration":
                continue
            arguments = step.get("arguments") or {}
            fixed_params = arguments.get("fixed_params") or {}
            has_r = "R" in fixed_params
            free = arguments.get("free_params") or []
            converged = step.get("status") in {"Warning", "Passed"}
            if has_r and "Ea" in free and converged:
                fixed = True
                item_reached = True
            elif fixed and not has_r:
                item_regressed = True
        if item_reached:
            reached += 1
            with_fix_items += 1
            if item_regressed:
                regressed += 1
            else:
                held += 1
    return {
        "n_items": len(records),
        "reached_fix": reached,
        "regressed": regressed,
        "held": held,
        "with_fix_items": with_fix_items,
    }


def _distinct_actions(path: Path) -> int:
    records = _load(path)
    actions = {
        str(step.get("action"))
        for record in records
        for step in record.get("steps") or []
    }
    actions.discard("None")
    return len(actions)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    mapping = _item_experiments()
    summaries: dict[str, dict[str, Any]] = {}
    for label, short, path, _kind in ARMS:
        summary = summarise(label, short, REPO_ROOT / path, _kind, mapping)
        if summary is None:
            print(f"[missing] {label}: {path}")
            continue
        summaries[short] = summary

    out: dict[str, Any] = {"arms": summaries}

    # --- Table 1: the pre-registered metric -----------------------------
    print("### The arms on the pre-registered metric\n")
    print("| Arm | Items | Experiments | `verified_success` | 95% CI |")
    print("| --- | --- | --- | --- | --- |")
    for label, short, _path, _kind in ARMS:
        summary = summaries.get(short)
        if summary is None:
            continue
        low, high = summary["verified_success_ci95"]
        print(
            f"| {label} | {summary['accepted_items']}/{summary['n_items']} "
            f"| {summary['accepted_experiments']}/{summary['n_experiments']} "
            f"| {summary['verified_success']:.3f} | [{low:.3f}, {high:.3f}] |"
        )
    print()

    # --- Table 2: the per-family breakdown ------------------------------
    print("### Per seed family\n")
    families = sorted(
        {
            family
            for summary in summaries.values()
            for family in (summary.get("per_family") or {})
        }
    )
    header = "| Family | " + " | ".join(
        label.split()[1] for label, short, _, _ in ARMS if short in summaries
    ) + " |"
    print(header)
    print("| --- | " + " | ".join("---" for _ in ARMS if _[1] in summaries) + " |")
    for family in families:
        cells = []
        for _label, short, _path, _kind in ARMS:
            summary = summaries.get(short)
            if summary is None:
                continue
            counts = (summary.get("per_family") or {}).get(family)
            if counts is None:
                cells.append("—")
            else:
                cells.append(f"{counts['accepted']}/{counts['n']}")
        print(f"| `{family}` | " + " | ".join(cells) + " |")
    print()

    # --- Table 3: the Arrhenius fix profile -----------------------------
    print("### The Arrhenius fix: finding it, and holding it\n")
    print("| | arm B | arm D |")
    print("| --- | --- | --- |")
    profiles = {
        short: _arrhenius_fix_profile(REPO_ROOT / path)
        for label, short, path, _kind in ARMS
        if short in {"B", "D"}
    }
    rows = [
        ("reached a converged calibration with `R` fixed", "reached_fix"),
        ("…then regressed to `fixed_params: {}`", "regressed"),
        ("…then held the fix", "held"),
    ]
    for label, key in rows:
        cells = []
        for short in ("B", "D"):
            profile = profiles.get(short)
            cells.append("—" if profile is None else str(profile[key]))
        print(f"| {label} | " + " | ".join(cells) + " |")
    distinct = {
        short: _distinct_actions(REPO_ROOT / path)
        for label, short, path, _kind in ARMS
        if short in {"B", "D"}
    }
    print(
        "| distinct action types over the run | "
        + " | ".join(str(distinct.get(short, 0)) for short in ("B", "D"))
        + " |"
    )
    print()
    out["arrhenius_fix"] = profiles
    out["distinct_actions"] = distinct

    # --- The protocol cost ----------------------------------------------
    print("### Protocol cost\n")
    print("| Arm | Parse failures | Tool failures | Schema fixes | Mean steps | Distinct actions |")
    print("| --- | --- | --- | --- | --- | --- |")
    for label, short, _path, _kind in ARMS:
        summary = summaries.get(short)
        if summary is None:
            continue
        print(
            f"| {label} | {summary['parse_failures']} | {summary['tool_failures']} "
            f"| {summary['schema_normalised']} | {summary['mean_steps']:.2f} "
            f"| {summary['distinct_actions']} |"
        )
    print()

    # --- The action histogram --------------------------------------------
    print("### Action histogram\n")
    for label, short, _path, _kind in ARMS:
        summary = summaries.get(short)
        if summary is None:
            continue
        histogram = Counter(summary.get("action_histogram") or {})
        top = ", ".join(
            f"{name} {count}" for name, count in histogram.most_common(10)
        )
        print(f"- **{label}** ({summary['distinct_actions']} distinct): {top}")
    print()

    if args.json_out:
        destination = Path(args.json_out)
        if not destination.is_absolute():
            destination = REPO_ROOT / destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(out, indent=2, default=str) + "\n")
        print(f"wrote {destination.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
