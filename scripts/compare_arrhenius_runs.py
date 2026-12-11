#!/usr/bin/env python3
"""Compare the original arm E run against the centred-Arrhenius re-run.

Reports, per seed family and overall:
- decisions (accepted / rejected / inconclusive)
- the calibration free_params each run actually emitted, so it is visible
  whether the SFT adapter followed the patched curriculum
- per-experiment acceptance, against the 12-experiment ceiling
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def load(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        print(f"error: not found: {path}", file=sys.stderr)
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def calibration_free_params(record: dict[str, Any]) -> str:
    """The free_params of the calibration step the model actually emitted."""
    for step in record.get("steps") or []:
        if step.get("action") in {"calibration", "rank_candidates"}:
            params = (step.get("arguments") or {}).get("free_params")
            if params:
                return ",".join(str(p) for p in params)
    return "(none)"


def summarise(records: list[dict[str, Any]], label: str) -> dict[str, Any]:
    decisions = Counter(str(r.get("decision", "inconclusive")) for r in records)
    by_seed = defaultdict(list)
    for record in records:
        by_seed[str(record.get("seed_id") or "unknown")].append(record)

    experiments: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        # The experiment id is not stored on the record, so group by the
        # sample id -> the curated split maps item_id to experiment_id.
        experiments[str(record.get("experiment_id") or record.get("item_id"))].append(record)

    accepted_experiments = 0
    total_experiments = 0
    for _, group in experiments.items():
        total_experiments += 1
        if all(str(r.get("decision")) == "accepted" for r in group):
            accepted_experiments += 1

    print(f"--- {label}")
    print(f"    items          : {len(records)}")
    print(f"    decisions      : {dict(decisions)}")
    print(f"    accepted items : {sum(1 for r in records if r.get('decision') == 'accepted')}")
    print(f"    experiments    : {accepted_experiments}/{total_experiments} fully accepted")
    print(f"    emitted free_params: {dict(Counter(calibration_free_params(r) for r in records))}")
    for seed, group in sorted(by_seed.items()):
        seed_decisions = Counter(str(r.get("decision", "inconclusive")) for r in group)
        print(f"      {seed:32s} n={len(group):2d} {dict(seed_decisions)}")
    return {
        "items": len(records),
        "decisions": dict(decisions),
        "experiments_accepted": accepted_experiments,
        "experiments_total": total_experiments,
        "free_params": dict(Counter(calibration_free_params(r) for r in records)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare original vs centred Arrhenius runs")
    parser.add_argument("--original", default="artifacts/bench_agent_sft.jsonl")
    parser.add_argument("--centred", default="artifacts/bench_agent_sft_arrhenius_centred.jsonl")
    args = parser.parse_args()

    original = load(Path(args.original))
    centred = load(Path(args.centred))
    if not centred:
        print("error: no centred run to compare", file=sys.stderr)
        return 1

    print("=" * 72)
    print("ARRHENIUS RE-RUN COMPARISON")
    print("=" * 72)
    print()

    # The original run contains every seed family; compare only the arrhenius
    # part of it against the re-run.
    original_arr = [
        r for r in original
        if "arrhenius" in str(r.get("seed_id") or "").lower()
    ]
    if original_arr:
        print("ORIGINAL ARM E (arrhenius section only)")
        summarise(original_arr, "original (3-parameter curriculum)")
        print()

    print("RE-RUN (centred curriculum)")
    summarise(centred, "centred (k_ref, B with T_ref centring)")
    print()

    if original_arr:
        before = sum(1 for r in original_arr if r.get("decision") == "accepted")
        after = sum(1 for r in centred if r.get("decision") == "accepted")
        print("=" * 72)
        print(f"arrhenius items accepted: {before} -> {after}  (of {len(centred)})")
        emitted = Counter(calibration_free_params(r) for r in centred)
        if any("k_ref" in key for key in emitted):
            print("The adapter followed the patched curriculum (free_params include k_ref).")
        else:
            print(
                "WARNING: the adapter still emitted the 3-parameter form.\n"
                "         It was trained on the old curriculum and needs retraining\n"
                "         on the patched split for the centred target to be produced."
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
