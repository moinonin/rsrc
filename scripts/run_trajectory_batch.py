"""Select experiments deterministically (round-robin over seed families) and run them.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/run_trajectory_batch.py [count]

The selection walks the experiment index in a stable order and cycles over
seed families so every domain is represented before any family repeats.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from rsrc.execution.runner import run_batch

DATA_ROOT = Path("data")


def main() -> int:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 520
    records = [
        json.loads(line)
        for line in (DATA_ROOT / "raw" / "experiments.jsonl").read_text().splitlines()
        if line.strip()
    ]
    by_seed: dict[str, list[str]] = defaultdict(list)
    for record in records:
        by_seed[record["seed_id"]].append(record["experiment_id"])
    for ids in by_seed.values():
        ids.sort()

    selected: list[str] = []
    round_index = 0
    while len(selected) < count:
        added = False
        for seed_id in sorted(by_seed):
            ids = by_seed[seed_id]
            if round_index < len(ids):
                selected.append(ids[round_index])
                added = True
                if len(selected) >= count:
                    break
        if not added:
            break
        round_index += 1

    print(json.dumps({"selected": len(selected), "seeds": len(by_seed)}), flush=True)
    results = run_batch(DATA_ROOT, "data/seeds", experiment_ids=selected)
    summary = {
        "requested": len(selected),
        "completed": len(results),
        "actions": sum(result.actions for result in results),
        "failed": sum(result.failed for result in results),
        "experiments_with_failures": sum(1 for result in results if result.failed),
    }
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
