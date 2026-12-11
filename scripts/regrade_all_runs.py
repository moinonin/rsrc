"""Re-grade every recorded agent-loop run with the current evaluator.

The evaluator is the deterministic grader every arm is measured with, so a
change to it must be checked against every recorded run before it is
accepted: a grading fix that silently changes a previously recorded
decision is a result change, not a bug fix.

Usage:
    .venv/bin/python scripts/regrade_all_runs.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from rsrc_agent_harness import StepRecord, calibration_grade, grade_trajectory  # noqa: E402

DATA_ROOT = REPO_ROOT / "data"

# The recorded runs, in the order they were produced.
RUNS = [
    "artifacts/bench_agent_base.jsonl",
    "artifacts/bench_agent_sft.jsonl",
    "artifacts/bench_agent_sft_arrhenius_centred.jsonl",
    "artifacts/bench_agent_sys1_arrhenius.jsonl",
    "artifacts/bench_subq_agent_test.jsonl",
]


def _raw_records() -> dict[str, dict[str, Any]]:
    """The raw experiment records the evaluator grades against."""
    from rsrc.storage.io import read_jsonl

    path = DATA_ROOT / "raw" / "experiments.jsonl"
    if not path.exists():
        return {}
    return {
        str(record.get("experiment_id")): record
        for record in read_jsonl(path)
        if record.get("experiment_id")
    }


def _item_experiments() -> dict[str, str]:
    """``item_id`` -> ``experiment_id``, from the curated test split.

    A recorded run stores the item's id but not its provenance, so the
    mapping is recovered from the split the run was made against.
    """
    from eval_adapter_section1 import load_split

    items = load_split(DATA_ROOT / "curated/sft.test.jsonl", ["tool_selection"], 52)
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


def _step_from_dict(payload: dict[str, Any]) -> StepRecord:
    return StepRecord(
        index=int(payload.get("index") or 0),
        action=str(payload.get("action") or ""),
        arguments=dict(payload.get("arguments") or {}),
        status=str(payload.get("status") or ""),
        ok=bool(payload.get("ok")),
        error=payload.get("error"),
        tool=str(payload.get("tool") or ""),
        latency_s=float(payload.get("latency_s") or 0.0),
        raw_generation=str(payload.get("raw_generation") or ""),
        parse_ok=bool(payload.get("parse_ok", True)),
        result_summary=dict(payload.get("result_summary") or {}),
        schema_normalised=bool(payload.get("schema_normalised")),
    )


def regrade(path: Path) -> dict[str, Any]:
    records = [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]
    raw = _raw_records()
    experiments = _item_experiments()
    decisions: Counter[str] = Counter()
    changed: list[tuple[str, str, str]] = []
    for record in records:
        steps = [_step_from_dict(payload) for payload in record.get("steps") or []]
        experiment_id = experiments.get(str(record.get("item_id")), "")
        experiment_record = raw.get(experiment_id)
        if experiment_record is None:
            decisions["inconclusive"] += 1
            continue
        evaluation = grade_trajectory(experiment_record, steps, DATA_ROOT)
        if any(
            step.action in {"calibration", "rank_candidates"} and step.ok
            for step in steps
        ):
            detailed = calibration_grade(experiment_record, steps, DATA_ROOT)
            if detailed.get("decision"):
                evaluation = detailed
        decision = str((evaluation.get("decision") or {}).get("decision") or "inconclusive")
        decisions[decision] += 1
        old = str(record.get("decision") or "")
        if old and old != decision:
            changed.append((str(record.get("item_id")), old, decision))
    return {
        "run": path.name,
        "n": len(records),
        "decisions": dict(decisions),
        "changed": changed,
    }


def main() -> int:
    for name in RUNS:
        path = REPO_ROOT / name
        if not path.exists():
            print(f"{name}: not present, skipped")
            continue
        result = regrade(path)
        print(f"{result['run']}: n={result['n']} {result['decisions']}")
        for item_id, old, new in result["changed"]:
            print(f"    CHANGED {item_id}: {old} -> {new}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
