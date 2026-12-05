"""Execute planned Rosolver actions and record replayable trajectories.

A trajectory is public: it contains only actions, public arguments, normalized
tool results, and statuses. Ground-truth files are never read on this path.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from rsrc.adapters.rosolver import ADAPTER_VERSION, RosolverAdapter
from rsrc.execution.planner import PlannedAction, plan_actions
from rsrc.registry.loader import SeedRegistry, seed_fingerprint
from rsrc.schemas.models import SeedSpec
from rsrc.storage.io import read_jsonl, upsert_jsonl, write_json


class TrajectoryError(RuntimeError):
    pass


@dataclass
class TrajectoryResult:
    experiment_id: str
    seed_id: str
    trajectory_ref: str
    actions: int
    failed: int
    events: list[dict[str, Any]]


def run_experiment(
    record: dict[str, Any],
    seed: SeedSpec,
    data_root: Path | str,
    adapter: RosolverAdapter | None = None,
) -> TrajectoryResult:
    root = Path(data_root)
    adapter = adapter or RosolverAdapter()
    experiment_id = str(record["experiment_id"])
    observations_ref = str(record["problem"]["observations_ref"])
    observations_path = root / observations_ref

    planned = plan_actions(seed, observations_path)
    events = [_execute(planned_action, adapter) for planned_action in planned]

    trajectory_dir = root / "trajectories" / experiment_id
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    events_path = trajectory_dir / "events.jsonl"
    events_path.write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events),
        encoding="utf-8",
    )
    manifest = {
        "experiment_id": experiment_id,
        "seed_id": seed.seed_id,
        "seed_fingerprint": seed_fingerprint(seed),
        "adapter_version": ADAPTER_VERSION,
        "rosolver_version": adapter.capabilities().get("rosolver_version"),
        "actions": len(events),
        "failed": sum(1 for event in events if not event["ok"]),
        "statuses": [event["status"] for event in events],
        "observations_ref": observations_ref,
    }
    write_json(trajectory_dir / "manifest.json", manifest)

    trajectory_ref = events_path.relative_to(root).as_posix()
    record = dict(record)
    record["trajectory"] = [
        {
            "action": event["label"],
            "tool": event["tool"],
            "status": event["status"],
            "ok": event["ok"],
            "result_ref": f"{trajectory_ref}#{index}",
            "error": event["error"],
        }
        for index, event in enumerate(events)
    ]
    upsert_jsonl(root / "raw" / "experiments.jsonl", record, key="experiment_id")

    return TrajectoryResult(
        experiment_id=experiment_id,
        seed_id=seed.seed_id,
        trajectory_ref=trajectory_ref,
        actions=len(events),
        failed=sum(1 for event in events if not event["ok"]),
        events=events,
    )


def run_batch(
    data_root: Path | str,
    seeds_root: Path | str = "data/seeds",
    *,
    experiment_ids: Iterable[str] | None = None,
    limit: int | None = None,
    input_path: Path | str | None = None,
) -> list[TrajectoryResult]:
    root = Path(data_root)
    registry = SeedRegistry(seeds_root)
    seeds = {seed.seed_id: seed for seed in registry.load_all()}
    records = read_jsonl(Path(input_path) if input_path else root / "raw" / "experiments.jsonl")
    if experiment_ids is not None:
        wanted = set(experiment_ids)
        records = [record for record in records if record["experiment_id"] in wanted]
    if limit is not None:
        records = records[:limit]
    if not records:
        raise TrajectoryError("no experiments selected; run 'rsrc generate' first")

    adapter = RosolverAdapter()
    results: list[TrajectoryResult] = []
    for record in records:
        seed = seeds.get(record["seed_id"])
        if seed is None:
            raise TrajectoryError(f"seed not found for experiment {record['experiment_id']}")
        results.append(run_experiment(record, seed, root, adapter))
    return results


def _execute(planned: PlannedAction, adapter: RosolverAdapter) -> dict[str, Any]:
    envelope = adapter.execute(planned.action, planned.arguments)
    event = envelope.event()
    event["label"] = planned.label
    return event
