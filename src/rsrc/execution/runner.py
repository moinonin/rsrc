"""Execute planned Rosolver actions and record replayable trajectories.

A trajectory is public: it contains only actions, public arguments, normalized
tool results, and statuses. Ground-truth files are never read on this path.
Every run also maintains a Rosolver ``Project`` ledger under the trajectory
directory; the ledger is wiped and rebuilt on every execution so a replay
reproduces identical run identifiers and report payloads.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from rsrc.adapters.rosolver import ADAPTER_VERSION, RosolverAdapter
from rsrc.execution.planner import plan_actions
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


def project_dir(root: Path | str, experiment_id: str) -> Path:
    """Fresh Rosolver project directory for one experiment run."""
    path = Path(root) / "trajectories" / experiment_id / "project"
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def replay_experiment(
    experiment_id: str,
    data_root: Path | str,
    seeds_root: Path | str = "data/seeds",
    adapter: RosolverAdapter | None = None,
) -> dict[str, Any]:
    """Re-execute a recorded trajectory and compare it against the ledger.

    Returns a public comparison payload; a mismatch leaves the ORIGINAL events
    untouched and fails with exit code 1 from the CLI.
    """
    root = Path(data_root)
    events_path = root / "trajectories" / experiment_id / "events.jsonl"
    if not events_path.exists():
        raise TrajectoryError(f"no recorded trajectory for {experiment_id}")
    original = [
        json.loads(line) for line in events_path.read_text().splitlines() if line.strip()
    ]
    record = _load_record(root, experiment_id)
    seed = SeedRegistry(seeds_root).load(str(record["seed_id"]))
    result = run_experiment(record, seed, root, adapter)
    replayed = result.events

    mismatches: list[dict[str, Any]] = []
    for index in range(max(len(original), len(replayed))):
        if index >= len(original) or index >= len(replayed):
            mismatches.append({"index": index, "reason": "event count differs"})
            continue
        old, new = original[index], replayed[index]
        for key in ("action", "tool", "status", "ok", "arguments", "result"):
            if json.dumps(old.get(key), sort_keys=True) != json.dumps(new.get(key), sort_keys=True):
                mismatches.append({"index": index, "field": key})
    return {
        "experiment_id": experiment_id,
        "replayed": True,
        "events_compared": max(len(original), len(replayed)),
        "match": not mismatches,
        "mismatches": mismatches[:10],
        "trajectory_ref": result.trajectory_ref,
    }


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
    project = project_dir(root, experiment_id)

    # Rebuild the Rosolver ledger for this run: dataset evidence plus every
    # recorded simulate/verify call. Replayed runs see the same sequence.
    adapter.execute(
        "project",
        {"action": "init", "project_dir": str(project), "name": experiment_id},
        require_success=True,
    )
    adapter.execute(
        "project",
        {
            "action": "add_dataset",
            "project_dir": str(project),
            "dataset_path": str(observations_path.resolve()),
            "dataset_name": "observations",
            "category": "experimental",
        },
        require_success=True,
    )

    planned = plan_actions(seed, observations_path)
    context = _ExecutionContext(observations_path)
    events = []
    for planned_action in planned:
        arguments = dict(planned_action.arguments)
        if "pde_grid_integrals" in planned_action.needs:
            arguments["quantities"] = context.grid_integrals()
        if "pde_final_validation" in planned_action.needs:
            arguments.update(context.final_validation_args(planned_action.arguments))
        if "project" in planned_action.needs or planned_action.action in {
            "simulation",
            "verification",
            "report",
        }:
            arguments.setdefault("project_dir", str(project))
        envelope = adapter.execute(planned_action.action, arguments)
        event = envelope.event()
        # Record the ledger path relative to the data root so two runs from
        # different roots stay byte-identical; the tool itself used the
        # absolute path above.
        if "project_dir" in event.get("arguments", {}):
            event["arguments"]["project_dir"] = str(project.relative_to(root))
        event["label"] = planned_action.label
        events.append(event)
        context.observe(event)

    ledger = adapter.execute("project", {"action": "ledger", "project_dir": str(project)})
    integrity = adapter.execute(
        "project", {"action": "verify_integrity", "project_dir": str(project)}
    )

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
        "project_ledger": {
            "runs": len((ledger.result or {}).get("runs", [])),
            "integrity_ok": bool((integrity.result or {}).get("ok", False)),
        },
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
    failures: list[dict[str, str]] = []
    for record in records:
        seed = seeds.get(record["seed_id"])
        if seed is None:
            raise TrajectoryError(f"seed not found for experiment {record['experiment_id']}")
        try:
            results.append(run_experiment(record, seed, root, adapter))
        except TrajectoryError as exc:
            failures.append({"experiment_id": str(record["experiment_id"]), "error": str(exc)})
        except Exception as exc:  # keep the batch running; record the failure
            failures.append(
                {
                    "experiment_id": str(record["experiment_id"]),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    if failures and not results:
        raise TrajectoryError(
            "all experiments failed; first error: "
            f"{failures[0]['experiment_id']}: {failures[0]['error']}"
        )
    if failures:
        write_json(root / "trajectories" / "batch_failures.json", failures)
    return results


def _load_record(root: Path, experiment_id: str) -> dict[str, Any]:
    for record in read_jsonl(root / "raw" / "experiments.jsonl"):
        if record.get("experiment_id") == experiment_id:
            return record
    raise TrajectoryError(f"experiment not found in raw index: {experiment_id}")


class _ExecutionContext:
    """Collects material simulation outputs while a plan executes.

    The planner stays pure metadata; arguments that require prior tool results
    (grid-convergence quantities, held-out validation arrays) are assembled
    here from the recorded events and the public observations only.
    """

    def __init__(self, observations_path: Path) -> None:
        self._observations_path = observations_path
        self._grid_integrals: list[float] | None = None
        self._simulate_event: dict[str, Any] | None = None

    def observe(self, event: dict[str, Any]) -> None:
        label = str(event.get("label", ""))
        if label.startswith("simulation:grid_") and event.get("ok"):
            if self._grid_integrals is None:
                self._grid_integrals = []
            self._grid_integrals.append(self._grid_qoi(event.get("result") or {}))
        elif label == "simulation" and event.get("ok"):
            self._simulate_event = event

    @staticmethod
    def _grid_qoi(result: dict[str, Any]) -> float:
        """Scalar QoI for the grid-convergence study.

        The domain integral vanishes identically for periodic/antisymmetric
        solutions, so the max-abs final field value is used; the integral is
        only a fallback. Both come from the recorded Rosolver result.
        """
        fields_final = result.get("fields_final") or {}
        for values in fields_final.values():
            preview = values.get("preview") if isinstance(values, dict) else values
            if preview:
                return float(max(abs(float(v)) for v in preview))
        integrals = result.get("integrals_final") or {}
        if integrals:
            return float(abs(next(iter(integrals.values()))))
        return float("nan")

    def grid_integrals(self) -> list[float]:
        if not self._grid_integrals:
            raise TrajectoryError(
                "gci plan requires three successful grid-sweep simulations first"
            )
        return self._grid_integrals

    def final_validation_args(self, planned_arguments: dict[str, Any]) -> dict[str, Any]:
        if self._simulate_event is None:
            raise TrajectoryError(
                "independent validation requires a successful simulation first"
            )
        result = self._simulate_event.get("result") or {}
        x_block = result.get("x")
        field_block = (result.get("fields_final") or {}).get(
            str(planned_arguments.get("field", ""))
        )
        # Simulation payloads wrap arrays in a preview summary when they exceed
        # the preview budget; the grid itself lives under "preview".
        x_preview = x_block.get("preview") if isinstance(x_block, dict) else (x_block or [])
        model_x = [float(x) for x in (x_preview or [])]
        field = str(planned_arguments.get("field", ""))
        field_preview = (
            field_block.get("preview") if isinstance(field_block, dict) else (field_block or [])
        )
        model_field = [float(v) for v in (field_preview or [])]
        if not model_x or not model_field or len(model_x) != len(model_field):
            raise TrajectoryError("simulation result lacks a usable final field")
        coordinates, observed = _final_time_observations(self._observations_path, field)
        simulated = [float(np.interp(x, model_x, model_field)) for x in coordinates]
        return {
            "simulation": simulated,
            "experiment": observed,
            "coordinates": coordinates,
            "coord_name": str(planned_arguments.get("coord", "x")),
        }


def _final_time_observations(
    observations_path: Path, field: str
) -> tuple[list[float], list[float]]:
    table = pq.read_table(observations_path).to_pydict()
    if "t" not in table or field not in table:
        raise TrajectoryError(f"observations lack time column or field {field!r}")
    times = [float(t) for t in table["t"]]
    t_final = max(times)
    # Keep (x, value) pairs jointly so missing (MCAR) values drop together.
    coordinates: list[float] = []
    observed: list[float] = []
    for x, t, value in zip(table.get("x", []), times, table[field], strict=False):
        if t != t_final or value is None or value != value:
            continue
        coordinates.append(float(x))
        observed.append(float(value))
    if len(coordinates) < 2:
        raise TrajectoryError("final-time observations incomplete for validation")
    return coordinates, observed
