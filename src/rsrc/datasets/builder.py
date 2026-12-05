"""Build training datasets from canonical experiments and trajectories."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from rsrc import GENERATOR_VERSION, SCHEMA_VERSION
from rsrc.adapters.rosolver import ADAPTER_VERSION
from rsrc.datasets.splits import assign_splits, duplicate_families, family_key, write_splits
from rsrc.registry.loader import SeedRegistry
from rsrc.schemas.models import DatasetManifest, PolicyTransition, SFTRecord
from rsrc.storage.io import read_jsonl, write_json
from rsrc.training.eval_items import build_eval_items
from rsrc.training.policy import build_policy
from rsrc.training.sft import build_sft


class CorpusBuildError(RuntimeError):
    pass


@dataclass
class CorpusBundle:
    record: dict[str, Any]
    events: list[dict[str, Any]]
    ground_truth: dict[str, Any]


@dataclass
class CorpusResult:
    target: str
    path: Path
    manifest_path: Path
    count: int
    split: str | None = None


def load_bundles(data_root: Path | str) -> list[CorpusBundle]:
    root = Path(data_root)
    records = read_jsonl(root / "raw" / "experiments.jsonl")
    if not records:
        raise CorpusBuildError("no experiments found; run 'rsrc generate' and 'rsrc run' first")
    bundles: list[CorpusBundle] = []
    for record in records:
        trajectory = record.get("trajectory") or []
        if not trajectory:
            # Only experiments executed through Rosolver contribute to corpora.
            continue
        ref = str(trajectory[0]["result_ref"]).split("#")[0]
        events_path = root / ref
        if not events_path.exists():
            raise CorpusBuildError(f"trajectory file missing: {events_path}")
        events = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
        ground_truth_path = root / record["ground_truth_ref"]
        if not ground_truth_path.exists():
            raise CorpusBuildError(f"ground truth missing: {ground_truth_path}")
        ground_truth = json.loads(ground_truth_path.read_text())
        bundles.append(CorpusBundle(record=record, events=events, ground_truth=ground_truth))
    return bundles


def build_corpus(
    data_root: Path | str,
    target: Literal["sft", "policy", "eval", "all"] = "all",
    out_dir: Path | str | None = None,
    *,
    dataset_version: str = "0.1.0",
    seeds_root: Path | str = "data/seeds",
    split: str | None = None,
) -> list[CorpusResult]:
    root = Path(data_root)
    out = Path(out_dir) if out_dir else root / "curated"
    out.mkdir(parents=True, exist_ok=True)
    bundles = load_bundles(root)

    registry = SeedRegistry(seeds_root)
    seeds = registry.load_all()
    fingerprints = {seed.seed_id: family_key(seed) for seed in seeds}
    split_map = assign_splits(seeds)
    write_splits(seeds, out / "splits.json", split_map)

    # RSRC-EVAL families are a dedicated holdout: they never enter the training
    # exports, and the eval export contains only those families.
    all_eval_bundles = [b for b in bundles if split_map[b.record["seed_id"]] == "eval"]
    all_training_bundles = [b for b in bundles if split_map[b.record["seed_id"]] != "eval"]
    if target == "eval":
        bundles = all_eval_bundles
        if not bundles:
            raise CorpusBuildError("no experiments belong to eval holdout families")
    else:
        bundles = all_training_bundles
        if not bundles:
            raise CorpusBuildError("no experiments outside the eval holdout")

    if split is not None:
        if split not in {"train", "validation", "test"}:
            raise CorpusBuildError(f"unknown split {split!r}")
        allowed = {seed_id for seed_id, assigned in split_map.items() if assigned == split}
        bundles = [bundle for bundle in bundles if bundle.record["seed_id"] in allowed]
        if not bundles:
            raise CorpusBuildError(f"no experiments assigned to split {split!r}")

    suffix = f".{split}" if split else ""
    splits = {seed_id: split_map[seed_id] for seed_id in sorted({b.record["seed_id"] for b in bundles})}
    duplicates = duplicate_families(seeds)
    results: list[CorpusResult] = []

    if target in ("sft", "all"):
        samples: list[SFTRecord] = []
        for bundle in bundles:
            built = build_sft(bundle.record, bundle.events, bundle.ground_truth)
            for sample in built:
                sample.provenance["split"] = split_map[bundle.record["seed_id"]]
            samples.extend(built)
        path = out / f"sft{suffix}.jsonl"
        _write_jsonl(path, [sample.model_dump(mode="json") for sample in samples])
        manifest = _manifest(
            "rsrc-sft" + (f"-{split}" if split else ""),
            dataset_version,
            len(samples),
            bundles,
            {
                "task_types": _counts(sample.task_type for sample in samples),
                "split_counts": _counts(sample.provenance["split"] for sample in samples),
                "duplicate_families": len(duplicates),
            },
            splits=splits,
            fingerprints=fingerprints,
        )
        manifest_path = out / f"sft{suffix}.manifest.json"
        write_json(manifest_path, manifest.model_dump(mode="json"))
        results.append(CorpusResult("sft", path, manifest_path, len(samples), split))

    if target in ("policy", "all"):
        transitions: list[PolicyTransition] = []
        for bundle in bundles:
            transitions.extend(build_policy(bundle.record, bundle.events))
        path = out / f"policy{suffix}.jsonl"
        _write_jsonl(path, [transition.model_dump(mode="json") for transition in transitions])
        manifest = _manifest(
            "rsrc-policy" + (f"-{split}" if split else ""),
            dataset_version,
            len(transitions),
            bundles,
            {
                "reward_version": "reward-1.0.0",
                "terminal": sum(1 for transition in transitions if transition.terminal),
                "mean_reward": round(
                    sum(transition.reward for transition in transitions) / max(len(transitions), 1),
                    12,
                ),
                "split_counts": _counts(split_map[b.record["seed_id"]] for b in bundles),
                "duplicate_families": len(duplicates),
            },
            splits=splits,
            fingerprints=fingerprints,
        )
        manifest_path = out / f"policy{suffix}.manifest.json"
        write_json(manifest_path, manifest.model_dump(mode="json"))
        results.append(CorpusResult("policy", path, manifest_path, len(transitions), split))

    if target == "eval" or (target == "all" and all_eval_bundles):
        items: list[dict[str, Any]] = []
        for bundle in all_eval_bundles:
            items.extend(
                build_eval_items(
                    bundle.record,
                    bundle.events,
                    bundle.ground_truth,
                    bundle.record.get("evaluation") or None,
                )
            )
        path = out / f"eval{suffix}.jsonl"
        _write_jsonl(path, items)
        families = sorted({item["family"] for item in items})
        manifest = _manifest(
            "rsrc-eval" + (f"-{split}" if split else ""),
            dataset_version,
            len(items),
            bundles,
            {
                "kinds": _counts(item["kind"] for item in items),
                "families": len(families),
                "robustness_items": sum(1 for item in items if item["robustness"]),
                "holdout_isolated": bool(all_eval_bundles)
                and all(split_map[b.record["seed_id"]] == "eval" for b in all_eval_bundles),
            },
            splits=splits,
            fingerprints=fingerprints,
        )
        manifest_path = out / f"eval{suffix}.manifest.json"
        write_json(manifest_path, manifest.model_dump(mode="json"))
        results.append(CorpusResult("eval", path, manifest_path, len(items), split))

    return results


def _manifest(
    name: str,
    version: str,
    count: int,
    bundles: list[CorpusBundle],
    quality: dict[str, Any],
    *,
    splits: dict[str, str],
    fingerprints: dict[str, str],
) -> DatasetManifest:
    domains = sorted({bundle.record["metadata"]["domain"] for bundle in bundles})
    seeds = sorted({bundle.record["seed_id"] for bundle in bundles})
    return DatasetManifest(
        dataset={"name": name, "version": version, "count": count},
        schema_version=SCHEMA_VERSION,
        generator_version=GENERATOR_VERSION,
        rosolver={"version": "0.2.0", "adapter_version": ADAPTER_VERSION},
        seeds={
            "count": len(seeds),
            "ids": seeds,
            "fingerprints": {seed_id: fingerprints.get(seed_id, "") for seed_id in seeds},
        },
        splits=splits,
        provenance={
            "source": "synthetic",
            "experiments": len(bundles),
            "domains": domains,
        },
        quality=quality,
    )


def _counts(values: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
