from __future__ import annotations

import json
from pathlib import Path

from rsrc.execution.runner import run_batch
from rsrc.generators.factory import generate_batch
from rsrc.registry.loader import SeedRegistry

SEEDS = Path(__file__).resolve().parents[2] / "data" / "seeds"


def _generate(root: Path) -> list[dict]:
    seeds = SeedRegistry(SEEDS).load_all()
    generate_batch(seeds, root, count_per_seed=1, global_seed=42)
    lines = (root / "raw" / "experiments.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_same_config_produces_identical_records(tmp_path: Path) -> None:
    first = _generate(tmp_path / "a")
    second = _generate(tmp_path / "b")
    assert first == second
    assert len(first) == len(SeedRegistry(SEEDS).load_all())


def test_observations_are_byte_identical(tmp_path: Path) -> None:
    _generate(tmp_path / "a")
    _generate(tmp_path / "b")
    first = sorted((tmp_path / "a" / "public" / "observations").glob("*.parquet"))
    second = sorted((tmp_path / "b" / "public" / "observations").glob("*.parquet"))
    assert [p.name for p in first] == [p.name for p in second]
    for left, right in zip(first, second, strict=False):
        assert left.read_bytes() == right.read_bytes()


def test_rerun_is_idempotent(tmp_path: Path) -> None:
    seeds = SeedRegistry(SEEDS).load_all()
    generate_batch(seeds, tmp_path, count_per_seed=1)
    generate_batch(seeds, tmp_path, count_per_seed=1)
    lines = (tmp_path / "raw" / "experiments.jsonl").read_text().splitlines()
    assert len(lines) == len(seeds)
    assert len({json.loads(line)["experiment_id"] for line in lines}) == len(seeds)


def test_rosolver_trajectories_are_reproducible(tmp_path: Path) -> None:
    seed = SeedRegistry(SEEDS).load("linear_001")
    for name in ("a", "b"):
        generate_batch([seed], tmp_path / name, count_per_seed=1)
        run_batch(tmp_path / name, SEEDS)
    # Canonical records are the event log and the trajectory manifest. The
    # per-run Rosolver project/ subtree is ledger evidence written by Rosolver
    # itself (timestamps, project ids) and is verified by replay + integrity.
    first = sorted(
        p
        for p in (tmp_path / "a" / "trajectories").rglob("*.json*")
        if "project" not in p.parts
    )
    second = sorted(
        p
        for p in (tmp_path / "b" / "trajectories").rglob("*.json*")
        if "project" not in p.parts
    )
    assert [p.relative_to(tmp_path / "a") for p in first] == [
        p.relative_to(tmp_path / "b") for p in second
    ]
    for left, right in zip(first, second, strict=False):
        assert left.read_bytes() == right.read_bytes()
