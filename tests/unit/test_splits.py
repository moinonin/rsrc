from __future__ import annotations

from pathlib import Path

from rsrc.datasets.splits import (
    assign_splits,
    duplicate_families,
    family_key,
    split_manifest,
)
from rsrc.registry.loader import SeedRegistry

SEEDS = Path(__file__).resolve().parents[2] / "data" / "seeds"


def test_splits_are_deterministic_and_family_level() -> None:
    seeds = SeedRegistry(SEEDS).load_all()
    first = assign_splits(seeds)
    second = assign_splits(seeds)
    assert first == second
    assert set(first.values()) <= {"train", "validation", "test"}
    assert len(first) == len(seeds)

    by_fingerprint: dict[str, set[str]] = {}
    for seed in seeds:
        by_fingerprint.setdefault(family_key(seed), set()).add(first[seed.seed_id])
    assert all(len(splits) == 1 for splits in by_fingerprint.values())


def test_every_split_is_populated() -> None:
    seeds = SeedRegistry(SEEDS).load_all()
    mapping = assign_splits(seeds)
    assert set(mapping.values()) == {"train", "validation", "test"}


def test_split_manifest_records_counts_and_fingerprints() -> None:
    seeds = SeedRegistry(SEEDS).load_all()
    manifest = split_manifest(seeds)
    assert manifest["counts"]["train"] + manifest["counts"]["validation"] + manifest["counts"]["test"] == len(seeds)
    assert len(manifest["by_seed"]) == len(seeds)
    assert len(manifest["by_fingerprint"]) == len({family_key(seed) for seed in seeds})


def test_current_catalog_has_no_duplicate_families() -> None:
    seeds = SeedRegistry(SEEDS).load_all()
    assert duplicate_families(seeds) == {}
