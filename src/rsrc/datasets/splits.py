"""Family-level split assignment.

Splits are assigned by equation family fingerprint, never by experiment ID. All
experiments derived from the same seed family (and any seeds that canonicalize
to the same mathematics) land in exactly one split.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Literal

from rsrc.registry.loader import seed_fingerprint
from rsrc.schemas.models import SeedSpec
from rsrc.storage.io import write_json

SplitName = Literal["train", "validation", "test"]

SPLIT_VERSION = "1.0.0"
DEFAULT_RATIOS: dict[str, float] = {"train": 0.8, "validation": 0.1, "test": 0.1}


def family_key(seed: SeedSpec) -> str:
    return seed_fingerprint(seed)


def _order_key(fingerprint: str) -> str:
    return hashlib.sha256(f"rsrc-split|{fingerprint}".encode()).hexdigest()


def assign_splits(
    seeds: Iterable[SeedSpec],
    ratios: dict[str, float] | None = None,
) -> dict[str, str]:
    """Return a deterministic seed_id -> split mapping.

    Families are grouped by canonical mathematics fingerprint. Groups are
    ordered by a stable hash so the same catalog always produces the same split.
    """
    ratios = dict(ratios or DEFAULT_RATIOS)
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("split ratios must sum to 1")
    if min(ratios.values()) < 0:
        raise ValueError("split ratios must be non-negative")

    groups: dict[str, list[str]] = {}
    for seed in seeds:
        groups.setdefault(family_key(seed), []).append(seed.seed_id)

    ordered = sorted(groups, key=_order_key)
    total = len(ordered)
    if total == 0:
        return {}

    if total < 3:
        return {seed_id: "train" for group in ordered for seed_id in groups[group]}

    n_test = max(1, round(total * ratios["test"]))
    n_validation = max(1, round(total * ratios["validation"]))
    n_train = total - n_test - n_validation
    if n_train < 1:
        n_train = 1
        n_validation = max(1, total - n_train - n_test)

    mapping: dict[str, str] = {}
    for index, fingerprint in enumerate(ordered):
        if index < n_train:
            split = "train"
        elif index < n_train + n_validation:
            split = "validation"
        else:
            split = "test"
        for seed_id in groups[fingerprint]:
            mapping[seed_id] = split
    return mapping


def split_manifest(
    seeds: Iterable[SeedSpec],
    mapping: dict[str, str] | None = None,
) -> dict[str, object]:
    seeds = list(seeds)
    mapping = mapping or assign_splits(seeds)
    by_fingerprint: dict[str, str] = {}
    for seed in seeds:
        by_fingerprint[family_key(seed)] = mapping[seed.seed_id]
    counts: dict[str, int] = {"train": 0, "validation": 0, "test": 0}
    for split in mapping.values():
        counts[split] = counts.get(split, 0) + 1
    return {
        "version": SPLIT_VERSION,
        "ratios": DEFAULT_RATIOS,
        "by_seed": dict(sorted(mapping.items())),
        "by_fingerprint": dict(sorted(by_fingerprint.items())),
        "counts": dict(sorted(counts.items())),
    }


def write_splits(
    seeds: Iterable[SeedSpec],
    path: Path | str,
    mapping: dict[str, str] | None = None,
) -> dict[str, object]:
    manifest = split_manifest(seeds, mapping)
    write_json(Path(path), manifest)
    return manifest


def duplicate_families(seeds: Iterable[SeedSpec]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for seed in seeds:
        groups.setdefault(family_key(seed), []).append(seed.seed_id)
    return {fingerprint: ids for fingerprint, ids in groups.items() if len(ids) > 1}


def load_split_manifest(path: Path | str) -> dict[str, object]:
    return json.loads(Path(path).read_text())
