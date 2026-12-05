"""Family-level split assignment.

Splits are assigned by equation family fingerprint, never by experiment ID. All
experiments derived from the same seed family (and any seeds that canonicalize
to the same mathematics) land in exactly one split.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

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
    eval_fraction: float = 0.2,
) -> dict[str, str]:
    """Return a deterministic seed_id -> split mapping.

    Families are grouped by canonical mathematics fingerprint. Groups are
    ordered by a stable hash so the same catalog always produces the same split.
    A deterministic eval holdout (``eval_fraction`` of families, rounded up to
    at least one family when the catalog is large) is carved out FIRST and never
    enters the train/validation/test exports; the 80/10/10 ratios then apply to
    the remaining training families.
    """
    ratios = dict(ratios or DEFAULT_RATIOS)
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("split ratios must sum to 1")
    if min(ratios.values()) < 0:
        raise ValueError("split ratios must be non-negative")
    if not 0.0 <= eval_fraction < 1.0:
        raise ValueError("eval_fraction must be in [0, 1)")

    groups: dict[str, list[str]] = {}
    for seed in seeds:
        groups.setdefault(family_key(seed), []).append(seed.seed_id)

    ordered = sorted(groups, key=_order_key)
    total = len(ordered)
    if total == 0:
        return {}

    n_eval = round(total * eval_fraction)
    if total >= 10:
        n_eval = max(n_eval, 1)
    eval_fingerprints = set(ordered[total - n_eval:]) if n_eval else set()
    training_fingerprints = [f for f in ordered if f not in eval_fingerprints]

    mapping: dict[str, str] = {}
    for fingerprint in eval_fingerprints:
        for seed_id in groups[fingerprint]:
            mapping[seed_id] = "eval"

    if len(training_fingerprints) < 3:
        for fingerprint in training_fingerprints:
            for seed_id in groups[fingerprint]:
                mapping[seed_id] = "train"
        return mapping

    rest = len(training_fingerprints)
    n_test = max(1, round(rest * ratios["test"]))
    n_validation = max(1, round(rest * ratios["validation"]))
    n_train = rest - n_test - n_validation
    if n_train < 1:
        n_train = 1
        n_validation = max(1, rest - n_train - n_test)

    for index, fingerprint in enumerate(training_fingerprints):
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
) -> dict[str, Any]:
    seeds = list(seeds)
    mapping = mapping or assign_splits(seeds)
    by_fingerprint: dict[str, str] = {}
    for seed in seeds:
        by_fingerprint[family_key(seed)] = mapping[seed.seed_id]
    counts: dict[str, int] = {"train": 0, "validation": 0, "test": 0, "eval": 0}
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
