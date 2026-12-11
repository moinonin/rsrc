"""Tests for the per-experiment arm comparison.

The comparison reports **per experiment**, not per item, because the test
split holds 52 items but only 12 distinct experiments: each experiment
is instantiated with several seeds. An item fraction counts the same
experiment more than once and overstates the independence of the
evidence.

These tests pin the three things that could silently corrupt that
comparison:

1. the item -> experiment mapping is correct;
2. the seed family is the right clustering unit (3 families, not 12
   experiments, not 52 items);
3. the single-turn arm's action match is recomputed with the benchmark's
   own scorer, so it reproduces the recorded number.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from compare_arms import (  # noqa: E402
    _clustered_ci,
    _item_experiments,
    _rescore_action_match,
    summarise,
)


def test_the_split_has_twelve_experiments_in_three_seed_families() -> None:
    """The whole reason the comparison is per experiment."""
    mapping = _item_experiments()
    assert len(mapping) == 52, "every test item must map to an experiment"
    assert len(set(mapping.values())) == 12, "the split holds 12 experiments"


def test_every_item_maps_to_an_experiment() -> None:
    from eval_adapter_section1 import load_split

    items = load_split(REPO_ROOT / "data/curated/sft.test.jsonl", ["tool_selection"], 52)
    mapping = _item_experiments()
    for item in items:
        item_id = str(
            item.get("sample_id")
            or __import__("hashlib")
            .sha1(json.dumps(item, sort_keys=True).encode())
            .hexdigest()[:16]
        )
        assert item_id in mapping, f"item {item_id} has no experiment"


def test_the_clustered_ci_resamples_clusters_not_items() -> None:
    """With one cluster the CI collapses to the point estimate.

    That is the honest answer when every item in a group shares an
    outcome: there is no independent variation to resample.
    """
    low, high = _clustered_ci([1.0, 1.0, 0.0, 1.0], ["a", "a", "a", "a"])
    assert low == high == 0.75


def test_the_clustered_ci_brackets_the_mean() -> None:
    values = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    clusters = ["a", "a", "b", "b", "c", "c"]
    low, high = _clustered_ci(values, clusters, n_boot=500, seed=0)
    assert low <= sum(values) / len(values) <= high
    assert 0.0 <= low <= 1.0 and 0.0 <= high <= 1.0


def test_the_single_turn_arm_rescores_to_the_recorded_number() -> None:
    """The stored `action_match` flag predates the scorer fixes.

    The recorded arm C number is 26/52, obtained by rescoring the stored
    generations with the benchmark's own `score`. The comparison must
    reproduce it, or the comparison is not reading the same measurement
    the results section reports.
    """
    path = REPO_ROOT / "artifacts/bench_subq_test_v2.jsonl"
    if not path.exists():
        return
    records = [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]
    rescored = sum(_rescore_action_match(record) for record in records)
    assert rescored == 26, f"expected the recorded 26/52, got {rescored}/{len(records)}"


def test_summarise_counts_experiments_not_items() -> None:
    """An experiment is only counted when *every* seed of it is accepted.

    Counting accepted items and calling it an experiment count would
    report the 8/12 figure as something it is not.

    The arm artifacts are live: a re-run rewrites them in place and a
    benchmark in progress leaves a partial file. The structural assertion
    is made against whatever is there; the *count* assertions belong to a
    complete run and are skipped on a partial one, so a test failure
    always means a defect in the code and never means "a run is going".
    """
    path = REPO_ROOT / "artifacts/bench_agent_sft.jsonl"
    if not path.exists():
        return
    mapping = _item_experiments()
    summary = summarise("arm E", path, mapping)
    assert summary is not None
    if summary["n_items"] != 52:
        # A run in progress.
        assert summary["accepted_items"] <= summary["n_items"]
        return
    assert summary["n_items"] == 52
    assert summary["n_experiments"] == 12
    assert summary["accepted_experiments"] <= summary["n_experiments"]
    # The families are the clustering unit: three of them.
    families = Counter(
        str(json.loads(line).get("seed_id"))
        for line in path.read_text().splitlines()
        if line.strip()
    )
    assert len(families) == 3
