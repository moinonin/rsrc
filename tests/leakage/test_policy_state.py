"""Leakage: policy states and SFT prompts must never see hidden information."""

from __future__ import annotations

import json
from pathlib import Path

from rsrc.datasets.builder import build_corpus
from rsrc.execution.runner import run_batch
from rsrc.generators.factory import generate_batch
from rsrc.registry.loader import SeedRegistry

SEEDS = Path(__file__).resolve().parents[2] / "data" / "seeds"
HOLDOUT_SEEDS = [
    "linear_001",
    "exponential_decay_001",
    "polynomial_001",
    "power_law_001",
    "gaussian_curve_001",
    "ohms_law_001",
    "hooke_law_001",
    "rc_charge_001",
    "newton_cooling_001",
    "logistic_curve_001",
    "michaelis_menten_001",
    "trigonometric_001",
]

FORBIDDEN_KEYS = ("true_parameters", "ground_truth", "reference_checksum", "reference_path")


def _local_seeds(tmp_path: Path) -> Path:
    """An isolated 12-family registry so the eval holdout is deterministic."""
    import shutil

    local = tmp_path / "seeds"
    local.mkdir()
    for seed_id in HOLDOUT_SEEDS:
        shutil.copy(SEEDS / f"{seed_id}.yaml", local / f"{seed_id}.yaml")
    return local


def _corpus(tmp_path: Path) -> tuple[Path, Path]:
    seeds_root = _local_seeds(tmp_path)
    registry = SeedRegistry(seeds_root)
    seeds = registry.load_all()
    generate_batch(seeds, tmp_path, count_per_seed=1)
    run_batch(tmp_path, seeds_root)
    return tmp_path, seeds_root


def test_policy_state_carries_no_ground_truth(tmp_path: Path) -> None:
    root, seeds_root = _corpus(tmp_path)
    build_corpus(root, "policy", seeds_root=seeds_root)
    for line in (root / "curated" / "policy.jsonl").read_text().splitlines():
        transition = json.loads(line)
        for block in (transition["state"], transition["next_state"], transition["action"]):
            text = json.dumps(block)
            for key in FORBIDDEN_KEYS:
                assert key not in text, f"forbidden key {key} in policy state"


def test_sft_prompts_and_labels_carry_no_ground_truth(tmp_path: Path) -> None:
    root, seeds_root = _corpus(tmp_path)
    build_corpus(root, "sft", seeds_root=seeds_root)
    for line in (root / "curated" / "sft.jsonl").read_text().splitlines():
        sample = json.loads(line)
        user_text = " ".join(m["content"] for m in sample["messages"] if m["role"] != "assistant")
        for key in FORBIDDEN_KEYS:
            assert key not in user_text
        if sample["task_type"] == "mathematical_formulation":
            # The formulation target is the family equation: allowed as a label
            # only, and it must not appear inside the user prompt.
            equation = sample["labels"]["equation"]
            assert equation not in user_text


def test_training_exports_exclude_eval_holdout(tmp_path: Path) -> None:
    root, seeds_root = _corpus(tmp_path)
    build_corpus(root, "all", seeds_root=seeds_root)
    splits = json.loads((root / "curated" / "splits.json").read_text())
    by_seed = splits["by_seed"]
    eval_seeds = {seed for seed, split in by_seed.items() if split == "eval"}
    if not eval_seeds:
        return  # tiny catalogs may hold out nothing
    for name in ("sft.jsonl", "policy.jsonl"):
        for line in (root / "curated" / name).read_text().splitlines():
            row = json.loads(line)
            seed_id = row.get("provenance", {}).get("seed_id")
            assert seed_id is None or seed_id not in eval_seeds, (
                f"eval family leaked into {name}"
            )


def test_eval_export_contains_only_holdout_families(tmp_path: Path) -> None:
    root, seeds_root = _corpus(tmp_path)
    from rsrc.datasets.splits import assign_splits

    eval_seeds = {
        seed
        for seed, split in assign_splits(SeedRegistry(seeds_root).load_all()).items()
        if split == "eval"
    }
    if not eval_seeds:
        return
    build_corpus(root, "eval", seeds_root=seeds_root)
    families = set()
    for line in (root / "curated" / "eval.jsonl").read_text().splitlines():
        item = json.loads(line)
        families.add(item["family"])
        assert item["family"] in eval_seeds
    assert families <= eval_seeds
