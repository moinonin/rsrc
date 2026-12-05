from __future__ import annotations

import json
from pathlib import Path

from rsrc.datasets.builder import build_corpus
from rsrc.execution.runner import run_batch
from rsrc.generators.factory import generate_batch
from rsrc.registry.loader import SeedRegistry
from rsrc.schemas.models import PolicyTransition, SFTRecord

SEEDS = Path(__file__).resolve().parents[2] / "data" / "seeds"


def _corpus(tmp_path: Path) -> Path:
    registry = SeedRegistry(SEEDS)
    seeds = [registry.load("linear_001"), registry.load("damped_oscillator_001")]
    generate_batch(seeds, tmp_path, count_per_seed=1)
    run_batch(tmp_path, SEEDS)
    return tmp_path


def test_sft_and_policy_counts_and_schemas(tmp_path: Path) -> None:
    root = _corpus(tmp_path)
    results = build_corpus(root, "all")
    assert {result.target for result in results} == {"sft", "policy"}

    sft = [json.loads(line) for line in (root / "curated" / "sft.jsonl").read_text().splitlines()]
    policy = [
        json.loads(line) for line in (root / "curated" / "policy.jsonl").read_text().splitlines()
    ]
    assert len(sft) >= 10
    assert len(policy) >= 6
    for row in sft:
        SFTRecord.model_validate(row)
    for row in policy:
        PolicyTransition.model_validate(row)

    task_types = {row["task_type"] for row in sft}
    assert {"problem_interpretation", "mathematical_formulation", "scientific_reporting"} <= task_types
    assert sum(1 for row in policy if row["terminal"]) == 2


def test_policy_state_has_no_ground_truth(tmp_path: Path) -> None:
    root = _corpus(tmp_path)
    build_corpus(root, "policy")
    for line in (root / "curated" / "policy.jsonl").read_text().splitlines():
        transition = json.loads(line)
        state = json.dumps(transition["state"])
        assert "true_parameters" not in state
        assert "ground_truth" not in state
        assert "evaluation/" not in state
        for variable in transition["state"]["problem"]["variables"]:
            assert variable.get("true_value") is None


def test_corpus_build_is_deterministic(tmp_path: Path) -> None:
    root = _corpus(tmp_path)
    build_corpus(root, "all", tmp_path / "first")
    build_corpus(root, "all", tmp_path / "second")
    for name in ("sft.jsonl", "policy.jsonl", "sft.manifest.json", "policy.manifest.json"):
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes()
