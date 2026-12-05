from __future__ import annotations

import json
from pathlib import Path

from rsrc.generators.factory import generate_batch
from rsrc.generators.scenarios import matrix_overrides, scenario_overrides
from rsrc.registry.loader import SeedRegistry

SEEDS = Path(__file__).resolve().parents[2] / "data" / "seeds"
CONFIG = Path(__file__).resolve().parents[2] / "configs" / "generation.yaml"


def test_scenario_overrides_set_scenario() -> None:
    overrides = scenario_overrides("missing", CONFIG)
    assert overrides["scenario"] == "missing"
    assert overrides["missing_rate"] > 0


def test_standard_matrix_is_distinct() -> None:
    overrides = matrix_overrides("standard", CONFIG)
    assert len(overrides) == 6
    assert len({item["scenario"] for item in overrides}) == 6


def test_matrix_generates_distinct_experiments(tmp_path: Path) -> None:
    seed = SeedRegistry(SEEDS).load("linear_001")
    for overrides in matrix_overrides("smoke", CONFIG) + matrix_overrides("stress", CONFIG)[:1]:
        generate_batch([seed], tmp_path, count_per_seed=1, generation_overrides=overrides)
    records = [
        json.loads(line) for line in (tmp_path / "raw" / "experiments.jsonl").read_text().splitlines()
    ]
    assert len(records) == 2
    assert len({record["experiment_id"] for record in records}) == 2
    assert {record["metadata"]["scenario"] for record in records} == {"baseline", "noise_high"}
