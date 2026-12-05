from __future__ import annotations

import json
from pathlib import Path

from rsrc.generators.factory import generate_batch
from rsrc.registry.loader import SeedRegistry

SEEDS = Path(__file__).resolve().parents[2] / "data" / "seeds"


def test_public_partition_never_exposes_ground_truth(tmp_path: Path) -> None:
    seeds = SeedRegistry(SEEDS).load_all()
    generate_batch(seeds, tmp_path, count_per_seed=1, global_seed=7)
    for path in (tmp_path / "public" / "problems").glob("*.json"):
        payload = json.loads(path.read_text())
        text = json.dumps(payload)
        assert "ground_truth" not in payload
        assert "true_parameters" not in text
        for variable in payload["variables"]:
            if variable.get("role") == "parameter":
                assert variable.get("true_value") is None

    for path in (tmp_path / "public" / "observations").glob("*.json"):
        payload = json.loads(path.read_text())
        assert "true_parameters" not in payload
        assert "equation" not in payload

    for path in (tmp_path / "evaluation" / "ground_truth").glob("*.json"):
        payload = json.loads(path.read_text())
        assert "true_parameters" in payload
        assert "equation" in payload
