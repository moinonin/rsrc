from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from rsrc.expression import ExpressionError, UnitError, parse_expression, validate_unit
from rsrc.registry.loader import SeedRegistry
from rsrc.schemas.models import GenerationSpec, SeedSpec, export_json_schemas

SEEDS = Path(__file__).resolve().parents[2] / "data" / "seeds"


def test_all_launch_seeds_validate() -> None:
    seeds = SeedRegistry(SEEDS).load_all()
    ids = {seed.seed_id for seed in seeds}
    assert {
        "linear_001",
        "polynomial_001",
        "exponential_decay_001",
        "rational_saturation_001",
        "damped_oscillator_001",
    } <= ids
    assert len(seeds) >= 30
    assert len({seed.domain for seed in seeds}) >= 10


def test_seed_rejects_unknown_field() -> None:
    registry = SeedRegistry(SEEDS)
    data = registry.load("linear_001").model_dump(mode="json")
    data["unexpected"] = True
    with pytest.raises(ValidationError):
        SeedSpec.model_validate(data)


def test_seed_rejects_unsafe_expression() -> None:
    registry = SeedRegistry(SEEDS)
    data = registry.load("linear_001").model_dump(mode="json")
    data["system"]["expression"] = "__import__('os').system('id') + x"
    with pytest.raises((ValidationError, ExpressionError, ValueError)):
        SeedSpec.model_validate(data)
        parse_expression(data["system"]["expression"], ["x", "a", "b", "y"])


def test_unit_validation() -> None:
    assert validate_unit("kg/m^3") == "kg/m^3"
    assert validate_unit("N/m") == "N/m"
    assert validate_unit("1") == "1"
    with pytest.raises(UnitError):
        validate_unit("furlongs/fortnight")


def test_generation_spec_bounds() -> None:
    with pytest.raises(ValidationError):
        GenerationSpec(sample_count=1)
    with pytest.raises(ValidationError):
        GenerationSpec(missing_rate=1.5)


def test_export_schemas(tmp_path: Path) -> None:
    written = export_json_schemas(tmp_path)
    names = {Path(path).name for path in written}
    assert {"seed.schema.json", "experiment.schema.json", "policy.schema.json"} <= names
    assert all((tmp_path / name).read_text().startswith("{") for name in names)
