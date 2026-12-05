"""Generation scenario matrix loaded from ``configs/generation.yaml``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

MATRICES: dict[str, list[str]] = {
    "smoke": ["baseline"],
    "standard": [
        "baseline",
        "noise_low",
        "noise_moderate",
        "missing",
        "outliers",
        "hard",
    ],
    "stress": ["noise_high", "missing", "outliers", "hard"],
}


class ScenarioError(ValueError):
    pass


def load_scenarios(config_path: Path | str = "configs/generation.yaml") -> dict[str, dict[str, Any]]:
    path = Path(config_path)
    if not path.exists():
        raise ScenarioError(f"generation config not found: {path}")
    payload = yaml.safe_load(path.read_text())
    scenarios = payload.get("scenarios") if isinstance(payload, dict) else None
    if not isinstance(scenarios, dict) or not scenarios:
        raise ScenarioError(f"no scenarios defined in {path}")
    return {str(name): dict(spec or {}) for name, spec in scenarios.items()}


def scenario_overrides(name: str, config_path: Path | str = "configs/generation.yaml") -> dict[str, Any]:
    scenarios = load_scenarios(config_path)
    if name not in scenarios:
        raise ScenarioError(f"unknown scenario {name!r}; available: {sorted(scenarios)}")
    overrides = dict(scenarios[name])
    overrides.pop("description", None)
    overrides["scenario"] = name
    return overrides


def matrix_overrides(
    matrix: str,
    config_path: Path | str = "configs/generation.yaml",
) -> list[dict[str, Any]]:
    if matrix not in MATRICES:
        raise ScenarioError(f"unknown matrix {matrix!r}; available: {sorted(MATRICES)}")
    return [scenario_overrides(name, config_path) for name in MATRICES[matrix]]
