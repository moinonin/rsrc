from __future__ import annotations

import json
from pathlib import Path

import pytest
import rosolver

from rsrc.adapters.rosolver import CapabilityError, RosolverAdapter
from rsrc.execution.planner import plan_actions
from rsrc.execution.runner import run_batch
from rsrc.generators.factory import generate_batch
from rsrc.registry.loader import SeedRegistry

SEEDS = Path(__file__).resolve().parents[2] / "data" / "seeds"


@pytest.fixture(scope="module")
def registry() -> SeedRegistry:
    return SeedRegistry(SEEDS)


def test_capabilities_snapshot() -> None:
    adapter = RosolverAdapter()
    caps = adapter.capabilities()
    # The adapter must report whatever Rosolver is actually installed, not a
    # hardcoded release: the corpus was generated with 0.2.0 but the
    # solver-selection surface requires the 0.6 line, and a stale literal
    # turned a routine upgrade into a red build.
    assert caps["rosolver_version"] == rosolver.__version__
    for tool in (
        "rosolver_check_dimensions",
        "rosolver_calibrate",
        "rosolver_simulate",
        "rosolver_verify",
    ):
        assert tool in caps["tools"]


def test_unknown_action_raises_capability_error() -> None:
    with pytest.raises(CapabilityError):
        RosolverAdapter().execute("invented_action", {})


def test_dimensional_analysis_passes_for_linear_seed(registry: SeedRegistry, tmp_path: Path) -> None:
    seed = registry.load("linear_001")
    generate_batch([seed], tmp_path, count_per_seed=1)
    record = json.loads((tmp_path / "raw" / "experiments.jsonl").read_text().splitlines()[0])
    plan = plan_actions(seed, tmp_path / record["problem"]["observations_ref"])
    by_label = {action.label: action for action in plan}
    result = RosolverAdapter().execute(
        "dimensional_analysis", by_label["dimensional_analysis"].arguments
    )
    assert result.ok
    assert result.result["equation_check"]["consistent"] is True


def test_calibration_recovers_linear_parameters(registry: SeedRegistry, tmp_path: Path) -> None:
    seed = registry.load("linear_001")
    generate_batch([seed], tmp_path, count_per_seed=1)
    record = json.loads((tmp_path / "raw" / "experiments.jsonl").read_text().splitlines()[0])
    truth = json.loads((tmp_path / record["ground_truth_ref"]).read_text())
    plan = plan_actions(seed, tmp_path / record["problem"]["observations_ref"])
    by_label = {action.label: action for action in plan}
    result = RosolverAdapter().execute("calibration", by_label["calibration"].arguments)
    assert result.ok
    params = result.result["result"]["params"]
    assert params["a"] == pytest.approx(truth["true_parameters"]["a"], rel=0.02)
    assert params["b"] == pytest.approx(truth["true_parameters"]["b"], abs=0.1)


def test_ode_simulation_runs(registry: SeedRegistry, tmp_path: Path) -> None:
    seed = registry.load("damped_oscillator_001")
    generate_batch([seed], tmp_path, count_per_seed=1)
    record = json.loads((tmp_path / "raw" / "experiments.jsonl").read_text().splitlines()[0])
    plan = plan_actions(seed, tmp_path / record["problem"]["observations_ref"])
    by_label = {action.label: action for action in plan}
    result = RosolverAdapter().execute("simulation", by_label["simulation"].arguments)
    assert result.ok
    assert result.result["success"] is True
    assert result.result["states"]["x"]["n_points"] > 1


def test_trajectory_batch_is_public_and_complete(registry: SeedRegistry, tmp_path: Path) -> None:
    seeds = registry.load_all()
    generate_batch(seeds, tmp_path, count_per_seed=1)
    results = run_batch(tmp_path, SEEDS)
    assert len(results) == len(seeds)
    assert sum(result.actions for result in results) >= 4 * len(seeds)
    # A small number of honest tool failures is acceptable (e.g. families whose
    # parameter magnitudes defeat the solver's default initial guess); they
    # must be recorded as failures, never converted into successes.
    failed_actions = sum(result.failed for result in results)
    assert failed_actions <= max(1, len(seeds) // 10)
    for result in results:
        for event in result.events:
            if not event["ok"]:
                assert event["status"] in {"Failed", "Inconclusive", "Warning"}

    records = [
        json.loads(line) for line in (tmp_path / "raw" / "experiments.jsonl").read_text().splitlines()
    ]
    assert all(record["trajectory"] for record in records)
    for record in records:
        trajectory = tmp_path / record["trajectory"][0]["result_ref"].split("#")[0]
        text = trajectory.read_text()
        assert "true_parameters" not in text
        assert "evaluation/" not in text
        for line in text.splitlines():
            event = json.loads(line)
            assert event["tool"].startswith("rosolver_")
