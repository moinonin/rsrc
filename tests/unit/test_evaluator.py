"""Evaluator: parameter recovery, extrapolation, and honest decisions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rsrc.evaluation.evaluator import _calibration_event, evaluate_batch, evaluate_experiment
from rsrc.execution.runner import run_batch
from rsrc.generators.factory import generate_batch
from rsrc.registry.loader import SeedRegistry

SEEDS = Path(__file__).resolve().parents[2] / "data" / "seeds"


def _one_experiment(
    tmp_path: Path, seed_id: str = "linear_001"
) -> tuple[dict, list[dict], dict]:
    registry = SeedRegistry(SEEDS)
    generate_batch([registry.load(seed_id)], tmp_path, count_per_seed=1)
    run_batch(tmp_path, SEEDS)
    record = json.loads((tmp_path / "raw" / "experiments.jsonl").read_text().splitlines()[0])
    events_ref = record["trajectory"][0]["result_ref"].split("#")[0]
    events = [
        json.loads(line)
        for line in (tmp_path / events_ref).read_text().splitlines()
        if line.strip()
    ]
    ground_truth = json.loads((tmp_path / record["ground_truth_ref"]).read_text())
    return record, events, ground_truth


def test_evaluator_accepts_clean_linear_experiment(tmp_path: Path) -> None:
    record, events, ground_truth = _one_experiment(tmp_path)
    evaluation = evaluate_experiment(record, events, ground_truth, tmp_path)
    assert evaluation["decision"]["decision"] == "accepted"
    assert evaluation["calibration"]["r2"] is not None and evaluation["calibration"]["r2"] > 0.99
    assert evaluation["uncertainty"]["identifiable"]
    assert evaluation["generalization"].get("relative_error") is not None


def test_evaluator_flags_unidentifiable_fits(tmp_path: Path) -> None:
    # fluid_drag has rho*Cd*A collinear by construction: the fit is strong but
    # the parameters are not identifiable, which must not be called recovery.
    record, events, ground_truth = _one_experiment(tmp_path, "fluid_drag_001")
    evaluation = evaluate_experiment(record, events, ground_truth, tmp_path)
    assert evaluation["decision"]["decision"] in {"inconclusive", "rejected"}
    assert "identifiable" in evaluation["decision"]["reason"] or evaluation["decision"][
        "decision"
    ] == "rejected"


def test_evaluate_batch_writes_metrics_and_summary(tmp_path: Path) -> None:
    record, _, _ = _one_experiment(tmp_path)
    summary = evaluate_batch(tmp_path)
    assert summary["evaluated"] == 1
    metrics_path = tmp_path / "evaluation" / "metrics" / f"{record['experiment_id']}.json"
    assert metrics_path.exists()
    stored = json.loads(metrics_path.read_text())
    assert stored["evaluation_version"] == "1.0.0"
    updated = json.loads((tmp_path / "raw" / "experiments.jsonl").read_text().splitlines()[0])
    assert updated["evaluation"]["decision"]["decision"] in {"accepted", "rejected", "inconclusive"}


def test_evaluator_uses_numpy_reference_for_odes(tmp_path: Path) -> None:
    record, events, ground_truth = _one_experiment(tmp_path, "exponential_decay_001")
    evaluation = evaluate_experiment(record, events, ground_truth, tmp_path)
    # Explicit law with calibration: strong fit plus parameter recovery.
    assert evaluation["decision"]["decision"] == "accepted"
    assert evaluation["equation_recovery"]["structural_match"] is True
    assert np.isfinite(evaluation["calibration"]["r2"])


def test_calibration_event_prefers_the_last_fitting_calibration() -> None:
    """A re-planning trajectory may run calibration twice; the repaired fit
    supersedes the original. A later `rank_candidates` event (same tool, but a
    ranking rather than a fit) must not displace the fit that carries the
    evidence."""

    def event(label: str, r2: float | None, ok: bool = True) -> dict:
        inner = {"r2": r2} if r2 is not None else {}
        return {
            "label": label,
            "action": label,
            "ok": ok,
            "status": "Passed" if ok else "Failed",
            "result": {"result": inner},
        }

    # Canonical corpus shape: calibration (with a fit), then rank_candidates.
    canonical = [event("calibration", 0.9999), event("rank_candidates", None)]
    assert _calibration_event(canonical)["label"] == "calibration"

    # Re-planning shape: a broken fit, then a repaired one.
    replanned = [event("calibration", 0.9999), event("calibration", 0.9991)]
    assert _calibration_event(replanned) is replanned[1]

    # A failed calibration is not evidence.
    failed = [event("calibration", 0.9, ok=False)]
    assert _calibration_event(failed) is None


def test_an_empty_trajectory_is_not_accepted(tmp_path: Path) -> None:
    """Zero executed actions is not evidence of anything.

    The no-calibration branch used to fall through to "accepted" with
    the reason "simulation and verification evidence only" even when no
    simulation and no verification had run. A run whose first
    generation is unparseable produces exactly this empty trajectory, so
    it graded as a verified success.
    """
    record, _, ground_truth = _one_experiment(tmp_path)
    evaluation = evaluate_experiment(record, [], ground_truth, tmp_path)
    assert evaluation["decision"]["decision"] == "inconclusive"
    assert "no successful action" in evaluation["decision"]["reason"]


def test_a_trajectory_without_a_simulation_is_not_accepted(tmp_path: Path) -> None:
    """Actions that ran, but none of them a simulation, are not a success.

    The trajectory may have succeeded at its dimensional analysis, but
    the no-calibration branch is about simulation evidence, and without
    it there is nothing to accept.
    """
    record, _, ground_truth = _one_experiment(tmp_path)
    events = [
        {
            "label": "dimensional_analysis",
            "action": "dimensional_analysis",
            "ok": True,
            "status": "Passed",
            "result": {"result": {"dimensionally_consistent": True}},
        }
    ]
    evaluation = evaluate_experiment(record, events, ground_truth, tmp_path)
    assert evaluation["decision"]["decision"] == "inconclusive"
    assert "no successful simulation" in evaluation["decision"]["reason"]
