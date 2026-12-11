"""Independent evaluation of recorded experiments against ground truth.

The evaluator reads the canonical experiment record, its public trajectory
events, and the isolated ground-truth file. It never influences the discovery
path: it runs after the trajectory is recorded and only produces scoring
evidence (calibration quality, parameter recovery, extrapolation error,
physical validity) plus a decision with an explicit reason.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import sympy as sp

from rsrc.expression import ExpressionError, parse_expression

EVALUATION_VERSION = "1.0.0"
MIN_R_SQUARED = 0.90
MAX_PARAMETER_RELATIVE_ERROR = 0.25


class EvaluationError(RuntimeError):
    pass


def evaluate_experiment(
    record: dict[str, Any],
    events: list[dict[str, Any]],
    ground_truth: dict[str, Any],
    data_root: Path | str,
) -> dict[str, Any]:
    """Score one experiment. Returns the EvaluationReport payload (dict)."""
    calibration = _calibration_event(events)
    dims_consistent = _dimensional_consistency(events)

    calibration_block: dict[str, Any] = {}
    recovery_block: dict[str, Any] = {}
    generalization_block: dict[str, Any] = {}
    uncertainty_block: dict[str, Any] = {}
    physical_block: dict[str, Any] = {"dimensionally_consistent": dims_consistent}

    if calibration is not None:
        result = (calibration.get("result") or {}).get("result") or {}
        metrics = (calibration.get("result") or {}).get("metadata", {}).get("metrics") or {}
        calibration_block = {
            "r2": _as_float(metrics.get("r2", result.get("r2"))),
            "rmse": _as_float(metrics.get("rmse", result.get("rmse"))),
            "mae": _as_float(metrics.get("mae", result.get("mae"))),
            "bic": _as_float(result.get("bic", metrics.get("bic"))),
            "converged": bool(result.get("converged", True)),
            "n_observations": _as_float(result.get("n_obs")),
        }
        intervals = result.get("confidence_intervals") or {}
        estimates = {
            name: float((low + high) / 2.0) for name, (low, high) in _pairs(intervals).items()
        }
        half_widths = {
            name: float((high - low) / 2.0) for name, (low, high) in _pairs(intervals).items()
        }
        recovery_block = _parameter_recovery(estimates, ground_truth)
        uncertainty_block = {
            "parameter_intervals": intervals,
            "half_widths": half_widths,
            "identifiable": "identifiability_warning"
            not in str(result.get("admissibility_tier", "")),
            "identifiability": result.get("identifiability", {}),
        }
        generalization_block = _extrapolation_error(
            record, ground_truth, result.get("calibrated_equation"), data_root
        )
        recovery_block["structural_match"] = _structural_match(
            record, result.get("calibrated_equation")
        )
    else:
        simulation = next(
            (event for event in events if event.get("label", "").startswith("simulation")),
            None,
        )
        if simulation is not None:
            result = simulation.get("result") or {}
            calibration_block["simulation_success"] = bool(result.get("success", False))
        recovery_block = {
            "structural_match": None,
            "mode": "structure_given_no_calibration",
        }

    decision, reason = _decide(
        events,
        calibration_block,
        recovery_block,
        uncertainty_block,
        physical_block,
        bool(calibration is not None),
    )
    return {
        "evaluation_version": EVALUATION_VERSION,
        "equation_recovery": recovery_block,
        "calibration": calibration_block,
        "physical_validation": physical_block,
        "generalization": generalization_block,
        "uncertainty": uncertainty_block,
        "decision": {"decision": decision, "reason": reason},
    }


def _calibration_event(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The calibration that the trajectory's final state rests on.

    A trajectory may contain more than one calibration event:

    - a canonical corpus trajectory runs ``calibration`` and then
      ``rank_candidates`` (which uses the same tool but produces a ranking
      rather than a fit);
    - a re-planning trajectory may run ``calibration`` again after an
      identifiability warning, and the repaired fit supersedes the original.

    The event that carries the evidence is therefore the **last successful
    calibration that actually reports a fit** (an ``r2``). Falling back to
    the last successful calibration when none reports a fit preserves the
    original behaviour for trajectories that only fail.
    """
    candidates = [
        event
        for event in events
        if event.get("label") in {"calibration", "rank_candidates"} and event.get("ok")
    ]
    if not candidates:
        return None

    def reports_a_fit(event: dict[str, Any]) -> bool:
        result = event.get("result")
        if not isinstance(result, dict):
            return False
        inner = result.get("result")
        if not isinstance(inner, dict):
            inner = {}
        metadata = result.get("metadata")
        metrics = metadata.get("metrics") if isinstance(metadata, dict) else None
        if not isinstance(metrics, dict):
            metrics = {}
        return inner.get("r2") is not None or metrics.get("r2") is not None

    fitting = [event for event in candidates if reports_a_fit(event)]
    if fitting:
        return fitting[-1]
    return candidates[-1]


def _dimensional_consistency(events: list[dict[str, Any]]) -> bool | None:
    verdicts: list[bool] = []
    for event in events:
        if event.get("action") != "dimensional_analysis" or not event.get("ok"):
            continue
        check = (event.get("result") or {}).get("equation_check")
        if isinstance(check, dict):
            verdicts.append(bool(check.get("consistent")))
    if not verdicts:
        return None
    return all(verdicts)


def _pairs(intervals: dict[str, Any]) -> dict[str, tuple[float, float]]:
    pairs: dict[str, tuple[float, float]] = {}
    for name, value in intervals.items():
        if isinstance(value, (list, tuple)) and len(value) == 2:
            pairs[str(name)] = (float(value[0]), float(value[1]))
    return pairs


def _parameter_recovery(
    estimates: dict[str, float], ground_truth: dict[str, Any]
) -> dict[str, Any]:
    true_parameters = ground_truth.get("true_parameters") or {}
    errors: dict[str, float] = {}
    for name, estimate in estimates.items():
        if name not in true_parameters:
            continue
        truth = float(true_parameters[name])
        denominator = max(abs(truth), 1e-12)
        errors[name] = abs(estimate - truth) / denominator
    return {
        "estimated_parameters": estimates,
        "relative_errors": {name: round(value, 12) for name, value in sorted(errors.items())},
        "max_relative_error": round(max(errors.values()), 12) if errors else None,
        "recovered": bool(errors)
        and all(value <= MAX_PARAMETER_RELATIVE_ERROR for value in errors.values()),
    }


def _structural_match(record: dict[str, Any], calibrated_equation: Any) -> bool | None:
    """The calibration fits the declared family form; verify the output is
    consistent with the declared dependent variable."""
    if not calibrated_equation:
        return None
    text = str(calibrated_equation)
    match = re.fullmatch(r"Eq\(([^,]+),\s*(.+)\)", text.strip())
    if match:
        dependent, _rhs = match.group(1).strip(), match.group(2).strip()
        declared = str(record["problem"]["variables"][-1]["symbol"])
        declared = str(
            next(
                (
                    variable.get("symbol", variable["name"])
                    for variable in record["problem"]["variables"]
                    if variable.get("role") == "dependent"
                ),
                declared,
            )
        )
        return dependent == declared
    return "=" in text


def _extrapolation_error(
    record: dict[str, Any],
    ground_truth: dict[str, Any],
    calibrated_equation: Any,
    data_root: Path | str,
) -> dict[str, Any]:
    """Relative error of the calibrated law beyond the observed range."""
    if not calibrated_equation:
        return {}
    match = re.fullmatch(r"Eq\(([^,]+),\s*(.+)\)", str(calibrated_equation).strip())
    if not match:
        return {}
    rhs_text = match.group(2).strip()
    reference_path = data_root and Path(data_root) / str(
        ground_truth.get("reference_path", "")
    )
    if reference_path is None or not Path(reference_path).exists():
        return {}
    table = pq.read_table(reference_path).to_pydict()
    independent = next(
        (
            variable["name"]
            for variable in record["problem"]["variables"]
            if variable.get("role") == "independent"
        ),
        None,
    )
    if independent is None or independent not in table:
        return {}
    values = [float(v) for v in table[independent]]
    x_max = max(values)
    x_min = min(values)
    point = x_max + 0.2 * (x_max - x_min)

    symbols = [
        str(variable.get("symbol", variable["name"]))
        for variable in record["problem"]["variables"]
    ]
    try:
        calibrated = parse_expression(rhs_text, symbols)
        truth = parse_expression(
            str(ground_truth["equation"]).split("=", 1)[-1].strip(), symbols
        )
    except ExpressionError:
        return {}
    true_parameters = ground_truth.get("true_parameters") or {}
    truth = truth.subs(
        {sym: float(true_parameters[str(sym)]) for sym in list(truth.free_symbols) if str(sym) in true_parameters}
    )
    independent_symbol = sp.Symbol(
        str(
            next(
                (
                    variable.get("symbol", variable["name"])
                    for variable in record["problem"]["variables"]
                    if variable.get("role") == "independent"
                ),
                independent,
            )
        ),
        real=True,
    )
    try:
        prediction = float(calibrated.subs(independent_symbol, point).evalf())
        expected = float(truth.subs(independent_symbol, point).evalf())
    except (TypeError, ValueError):
        return {}
    if expected == expected and prediction == prediction and expected != 0:
        return {
            "extrapolation_point": point,
            "predicted": prediction,
            "expected": expected,
            "relative_error": round(abs(prediction - expected) / abs(expected), 12),
        }
    return {}


def _decide(
    events: list[dict[str, Any]],
    calibration: dict[str, Any],
    recovery: dict[str, Any],
    uncertainty: dict[str, Any],
    physical: dict[str, Any],
    has_calibration: bool,
) -> tuple[str, str]:
    if has_calibration:
        r2 = calibration.get("r2")
        converged = calibration.get("converged", True)
        identifiable = uncertainty.get("identifiable", True)
        dims_ok = physical.get("dimensionally_consistent") is not False
        if r2 is None:
            return "inconclusive", "calibration produced no r2 metric"
        if not converged:
            return "rejected", "calibration did not converge"
        if physical.get("dimensionally_consistent") is False:
            return "rejected", "dimensional analysis reported an inconsistent equation"
        if float(r2) < MIN_R_SQUARED:
            return "rejected", f"calibration r2 {r2:.4g} below {MIN_R_SQUARED}"
        if not identifiable:
            return (
                "inconclusive",
                "good fit but parameters are not jointly identifiable; "
                "do not present the fit as a recovered law",
            )
        if recovery.get("recovered") is False:
            return (
                "inconclusive",
                "fit is strong but at least one parameter deviates from the "
                "verification reference beyond tolerance",
            )
        if not dims_ok:
            return "inconclusive", "no dimensional evidence recorded"
        return "accepted", "calibration converged with strong fit, identifiable parameters, and consistent dimensions"

    failed = [event for event in events if not event.get("ok")]
    simulation = next(
        (event for event in events if event.get("label", "").startswith("simulation")),
        None,
    )
    simulation_ok = simulation is not None and bool(
        (simulation.get("result") or {}).get("success", simulation.get("ok", False))
    )
    if failed:
        return (
            "inconclusive",
            f"{len(failed)} action(s) failed; failures are recorded, not converted into successes",
        )
    if simulation is not None and not simulation_ok:
        return "rejected", "simulation did not succeed"

    # Without a calibration there must still be *positive* evidence. An
    # empty trajectory -- or one whose actions all failed -- is not
    # evidence of anything, and must not be graded as a success. This
    # case is reachable: a run whose very first generation is unparseable
    # produces zero events, and the fall-through used to return
    # "accepted" with the reason "simulation and verification evidence
    # only" while no simulation or verification had run.
    if not events:
        return (
            "inconclusive",
            "no successful action was executed; there is no evidence to accept",
        )
    if not simulation_ok:
        return (
            "inconclusive",
            "no calibration and no successful simulation; parameter recovery "
            "was not exercised",
        )
    return (
        "accepted",
        "simulation and verification evidence only; parameter recovery was not exercised",
    )


def _as_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def evaluate_batch(
    data_root: Path | str,
    *,
    experiment_ids: list[str] | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Evaluate every recorded experiment and persist the evaluation evidence."""
    from rsrc.storage.io import read_jsonl, upsert_jsonl, write_json

    root = Path(data_root)
    records = read_jsonl(root / "raw" / "experiments.jsonl")
    if experiment_ids is not None:
        wanted = set(experiment_ids)
        records = [record for record in records if record["experiment_id"] in wanted]
    if limit is not None:
        records = records[:limit]
    evaluated = 0
    decisions: dict[str, int] = {"accepted": 0, "rejected": 0, "inconclusive": 0}
    unevaluated: list[str] = []
    r2_values: list[float] = []
    for record in records:
        trajectory = record.get("trajectory") or []
        if not trajectory:
            unevaluated.append(str(record["experiment_id"]))
            continue
        events_ref = str(trajectory[0]["result_ref"]).split("#")[0]
        events_path = root / events_ref
        ground_truth_path = root / str(record["ground_truth_ref"])
        if not events_path.exists() or not ground_truth_path.exists():
            unevaluated.append(str(record["experiment_id"]))
            continue
        events = [
            json.loads(line) for line in events_path.read_text().splitlines() if line.strip()
        ]
        ground_truth = json.loads(ground_truth_path.read_text())
        evaluation = evaluate_experiment(record, events, ground_truth, root)
        decision = str(evaluation["decision"]["decision"])
        decisions[decision] = decisions.get(decision, 0) + 1
        r2 = evaluation["calibration"].get("r2")
        if r2 is not None:
            r2_values.append(float(r2))
        write_json(root / "evaluation" / "metrics" / f"{record['experiment_id']}.json", evaluation)
        updated = dict(record)
        updated["evaluation"] = evaluation
        upsert_jsonl(root / "raw" / "experiments.jsonl", updated, key="experiment_id")
        evaluated += 1
    return {
        "evaluation_version": EVALUATION_VERSION,
        "evaluated": evaluated,
        "unevaluated": len(unevaluated),
        "decisions": dict(sorted(decisions.items())),
        "mean_calibration_r2": round(sum(r2_values) / len(r2_values), 12)
        if r2_values
        else None,
    }
