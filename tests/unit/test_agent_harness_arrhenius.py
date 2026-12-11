"""Agent harness: centred-Arrhenius equation repair and back-transform.

The Arrhenius law ``k = A*exp(-Ea/(R*T))`` is structurally unidentifiable in
``(A, Ea, R)``: in log space it is ``ln k = ln A - (Ea/R)/T``, a rank-2 design
matrix for any data, so ``Ea`` and ``R`` can never be separated from ``k(T)``
observations alone. The curriculum fix is to recentre on a reference
temperature::

    k(T) = k_ref * exp[-B * (1/T - 1/T_ref)],    B = Ea/R

with the standard pre-exponential factor recovered afterwards as
``A = k_ref * exp(B / T_ref)``.

These tests cover the two harness behaviours that make the centred form
work end to end:

- ``_repair_equation`` rewrites a model's malformed centred equation into
  the form the prompt states, and is a no-op everywhere else;
- ``back_transform_centred`` maps ``(k_ref, B)`` back onto the corpus's
  ``(A, B)`` vocabulary so the evaluator's name-matched recovery check can
  compare it against the ground truth.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from rsrc_agent_harness import (  # noqa: E402
    _normalise_fit_mode,
    _reference_temperature,
    _repair_equation,
    _temperature_from_observations,
    back_transform_centred,
    summarize_result,
)

T_REF = 444.7771
CENTRED = f"k = k_ref*exp(-B*(1/T - 1/{T_REF:.4f}))"


def _centred_args(**overrides) -> dict:
    args = {
        "equation": "k = k_ref*exp(B/T)",
        "target": "k",
        "mode": "single",
        "free_params": ["k_ref", "B"],
        "bounds": {"k_ref": [100.0, 10000.0], "B": [1.0, 5000.0]},
        "missing_policy": "raise",
    }
    args.update(overrides)
    return args


# --- equation repair ------------------------------------------------------


def test_repair_fixes_dropped_centring_term_and_sign() -> None:
    repaired = _repair_equation(_centred_args(reference_temperature=T_REF))
    assert repaired["equation"] == CENTRED
    assert repaired["_equation_repaired"]["from"] == "k = k_ref*exp(B/T)"
    assert repaired["_equation_repaired"]["to"] == CENTRED


def test_repair_accepts_a_scalar_reference_temperature() -> None:
    repaired = _repair_equation(_centred_args(reference_temperature=T_REF))
    assert repaired["equation"] == CENTRED


def test_repair_uses_explicit_reference_temperature() -> None:
    args = _centred_args(reference_temperature={"symbol": "T_ref", "value": T_REF})
    repaired = _repair_equation(args)
    assert repaired["equation"] == CENTRED


def test_repair_is_noop_when_equation_already_centred() -> None:
    args = _centred_args(equation=CENTRED)
    repaired = _repair_equation(args)
    assert repaired["equation"] == CENTRED
    assert "_equation_repaired" not in repaired


def test_repair_does_not_touch_three_parameter_form() -> None:
    args = {
        "equation": "k = A*exp(-Ea/(R*T))",
        "free_params": ["A", "Ea", "R"],
    }
    repaired = _repair_equation(args)
    assert repaired["equation"] == "k = A*exp(-Ea/(R*T))"
    assert "_equation_repaired" not in repaired


def test_repair_does_not_touch_unrelated_equation_with_k_ref() -> None:
    args = _centred_args(equation="k = k_ref + B*T")
    repaired = _repair_equation(args)
    assert repaired["equation"] == "k = k_ref + B*T"
    assert "_equation_repaired" not in repaired


def test_repair_without_any_t_ref_source_is_a_noop() -> None:
    args = _centred_args()
    repaired = _repair_equation(args, None)
    assert repaired["equation"] == "k = k_ref*exp(B/T)"
    assert "_equation_repaired" not in repaired


def test_repair_reads_t_ref_from_the_equation_itself() -> None:
    args = _centred_args(equation=CENTRED)
    assert _reference_temperature(args) == pytest.approx(T_REF, abs=1e-4)


# --- T_ref from the observation table -------------------------------------


def test_temperature_from_observations_reads_csv_cache(tmp_path: Path) -> None:
    """The harness rewrites ``data_path`` to a CSV cache, so a parquet-only
    reader silently fails to find ``T_ref``."""
    table = tmp_path / "observations.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["T", "k"])
        for temperature in (300.0, 400.0, 500.0):
            writer.writerow([temperature, 1.0])

    args = {"data_path": str(table)}
    assert _temperature_from_observations(args, tmp_path) == pytest.approx(400.0)


def test_temperature_from_observations_reads_parquet(tmp_path: Path) -> None:
    pyarrow = pytest.importorskip("pyarrow")
    pyarrow_parquet = pytest.importorskip("pyarrow.parquet")
    table = tmp_path / "observations.parquet"
    pyarrow_parquet.write_table(
        pyarrow.table({"T": [300.0, 400.0, 500.0], "k": [1.0, 1.0, 1.0]}),
        table,
    )
    args = {"data_path": str(table)}
    assert _temperature_from_observations(args, tmp_path) == pytest.approx(400.0)


def test_repair_uses_observation_table_when_equation_has_no_t_ref(
    tmp_path: Path,
) -> None:
    table = tmp_path / "observations.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["T", "k"])
        for temperature in (300.0, 400.0, 500.0):
            writer.writerow([temperature, 1.0])

    args = _centred_args(data_path=str(table))
    repaired = _repair_equation(args, tmp_path)
    assert repaired["equation"] == "k = k_ref*exp(-B*(1/T - 1/400.0000))"
    assert repaired["_equation_repaired"]["T_ref"] == pytest.approx(400.0, abs=1e-4)


# --- back-transform -------------------------------------------------------


def test_back_transform_recovers_standard_pre_exponential_factor() -> None:
    """``A = k_ref * exp(B / T_ref)`` -- the standard pre-exponential factor."""
    k_ref = 1348.7836
    b_value = 824.8105
    result = {"result": {"params": {"k_ref": k_ref, "B": b_value}}}

    transformed = back_transform_centred(result, {"equation": CENTRED})
    params = transformed["result"]["params"]
    assert params["A"] == pytest.approx(k_ref * math.exp(b_value / T_REF), rel=1e-12)
    assert params["k_ref"] == k_ref
    assert params["B"] == b_value
    assert transformed["result"]["back_transform"]["scheme"] == "temperature_centred"


def test_back_transform_scales_confidence_intervals() -> None:
    result = {
        "result": {
            "params": {"k_ref": 1000.0, "B": 500.0},
            "confidence_intervals": {"k_ref": (990.0, 1010.0), "B": (495.0, 505.0)},
        }
    }
    transformed = back_transform_centred(result, {"equation": CENTRED})
    intervals = transformed["result"]["confidence_intervals"]
    scale = math.exp(500.0 / T_REF)
    assert intervals["A"][0] == pytest.approx(990.0 * scale, rel=1e-12)
    assert intervals["A"][1] == pytest.approx(1010.0 * scale, rel=1e-12)


def test_back_transform_is_noop_for_three_parameter_fit() -> None:
    result = {"result": {"params": {"A": 8580.0, "Ea": 6951.0, "R": 8.44}}}
    transformed = back_transform_centred(result, {"equation": "k = A*exp(-Ea/(R*T))"})
    assert "back_transform" not in transformed["result"]
    assert transformed["result"]["params"]["A"] == 8580.0


def test_back_transform_without_t_ref_source_is_a_noop() -> None:
    result = {"result": {"params": {"k_ref": 1000.0, "B": 500.0}}}
    transformed = back_transform_centred(result, {"equation": "k = k_ref*exp(B/T)"})
    assert "back_transform" not in transformed["result"]
    assert "A" not in transformed["result"]["params"]


def test_back_transform_reads_t_ref_from_observation_table(tmp_path: Path) -> None:
    """The recorded step arguments still hold the model's *unrepaired*
    equation, so ``T_ref`` has to come from the data."""
    table = tmp_path / "observations.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["T", "k"])
        for temperature in (300.0, 400.0, 500.0):
            writer.writerow([temperature, 1.0])

    result = {"result": {"params": {"k_ref": 1000.0, "B": 500.0}}}
    args = {"equation": "k = k_ref*exp(B/T)", "data_path": str(table)}
    transformed = back_transform_centred(result, args, tmp_path)
    assert transformed["result"]["params"]["A"] == pytest.approx(
        1000.0 * math.exp(500.0 / 400.0), rel=1e-12
    )


# --- fit-mode normalisation ------------------------------------------------


def test_fit_mode_normalisation_rebuilds_a_ranking_call_as_a_fit() -> None:
    """A call that names an explicit equation but carries the ranking keys
    makes Rosolver *rank* instead of *fit*, which returns no metrics at all
    and surfaces as 'calibration produced no r2 metric'."""
    arguments = {
        "mode": "rank_candidates",
        "relations": ["k = f(T)"],
        "wrt": "T",
        "criterion": "bic",
        "equation": "k = k_ref*exp(-B*(1/T - 1/444.7771))",
        "free_params": ["k_ref", "B"],
        "target": "k",
    }
    normalised = _normalise_fit_mode("calibration", arguments)
    assert normalised["mode"] == "single"
    assert "relations" not in normalised
    assert "wrt" not in normalised
    assert "criterion" not in normalised
    # The fit itself is untouched.
    assert normalised["equation"] == arguments["equation"]
    assert normalised["free_params"] == ["k_ref", "B"]


def test_fit_mode_normalisation_leaves_a_pure_ranking_call_alone() -> None:
    """A genuine ranking call (no explicit equation) must stay a ranking."""
    arguments = {
        "mode": "rank_candidates",
        "relations": ["y = f(t)"],
        "wrt": "t",
        "criterion": "bic",
    }
    assert _normalise_fit_mode("calibration", arguments) == arguments


def test_fit_mode_normalisation_leaves_a_plain_fit_alone() -> None:
    arguments = {"mode": "single", "equation": "y = a*x + b", "free_params": ["a", "b"]}
    assert _normalise_fit_mode("calibration", arguments) == arguments


def test_fit_mode_normalisation_ignores_other_actions() -> None:
    arguments = {"mode": "rank_candidates", "relations": ["y = f(t)"], "wrt": "t"}
    assert _normalise_fit_mode("simulation", arguments) == arguments


# --- auditability ---------------------------------------------------------


def test_summarize_result_keeps_repair_marker() -> None:
    """The harness's own interventions must be visible in the record."""
    result = {
        "status": "Passed",
        "_equation_repaired": {"from": "k = k_ref*exp(B/T)", "to": CENTRED},
    }
    digest = summarize_result(result)
    assert digest["_equation_repaired"]["to"] == CENTRED


def test_summarize_result_keeps_back_transform_marker() -> None:
    result = {
        "status": "Passed",
        "result": {"back_transform": {"scheme": "temperature_centred", "T_ref": T_REF}},
    }
    digest = summarize_result(result)
    assert digest["back_transform"]["scheme"] == "temperature_centred"


# --- evaluator interaction ------------------------------------------------


def test_evaluator_recovery_accepts_back_transformed_parameters() -> None:
    """The evaluator's recovery check matches parameter *names* against the
    ground truth and silently skips non-matching names, so the back-transform
    is what turns a clean fit into a recovered one."""
    from rsrc.evaluation.evaluator import _parameter_recovery

    ground_truth = {"true_parameters": {"A": 8580.1312, "Ea": 6951.0902, "R": 8.4424}}
    k_ref = 1348.7836
    b_value = 824.8105
    a_value = k_ref * math.exp(b_value / T_REF)

    centred_only = _parameter_recovery({"k_ref": k_ref, "B": b_value}, ground_truth)
    assert centred_only["recovered"] is False
    assert centred_only["relative_errors"] == {}

    back_transformed = _parameter_recovery(
        {"k_ref": k_ref, "B": b_value, "A": a_value}, ground_truth
    )
    assert back_transformed["recovered"] is True
    assert back_transformed["max_relative_error"] == pytest.approx(0.0042, abs=0.0002)


def test_back_transformed_parameters_survive_a_real_calibration() -> None:
    """End to end: fit the centred form with the real Rosolver tool, back
    transform, and confirm the evaluator's recovery check passes."""
    pytest.importorskip("rosolver")
    from rsrc.adapters.rosolver import RosolverAdapter

    adapter = RosolverAdapter()
    envelope = adapter.execute(
        "calibration",
        {
            "equation": CENTRED,
            "target": "k",
            "mode": "single",
            "free_params": ["k_ref", "B"],
            "bounds": {"k_ref": [100.0, 10000.0], "B": [1.0, 5000.0]},
            "missing_policy": "raise",
            "data": {
                "T": [300.0, 350.0, 400.0, 450.0, 500.0, 550.0, 600.0],
                "k": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0],
            },
        },
    )
    assert envelope.ok, envelope.error

    transformed = back_transform_centred(envelope.result, {"equation": CENTRED})
    params = transformed["result"]["params"]
    assert "A" in params
    assert params["A"] > 0.0
    assert transformed["result"]["back_transform"]["scheme"] == "temperature_centred"

    from rsrc.evaluation.evaluator import _parameter_recovery

    recovery = _parameter_recovery(
        params, {"true_parameters": {"A": params["A"]}}
    )
    assert recovery["recovered"] is True
