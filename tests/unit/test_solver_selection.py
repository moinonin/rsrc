"""Tests for Rosolver's solver-selection surface and this repo's wiring.

The study in ``docs/SOLVER_SELECTION.md`` claims that Rosolver 0.6.0
classifies a problem across structure/convexity/differentiability and emits
an ordered solver recommendation. These tests pin that behaviour, and pin
the two actions this repository added so an agent can actually ask for it.

The point is not to re-test Rosolver's internals; it is to make the study's
dispatch table executable. If the library changes a recommendation, the
probe-turned-test fails and the document must be updated with it.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))


def test_the_canonical_dispatch_table_matches_the_study() -> None:
    """Nine structural cases and two ODE cases still classify as recorded."""
    from solver_selection_probe import run

    problems, odes, failures = run()
    assert not failures, "\n".join(failures)
    assert len(problems) == 9
    assert len(odes) == 2


def test_an_incompatible_solver_is_reported_not_omitted() -> None:
    """A non-convex QP must list OSQP as *incompatible*, not hide it.

    Absence and incompatibility are different signals. A dispatcher that
    only reads the "compatible" list would silently lose the fact that
    OSQP would produce a wrong answer here.
    """
    from rosolver.problem_structure import analyze_problem

    analysis = analyze_problem(
        {
            "variables": [{"name": "x"}, {"name": "y"}],
            "objective": {"sense": "minimize", "expression": "-x**2 - y**2"},
            "constraints": [{"expression": "x + y >= 1"}],
        }
    )
    verdicts = {r.solver: r.compatibility.value for r in analysis.solver_recommendations}
    assert verdicts["OSQP"] == "incompatible"
    assert verdicts["SCIP"] == "conditional"


def test_an_equation_system_is_never_an_optimisation_class() -> None:
    """No objective means `equation_system`, even when every equation is linear.

    This is the distinction the Section 1 Arrhenius work depends on: the
    calibration target is an equation system, not an NLP.
    """
    from rosolver.problem_structure import analyze_problem

    analysis = analyze_problem(
        {
            "variables": [{"name": "k", "role": "dependent"}],
            "parameters": [{"name": "A"}, {"name": "Ea"}, {"name": "T"}],
            "equations": [{"lhs": "k", "rhs": "A*exp(-Ea/T)"}],
        }
    )
    assert analysis.classification.problem_class.value == "equation_system"
    assert [r.solver for r in analysis.solver_recommendations] == ["SciPy"]


def test_stiffness_selects_the_implicit_integrator() -> None:
    """A 1000:1 Jacobian spectrum must recommend Radau/BDF and constrain dt."""
    from rosolver import ODESystem
    from rosolver.verify import analyze_stiffness

    report = analyze_stiffness(
        ODESystem({"y1": "-1000*y1 + y2", "y2": "-y2"}),
        {"y1": 1.0, "y2": 1.0},
    )
    assert report.is_stiff
    assert "Radau" in report.recommended_method
    assert report.max_stable_dts["euler"] < 0.01
    assert report.status.value == "Warning"


def test_the_adapter_exposes_both_selection_actions() -> None:
    from rsrc.adapters.rosolver import RosolverAdapter

    actions = set(RosolverAdapter().supported_actions())
    assert {"problem_classification", "expression_classification"} <= actions


def test_the_adapter_returns_solver_recommendations() -> None:
    """The action must surface the recommendation list, not just the class."""
    from rsrc.adapters.rosolver import RosolverAdapter

    envelope = RosolverAdapter().execute(
        "problem_classification",
        {
            "variables": [{"name": "x"}, {"name": "y"}],
            "objective": {"sense": "minimize", "expression": "x**2 + y**2"},
            "constraints": [{"expression": "x + y >= 1"}],
        },
    )
    assert envelope.ok
    assert envelope.result["classification"]["problem_class"] == "QP"
    solvers = {r["solver"] for r in envelope.result["solver_recommendations"]}
    assert {"HiGHS", "OSQP", "Clarabel"} <= solvers


def test_expression_classification_rejects_a_missing_variable_list() -> None:
    """The single-expression variant must fail loudly, not guess a scope."""
    from rsrc.adapters.rosolver import RosolverAdapter

    envelope = RosolverAdapter().execute(
        "expression_classification", {"expression": "x**2 + y"}
    )
    assert not envelope.ok
    assert envelope.status == "Failed"
    assert "variables" in (envelope.error or "")
