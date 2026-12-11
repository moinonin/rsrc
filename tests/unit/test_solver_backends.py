"""Tests for the solver backend registry and dispatch join.

Rosolver recommends solver families; this repository owns the environment,
so it owns availability and installation. These tests pin the join rule and
make sure an *incompatible* recommendation can never be dispatched, even
when it is the only backend installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "src",):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from rosolver.problem_structure import analyze_problem  # noqa: E402

from rsrc.adapters.solvers import (  # noqa: E402
    SOLVER_BACKENDS,
    install_command,
    probe_all,
    select_solver,
)


def _lp():
    return analyze_problem(
        {
            "variables": [{"name": "x"}, {"name": "y"}],
            "objective": {"sense": "minimize", "expression": "3*x + 2*y"},
            "constraints": [{"expression": "x + y >= 4"}],
        }
    )


def _concave_qp():
    return analyze_problem(
        {
            "variables": [{"name": "x"}, {"name": "y"}],
            "objective": {"sense": "minimize", "expression": "-x**2 - y**2"},
            "constraints": [{"expression": "x + y >= 1"}],
        }
    )


def _nonconvex_nlp():
    return analyze_problem(
        {
            "variables": [{"name": "x"}, {"name": "y"}],
            "objective": {"sense": "minimize", "expression": "exp(x) + sin(y)"},
            "constraints": [{"expression": "x*y >= 1"}],
        }
    )


def test_every_recommendable_solver_has_a_backend() -> None:
    """A name Rosolver emits must be installable and detectable here."""
    cases = [
        _lp(),
        analyze_problem(
            {
                "variables": [{"name": "x", "kind": "integer"}],
                "objective": {"sense": "minimize", "expression": "x"},
                "constraints": [{"expression": "x >= 1"}],
            }
        ),
        analyze_problem(
            {
                "variables": [{"name": "x"}],
                "objective": {"sense": "minimize", "expression": "x**2"},
                "constraints": [{"expression": "x >= 1"}],
            }
        ),
        _concave_qp(),
        _nonconvex_nlp(),
    ]
    emitted = {
        rec.solver for analysis in cases for rec in analysis.solver_recommendations
    }
    missing = emitted - set(SOLVER_BACKENDS)
    assert not missing, f"solver(s) with no backend entry: {sorted(missing)}"


def test_the_builtin_scipy_is_always_available() -> None:
    assert probe_all()["SciPy"] is True


def test_a_compatible_available_solver_is_dispatched() -> None:
    decision = select_solver(_lp(), availability={"HiGHS": True})
    assert decision.status == "dispatch"
    assert decision.solver == "HiGHS"
    assert decision.needs_install == []


def test_a_compatible_but_absent_solver_asks_for_an_install() -> None:
    decision = select_solver(_lp(), availability={})
    assert decision.status == "install_required"
    assert decision.solver is None
    assert any(package.startswith("highspy") for package in decision.needs_install)


def test_an_incompatible_solver_is_never_dispatched() -> None:
    """OSQP is incompatible for a non-convex QP; installed is not the point."""
    decision = select_solver(
        _concave_qp(), availability={"OSQP": True, "SCIP": False, "Ipopt": False}
    )
    assert decision.solver != "OSQP"
    assert decision.status == "install_required"
    assert not any("osqp" in package for package in decision.needs_install)


def test_conditional_is_used_when_no_compatible_solver_is_installed() -> None:
    decision = select_solver(
        _nonconvex_nlp(), availability={"Ipopt": False, "SciPy": True}
    )
    assert decision.status == "dispatch_conditional"
    assert decision.solver == "SciPy"
    assert decision.condition is not None


def test_preference_overrides_recommendation_order() -> None:
    decision = select_solver(
        _lp(), availability={"HiGHS": True}, prefer=["HiGHS"]
    )
    assert decision.solver == "HiGHS"


def test_install_command_deduplicates_packages() -> None:
    argv = install_command(["SCIP", "SCIP"])
    assert "pyscipopt>=5" in argv
    assert sum("pyscipopt" in part for part in argv) == 1


def test_a_builtin_cannot_be_installed() -> None:
    try:
        install_command(["SciPy"])
    except ValueError as exc:
        assert "built in" in str(exc)
    else:  # pragma: no cover - the assert below is the real failure
        raise AssertionError("SciPy should not be installable")


def test_the_rosolver_pin_agrees_across_pyproject_and_requirements() -> None:
    """The two dependency files must pin the same Rosolver commit.

    The solver-selection API does not exist in Rosolver 0.2.0. A stale
    ``pyproject.toml`` pin would make ``pip install -e .`` downgrade the
    library and break classification, so the files are checked together.
    """
    import re
    import tomllib

    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = project["project"]["dependencies"]
    requirement = next(dep for dep in dependencies if dep.startswith("rosolver"))
    match = re.search(r"rosolver\.git@([0-9a-f]{40})", requirement)
    assert match is not None, f"pyproject does not pin a git commit: {requirement}"
    commit = match.group(1)
    requirements = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert commit in requirements
    assert "0.2.0" not in requirement
