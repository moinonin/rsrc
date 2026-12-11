#!/usr/bin/env python
"""Probe Rosolver's solver-selection surface and assert the dispatch table.

Rosolver 0.6.0 exposes two deterministic characterisation paths:

* the **Problem Structure Analyzer (PSA)** -- classifies a mathematical
  problem (LP, MILP, QP, MIQP, QCQP, NLP, MINLP, feasibility, equation
  system) across structure, variable type, convexity and differentiability,
  then emits an ordered list of solver recommendations with a compatibility
  level; and
* **stiffness analysis** -- computes the Jacobian spectrum of an ODE system
  and recommends an implicit or explicit time integrator.

Neither path executes a general-purpose optimiser; Rosolver *recommends*.
This script makes that distinction visible and pins the behaviour that the
study in ``docs/SOLVER_SELECTION.md`` relies on. It exits non-zero if a
canonical case no longer classifies or recommends as recorded, so the
document cannot drift away from the library.

Usage::

    python scripts/solver_selection_probe.py
    python scripts/solver_selection_probe.py --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _extra in (REPO_ROOT / "src",):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))


# ---------------------------------------------------------------------------
# Canonical optimisation / equation-system cases
# ---------------------------------------------------------------------------
#
# Each entry is (label, problem input, expected class, expected compatible
# solvers, expected conditionally-compatible solvers). The expectations are
# what ``compatibility.py`` currently returns; they are the dispatch rule
# the study documents.
CASES = [
    (
        "linear_program",
        {
            "variables": [{"name": "x"}, {"name": "y"}],
            "objective": {"sense": "minimize", "expression": "3*x + 2*y"},
            "constraints": [{"expression": "x + y >= 4"}, {"expression": "x >= 0"}],
        },
        "LP",
        {"HiGHS"},
        set(),
    ),
    (
        "mixed_integer_linear",
        {
            "variables": [{"name": "x", "kind": "integer"}, {"name": "y"}],
            "objective": {"sense": "minimize", "expression": "3*x + 2*y"},
            "constraints": [{"expression": "x + y >= 4"}],
        },
        "MILP",
        {"HiGHS", "CBC", "SCIP"},
        set(),
    ),
    (
        "convex_qp",
        {
            "variables": [{"name": "x"}, {"name": "y"}],
            "objective": {"sense": "minimize", "expression": "x**2 + y**2 + x*y"},
            "constraints": [{"expression": "x + y >= 1"}],
        },
        "QP",
        {"HiGHS", "OSQP", "Clarabel"},
        set(),
    ),
    (
        "concave_qp",
        {
            "variables": [{"name": "x"}, {"name": "y"}],
            "objective": {"sense": "minimize", "expression": "-x**2 - y**2"},
            "constraints": [{"expression": "x + y >= 1"}],
        },
        "QP",
        set(),
        {"SCIP", "Ipopt"},
    ),
    (
        "convex_qcqp",
        {
            "variables": [{"name": "x"}, {"name": "y"}],
            "objective": {"sense": "minimize", "expression": "x**2 + y**2"},
            "constraints": [{"expression": "x**2 + y**2 <= 4"}],
        },
        "QCQP",
        {"Clarabel", "SCS", "SCIP"},
        set(),
    ),
    (
        "convex_nonlinear",
        {
            "variables": [{"name": "x"}, {"name": "y"}],
            "objective": {"sense": "minimize", "expression": "exp(x) + y**2"},
            "constraints": [{"expression": "x + y >= 1"}],
        },
        "NLP",
        {"Ipopt", "SciPy"},
        set(),
    ),
    (
        "smooth_nonlinear",
        {
            "variables": [{"name": "x"}, {"name": "y"}],
            "objective": {"sense": "minimize", "expression": "exp(x) + sin(y)"},
            "constraints": [{"expression": "x*y >= 1"}],
        },
        "NLP",
        set(),
        {"Ipopt", "SciPy"},
    ),
    (
        "nonsmooth_nonlinear",
        {
            "variables": [{"name": "x"}],
            "objective": {"sense": "minimize", "expression": "abs(x)"},
        },
        "NLP",
        set(),
        {"SciPy"},
    ),
    (
        "equation_system",
        {
            "variables": [{"name": "k", "role": "dependent"}],
            "parameters": [{"name": "A"}, {"name": "Ea"}, {"name": "T"}],
            "equations": [{"lhs": "k", "rhs": "A*exp(-Ea/T)"}],
        },
        "equation_system",
        {"SciPy"},
        set(),
    ),
]


# ---------------------------------------------------------------------------
# Canonical ODE cases
# ---------------------------------------------------------------------------
#
# (label, rhs, state, expected stiffness, expected recommended method family)
ODE_CASES = [
    (
        "stiff_linear",
        {"y1": "-1000*y1 + y2", "y2": "-y2"},
        {"y1": 1.0, "y2": 1.0},
        True,
        "implicit",
    ),
    (
        "nonstiff_linear",
        {"y1": "-y1", "y2": "-2*y2"},
        {"y1": 1.0, "y2": 1.0},
        False,
        "explicit",
    ),
]


def _recommendations(analysis) -> tuple[set[str], set[str]]:
    compatible = {
        r.solver
        for r in analysis.solver_recommendations
        if r.compatibility.value == "compatible"
    }
    conditional = {
        r.solver
        for r in analysis.solver_recommendations
        if r.compatibility.value == "conditional"
    }
    return compatible, conditional


def run() -> tuple[list[dict], list[dict], list[str]]:
    from rosolver import ODESystem
    from rosolver.problem_structure import analyze_problem
    from rosolver.verify import analyze_stiffness

    failures: list[str] = []
    problems: list[dict] = []
    odes: list[dict] = []

    for label, problem, expected_class, expected_ok, expected_cond in CASES:
        analysis = analyze_problem(problem)
        c = analysis.classification
        ok, cond = _recommendations(analysis)
        row = {
            "case": label,
            "problem_class": c.problem_class.value,
            "structure": c.mathematical_structure.value,
            "objective": c.objective_type.value,
            "constraints": c.constraint_type.value,
            "convexity": c.convexity.value,
            "differentiability": c.differentiability.value,
            "compatible": sorted(ok),
            "conditional": sorted(cond),
            "incompatible": sorted(
                r.solver
                for r in analysis.solver_recommendations
                if r.compatibility.value == "incompatible"
            ),
        }
        problems.append(row)
        if c.problem_class.value != expected_class:
            failures.append(
                f"{label}: expected class {expected_class!r}, got "
                f"{c.problem_class.value!r}"
            )
        if ok != expected_ok:
            failures.append(f"{label}: expected compatible {sorted(expected_ok)}, got {sorted(ok)}")
        if cond != expected_cond:
            failures.append(
                f"{label}: expected conditional {sorted(expected_cond)}, got {sorted(cond)}"
            )

    for label, rhs, state, expected_stiff, expected_family in ODE_CASES:
        report = analyze_stiffness(ODESystem(rhs), state)
        recommended = str(report.recommended_method)
        family = "implicit" if "Radau" in recommended or "BDF" in recommended else "explicit"
        row = {
            "case": label,
            "stiffness_ratio": report.stiffness_ratio,
            "is_stiff": report.is_stiff,
            "recommended_method": recommended,
            "family": family,
            "status": report.status.value,
            "max_stable_dt_euler": report.max_stable_dts.get("euler"),
        }
        odes.append(row)
        if report.is_stiff is not expected_stiff:
            failures.append(
                f"{label}: expected is_stiff={expected_stiff}, got {report.is_stiff}"
            )
        if family != expected_family:
            failures.append(
                f"{label}: expected {expected_family} integrator, got {recommended!r}"
            )

    return problems, odes, failures


def _print_markdown(problems: list[dict], odes: list[dict]) -> None:
    print("### Problem classification and solver recommendation\n")
    print(
        "| Case | Class | Structure | Convexity | Differentiability | Compatible | Conditional |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for row in problems:
        print(
            f"| `{row['case']}` | `{row['problem_class']}` | "
            f"`{row['structure']}` | `{row['convexity']}` | "
            f"`{row['differentiability']}` | "
            f"{', '.join(row['compatible']) or '—'} | "
            f"{', '.join(row['conditional']) or '—'} |"
        )
    print("\n### ODE stiffness and integrator recommendation\n")
    print("| Case | Stiffness ratio | Stiff? | Recommended | dt_max (Euler) |")
    print("| --- | --- | --- | --- | --- |")
    for row in odes:
        print(
            f"| `{row['case']}` | {row['stiffness_ratio']:.4g} | "
            f"{'yes' if row['is_stiff'] else 'no'} | "
            f"`{row['recommended_method']}` | {row['max_stable_dt_euler']:.4g} |"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit raw JSON instead of Markdown")
    args = parser.parse_args(argv)

    problems, odes, failures = run()
    if args.json:
        print(json.dumps({"problems": problems, "odes": odes, "failures": failures}, indent=2))
    else:
        _print_markdown(problems, odes)

    if failures:
        print("\nDISPATCH TABLE MISMATCH:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    if not args.json:
        print("\nAll canonical cases classify and recommend as recorded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
