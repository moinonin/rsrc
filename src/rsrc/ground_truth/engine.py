"""Independent ground-truth engine.

The reference solution is produced here, outside the Rosolver discovery path.
For explicit laws it is an analytic SymPy evaluation. For ODEs it is a tightly
toleranced SciPy reference solve, independent of any Rosolver run.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from rsrc.expression import canonicalize, parse_expression
from rsrc.generators.sampling import sample_domain
from rsrc.schemas.models import SeedSpec


class GroundTruthError(RuntimeError):
    pass


@dataclass
class Reference:
    columns: list[str]
    units: dict[str, str]
    arrays: dict[str, np.ndarray]
    equation: str
    method: str
    true_parameters: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def checksum(self) -> str:
        digest = hashlib.sha256()
        for column in self.columns:
            digest.update(column.encode())
            digest.update(np.ascontiguousarray(self.arrays[column], dtype="float64").tobytes())
        return "sha256:" + digest.hexdigest()

    def rows(self) -> list[dict[str, float]]:
        return [
            {column: float(self.arrays[column][i]) for column in self.columns}
            for i in range(len(self.arrays[self.columns[0]]))
        ]


def _symbols(seed: SeedSpec) -> list[str]:
    return [variable.sym for variable in seed.variables]


def generate_reference(
    seed: SeedSpec,
    parameters: dict[str, float],
    rng: np.random.Generator,
    sample_count: int | None = None,
) -> Reference:
    n = sample_count or seed.generation.sample_count
    if n < 2:
        raise GroundTruthError("sample_count must be at least 2")
    if seed.system.type == "explicit":
        return _explicit_reference(seed, parameters, rng, n)
    return _ode_reference(seed, parameters, n)


def _explicit_reference(
    seed: SeedSpec,
    parameters: dict[str, float],
    rng: np.random.Generator,
    n: int,
) -> Reference:
    assert seed.system.expression is not None
    assert seed.system.dependent is not None
    expression = parse_expression(seed.system.expression, _symbols(seed))
    independent = [v for v in seed.variables if v.role == "independent"]
    if not independent:
        raise GroundTruthError("explicit seeds require at least one independent variable")

    arrays: dict[str, np.ndarray] = {}
    for variable in independent:
        if variable.domain is None:
            raise GroundTruthError(f"independent variable {variable.name!r} requires a domain")
        arrays[variable.name] = sample_domain(
            variable.name, variable.domain, n, rng, variable.sampler
        )

    substituted = expression.subs(
        {sym: parameters[str(sym)] for sym in expression.free_symbols if str(sym) in parameters}
    )
    func = sp.lambdify(
        [sp.Symbol(v.sym, real=True) for v in independent],
        substituted,
        modules=["numpy"],
    )
    values = np.asarray(func(*[arrays[v.name] for v in independent]), dtype=float)
    if values.shape == ():
        values = np.full(n, float(values))
    if values.shape != (n,):
        values = np.broadcast_to(values, (n,)).astype(float)
    if not np.all(np.isfinite(values)):
        raise GroundTruthError("ground-truth evaluation produced non-finite values")

    dependent = seed.system.dependent
    arrays[dependent] = values
    columns = [v.name for v in independent] + [dependent]
    units = {v.name: v.unit for v in seed.variables if v.name in columns}
    return Reference(
        columns=columns,
        units=units,
        arrays={c: arrays[c] for c in columns},
        equation=f"{dependent} = {canonicalize(expression)}",
        method="sympy_analytic",
        true_parameters=parameters,
    )


def _ode_reference(seed: SeedSpec, parameters: dict[str, float], n: int) -> Reference:
    assert seed.system.t_span is not None
    allowed = _symbols(seed)
    exprs = {}
    for state, rhs in seed.system.rhs.items():
        expr = parse_expression(rhs, allowed)
        exprs[state] = expr.subs(
            {sym: parameters[str(sym)] for sym in expr.free_symbols if str(sym) in parameters}
        )

    args = [seed.system.indep] + list(seed.system.state)
    arg_symbols = [sp.Symbol(a, real=True) for a in args]
    functions = {
        state: sp.lambdify(arg_symbols, exprs[state], modules=["numpy"])
        for state in seed.system.state
    }

    def rhs(t: float, y: np.ndarray) -> list[float]:
        values = [t, *[float(v) for v in y]]
        return [float(functions[state](*values)) for state in seed.system.state]

    t_eval = np.linspace(seed.system.t_span[0], seed.system.t_span[1], n)
    y0 = [float(seed.system.y0[state]) for state in seed.system.state]
    solution = solve_ivp(
        rhs,
        seed.system.t_span,
        y0,
        t_eval=t_eval,
        method="DOP853",
        rtol=seed.ground_truth.rtol,
        atol=seed.ground_truth.atol,
    )
    if not solution.success:
        raise GroundTruthError(f"reference ODE solve failed: {solution.message}")
    if not np.all(np.isfinite(solution.y)):
        raise GroundTruthError("reference ODE solve produced non-finite values")

    arrays: dict[str, np.ndarray] = {seed.system.indep: t_eval}
    for i, state in enumerate(seed.system.state):
        arrays[state] = solution.y[i]
    columns = [seed.system.indep] + list(seed.system.state)
    units = {v.name: v.unit for v in seed.variables if v.name in columns}
    equation = "; ".join(
        f"d{state}/d{seed.system.indep} = {canonicalize(exprs[state])}" for state in seed.system.state
    )
    return Reference(
        columns=columns,
        units=units,
        arrays=arrays,
        equation=equation,
        method="scipy_solve_ivp_dop853",
        true_parameters=parameters,
        diagnostics={"rtol": seed.ground_truth.rtol, "atol": seed.ground_truth.atol},
    )
