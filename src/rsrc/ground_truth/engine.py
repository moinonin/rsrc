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
    clean_columns: list[str] | None = None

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
    if seed.system.type == "ode":
        return _ode_reference(seed, parameters, n)
    return _pde_reference(seed, parameters)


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

    def dydt(t: float, y: np.ndarray) -> list[float]:
        values = [t, *[float(v) for v in y]]
        return [float(functions[state](*values)) for state in seed.system.state]

    t_eval = np.linspace(seed.system.t_span[0], seed.system.t_span[1], n)
    y0 = [float(seed.system.y0[state]) for state in seed.system.state]
    solution = solve_ivp(
        dydt,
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


# ---------------------------------------------------------------------------
# PDE references.
#
# Ground truth for a 1-D conservation balance must come from outside the
# Rosolver discovery path. Analytic templates cover the families whose exact
# solution is known; every other family is solved by the independent
# finite-difference reference below (explicit RK2 in time, central differences
# in space), with a documented grid-convergence check. This solver shares no
# code with Rosolver's finite-volume ssprk3/linear-reconstruction path.
# ---------------------------------------------------------------------------

_PDE_X_CELLS = 240
_PDE_FINE_CELLS = 480
_PDE_SNAPSHOTS = 5
_PDE_MAX_STEPS = 400_000
_PDE_STABILITY_SAFETY = 0.2


def _pde_per_field(
    value: str | dict[str, str] | None, fields: list[str]
) -> dict[str, str]:
    if isinstance(value, dict):
        return {field: value.get(field, "0") for field in fields}
    text = value or "0"
    return {field: text for field in fields}


def _pde_reference(seed: SeedSpec, parameters: dict[str, float]) -> Reference:
    system = seed.system
    assert system.t_span is not None
    assert system.domain is not None
    method = str(seed.ground_truth.method or "")
    if seed.ground_truth.kind == "analytical":
        if method == "pde_analytic_diffusion_sin":
            return _pde_analytic_diffusion_sin(seed, parameters)
        if method == "pde_analytic_advection":
            return _pde_analytic_advection(seed, parameters)
        if method == "pde_analytic_wave_sin":
            return _pde_analytic_wave_sin(seed, parameters)
        raise GroundTruthError(f"unknown analytic PDE template: {method!r}")
    return _pde_fd_reference(seed, parameters)


def _pde_grid(seed: SeedSpec, n_cells: int) -> tuple[np.ndarray, float]:
    x0, x1 = seed.system.domain or (0.0, 1.0)
    dx = (x1 - x0) / n_cells
    if seed.system.bc == "periodic":
        x = x0 + dx * (np.arange(n_cells) + 0.5)
    else:
        # Dirichlet: cell centres plus boundary nodes where the value is fixed.
        x = np.linspace(x0, x1, n_cells + 1)
    return x, dx


def _pde_lambdified(
    seed: SeedSpec,
    parameters: dict[str, float],
    terms: dict[str, str],
) -> dict[str, Any]:
    """Lambdify PDE term expressions over (x, t, *fields) with parameters substituted.

    Each returned callable has the signature ``fn(x, t, state)`` where ``state``
    maps field names to arrays; only the symbols the expression actually uses
    are passed through to the generated function.
    """
    system = seed.system
    assert system.t_span is not None
    symbols = [variable.sym for variable in seed.variables]
    functions: dict[str, Any] = {}
    for name, text in terms.items():
        expression = parse_expression(text, symbols)
        substituted = expression.subs(
            {sym: parameters[str(sym)] for sym in expression.free_symbols if str(sym) in parameters}
        )
        arguments = [system.indep, system.time, *system.fields]
        used = [a for a in arguments if a in {str(s) for s in substituted.free_symbols}]
        if set(str(s) for s in substituted.free_symbols) - set(arguments):
            unknown = set(str(s) for s in substituted.free_symbols) - set(arguments)
            raise GroundTruthError(f"pde term {name!r} references unknown symbols: {sorted(unknown)}")
        fn = sp.lambdify(
            [sp.Symbol(argument, real=True) for argument in used],
            substituted,
            modules=["numpy"],
        )

        def wrapper(
            x: np.ndarray,
            t: float,
            state: dict[str, np.ndarray],
            fn: Any = fn,
            used: list[str] = used,
            indep: str = system.indep,
            time_name: str = system.time,
        ) -> np.ndarray:
            mapping: dict[str, Any] = {indep: x, time_name: t, **state}
            values = [mapping[argument] for argument in used]
            result = fn(*values)
            return np.broadcast_to(np.asarray(result, dtype=float), x.shape)

        functions[name] = wrapper
    return functions


def _pde_analytic_diffusion_sin(seed: SeedSpec, parameters: dict[str, float]) -> Reference:
    """u(x, t) = exp(-k*pi^2*t)*sin(pi*x) for d u/dt = k*d2u/dx2 on [0, 1]."""
    system = seed.system
    assert system.domain is not None and system.t_span is not None
    flux = _pde_per_field(system.flux, system.fields)
    diffusivity = _pde_per_field(system.diffusivity, system.fields)
    source = _pde_per_field(system.source, system.fields)
    if len(system.fields) != 1 or system.bc != "dirichlet":
        raise GroundTruthError("diffusion_sin template requires one field with dirichlet BCs")
    field = system.fields[0]
    if canonicalize(parse_expression(flux[field], [system.indep, *system.fields])) != "0":
        raise GroundTruthError("diffusion_sin template requires zero flux")
    if canonicalize(parse_expression(source[field], [system.indep, *system.fields])) != "0":
        raise GroundTruthError("diffusion_sin template requires zero source")
    diff_symbols = {
        str(sym)
        for sym in parse_expression(diffusivity[field], [v.sym for v in seed.variables]).free_symbols
    }
    param_symbols = {v.sym for v in seed.variables if v.role == "parameter"}
    if diff_symbols != param_symbols or len(diff_symbols) != 1:
        raise GroundTruthError("diffusion_sin template requires a single diffusivity parameter")
    rate = parameters[next(iter(diff_symbols))]
    if rate <= 0:
        raise GroundTruthError("diffusion_sin template requires a positive diffusivity")

    x0, x1 = system.domain
    n_cells = _PDE_X_CELLS
    x = np.linspace(x0, x1, n_cells + 1)
    times = np.linspace(system.t_span[0], system.t_span[1], _PDE_SNAPSHOTS + 1)[1:]
    pi_x = np.pi * x
    snapshots = []
    for t in times:
        snapshots.append(np.exp(-rate * np.pi**2 * t) * np.sin(pi_x))
    return _pde_long_reference(
        seed,
        parameters,
        x,
        times,
        {field: np.vstack(snapshots)},
        equation=f"d{field}/d{system.time} = {canonicalize(parse_expression(diffusivity[field], [v.sym for v in seed.variables]))}*d2{field}/d{system.indep}2",
        method="pde_analytic_diffusion_sin",
        diagnostics={"template": "exp(-k*pi^2*t)*sin(pi*x)", "rate": rate},
    )


def _pde_analytic_advection(seed: SeedSpec, parameters: dict[str, float]) -> Reference:
    """u(x, t) = u0(x - a*t) with periodic wrap for d u/dt + a*d u/dx = 0."""
    system = seed.system
    assert system.domain is not None and system.t_span is not None
    if len(system.fields) != 1 or system.bc != "periodic":
        raise GroundTruthError("advection template requires one field with periodic BCs")
    field = system.fields[0]
    flux = _pde_per_field(system.flux, system.fields)
    symbols = [v.sym for v in seed.variables]
    flux_expr = parse_expression(flux[field], symbols)
    param_symbols = {v.sym for v in seed.variables if v.role == "parameter"}
    speed_symbols = {str(sym) for sym in flux_expr.free_symbols} - {field}
    if speed_symbols != param_symbols or len(speed_symbols) != 1:
        raise GroundTruthError("advection template requires flux = a*u with one parameter")
    speed_symbol = next(iter(speed_symbols))
    if canonicalize(flux_expr / sp.Symbol(speed_symbol, real=True)) != field:
        raise GroundTruthError("advection template requires flux = a*u")
    speed = parameters[speed_symbol]

    initial = parse_expression(system.initial[field], [system.indep, *param_symbols])
    u0 = sp.lambdify([sp.Symbol(system.indep, real=True)], initial, modules=["numpy"])
    x0, x1 = system.domain
    length = x1 - x0
    x = x0 + (length / _PDE_X_CELLS) * (np.arange(_PDE_X_CELLS) + 0.5)
    times = np.linspace(system.t_span[0], system.t_span[1], _PDE_SNAPSHOTS + 1)[1:]
    snapshots = []
    for t in times:
        shifted = np.mod(x - speed * t - x0, length) + x0
        snapshots.append(np.asarray(u0(shifted), dtype=float))
    return _pde_long_reference(
        seed,
        parameters,
        x,
        times,
        {field: np.vstack(snapshots)},
        equation=f"d{field}/d{system.time} + {speed_symbol}*d{field}/d{system.indep} = 0",
        method="pde_analytic_advection",
        diagnostics={"template": "u0(x - a*t), periodic", "speed": speed},
    )


def _pde_analytic_wave_sin(seed: SeedSpec, parameters: dict[str, float]) -> Reference:
    """u = sin(pi*x)*cos(pi*c*t), v = u_t for the two-field wave conservation form."""
    system = seed.system
    assert system.domain is not None and system.t_span is not None
    if system.bc != "periodic" or len(system.fields) != 2:
        raise GroundTruthError("wave_sin template requires two fields with periodic BCs")
    symbols = [v.sym for v in seed.variables]
    flux = _pde_per_field(system.flux, system.fields)
    diffusivity = _pde_per_field(system.diffusivity, system.fields)
    # The wave balance used by RSRC: du/dt - v = 0 (flux_u = -v), dv/dt - c^2*d2u/dx2 = 0.
    if canonicalize(parse_expression(flux[system.fields[0]], symbols)) != f"-{system.fields[1]}":
        raise GroundTruthError(f"wave_sin template requires flux[{system.fields[0]}] = -{system.fields[1]}")
    diff_expr = parse_expression(diffusivity[system.fields[1]], symbols)
    speed_symbols = {str(sym) for sym in diff_expr.free_symbols}
    param_symbols = {v.sym for v in seed.variables if v.role == "parameter"}
    if speed_symbols != param_symbols or len(speed_symbols) != 1:
        raise GroundTruthError("wave_sin template requires a single wave-speed parameter")
    speed_symbol = next(iter(speed_symbols))
    if canonicalize(diff_expr - sp.Symbol(speed_symbol, real=True) ** 2) != "0":
        raise GroundTruthError("wave_sin template requires diffusivity = c^2")
    speed = parameters[speed_symbol]

    u0 = parse_expression(system.initial[system.fields[0]], [system.indep, *param_symbols])
    if canonicalize(u0 - sp.sin(sp.pi * sp.Symbol(system.indep, real=True))) != "0":
        raise GroundTruthError("wave_sin template requires initial u = sin(pi*x)")
    if canonicalize(parse_expression(system.initial[system.fields[1]], symbols)) != "0":
        raise GroundTruthError("wave_sin template requires initial v = 0")

    x0, x1 = system.domain
    length = x1 - x0
    x = x0 + (length / _PDE_X_CELLS) * (np.arange(_PDE_X_CELLS) + 0.5)
    times = np.linspace(system.t_span[0], system.t_span[1], _PDE_SNAPSHOTS + 1)[1:]
    u_snapshots, v_snapshots = [], []
    for t in times:
        phase = np.pi * speed * t
        u_snapshots.append(np.sin(np.pi * x) * np.cos(phase))
        v_snapshots.append(-np.pi * speed * np.sin(np.pi * x) * np.sin(phase))
    return _pde_long_reference(
        seed,
        parameters,
        x,
        times,
        {
            system.fields[0]: np.vstack(u_snapshots),
            system.fields[1]: np.vstack(v_snapshots),
        },
        equation=(
            f"d{system.fields[0]}/d{system.time} = {system.fields[1]}; "
            f"d{system.fields[1]}/d{system.time} = {speed_symbol}^2*d2{system.fields[0]}/d{system.indep}2"
        ),
        method="pde_analytic_wave_sin",
        diagnostics={"template": "sin(pi*x)*cos(pi*c*t)", "speed": speed},
    )


def _pde_fd_reference(seed: SeedSpec, parameters: dict[str, float]) -> Reference:
    """Independent finite-difference reference for a general 1-D balance law."""
    system = seed.system
    assert system.domain is not None and system.t_span is not None
    t_start, t_end = system.t_span
    fields = list(system.fields)
    flux = _pde_per_field(system.flux, fields)
    diffusivity = _pde_per_field(system.diffusivity, fields)
    source = _pde_per_field(system.source, fields)
    flux_f = _pde_lambdified(seed, parameters, {f"flux:{f}": flux[f] for f in fields})
    diff_f = _pde_lambdified(seed, parameters, {f"diff:{f}": diffusivity[f] for f in fields})
    src_f = _pde_lambdified(seed, parameters, {f"src:{f}": source[f] for f in fields})
    initial_f = _pde_lambdified(
        seed, parameters, {f"init:{f}": system.initial[f] for f in fields}
    )

    def solve(n_cells: int) -> tuple[np.ndarray, dict[str, list[np.ndarray]]]:
        x, dx = _pde_grid(seed, n_cells)
        periodic = system.bc == "periodic"
        state = {
            f: initial_f[f"init:{f}"](x, t_start, {}).copy()
            for f in fields
        }
        times = np.linspace(t_start, t_end, _PDE_SNAPSHOTS + 1)
        snapshots: dict[str, list[np.ndarray]] = {f: [] for f in fields}
        next_snapshot = 1

        def rhs(current: dict[str, np.ndarray], t: float) -> dict[str, np.ndarray]:
            out: dict[str, np.ndarray] = {}
            for f in fields:
                f_vals = flux_f[f"flux:{f}"](x, t, current)
                d_vals = diff_f[f"diff:{f}"](x, t, current)
                s_vals = src_f[f"src:{f}"](x, t, current)
                u = current[f]
                if periodic:
                    f_p = np.roll(f_vals, -1)
                    f_m = np.roll(f_vals, 1)
                    u_p = np.roll(u, -1)
                    u_m = np.roll(u, 1)
                    d_face_p = 0.5 * (d_vals + np.roll(d_vals, -1))
                    d_face_m = 0.5 * (d_vals + np.roll(d_vals, 1))
                else:
                    f_p = np.concatenate((f_vals[:1], f_vals[:-1]))
                    f_m = np.concatenate((f_vals[1:], f_vals[-1:]))
                    u_p = np.concatenate((u[:1], u[:-1]))
                    u_m = np.concatenate((u[1:], u[-1:]))
                    d_face_p = 0.5 * (d_vals + np.concatenate((d_vals[:1], d_vals[:-1])))
                    d_face_m = 0.5 * (d_vals + np.concatenate((d_vals[1:], d_vals[-1:])))
                grad_flux = (f_p - f_m) / (2.0 * dx)
                diffusive = (
                    d_face_p * (u_p - u) / dx - d_face_m * (u - u_m) / dx
                ) / dx
                out[f] = -grad_flux + diffusive + s_vals
                out[f][~np.isfinite(out[f])] = 0.0
            return out

        def apply_bc(current: dict[str, np.ndarray]) -> None:
            if periodic:
                return
            for f in fields:
                current[f][0] = float(initial_f[f"init:{f}"](np.array([x[0]]), t_start, {})[0])
                current[f][-1] = float(initial_f[f"init:{f}"](np.array([x[-1]]), t_start, {})[0])

        apply_bc(state)
        t = times[0]
        steps = 0
        while next_snapshot <= len(times) - 1:
            rates = rhs(state, t)
            max_diff = max(
                float(np.max(np.abs(diff_f[f"diff:{f}"](x, t, state))))
                for f in fields
            )
            max_speed = max(
                float(np.max(np.abs(state[f]))) for f in fields
            )
            dt = _PDE_STABILITY_SAFETY * min(
                dx * dx / (2.0 * max_diff + 1e-12),
                dx / (2.0 * max_speed + 1e-12),
            )
            dt = min(dt, times[next_snapshot] - t)
            mid = {f: state[f] + 0.5 * dt * rates[f] for f in fields}
            apply_bc(mid)
            rates_mid = rhs(mid, t + 0.5 * dt)
            for f in fields:
                state[f] = state[f] + dt * rates_mid[f]
            apply_bc(state)
            t += dt
            steps += 1
            if steps > _PDE_MAX_STEPS:
                raise GroundTruthError("pde reference exceeded the step budget")
            if not all(np.all(np.isfinite(state[f])) for f in fields):
                raise GroundTruthError("pde reference produced non-finite values")
            if t >= times[next_snapshot] - 1e-15:
                for f in fields:
                    snapshots[f].append(state[f].copy())
                next_snapshot += 1
        return x, snapshots

    x, snapshots = solve(_PDE_X_CELLS)
    times = np.linspace(t_start, t_end, _PDE_SNAPSHOTS + 1)[1:]
    _, fine = solve(_PDE_FINE_CELLS)
    convergence = {}
    for f in fields:
        coarse = snapshots[f][-1]
        fine_interp = np.interp(x, _pde_grid(seed, _PDE_FINE_CELLS)[0], fine[f][-1])
        denominator = float(np.max(np.abs(coarse))) or 1.0
        rel_l2 = float(np.linalg.norm(coarse - fine_interp) / (np.sqrt(coarse.size) * denominator))
        convergence[f] = round(rel_l2, 12)
        if rel_l2 > 0.05:
            raise GroundTruthError(
                f"pde reference convergence check failed for {f!r}: rel_l2={rel_l2:.4g}"
            )

    arrays_x = np.tile(x, len(times))
    arrays_t = np.repeat(times, len(x))
    columns = [system.indep, system.time]
    clean = [system.indep, system.time]
    field_arrays: dict[str, np.ndarray] = {}
    for f in fields:
        field_arrays[f] = np.concatenate(snapshots[f]).astype(float)
        columns.append(f)
    arrays = {system.indep: arrays_x, system.time: arrays_t, **field_arrays}
    units = {v.name: v.unit for v in seed.variables if v.name in columns}
    equation = "; ".join(
        f"d{f}/d{system.time} = -d({flux[f]})/d{system.indep} + d({diffusivity[f]}*d{f}/d{system.indep})/d{system.indep} + {source[f]}"
        for f in fields
    )
    return Reference(
        columns=columns,
        units=units,
        arrays=arrays,
        equation=equation,
        method="fd_rk2_central_reference",
        true_parameters=parameters,
        diagnostics={
            "cells": _PDE_X_CELLS,
            "fine_cells": _PDE_FINE_CELLS,
            "reference_convergence": convergence,
        },
        clean_columns=clean,
    )


def _pde_long_reference(
    seed: SeedSpec,
    parameters: dict[str, float],
    x: np.ndarray,
    times: np.ndarray,
    field_snapshots: dict[str, np.ndarray],
    *,
    equation: str,
    method: str,
    diagnostics: dict[str, Any],
) -> Reference:
    system = seed.system
    arrays_x = np.tile(x, len(times))
    arrays_t = np.repeat(times, len(x))
    columns = [system.indep, system.time]
    arrays: dict[str, np.ndarray] = {system.indep: arrays_x, system.time: arrays_t}
    for f, snapshots in field_snapshots.items():
        arrays[f] = np.concatenate(snapshots).astype(float)
        columns.append(f)
    if not all(np.all(np.isfinite(arrays[f])) for f in columns):
        raise GroundTruthError("analytic pde reference produced non-finite values")
    units = {v.name: v.unit for v in seed.variables if v.name in columns}
    return Reference(
        columns=columns,
        units=units,
        arrays=arrays,
        equation=equation,
        method=method,
        true_parameters=parameters,
        diagnostics=diagnostics,
        clean_columns=[system.indep, system.time],
    )
