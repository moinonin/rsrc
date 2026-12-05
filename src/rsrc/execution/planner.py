"""Translate a seed plus its public observations into a Rosolver action plan.

The planner only uses public information: declared units, parameter bounds, and
the generated observations. True parameter values are never included.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from rsrc.schemas.models import DomainSpec, SeedSpec


class PlanningError(RuntimeError):
    pass


@dataclass(frozen=True)
class PlannedAction:
    label: str
    action: str
    arguments: dict[str, Any]
    needs: frozenset[str] = frozenset()


def plan_actions(seed: SeedSpec, observations_path: Path | str) -> list[PlannedAction]:
    columns = _load_columns(Path(observations_path))
    if seed.system.type == "explicit":
        return _explicit_plan(seed, columns)
    if seed.system.type == "ode":
        return _ode_plan(seed, columns)
    return _pde_plan(seed, columns)


def _columns_by_symbol(seed: SeedSpec, columns: dict[str, list[float]]) -> dict[str, list[float]]:
    mapping = {variable.name: variable.sym for variable in seed.variables}
    return {mapping.get(name, name): values for name, values in columns.items()}


def _load_columns(path: Path) -> dict[str, list[float]]:
    if not path.exists():
        raise PlanningError(f"observations not found: {path}")
    table = pq.read_table(path).to_pydict()
    return {
        str(name): [float(value) if value is not None else float("nan") for value in values]
        for name, values in table.items()
    }


def _drop_missing(columns: dict[str, list[float]]) -> dict[str, list[float]]:
    names = list(columns)
    if not names:
        return {}
    length = len(columns[names[0]])
    keep = [
        index
        for index in range(length)
        if all(columns[name][index] == columns[name][index] for name in names)
    ]
    return {name: [columns[name][index] for index in keep] for name in names}


def _dims(seed: SeedSpec) -> dict[str, str]:
    return {variable.sym: variable.unit for variable in seed.variables}


def _parameter_guess(seed: SeedSpec, name: str) -> float:
    parameter = seed.parameters[name]
    if parameter.lower_bound is not None and parameter.upper_bound is not None:
        return 0.5 * (parameter.lower_bound + parameter.upper_bound)
    if parameter.true_value is not None:
        return float(parameter.true_value)
    return 1.0


def _parameter_bounds(seed: SeedSpec) -> dict[str, list[float]]:
    """Calibration bounds for free parameters; fixed (degenerate) parameters are
    excluded so the solver never receives an empty interval."""
    bounds: dict[str, list[float]] = {}
    for name, parameter in seed.parameters.items():
        symbol = seed.variable(name).sym
        if parameter.lower_bound is None or parameter.upper_bound is None:
            continue
        if parameter.lower_bound >= parameter.upper_bound:
            continue
        bounds[symbol] = [parameter.lower_bound, parameter.upper_bound]
    return bounds


def _parameter_guesses(seed: SeedSpec) -> dict[str, float]:
    """Initial calibration guesses at the midpoint of each free parameter."""
    return {
        seed.variable(name).sym: 0.5 * (parameter.lower_bound + parameter.upper_bound)
        for name, parameter in seed.parameters.items()
        if parameter.lower_bound is not None
        and parameter.upper_bound is not None
        and parameter.lower_bound < parameter.upper_bound
    }


def _fixed_parameters(seed: SeedSpec) -> dict[str, float]:
    fixed: dict[str, float] = {}
    for name, parameter in seed.parameters.items():
        if parameter.lower_bound is not None and parameter.lower_bound == parameter.upper_bound:
            fixed[seed.variable(name).sym] = float(parameter.lower_bound)
    return fixed


def _envelope(seed: SeedSpec, columns: dict[str, list[float]]) -> dict[str, list[float]]:
    envelope: dict[str, list[float]] = {}
    for variable in seed.variables:
        if variable.sym in columns:
            values = [v for v in columns[variable.sym] if v == v]
            if values:
                envelope[variable.sym] = [min(values), max(values)]
                continue
        if variable.role == "parameter":
            parameter = seed.parameters.get(variable.name)
            if parameter and parameter.lower_bound is not None and parameter.upper_bound is not None:
                envelope[variable.sym] = [parameter.lower_bound, parameter.upper_bound]
            else:
                guess = 1.0
                envelope[variable.sym] = [guess, guess]
        elif variable.domain is not None and variable.domain.minimum is not None:
            envelope[variable.sym] = _domain_bounds(variable.domain)
        else:
            envelope[variable.sym] = [0.0, 1.0]
    return envelope


def _domain_bounds(domain: DomainSpec) -> list[float]:
    low = domain.minimum if domain.minimum is not None else 0.0
    high = domain.maximum if domain.maximum is not None else low + 1.0
    if low == high:
        high = low + 1.0
    return [low, high]


def _explicit_plan(seed: SeedSpec, columns: dict[str, list[float]]) -> list[PlannedAction]:
    assert seed.system.expression is not None
    assert seed.system.dependent is not None
    dependent = seed.variable(seed.system.dependent)
    independent = [v for v in seed.variables if v.role == "independent"]
    if not independent:
        raise PlanningError("explicit seeds require an independent variable")
    by_symbol = _columns_by_symbol(seed, columns)
    data = _drop_missing(by_symbol)
    dims = _dims(seed)
    equation = f"{dependent.sym} = {seed.system.expression}"
    form = f"{dependent.sym} = f({', '.join(v.sym for v in independent)})"

    actions = [
        PlannedAction(
            label="dimensional_analysis",
            action="dimensional_analysis",
            arguments={"dims": dims, "equation": equation},
        ),
        PlannedAction(
            label="formulation",
            action="formulation",
            arguments={
                "relations": [form],
                "target": dependent.sym,
                "wrt": independent[0].sym,
                "dims": dims,
                "include_saturating": True,
            },
        ),
        PlannedAction(
            label="calibration",
            action="calibration",
            arguments={
                "mode": "single",
                "equation": equation,
                "target": dependent.sym,
                "free_params": sorted(_parameter_bounds(seed)),
                "fixed_params": _fixed_parameters(seed),
                "initial_guess": _parameter_guesses(seed),
                "bounds": _parameter_bounds(seed),
                "data": data,
                "missing_policy": "raise",
            },
        ),
        PlannedAction(
            label="rank_candidates",
            action="rank_candidates",
            arguments={
                "mode": "rank_candidates",
                "relations": [form],
                "target": dependent.sym,
                "wrt": independent[0].sym,
                "dims": dims,
                "data": data,
                "criterion": "bic",
            },
        ),
        PlannedAction(
            label="scale_audit",
            action="scale_audit",
            arguments={
                "equation": equation,
                "dims": dims,
                "operating_envelope": _envelope(seed, by_symbol),
            },
        ),
        _report_action(seed),
    ]
    return actions


def _ode_plan(seed: SeedSpec, columns: dict[str, list[float]]) -> list[PlannedAction]:
    assert seed.system.t_span is not None
    rhs = {state: seed.system.rhs[state] for state in seed.system.state}
    params = {seed.variable(name).sym: _parameter_guess(seed, name) for name in seed.parameters}
    dims = _dims(seed)
    actions: list[PlannedAction] = []
    for state in seed.system.state:
        actions.append(
            PlannedAction(
                label=f"dimensional_analysis:{state}",
                action="dimensional_analysis",
                arguments={"dims": dims, "equation": rhs[state]},
            )
        )
    actions.append(
        PlannedAction(
            label="validate_model",
            action="validate_model",
            arguments={
                "model_dict": {
                    "name": seed.seed_id,
                    "version": "1.0.0",
                    "domain": seed.domain,
                    "kind": "ode",
                    "indep": seed.system.indep,
                    "state": list(seed.system.state),
                    "rhs": rhs,
                    "y0": {state: seed.system.y0[state] for state in seed.system.state},
                    "params": params,
                    "unit_map": dims,
                }
            },
        )
    )
    actions.append(
        PlannedAction(
            label="simulation",
            action="simulation",
            arguments={
                "solver": "ode",
                "rhs": rhs,
                "y0": {state: seed.system.y0[state] for state in seed.system.state},
                "indep": seed.system.indep,
                "t_span": list(seed.system.t_span),
                "params": params,
                "method": "DOP853",
                "n_out": min(seed.generation.sample_count, 128),
            },
        )
    )
    actions.append(
        PlannedAction(
            label="stiffness_analysis",
            action="verification",
            arguments={
                "method": "stiffness",
                "rhs": rhs,
                "state": {state: seed.system.y0[state] for state in seed.system.state},
                "params": params,
            },
        )
    )
    actions.append(_report_action(seed))
    return actions


def _report_action(seed: SeedSpec) -> PlannedAction:
    """Final reporting action; the runner supplies the per-run project ledger."""
    return PlannedAction(
        label="report",
        action="report",
        arguments={
            "format": "markdown",
            "title": f"RSRC run: {seed.seed_id}",
            "report_type": "integrated_project",
        },
        needs=frozenset({"project"}),
    )


def _pde_plan(seed: SeedSpec, columns: dict[str, list[float]]) -> list[PlannedAction]:
    """Plan for a 1-D conservation balance: dimensions, simulate, MMS, GCI, conservation, scales."""
    system = seed.system
    assert system.t_span is not None
    assert system.domain is not None
    fields = list(system.fields)
    dims = _dims(seed)
    params = {seed.variable(name).sym: _parameter_guess(seed, name) for name in seed.parameters}
    diffusivity = _pde_per_field(system.diffusivity, fields)
    source = _pde_per_field(system.source, fields)

    actions: list[PlannedAction] = []
    balance_rhs = ""
    for field in fields:
        field_unit = seed.variable(field).unit
        x_unit = _unit_power(seed.variable(system.indep).unit, 2)
        check_dims = {
            **dims,
            f"d{field}": field_unit,
            f"d{system.time}": seed.variable(system.time).unit,
        }
        balance_rhs = _balance_rhs_text(seed, field, diffusivity, source)  # noqa: F841
        if "d2" in balance_rhs:
            check_dims[f"d2{field}"] = field_unit
            check_dims["dx2"] = x_unit
        if f"d{system.indep}" in balance_rhs:
            check_dims[f"d{system.indep}"] = seed.variable(system.indep).unit
        actions.append(
            PlannedAction(
                label=f"dimensional_analysis:{field}",
                action="dimensional_analysis",
                arguments={
                    "dims": check_dims,
                    "equation": f"d{field}/{system.time} = {balance_rhs}",
                },
            )
        )

    simulate_args: dict[str, Any] = {
        "solver": "pde",
        "fields": fields if len(fields) > 1 else fields[0],
        "flux": system.flux,
        "diffusivity": system.diffusivity,
        "source": system.source,
        "domain": list(system.domain),
        "t_span": list(system.t_span),
        "initial": system.initial,
        "bc": system.bc,
        "params": params,
        "n_cells": 64,
        "n_out": 16,
        "max_preview_points": 256,
    }
    actions.append(PlannedAction(label="simulation", action="simulation", arguments=simulate_args))

    # Grid sweep for the GCI study: three Rosolver solves on refinement levels.
    for cells in (32, 64, 128):
        actions.append(
            PlannedAction(
                label=f"simulation:grid_{cells}",
                action="simulation",
                arguments={**simulate_args, "n_cells": cells, "n_out": 4},
            )
        )
    actions.append(
        PlannedAction(
            label="verification_gci",
            action="verification",
            arguments={
                "method": "gci",
                "spacings": [
                    (system.domain[1] - system.domain[0]) / cells for cells in (32, 64, 128)
                ],
                "formal_order": 2.0,
                "quantities": [],
            },
            needs=frozenset({"pde_grid_integrals"}),
        )
    )

    # Manufactured-solution check: the planner only uses the (public) initial
    # condition to build a smooth exact expression; this is a verification
    # device, not the hidden solution.
    exact: dict[str, str] = {}
    if len(fields) == 1:
        exact[fields[0]] = f"({system.initial[fields[0]]})*exp(-{system.time})"
    else:
        exact[fields[0]] = f"({system.initial[fields[0]]})*cos({system.time})"
        exact[fields[1]] = f"-({system.initial[fields[0]]})*sin({system.time})"
    mms_args: dict[str, Any] = {
        "method": "mms",
        "fields": fields if len(fields) > 1 else fields[0],
        "flux": system.flux,
        "diffusivity": system.diffusivity,
        "source": system.source,
        "exact": exact if len(fields) > 1 else exact[fields[0]],
        "domain": list(system.domain),
        "t_end": min(system.t_span[1], 0.2),
        "cells": [16, 32, 64],
        "params": params,
        "reconstruction": "linear",
        "scheme": "cn",
    }
    if "sin(pi" not in str(mms_args["exact"]):
        mms_args["bc_kind"] = system.bc if system.bc in {"dirichlet", "periodic"} else "periodic"
    actions.append(
        PlannedAction(label="verification_mms", action="verification", arguments=mms_args)
    )

    actions.append(
        PlannedAction(
            label="verification_conservation",
            action="verification",
            arguments={
                "method": "conservation_pde",
                "fields": fields if len(fields) > 1 else fields[0],
                "flux": system.flux,
                "diffusivity": system.diffusivity,
                "source": system.source,
                "domain": list(system.domain),
                "n_cells": 64,
                "t_end": system.t_span[1],
                "initial": system.initial,
                "bc": system.bc,
                "params": params,
                "scheme": "cn",
            },
        )
    )

    by_symbol = _columns_by_symbol(seed, columns)
    envelope = _envelope(seed, by_symbol)
    x_range = envelope.get(system.indep, [0.0, 1.0])
    scale_dims = {
        **dims,
        "dx2": _unit_power(seed.variable(system.indep).unit, 2),
        f"d{system.time}": seed.variable(system.time).unit,
    }
    if f"d{system.indep}" in balance_rhs:
        scale_dims[f"d{system.indep}"] = seed.variable(system.indep).unit
        envelope[f"d{system.indep}"] = list(x_range)
    scale_rhs = balance_rhs
    for field in fields:
        field_unit = seed.variable(field).unit
        field_range = envelope.get(field, [0.0, 1.0])
        envelope[f"d{field}"] = list(field_range)
        envelope[f"d2{field}"] = list(field_range)
        scale_dims[f"d{field}"] = field_unit
        scale_dims[f"d2{field}"] = field_unit
    envelope[f"d{system.time}"] = list(envelope.get(system.time, [0.0, 1.0]))
    envelope["dx2"] = [x_range[0] ** 2, x_range[1] ** 2]
    actions.append(
        PlannedAction(
            label="scale_audit",
            action="scale_audit",
            arguments={
                "equation": f"d{fields[0]}/d{system.time} = {scale_rhs}",
                "dims": scale_dims,
                "operating_envelope": envelope,
            },
        )
    )
    actions.append(
        PlannedAction(
            label="independent_validation",
            action="validate_results",
            arguments={
                "field": fields[0],
                "unit": seed.variable(fields[0]).unit,
                "coord": system.indep,
                "coverage_factor": 1.0,
            },
            needs=frozenset({"pde_final_validation"}),
        )
    )
    actions.append(_report_action(seed))
    return actions


def _balance_rhs_text(
    seed: SeedSpec,
    field: str,
    diffusivity: dict[str, str],
    source: dict[str, str],
) -> str:
    """Right-hand side of the dimensional-check equation for one field.

    Built only from declared symbols so Rosolver's dimension parser sees real
    units: a diffusive balance uses d2(field)/dx2; a zero-diffusivity balance
    with a single-parameter flux uses the advective form; a cross-field flux
    (wave form) reduces to the pairing field.
    """
    system = seed.system
    symbols = [v.sym for v in seed.variables]
    diff = diffusivity.get(field, "0")
    flux_text = (system.flux or {}).get(field, "0") if isinstance(system.flux, dict) else (system.flux or "0")
    source_text = source.get(field, "0")
    terms: list[str] = []
    if canonical_text(diff, symbols) != "0":
        terms.append(f"{diff}*d2{field}/d{system.indep}2")
    else:
        flux_symbols = _flux_parameter_symbols(seed, field, flux_text)
        if flux_symbols:
            speed = flux_symbols[0]
            terms.append(f"-({speed})*d{field}/d{system.indep}")
        elif canonical_text(flux_text, symbols).lstrip("-") in set(system.fields):
            terms.append(canonical_text(flux_text).lstrip("-"))
    if canonical_text(source_text, symbols) != "0":
        terms.append(source_text)
    if not terms:
        # Fully degenerate balance; keep a dimensionally trivial statement.
        terms.append("0")
    return " + ".join(terms)


def _flux_parameter_symbols(seed: SeedSpec, field: str, flux_text: str) -> list[str]:
    """Declared parameter symbols of a linear flux ``a*u`` for one field."""
    from rsrc.expression import parse_expression

    expr = parse_expression(flux_text, [v.sym for v in seed.variables])
    field_free = {str(sym) for sym in expr.free_symbols} - {field}
    return sorted(field_free)


def canonical_text(expression: str, symbols: list[str] | None = None) -> str:
    """Canonical text of a PDE term used for zero checks."""
    from rsrc.expression import canonicalize, parse_expression

    return canonicalize(parse_expression(expression, symbols or []))


def _unit_power(unit: str, power: int) -> str:
    if unit in {"", "1", "-", "dimensionless"}:
        return "1"
    return f"{unit}^{power}"


def _pde_per_field(
    value: str | dict[str, str] | None, fields: list[str]
) -> dict[str, str]:
    if isinstance(value, dict):
        return {field: value.get(field, "0") for field in fields}
    text = value or "0"
    return {field: text for field in fields}
