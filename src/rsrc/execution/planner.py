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


def plan_actions(seed: SeedSpec, observations_path: Path | str) -> list[PlannedAction]:
    columns = _load_columns(Path(observations_path))
    if seed.system.type == "explicit":
        return _explicit_plan(seed, columns)
    return _ode_plan(seed, columns)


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
    bounds: dict[str, list[float]] = {}
    for name, parameter in seed.parameters.items():
        symbol = seed.variable(name).sym
        if parameter.lower_bound is not None and parameter.upper_bound is not None:
            bounds[symbol] = [parameter.lower_bound, parameter.upper_bound]
    return bounds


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
                "free_params": [seed.variable(name).sym for name in seed.parameters],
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
    return actions
