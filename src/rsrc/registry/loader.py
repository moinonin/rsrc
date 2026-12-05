"""Seed registry: loading, validation, versioning, and fingerprints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import sympy as sp
import yaml
from sympy.core.relational import Relational

from rsrc.expression import (
    ExpressionError,
    UnitError,
    canonicalize,
    expression_fingerprint,
    parse_expression,
    validate_unit,
)
from rsrc.schemas.models import SeedSpec


class SeedError(ValueError):
    """Raised when a seed cannot be loaded or validated."""


class SeedRegistry:
    """Filesystem-backed registry of versioned YAML seeds."""

    def __init__(self, root: Path | str = "data/seeds") -> None:
        self.root = Path(root)

    def paths(self) -> list[Path]:
        return sorted(self.root.glob("*.yaml")) + sorted(self.root.glob("*.yml"))

    def load(self, seed_id: str) -> SeedSpec:
        for path in self.paths():
            data = yaml.safe_load(path.read_text())
            if isinstance(data, dict) and data.get("seed_id") == seed_id:
                return self._from_dict(data, path)
        raise SeedError(f"seed not found: {seed_id}")

    def load_all(self) -> list[SeedSpec]:
        seeds: list[SeedSpec] = []
        seen: set[str] = set()
        for path in self.paths():
            try:
                data = yaml.safe_load(path.read_text())
            except yaml.YAMLError as exc:
                raise SeedError(f"{path}: invalid YAML: {exc}") from exc
            if not isinstance(data, dict):
                raise SeedError(f"{path}: seed file must contain a mapping")
            seed = self._from_dict(data, path)
            if seed.seed_id in seen:
                raise SeedError(f"duplicate seed_id {seed.seed_id!r}")
            seen.add(seed.seed_id)
            seeds.append(seed)
        return seeds

    def _from_dict(self, data: dict, path: Path) -> SeedSpec:
        try:
            seed = SeedSpec.model_validate(data)
        except Exception as exc:
            raise SeedError(f"{path}: schema validation failed: {exc}") from exc
        try:
            validate_seed(seed)
        except (SeedError, ExpressionError, UnitError, ValueError) as exc:
            raise SeedError(f"{path}: {exc}") from exc
        return seed

    def by_domain(self) -> dict[str, list[SeedSpec]]:
        out: dict[str, list[SeedSpec]] = {}
        for seed in self.load_all():
            out.setdefault(seed.domain, []).append(seed)
        return out


def _allowed_symbols(seed: SeedSpec) -> list[str]:
    return [variable.sym for variable in seed.variables]


def validate_seed(seed: SeedSpec) -> None:
    """Deep validation beyond the Pydantic shape checks."""
    symbols = _allowed_symbols(seed)
    if len(set(symbols)) != len(symbols):
        raise SeedError("variable symbols must be unique")

    for variable in seed.variables:
        validate_unit(variable.unit)
        if variable.role == "independent" and variable.domain is None:
            raise SeedError(f"independent variable {variable.name!r} requires a domain")

    for name, parameter in seed.parameters.items():
        validate_unit(parameter.unit)
        variable = seed.variable(name)
        if variable.domain is not None:
            if parameter.lower_bound is None:
                parameter.lower_bound = variable.domain.minimum
            if parameter.upper_bound is None:
                parameter.upper_bound = variable.domain.maximum

    if seed.system.type == "explicit":
        assert seed.system.expression is not None
        expression = parse_expression(seed.system.expression, symbols)
        if seed.system.dependent is None:
            raise SeedError("explicit seed requires a dependent variable")
        if seed.system.dependent not in symbols:
            raise SeedError("dependent variable is not declared")
        # The dependent variable may not appear on the right-hand side.
        dependent_symbols = {str(s) for s in expression.free_symbols}
        if seed.system.dependent in dependent_symbols:
            raise SeedError("explicit expression must not reference its own dependent variable")
    else:
        state = set(seed.system.state)
        if seed.system.indep not in symbols:
            raise SeedError("ode independent variable is not declared")
        for state_name, rhs in seed.system.rhs.items():
            expression = parse_expression(rhs, symbols)
            referenced = {str(s) for s in expression.free_symbols}
            if state_name not in referenced and not rhs.strip().isdigit():
                # A constant derivative is allowed; everything else should use declared state.
                pass
        if state - set(symbols):
            raise SeedError("ode state variables must be declared")

    for constraint in seed.constraints:
        expression = parse_expression(constraint, symbols)
        if not isinstance(expression, Relational):
            raise SeedError(f"constraint is not a relation: {constraint!r}")

    if seed.generation.sample_count < 2:
        raise SeedError("sample_count must be at least 2")


def seed_fingerprint(seed: SeedSpec) -> str:
    """Family fingerprint: canonical math + role-normalized variables + lineage."""
    roles = {variable.sym: variable.role for variable in seed.variables}
    if seed.system.type == "explicit":
        assert seed.system.expression is not None
        expr = parse_expression(seed.system.expression, _allowed_symbols(seed))
        payload = canonicalize(expr)
    else:
        canonical_rhs = []
        for state in seed.system.state:
            expr = parse_expression(seed.system.rhs[state], _allowed_symbols(seed))
            canonical_rhs.append(f"{state}:{canonicalize(expr)}")
        payload = ";".join(canonical_rhs)
    payload += "|" + "|".join(f"{k}:{roles[k]}" for k in sorted(roles))
    payload += "|" + seed.domain
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()


def config_hash(config: dict) -> str:
    """Stable hash of a generation configuration."""
    return "sha256:" + hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def seed_hash(seeds: Iterable[SeedSpec]) -> str:
    lines = [f"{seed.seed_id}@{seed.version}" for seed in sorted(seeds, key=lambda s: s.seed_id)]
    return "sha256:" + hashlib.sha256("\n".join(lines).encode()).hexdigest()


def constraint_violations(seed: SeedSpec, values: dict[str, float]) -> list[str]:
    """Return constraint expressions that fail for the supplied values."""
    violations: list[str] = []
    symbols = _allowed_symbols(seed)
    for constraint in seed.constraints:
        expression = parse_expression(constraint, symbols)
        mapping = {sym: values[str(sym)] for sym in expression.free_symbols if str(sym) in values}
        if not mapping:
            violations.append(constraint)
            continue
        result = expression.subs(mapping)
        if result is sp.false or result == False:  # noqa: E712 - SymPy boolean
            violations.append(constraint)
    return violations


def expression_fingerprint_for_seed(seed: SeedSpec) -> str:
    roles = {variable.sym: variable.role for variable in seed.variables}
    if seed.system.type == "explicit":
        assert seed.system.expression is not None
        return expression_fingerprint(
            parse_expression(seed.system.expression, _allowed_symbols(seed)), roles
        )
    expressions = [
        parse_expression(seed.system.rhs[state], _allowed_symbols(seed))
        for state in seed.system.state
    ]
    combined = sp.Tuple(*expressions)
    return expression_fingerprint(combined, roles)
