"""Safe SymPy expression handling and unit validation.

All generated expressions pass through here. RSRC never executes generated
Python and never calls ``eval`` on model or seed input.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from typing import Any

import sympy as sp
from rosolver.dimensions import Dimension

ALLOWED_FUNCTIONS = {
    sp.exp,
    sp.log,
    sp.sin,
    sp.cos,
    sp.tan,
    sp.asin,
    sp.acos,
    sp.atan,
    sp.sinh,
    sp.cosh,
    sp.tanh,
    sp.sqrt,
    sp.Abs,
    sp.Min,
    sp.Max,
    sp.Piecewise,
}

_ALLOWED_NAMES = {
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "sqrt": sp.sqrt,
    "Abs": sp.Abs,
    "Min": sp.Min,
    "Max": sp.Max,
    "pi": sp.pi,
    "E": sp.E,
    # Names emitted by SymPy's parser transforms.
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Symbol": sp.Symbol,
    "Tuple": sp.Tuple,
}


class ExpressionError(ValueError):
    """Raised when a seed expression is unsafe or malformed."""


class UnitError(ValueError):
    """Raised when a unit string is not in Rosolver's supported SI set."""


def parse_expression(text: str, allowed_symbols: Iterable[str]) -> sp.Expr:
    """Parse a math expression with a restricted symbol set and function whitelist."""
    symbols = list(allowed_symbols)
    local = {name: sp.Symbol(name, real=True) for name in symbols}
    try:
        expr = sp.parse_expr(
            text,
            local_dict=local,
            global_dict={"__builtins__": {}, **_ALLOWED_NAMES},
            evaluate=True,
        )
    except Exception as exc:  # sympy raises several parser exception types
        raise ExpressionError(f"invalid expression {text!r}: {exc}") from exc

    if not isinstance(expr, sp.Basic):
        raise ExpressionError(f"expression {text!r} did not produce a symbolic expression")

    unknown = {str(sym) for sym in expr.free_symbols} - set(symbols)
    if unknown:
        raise ExpressionError(f"expression references undeclared symbols: {sorted(unknown)}")

    for function in expr.atoms(sp.Function):
        if function.func not in ALLOWED_FUNCTIONS:
            raise ExpressionError(f"function {function.func.__name__} is not allowed")

    if expr.has(sp.Derivative, sp.Integral, sp.Limit):
        raise ExpressionError("derivatives, integrals, and limits must be declared in the system schema")
    return expr


def canonicalize(expr: sp.Expr) -> str:
    """Canonical string used for equivalence and fingerprints."""
    return sp.sstr(sp.simplify(expr))


def expression_fingerprint(expr: sp.Expr, symbol_roles: Mapping[str, str] | None = None) -> str:
    """Stable fingerprint of an expression, optionally normalized by symbol role."""
    payload = canonicalize(expr)
    if symbol_roles:
        payload += "|" + "|".join(f"{k}:{symbol_roles[k]}" for k in sorted(symbol_roles))
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()


def validate_unit(unit: str) -> str:
    """Validate a unit against Rosolver's supported SI vocabulary."""
    normalized = unit.strip()
    if normalized in {"", "1", "-", "dimensionless"}:
        return normalized or "1"
    try:
        Dimension.from_unit(normalized, strict=True)
    except Exception as exc:
        raise UnitError(f"unsupported unit {unit!r}: {exc}") from exc
    return normalized


def evaluate(expr: sp.Expr, values: Mapping[str, float]) -> float:
    """Evaluate a scalar expression with explicit substitutions."""
    missing = {str(sym) for sym in expr.free_symbols} - set(values)
    if missing:
        raise ExpressionError(f"missing values for symbols: {sorted(missing)}")
    mapping = {sym: values[str(sym)] for sym in expr.free_symbols}
    result = float(expr.subs(mapping).evalf())
    if result != result or result in {float("inf"), float("-inf")}:
        raise ExpressionError("expression evaluated to a non-finite value")
    return result


def lambdify(expr: sp.Expr, arguments: list[str]):
    """Lambdify an expression over ordered argument names."""
    return sp.lambdify([sp.Symbol(a, real=True) for a in arguments], expr, modules=["numpy"])


def symbols_for(seed_variables: Iterable[Any]) -> list[str]:
    return [variable.sym for variable in seed_variables]
