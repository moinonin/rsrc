from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rsrc.expression import (
    ExpressionError,
    canonicalize,
    evaluate,
    expression_fingerprint,
    parse_expression,
)

SYMBOLS = ["a", "b", "c", "x", "y", "t", "y0", "k"]


def test_equivalent_expressions_share_canonical_form() -> None:
    first = parse_expression("a*x + b", SYMBOLS)
    second = parse_expression("b + a*x", SYMBOLS)
    assert canonicalize(first) == canonicalize(second)


def test_expression_fingerprint_is_stable() -> None:
    first = expression_fingerprint(parse_expression("a*x + b", SYMBOLS))
    second = expression_fingerprint(parse_expression("b + a*x", SYMBOLS))
    assert first == second


def test_unsafe_expressions_rejected() -> None:
    for candidate in (
        "__import__('os').system('id')",
        "open('/etc/passwd')",
        "foo(x)",
        "x + undeclared",
        "Derivative(x, x)",
    ):
        with pytest.raises(ExpressionError):
            parse_expression(candidate, SYMBOLS)


def test_evaluate_is_finite_and_checked() -> None:
    expression = parse_expression("a*x + b", SYMBOLS)
    assert evaluate(expression, {"a": 2, "b": 1, "x": 3}) == pytest.approx(7.0)
    with pytest.raises(ExpressionError):
        evaluate(expression, {"a": 2, "b": 1})


def test_ode_reference_is_finite() -> None:
    from rsrc.ground_truth.engine import generate_reference
    from rsrc.registry.loader import SeedRegistry

    seed = SeedRegistry(Path(__file__).resolve().parents[2] / "data" / "seeds").load(
        "damped_oscillator_001"
    )
    reference = generate_reference(seed, {"m": 1.0, "c": 0.4, "k": 4.0}, np.random.default_rng(1), 64)
    assert reference.columns == ["t", "x", "v"]
    assert np.all(np.isfinite(reference.arrays["x"]))
    assert reference.method.startswith("scipy")
