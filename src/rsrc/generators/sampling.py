"""Parameter and independent-variable sampling."""

from __future__ import annotations

import numpy as np

from rsrc.schemas.models import DomainSpec, ParameterSpec, SeedSpec


class SamplingError(ValueError):
    pass


def sample_domain(
    name: str,
    domain: DomainSpec,
    size: int,
    rng: np.random.Generator,
    sampler: str = "uniform",
) -> np.ndarray:
    low = domain.minimum
    high = domain.maximum
    if low is None or high is None:
        raise SamplingError(f"variable {name!r} requires finite domain bounds")
    if low == high:
        return np.full(size, float(low))
    if sampler == "loguniform":
        if low <= 0:
            raise SamplingError(f"loguniform sampling requires a positive lower bound for {name!r}")
        return np.exp(rng.uniform(np.log(low), np.log(high), size=size))
    if sampler == "integer":
        return rng.integers(int(np.ceil(low)), int(np.floor(high)) + 1, size=size).astype(float)
    return rng.uniform(low, high, size=size)


def sample_parameter(
    name: str,
    parameter: ParameterSpec,
    fallback: DomainSpec | None,
    rng: np.random.Generator,
) -> float:
    if parameter.true_value is not None:
        return float(parameter.true_value)
    low = parameter.lower_bound if parameter.lower_bound is not None else (
        fallback.minimum if fallback else None
    )
    high = parameter.upper_bound if parameter.upper_bound is not None else (
        fallback.maximum if fallback else None
    )
    if low is None or high is None:
        raise SamplingError(f"parameter {name!r} requires bounds or a true_value")
    if low == high:
        return float(low)
    if parameter.distribution == "loguniform":
        if low <= 0:
            raise SamplingError(f"loguniform parameter {name!r} requires a positive lower bound")
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))
    if parameter.distribution == "integer":
        return float(rng.integers(int(np.ceil(low)), int(np.floor(high)) + 1))
    return float(rng.uniform(low, high))


def sample_parameters(
    seed: SeedSpec,
    rng: np.random.Generator,
    *,
    reveal_true: bool = False,
) -> dict[str, float]:
    """Sample all declared parameters. ``reveal_true`` is evaluation-only."""
    values: dict[str, float] = {}
    for name, parameter in seed.parameters.items():
        variable = seed.variable(name)
        if reveal_true and parameter.true_value is not None:
            values[name] = float(parameter.true_value)
        else:
            values[name] = sample_parameter(name, parameter, variable.domain, rng)
    return values
