"""PDE ground-truth references: analytic templates are exact, FD reference converges."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from rsrc.ground_truth.engine import generate_reference
from rsrc.registry.loader import SeedRegistry

SEEDS_DIR_PARENT = None  # seeds are loaded from temporary files below

HEAT = {
    "seed_id": "heat_test",
    "version": "1.0.0",
    "domain": "heat_transfer",
    "problem_classes": ["pde_identification"],
    "system": {
        "type": "pde",
        "fields": ["T"],
        "flux": "0",
        "diffusivity": "alpha",
        "source": "0",
        "indep": "x",
        "time": "t",
        "domain": [0.0, 1.0],
        "t_span": [0.0, 0.1],
        "initial": {"T": "sin(pi*x)"},
        "bc": "dirichlet",
    },
    "variables": [
        {"name": "x", "role": "independent", "unit": "m", "domain": {"minimum": 0.0, "maximum": 1.0}},
        {"name": "t", "role": "independent", "unit": "s", "domain": {"minimum": 0.0, "maximum": 0.1}},
        {"name": "alpha", "role": "parameter", "unit": "m^2/s", "domain": {"minimum": 0.01, "maximum": 0.2}},
        {"name": "T", "role": "state", "unit": "K"},
    ],
    "parameters": {"alpha": {"unit": "m^2/s", "lower_bound": 0.01, "upper_bound": 0.2}},
    "ground_truth": {"kind": "analytical", "method": "pde_analytic_diffusion_sin"},
    "generation": {"sample_count": 200},
}

BURGERS = {
    **HEAT,
    "seed_id": "burgers_test",
    "system": {
        **HEAT["system"],
        "fields": ["u"],
        "flux": "u**2/2",
        "diffusivity": "nu",
        "initial": {"u": "sin(2*pi*x)"},
        "bc": "periodic",
        "t_span": [0.0, 0.2],
    },
    "variables": [
        HEAT["variables"][0],
        {**HEAT["variables"][1], "domain": {"minimum": 0.0, "maximum": 0.2}},
        {"name": "nu", "role": "parameter", "unit": "m^2/s", "domain": {"minimum": 0.005, "maximum": 0.02}},
        {"name": "u", "role": "state", "unit": "m/s"},
    ],
    "parameters": {"nu": {"unit": "m^2/s", "lower_bound": 0.005, "upper_bound": 0.02}},
    "ground_truth": {"kind": "numerical", "method": "fd_rk2_central_reference"},
}


def _load(tmp_path, seed: dict):
    path = tmp_path / f"{seed['seed_id']}.yaml"
    yaml.safe_dump(seed, path.open("w"))
    return SeedRegistry(tmp_path).load(seed["seed_id"])


def _final_slice(reference):
    t = reference.arrays[reference.columns[1]]
    mask = t == t.max()
    x = reference.arrays[reference.columns[0]][mask]
    fields = {c: reference.arrays[c][mask] for c in reference.columns[2:]}
    return x, fields, float(t.max())


def test_diffusion_sin_template_is_exact(tmp_path) -> None:
    seed = _load(tmp_path, HEAT)
    reference = generate_reference(seed, {"alpha": 0.05}, np.random.default_rng(0))
    x, fields, t_final = _final_slice(reference)
    exact = np.exp(-0.05 * np.pi**2 * t_final) * np.sin(np.pi * x)
    assert np.allclose(fields["T"], exact, atol=1e-12)


def test_burgers_fd_reference_conserves_and_converges(tmp_path) -> None:
    seed = _load(tmp_path, BURGERS)
    reference = generate_reference(seed, {"nu": 0.01}, np.random.default_rng(0))
    x, fields, _ = _final_slice(reference)
    # Periodic domain: the mass integral is conserved (zero for this initial data).
    assert abs(np.trapezoid(fields["u"], x)) < 1e-10
    convergence = reference.diagnostics["reference_convergence"]["u"]
    assert convergence < 0.01


def test_burgers_reference_is_reproducible(tmp_path) -> None:
    seed = _load(tmp_path, BURGERS)
    first = generate_reference(seed, {"nu": 0.01}, np.random.default_rng(7))
    second = generate_reference(seed, {"nu": 0.01}, np.random.default_rng(7))
    assert first.checksum() == second.checksum()


@pytest.mark.parametrize(
    ("method", "rate"),
    [("pde_analytic_diffusion_sin", 0.05)],
)
def test_unknown_template_is_rejected(tmp_path, method: str, rate: float) -> None:
    bad = {**HEAT, "seed_id": "bad_template", "ground_truth": {"kind": "analytical", "method": "made_up"}}
    seed = _load(tmp_path, bad)
    from rsrc.ground_truth.engine import GroundTruthError

    with pytest.raises(GroundTruthError):
        generate_reference(seed, {"alpha": rate}, np.random.default_rng(0))
