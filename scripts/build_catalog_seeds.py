"""Generate launch and scale seed YAML files from a compact catalog.

Run from the repository root:

    PYTHONPATH=src .venv/bin/python scripts/build_catalog_seeds.py

The script is idempotent: existing seed files are left untouched. Each catalog
entry becomes one versioned YAML seed under ``data/seeds``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ROOT / "data" / "seeds"


def _domain(low: float, high: float) -> dict[str, float]:
    return {"minimum": low, "maximum": high}


def _var(
    name: str,
    role: str,
    unit: str = "1",
    description: str = "",
    domain: dict[str, float] | None = None,
    sampler: str = "uniform",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": name,
        "symbol": name,
        "role": role,
        "unit": unit,
        "description": description,
    }
    if domain is not None:
        payload["domain"] = domain
    if sampler != "uniform":
        payload["sampler"] = sampler
    return payload


def _param(
    name: str,
    unit: str,
    low: float,
    high: float,
    description: str = "",
    distribution: str = "uniform",
) -> dict[str, Any]:
    return {
        "unit": unit,
        "description": description,
        "lower_bound": low,
        "upper_bound": high,
        "distribution": distribution,
    }


def explicit(
    seed_id: str,
    domain: str,
    description: str,
    expression: str,
    dependent: str,
    variables: list[dict[str, Any]],
    parameters: dict[str, dict[str, Any]],
    *,
    problem_classes: list[str] | None = None,
    constraints: list[str] | None = None,
    assumptions: list[str] | None = None,
    sample_count: int = 200,
) -> dict[str, Any]:
    return {
        "seed_id": seed_id,
        "version": "1.0.0",
        "domain": domain,
        "description": description,
        "problem_classes": problem_classes
        or ["equation_discovery", "parameter_estimation"],
        "system": {"type": "explicit", "expression": expression, "dependent": dependent},
        "variables": variables,
        "parameters": parameters,
        "constraints": constraints or [],
        "validity": {
            "assumptions": assumptions or ["Observations are independent"],
            "regime": "declared variable domains",
        },
        "ground_truth": {
            "kind": "analytical",
            "verification": ["symbolic", "numerical"],
            "invariants": [],
        },
        "generation": {
            "enabled": True,
            "version": "1.0.0",
            "sample_count": sample_count,
            "noise_model": "gaussian",
            "noise_level": 0.01,
            "relative_noise": True,
            "missing_rate": 0.0,
            "outlier_rate": 0.0,
            "sampler": "uniform",
            "scenario": "baseline",
        },
        "rosolver": {
            "expected_tools": [
                "check_dimensions",
                "formulate",
                "calibrate",
                "rank_candidates",
                "validate_results",
                "report",
            ],
            "action_plan": [
                "dimensional_analysis",
                "formulation",
                "calibration",
                "rank_candidates",
                "independent_validation",
                "report",
            ],
        },
    }


def ode(
    seed_id: str,
    domain: str,
    description: str,
    state: list[str],
    rhs: dict[str, str],
    indep: str,
    t_span: tuple[float, float],
    y0: dict[str, float],
    variables: list[dict[str, Any]],
    parameters: dict[str, dict[str, Any]],
    *,
    problem_classes: list[str] | None = None,
    constraints: list[str] | None = None,
    assumptions: list[str] | None = None,
    sample_count: int = 256,
) -> dict[str, Any]:
    return {
        "seed_id": seed_id,
        "version": "1.0.0",
        "domain": domain,
        "description": description,
        "problem_classes": problem_classes
        or ["differential_equation_identification", "parameter_estimation"],
        "system": {
            "type": "ode",
            "state": state,
            "rhs": rhs,
            "indep": indep,
            "t_span": list(t_span),
            "y0": y0,
        },
        "variables": variables,
        "parameters": parameters,
        "constraints": constraints or [],
        "validity": {
            "assumptions": assumptions or ["Deterministic dynamics"],
            "regime": f"{indep} in [{t_span[0]}, {t_span[1]}]",
        },
        "ground_truth": {
            "kind": "numerical",
            "method": "scipy_solve_ivp_dop853",
            "verification": ["convergence", "invariant"],
            "rtol": 1.0e-10,
            "atol": 1.0e-12,
            "invariants": [],
        },
        "generation": {
            "enabled": True,
            "version": "1.0.0",
            "sample_count": sample_count,
            "noise_model": "gaussian",
            "noise_level": 0.01,
            "relative_noise": True,
            "missing_rate": 0.0,
            "outlier_rate": 0.0,
            "sampler": "uniform",
            "scenario": "baseline",
        },
        "rosolver": {
            "expected_tools": [
                "check_dimensions",
                "simulate",
                "verify",
                "validate_results",
                "report",
            ],
            "action_plan": [
                "dimensional_analysis",
                "simulation",
                "stiffness_analysis",
                "independent_validation",
                "report",
            ],
        },
    }


CATALOG: list[dict[str, Any]] = [
    # ---------------------------------------------------------------- mechanics
    explicit(
        "kinematics_velocity_001",
        "mechanics",
        "Recover the velocity of a uniformly accelerating body from time and velocity observations.",
        "u + a*t",
        "v",
        [
            _var("t", "independent", "s", "Time", _domain(0.0, 10.0)),
            _var("u", "parameter", "m/s", "Initial velocity", _domain(-10.0, 10.0)),
            _var("a", "parameter", "m/s^2", "Acceleration", _domain(-5.0, 5.0)),
            _var("v", "dependent", "m/s", "Velocity"),
        ],
        {
            "u": _param("u", "m/s", -10.0, 10.0, "Initial velocity"),
            "a": _param("a", "m/s^2", -5.0, 5.0, "Acceleration"),
        },
        assumptions=["Constant acceleration", "Motion in one dimension"],
    ),
    explicit(
        "kinematics_position_001",
        "mechanics",
        "Recover position under constant acceleration from time and position observations.",
        "u*t + 0.5*a*t**2",
        "s",
        [
            _var("t", "independent", "s", "Time", _domain(0.0, 10.0)),
            _var("u", "parameter", "m/s", "Initial velocity", _domain(-5.0, 5.0)),
            _var("a", "parameter", "m/s^2", "Acceleration", _domain(-3.0, 3.0)),
            _var("s", "dependent", "m", "Position"),
        ],
        {
            "u": _param("u", "m/s", -5.0, 5.0, "Initial velocity"),
            "a": _param("a", "m/s^2", -3.0, 3.0, "Acceleration"),
        },
        assumptions=["Constant acceleration", "Motion in one dimension"],
    ),
    explicit(
        "hooke_law_001",
        "mechanics",
        "Recover the spring constant from displacement and restoring-force observations.",
        "-k*x",
        "F",
        [
            _var("x", "independent", "m", "Displacement", _domain(-2.0, 2.0)),
            _var("k", "parameter", "kg/s^2", "Spring constant", _domain(1.0, 50.0)),
            _var("F", "dependent", "kg*m/s^2", "Restoring force"),
        ],
        {"k": _param("k", "kg/s^2", 1.0, 50.0, "Spring constant")},
        assumptions=["Linear elastic regime", "Massless ideal spring"],
        constraints=["k > 0"],
    ),
    # ----------------------------------------------------------- electromagnetism
    explicit(
        "ohms_law_001",
        "electromagnetism",
        "Recover resistance from current and voltage observations.",
        "I*R",
        "V",
        [
            _var("I", "independent", "A", "Current", _domain(0.01, 2.0)),
            _var("R", "parameter", "V/A", "Resistance", _domain(1.0, 100.0)),
            _var("V", "dependent", "V", "Voltage"),
        ],
        {"R": _param("R", "V/A", 1.0, 100.0, "Resistance")},
        assumptions=["Ohmic conductor", "Constant temperature"],
        constraints=["R > 0"],
    ),
    # -------------------------------------------------------------------- waves
    explicit(
        "snell_law_001",
        "waves",
        "Recover refractive indices from incidence and refraction angle observations.",
        "asin((n1/n2)*sin(theta1))",
        "theta2",
        [
            _var("theta1", "independent", "1", "Incidence angle (radians)", _domain(0.0, 1.0)),
            _var("n1", "parameter", "1", "Incident refractive index", _domain(1.0, 1.5)),
            _var("n2", "parameter", "1", "Refracted refractive index", _domain(1.6, 2.0)),
            _var("theta2", "dependent", "1", "Refraction angle (radians)"),
        ],
        {
            "n1": _param("n1", "1", 1.0, 1.5, "Incident refractive index"),
            "n2": _param("n2", "1", 1.6, 2.0, "Refracted refractive index"),
        },
        assumptions=["Planar interface", "Isotropic media", "n1 < n2"],
        constraints=["n1 < n2"],
    ),
    explicit(
        "doppler_001",
        "waves",
        "Recover source frequency and wave speed from observed frequency and source velocity.",
        "f_s*(v/(v - v_s))",
        "f_obs",
        [
            _var("v_s", "independent", "m/s", "Source velocity", _domain(0.0, 20.0)),
            _var("f_s", "parameter", "1/s", "Source frequency", _domain(100.0, 1000.0)),
            _var("v", "parameter", "m/s", "Wave speed", _domain(30.0, 50.0)),
            _var("f_obs", "dependent", "1/s", "Observed frequency"),
        ],
        {
            "f_s": _param("f_s", "1/s", 100.0, 1000.0, "Source frequency"),
            "v": _param("v", "m/s", 30.0, 50.0, "Wave speed"),
        },
        assumptions=["Source moving toward observer", "Still medium"],
    ),
    # ------------------------------------------------------------------ quantum
    explicit(
        "photoelectric_001",
        "quantum",
        "Recover Planck's constant and the work function from frequency and stopping-potential observations.",
        "h*f - phi",
        "K",
        [
            _var("f", "independent", "1/s", "Photon frequency", _domain(1000.0, 10000.0)),
            _var("h", "parameter", "kg*m^2/s", "Planck constant proxy", _domain(1.0e-4, 1.0e-3)),
            _var("phi", "parameter", "kg*m^2/s^2", "Work function", _domain(0.1, 1.0)),
            _var("K", "dependent", "kg*m^2/s^2", "Maximum kinetic energy"),
        ],
        {
            "h": _param("h", "kg*m^2/s", 1.0e-4, 1.0e-3, "Planck constant proxy"),
            "phi": _param("phi", "kg*m^2/s^2", 0.1, 1.0, "Work function"),
        },
        assumptions=["Single-photon absorption", "Negligible thermal effects"],
    ),
    explicit(
        "de_broglie_001",
        "quantum",
        "Recover the de Broglie wavelength scaling from momentum observations.",
        "h/p",
        "lam",
        [
            _var("p", "independent", "kg*m/s", "Momentum", _domain(0.02, 1.0)),
            _var("h", "parameter", "J*s", "Planck constant proxy", _domain(1.0e-4, 1.0e-3)),
            _var("lam", "dependent", "m", "Wavelength"),
        ],
        {"h": _param("h", "J*s", 1.0e-4, 1.0e-3, "Planck constant proxy")},
        assumptions=["Non-relativistic particle"],
    ),
    # ------------------------------------------------------ math and statistics
    explicit(
        "power_law_001",
        "algebra",
        "Recover the scale and exponent of a power law from input-output observations.",
        "a*x**b",
        "y",
        [
            _var("x", "independent", "1", "Input", _domain(0.1, 10.0), sampler="loguniform"),
            _var("a", "parameter", "1", "Scale", _domain(0.1, 10.0)),
            _var("b", "parameter", "1", "Exponent", _domain(0.5, 3.0)),
            _var("y", "dependent", "1", "Response"),
        ],
        {
            "a": _param("a", "1", 0.1, 10.0, "Scale"),
            "b": _param("b", "1", 0.5, 3.0, "Exponent"),
        },
        assumptions=["Positive input domain", "Power-law regime"],
    ),
    explicit(
        "exponential_growth_001",
        "calculus",
        "Recover the initial value and growth rate of an exponential process.",
        "y0*exp(k*t)",
        "y",
        [
            _var("t", "independent", "s", "Time", _domain(0.0, 10.0)),
            _var("y0", "parameter", "1", "Initial value", _domain(1.0, 10.0)),
            _var("k", "parameter", "1/s", "Growth rate", _domain(0.05, 1.0)),
            _var("y", "dependent", "1", "Response"),
        ],
        {
            "y0": _param("y0", "1", 1.0, 10.0, "Initial value"),
            "k": _param("k", "1/s", 0.05, 1.0, "Growth rate"),
        },
        assumptions=["Constant relative growth rate"],
    ),
    explicit(
        "logistic_curve_001",
        "calculus",
        "Recover carrying capacity, rate, and midpoint of a logistic curve.",
        "K/(1 + exp(-r*(t - t0)))",
        "y",
        [
            _var("t", "independent", "s", "Time", _domain(0.0, 20.0)),
            _var("K", "parameter", "1", "Carrying capacity", _domain(10.0, 100.0)),
            _var("r", "parameter", "1/s", "Growth rate", _domain(0.1, 2.0)),
            _var("t0", "parameter", "s", "Midpoint time", _domain(5.0, 15.0)),
            _var("y", "dependent", "1", "Response"),
        ],
        {
            "K": _param("K", "1", 10.0, 100.0, "Carrying capacity"),
            "r": _param("r", "1/s", 0.1, 2.0, "Growth rate"),
            "t0": _param("t0", "s", 5.0, 15.0, "Midpoint time"),
        },
        assumptions=["Saturating growth", "Single inflection point"],
        constraints=["K > 0", "r > 0"],
    ),
    explicit(
        "michaelis_menten_001",
        "chemistry",
        "Recover maximum rate and half-saturation constant from substrate and rate observations.",
        "Vmax*S/(Km + S)",
        "v",
        [
            _var("S", "independent", "1", "Substrate concentration", _domain(0.1, 10.0)),
            _var("Vmax", "parameter", "1", "Maximum rate", _domain(1.0, 10.0)),
            _var("Km", "parameter", "1", "Half-saturation constant", _domain(0.5, 5.0)),
            _var("v", "dependent", "1", "Reaction rate"),
        ],
        {
            "Vmax": _param("Vmax", "1", 1.0, 10.0, "Maximum rate"),
            "Km": _param("Km", "1", 0.5, 5.0, "Half-saturation constant"),
        },
        assumptions=["Enzyme saturation", "Well-mixed reactor"],
        constraints=["Vmax > 0", "Km > 0"],
    ),
    explicit(
        "gaussian_curve_001",
        "statistics",
        "Recover amplitude, centre, and width of a Gaussian peak.",
        "A*exp(-(x - mu)**2/(2*sigma**2))",
        "y",
        [
            _var("x", "independent", "1", "Input", _domain(-5.0, 5.0)),
            _var("A", "parameter", "1", "Amplitude", _domain(1.0, 10.0)),
            _var("mu", "parameter", "1", "Centre", _domain(-2.0, 2.0)),
            _var("sigma", "parameter", "1", "Width", _domain(0.5, 2.0)),
            _var("y", "dependent", "1", "Response"),
        ],
        {
            "A": _param("A", "1", 1.0, 10.0, "Amplitude"),
            "mu": _param("mu", "1", -2.0, 2.0, "Centre"),
            "sigma": _param("sigma", "1", 0.5, 2.0, "Width"),
        },
        assumptions=["Symmetric peak", "Independent observations"],
        constraints=["A > 0", "sigma > 0"],
    ),
    explicit(
        "trigonometric_001",
        "waves",
        "Recover amplitude, angular frequency, and phase of a sinusoid.",
        "A*sin(omega*t + phi)",
        "y",
        [
            _var("t", "independent", "s", "Time", _domain(0.0, 10.0)),
            _var("A", "parameter", "1", "Amplitude", _domain(1.0, 10.0)),
            _var("omega", "parameter", "1/s", "Angular frequency", _domain(0.5, 3.0)),
            _var("phi", "parameter", "1", "Phase (radians)", _domain(-3.0, 3.0)),
            _var("y", "dependent", "1", "Displacement"),
        ],
        {
            "A": _param("A", "1", 1.0, 10.0, "Amplitude"),
            "omega": _param("omega", "1/s", 0.5, 3.0, "Angular frequency"),
            "phi": _param("phi", "1", -3.0, 3.0, "Phase"),
        },
        assumptions=["Single harmonic component", "Uniform sampling"],
    ),
    explicit(
        "normal_density_001",
        "statistics",
        "Recover mean and standard deviation of a normal density from sampled observations.",
        "(1/(sigma*sqrt(2*pi)))*exp(-(x - mu)**2/(2*sigma**2))",
        "f",
        [
            _var("x", "independent", "1", "Input", _domain(-5.0, 5.0)),
            _var("mu", "parameter", "1", "Mean", _domain(-2.0, 2.0)),
            _var("sigma", "parameter", "1", "Standard deviation", _domain(0.5, 2.0)),
            _var("f", "dependent", "1", "Density"),
        ],
        {
            "mu": _param("mu", "1", -2.0, 2.0, "Mean"),
            "sigma": _param("sigma", "1", 0.5, 2.0, "Standard deviation"),
        },
        assumptions=["Normal distribution", "Independent observations"],
        constraints=["sigma > 0"],
    ),
    # ------------------------------------------------------------ thermodynamics
    explicit(
        "newton_cooling_001",
        "thermodynamics",
        "Recover ambient temperature, initial temperature, and cooling rate from temperature observations.",
        "T_env + (T0 - T_env)*exp(-k*t)",
        "T",
        [
            _var("t", "independent", "s", "Time", _domain(0.0, 20.0)),
            _var("T_env", "parameter", "K", "Ambient temperature", _domain(280.0, 300.0)),
            _var("T0", "parameter", "K", "Initial temperature", _domain(320.0, 360.0)),
            _var("k", "parameter", "1/s", "Cooling rate", _domain(0.02, 0.5)),
            _var("T", "dependent", "K", "Temperature"),
        ],
        {
            "T_env": _param("T_env", "K", 280.0, 300.0, "Ambient temperature"),
            "T0": _param("T0", "K", 320.0, 360.0, "Initial temperature"),
            "k": _param("k", "1/s", 0.02, 0.5, "Cooling rate"),
        },
        assumptions=["Newton cooling law", "Constant ambient temperature"],
        constraints=["k > 0"],
    ),
    explicit(
        "arrhenius_001",
        "chemistry",
        "Recover pre-exponential factor and activation energy from temperature and rate observations.",
        "A*exp(-Ea/(R*T))",
        "k",
        [
            _var("T", "independent", "K", "Temperature", _domain(300.0, 600.0)),
            _var("A", "parameter", "1/s", "Pre-exponential factor", _domain(100.0, 10000.0)),
            _var("Ea", "parameter", "J/mol", "Activation energy", _domain(1000.0, 10000.0)),
            _var("R", "parameter", "J/(mol*K)", "Gas constant proxy", _domain(8.0, 8.5)),
            _var("k", "dependent", "1/s", "Rate constant"),
        ],
        {
            "A": _param("A", "1/s", 100.0, 10000.0, "Pre-exponential factor"),
            "Ea": _param("Ea", "J/mol", 1000.0, 10000.0, "Activation energy"),
            "R": _param("R", "J/(mol*K)", 8.0, 8.5, "Gas constant proxy"),
        },
        assumptions=["Single reaction pathway", "Arrhenius regime"],
        constraints=["A > 0", "Ea > 0"],
    ),
    explicit(
        "rc_charge_001",
        "electromagnetism",
        "Recover final charge and time constant of a charging capacitor.",
        "Q*(1 - exp(-t/tau))",
        "q",
        [
            _var("t", "independent", "s", "Time", _domain(0.0, 10.0)),
            _var("Q", "parameter", "C", "Final charge", _domain(0.001, 0.01)),
            _var("tau", "parameter", "s", "Time constant", _domain(0.5, 5.0)),
            _var("q", "dependent", "C", "Charge"),
        ],
        {
            "Q": _param("Q", "C", 0.001, 0.01, "Final charge"),
            "tau": _param("tau", "s", 0.5, 5.0, "Time constant"),
        },
        assumptions=["Ideal RC circuit", "Zero initial charge"],
        constraints=["Q > 0", "tau > 0"],
    ),
    # --------------------------------------------------------------------- ODEs
    ode(
        "newton_cooling_ode_001",
        "thermodynamics",
        "Identify the cooling rate and ambient temperature of a cooling body from temperature trajectories.",
        ["T"],
        {"T": "-k*(T - T_env)"},
        "t",
        (0.0, 20.0),
        {"T": 350.0},
        [
            _var("t", "independent", "s", "Time", _domain(0.0, 20.0)),
            _var("k", "parameter", "1/s", "Cooling rate", _domain(0.02, 0.5)),
            _var("T_env", "parameter", "K", "Ambient temperature", _domain(280.0, 300.0)),
            _var("T", "state", "K", "Temperature"),
        ],
        {
            "k": _param("k", "1/s", 0.02, 0.5, "Cooling rate"),
            "T_env": _param("T_env", "K", 280.0, 300.0, "Ambient temperature"),
        },
        assumptions=["Newton cooling law", "Constant ambient temperature"],
        constraints=["k > 0"],
    ),
    ode(
        "radioactive_decay_ode_001",
        "quantum",
        "Identify the decay constant of a radioactive sample from activity trajectories.",
        ["N"],
        {"N": "-lam*N"},
        "t",
        (0.0, 20.0),
        {"N": 1000.0},
        [
            _var("t", "independent", "s", "Time", _domain(0.0, 20.0)),
            _var("lam", "parameter", "1/s", "Decay constant", _domain(0.02, 0.5)),
            _var("N", "state", "1", "Number of nuclei"),
        ],
        {"lam": _param("lam", "1/s", 0.02, 0.5, "Decay constant")},
        assumptions=["First-order decay", "Closed sample"],
        constraints=["lam > 0"],
    ),
    ode(
        "logistic_growth_ode_001",
        "dynamical_systems",
        "Identify intrinsic growth rate and carrying capacity from logistic population trajectories.",
        ["N"],
        {"N": "r*N*(1 - N/K)"},
        "t",
        (0.0, 20.0),
        {"N": 1.0},
        [
            _var("t", "independent", "s", "Time", _domain(0.0, 20.0)),
            _var("r", "parameter", "1/s", "Intrinsic growth rate", _domain(0.1, 1.0)),
            _var("K", "parameter", "1", "Carrying capacity", _domain(10.0, 100.0)),
            _var("N", "state", "1", "Population"),
        ],
        {
            "r": _param("r", "1/s", 0.1, 1.0, "Intrinsic growth rate"),
            "K": _param("K", "1", 10.0, 100.0, "Carrying capacity"),
        },
        assumptions=["Logistic growth", "Constant environment"],
        constraints=["r > 0", "K > 0"],
    ),
    ode(
        "first_order_kinetics_ode_001",
        "chemistry",
        "Identify the rate constant of a first-order reaction from concentration trajectories.",
        ["C"],
        {"C": "-k*C"},
        "t",
        (0.0, 20.0),
        {"C": 1.0},
        [
            _var("t", "independent", "s", "Time", _domain(0.0, 20.0)),
            _var("k", "parameter", "1/s", "Rate constant", _domain(0.02, 0.5)),
            _var("C", "state", "1", "Concentration"),
        ],
        {"k": _param("k", "1/s", 0.02, 0.5, "Rate constant")},
        assumptions=["First-order kinetics", "Well-mixed reactor"],
        constraints=["k > 0"],
    ),
    ode(
        "second_order_kinetics_ode_001",
        "chemistry",
        "Identify the rate constant of a second-order reaction from concentration trajectories.",
        ["C"],
        {"C": "-k*C**2"},
        "t",
        (0.0, 20.0),
        {"C": 1.0},
        [
            _var("t", "independent", "s", "Time", _domain(0.0, 20.0)),
            _var("k", "parameter", "1/s", "Rate constant", _domain(0.02, 0.5)),
            _var("C", "state", "1", "Concentration"),
        ],
        {"k": _param("k", "1/s", 0.02, 0.5, "Rate constant")},
        assumptions=["Second-order kinetics", "Well-mixed reactor"],
        constraints=["k > 0"],
    ),
    ode(
        "sir_ode_001",
        "dynamical_systems",
        "Identify transmission and recovery rates from susceptible-infected-recovered trajectories.",
        ["S", "I", "R"],
        {
            "S": "-beta*S*I/N",
            "I": "beta*S*I/N - gamma*I",
            "R": "gamma*I",
        },
        "t",
        (0.0, 50.0),
        {"S": 990.0, "I": 10.0, "R": 0.0},
        [
            _var("t", "independent", "s", "Time", _domain(0.0, 50.0)),
            _var("beta", "parameter", "1/s", "Transmission rate", _domain(0.1, 1.0)),
            _var("gamma", "parameter", "1/s", "Recovery rate", _domain(0.05, 0.5)),
            _var("N", "parameter", "1", "Total population", _domain(1000.0, 1000.0)),
            _var("S", "state", "1", "Susceptible"),
            _var("I", "state", "1", "Infected"),
            _var("R", "state", "1", "Recovered"),
        ],
        {
            "beta": _param("beta", "1/s", 0.1, 1.0, "Transmission rate"),
            "gamma": _param("gamma", "1/s", 0.05, 0.5, "Recovery rate"),
            "N": _param("N", "1", 1000.0, 1000.0, "Total population"),
        },
        assumptions=["Homogeneous mixing", "Closed population", "Permanent immunity"],
        constraints=["beta > 0", "gamma > 0"],
    ),
    ode(
        "lotka_volterra_ode_001",
        "dynamical_systems",
        "Identify interaction rates in a predator-prey system from population trajectories.",
        ["x", "y"],
        {
            "x": "alpha*x - beta*x*y",
            "y": "delta*x*y - gamma*y",
        },
        "t",
        (0.0, 20.0),
        {"x": 2.0, "y": 1.0},
        [
            _var("t", "independent", "s", "Time", _domain(0.0, 20.0)),
            _var("alpha", "parameter", "1/s", "Prey growth rate", _domain(0.1, 1.0)),
            _var("beta", "parameter", "1/s", "Predation rate", _domain(0.05, 0.5)),
            _var("delta", "parameter", "1/s", "Predator conversion rate", _domain(0.05, 0.5)),
            _var("gamma", "parameter", "1/s", "Predator death rate", _domain(0.1, 1.0)),
            _var("x", "state", "1", "Prey population"),
            _var("y", "state", "1", "Predator population"),
        ],
        {
            "alpha": _param("alpha", "1/s", 0.1, 1.0, "Prey growth rate"),
            "beta": _param("beta", "1/s", 0.05, 0.5, "Predation rate"),
            "delta": _param("delta", "1/s", 0.05, 0.5, "Predator conversion rate"),
            "gamma": _param("gamma", "1/s", 0.1, 1.0, "Predator death rate"),
        },
        assumptions=["Two-species interaction", "Continuous populations"],
        constraints=["alpha > 0", "beta > 0", "delta > 0", "gamma > 0"],
    ),
]


def main() -> None:
    SEEDS.mkdir(parents=True, exist_ok=True)
    created = 0
    skipped = 0
    for seed in CATALOG:
        path = SEEDS / f"{seed['seed_id']}.yaml"
        if path.exists():
            skipped += 1
            continue
        path.write_text(
            yaml.safe_dump(seed, sort_keys=False, allow_unicode=True, width=100),
            encoding="utf-8",
        )
        created += 1
    print(f"created {created} seeds, skipped {skipped} existing")


if __name__ == "__main__":
    main()
