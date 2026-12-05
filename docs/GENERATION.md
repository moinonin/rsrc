# Synthetic Generation

RSRC generates scientific problems from registered equations. Generation is the first post-setup deliverable: Sprint 0 freezes the contracts; Sprint 1 produces validated synthetic data; later sprints scale it and add Rosolver trajectories.

## Quick start

```bash
PYTHONPATH=src .venv/bin/python -m rsrc.cli seeds list
PYTHONPATH=src .venv/bin/python -m rsrc.cli generate --all --count 4 --random-seed 42
PYTHONPATH=src .venv/bin/python -m rsrc.cli run
PYTHONPATH=src .venv/bin/python -m rsrc.cli dataset build --target all
PYTHONPATH=src .venv/bin/python -m rsrc.cli stats
PYTHONPATH=src .venv/bin/python -m rsrc.cli quality --dataset data --require-trajectories
```

Or:

```bash
make data
make run
make dataset
make stats
make quality
```

## What one experiment contains

| Artifact | Location | Contains |
| --- | --- | --- |
| Public problem | `data/public/problems/<id>.json` | Description, variables, assumptions, constraints, tool list, observations ref |
| Observations | `data/public/observations/<id>.parquet` + `.json` | Noisy measurements, units, checksum, noise metadata |
| Canonical record | `data/raw/experiments.jsonl` | Experiment ID, metadata, public problem, trajectory placeholder, provenance |
| Ground truth | `data/evaluation/ground_truth/<id>.json` | Equation, true parameters, reference checksum, noise config |
| Clean reference | `data/evaluation/reference_solutions/<id>.parquet` | Noise-free reference solution for evaluation only |
| Index | `data/raw/rsrc.sqlite` | Experiment lookup by seed, domain, difficulty |
| Trajectory | `data/trajectories/<id>/events.jsonl` | Recorded Rosolver arguments, results, statuses |
| Trajectory manifest | `data/trajectories/<id>/manifest.json` | Adapter version, Rosolver version, action counts |
| SFT corpus | `data/curated/sft*.jsonl` | Training examples built from trajectories (6–12 per experiment) |
| Policy corpus | `data/curated/policy*.jsonl` | One transition per recorded Rosolver action with reward |
| Split manifest | `data/curated/splits.json` | Family-level train/validation/test assignment |

Public and evaluation partitions are separate. The public problem never contains the equation, true parameter values, or reference solution.

## Seed contract

Seeds are YAML files under `data/seeds/`. A seed declares:

- `seed_id`, `version`, `domain`, `problem_classes`.
- `system`: explicit expression or ODE state/right-hand side.
- `variables`: independent, parameter, state, and dependent roles with units and domains.
- `parameters`: bounds, distribution, and optional true values.
- `constraints` and `validity` assumptions.
- `ground_truth`: analytical or numerical reference plus verification requirements.
- `generation`: sample count, noise, missingness, outliers, scenario.
- `rosolver`: expected tools and the canonical action plan.

## Ground truth

- **Explicit laws** are evaluated with SymPy after parameter substitution. Expressions pass through an allowlisted parser; arbitrary Python is rejected.
- **ODE systems** use a tightly toleranced `scipy.integrate.solve_ivp` reference (`DOP853`, `rtol=1e-10`, `atol=1e-12`), independent of any Rosolver discovery run.
- **PDE and numerical families** will use Rosolver MMS/GCI studies plus an independently configured reference solver in Sprint 2.

The discovery path must never read `data/evaluation/` or `data/restricted/`.

## Noise and corruption

The observation engine supports:

- Gaussian and heteroscedastic noise.
- Relative or absolute noise levels.
- Missing observations (NaN).
- Outliers.
- Log-uniform or uniform sampling, including narrow and wide ranges.

All RNG streams derive from `(global_seed, seed_id, config_hash, experiment_index)`, so the same inputs produce byte-identical records and Parquet files.

## Reproducibility

```bash
PYTHONPATH=src .venv/bin/python -m rsrc.cli generate --all --count 4 --random-seed 42
sha256sum data/public/observations/*.parquet
```

Generated data is ignored by git; seeds, configs, and code are the source of truth. `RSRC_CREATED_AT` can pin the record timestamp; the default is `1970-01-01T00:00:00Z` so reruns are byte-identical.

## Rosolver execution

`rsrc run` translates each experiment into a Rosolver action plan. The planner reads only public information: units, parameter bounds, and the generated observations. It never reads `data/evaluation/`.

| Seed class | Plan |
| --- | --- |
| Explicit law | `check_dimensions` → `formulate` → `calibrate(single)` → `calibrate(rank_candidates)` → `check_scales` |
| ODE system | `check_dimensions` per derivative → `simulate(ode)` → `verify(stiffness)` |

The runner writes:
- `data/trajectories/<id>/events.jsonl` — full arguments and normalized results.
- `data/trajectories/<id>/manifest.json` — adapter/Rosolver versions and statuses.
- Updated `ExperimentRecord.trajectory` — compact event summaries with result refs.

Unsupported actions raise `CapabilityError`; failed Rosolver calls are recorded as labelled failures, never converted to success. Volatile fields such as timestamps are stripped so the same corpus and config produce identical trajectories.

## Scenario matrix

`configs/generation.yaml` defines scenarios (baseline, noise levels, missing,
outliers, hard) and matrices that combine them:

```bash
rsrc generate --all --matrix standard --count 1   # 6 scenarios per seed
rsrc generate --all --scenario outliers --count 2
```

Every generated record carries `metadata.scenario`, so experiments from the same
seed under different scenarios are distinct datasets, not duplicates.

## Current catalog

30 seed families across 10 domains (Sprint 1 launch set + Sprint 2 first wave).
The catalog script `scripts/build_catalog_seeds.py` generates the wave YAMLs and
is idempotent; hand-written launch seeds are never overwritten.

| Domain | Seeds |
| --- | --- |
| algebra | linear, polynomial, power law, rational saturation |
| calculus | exponential decay, exponential growth, logistic curve |
| mechanics | kinematics (velocity, position), Hooke's law, damped oscillator |
| electromagnetism | Ohm's law, RC charging |
| waves | Snell's law, Doppler, trigonometric |
| quantum | photoelectric, de Broglie, radioactive decay (ODE) |
| statistics | Gaussian curve, normal density |
| thermodynamics | Newton cooling (explicit and ODE) |
| chemistry | Michaelis–Menten, Arrhenius, first- and second-order kinetics (ODE) |
| dynamical systems | logistic growth (ODE), SIR (ODE), Lotka–Volterra (ODE) |

## Family splits

Split assignment is deterministic and family-based, never random by experiment:

- Seeds are grouped by canonical mathematics fingerprint.
- Groups are ordered by a stable hash and cut into train/validation/test.
- All experiments of a family land in exactly one split; there is no family leakage.

```bash
rsrc dataset build --target all                      # full corpus + splits.json
rsrc dataset build --target all --split train        # sft.train.jsonl, policy.train.jsonl
```

Outputs live in `data/curated/`: `sft.jsonl`, `policy.jsonl`, per-split variants,
`*.manifest.json` (versions, fingerprints, split counts, quality), and
`splits.json` (by-seed and by-fingerprint mapping).

## Next generation steps

1. Add the remaining equation families from `SPRINTS.md` §11 (Tier B scale set).
2. Add PDE/Stefan simulation plans and MMS/GCI/conservation verification trajectories.
3. Add duplicate-family detection reports to the quality dashboard.
4. Scale to 2,000 experiments and 500 recorded trajectories.
