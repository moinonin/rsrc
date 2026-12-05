# RSRC — Development Sprints

**Program:** Rosolver Scientific Reasoning Corpus (RSRC)  
**Sources of truth:** [`ROSOLVER_ROADMAP.md`](./ROSOLVER_ROADMAP.md) → [`RSRC_SPEC.md`](./RSRC_SPEC.md) → [`.githeri/specs/rsrc.spec.yaml`](../.githeri/specs/rsrc.spec.yaml)  
**Implementation runway:** [`.githeri/plans/rsrc.plan.md`](../.githeri/plans/rsrc.plan.md) · [`RSRC_PLAN.md`](./RSRC_PLAN.md)  
**Release goal:** `rsrc-v0.1.0`

---

## 1. How to use this document

This is the operating plan for the team building RSRC. It is not a restatement of the roadmap. It answers:

1. What each sprint must ship.
2. Which Rosolver tools generate which corpus records.
3. Which equations enter the registry and how their ground truth is verified.
4. What “done” means, with commands and numeric targets.
5. What data artifacts must exist at the end of every sprint.

Rules:

- **Data-first.** From Sprint 1 onward, no sprint closes without a new dataset artifact, a manifest, and a reproducibility hash. Synthetic generation is the first post-setup deliverable; contracts are built only as far as generation needs them, then frozen.
- **Gate before next.** A sprint does not start until the previous sprint's exit gate passes on a clean checkout.
- **Rosolver executes.** RSRC orchestrates and records. It never re-implements dimensional analysis, calibration, simulation, or verification.
- **Ground truth is independent.** The evaluator's reference is computed outside the discovery path.
- **No hidden answers.** Public problems, SFT prompts, and policy states never contain ground truth, restricted refs, or future outcomes.
- **Every equation is a family.** A seed is versioned, fingerprinted, and split by lineage, not by experiment ID.

Cadence: 2 weeks per sprint. Mid-sprint demo is optional; end-sprint gate is mandatory.

---

## 2. Program map

| Sprint | Theme | Primary artifact | Headline gate |
| --- | --- | --- | --- |
| S0 | Program setup | Installable package + CI + ADRs | `pytest` and CLI help pass |
| S1 | Synthetic generation vertical slice | Canonical schemas, registry, 5 seeds, 20+ experiments | Deterministic rerun byte-identical |
| S2 | Synthetic scale-out + seed corpus | 100+ seeds, 2,000+ experiments, 8+ domains | Quality gate pass + domain coverage |
| S3 | Rosolver execution + trajectories | Adapter, 15 actions, 500+ recorded trajectories | Replay and capability matrix pass |
| S4 | Evaluation + corpus extraction | 3,000 SFT, 2,000 transitions, 20 eval families | Leakage + tool-call validity pass |
| S5 | Curation + release | Immutable `rsrc-v0.1.0` | Clean-room reproduction matches hashes |
| S6 | Training baselines | Scientific LLM + policy model + model cards | Held-out family evaluation reproducible |

Dependency chain: `S0 → S1 → S2 → S3 → S4 → S5 → S6`.

---

## 3. The synthetic data engine

### 3.1 One experiment, end to end

```
seed.yaml
  → sample configuration (RNG)
  → independent ground truth (SymPy / reference solver)
  → synthetic observations (noise / missing / outliers)
  → public problem statement
  → Rosolver action trajectory (real tool calls)
  → independent evaluation (fit vs. recovery)
  → canonical record (JSON + Parquet + SQLite index)
  → SFT example(s) + policy transition(s)
```

### 3.2 Rosolver tool → corpus product

| Rosolver action | Actual entry point | Evidence captured | Training value |
| --- | --- | --- | --- |
| Capability discovery | `tool_capabilities` | tools, units, schemes, status taxonomy | Action masks; no invented tools |
| Dimensional analysis | `tool_check_dimensions` | homogeneity verdict, Pi groups | Dimensional reasoning |
| Formulation | `tool_formulate` | candidate equations, derivations | Hypothesis generation |
| Model validation | `tool_validate_model` | AST/unit/DAG checks, hash | Correct model construction |
| ODE simulation | `tool_simulate(solver="ode")` | trajectories, events, solver metadata | Observation generation + result interpretation |
| PDE simulation | `tool_simulate(solver="pde")` | fields, conservation ledger | Field-data corpora, numerical reasoning |
| Stefan simulation | `tool_simulate(solver="stefan")` | front position, phase state | Moving-boundary corpora |
| Sweep | `tool_simulate(solver="sweep")` | response surfaces, curve families | Parameter sensitivity tasks |
| Calibration | `tool_calibrate(mode="single")` | estimates, covariance, identifiability | Parameter recovery, uncertainty |
| Candidate ranking | `tool_calibrate(mode="rank_candidates")` | BIC/AIC, rejection reasons | Model discrimination |
| Symbolic screening | `tool_screen_candidates` | stage-by-stage accept/reject | Robustness to bogus candidates |
| MMS verification | `tool_verify(method="mms")` | observed order, errors | Numerical correctness |
| GCI verification | `tool_verify(method="gci")` | GCI, apparent order | Discretization uncertainty |
| Conservation audit | `tool_verify(method="conservation_*")` | residual ledger | Invariant reasoning |
| Stiffness analysis | `tool_verify(method="stiffness")` | stiff ratio, stable dt | Solver selection |
| Scale audit | `tool_check_scales` | term magnitudes, normalization flags | Order-of-magnitude reasoning |
| Independent validation | `tool_validate_results` | validation uncertainty, pass/fail | Scientific acceptance |
| Claim audit | `tool_audit_claims` | claim verdicts, clarification requests | Evidence-based conclusions |
| Ledger | `tool_project` | SHA-256 run records, replay | Reproducibility |
| Report | `tool_report` | Markdown/JSON/LaTeX | Scientific reporting |

### 3.3 Action plan by seed class

**Algebraic / explicit law (e.g., drag, Ohm, ideal gas)**

```
check_dimensions → formulate → calibrate(single)
→ calibrate(rank_candidates) → validate_results → report
```

**ODE system (e.g., damped oscillator, SIR, van der Pol)**

```
check_dimensions → formulate → simulate(ode) → calibrate(single)
→ verify(conservation_ode) → validate_results → report
```

**PDE / field (e.g., heat, advection-diffusion, Burgers)**

```
check_dimensions → simulate(pde) → verify(mms) → verify(gci)
→ verify(conservation_pde) → check_scales → validate_results → report
```

**Phase change (e.g., Stefan problem)**

```
validate_model → simulate(stefan) → verify(gci) → check_scales → report
```

**Symbolic regression / discovery (candidate sets)**

```
screen_candidates → calibrate(rank_candidates) → validate_results → report
```

### 3.4 Corpus outputs per experiment

At minimum, each accepted experiment yields:

- 1 `problem_interpretation` SFT example.
- 1–3 `mathematical_formulation` examples (accepted + rejected candidates).
- 1 `tool_selection` example per decision point.
- 1 `result_interpretation` example per material tool result.
- 0–2 `failure_diagnosis` examples (if failures occurred).
- 1 `scientific_reporting` example for a completed run.
- 1 policy transition per action.

One experiment can therefore produce 6–12 SFT examples and 4–10 policy transitions. Dataset counts are projections, not one-record-per-experiment.

### 3.5 Reward (v1)

```
R = 0.35*R_discovery + 0.25*R_validation + 0.15*R_physical
  + 0.10*R_efficiency - 0.10*C_failure - 0.05*C_invalid
```

- `R_discovery`: structural/normalized equation match.
- `R_validation`: held-out predictive performance.
- `R_physical`: dimensional and constraint consistency.
- `R_efficiency`: fewer actions for equal discovery quality.
- `C_failure`: repeated/invalid failed actions.
- `C_invalid`: malformed tool calls or unsafe expressions.
- False acceptance and premature stop carry a hard penalty multiplier.
- Store `reward_version`; recompute from stored outcomes in tests.

---

## 4. Sprint 0 — Program setup

**Duration:** 1 week (short sprint)  
**Goal:** Make the repository executable and record foundational decisions.

### Tasks

1. `pyproject.toml` with `rsrc` package, Python ≥3.11, pinned `rosolver==0.2.0`, pydantic v2, sympy, numpy, scipy, pyarrow, pytest, hypothesis, ruff, mypy.
2. Directory tree: `src/rsrc/{schemas,registry,seeds,generators,observations,ground_truth,adapters,execution,evaluation,trajectories,quality,datasets,training,benchmarks,cli,storage}`, `configs/`, `schemas/`, `data/{seeds,raw,public,evaluation,restricted,trajectories,curated,releases}`, `tests/{unit,integration,mathematical,reproducibility,leakage,benchmarks}`, `scripts/`.
3. CI: ruff → mypy → unit/math tests → schema validation → leakage tests.
4. ADRs:
   - ADR-001 Independent package + adapter boundary.
   - ADR-002 Pydantic v2 canonical models, generated JSON Schema.
   - ADR-003 Storage formats and public/evaluation/restricted layout.
   - ADR-004 Rosolver MCP tool entry points as adapter substrate.
   - ADR-005 Family/lineage split policy.
   - ADR-006 Synthetic generation is the first post-setup deliverable.
5. `configs/generation.yaml`, `configs/domains.yaml`, `configs/evaluation.yaml`, `configs/training.yaml` skeletons.
6. Fixture policy: golden config, golden observation hash, tiny Rosolver model, calibration CSV.
7. `docs/DATA_CONTRACT.md` and `docs/GENERATION.md` initialized from the spec.

### Exit gate

```bash
python -m pytest -q
python -m rsrc.cli --help
```

### Demo

Show CI green, package installable in a clean venv, and the six ADRs.

---

## 5. Sprint 1 — Synthetic generation vertical slice

**Duration:** 2 weeks  
**Goal:** Ship a working `rsrc generate` path on five equations first, with exact ground truth, isolated evaluation data, and deterministic output. The schemas and registry in this sprint exist to serve generation, not the reverse.

**Generation-first rule:** if a contract, abstraction, or tool is not required to produce and validate an experiment, it moves to Sprint 2 or later.

### Tasks

1. **Canonical schemas (generation subset).** Pydantic v2 models for seed, variable, parameter, experiment, observation, ground truth provenance, SFT, policy, manifest. Export JSON Schema; forbid unknown fields.
2. **Registry.** YAML loader, versioning, lineage IDs, family fingerprints, constraint evaluation, unit compatibility.
3. **Expression layer.** SymPy parse from approved AST, unsafe-name rejection, canonicalization, simplification, fingerprint. No `eval`, no arbitrary Python.
4. **Units.** Use Rosolver's supported SI set; validate dimensions for every variable and equation where applicable.
5. **Determinism.** RNG derivation from `(global_seed, seed_id, config_hash)`; experiment ID allocator; config hash; provenance block.
6. **Launch seeds.** Author:
   - `linear_001` — `y = a*x + b` (analytic).
   - `polynomial_001` — `y = a*x^2 + b*x + c` (analytic).
   - `exponential_decay_001` — `y = y0*exp(-k*t)` (analytic).
   - `rational_saturation_001` — `y = a*x/(b + x)` (analytic + domain constraint).
   - `damped_oscillator_001` — `m*x'' + c*x' + k*x = 0` (analytic + independent numeric reference).
7. **Observation generator v0.** Noise-free and Gaussian; Parquet persistence; sampling metadata.
8. **Ground-truth engine v0.** Analytic evaluators; independent numerical reference for the ODE; tolerance checks. Ground truth is written only under `data/evaluation/`.
9. **Generator and CLI v0.** `seeds list/show/validate`, `generate`, `stats`, `quality`; `--json` and table output; nonzero exit codes. `generate --all` must produce a valid corpus.
10. **Tests.**
    - Schema accept/reject.
    - Invalid expression rejection.
    - Unit mismatch rejection.
    - 20 experiments across five seeds.
    - Byte-identical rerun for same config/seed.
    - Public partition contains no ground-truth refs.

### Artifacts

- 5 seed YAMLs with verified ground truth.
- 20 canonical experiments + observation Parquet + SQLite index.
- Working `rsrc generate` command and a quality-gated corpus.
- Schema bundle and determinism report with hashes.

### Exit gate

```bash
python -m rsrc.cli seeds validate --all
python -m rsrc.cli generate --seed linear_001 --count 4 --random-seed 42
python -m pytest tests/unit tests/mathematical tests/reproducibility -q
```

### Demo

Generate 20 experiments, rerun, and show identical hashes; show a rejected equation and a rejected unit.

---

## 6. Sprint 2 — Synthetic scale-out and seed corpus

**Duration:** 2 weeks (likely 3 for content)  
**Goal:** Scale the proven generator to 100+ families, 2,000+ validated experiments, 8+ domains, and 5 difficulty levels.

### Tasks

1. **Problem factory.** Forward, inverse, equation discovery, parameter estimation, model selection, dimensional analysis, ODE/PDE identification, constraint identification, failure diagnosis.
2. **Samplers.** Uniform, log-uniform, integer, categorical, correlated; constraint rejection; validity envelopes; narrow/wide/irregular ranges.
3. **Observation engine.**
   - Gaussian, heteroscedastic, missing (MCAR/MAR), outliers, irregular sampling, confounding.
   - Per-observation metadata: sampler, noise model, RNG, checksum, units.
4. **Ground-truth engine.**
   - Analytic evaluators for algebraic seeds.
   - Independent reference solvers for ODE/PDE seeds with convergence study.
   - Invariants (scaling laws, conservation, limiting behavior).
5. **Difficulty scorer.** Raw features + L1–L5 buckets; store features so thresholds can change without regeneration.
6. **Composition grammar.** Polynomial, exponential, log, rational, trig, piecewise, coupled, derivative/integral-dependent; enforce depth/complexity and scientific-validity filters.
7. **Seed catalog.** Implement the 106-seed launch catalog in §11; each seed includes units, bounds, assumptions, ground-truth verification, and expected Rosolver actions.
8. **Scenario matrix.** For each seed: noise-free, low/moderate/high noise, missing, outliers, narrow/wide range, unknown parameters, alternate forms, misleading variant.
9. **Batch generation.** `rsrc generate --matrix standard --count 2000`; resumable, manifest per batch.
10. **Quality v0.** Schema/unit/stability checks, duplicate family detection, observation reproducibility.

### Dataset delta

| Artifact | Target |
| --- | --- |
| Seed families | ≥100 |
| Domains | ≥8 |
| Experiments | ≥2,000 |
| Difficulty levels | 5 |
| Observation rows | ≥1,000,000 (Parquet) |
| Invalid/quarantined | tracked, <10% |

### Exit gate

```bash
python -m rsrc.cli seeds list --json | jq 'length'          # >= 100
python -m rsrc.cli generate --matrix standard --count 2000
python -m rsrc.cli quality --dataset data/raw --json
python -m pytest tests/mathematical tests/reproducibility -q
```

### Demo

Show domain coverage chart, difficulty distribution, five seeds rejected by quality gates, and a byte-identical regeneration of a 100-experiment batch.

---

## 7. Sprint 3 — Rosolver execution and trajectories

**Duration:** 2 weeks  
**Goal:** Execute the generated corpus through real Rosolver and record every action.

**Status note:** A v0 adapter and runner landed during Sprint 1 for explicit and ODE seeds (five actions for explicit laws, three for ODEs). This sprint extends that v0 to all 15 tools, PDE/Stefan plans, the project ledger, replay, and the 500-trajectory target.

### Tasks

1. **Adapter.**
   - `capabilities`, `analyze_problem`, `execute_action`, `inspect_result`, `verify_candidate`, `get_experiment_state`.
   - Dispatch to `rosolver.mcp.tools.tool_*`; validate args with JSON Schema.
   - Typed `CapabilityError`, `ExecutionError`, `ValidationError`.
   - Normalize results into stable envelopes with raw payload refs.
2. **Action handlers.** All 15 tools, including simulate variants and verify methods.
3. **Action planner.** Seed-specific sequences; at least 20 multi-step plans covering algebraic, ODE, PDE, Stefan, calibration, and screening.
4. **Runner.**
   - Build public problem → execute plan or policy actions → record events.
   - Timeouts, resource caps, retry policy, failure labels.
   - Never convert failure to success.
5. **Recorder.**
   - Append-only JSONL event log; content hashes.
   - SQLite index: experiments, events, artifacts, runs.
   - Rosolver `Project` ledger integration; replay a run and compare hashes.
6. **Integration tests.**
   - Tiny heat PDE: simulate → MMS → GCI → conservation.
   - Damped oscillator: simulate → calibrate → validate.
   - Drag: dimensions → formulate → calibrate → rank.
   - Unsupported action raises `CapabilityError`.
7. **Capability matrix.** Generate a report of seed domain × tool coverage.

### Dataset delta

| Artifact | Target |
| --- | --- |
| Complete trajectories | ≥500 |
| Tool executions | ≥3,000 |
| Replayable runs | 100% of sampled runs |
| Capability errors surfaced | documented |

### Exit gate

```bash
python -m rsrc.cli run --input data/raw/batch-001.jsonl --backend rosolver
python -m rsrc.cli run --replay exp-000123
python -m pytest tests/integration -q
python -m rsrc.cli stats --json   # trajectories >= 500
```

### Demo

Replay one experiment end to end, show the Rosolver ledger hash, and show a deliberately unsupported action failing explicitly.

---

## 8. Sprint 4 — Evaluation and corpus extraction

**Duration:** 2 weeks  
**Goal:** Turn trajectories into validated SFT, policy, and evaluation corpora.

### Tasks

1. **Evaluator.**
   - Structural recovery: SymPy equivalence, normalized match, family fingerprint.
   - Calibration: RMSE, MAE, R².
   - Generalization: held-out and extrapolation error.
   - Physical validity: dimensions, constraints, invariants.
   - Uncertainty: parameter intervals, coverage, identifiability.
   - Decision with explicit reason; never equate R² with recovery.
2. **Policy state extractor.**
   - Build state only from visible information.
   - Action mask from capabilities.
   - Budget, hypotheses tested, best validation error, failure count.
   - Assert no forbidden keys (`ground_truth`, `test_solutions`, future events).
3. **Reward engine.** Implement §3.5, versioned; recomputation test within 1e-12.
4. **SFT builder.** Six task types; tool calls validated against adapter schemas; include accepted, rejected, and failed examples with labels.
5. **Policy builder.** State-action-outcome transitions; include recoveries, invalid actions, and stop decisions.
6. **Eval builder.** Held-out families, unseen compositions, misleading data, non-identifiable systems, contradictory observations, equivalent solutions.
7. **Statistics.** Counts by task type, domain, difficulty, outcome; class balance; failure coverage.
8. **Tests.**
   - No future/ground-truth leakage in states.
   - Every assistant tool call validates.
   - Reward recomputes.
   - Eval items disjoint from train by family/lineage.
   - False acceptance is labelled.

### Dataset delta

| Artifact | Target |
| --- | --- |
| SFT examples | ≥3,000 |
| Policy transitions | ≥2,000 |
| Validated tool-use examples | ≥1,000 |
| Eval families | ≥20 |
| Failure/recovery examples | ≥300 |

### Exit gate

```bash
python -m rsrc.cli dataset build --target sft
python -m rsrc.cli dataset build --target policy
python -m rsrc.cli dataset build --target eval
python -m rsrc.cli quality --dataset data/curated --json
python -m pytest tests/leakage tests/unit/test_reward.py -q
```

### Demo

Show one canonical experiment producing all six SFT task types and all policy transitions, plus a blocked leakage attempt.

---

## 9. Sprint 5 — Curation, split, release

**Duration:** 2 weeks  
**Goal:** Ship the first immutable, auditable dataset release.

### Tasks

1. **Dedup.** Canonical SymPy fingerprint, symbol renaming, algebraic reordering, parameter buckets, observation-distribution hash, lineage.
2. **Splits.** 80/10/10 by family and lineage; dedicated eval suites; leakage audit across raw, curated, SFT, policy, eval.
3. **Curation.** Accept/quarantine/reject with reasons; quotas for domains, difficulty, failure types.
4. **Quality report.** Roadmap §9.7 metrics + coverage + duplicate/leakage counts + reproducibility sample.
5. **Manifest.** Dataset/schema/generator/seed-registry/adapter/Rosolver/evaluation/transformation versions, file hashes, config hash, counts.
6. **Immutable export.** `data/releases/rsrc-v0.1.0/{sft,policy,eval}`; refuse overwrite; write `MANIFEST.json`, `QUALITY.md`, `DATA_CARD.md`.
7. **Clean-room reproduction.** Regenerate a sample in a fresh worktree; compare hashes; document any nondeterminism.
8. **Release review.** Sign-off checklist; archive configs and Rosolver version.

### Dataset delta

| Artifact | Target |
| --- | --- |
| Release | `rsrc-v0.1.0` |
| SFT | ≥3,000 |
| Policy | ≥2,000 |
| Eval | ≥20 families, isolated |
| Quality incidents | 0 leakage, 0 unresolved schema errors |
| Duplicate rate | <1% |

### Exit gate

```bash
python -m rsrc.cli export --version 0.1.0
python -m rsrc.cli quality --dataset data/releases/rsrc-v0.1.0 --json
python -m pytest tests/reproducibility tests/leakage -q
```

### Demo

Walk through the manifest, quality report, data card, and a clean-room hash comparison.

---

## 10. Sprint 6 — Training baselines and held-out evaluation

**Duration:** 2 weeks  
**Goal:** Show the corpora train useful models and generalize to unseen families.

### Tasks

1. **Model selection.** Choose a compact instruction model based on hardware, latency, context, and tool-use; document the decision.
2. **Baselines.** Zero-shot and few-shot on `RSRC-EVAL`.
3. **Scientific LLM SFT.** LoRA/QLoRA with TRL; staged curriculum:
   - Stage 1: interpretation and terminology.
   - Stage 2: formulation and dimensional reasoning.
   - Stage 3: Rosolver tool use.
   - Stage 4: reporting and failure diagnosis.
4. **Policy model.** Rule/majority/behavior-cloning baselines, then supervised policy on transitions.
5. **Evaluation.**
   - LLM: variable identification, formulation, dimensional reasoning, tool-call validity, interpretation, failure diagnosis, reporting.
   - Policy: action accuracy, discovery success, actions/discovery, invalid rate, recovery, premature stop, false acceptance, cost.
6. **Held-out testing.** Unseen families, compositions, parameter ranges, noise distributions, non-identifiable and contradictory cases.
7. **Reporting.** Model cards, MLflow runs, reproducible commands, error analysis.

### Exit gate

```bash
python -m rsrc.training.evaluate --model artifacts/sci-llm \
  --dataset data/releases/rsrc-v0.1.0/eval
python -m rsrc.training.evaluate_policy --model artifacts/policy \
  --dataset data/releases/rsrc-v0.1.0/eval
```

### Demo

Compare trained models against zero-shot/few-shot and rule baselines on held-out families; show failure cases.

---

## 11. Equation corpus catalog (106 launch families)

Tiers: **A** = launch set (Sprint 1–2), **B** = scale set (Sprint 2), **C** = stretch (post-v0.1).  
GT: `A` analytic, `N` independent numerical reference, `S` symbolic identity/equivalence.  
Rosolver emphasis abbreviations: `D` dimensions, `F` formulate, `S` simulate, `C` calibrate, `R` rank/screen, `V` verify, `L` scales, `X` validate results, `P` report.

### 11.1 Mechanics

| ID | Relationship | Class | GT | Rosolver |
| --- | --- | --- | --- | --- |
| MECH-001 | `F = m*a` | forward / parameter | A | D, F, C |
| MECH-002 | `v = u + a*t` | kinematics | A | D, C |
| MECH-003 | `s = u*t + 0.5*a*t^2` | kinematics | A | D, C |
| MECH-004 | `R = v^2*sin(2θ)/g` | projectile | A | D, F, C |
| MECH-005 | `F = G*M*m/r^2` | gravitation | A | D, F, C |
| MECH-006 | `K = 0.5*m*v^2` | energy | A | D, F |
| MECH-007 | `U = m*g*h` | energy | A | D, F |
| MECH-008 | `W = F*d*cosθ` | work | A | D, C |
| MECH-009 | `p = m*v` | momentum | A | D |
| MECH-010 | `a_c = v^2/r` | circular motion | A | D, C |
| MECH-011 | `F = -k*x` | Hooke | A | D, C, S |
| MECH-012 | `m*x'' + c*x' + k*x = 0` | ODE | N | S, C, V, X |
| MECH-013 | `T = 2π*sqrt(L/g)` | pendulum | A | D, F, C |
| MECH-014 | `Δv = v_e*ln(m0/m1)` | rocket | A | D, C |
| MECH-015 | `F_d = 0.5*ρ*C_d*A*v^2` | drag | A | D, F, C, R |
| MECH-016 | `v_t = sqrt(2*m*g/(ρ*C_d*A))` | terminal velocity | A | D, F, C |

### 11.2 Fluids and transport

| ID | Relationship | Class | GT | Rosolver |
| --- | --- | --- | --- | --- |
| FLU-001 | `A1*v1 = A2*v2` | continuity | A | D, C |
| FLU-002 | `p + 0.5*ρ*v^2 + ρ*g*h = const` | Bernoulli | A | D, F, C |
| FLU-003 | `Q = π*r^4*Δp/(8*μ*L)` | Hagen-Poiseuille | A | D, C, R |
| FLU-004 | `Δp = f*(L/D)*(ρ*v^2/2)` | Darcy-Weisbach | A | D, C |
| FLU-005 | `Re = ρ*v*D/μ` | Reynolds | A | D |
| FLU-006 | `F = 6*π*μ*r*v` | Stokes drag | A | D, C |
| FLU-007 | `p = ρ*g*h` | hydrostatic | A | D, C |
| FLU-008 | `F_b = ρ*g*V` | Archimedes | A | D, C |
| FLU-009 | `ρ(∂u/∂t + u·∇u) = -∇p + μ∇²u` | Navier-Stokes | N | D, S, V, X |
| FLU-010 | `∇²φ = 0` | potential flow | N | S, V |
| FLU-011 | `ω = ∇×u` | vorticity | S | D, S |
| FLU-012 | `u/u* = (1/κ)*ln(y/y0)` | log law | A | D, C |
| FLU-013 | `J = -D*∇c` | Fick first | A | D, C |
| FLU-014 | `∂c/∂t = D*∇²c` | Fick second | N | S, V, X |

### 11.3 Thermodynamics and heat

| ID | Relationship | Class | GT | Rosolver |
| --- | --- | --- | --- | --- |
| THM-001 | `q = -k*∇T` | Fourier | A | D, C |
| THM-002 | `∂T/∂t = α*∇²T` | heat equation | N | S, V, X, P |
| THM-003 | `dT/dt = -k*(T - T_env)` | Newton cooling | A | D, C, S |
| THM-004 | `P = ε*σ*A*T^4` | Stefan-Boltzmann | A | D, C |
| THM-005 | `P*V = n*R*T` | ideal gas | A | D, F, C |
| THM-006 | `(P + a*(n/V)^2)*(V - n*b) = n*R*T` | van der Waals | A | D, C |
| THM-007 | `P*V^γ = const` | adiabatic | A | D, C |
| THM-008 | `η = 1 - T_c/T_h` | Carnot | A | D |
| THM-009 | `ΔS = Q/T` | entropy | A | D, C |
| THM-010 | `dP/dT = L/(T*Δv)` | Clausius-Clapeyron | A | D, C |
| THM-011 | `k = A*exp(-E_a/(R*T))` | Arrhenius | A | D, C, R |
| THM-012 | `B_λ(T) = (2hc^2/λ^5)/(exp(hc/(λkT))-1)` | Planck | A | D, L, C |
| THM-013 | `λ_max*T = b` | Wien | A | D, C |
| THM-014 | `Q = U*A*ΔT_lm` | heat exchanger | A | D, C, X |

### 11.4 Electromagnetism and circuits

| ID | Relationship | Class | GT | Rosolver |
| --- | --- | --- | --- | --- |
| ELE-001 | `F = k*q1*q2/r^2` | Coulomb | A | D, F, C |
| ELE-002 | `V = I*R` | Ohm | A | D, C |
| ELE-003 | `ε = -dΦ/dt` | Faraday | A | D, F |
| ELE-004 | `∮B·dl = μ0*I` | Ampere | S | D |
| ELE-005 | `∇·E = ρ/ε0` | Gauss | S | D |
| ELE-006 | `F = q*(E + v×B)` | Lorentz | A | D, F |
| ELE-007 | `S = E×H` | Poynting | A | D, F |
| ELE-008 | `c = 1/sqrt(μ0*ε0)` | EM wave speed | A | D |
| ELE-009 | `q(t) = Q*(1 - exp(-t/(R*C)))` | RC charge | N | S, C, X |
| ELE-010 | `q'' + (R/L)*q' + (1/(L*C))*q = 0` | RLC | N | S, C, V |

### 11.5 Quantum and modern physics

| ID | Relationship | Class | GT | Rosolver |
| --- | --- | --- | --- | --- |
| QNT-001 | `iℏ*∂ψ/∂t = Ĥψ` | Schrödinger | N | D, S, V |
| QNT-002 | `λ = h/p` | de Broglie | A | D |
| QNT-003 | `K_max = h*f - φ` | photoelectric | A | D, C |
| QNT-004 | `Δx*Δp >= ℏ/2` | Heisenberg | S | D |
| QNT-005 | `E_n = -13.6/n^2` eV | hydrogen levels | A | D, C |
| QNT-006 | `N = N0*exp(-λ*t)` | radioactive decay | A | D, C |
| QNT-007 | `E = m*c^2` | mass-energy | A | D |

### 11.6 Waves and optics

| ID | Relationship | Class | GT | Rosolver |
| --- | --- | --- | --- | --- |
| WAV-001 | `∂²u/∂t² = c²*∇²u` | wave equation | N | S, V, X |
| WAV-002 | `ω = c*k` | dispersion | A | D, C |
| WAV-003 | `f' = f*(v ± v_o)/(v ∓ v_s)` | Doppler | A | D, C |
| WAV-004 | `f0 = 1/(2π*sqrt(L*C))` | resonance | A | D, C |
| WAV-005 | `n1*sinθ1 = n2*sinθ2` | Snell | A | D, C |

### 11.7 Algebra, calculus, and optimization

| ID | Relationship | Class | GT | Rosolver |
| --- | --- | --- | --- | --- |
| MTH-001 | `y = a*x + b` | linear | A | D, C, S |
| MTH-002 | `y = a*x^2 + b*x + c` | polynomial | A | D, C, S |
| MTH-003 | `y = a*x^b` | power law | A | D, C, R |
| MTH-004 | `y = y0*exp(k*t)` | exponential growth | A | D, C, S |
| MTH-005 | `y = y0*exp(-k*t)` | exponential decay | A | D, C, S |
| MTH-006 | `y = K/(1 + exp(-r*(t - t0)))` | logistic | N | S, C, X |
| MTH-007 | `y = a*x/(b + x)` | rational saturation | A | D, C, R |
| MTH-008 | `v = V_max*S/(K_m + S)` | Michaelis-Menten | A | D, C, R |
| MTH-009 | `y = A*sin(ω*t + φ)` | trigonometric | A | D, C |
| MTH-010 | `y = A*exp(-(x-μ)^2/(2σ^2))` | Gaussian | A | D, C |
| MTH-011 | `β = (XᵀX)^-1*Xᵀy` | least squares | S | S, C |
| MTH-012 | `x_{k+1} = x_k - η*∇f(x_k)` | gradient descent | N | S, C |
| MTH-013 | `n! ≈ sqrt(2πn)*(n/e)^n` | Stirling | S | D, S |

### 11.8 Statistics and inference

| ID | Relationship | Class | GT | Rosolver |
| --- | --- | --- | --- | --- |
| STA-001 | `f(x) = 1/(σ*sqrt(2π))*exp(-(x-μ)^2/(2σ^2))` | normal | A | D, C |
| STA-002 | `y = Xβ + ε` | linear regression | A | C, X |
| STA-003 | `p(θ|y) ∝ p(y|θ)*p(θ)` | Bayes update | N | S, C |
| STA-004 | `θ_hat = argmax log L(θ)` | MLE | N | S, C |
| STA-005 | `χ² = Σ((O-E)^2/E)` | goodness of fit | A | C, X |
| STA-006 | `Cov(X,Y) = E[(X-μx)(Y-μy)]` | covariance | A | C |
| STA-007 | `Var(mean) = σ²/n` | CLT | S | S, C |

### 11.9 Dynamical systems, control, biology

| ID | Relationship | Class | GT | Rosolver |
| --- | --- | --- | --- | --- |
| DYN-001 | `dN/dt = r*N*(1 - N/K)` | logistic ODE | N | S, C, V |
| DYN-002 | `dx/dt = αx - βxy`, `dy/dt = δxy - γy` | Lotka-Volterra | N | S, C, V |
| DYN-003 | `S' = -βSI/N`, `I' = βSI/N - γI`, `R' = γI` | SIR | N | S, C, V, X |
| DYN-004 | `E' = βSI/N - σE`, plus SIR states | SEIR | N | S, C, V |
| DYN-005 | `x'' - μ(1-x^2)x' + x = 0` | van der Pol | N | S, C, V |
| DYN-006 | Lorenz system | chaos | N | S, V |
| DYN-007 | Brusselator | oscillatory | N | S, C |
| DYN-008 | `τ*y' + y = K*u` | first-order lag | A | S, C, X |
| DYN-009 | `u = Kp*e + Ki*∫e + Kd*de/dt` | PID | N | S, C, X |

### 11.10 Finance

| ID | Relationship | Class | GT | Rosolver |
| --- | --- | --- | --- | --- |
| FIN-001 | `A = P*(1 + r/n)^(n*t)` | compound interest | A | D, C |
| FIN-002 | `dS = μS*dt + σS*dW` | geometric Brownian motion | N | S, C |
| FIN-003 | Black-Scholes PDE | option pricing | N | S, V, X |
| FIN-004 | `E[R_i] = R_f + β*(E[R_m] - R_f)` | CAPM | A | C, X |
| FIN-005 | `C - P = S - K*exp(-r*T)` | put-call parity | S | S |

### 11.11 Chemistry and reaction engineering

| ID | Relationship | Class | GT | Rosolver |
| --- | --- | --- | --- | --- |
| CHM-001 | `dC/dt = -k*C` | first-order kinetics | A | S, C, X |
| CHM-002 | `dC/dt = -k*C^2` | second-order kinetics | N | S, C |
| CHM-003 | CSTR mass balance `V*dC/dt = Q*(C_in - C) - V*k*C` | reactor | N | S, C, V |

### 11.12 Numerical PDE benchmarks

| ID | Relationship | Class | GT | Rosolver |
| --- | --- | --- | --- | --- |
| NUM-001 | `∂u/∂t + a*∂u/∂x = 0` | advection | N | S, V, X |
| NUM-002 | `u_t + u*u_x = ν*u_xx` | Burgers | N | S, V, X |
| NUM-003 | `u_t = α*u_xx` with Dirichlet/Neumann BCs | diffusion | N | S, V, X |

**Coverage check:** 106 families; 12 domains; problem classes include forward, inverse, discovery, parameter estimation, model selection, dimensional analysis, ODE/PDE identification, numerical verification, uncertainty, and sensitivity.

**Backlog beyond v0.1:** Maxwell's equations, Euler equations, k-ε turbulence, Buckley-Leverett, Richards equation, Gray-Scott, FitzHugh-Nagumo, Hodgkin-Huxley, Ornstein-Uhlenbeck, Heston, SABR, Navier-Stokes in polar coordinates, Bessel functions, Legendre polynomials, spherical harmonics, and domain-specific engineering correlations.

---

## 12. Dataset targets by sprint

| Metric | S1 | S2 | S3 | S4 | S5 | S6 |
| --- | --- | --- | --- | --- | --- | --- |
| Seeds | 5 | 106 | 106 | 106 | 106 | 106 |
| Domains | 3 | 12 | 12 | 12 | 12 | 12 |
| Experiments | 20 | 2,000 | 2,000 | 2,000 | 2,000 | 2,000 |
| Trajectories | 0 | 0 | 500 | 500 | 500 | 500 |
| Tool executions | 0 | 0 | 3,000 | 3,000 | 3,000 | 3,000 |
| SFT examples | 0 | 0 | 0 | 3,000 | 3,000 | 3,000 |
| Policy transitions | 0 | 0 | 0 | 2,000 | 2,000 | 2,000 |
| Eval families | 0 | 5 | 10 | 20 | 20 | 20 |
| Models | 0 | 0 | 0 | 0 | 0 | 2 |

---

## 13. Quality dashboard

Track in `data/reports/quality-<date>.json` and render in `docs/QUALITY.md`.

| Metric | Target | Hard fail |
| --- | --- | --- |
| Schema-valid records | 100% | <100% |
| Ground-truth verified (accepted) | 100% | any unverified accepted |
| Reproducibility (sample reruns) | 100% | any mismatch |
| Duplicate rate (post-dedup) | <1% | >2% |
| Invalid tool calls (accepted SFT) | 0 | >0 |
| Leakage incidents | 0 | >0 |
| Domain coverage | ≥8 | <8 |
| Difficulty coverage | all L1–L5 | missing bucket |
| Failure-recovery coverage | ≥300 examples | <100 |
| Class balance | max/min ≤ 3× | >5× |

CI must fail on hard-fail conditions. Release is blocked on any hard fail.

---

## 14. Definition of done per sprint

A sprint is done when all of the following are true:

1. Tasks merged to `main` with review.
2. Exit-gate commands pass on a clean checkout.
3. Artifacts and manifests are committed or exported with hashes.
4. `docs/` is updated (contract, generation, evaluation, or training).
5. A short demo or written walkthrough exists.
6. Known risks and deferred items are recorded in the backlog.
7. No hard-fail quality metric is red.

Release checklist for `rsrc-v0.1.0`:

- [ ] 106 seeds validated.
- [ ] 2,000+ experiments with independent ground truth.
- [ ] 500+ replayable trajectories.
- [ ] 3,000+ SFT examples, 2,000+ policy transitions.
- [ ] 20+ isolated eval families.
- [ ] Zero known leakage; automated audit passes.
- [ ] Immutable manifest and data card.
- [ ] Clean-room reproduction matches hashes.
- [ ] Model cards and baseline comparisons (S6).

---

## 15. Ceremonies and workflow

- **Sprint planning (Monday, 60 min):** confirm gate, select tasks, identify data delta.
- **Daily async update:** done / next / blocked; flag any gate risk.
- **Mid-sprint contract check (Wednesday):** schema/interface changes and Rosolver capability issues.
- **Sprint review (last Friday):** demo the exit gate and dataset delta.
- **Retro (30 min):** one process change per sprint.
- **Backlog grooming (weekly):** move equations, tool handlers, and corpus tasks between tiers.

Branching:

```
main
 └─ sprint/<n>-<theme>
     ├─ feat/<area>-<short>
     ├─ seed/<domain>-<name>
     └─ test/<area>-<case>
```

Commits: `feat(schemas): add policy transition model`, `seed(fluids): add hagen-poiseuille`, `test(leakage): assert no gt refs in sft`.

---

## 16. Risks and responses

| Risk | Early signal | Response |
| --- | --- | --- |
| Seed authoring slower than expected | <30 seeds by S2 mid | Template variants; prioritize Tier A; split authoring across domains |
| Rosolver tool mismatch | adapter integration failures | Capability snapshot; pin version; contract tests |
| Ground truth too close to discovery | identical code path | Independent reference solver; MMS/GCI; code review |
| Data too easy | near-perfect eval metrics | Harder variants; held-out families; misleading datasets |
| Leakage sneaks into SFT | eval scores suspiciously high | Family/lineage split audit; CI leakage test; manual review |
| Policy reward hacking | early stops, trivial actions | Penalty audit; weight sensitivity; held-out trajectories |
| PDE generation too slow | CI timeouts | Cap cells/steps; smoke matrix; nightly full runs |
| Training starts too early | pressure for demos | Enforce S5 gate; freeze training scope |

---

## 17. Open decisions (resolve by Sprint 1 review)

1. Initial compact model and hardware envelope for S6.
2. SQLite index schema and retention policy for large result payloads.
3. Whether `report` is a policy action or only an SFT/reporting target.
4. Unit library: Rosolver SI set only vs. `pint` bridge.
5. License and data-card template for synthetic releases.
6. Whether sessions may use live Rosolver MCP tools or must route through the Python adapter only.
7. Minimum per-domain seed quota for v0.1.

---

## 18. First week checklist

- [ ] Create package, CI, and ADR-001 through ADR-006.
- [ ] Freeze the generation-subset schema v1.0.0: seed, experiment, observation, ground truth, SFT, policy, manifest.
- [ ] Add `linear_001` and `damped_oscillator_001` seeds.
- [ ] Implement SymPy validation, unit checks, and fingerprinting.
- [ ] Implement parameter sampling, independent ground truth, and noisy observation generation.
- [ ] Run `rsrc generate --all` and rerun for identical hashes.
- [ ] Add leakage test for public vs. evaluation partitions.
- [ ] Run `rsrc quality --dataset data` and fix every issue.
- [ ] Book Sprint 1 review with a demo of deterministic generation (not a contracts walkthrough).
