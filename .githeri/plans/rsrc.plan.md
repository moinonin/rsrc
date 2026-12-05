# RSRC Implementation Plan

**Contract:** `.githeri/specs/rsrc.spec.yaml`  
**Human spec:** `docs/RSRC_SPEC.md`  
**Sprint guide:** `docs/SPRINTS.md`  
**Roadmap:** `docs/ROSOLVER_ROADMAP.md`  
**Target release:** `rsrc-v0.1.0`  
**Cadence:** 7 sprints × 2 weeks (adjust after Sprint 1)

---

## 0. Starting point

The repository now contains the Sprint 0 foundation and the Sprint 1 generation vertical slice: the `rsrc` package, canonical Pydantic models, seed registry, five launch seeds, an independent ground-truth engine, synthetic observation generation, the `rsrc` CLI, and tests. Twenty experiments have been generated deterministically. No model training happens before Sprint 6.

Remaining work continues the Sprint 2 scale-out: the first catalog wave (30 families, 10 domains), the scenario matrix, corpus extraction, and family-level splits have landed. The Rosolver adapter and trajectory runner are live; Sprint 3 extends them to all 15 tools, PDE/Stefan plans, project-ledger replay, and the full 500-trajectory target.

Rosolver's available execution surface (verified locally):

- Python API: `formulate`, `simulate`, `NumericalSolver`, `ODESystem`, `ConservationLaw1D`, `Stefan1D`, `mms_study`, `gci_from_values`, `ValidationStudy`, `CandidateImporter`, `Project`, `ReportGenerator`.
- MCP/Python tools: `tool_capabilities`, `tool_check_dimensions`, `tool_formulate`, `tool_validate_model`, `tool_calibrate`, `tool_simulate`, `tool_verify`, `tool_validate_results`, `tool_project`, `tool_report`, `tool_check_scales`, `tool_audit_claims`, `tool_submit_rebuttal`, `tool_import_external`, `tool_screen_candidates`.
- Supported SI unit set and 5-state verification taxonomy (`Passed`, `Failed`, `Inconclusive`, `NotAssessed`, `Warning`).

The adapter should call `rosolver.mcp.tools.*` where possible so the same arguments and results feed both Python runs and MCP runs.

---

## 1. Delivery strategy

| Phase | Sprint | Outcome | Hard exit gate |
| --- | --- | --- | --- |
| 0 | S0 | Program setup, repo, CI, ADRs, fixtures | `pytest` runs; CI green on empty suite |
| 1 | S1 | Generation vertical slice: generation-subset schemas + registry + 5 launch seeds | 20 deterministic experiments generated and quality-gated |
| 2 | S2 | Synthetic scale-out: full factory + 100 seed families | 2,000 valid experiments; 8 domains |
| 3 | S3 | Rosolver adapter + action library + recorder | 500 recorded trajectories, replayable |
| 4 | S4 | Evaluation + corpus extraction | 3,000 SFT, 2,000 policy transitions, eval isolation |
| 5 | S5 | Curation, dedup, splits, immutable release | `rsrc-v0.1.0` manifest + quality report |
| 6 | S6 | Baselines + LoRA training + held-out evaluation | Model card + reproducible metrics |

A phase is complete only when its gate command passes on a clean checkout and the artifact is committed/exported. Do not start a phase whose predecessor gate is red.

---

## Phase 0 — Program setup (Sprint 0)

**Objective:** Make the repository executable and decisions explicit before writing domain code.

Tasks:

1. Initialize `pyproject.toml` with package `rsrc`, Python `>=3.11`, pinned dependency ranges including `rosolver==0.2.0`.
2. Create the roadmap §11 directory tree under `src/rsrc/`, `schemas/`, `configs/`, `data/`, `tests/`, `scripts/`.
3. Add tooling: `ruff`, `mypy`, `pytest`, `pytest-cov`, `hypothesis`, `pre-commit` (optional), Makefile/`justfile`.
4. Add CI workflow: lint → type check → unit tests → schema validation → leakage tests.
5. Add ADRs:
   - ADR-001: independent package, adapter boundary.
   - ADR-002: Pydantic v2 as source of truth, generated JSON Schema.
   - ADR-003: storage formats and partition layout.
   - ADR-004: Rosolver MCP tool entry points as adapter substrate.
   - ADR-005: family/lineage split policy.
6. Add fixture conventions: golden configs, golden observation hashes, tiny Rosolver models.
7. Add `docs/DATA_CONTRACT.md` stub and `docs/GENERATION.md` stub generated from the spec.
8. Create `configs/generation.yaml`, `configs/domains.yaml`, `configs/evaluation.yaml`, and `configs/training.yaml` with documented defaults for sampling, domains, acceptance thresholds, and training.

Exit gate:

```bash
python -m pytest -q
python -m rsrc.cli --help
```

Artifacts: installable package, CI, ADRs.

---

## Phase 1 — Synthetic generation vertical slice (Sprint 1)

**Objective:** Ship a working, reproducible generator on five equations first. The schemas and registry are the minimum needed to produce and validate experiments; everything else is deferred.

Generation-first rule: if a contract, abstraction, or tool is not required to emit a validated experiment, it is not built in this phase.

Tasks:

1. Implement `src/rsrc/schemas/models.py`:
   - `SeedSpec`, `VariableSpec`, `ParameterSpec`, `ConstraintSpec`
   - `ExperimentRecord`, `ObservationRecord`, `TrajectoryEvent`
   - `CandidateEquation`, `EvaluationReport`
   - `SFTRecord`, `PolicyTransition`, `DatasetManifest`
2. Export JSON Schema to `schemas/*.schema.json`; add a schema-diff check to CI.
3. Implement registry:
   - YAML loader with `extra="forbid"` validation.
   - Seed version, lineage ID, family fingerprint.
   - Constraint evaluation and unit compatibility checks.
4. Implement SymPy expression validation:
   - Parse from string to approved SymPy AST.
   - Reject unsafe names, non-finite constants, unresolved symbols.
   - Canonicalize, simplify, fingerprint.
5. Implement unit representation using Rosolver's supported SI set as primary and `pint`-style strings where needed; reject unsupported units.
6. Implement deterministic RNG derivation (`hash(seed_id, config, global_seed)`), experiment ID allocation, config hashing.
7. Add five launch seeds:
   - `linear_001`: `y = a*x + b`
   - `polynomial_001`: `y = a*x^2 + b*x + c`
   - `exponential_decay_001`: `y = y0*exp(-k*t)`
   - `rational_saturation_001`: `y = a*x/(b + x)`
   - `damped_oscillator_001`: `m*x'' + c*x' + k*x = 0`
8. Implement generator and CLI: `seeds list/show/validate`, `generate`, `stats`, `quality`; JSON and table output. `generate --all` must produce a valid corpus.
9. Implement independent ground truth (SymPy for explicit laws, tightly toleranced SciPy for ODEs) and noisy observation generation.
10. Implement canonical record storage and provenance: JSONL experiment log, observation metadata, ground-truth JSON under `data/evaluation/`, and SQLite index.
11. Tests: schema, invalid expressions, unit rejection, deterministic generation, 20 experiments across the five seeds, public/evaluation leakage.

Exit gate:

```bash
python -m rsrc.cli seeds validate --all
python -m rsrc.cli generate --all --count 4 --random-seed 42
python -m rsrc.cli quality --dataset data --json
python -m pytest tests/unit tests/mathematical tests/reproducibility -q
```

Artifacts: 5 seeds, 20+ experiments, quality-gated corpus, validated canonical records.

---

## Phase 2 — Synthetic scale-out and seed corpus (Sprint 2)

**Objective:** Scale the proven generator from 5 to 100+ families and from 20 to 2,000+ validated experiments.

Tasks:

1. Problem factory: forward, inverse, equation discovery, parameter estimation, model selection, dimensional analysis, ODE/PDE identification, constraint identification, failure diagnosis.
2. Parameter/variable samplers: uniform, log-uniform, integer, categorical, correlated; constraint rejection; validity envelopes.
3. Observation generator:
   - noise-free, Gaussian, heteroscedastic, missing (MCAR/MAR), outliers, irregular sampling, narrow/wide ranges, confounding.
   - persist Parquet with units, sampler, RNG metadata, checksum.
4. Ground-truth engine:
   - analytic evaluators per seed;
   - independent numerical references with convergence study for ODE/PDE seeds;
   - invariants and dimensional properties.
5. Difficulty scoring from measurable features; L1–L5 buckets stored with raw features.
6. Compositional grammar with depth/complexity limits and scientific-validity filters.
7. Seed catalog expansion to 100+ across 8+ domains (see `docs/SPRINTS.md` §11).
8. Generation configs (`configs/generation.yaml`, `configs/domains.yaml`) and scenario matrix per seed.
9. Quality: schema/unit/stability checks, duplicate family detection, reproducible observation hashes.
10. Batch generation CLI: `rsrc generate --seed-file ... --count ... --matrix standard`.

Exit gate:

```bash
python -m rsrc.cli seeds list --json | jq 'length'          # >= 100
python -m rsrc.cli generate --matrix standard --count 2000
python -m rsrc.cli quality --dataset data/raw --json
python -m pytest tests/mathematical tests/reproducibility -q
```

Artifacts: 100+ seeds, 2,000+ experiments, 8+ domains, 5 difficulty levels.

---

## Phase 3 — Rosolver adapter, recorder, action library (Sprint 3)

**Objective:** Execute generated problems through real Rosolver and record every action.

Tasks:

1. Implement `RosolverAdapter`:
   - `capabilities()` → normalize `tool_capabilities`.
   - `execute_action()` → dispatch to `tool_*`; validate args; return normalized envelope.
   - `verify_candidate()`, `inspect_result()`, `get_experiment_state()`.
   - explicit `CapabilityError`, `ExecutionError`, `ValidationError`.

   Adapter sketch:

   ```python
   from dataclasses import dataclass
   from typing import Any, Callable, Mapping
   from rosolver.mcp import tools as rtools

   class CapabilityError(RuntimeError):
       """Raised when RSRC asks for a Rosolver capability that is not available."""

   @dataclass(frozen=True)
   class ActionEnvelope:
       action: str
       ok: bool
       payload: dict[str, Any]

   HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
       "dimensional_analysis": rtools.tool_check_dimensions,
       "formulate": rtools.tool_formulate,
       "validate_model": rtools.tool_validate_model,
       "simulate": rtools.tool_simulate,
       "calibrate": rtools.tool_calibrate,
       "screen_candidates": rtools.tool_screen_candidates,
       "verify": rtools.tool_verify,
       "check_scales": rtools.tool_check_scales,
       "validate_results": rtools.tool_validate_results,
       "audit_claims": rtools.tool_audit_claims,
       "project": rtools.tool_project,
       "report": rtools.tool_report,
   }

   def execute_action(action: str, arguments: Mapping[str, Any]) -> ActionEnvelope:
       handler = HANDLERS.get(action)
       if handler is None:
           raise CapabilityError(f"unsupported Rosolver action: {action}")
       payload = handler(dict(arguments))
       return ActionEnvelope(action=action, ok=True, payload=payload)
   ```
2. Action handlers:
   - `dimensional_analysis`, `formulate`, `validate_model`
   - `simulate` (model/ode/pde/stefan/sweep)
   - `calibrate` (single/rank_candidates/sparse_pi)
   - `screen_candidates`
   - `verify` (mms/gci/conservation/stiffness)
   - `check_scales`, `validate_results`, `audit_claims`
   - `project` (init/add_dataset/ledger/replay)
   - `report`
3. Experiment runner:
   - build public problem → run planned action sequence → record events.
   - seed-specific action plans (at least 20 families with multi-step plans).
   - retry/timeout/resource policies; failure labels.
4. Recorder:
   - append-only event log with content hashes;
   - SQLite index (`experiments`, `events`, `artifacts`, `runs`);
   - Rosolver `Project` ledger integration and replay verification.
5. Golden integration tests against a tiny heat model, an ODE, and a calibration dataset.
6. Capability matrix report generation (tool × seed domain coverage).

Exit gate:

```bash
python -m rsrc.cli run --input data/raw/batch-001.jsonl --backend rosolver
python -m rsrc.cli run --replay exp-000123
python -m pytest tests/integration -q
python -m rsrc.cli stats --json   # trajectories >= 500
```

Artifacts: 500+ recorded trajectories, replayable, with real Rosolver evidence.

---

## Phase 4 — Evaluation and corpus extraction (Sprint 4)

**Objective:** Turn trajectories into high-quality training corpora with independent scoring.

Tasks:

1. Evaluator:
   - structural recovery (SymPy equivalence, normalized match);
   - calibration (RMSE/MAE/R²), held-out validation, extrapolation;
   - dimensional and constraint validity;
   - uncertainty/identifiability diagnostics;
   - decision with explicit reason and separate fit-vs-recovery verdicts.
2. Policy state extractor:
   - assert no ground-truth/future fields;
   - state schema and action mask from capabilities;
   - budget, hypothesis count, best validation error.
3. Reward engine (`reward-1.0.0`): discovery, validation, physical, efficiency, failure/invalid penalties; recompute check.
4. Corpus builders:
   - SFT: interpretation, formulation, tool selection, result interpretation, failure diagnosis, reporting.
   - Policy: state-action-outcome transitions, including failures and recoveries.
   - Eval: held-out families, misleading datasets, non-identifiable, contradictory, equivalent solutions.
5. Prompt/response templates tied to actual adapter tool schemas; schema validation on every assistant tool call.
6. Dataset statistics and class balance report.
7. Tests: create `tests/unit/test_reward.py`, `tests/leakage/test_policy_state.py`, and tool-call validity tests; verify no-future-state, reward recomputation, tool-call validity, and eval isolation.

Exit gate:

```bash
python -m rsrc.cli dataset build --target sft
python -m rsrc.cli dataset build --target policy
python -m rsrc.cli dataset build --target eval
python -m rsrc.cli quality --dataset data/curated --json
python -m pytest tests/leakage tests/unit/test_reward.py -q
```

Artifacts: ≥3,000 SFT, ≥2,000 transitions, ≥20 eval families.

---

## Phase 5 — Curation, release, reproducibility (Sprint 5)

**Objective:** Produce the first immutable, auditable dataset release.

Tasks:

1. Dedup: canonical SymPy fingerprint, symbol normalization, parameter buckets, observation-distribution hash, lineage.
2. Splits by family/lineage: 80/10/10 plus dedicated eval suites; leakage audit across all exports.
3. Curation rules: accept/quarantine/reject with reasons; failure coverage quotas.
4. Quality report: all roadmap §9.7 metrics + domain/difficulty coverage + duplicate/leakage counts.
5. Manifest: schema/generator/seed-registry/Rosolver/evaluation/transformation versions, file hashes, counts, config hash.
6. Immutable export: `data/releases/rsrc-v0.1.0/{sft,policy,eval}/...`; refuse overwrite.
7. Data card: provenance, composition, limitations, licensing, intended use.
8. Reproduce release from config in a clean worktree; compare hashes.

Exit gate:

```bash
python -m rsrc.cli export --version 0.1.0
python -m rsrc.cli quality --dataset data/releases/rsrc-v0.1.0 --json
python -m pytest tests/reproducibility tests/leakage -q
```

Artifacts: `rsrc-v0.1.0`, manifest, quality report, data card.

---

## Phase 6 — Training baselines and evaluation (Sprint 6)

**Objective:** Demonstrate the corpora train useful models and measure generalization.

Tasks:

1. Select compact instruction model based on hardware/latency/tool-use (document decision).
2. Zero-shot and few-shot baselines on `RSRC-EVAL`.
3. SFT with TRL/PEFT LoRA; staged curriculum (understanding → reasoning → tool use → reporting).
4. Policy baseline (majority/rule/behavior cloning) then supervised policy model.
5. Evaluate:
   - LLM: variable identification, formulation, dimensional reasoning, tool-call validity, interpretation, failure diagnosis, reporting.
   - Policy: action accuracy, discovery success, actions/discovery, invalid rate, recovery, premature stop, false acceptance, cost.
6. Held-out family/composition evaluation; leakage check between train and eval.
7. Model cards + experiment tracking (MLflow) + reproducible commands.

Exit gate:

```bash
python -m rsrc.training.evaluate --model artifacts/sci-llm --dataset data/releases/rsrc-v0.1.0/eval
python -m rsrc.training.evaluate_policy --model artifacts/policy --dataset data/releases/rsrc-v0.1.0/eval
```

Artifacts: two trained baselines, metrics vs. baselines, model cards.

---

## 2. Dependency graph

```
S0 scaffolding
  └─ S1 generation vertical slice + 5 seeds
       └─ S2 scale-out + 100 seeds
            └─ S3 adapter + trajectories
                 └─ S4 evaluation + corpus builders
                      └─ S5 release v0.1.0
                           └─ S6 training + benchmark
```

Parallelizable within sprints:

- S2 domain seed authoring can run in parallel with sampler/observation work once the seed schema is frozen.
- S3 adapter handlers can be built per tool family in parallel; integration tests converge at the end.
- S4 SFT/policy/eval builders can be developed in parallel against golden trajectories.
- S5 documentation/data card can start as soon as the manifest schema is stable.

---

## 3. Work breakdown and estimates

| Workstream | Sprint(s) | Estimate | Notes |
| --- | --- | --- | --- |
| Generation-subset schemas + serialization | S1 | 3–4 d | Done in Sprint 1; extended as needed |
| Registry + fingerprints | S1–S2 | 5–7 d | 100 seeds is content-heavy |
| Expression/unit validation | S1 | 3–4 d | SymPy AST, Rosolver units |
| Ground truth + reference solvers | S1–S2 | 6–8 d | S1 covers analytic + one ODE; PDEs in S2 |
| Samplers + observations | S1–S2 | 5–6 d | S1 baseline + noise; S2 full matrix |
| Rosolver adapter | S3 | 6–8 d | 15 tools + error taxonomy |
| Recorder + ledger + replay | S3 | 4–5 d | SQLite + Project |
| Evaluator + reward | S4 | 5–6 d | Separate fit vs. recovery |
| Corpus builders | S4 | 5–6 d | 6 SFT tasks + policy |
| Dedup/splits/release | S5 | 5–6 d | Leakage audits |
| Training/eval | S6 | 8–10 d | Hardware dependent |

---

## 4. Verification ladder

Every merge runs the fast ladder; nightly runs the full ladder.

```bash
# Fast (pre-commit/CI PR)
ruff check src tests
mypy src
python -m pytest tests/unit tests/mathematical -q
python -m rsrc.cli seeds validate --all

# Integration (nightly)
python -m pytest tests/integration tests/reproducibility -q
python -m rsrc.cli generate --matrix smoke --count 50
python -m rsrc.cli run --input data/raw/smoke.jsonl --backend rosolver

# Release (tag)
python -m pytest tests -q
python -m rsrc.cli quality --dataset data/curated --json
python -m rsrc.cli export --version 0.1.0
```

Quality thresholds for merge:

- Schema validation: 100% of emitted records.
- Ground-truth verification: 100% for accepted records.
- Reproducibility: 100% of sampled reruns byte-identical.
- Leakage: 0 known incidents (hard fail).
- Invalid tool calls: 0 in accepted SFT tool-use labels.
- Duplicate rate: < 1% after dedup.

---

## 5. Concrete generation runbook (first vertical slice)

Seed: `fluid_drag_001`; equation `Fd = 0.5*rho*Cd*A*v**2`.

1. Sample `rho ∈ [0.8, 1.3]`, `A ∈ [0.01, 10]`, `v ∈ [0.1, 80]`, `Cd = 0.47` (hidden for discovery).
2. Compute ground truth `Fd` analytically; store under `data/evaluation/ground_truth/`.
3. Generate 500 observations at `v` grid with 2% Gaussian noise; save Parquet plus metadata.
4. Build public problem: variables, units, observations, assumptions (`constant Cd`, `fixed A`), allowed tools.
5. Run Rosolver actions:
   - `check_dimensions` on `Fd = 0.5*rho*Cd*A*v**2`;
   - `formulate` with relation `Fd = fn(rho, Cd, A, v)` and dims;
   - `calibrate` candidate `0.5*rho*Cd*A*v**2` with `Cd` free;
   - `calibrate(mode="rank_candidates")` against alternatives `Fd ~ v`, `Fd ~ v^2`, `Fd ~ v^3`;
   - `validate_results` against held-out observations;
   - `report` for the completed run.
6. Evaluate structural recovery, parameter error, extrapolation error, dimensional validity.
7. Emit SFT examples: interpretation, formulation, tool selection (at each state), result interpretation, failure diagnosis (e.g., linear candidate rejected), report.
8. Emit policy transitions for each action with reward and next state.
9. Fingerprint and deduplicate; assign to train/val/test by family lineage.

This slice is the template every seed must implement, with domain-specific tools substituted (e.g., `verify_gci` for PDE seeds, `simulate_stefan` for phase-change).

---

## 6. Risks and mitigations

| Risk | Trigger | Mitigation |
| --- | --- | --- |
| Adapter drifts from Rosolver API | Rosolver upgrade | Pin version; contract tests on tool schemas; capability check at startup |
| Ground truth contaminated by discovery | Reuse of solver | Separate reference implementation; MMS/GCI evidence; evaluator-only access |
| Seed content bottleneck | <100 families | Template families + parameterized variants; domain authoring sprints |
| Synthetic data too easy | near-perfect metrics | Difficulty ladder, misleading variants, eval on unseen families |
| Leakage via fingerprints | near-duplicate families | Family/lineage split; canonical fingerprint; CI leakage test |
| Policy learns early stop | reward imbalance | Penalize false acceptance/premature stop; audit weight sensitivity |
| Compute limits | long PDE sims | Cap cells/steps; smoke matrix in CI; full batch nightly |
| Scope creep into training | pressure for demos | Gate S6 on S5 release; no fine-tuning before then |

---

## 7. Change control

- Schema changes require a version bump and a migration note.
- Seed changes require a new `version` and, if ground truth changes, a new lineage ID.
- Adapter changes require updated capability snapshot and integration tests.
- Reward changes require a new `reward_version` and side-by-side recomputation report.
- Releases are immutable; fixes ship as `0.1.1`, `0.2.0`, etc.

---

## 8. Definition of done (program)

The program is done for v0.1 when:

1. `rsrc-v0.1.0` exists with manifest, quality report, and data card.
2. 100+ seeds, 2,000+ experiments, 500+ trajectories, 3,000+ SFT examples, 2,000+ transitions, 20+ eval families.
3. Every accepted record passes schema, unit, ground-truth, reproducibility, duplicate, and leakage gates.
4. The adapter exercises the full applicable Rosolver tool set and fails explicitly where unsupported.
5. Scientific LLM and policy baselines are trained and evaluated on held-out families, with reproducible commands and model cards.
6. A clean checkout can regenerate the release from pinned configs and hashes.
