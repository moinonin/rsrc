# RSRC — Rosolver Scientific Reasoning Corpus

**Specification version:** 1.0.0  
**Status:** Draft for implementation  
**Normative source:** [`ROSOLVER_ROADMAP.md`](./ROSOLVER_ROADMAP.md)  
**Machine contract:** [`.githeri/specs/rsrc.spec.yaml`](../.githeri/specs/rsrc.spec.yaml)  
**Implementation runway:** [`.githeri/plans/rsrc.plan.md`](../.githeri/plans/rsrc.plan.md) · [one-page plan](./RSRC_PLAN.md)  
**Sprint guide:** [`SPRINTS.md`](./SPRINTS.md)

This document compresses the roadmap into an implementable contract. Where this document and the roadmap disagree, the roadmap wins; where this document is silent, the roadmap is authoritative.

---

## 1. Purpose

RSRC is an independent data-engineering subsystem that converts **well-known mathematical and physical laws** into **reproducible synthetic corpora** for two models:

| Model | Dataset | Learns |
| --- | --- | --- |
| Rosolver Scientific LLM | `RSRC-SFT` | Problem interpretation, mathematical formulation, tool selection, result interpretation, failure diagnosis, scientific reporting |
| System One Discovery Policy | `RSRC-POLICY` | Which computational action to take next, given the visible problem state and budget |
| — | `RSRC-EVAL` | Held-out benchmark; never trained on and never used for model selection |

The defining loop is:

```
Known equation → sampled physical configuration → synthetic observations
      → Rosolver action trajectory → independent ground truth evaluation
      → SFT example + policy transition + evaluation record
```

RSRC must not depend on a particular LLM, policy architecture, or Rosolver backend. Rosolver is the execution engine; RSRC owns generation, orchestration, recording, curation, and dataset contracts.

**Sequencing.** Synthetic generation is the first post-setup deliverable. Sprint 0 establishes the repo, CI, and ADRs. Sprint 1 ships a working generator on five launch seeds and produces a validated corpus. Only the schemas and contracts required by generation are built before that corpus exists; the rest follow the data.

---

## 2. Goals and non-goals

### 2.1 Goals

- **G1 — Synthetic corpus at scale.** Generate thousands of validated experiments from 100+ registered equation families across 8+ domains and 5 difficulty levels.
- **G2 — Rosolver-native extraction.** Exercise every applicable Rosolver capability (`check_dimensions`, `formulate`, `simulate`, `calibrate`, `verify`, `validate_results`, `screen_candidates`, `report`, `project`) and record its structured output as training evidence.
- **G3 — Independent ground truth.** Maintain an analytical or independently verified numerical reference that is never produced by the discovery path being evaluated.
- **G4 — Leakage-proof partitions.** Separate public, evaluation, and restricted information at the storage and process level; split by equation family and generator lineage.
- **G5 — Two training products.** Emit schema-valid SFT JSONL and policy-transition JSONL with provenance back to canonical experiment records.
- **G6 — Reproducibility.** Identical config + seed + Rosolver version ⇒ byte-identical canonical records and dataset exports.
- **G7 — Extensibility.** Add domains, tools, and external data without changing the canonical schema major version.

### 2.2 Non-goals for v0.1

- Pretraining a foundation model from scratch.
- Replacing Rosolver's deterministic math with LLM-generated math.
- Treating model-generated prose as evidence.
- Internet-dependent generation.
- Vector databases or distributed infrastructure.
- Reinforcement learning before supervised trajectories are reliable.
- Fabricating Rosolver capabilities or silently converting failed runs into successes.
- External literature ingestion (deferred; hook points only).

---

## 3. Architecture

```
                     ┌──────────────────────┐
                     │  Seed Registry (YAML)│
                     │  100+ equation seeds │
                     └──────────┬───────────┘
                                │
                     ┌──────────▼───────────┐
                     │ Scientific Problem   │
                     │ Factory              │
                     └────┬───────────┬─────┘
                          │           │
             ┌────────────▼──┐   ┌────▼─────────────┐
             │ Ground Truth  │   │ Observation      │
             │ Engine        │   │ Generator        │
             │ (SymPy / ref) │   │ (noise/corrupt)  │
             └────┬──────────┘   └────┬─────────────┘
                  │                   │
                  └─────────┬─────────┘
                            │ public problem + observations
                     ┌──────▼────────────┐
                     │ Rosolver Adapter  │
                     │ 15 tools + ledger │
                     └──────┬────────────┘
                            │
                     ┌──────▼────────────┐
                     │ Experiment Runner │
                     │ + Recorder        │
                     └──────┬────────────┘
                            │
              ┌─────────────┼─────────────┐
              │             │             │
      ┌───────▼─────┐ ┌─────▼──────┐ ┌────▼─────────┐
      │ Evaluator   │ │ Trajectory │ │ Quality Gate │
      │ (independent)│ │ Extractor  │ │ (dedup/leak) │
      └───────┬─────┘ └─────┬──────┘ └────┬─────────┘
              └─────────────┼─────────────┘
                     ┌──────▼────────────┐
                     │ Dataset Builder   │
                     └───┬────┬────┬─────┘
                         │    │    │
                      SFT  POLICY EVAL
```

Hard separation rules:

1. The **Ground Truth Engine** never calls the discovery path.
2. The **Evaluator** reads ground truth; the model-facing runtime cannot.
3. The **Rosolver Adapter** invokes real Rosolver APIs/MCP tools and reports unsupported operations explicitly.
4. The **Recorder** stores evidence (inputs, tool arguments, outputs, status, versions), not hidden chain-of-thought.

---

## 4. Canonical data contracts

Use Pydantic v2 at runtime and emit JSON Schema from the same models. All records carry `schema_version`.

### 4.1 Entities

| Entity | Purpose | Key fields |
| --- | --- | --- |
| `Seed` | Registered equation family | `seed_id`, `domain`, `problem_classes`, `variables`, `parameters`, `constraints`, `validity`, `ground_truth`, `generation`, `version`, `lineage` |
| `Experiment` | One sampled instance | `experiment_id`, `seed_id`, `metadata`, `problem`, `ground_truth_ref`, `trajectory`, `evaluation`, `provenance` |
| `Observation` | Public measurements | `observation_id`, `experiment_id`, `columns`, `units`, `sampling`, `noise`, `artifacts` |
| `TrajectoryEvent` | Auditable action/observation | `event_id`, `sequence`, `event_type`, `actor`, `action`, `observation`, `execution` |
| `Candidate` | Proposed equation | `candidate_id`, `expression`, `canonical_expression`, `parameters`, `properties`, `evaluation`, `status` |
| `Evaluation` | Independent scoring | equation recovery, calibration, physical validity, generalization, uncertainty, decision |
| `SFTRecord` | Instruction example | `sample_id`, `task_type`, `messages`, `labels`, `provenance` |
| `PolicyTransition` | State-action-outcome | `transition_id`, `state`, `action`, `next_state`, `outcome`, `reward`, `terminal` |
| `DatasetManifest` | Immutable release | versions, hashes, splits, counts, quality report, provenance |

### 4.2 Information partitions

```
data/
  public/       # model-visible problems and observations
  evaluation/   # ground truth, reference solutions, metric outputs
  restricted/   # held-out seeds, test answers, future outcomes
```

- Public records may reference observations by opaque ID only.
- Evaluation and restricted records live behind a separate loader/credential.
- A training-time process must fail closed if it attempts to open `evaluation/` or `restricted/`.
- The same partition rules apply to SFT and policy exports.

### 4.3 Seed example (illustrative)

```yaml
seed_id: fluid_drag_001
version: "1.0.0"
domain: fluid_mechanics
problem_classes: [equation_discovery, parameter_estimation, dimensional_analysis]
system:
  type: explicit
  expression: "0.5 * rho * Cd * A * v**2"
variables:
  - {name: rho, symbol: rho, role: independent, unit: kg/m^3, domain: {minimum: 0.8, maximum: 1.3}}
  - {name: Cd,  symbol: Cd,  role: parameter,   unit: dimensionless, domain: {minimum: 0.01, maximum: 2.0}}
  - {name: A,   symbol: A,   role: independent, unit: m^2, domain: {minimum: 0.01, maximum: 10.0}}
  - {name: v,   symbol: v,   role: independent, unit: m/s, domain: {minimum: 0.1, maximum: 80.0}}
  - {name: Fd,  symbol: Fd,  role: dependent,   unit: N}
constraints: ["rho > 0", "A > 0", "Cd > 0", "v >= 0"]
validity:
  assumptions: ["constant drag coefficient", "fixed reference area", "incompressible flow"]
  regime: "subcritical, Re in [1e3, 2e5]"
ground_truth:
  kind: analytical
  verification: [symbolic, dimensional, numerical]
  invariants: ["Fd scales as v^2 at fixed rho, Cd, A"]
generation:
  sampler: loguniform
  observation_model: gaussian
  difficulty_axes: [noise, range, missingness, confounding]
rosolver:
  expected_tools: [check_dimensions, formulate, calibrate, screen_candidates, validate_results, report]
provenance:
  author: rsrc-core
  source: classical_mechanics
```

### 4.4 Trajectory event example

```json
{
  "event_id": "evt_0003",
  "sequence": 3,
  "event_type": "tool_execution",
  "actor": "system_one",
  "action": {"name": "calibrate", "arguments": {"equation": "0.5*rho*Cd*A*v**2", "free_params": ["Cd"]}},
  "observation": {"status": "success", "result_ref": "results/0003"},
  "execution": {"duration_ms": 41, "tool_version": "rosolver-0.2.0", "backend": "mcp"}
}
```

### 4.5 SFT record example

```json
{
  "sample_id": "sft_000001",
  "task_type": "tool_selection",
  "messages": [
    {"role": "system", "content": "You are a scientific reasoning assistant operating Rosolver. Emit only valid tool calls."},
    {"role": "user", "content": "Observations show force proportional to v^2. Which tool establishes dimensional consistency?"},
    {"role": "assistant", "content": "{\"tool\":\"check_dimensions\",\"arguments\":{\"equation\":\"Fd = 0.5*rho*Cd*A*v**2\",\"dims\":{\"Fd\":\"N\",\"rho\":\"kg/m^3\",\"A\":\"m^2\",\"v\":\"m/s\"}}}"}
  ],
  "labels": {"correct_tool": "check_dimensions", "validated": true, "reward": 1.0},
  "provenance": {"experiment_id": "rsrc-exp-000001", "seed_id": "fluid_drag_001"}
}
```

### 4.6 Policy transition example

```json
{
  "transition_id": "transition_0007",
  "state": {
    "problem": {"domain": "heat_transfer", "problem_class": "pde_identification", "difficulty": "L4"},
    "observations": {"samples": 256, "noise": 0.01, "missing_rate": 0.0},
    "discovery_state": {"hypotheses_tested": 2, "best_validation_error": 0.08, "budget_remaining": 6},
    "available_actions": ["dimensional_analysis", "simulate", "calibrate", "verify_gci", "residual_analysis", "stop"]
  },
  "action": {"type": "verify_gci", "arguments": {"cells": [32, 64, 128]}},
  "next_state": {"discovery_state": {"hypotheses_tested": 3, "best_validation_error": 0.05, "budget_remaining": 5}},
  "outcome": {"execution_success": true, "validation_improvement": true, "budget_consumed": 1},
  "reward": 0.7,
  "terminal": false,
  "reward_version": "reward-1.0.0"
}
```

---

## 5. Synthetic generation protocol

For every experiment, in order:

1. **Select seed + variants.** Choose seed, difficulty target, noise level, missingness, outlier rate, sampling range, and optional misleading/counterfactual variant.
2. **Sample configuration.** Draw independent variables and parameters within validity domains using the seed's sampler; reject samples that violate constraints.
3. **Compute ground truth independently.** Analytic evaluation where available; otherwise an independently configured reference solver with a documented convergence study. Rosolver output is *not* the ground truth.
4. **Generate public observations.** Apply the configured noise/corruption model and persist to Parquet. Record the RNG seed and observation model.
5. **Construct the task.** Produce a natural-language + structured problem statement containing only public information, plus allowed assumptions, constraints, and available tools.
6. **Run the Rosolver trajectory.** Execute the planned or policy-selected action sequence through the adapter. Record every tool call and result.
7. **Evaluate independently.** Compare candidates to ground truth structurally and numerically (calibration vs. validation vs. extrapolation vs. dimensional validity).
8. **Pass quality gates.** Reject or quarantine on schema, unit, stability, identifiability, leakage, or duplicate failure.
9. **Emit canonical record.** Persist experiment + trajectory + evaluation + provenance.
10. **Derive training views.** Build SFT examples, policy transitions, and evaluation items as projections of the canonical record.

### 5.1 Required variation axes

Noise-free, low/moderate/high Gaussian noise, heteroscedastic noise, missing values, outliers, narrow/wide ranges, irregular sampling, confounding variables, unknown parameters, incorrect assumptions, alternate functional forms, non-identifiable regimes, and contradictory observations.

### 5.2 Difficulty

Difficulty is computed from measured properties, not labels alone:

```
difficulty_score = w1 * variables + w2 * unknown_parameters + w3 * expression_depth
                 + w4 * noise + w5 * missingness + w6 * extrapolation_distance
                 + w7 * model_ambiguity + w8 * coupling
```

Bucket L1–L5 from the score, and store the raw features so thresholds can be recalibrated without regenerating.

---

## 6. Rosolver adapter contract

The adapter wraps the installed `rosolver` package (v0.2.0). Prefer calling `rosolver.mcp.tools.tool_*` entry points so Python and MCP paths share identical argument/result schemas. Also support the project ledger (`rosolver.Project`).

```python
class RosolverAdapter:
    def capabilities(self) -> dict: ...
    def analyze_problem(self, problem: dict) -> dict: ...
    def execute_action(self, action: dict) -> dict: ...
    def inspect_result(self, experiment_id: str) -> dict: ...
    def verify_candidate(self, candidate: dict) -> dict: ...
    def get_experiment_state(self, experiment_id: str) -> dict: ...
```

### 6.1 Tool mapping

| Adapter action | Rosolver entry point | Corpus use |
| --- | --- | --- |
| `capabilities` | `tool_capabilities` | Available actions, versions, limits |
| `dimensional_analysis` | `tool_check_dimensions` | Unit validity, Buckingham-Pi groups |
| `formulate` | `tool_formulate` | Candidate equations from qualitative DAGs |
| `validate_model` | `tool_validate_model` | AST-safe model checks, unit/DAG validation |
| `simulate_ode` | `tool_simulate(solver="ode")` | Trajectories for dynamical systems |
| `simulate_pde` | `tool_simulate(solver="pde")` | Field observations for heat/advection/diffusion |
| `simulate_stefan` | `tool_simulate(solver="stefan")` | Moving-boundary phase-change corpora |
| `simulate_sweep` | `tool_simulate(solver="sweep")` | Parameter sweeps / response surfaces |
| `calibrate` | `tool_calibrate(mode="single")` | Parameter recovery, uncertainty, identifiability |
| `rank_candidates` | `tool_calibrate(mode="rank_candidates")` | Model discrimination, BIC/AIC labels |
| `screen_candidates` | `tool_screen_candidates` | Symbolic-regression gatekeeping examples |
| `verify_mms` | `tool_verify(method="mms")` | Manufactured-solution correctness |
| `verify_gci` | `tool_verify(method="gci")` | Grid convergence, numerical uncertainty |
| `verify_conservation` | `tool_verify(method="conservation_pde"/"conservation_ode")` | Invariant audits |
| `verify_stiffness` | `tool_verify(method="stiffness")` | Solver-selection reasoning |
| `check_scales` | `tool_check_scales` | Order-of-magnitude plausibility |
| `validate_results` | `tool_validate_results` | ASME V&V 20-style validation |
| `audit_claims` | `tool_audit_claims` | Claim-level verification trajectories |
| `project` | `tool_project` | Immutable run ledger and replay |
| `report` | `tool_report` | Reporting examples (Markdown/JSON/LaTeX) |
| `import_external` | `tool_import_external` | Future external solver corpora (deferred) |

Rules:

- Unknown action ⇒ typed `CapabilityError`; never simulate success.
- Every call stores arguments, normalized result, status, duration, tool version, and a content hash.
- The adapter never re-implements dimensional analysis, calibration, simulation, or verification math.
- Rosolver version and adapter version are pinned in every manifest.

### 6.2 Canonical action catalogue

`dimensional_analysis`, `formulate`, `simulate`, `calibrate`, `rank_candidates`, `screen_candidates`, `residual_analysis`, `verify_mms`, `verify_gci`, `verify_conservation`, `check_scales`, `independent_validation`, `report`, `stop`.

The policy's action space is the seed's applicable subset; unavailable actions are excluded from the state rather than presented and rejected.

---

## 7. Corpus extraction

Every canonical experiment may emit:

| Product | Transformation |
| --- | --- |
| `problem_interpretation` | Public statement → variables, class, assumptions, missing info |
| `mathematical_formulation` | Variables/observations → candidate structures, dimensionless groups |
| `tool_selection` | State + capability list → one valid structured tool call |
| `result_interpretation` | Tool result → evidence-grounded interpretation |
| `failure_diagnosis` | Failed/inconclusive run → cause + next action |
| `scientific_reporting` | Completed run → methods, equations, uncertainty, validation |
| `policy_transition` | Visible state + chosen action + outcome + reward |

### 7.1 Policy state construction

State must be derivable from information available at that decision point only. Forbidden in state: ground-truth equation, hidden test observations, future outcomes, evaluator notes, seed `ground_truth` block.

### 7.2 Reward

```
R = w1*R_discovery + w2*R_validation + w3*R_physical
  + w4*R_efficiency - w5*C_failure - w6*C_invalid
```

- Versioned (`reward-1.0.0`), deterministic, recomputable from stored outcomes.
- Efficiency must not dominate; false acceptance and premature stop are penalized more than extra valid actions.
- Reward weights are config and are audited for perverse incentives.

---

## 8. Quality gates

Every record must pass:

1. Schema validation (Pydantic + JSON Schema).
2. Variable/role/unit validation.
3. Expression parsing and AST-safety checks.
4. Dimensional consistency where applicable.
5. Domain/constraint checks.
6. Numerical stability and overflow/domain-error checks.
7. Ground-truth reproducibility (independent recomputation).
8. Observation reproducibility (same RNG ⇒ same bytes).
9. Duplicate detection (canonical SymPy fingerprint + lineage).
10. Leakage check (split by family/lineage; no evaluation/restricted references in public or training).

### 8.1 Dedup fingerprint

```
fingerprint = sha256(
  canonical_sympy_expression
  + sorted(variable_roles)
  + normalized_units
  + parameter_ranges_bucket
  + generator_lineage
)
```

Symbol renames and algebraic reorderings must collapse to the same family fingerprint.

### 8.2 Splits

80/10/10 by **mathematical family and generator lineage**, never by random experiment ID. `RSRC-EVAL` additionally holds unseen families, unseen compositions, non-identifiable systems, and contradictory observations.

### 8.3 Release metrics

Track valid-experiment %, ground-truth verified %, reproducibility %, duplicate %, invalid tool-call %, domain coverage, difficulty distribution, failure-recovery coverage, class balance, leakage incidents. Every release ships a quality report and manifest.

---

## 9. CLI and repository contract

```
rsrc seeds list|show|validate
rsrc generate --seed ... --count ... --difficulty ... --noise ...
rsrc run --input ... --backend rosolver
rsrc evaluate --input ...
rsrc curate --input ... --output ...
rsrc dataset build --target sft|policy|eval
rsrc quality --dataset ...
rsrc export --version ...
rsrc stats
```

- JSON output with `--json`; human tables by default.
- Nonzero exit codes on failure.
- Record execution metadata; deterministic reruns.
- Refuse to overwrite immutable releases.

Repository layout follows roadmap §11 (`src/rsrc/{registry,seeds,generators,observations,ground_truth,adapters,execution,evaluation,trajectories,quality,datasets,training,benchmarks,cli}`, `schemas/`, `configs/`, `data/`, `tests/`).

---

## 10. Acceptance criteria for v0.1

| Area | Criterion |
| --- | --- |
| Contracts | All schemas validate; invalid expressions/units rejected; provenance complete |
| Seeds | ≥100 registered families across ≥8 domains and ≥8 problem classes |
| Experiments | ≥2,000 reproducible experiments with independently stored ground truth |
| Trajectories | ≥500 complete trajectories; ≥1,000 validated tool-use examples |
| Corpora | ≥3,000 SFT examples; ≥2,000 policy transitions; ≥20 isolated evaluation families |
| Rosolver | Every supported action executes through the adapter with recorded outputs; unsupported actions error explicitly |
| Leakage | Zero known family/lineage leakage; automated leakage tests pass |
| Reproducibility | Same config + seed + versions ⇒ identical records and exports |
| Training | Scientific LLM and policy baselines trained and evaluated on held-out families; results reproducible |
| Release | Immutable `rsrc-v0.1.0` with manifest, quality report, and data card |

---

## 11. Reliability and security

- Parse expressions into approved SymPy forms; never `eval` generated Python.
- Bound expression depth, numerical runtime, memory, and CPU.
- Validate all tool arguments against schemas before execution.
- Fail closed on unknown tools, invalid units, non-finite outputs, or access to restricted paths.
- Keep evaluation and restricted data unreadable from training/inference processes.
- CPU-first; GPU only after profiling demonstrates benefit.

---

## 12. Risks and open decisions

| Risk | Mitigation |
| --- | --- |
| Rosolver coverage gaps | Capability registry + explicit errors; seed only what is supported |
| Generator becomes the evaluator | Separate implementation, independent reference solvers, MMS/GCI evidence |
| High R² mistaken for discovery | Structural + dimensional + extrapolation metrics; report separately |
| Family leakage | Lineage IDs, canonical fingerprints, split audits in CI |
| Synthetic data too clean | Noise/missing/outlier/confounding/counterfactual ladders |
| LLM memorizes templates | Held-out families and compositions in `RSRC-EVAL` |
| Scope creep into training | Training starts only after Sprint 4 exit criteria |

Open decisions for Sprint 0 review:

1. Initial compact model and hardware budget.
2. SQLite schema/index keys for experiment lookup.
3. Whether policy actions include `report` (costly) or only scientific steps.
4. Canonical unit library: Rosolver's supported SI set vs. `pint`.
5. Release licensing and data card format.
