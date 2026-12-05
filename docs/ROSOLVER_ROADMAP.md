The specification below establishes RSRC as an independent data-engineering subsystem for Rosolver. It is designed to produce two complementary training assets:

1. **Rosolver Scientific LLM:** learns scientific problem interpretation, mathematical reasoning, hypothesis formulation and tool usage.
2. **System One Discovery Policy:** learns which computational action to take next, based on the problem state and observed results.

The primary data source will be synthetic experiments generated from known mathematical ground truth. This avoids dependence on large external research corpora during the initial development and gives us exact control over correctness, difficulty, noise, failure conditions and validation.

The specification also makes one architectural distinction: RSRC must remain independent of any particular LLM, System One implementation or Rosolver execution backend.

# RSRC — Rosolver Scientific Reasoning Corpus

## Dataset Engineering & Model Training Specification

**Project:** Rosolver Intelligence\
**Component:** Rosolver Scientific Reasoning Corpus (RSRC)\
**Specification version:** 1.0.0\
**Status:** Implementation specification\
**Primary domain:** General scientific reasoning and mathematical discovery\
**Primary data strategy:** Synthetic experiment generation\
**Training objectives:** Specialized Scientific LLM + System One Discovery Policy\
**Integration target:** Rosolver\
**Implementation language:** Python\
**Data formats:** JSONL, Parquet, JSON Schema\
**License strategy:** Original synthetic data, with explicit provenance and redistribution metadata

---

# 1. Executive Summary

RSRC is a synthetic scientific reasoning dataset engineering system designed to train specialized AI models capable of conducting mathematical discovery through Rosolver.

The system will generate, execute, evaluate, validate and curate scientific problems with known mathematical ground truth.

RSRC must teach models to:

1. Understand scientific problems and identify relevant variables.
2. Formulate mathematically meaningful hypotheses.
3. Identify governing relationships and mathematical structures.
4. Select appropriate mathematical and numerical methods.
5. Operate Rosolver through its available interfaces.
6. Interpret computational results.
7. Identify invalid equations, numerical instability and overfitting.
8. Revise hypotheses based on computational evidence.
9. Determine when a discovery satisfies predefined verification and validation criteria.
10. Communicate results with appropriate mathematical and scientific justification.

RSRC will produce two primary training datasets.

| Dataset     | Purpose                                                              | Model                   |
| ----------- | -------------------------------------------------------------------- | ----------------------- |
| RSRC-SFT    | Scientific reasoning, mathematical formulation and tool-use examples | Specialized LLM         |
| RSRC-POLICY | Sequential scientific decisions and action selection                 | System One policy model |

A third dataset, RSRC-EVAL, will contain isolated evaluation problems and must never be included in training.

The architecture must support future integration of external scientific datasets, experimental observations, additional mathematical engines and specialized scientific domains without changing the core data contract.

## 2. Objectives and Non-objectives

### 2.1 Primary objectives

**O1 — Synthetic scientific problem generation**

Generate scientifically meaningful mathematical problems with exact ground truth and configurable complexity.

**O2 — Reproducible computational experiments**

Execute generated problems using Rosolver and record all relevant computational outcomes.

**O3 — Scientific reasoning supervision**

Produce high-quality examples of problem interpretation, hypothesis generation, mathematical reasoning and computational decisions.

**O4 — Sequential decision training**

Produce state-action-outcome trajectories suitable for training a System One decision policy.

**O5 — Independent evaluation**

Establish a benchmark for measuring scientific discovery capabilities on previously unseen mathematical systems.

**O6 — Extensibility**

Support multiple mathematical domains, model architectures and computational backends.

### 2.2 Non-objectives

RSRC v1.0 must not attempt to:

- Train a general-purpose foundation LLM from scratch.
- Replace Rosolver's deterministic mathematical engine.
- Treat generated explanations as mathematical evidence.
- Guarantee scientific correctness solely through language-model evaluation.
- Depend on internet access during normal dataset generation.
- Assume that every scientific problem has a unique recoverable equation.
- Introduce autonomous execution without defined tool permissions and resource limits.
- Assume a particular internal System One architecture.

The first version is a dataset engineering and training infrastructure project, not a fully autonomous scientific researcher.

---

# 3. System Architecture

## 3.1 High-level architecture

The system consists of seven independently testable components.

```
                    RSRC
                     |
        +------------+-------------+
        |                          |
  Problem Factory             Seed Registry
        |                          |
        +------------+-------------+
                     |
             Scientific Generator
                     |
          +----------+----------+
          |                     |
   Ground Truth Engine    Observation Generator
          |                     |
          +----------+----------+
                     |
             Rosolver Adapter
                     |
             Experiment Runner
                     |
          +----------+----------+
          |                     |
    Deterministic          Experiment
     Evaluation             Recorder
          |                     |
          +----------+----------+
                     |
               Quality Gate
                     |
              Dataset Builder
                     |
        +------------+-------------+
        |            |             |
     RSRC-SFT     RSRC-POLICY   RSRC-EVAL
        |            |             |
        v            v             v
    Scientific    System One    Independent
       LLM         Policy       Evaluation
```

The architecture must maintain separation between:

- Problem generation.
- Ground-truth computation.
- Rosolver execution.
- Outcome evaluation.
- Dataset construction.
- Model training.

This separation prevents the model from becoming its own evaluator.

## 3.2 Component responsibilities

### A. Seed Registry

Maintains the canonical mathematical problems used to generate experiments.

Each seed defines:

- Mathematical domain.
- Governing equation or system.
- Independent variables.
- Dependent variables.
- Unknown parameters.
- Parameter constraints.
- Physical or mathematical assumptions.
- Validity domain.
- Expected mathematical properties.
- Generator implementation.
- Ground-truth verification procedure.

Seeds must be versioned.

### B. Scientific Problem Factory

Generates scientific tasks from registered mathematical seeds.

It must support:

- Forward problems.
- Inverse problems.
- Equation discovery.
- Parameter identification.
- Model selection.
- Dimensional analysis.
- Differential equation discovery.
- Constraint identification.
- Numerical verification.
- Failure diagnosis.

### C. Ground Truth Engine

Maintains the exact mathematical solution independently of the discovery process.

It must support:

- Analytical equations.
- Symbolic derivatives.
- Known parameter values.
- Synthetic reference solutions.
- Numerical reference solutions.
- Dimensional properties.
- Boundary and initial conditions.
- Known solution invariants.

The ground-truth engine must not reveal hidden answers to the model during training inference.

### D. Observation Generator

Converts mathematical ground truth into observations.

It must support:

- Noise-free observations.
- Gaussian noise.
- Heteroscedastic noise.
- Missing observations.
- Outliers.
- Measurement uncertainty.
- Irregular sampling.
- Limited observation ranges.
- Confounding variables.
- Multiple experimental conditions.

### E. Rosolver Adapter

Provides a stable interface between RSRC and Rosolver.

The adapter must use existing Rosolver capabilities wherever possible.

It must not duplicate mathematical functionality already implemented in Rosolver.

Required interface:

```
class RosolverAdapter:

    def capabilities(self) -> dict:
        ...

    def analyze_problem(self, problem: dict) -> dict:
        ...

    def execute_action(self, action: dict) -> dict:
        ...

    def inspect_result(self, experiment_id: str) -> dict:
        ...

    def verify_candidate(self, candidate: dict) -> dict:
        ...

    def get_experiment_state(self, experiment_id: str) -> dict:
        ...
```

These are adapter contracts, not assumptions that identical methods already exist in Rosolver.

Implementation must map them to actual Rosolver Python APIs, CLI commands or MCP tools.

The adapter must expose a capability registry describing which operations are available.

Unsupported operations must return explicit capability errors rather than simulated success.

### F. Experiment Recorder

Records the complete sequence of:

- Initial problem.
- Model decisions.
- Tool calls.
- Tool arguments.
- Tool results.
- Intermediate hypotheses.
- Rejected hypotheses.
- Computational observations.
- Final evaluation.
- Execution metadata.

Every experiment must be reproducible.

### G. Dataset Builder

Transforms validated experiment records into:

- Scientific LLM instruction examples.
- Scientific tool-use examples.
- System One state-action examples.
- Complete sequential trajectories.
- Evaluation benchmarks.

---

# 4. Mathematical Domain Coverage

RSRC must initially support general scientific reasoning.

Do not restrict the corpus to physics or engineering.

## 4.1 Initial domain taxonomy

| Domain                 | Example problems                                   |
| ---------------------- | -------------------------------------------------- |
| Algebra                | Polynomial relationships, nonlinear equations      |
| Calculus               | Derivatives, integrals, optimization               |
| Differential equations | ODEs, PDEs, dynamical systems                      |
| Mechanics              | Motion, forces, drag, energy                       |
| Fluid mechanics        | Flow, transport, turbulence-inspired models        |
| Thermodynamics         | Heat transfer, energy balances                     |
| Chemical engineering   | Reaction kinetics, mass transfer                   |
| Statistics             | Regression, uncertainty, parameter estimation      |
| Finance                | Return dynamics, volatility, risk relationships    |
| Control systems        | Dynamic response, stability, system identification |
| Numerical analysis     | Approximation, convergence, stability              |
| Geometry               | Structural relationships and geometric constraints |

These categories are organizational labels, not separate model architectures.

## 4.2 Mathematical problem classes

Every problem must belong to one or more of the following classes:

1. Explicit equation discovery.
2. Implicit equation discovery.
3. Parameter estimation.
4. Functional relationship identification.
5. System identification.
6. Differential equation identification.
7. Constrained optimization.
8. Dimensional analysis.
9. Model discrimination.
10. Numerical verification.
11. Uncertainty quantification.
12. Sensitivity analysis.

## 4.3 Complexity levels

| Level | Characteristics                                                     |
| ----- | ------------------------------------------------------------------- |
| L1    | Single-variable, simple analytical relationships                    |
| L2    | Multiple variables and unknown parameters                           |
| L3    | Nonlinear relationships and competing hypotheses                    |
| L4    | Coupled equations, noisy observations and constraints               |
| L5    | Differential systems, hidden variables and complex inverse problems |

Difficulty must be determined by measurable problem characteristics rather than arbitrary labels.

---

# 5. Synthetic Corpus Generation

This is the most important component of RSRC.

The generator must create problems with known ground truth while varying the information available to the model.

## 5.1 Seed equation representation

All seeds must have a machine-readable representation.

Example:

```
seed_id: drag_force_001

domain: fluid_mechanics

problem_class:
  - equation_discovery
  - parameter_estimation

system:
  type: explicit
  expression: "0.5 * rho * Cd * A * v**2"

variables:
  - name: rho
    role: independent
    unit: kg/m^3

  - name: Cd
    role: parameter
    unit: dimensionless

  - name: A
    role: independent
    unit: m^2

  - name: v
    role: independent
    unit: m/s

  - name: Fd
    role: dependent
    unit: N

parameters:
  Cd:
    true_value: 0.47
    lower_bound: 0.01
    upper_bound: 2.0

constraints:
  - "rho > 0"
  - "A > 0"
  - "Cd > 0"

validity:
  assumptions:
    - "Constant drag coefficient"
    - "Fixed reference area"

ground_truth:
  verification: symbolic_and_numerical

generation:
  enabled: true
  version: "1.0"
```

The example illustrates the seed format. The actual registry must include additional metadata for units, parameter dependencies, solution domains and verification tolerances.

## 5.2 Synthetic experiment generation

For each registered seed:

1. Sample a valid mathematical configuration.
2. Sample independent variables.
3. Sample unknown parameters.
4. Evaluate the ground-truth equation.
5. Generate synthetic observations.
6. Apply configured noise and corruption.
7. Store hidden ground truth separately.
8. Create the discovery task.
9. Submit the task to Rosolver.
10. Evaluate the result independently.

A generator must produce different experiments from the same seed.

Example:

```
experiment = generator.create(
    seed_id="drag_force_001",
    difficulty="L2",
    sample_count=500,
    noise_level=0.02,
    missing_rate=0.0,
    outlier_rate=0.01,
    random_seed=42,
)
```

All generation parameters must be recorded.

## 5.3 Required synthetic variations

Each mathematical seed must support multiple experiment configurations.

| Variation                    | Purpose                        |
| ---------------------------- | ------------------------------ |
| Noise-free                   | Test mathematical recovery     |
| Low noise                    | Test robust discovery          |
| Moderate noise               | Test model discrimination      |
| High noise                   | Test uncertainty awareness     |
| Missing observations         | Test incomplete-data handling  |
| Outliers                     | Test robustness                |
| Narrow sampling range        | Test identifiability           |
| Wide sampling range          | Test generalization            |
| Confounding variables        | Test hypothesis discrimination |
| Unknown parameters           | Test calibration               |
| Incorrect assumptions        | Test error detection           |
| Alternative functional forms | Test model selection           |

The generator must not assume that higher noise always implies higher difficulty. Identifiability, model ambiguity and extrapolation should be evaluated separately.

## 5.4 Equation composition

After basic seed generation works, introduce compositional mathematical structures.

Examples:

- Polynomial combinations.
- Exponential relationships.
- Logarithmic relationships.
- Rational functions.
- Trigonometric relationships.
- Piecewise functions.
- Coupled nonlinear systems.
- Nested functions.
- Derivative-dependent expressions.
- Integral-dependent expressions.

Composition must be controlled by a grammar with explicit complexity limits.

Example:

```
Expression
    |
    +-- Addition
    +-- Multiplication
    +-- Power
    +-- Exponential
    +-- Logarithm
    +-- Trigonometric
    +-- Derivative
    +-- Integral
```

Every generated expression must be checked for:

- Mathematical validity.
- Variable consistency.
- Dimensional consistency where applicable.
- Domain restrictions.
- Numerical evaluability.
- Complexity limits.

Do not generate arbitrary expression trees and assume they are scientifically meaningful.

---

# 6. Observation and Ground-Truth Separation

A critical requirement is preventing target leakage.

The model must only receive information available in a real scientific investigation.

## 6.1 Information partitions

Every experiment must have three information partitions.

**Public information**

Available to the model:

- Problem description.
- Observed variables.
- Experimental observations.
- Known assumptions.
- Allowed constraints.
- Permitted tools.

**Evaluation information**

Available to the evaluator:

- Ground-truth equation.
- True parameters.
- Noise configuration.
- Reference predictions.
- Expected mathematical properties.

**Restricted information**

Never available to the model during normal execution:

- Exact target equation when it is being discovered.
- Hidden test observations.
- Evaluation-only parameters.
- Future trajectory outcomes.
- Evaluation answers.

The same restrictions apply to the Scientific LLM and System One policy model.

## 6.2 Data access controls

Implement separate storage namespaces:

```
data/
    public/
        problems/
        observations/

    evaluation/
        ground_truth/
        reference_solutions/
        validation_results/

    restricted/
        test_solutions/
        held_out_seeds/
```

Training and inference pipelines must not be able to access restricted information.

Use separate credentials or process-level access controls where practical.

---

# 7. Canonical Dataset Schema

RSRC must maintain one canonical experiment representation.

The downstream training datasets are derived views of this representation.

Use Pydantic for runtime validation and JSON Schema for portable data contracts.

## 7.1 Canonical experiment record

Required fields:

```
{
  "schema_version": "1.0.0",
  "experiment_id": "rsrc-exp-000001",
  "seed_id": "drag_force_001",

  "metadata": {
    "domain": "fluid_mechanics",
    "problem_class": ["equation_discovery"],
    "difficulty": "L2",
    "generator_version": "1.0.0",
    "random_seed": 42
  },

  "problem": {
    "description": "Identify the relationship between velocity and drag force.",
    "variables": [],
    "observations_ref": "observations/000001",
    "known_assumptions": [],
    "constraints": []
  },

  "ground_truth_ref": "restricted/000001",

  "trajectory": [],

  "evaluation": {
    "mathematical_validity": null,
    "physical_consistency": null,
    "calibration_metrics": {},
    "validation_metrics": {},
    "accepted": null
  },

  "provenance": {
    "source_type": "synthetic",
    "seed_id": "drag_force_001",
    "generator_hash": "sha256:...",
    "created_at": "2026-12-04T00:00:00Z"
  }
}
```

The example is illustrative. All production records must conform to the actual versioned schema.

## 7.2 Variable schema

Each variable must have:

```
{
  "name": "velocity",
  "symbol": "v",
  "role": "independent",
  "unit": "m/s",
  "description": "Fluid-relative particle velocity",
  "domain": {
    "minimum": 0.0,
    "maximum": 100.0,
    "minimum_inclusive": true,
    "maximum_inclusive": true
  },
  "measurement": {
    "uncertainty": 0.02,
    "noise_model": "gaussian"
  }
}
```

Supported roles:

- Independent.
- Dependent.
- Parameter.
- Latent.
- Control.
- State.
- Derived.

Units must be represented using a consistent unit system and validated independently.

## 7.3 Trajectory event schema

Every action and observation must be represented as an event.

```
{
  "event_id": "evt_0003",
  "sequence": 3,
  "event_type": "tool_execution",

  "actor": "system_one",

  "action": {
    "name": "symbolic_discovery",
    "arguments": {
      "max_complexity": 8
    }
  },

  "observation": {
    "status": "success",
    "result_ref": "results/0003"
  },

  "execution": {
    "duration_ms": 120,
    "resource_usage": {},
    "tool_version": "1.0.0"
  }
}
```

Supported event types:

- Problem presentation.
- Hypothesis generation.
- Action selection.
- Tool execution.
- Tool observation.
- Hypothesis revision.
- Rejection.
- Acceptance.
- Termination.

Do not store hidden chain-of-thought as a training requirement.

Store concise, auditable decision rationales, mathematical derivations, explicit assumptions, tool arguments and observed evidence.

## 7.4 Candidate equation schema

```
{
  "candidate_id": "candidate_001",

  "expression": "a * x**2 + b",

  "representation": {
    "format": "sympy",
    "canonical_expression": "a*x**2 + b"
  },

  "parameters": {
    "a": {
      "estimated": 2.0,
      "uncertainty": 0.03
    },
    "b": {
      "estimated": 1.0,
      "uncertainty": 0.02
    }
  },

  "properties": {
    "dimensional_consistency": true,
    "domain_validity": true,
    "complexity": 5
  },

  "evaluation": {
    "calibration_error": 0.01,
    "validation_error": 0.03,
    "extrapolation_error": 0.08
  },

  "status": "candidate"
}
```

Use a structured symbolic representation rather than relying exclusively on expression strings.

All equations must be parsed and validated before execution.

## 7.5 Evaluation schema

The evaluator must produce separate metrics.

```
{
  "evaluation_version": "1.0.0",

  "equation_recovery": {
    "structural_match": false,
    "normalized_match": false
  },

  "calibration": {
    "rmse": 0.01,
    "mae": 0.008,
    "r_squared": 0.99
  },

  "physical_validation": {
    "dimensional_consistency": true,
    "constraint_violations": 0
  },

  "generalization": {
    "held_out_rmse": 0.03,
    "extrapolation_rmse": 0.08
  },

  "uncertainty": {
    "parameter_intervals_available": true,
    "coverage": 0.95
  },

  "decision": {
    "accepted": false,
    "reason": "Structural recovery not established"
  }
}
```

Never equate a high R-squared value with equation recovery.

An equation can fit observations extremely well and still represent the wrong mathematical structure.

---

# 8. Training Dataset Construction

The canonical records must generate two independent training products.

## 8.1 RSRC-SFT: Scientific LLM Dataset

Purpose:

Train a specialized LLM to understand scientific problems and interact correctly with Rosolver.

Supported training examples:

**A. Problem interpretation**

Input:

A scientific description and observed variables.

Target:

- Identify the mathematical problem.
- Identify relevant variables.
- Identify missing information.
- Identify assumptions.

**B. Mathematical formulation**

Input:

Variables, observations and known constraints.

Target:

- Formulate candidate mathematical structures.
- Identify relevant dimensionless groups.
- Suggest appropriate mathematical approaches.

**C. Tool selection**

Input:

A scientific problem and available tool capabilities.

Target:

A valid structured tool call.

**D. Result interpretation**

Input:

Rosolver execution results.

Target:

A scientifically justified interpretation.

**E. Failure diagnosis**

Input:

A failed experiment.

Target:

Identify likely causes and propose an appropriate next action.

**F. Scientific reporting**

Input:

A completed computational experiment.

Target:

A structured report containing methods, equations, parameters, uncertainty and validation results.

### SFT record format

Use an instruction-oriented JSONL representation.

```
{
  "sample_id": "sft_000001",
  "task_type": "tool_selection",

  "messages": [
    {
      "role": "system",
      "content": "You are a scientific reasoning assistant operating Rosolver."
    },
    {
      "role": "user",
      "content": "Determine the next appropriate computational step."
    },
    {
      "role": "assistant",
      "content": "{\"action\":\"dimensional_analysis\",\"arguments\":{}}"
    }
  ],

  "labels": {
    "correct_action": "dimensional_analysis",
    "validated": true
  },

  "provenance": {
    "experiment_id": "rsrc-exp-000001"
  }
}
```

Training examples must use the actual tool schemas exposed by the Rosolver adapter.

Never train the model to invent tools or arguments.

## 8.2 RSRC-POLICY: System One Discovery Policy

Purpose:

Train a specialized decision model to select the next computational action based on the current scientific state.

Unlike the LLM dataset, this dataset must emphasize:

- State representation.
- Available actions.
- Action selection.
- Observed outcomes.
- Decision quality.
- Long-term experiment success.

### State representation

The policy state must include:

```
{
  "state_id": "state_0001",

  "problem": {
    "domain": "fluid_mechanics",
    "problem_class": "equation_discovery",
    "difficulty": "L2"
  },

  "observations": {
    "sample_count": 500,
    "noise_level": 0.02,
    "missing_rate": 0.0
  },

  "discovery_state": {
    "hypotheses_tested": 2,
    "best_validation_error": 0.15,
    "remaining_budget": 10
  },

  "available_actions": [
    "dimensional_analysis",
    "symbolic_discovery",
    "parameter_calibration",
    "residual_analysis",
    "independent_validation",
    "stop"
  ]
}
```

The state must be derived exclusively from information available at that point in the experiment.

### Action schema

```
{
  "action_id": "action_0001",
  "action_type": "residual_analysis",
  "arguments": {},
  "expected_objective": "Identify systematic model error"
}
```

### Policy transition

```
{
  "transition_id": "transition_0001",

  "state_id": "state_0001",

  "action": {
    "type": "residual_analysis",
    "arguments": {}
  },

  "next_state_id": "state_0002",

  "outcome": {
    "execution_success": true,
    "validation_improvement": false,
    "budget_consumed": 1
  },

  "reward": 0.2,

  "terminal": false
}
```

The reward value above is illustrative. Production reward values must be computed using a versioned reward function.

## 8.3 Policy learning objectives

System One must learn to:

1. Select useful actions.
2. Avoid unnecessary computations.
3. Recognize uninformative experiments.
4. Investigate identifiability problems.
5. Improve mathematical model quality.
6. Stop when evidence is sufficient.
7. Avoid premature acceptance.
8. Recover from failed tool executions.

Use supervised action learning first.

Only introduce reinforcement learning after sufficient reliable trajectories have been collected.

Do not treat arbitrary expert action labels as optimal. Record whether actions were validated as useful, neutral or harmful based on subsequent outcomes.

## 8.4 RSRC-EVAL: Independent evaluation dataset

RSRC-EVAL must contain problems that are never used for training or model selection.

It should include:

- Unseen mathematical equation families.
- Unseen parameter ranges.
- Unseen functional compositions.
- Different noise configurations.
- Adversarially misleading datasets.
- Non-identifiable problems.
- Inconsistent observations.
- Problems with multiple mathematically equivalent solutions.

This dataset is essential for measuring whether the models learn scientific reasoning rather than memorizing generated examples.

---

# 9. Quality Control and Scientific Validation

RSRC must enforce deterministic quality gates.

A generated problem is not automatically a valid training example.

## 9.1 Generator validation

Every generated experiment must pass:

1. Schema validation.
2. Variable validation.
3. Mathematical expression validation.
4. Unit consistency where applicable.
5. Domain validation.
6. Numerical stability checks.
7. Ground-truth reproducibility.
8. Observation reproducibility.

Invalid experiments must be rejected or quarantined.

## 9.2 Ground-truth validation

For analytical equations:

- Parse using SymPy.
- Simplify and canonicalize.
- Verify analytical equivalence where tractable.
- Compare numerical evaluations over independently sampled points.

For differential systems:

- Verify initial and boundary conditions.
- Check numerical solver convergence.
- Compare against analytical solutions where available.
- Otherwise use independently configured numerical reference solvers and convergence studies.

The reference solution must not be produced using the same candidate-discovery procedure being evaluated.

## 9.3 Rosolver execution validation

Every recorded tool call must have:

- Valid action identifier.
- Valid arguments.
- Recorded execution status.
- Captured output.
- Execution version.
- Reproducible input references.

A failed execution must not be silently converted into a successful training example.

Failure examples are useful, but they must be explicitly labelled.

## 9.4 Scientific acceptance criteria

A candidate equation must be evaluated using independent criteria.

| Criterion               | Requirement                                   |
| ----------------------- | --------------------------------------------- |
| Mathematical validity   | Expression is valid and executable            |
| Dimensional consistency | Passes where dimensional analysis applies     |
| Parameter validity      | Parameters satisfy known constraints          |
| Calibration             | Satisfies predefined training-data thresholds |
| Generalization          | Satisfies independent validation thresholds   |
| Complexity              | Does not exceed configured limits             |
| Uncertainty             | Uncertainty is reported where estimable       |
| Reproducibility         | Results can be independently reproduced       |

Equation acceptance must be task-specific.

Some problems may have multiple equivalent solutions. Others may be statistically indistinguishable given the available observations.

In those cases, the correct outcome may be an uncertainty-aware or inconclusive result rather than forced equation recovery.

## 9.5 Duplicate detection

Prevent training leakage through duplicate and near-duplicate problems.

Use:

- Canonical SymPy expressions.
- Symbol-renaming normalization.
- Mathematical expression fingerprints.
- Parameter-normalized fingerprints.
- Observation-distribution fingerprints.
- Generator lineage identifiers.

Equivalent expressions must be detected even when variable names or algebraic arrangements differ.

For example:

```
a*x + b
b + a*x
```

should not automatically be considered different equation families.

## 9.6 Dataset splitting

Split by mathematical family and generator lineage, not merely by random experiment ID.

Recommended initial allocation:

| Split      | Percentage |
| ---------- | ---------- |
| Training   | 80%        |
| Validation | 10%        |
| Test       | 10%        |

Additional evaluation suites must test unseen mathematical families and compositions.

A problem generated from a held-out seed must not leak into training through a different parameter sample or noise configuration.

## 9.7 Dataset quality metrics

Track:

- Valid experiment percentage.
- Ground-truth verification percentage.
- Reproducibility percentage.
- Duplicate percentage.
- Invalid tool-call percentage.
- Distribution across mathematical domains.
- Difficulty distribution.
- Failure-recovery coverage.
- Class balance.
- Train/test leakage incidents.

All dataset releases must include a quality report.

---

# 10. Training Architecture

RSRC must support two independently trainable models.

## 10.1 Scientific LLM

Initial approach:

Fine-tune an existing compact instruction-following model.

Recommended training sequence:

**Stage 1 — Scientific understanding**

Train on:

- Scientific problem interpretation.
- Variable identification.
- Mathematical terminology.
- Equation representation.
- Assumption identification.

**Stage 2 — Mathematical reasoning**

Train on:

- Equation formulation.
- Dimensional reasoning.
- Symbolic relationships.
- Parameter identification.
- Model comparison.

**Stage 3 — Rosolver tool usage**

Train on:

- Tool schemas.
- Valid tool calls.
- Result interpretation.
- Error handling.
- Scientific workflow execution.

**Stage 4 — Scientific reporting**

Train on:

- Mathematical derivations.
- Numerical evidence.
- Uncertainty reporting.
- Verification results.
- Reproducible scientific reports.

Recommended training infrastructure:

- Hugging Face Transformers.
- TRL.
- PEFT/LoRA.
- PyTorch.
- MLflow.

The initial model should be selected based on actual hardware constraints, inference latency, context requirements and tool-use performance.

Do not assume that a larger parameter count automatically produces better Rosolver performance.

## 10.2 System One Discovery Policy

The policy model should operate on structured scientific states rather than unrestricted natural-language conversations.

Its input should contain:

- Current problem state.
- Available actions.
- Previous action outcomes.
- Remaining computational budget.
- Current hypothesis quality.
- Current validation status.

Its output should contain:

- Selected action.
- Action arguments.
- Expected objective.
- Stop/continue decision.

Training sequence:

**Stage 1 — Supervised policy learning**

Learn validated action choices from successful and unsuccessful trajectories.

**Stage 2 — Outcome-aware training**

Learn the relationship between actions and their subsequent outcomes.

**Stage 3 — Preference optimization**

Prefer trajectories that achieve valid discoveries with fewer unnecessary computations.

**Stage 4 — Reinforcement learning**

Optional. Introduce only after reliable reward computation and sufficient trajectory coverage.

### Reward function

Use a configurable, versioned reward function.

A proposed structure:

[\
R =\
w_1R\_{\text{discovery}}+\
w_2R\_{\text{validation}}+\
w_3R\_{\text{physical}}+\
w_4R\_{\text{efficiency}}-\
w_5C\_{\text{failure}}-\
w_6C\_{\text{invalid}}\
]

Where:

- (R\_{\text{discovery}}): verified mathematical discovery.
- (R\_{\text{validation}}): independent predictive performance.
- (R\_{\text{physical}}): consistency with known constraints.
- (R\_{\text{efficiency}}): computational efficiency.
- (C\_{\text{failure}}): unnecessary or repeated failed actions.
- (C\_{\text{invalid}}): invalid mathematical or tool operations.

Weights must be configurable and evaluated for unintended incentives.

A high-performing policy must not learn to terminate early merely to minimize computational cost.

## 10.3 Model independence

Neither model may access ground-truth information during ordinary inference.

The Scientific LLM and System One policy must communicate through explicit structured interfaces.

The LLM may propose hypotheses and explain scientific concepts.

The policy model may select the next computational action.

Rosolver must independently execute and verify the resulting mathematical work.

---

# 11. Data Storage and Versioning

Use a local-first architecture.

Initial directory structure:

```
rsrc/
│
├── pyproject.toml
├── README.md
├── LICENSE
│
├── configs/
│   ├── generation.yaml
│   ├── evaluation.yaml
│   ├── training.yaml
│   └── domains.yaml
│
├── schemas/
│   ├── experiment.schema.json
│   ├── seed.schema.json
│   ├── trajectory.schema.json
│   ├── candidate.schema.json
│   ├── evaluation.schema.json
│   ├── sft.schema.json
│   └── policy.schema.json
│
├── src/
│   └── rsrc/
│       ├── registry/
│       ├── seeds/
│       ├── generators/
│       ├── observations/
│       ├── ground_truth/
│       ├── adapters/
│       ├── execution/
│       ├── evaluation/
│       ├── trajectories/
│       ├── quality/
│       ├── datasets/
│       ├── training/
│       ├── benchmarks/
│       └── cli/
│
├── data/
│   ├── seeds/
│   ├── raw/
│   ├── public/
│   ├── evaluation/
│   ├── restricted/
│   ├── trajectories/
│   ├── curated/
│   └── releases/
│
├── experiments/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── mathematical/
│   ├── reproducibility/
│   ├── leakage/
│   └── benchmarks/
│
└── docs/
    ├── architecture.md
    ├── data_contract.md
    ├── generation.md
    ├── evaluation.md
    └── training.md
```

This is the proposed RSRC repository structure. The implementation must remain separate from the existing Rosolver source tree, with integration through a documented adapter.

## 11.1 Storage formats

Use:

- YAML for human-authored seeds and configuration.
- JSON for individual canonical records.
- JSONL for streaming experiment and training records.
- Parquet for large observation tables and analytical datasets.
- SQLite initially for experiment metadata and indexing.

Do not introduce a distributed database or vector database in v1.0.

A vector database is unnecessary for the initial synthetic-only pipeline.

## 11.2 Versioning

Every dataset release must have:

- Semantic dataset version.
- Schema version.
- Generator version.
- Seed registry version.
- Rosolver version.
- Evaluation version.
- Training transformation version.
- Reproducibility manifest.

Example:

```
dataset:
  name: rsrc
  version: "0.1.0"

schema_version: "1.0.0"
generator_version: "1.0.0"

rosolver:
  adapter_version: "1.0.0"

splits:
  train: "train.parquet"
  validation: "validation.parquet"
  test: "test.parquet"

provenance:
  source_type: synthetic
  seed_registry_hash: "sha256:..."
  generation_config_hash: "sha256:..."
```

Published releases must be immutable.

Changes require a new version.

---

# 12. CLI Requirements

RSRC must provide a command-line interface for all essential data-engineering operations.

Proposed commands:

```
# Inspect registered mathematical seeds
rsrc seeds list

# Inspect one seed
rsrc seeds show drag_force_001

# Validate a seed
rsrc seeds validate drag_force_001

# Generate synthetic experiments
rsrc generate \
    --seed drag_force_001 \
    --count 1000 \
    --difficulty L2 \
    --noise 0.02

# Run experiments through Rosolver
rsrc run \
    --input data/raw/experiments.jsonl \
    --backend ros solver

# Evaluate generated results
rsrc evaluate \
    --input data/trajectories/

# Curate valid records
rsrc curate \
    --input data/trajectories/ \
    --output data/curated/

# Build Scientific LLM dataset
rsrc dataset build \
    --target sft

# Build System One policy dataset
rsrc dataset build \
    --target policy

# Build independent evaluation benchmark
rsrc dataset build \
    --target eval

# Run dataset quality checks
rsrc quality \
    --dataset data/curated/

# Export training datasets
rsrc export \
    --version 0.1.0

# Display dataset statistics
rsrc stats
```

The `--backend ros solver` example above is illustrative; the actual CLI must use a single valid backend identifier, such as `rosolver`.

All commands must:

- Return machine-readable JSON when requested.
- Support human-readable tabular output.
- Return nonzero exit codes on failures.
- Record execution metadata.
- Support deterministic reruns.
- Avoid overwriting immutable releases.

---

# 13. Implementation Plan

Implementation must proceed incrementally.

Do not begin with model training.

## Phase 1 — Foundation and Data Contracts

**Objective:** Establish the canonical mathematical and experimental representation.

Tasks:

1. Create the RSRC repository.
2. Define Pydantic models.
3. Define JSON Schemas.
4. Implement seed registry.
5. Implement mathematical expression parsing.
6. Implement canonical equation representation.
7. Implement unit validation.
8. Implement experiment metadata and provenance.
9. Implement deterministic random-seed handling.
10. Add schema tests.

Deliverables:

- Working repository.
- Versioned schemas.
- Seed registry.
- Validated experiment representation.

Acceptance criteria:

- All required schemas validate.
- Invalid mathematical expressions are rejected.
- Units are validated where applicable.
- Repeated generation with identical configuration produces identical outputs.
- Every experiment has a unique identifier and complete provenance.

## Phase 2 — Synthetic Problem Factory

**Objective:** Generate scientifically meaningful problems with known ground truth.

Tasks:

1. Implement mathematical seed interfaces.
2. Implement algebraic expression generators.
3. Implement polynomial and nonlinear problem families.
4. Implement variable and parameter sampling.
5. Implement observation generation.
6. Implement noise and missing-data models.
7. Implement outlier generation.
8. Implement mathematical complexity controls.
9. Implement ground-truth evaluation.
10. Implement generated-problem validation.

Initial seed targets:

- Linear relationships.
- Polynomial relationships.
- Exponential relationships.
- Logarithmic relationships.
- Rational functions.
- Trigonometric relationships.
- Nonlinear coupled systems.
- Simple ODEs.

Acceptance criteria:

- At least 100 validated mathematical seed families.
- At least 2,000 generated experiments.
- All experiments contain reproducible observations.
- All experiments have known, separately stored ground truth.
- Invalid expressions are automatically rejected.
- Multiple difficulty levels are represented.

These are initial engineering targets, not a claim that the system can already generate 100 scientifically validated domains.

## Phase 3 — Rosolver Integration

**Objective:** Execute generated problems through the actual Rosolver mathematical engine.

Tasks:

1. Inspect existing Rosolver APIs and CLI capabilities.
2. Implement the Rosolver adapter.
3. Implement capability discovery.
4. Implement experiment submission.
5. Capture execution results.
6. Capture calibration outputs.
7. Capture symbolic discovery results.
8. Capture residual diagnostics.
9. Capture verification results.
10. Implement execution failure handling.

Acceptance criteria:

- RSRC can submit a supported synthetic problem to Rosolver.
- Results are captured using structured records.
- Every tool call has execution metadata.
- Unsupported operations fail explicitly.
- Rosolver execution can be reproduced.
- The adapter does not duplicate Rosolver's mathematical functionality.

Do not fabricate missing Rosolver capabilities to satisfy the adapter interface.

## Phase 4 — Experiment Evaluation and Trajectory Generation

**Objective:** Generate verified scientific reasoning and decision trajectories.

Tasks:

1. Implement candidate equation evaluation.
2. Implement mathematical equivalence checks.
3. Implement parameter recovery metrics.
4. Implement calibration metrics.
5. Implement independent validation.
6. Implement physical constraint checks.
7. Implement failure classification.
8. Implement trajectory recording.
9. Implement decision-state extraction.
10. Implement reward calculation.

Acceptance criteria:

- Every completed trajectory has a reproducible experiment reference.
- Accepted and rejected candidates have explicit reasons.
- Model fit and equation recovery are evaluated separately.
- Invalid executions cannot be labelled successful.
- Policy states contain no future or hidden information.
- Rewards can be independently recomputed.

## Phase 5 — Dataset Curation

**Objective:** Produce the first reliable RSRC dataset release.

Tasks:

1. Implement SFT transformation.
2. Implement policy transformation.
3. Implement evaluation transformation.
4. Implement deduplication.
5. Implement mathematical family splitting.
6. Implement leakage detection.
7. Implement dataset statistics.
8. Implement quality reports.
9. Implement dataset manifests.
10. Implement immutable exports.

Acceptance criteria:

- RSRC-SFT is generated successfully.
- RSRC-POLICY is generated successfully.
- RSRC-EVAL is isolated.
- No known ground-truth leakage exists.
- Duplicate equation families are identified.
- Dataset statistics are reproducible.
- All examples link to their original experiment records.

## Phase 6 — Model Training and Baselines

**Objective:** Train and evaluate the first specialized models.

Tasks:

1. Select a compact instruction-following LLM.
2. Establish a zero-shot baseline.
3. Establish a few-shot baseline.
4. Fine-tune the Scientific LLM.
5. Evaluate scientific reasoning.
6. Train the System One policy using supervised trajectories.
7. Evaluate action-selection performance.
8. Compare against baseline policies.
9. Test unseen mathematical families.
10. Publish model and evaluation reports.

Acceptance criteria:

- Both models can consume their intended data formats.
- Tool calls conform to actual Rosolver schemas.
- Model performance is evaluated on held-out mathematical families.
- The models are compared against non-trained baselines.
- All reported results are reproducible.

---

# 14. Initial Dataset Release Targets

The first public or internal release should be RSRC v0.1.

Recommended targets:

| Metric                      | Target |
| --------------------------- | ------ |
| Registered seed families    | 100+   |
| Generated experiments       | 2,000+ |
| Mathematical domains        | 8+     |
| Problem classes             | 8+     |
| Difficulty levels           | 5      |
| Complete trajectories       | 500+   |
| Validated tool-use examples | 1,000+ |
| SFT examples                | 3,000+ |
| Policy transitions          | 2,000+ |
| Evaluation families         | 20+    |

Counts are independent dataset targets, not necessarily additive. One experiment can produce several supervised examples and multiple policy transitions.

The first release must prioritize correctness and coverage over raw dataset size.

A dataset of 2,000 rigorously validated experiments is more valuable than 100,000 poorly controlled synthetic examples.

---

# 15. Benchmarking and Performance Measurement

RSRC must provide an independent benchmark suite.

## 15.1 Scientific LLM metrics

| Metric                            | Description                                     |
| --------------------------------- | ----------------------------------------------- |
| Variable identification accuracy  | Correct identification of relevant variables    |
| Mathematical formulation accuracy | Validity of proposed mathematical structures    |
| Dimensional reasoning accuracy    | Correct dimensional relationships               |
| Tool-call validity                | Compliance with Rosolver tool schemas           |
| Result interpretation accuracy    | Correct interpretation of computational outputs |
| Failure diagnosis accuracy        | Ability to identify known failure conditions    |
| Scientific reporting accuracy     | Agreement with independently evaluated results  |

## 15.2 System One policy metrics

| Metric                        | Description                                       |
| ----------------------------- | ------------------------------------------------- |
| Action-selection accuracy     | Agreement with validated expert or outcome labels |
| Discovery success rate        | Fraction of problems reaching valid discovery     |
| Average actions per discovery | Computational efficiency                          |
| Invalid action rate           | Invalid tool selections or arguments              |
| Recovery rate                 | Successful recovery after failures                |
| Premature termination rate    | Stopping before sufficient evidence               |
| False acceptance rate         | Accepting invalid discoveries                     |
| Computational cost            | Runtime and resource consumption                  |

## 15.3 Generalization tests

Models must be tested on:

- Previously unseen mathematical families.
- Different parameter ranges.
- New noise distributions.
- Different sampling distributions.
- Unseen equation compositions.
- Non-identifiable systems.
- Multiple mathematically equivalent equations.
- Contradictory or insufficient observations.

The main research objective is generalization, not benchmark memorization.

---

# 16. Reliability, Security and Resource Controls

RSRC will execute generated mathematical expressions and interact with computational tools.

All execution must be isolated.

Required controls:

1. Parse expressions into approved symbolic representations.
2. Never execute arbitrary generated Python code.
3. Restrict symbolic expression complexity.
4. Restrict numerical execution time.
5. Limit memory and CPU consumption.
6. Apply numerical overflow and invalid-domain checks.
7. Restrict file-system access for model-generated operations.
8. Validate all tool arguments.
9. Maintain execution logs.
10. Keep evaluation and ground-truth data inaccessible to training-time model processes.

The initial implementation should support CPU execution.

GPU acceleration is optional and should be introduced only when profiling demonstrates a benefit.

---

# 17. Future Extensibility

The architecture must allow future expansion without redesigning the canonical schema.

## 17.1 External scientific corpora

Future versions may integrate:

- arXiv.
- Semantic Scholar.
- NASA technical reports.
- Public experimental datasets.
- Scientific benchmark repositories.
- Licensed industrial experimental data.

All external data must include source attribution, licensing, extraction metadata and permitted-use information.

External literature should initially enrich scientific context, not replace executable synthetic ground truth.

## 17.2 GRG integration

GRG should be integrated as an optional structural analysis capability.

Potential applications:

- Structural descriptors.
- Geometric relationships.
- Model complexity analysis.
- Candidate comparison.
- Structural consistency assessment.

GRG must not be assigned predictive capabilities without independent evidence.

The RSRC architecture should allow it to participate as another computational tool, with its own inputs, outputs, validation and evaluation metrics.

## 17.3 Scientific domain specialization

Future domain-specific datasets can be derived from the same infrastructure:

```
RSRC
  |
  +-- RSRC-Physics
  |
  +-- RSRC-Engineering
  |
  +-- RSRC-Thermodynamics
  |
  +-- RSRC-FluidMechanics
  |
  +-- RSRC-Finance
  |
  +-- RSRC-ChemicalEngineering
  |
  +-- RSRC-ControlSystems
```

These should be derived datasets with shared schemas, not independent data-engineering implementations.

---

# 18. Definition of Done

RSRC v0.1 is considered complete when all of the following conditions are satisfied.

### Infrastructure

- Independent RSRC repository exists.
- Canonical schemas are implemented.
- Mathematical seed registry works.
- Synthetic generator works.
- Ground-truth engine works.
- Observation generator works.
- Rosolver adapter works for supported operations.
- Experiment recorder works.

### Scientific correctness

- Mathematical expressions are validated.
- Ground truth is independently verified.
- Dimensional checks are implemented where applicable.
- Numerical reference solutions are reproducible.
- Calibration and validation are separate.
- Equation equivalence is handled.
- Invalid and non-identifiable problems are represented.

### Dataset quality

- SFT dataset is generated.
- Policy dataset is generated.
- Evaluation dataset is isolated.
- Dataset splits prevent family leakage.
- Duplicate detection works.
- Provenance is complete.
- Dataset quality reports are generated.

### Training

- Scientific LLM baseline exists.
- Scientific LLM fine-tuning pipeline works.
- System One policy baseline exists.
- System One supervised training pipeline works.
- Both models have independent evaluation results.
- Model performance is compared against baseline approaches.

### Reproducibility

- Dataset versions are immutable.
- Generation seeds are recorded.
- Tool versions are recorded.
- Experiment configurations are recorded.
- Dataset exports can be reproduced.
- Benchmark results can be reproduced.

---

# 19. Final Architectural Decisions

The following decisions are normative for RSRC v1.0.

| Decision                  | Selected approach                               |
| ------------------------- | ----------------------------------------------- |
| Dataset architecture      | Independent RSRC subsystem                      |
| Primary generation method | Synthetic                                       |
| Scientific scope          | General                                         |
| Ground truth              | Independently maintained mathematical reference |
| Mathematical execution    | Existing Rosolver capabilities                  |
| Canonical data format     | Versioned JSON records                          |
| Large observation storage | Parquet                                         |
| Scientific LLM training   | Supervised fine-tuning                          |
| System One training       | Supervised policy learning initially            |
| Reinforcement learning    | Deferred                                        |
| Evaluation                | Independent mathematical families               |
| Storage                   | Local-first                                     |
| Data validation           | Pydantic + JSON Schema                          |
| Experiment tracking       | MLflow                                          |
| Model training            | PyTorch + Transformers + TRL                    |
| External corpus ingestion | Deferred                                        |
| GRG integration           | Optional future capability                      |

# 20. First Implementation Assignment

The development agent must begin with Phase 1.

Do not implement the entire roadmap in one unverified pass.

The first task is to deliver a functioning RSRC foundation with:

1. Repository structure.
2. Canonical Pydantic models.
3. JSON Schemas.
4. Mathematical seed registry.
5. SymPy expression validation.
6. Variable and unit representations.
7. Deterministic random-seed management.
8. Experiment metadata and provenance.
9. Initial CLI.
10. Automated tests.

Create at least five working mathematical seed examples:

- Linear relationship.
- Polynomial relationship.
- Exponential relationship.
- Nonlinear rational relationship.
- Simple ordinary differential equation.

Each seed must include a valid analytical or independently verified numerical ground truth.

Generate at least 20 reproducible test experiments across these seeds.

**Do not begin model fine-tuning in this assignment.**

The initial deliverable must demonstrate that RSRC can generate scientifically valid mathematical problems, preserve their ground truth, create reproducible observations and validate its canonical records.

Once Phase 1 passes its acceptance criteria, proceed to Phase 2.

## Final engineering principle

RSRC must learn from computational evidence, not from plausible-looking scientific text.

The value of this corpus is not the number of equations it contains. Its value is the quality of the relationship between:

**Scientific problem → Mathematical hypothesis → Computational action → Numerical evidence → Independent validation → Scientific conclusion.**

This relationship is the foundation of Rosolver Intelligence.

## **Implementation recommendation**

I would keep the first implementation deliberately narrow:

- **RSRC repository:** Independent Python package.
- **Rosolver:** Existing mathematical engine, accessed through an adapter.
- **SymPy:** Mathematical ground-truth and expression validation.
- **SQLite + Parquet:** Initial experiment metadata and observation storage.
- **JSONL:** Training exports.
- **No external corpus ingestion yet.**
- **No model fine-tuning until the first generated experiments pass validation.**

One particularly important decision is to keep the ground-truth evaluator separate from the Rosolver discovery process. Otherwise, the training pipeline risks teaching models to reproduce the assumptions of the generator rather than genuinely discover mathematical relationships.

The first meaningful milestone is a working generator that produces 20 reproducible, independently verified experiments—not a large dataset or a trained model.
