# Solver Selection in Rosolver 0.6.0

Study of the solver-selection surface that Rosolver exposes, and the dispatch
rule this repository should use. Written against the editable install of
`rosolver` 0.6.0 (Python API `rosolver.problem_structure`, MCP tools,
`rosolver classify` CLI).

Reproduce every number and solver list in this document with:

```bash
.venv/bin/python scripts/solver_selection_probe.py
```

The probe exits non-zero if a canonical case stops classifying or
recommending as recorded here, so this document cannot drift away from the
library.

---

## 1. Two independent selection paths

Rosolver does **not** have one solver dispatcher. It has two, for two
different kinds of problem, and they do not share a decision:

| Path | Entry point | Input | Output | Executes? |
| --- | --- | --- | --- | --- |
| **Structural** (PSA) | `rosolver_classify_problem`, `rosolver_classify_expression`, `rosolver classify` | canonical `ProblemInput` (variables, parameters, constants, equations, objective, constraints) | problem class, structure, convexity, differentiability, **ordered solver recommendations** | no — recommendation only |
| **Numerical** (ODE) | `rosolver_verify` with `method: "stiffness"`, `analyze_stiffness` | ODE right-hand side + state | Jacobian spectrum, stiffness ratio, `dt_max` per explicit scheme, **recommended integrator** | yes — `rosolver_simulate` / `rosolver_verify` dispatch the named method |

This split matters. "Which solver?" has one answer for an optimisation
problem and a different answer for a time-integration problem. A dispatch
layer that answers both with the same lookup is wrong at the boundary.

### 1.1 What "dispatch" actually means here

Rosolver **recommends** mathematical solver families; it does not bundle
HiGHS, CBC, SCIP, OSQP, Clarabel, SCS or Ipopt. The only numerical
optimisation backends actually imported in the package are
`scipy.optimize.least_squares` (calibration), `scipy.optimize.brentq`
(root finding / phase change), and `scipy.integrate.solve_ivp` (ODE
integration).

So the honest reading of the recommendation list is:

- it is a **compatibility verdict**, ranked by whether the solver's
  mathematical requirements are satisfied;
- it is **not** a claim that the solver is installed, licensed, or will be
  invoked;
- availability and licensing are deliberately kept separate
  (`docs/architecture/PROBLEM_CLASSIFIER_SPEC.md` §9).

A production dispatcher has to join this list with a local availability
probe. That join now exists in this repository, because **RSRC owns the
environment**: Rosolver recommends, RSRC installs. See §5.

---

## 2. The classification ontology

PSA classifies every problem independently across seven orthogonal
dimensions. None of them alone selects a solver; the recommendation is a
function of all of them.

| Dimension | Values |
| --- | --- |
| Mathematical structure | `linear`, `quadratic`, `polynomial` (+ `polynomial_degree`), `non_polynomial`, `unknown` |
| Variable types | `continuous`, `integer`, `binary`, `mixed_integer`, `unknown` |
| Objective structure | `none`, `linear`, `quadratic`, `nonlinear`, `unknown` |
| Constraint structure | `none`, `linear`, `quadratic`, `nonlinear`, `mixed`, `unknown` |
| Convexity | `convex`, `concave`, `non_convex`, `unknown`, `not_applicable` — with `objective_convexity` and `feasible_set_convexity` reported separately |
| Differentiability | `smooth`, `non_smooth`, `discontinuous`, `unknown` |
| Problem class | `equation_system`, `LP`, `MILP`, `QP`, `MIQP`, `QCQP`, `NLP`, `MINLP`, `feasibility_problem`, `unknown` |

Two design decisions are load-bearing for dispatch:

1. **Convexity is symbolic, not sampled.** It is assessed from the Hessian
   under declared assumptions; when the domain or a parameter value is
   missing, the result is `unknown`, never a guess. `unknown` materially
   changes the recommendation (an unverified convex QP gets OSQP/HiGHS as
   *conditional*, not compatible).
2. **Classification cannot be overridden.** `ProblemInput` rejects
   `classification`, `problem_class`, `convexity`, `objective_type` and the
   other override keys at the schema boundary. A caller cannot smuggle in
   the answer it wants.

An `equation_system` is classified as `equation_system`, never `NLP`, when
there is no optimisation objective — even if the equations are linear. That
is why the Arrhenius fit in the Section 1 work is an equation system, not an
optimisation problem.

---

## 3. The dispatch rule (structural path)

Produced by `scripts/solver_selection_probe.py` against the installed
library. "Compatible" means the solver's requirements are met for this
class; "conditional" means it can be used but with a stated caveat.

| Case | Class | Structure | Convexity | Compatible | Conditional |
| --- | --- | --- | --- | --- | --- |
| `linear_program` | `LP` | `linear` | `convex` | HiGHS | — |
| `mixed_integer_linear` | `MILP` | `linear` | `convex` | CBC, HiGHS, SCIP | — |
| `convex_qp` | `QP` | `quadratic` | `convex` | Clarabel, HiGHS, OSQP | — |
| `concave_qp` | `QP` | `quadratic` | `concave` | — | Ipopt, SCIP |
| `convex_qcqp` | `QCQP` | `quadratic` | `convex` | Clarabel, SCIP, SCS | — |
| `convex_nonlinear` | `NLP` | `non_polynomial` | `convex` | Ipopt, SciPy | — |
| `smooth_nonlinear` | `NLP` | `non_polynomial` | `non_convex` | — | Ipopt, SciPy |
| `nonsmooth_nonlinear` | `NLP` | `non_polynomial` | `unknown` | — | SciPy |
| `equation_system` | `equation_system` | `linear` | `not_applicable` | SciPy | — |

### 3.1 The full rule

`rosolver/problem_structure/compatibility.py` implements this decision
tree. It is reproduced here because it is the contract a dispatcher must
honour, not a suggestion.

| Problem class | Condition | Recommendation |
| --- | --- | --- |
| `LP` | continuous, objective and constraints linear/none | **HiGHS** compatible |
| `MILP` | objective and constraints linear/none | **HiGHS, CBC, SCIP** compatible |
| `QP` | continuous, objective convex, feasible set convex or N/A | **HiGHS, OSQP, Clarabel** compatible |
| `QP` | objective concave/non-convex | **SCIP** conditional (global), **Ipopt** conditional (local), **OSQP incompatible** |
| `QP` | objective convexity unverified | **OSQP, HiGHS** conditional |
| `MIQP` | convex objective | **SCIP** compatible |
| `MIQP` | non-convex or unverified | **SCIP** conditional |
| `QCQP` | continuous, convex | **Clarabel, SCS** compatible, **SCIP** compatible |
| `QCQP` | otherwise | **SCIP** conditional; **Ipopt** conditional if smooth and continuous |
| `NLP` | integer variables present | **SCIP** conditional, "requires MINLP formulation" |
| `NLP` | smooth, convex | **Ipopt, SciPy** compatible |
| `NLP` | smooth, non-convex or unknown | **Ipopt, SciPy** conditional |
| `NLP` | non-smooth / discontinuous | **SciPy** conditional (derivative-free) |
| `MINLP` | smooth, convex | **SCIP** compatible |
| `MINLP` | smooth, non-convex/unknown, or non-smooth | **SCIP** conditional |
| `feasibility_problem` | linear, integer | **HiGHS, CBC, SCIP** compatible |
| `feasibility_problem` | linear, continuous | **HiGHS** compatible |
| `feasibility_problem` | nonlinear | **Ipopt** conditional (or **SCIP** if integer) |
| `equation_system` | smooth | **SciPy** compatible |
| `equation_system` | non-smooth | **SciPy** conditional |

Three behaviours are worth calling out because they are easy to get wrong
when writing a dispatcher:

1. **`OSQP` is reported incompatible, not omitted**, for a non-convex QP.
   That is a stronger signal than absence: it means "do not select this
   even if it is installed".
2. **The integer guard fires before the smoothness branches.** A smooth NLP
   with an integer variable recommends SCIP-as-MINLP, never Ipopt.
3. **Unverified convexity downgrades, it does not block.** An unknown QP
   still lists OSQP/HiGHS, but as *conditional* with
   "requires verified convex (PSD) quadratic objective".

---

## 4. The dispatch rule (ODE path)

`analyze_stiffness` (reached through `rosolver_verify` with
`method: "stiffness"`) computes the eigenvalues of the Jacobian at a
supplied state and derives:

- `spectral_radius`, `max_real_part`, and `stiffness_ratio =
  max|Re λ| / min|Re λ|` over non-zero real parts;
- `is_stiff = stiffness_ratio >= stiff_threshold` (default 100);
- `has_growing_mode` if any `Re λ > 0`;
- `max_stable_dts` for each explicit scheme, from its stability function;
- `recommended_method` and a pass/warn status.

| Case | Stiffness ratio | Stiff? | Recommended | `dt_max` (Euler) |
| --- | --- | --- | --- | --- |
| `stiff_linear` (`y1' = -1000 y1 + y2`, `y2' = -y2`) | 1000 | yes | `Radau / BDF (implicit)` | 0.002 |
| `nonstiff_linear` (`y1' = -y1`, `y2' = -2 y2`) | 2 | no | `RK45 / ssprk3` | 1 |

The rule is: **stiff → implicit `Radau`/`BDF`; non-stiff → explicit
`RK45`/`ssprk3`.** A growing mode turns the status into `Warning` without
changing the recommendation, because an explicit method would amplify it
while an implicit one would not.

The returned `max_stable_dts` is the part a dispatcher should actually use:
for the stiff case Euler permits `dt = 0.002`, so an explicit scheme is
25× more expensive per unit time than the implicit recommendation implies.
Stiffness is not a label; it is a step-size constraint.

The integrator names are also the exact strings accepted by
`rosolver_simulate`'s `method` argument and by `ODESystem.solve`, so this
path does dispatch for real.

---

## 5. What is wired into this repository

Before this study, Rosolver's classification reached the harness only as a
side effect: `rosolver_formulate` attaches `problem_classification` and
`classification_evidence` to its payload, and swallows a failure into
`problem_classification_error`. There was no action that asked for a
classification directly, so an agent could not select a solver.

Two actions are now wired, in both the adapter and the prompt schema:

| Action | Rosolver tool | Returns |
| --- | --- | --- |
| `problem_classification` | `rosolver_classify_problem` | full `ProblemAnalysis`: classification, per-component evidence, uncertainties, and ordered solver recommendations |
| `expression_classification` | `rosolver_classify_expression` | classification of one expression/constraint only (no recommendations) |

Both are added to `ACTION_TOOL` in
[`src/rsrc/tools/schema.py`](../src/rsrc/tools/schema.py) and to `HANDLERS` /
`TOOL_NAMES` in
[`src/rsrc/adapters/rosolver.py`](../src/rsrc/adapters/rosolver.py). Their
argument schemas are derived from Rosolver's own `TOOL_SPECIFICATIONS`, the
same catalogue the MCP server dispatches from — no hand-written copy.

### 5.1 RSRC owns installation

Rosolver recommends; it deliberately does not bundle HiGHS, CBC, SCIP,
OSQP, Clarabel, SCS or Ipopt. The counterpart lives in
[`src/rsrc/adapters/solvers.py`](../src/rsrc/adapters/solvers.py):

- a **backend registry** maps each solvable name to its import module,
  optional executable, pip packages, licence and a note;
- `probe_all()` reports what is actually importable/executable;
- `select_solver(analysis)` joins Rosolver's ordered recommendation with
  that probe and returns one of `dispatch`, `dispatch_conditional`,
  `install_required`, or `no_recommendation`;
- `install(names)` returns the exact `pip install` argv, and only runs it
  when the caller passes `run=True`.

The command-line surface is:

```bash
rsrc solvers list                 # known backends, packages, licences
rsrc solvers probe                # what is installed here
rsrc solvers install SCIP --yes   # actually install (omit --yes to print only)
rsrc solvers select problem.yaml  # classify + choose, or say what to install
```

`select` exits `0` when a solver was chosen and `1` when an install is
required, so it composes in a shell pipeline.

Two safety rules are enforced by tests:

1. an **incompatible** recommendation is never dispatched, installed or
   suggested — OSQP stays unselected for a non-convex QP even when it is
   the only installed backend;
2. `SciPy` is a builtin (Rosolver already requires it) and cannot be
   "installed", so a small NLP or equation system always has a fallback.

The optional extras mirror the registry:

```bash
pip install -e '.[solvers]'        # HiGHS, CBC, SCIP, OSQP, Clarabel, SCS
pip install -e '.[solvers-ipopt]'  # adds cyipopt (also needs a system Ipopt)
```

`cyipopt` is split out because it fails to build without the system Ipopt
library; bundling it with the pure-Python extras would make
`.[solvers]` uninstallable on a clean machine.

### 5.2 The observation still hides the answer

The agent harness's `render_state` emits only `{"action", "status"}`. A
successful `problem_classification` therefore returns a rich payload the
model cannot see on the next step. Until the state block carries the
classification (and the calibration tier, r² and parameter correlation
described in MUST TODO #1 of
[`docs/SECTION1_ADAPTER_NOTES.md`](SECTION1_ADAPTER_NOTES.md) §13.5.1), the
agent can select a solver only if it happens to remember its own previous
call.

That is the same defect class as the Section 1 loop-collapse: the tool
works, the loop cannot use it.

### 5.3 This is additive, not free

Adding two actions to `ACTION_TOOL` adds them to the rendered prompt for
any run that does not pass an explicit `actions=[...]` list. The completed
Section 1 arms were run without them, so a re-run is not byte-comparable
with the recorded numbers. If arm comparability matters more than access
to the new tools, pass the old explicit list; otherwise treat the old arms
as a different prompt version. This is recorded rather than hidden because
prompt drift is exactly what the schema-derivation work was meant to stop.

---

## 6. Gaps and recommended next steps

1. **Availability is implemented; licensing is not.** The probe answers
   "can I import it", not "am I allowed to use it at scale". SCIP, HiGHS and
   OSQP are permissive; CBC and Ipopt are EPL-2.0. The registry records the
   licence, but a deployment still has to make the policy decision.
2. **No unified selector.** Structural and ODE paths are separate. A single
   `select_solver(problem)` entry point should first ask "is this an
   equation system / ODE?" and route to the corresponding path, rather than
   trying to force a time-integration problem through LP/QP/NLP classes.
   Today `rsrc solvers select` covers the structural path only.
3. **`equation_system` is a single bucket.** It covers algebraic root
   finding and ODE right-hand sides, which need different SciPy routines.
   The ODE path resolves this; the structural path does not.
4. **`NLP` recommendations are families, not executables.** `Ipopt` and
   `SciPy` are not interchangeable; the `condition` string is the only
   distinction. `select_solver` prefers an installed backend in
   recommendation order, which currently means Ipopt before SciPy when both
   are present. A caller can force the fallback with `prefer=["SciPy"]`.
5. **Install is explicit by design.** `install(run=True)` shells out to the
   venv's pip, and `rsrc solvers install --yes` is the only path that runs
   it. An agent loop should not install network packages without a human or
   policy gate; the printed argv is the audit record.
6. **The command-line classifier is untested here.** `rosolver classify
   problem.yaml` exists with exit codes 0 (class resolved), 1 (`unknown`)
   and 2 (schema/parse error). It is the right interface for a
   non-Python dispatcher; the probe uses the Python API and
   `rsrc solvers select` uses `analyze_problem` directly.

---

## 7. Honest summary

Rosolver 0.6.0 gives a correct, deterministic answer to **"what kind of
problem is this, and which solver families are mathematically able to
solve it?"** It does not answer **"which installed solver should I run
now?"** — that is RSRC's job, and
[`src/rsrc/adapters/solvers.py`](../src/rsrc/adapters/solvers.py) now does
it. The ODE path is the exception: it both recommends and dispatches,
because the integrator is built in.

For this repository the correct dispatch rule is therefore:

0. probe the registry (`rsrc solvers probe`) and install what the
   classification needs (`rsrc solvers install <name> --yes`), or run
   `rsrc solvers select` which does both and reports the pip command when
   something is missing;
1. classify with `problem_classification`;
2. take the first **compatible** recommendation that is installed;
3. if none is installed, take the first **conditional** recommendation that
   is installed and surface its condition to the user;
4. if the class is `equation_system` with a time derivative, use the
   stiffness path instead and dispatch `Radau`/`BDF` when stiff;
5. never select a solver marked **incompatible**, even if installed;
6. record the choice and its evidence in the run ledger — the
   recommendation is only as good as the classification it rested on, and
   an `install_required` decision is itself a finding worth recording.
