# Rosolo System One Discovery Policy — Model Card

- model: system_one_mlp (2-layer ReLU MLP, pure NumPy)
- feature_version: sys1-mlp-1.0.0
- budget_used: False (budget_invariance_rate=1.0)
- training_transitions: 2622 (3034 rows incl. terminal stop)
- eval_transitions: 648 (data/releases/rsrc-v0.1.0/eval)
- action_accuracy: system_one=1.0, rule=0.853395, majority=0.197531, behavior_cloning=0.648148
- macro_f1: 1.0
- terminal_stop_accuracy: 1.0
- expected_calibration_error: 0.001407
- invalid_action_rate: 0.0
- discovery_success_rate: 0.574074
- inference_latency_ms_mean: 0.0395 ms

## Capabilities & Architecture

- Predicts canonical next computational actions + explicit terminal `stop` from leak-free
  public state (variable-role signature, remaining dimensional/grid checks, action history,
  warning/failure flags, R^2 progress, domain).
- Never reads `state['budget']` or `state['terminal']`, preventing offline trajectory-length leakage.
- Emits calibrated confidence, normalized Shannon entropy, and `escalate_to_system_two`
  directives when calibration is non-identifiable (`Warning`), a tool call fails, or confidence drops.

## Remediation layer (rule-based, not learned)

The offline corpus contains **no** transition in which a calibration `Warning` is
followed by another calibration -- every post-Warning label is a downstream action
(`report` / `rank_candidates` / `scale_audit`) that cannot repair an upstream
identifiability failure. A next-action classifier therefore cannot express
re-planning, and the escalation directive alone leaves the trajectory unable to
recover.

`remediation_action` supplies that move explicitly:

| Condition | Remediation |
| --- | --- |
| unresolved calibration `Warning` | re-calibrate (up to `max_calibration_retries`) |
| unresolved tool failure | re-run the failing action with repaired arguments |

`centre_arrhenius_arguments` additionally rebuilds a non-identifiable three-parameter
Arrhenius calibration (`k = A*exp(-Ea/(R*T))`) as the temperature-centred, identifiable
form `k = k_ref*exp[-B*(1/T - 1/T_ref)]` with `B = Ea/R`. This is deliberately
rule-based: the governing SFT corpus contains no Arrhenius family, so the LLM cannot
produce the identifiable form, and a deterministic policy can.

Remediations are reported per decision (`remediation` field) so a rule-driven action is
distinguishable from a learned one.

## Verified live result (2026-12-11)

Full Arrhenius section of the test split (20 items = 4 experiments x 5 seeds), run against
the **original** corpus with `--system-one-enforce`:

```
verified_success: 1.000 (95% CI 1.000-1.000, clustered)
decisions       : {'accepted': 20}
mean steps      : 6.00 | mean tool fails: 0.00 | parse failures: 0
remediations    : {'calibration': 20}
repairs applied : 20 | action overrides: 40
mean latency    : 59.02s | mean gen tokens: 1128.2
```

Per experiment (the 20 items are 5 seeds of 4 experiments, so an item fraction overstates
the independence of the evidence):

| Arm | Items accepted | Experiments fully accepted |
| --- | --- | --- |
| 1.5B + SFT, no System One, original corpus | 0/20 | 0/1 |
| 1.5B + SFT, centred curriculum | 20/20 | 1/1 |
| **1.5B + SFT + System One, original corpus** | **20/20** | **1/1** |

The third row is the load-bearing result: the policy reaches the same verified outcome as
the rebuilt curriculum *without* the curriculum fix, because it supplies the
reparameterisation itself.

Artifact: `artifacts/bench_agent_sys1_arrhenius.jsonl` (summary
`artifacts/bench_agent_sys1_arrhenius.summary.json`). Reproduce with
`scripts/compare_system_one_runs.py`.

**Caveat.** The repair is a *policy* fix, not a *model* fix. It shows the problem is
answerable in the well-posed form and that the fast policy can get there; it does not show
that the 1.5B model can write the centred form unaided. Retraining the SFT adapter on the
centred curriculum is still required for that claim.

## Harness dependency (recorded 2026-12-11)

The live result above was produced before the agent prompt stated the Rosolver tool
argument schemas (§13.6.7 of `docs/SECTION1_ADAPTER_NOTES.md`). The prompt listed tool
**names** only, so an untrained model could not know that `check_dimensions` needs `dims`
or that `formulate` needs `relations`/`target`. The 1.5B SFT model was unaffected only
because its adapter had **memorised** the schema from training.

The policy's offline `action_accuracy: 1.0000` was measured against exactly that
memorised protocol, so it is imitation accuracy against corpus labels — not a statement
about capability. The live, outcome-level metric (`verified_success`) is the one that
counts.

Two consequences for this model card:

- The policy's role is unchanged. It owns **action selection**; the LLM owns the
  **arguments** (it is the only component that knows the equation). The schema is shared
  context, not model work.
- The Arm D run showed that a large untrained model, once it could actually execute
  calls, independently found the right scientific move — it fixed `R` as a known constant
  and derived the linearisation `ln(k) = ln(A) - Ea/(R*T)` — but could not express the
  fix in the parameterisation the evaluator grades. A model that finds the fix but cannot
  express it in the graded form is precisely the case a fast policy with deterministic
  repair exists for.

The evaluator's no-calibration branch was also corrected at the same time: it accepted an
empty trajectory (§13.6.7.9). Re-grading every recorded run with the corrected evaluator
moved **no** previously recorded decision except that defective one.

## The untrained large model found the repair unaided (2026-12-11)

A later arm D run changed the justification for this layer, and the model card records
the weaker claim rather than the stronger one.

The large untrained model (`subq-savant-1.4`, no training, no policy) produced this
trajectory on one Arrhenius item:

```
dimensional_analysis              -> Passed
calibration (free: A, Ea, R)      -> Warning   <- identifiability
calibration (free: A, Ea; R fixed at 8.314; soft_l1)
                                   -> Passed    [r2 0.9858, rank 2/2, cond 8.38]
validate_results / report          -> Failed    [no Rosolver project]
```

The evaluator's verdict was `accepted`: `max_relative_error` 0.0442 (A 0.0040,
Ea 0.0442), `identifiable: true`, extrapolation relative error 0.0016.

Measured directly, the model's move removed the structural degeneracy:

| Parameterisation | numerical rank | max \|corr\| | Verdict |
| --- | --- | --- | --- |
| `A, Ea, R` all free | 2 / 3 (rank deficient) | 1.0000 | Warning (structural) |
| `R` fixed at 8.314 | 2 / 2 (full rank) | 0.9719 | Passed |
| `R` fixed at 8.314 | 2 / 2 (full rank) | 0.9811 | Warning (numerical) |

**What this layer is, stated honestly.** The remediation layer supplies a
**deterministic guarantee**, not a capability that general models lack. A strong general
model found the same move unaided — and found it *by trial*, because the harness gives the
model only `{"action", "status"}` in its state block, with no r², no admissibility tier
and no correlation to reason from.

**What the layer is still needed for.** The 1.5B SFT adapter has 0 of 448 Arrhenius items
in its training split and re-emits the broken call verbatim when asked to repair it. For
that arm, the layer is what converts `inconclusive` into `accepted`. Retraining the
adapter on the centred curriculum — so the model owns the move — remains the open item.

**Threshold caveat.** On three of the four Arrhenius experiments the residual `Warning`
comes from Rosolver's hard `corr_threshold = 0.98`, missed by 0.0011–0.0068 with
converged fits and r² > 0.985. The threshold is not loosened — the evaluator's verdicts
stay honest — but arm comparisons must not silently measure the threshold.

## The policy applied to the untrained large model (2026-12-11)

The cleanest test of this architecture is not the SFT arm, where the layer substitutes for
a curriculum the model never received. It is on the large untrained arm, where the model
has already demonstrated the scientific move unaided. There the question is sharp:
**does the policy add anything to a model that can already re-plan?**

Run (same artifact and flags; only the backend and model differ, which isolates the
policy as the only variable):

```bash
set -a && source .env && set +a
.venv/bin/python scripts/benchmark_rsrc.py --backend subq \
  --model subq-savant-1.4 --split test --prompt-format cue \
  --agent-loop --max-steps 6 --temperature 0 --max-new-tokens 4096 \
  --reasoning-effort low \
  --system-one artifacts/system_one --system-one-guide --system-one-enforce \
  --out artifacts/bench_subq_agent_sys1_test.jsonl
```

The mechanism, visible on the trajectory:

```
dimensional_analysis              -> Passed
formulation                        -> Failed -> Passed
calibration (the model's own call) -> Warning
  k = A*exp(-Ea/(R*T)), free ["A","Ea"], fixed {"R": 8.314}
calibration (the policy's re-plan) -> Passed
  k = k_ref*exp(-B*(1/T - 1/444.15)), free ["k_ref","B"]
evaluator                          -> accepted
```

The model's call is scientifically correct — right law, right free parameters, `R`
correctly held at its known value — and returns `Warning` because `A` and `Ea` stay
correlated at 0.97–0.99 in that parameterisation. The policy's re-plan rewrites the
law onto the temperature-centred form, where the two free parameters are decorrelated.
**The policy converts a `Warning` into an accepted item.**

The per-step audit trail makes the mechanism unambiguous:

| Step | Policy proposal | Confidence | Escalated? | Executed | Status | Equation executed |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `dimensional_analysis` | 1.0000 | no | `dimensional_analysis` | Passed | — |
| 1 | `formulation` | 0.9998 | no | `formulation` | Failed | — |
| 2 | `formulation` | 0.0003 | **yes** | `formulation` | Failed | — |
| 3 | `formulation` | 0.0007 | **yes** | `formulation` | Passed | — |
| 4 | `calibration` | 0.9146 | no | `calibration` | **Warning** | `k = A*exp(-Ea/(R*T))` |
| 5 | `calibration` | **0.0000** | **yes** | `calibration` | **Passed** | `k = k_ref*exp(-B*(1/T - 1/444.7771))` |

**Step 5 is the whole argument in one row.** The learned policy's own confidence in
`calibration` was **0.0000** — it wanted `rank_candidates` with probability 0.99998,
because the corpus's only post-`Warning` labels *are* `rank_candidates`, `report` and
`scale_audit`. The gate caught the unresolved `Warning`, overrode the learned proposal,
and the remediation layer rewrote the parameterisation. The result was `Passed`.

That is the "re-planning is not expressible as a next-action classifier" claim
demonstrated on a live trajectory rather than argued from a transition histogram:
**the policy was confidently wrong, and the deterministic layer is what made it right.**

This sharpens the division of labour the ROADMAP draws:

- The **model** supplies the scientific *diagnosis*: the law, which parameters are
  free, and which is a known constant. That is model work and is not substitutable.
- The **policy** supplies the *re-expression*: the form that removes the residual
  correlation. The model that diagnosed the problem could not put the law in that form;
  the deterministic layer can, every time, in 0.04 ms.

**Unchanged caveats.** The centred form is hard-coded, not learned. `action_accuracy:
1.0000` remains imitation accuracy, not outcome accuracy, and the same metrics file
reports `discovery_success_rate: 0.574`. The repair is still a **policy** fix, not a
**model** fix. Retraining the SFT adapter on the centred curriculum — so the model owns
the move — remains the open item, as does whether a *learned* re-plan (rather than a
written-down one) is achievable at all from a forward-only corpus.

## Arm B's re-run: the strongest evidence for this architecture (2026-12-11)

Arm B (1.5B base, no adapter) was re-run on the repaired harness: **52/52 items,
`verified_success` 0.000 (CI [0.000, 0.000])**, 0 parse failures (was 39), **312 tool
calls** (was 78, all failed), **4 distinct action types** (was 0), 52/52 items ending at
`max_steps`. The score is unchanged from the original 0/52; the substance is entirely
different. The original 0/52 was a harness protocol failure. This one is a model result.

And it is a model result about **decisions, not science**:

| | arm B (1.5B base) | arm D (large untrained) |
| --- | --- | --- |
| reached a converged calibration with `R` fixed | **20/20 (100%)** | 19/52 (37%) |
| …then regressed to `fixed_params: {}` | **20/20 (100%)** | 8/19 (42%) |
| …then held the fix | **0** | **11** |
| distinct action types over the run | 4 | **8** |

The small model constructs the correct law (`k = A*exp(-Ea/(R*T))`), picks the correct
free parameters (`["A","Ea"]`), discovers `fixed_params: {"R": 8.314}` **unaided on
every item it reaches**, and reaches a converged fit — then abandons the fix and burns
every remaining step. Its entire Arrhenius repertoire is one action type (`calibration`,
120 calls across 20 items), byte-identical on every item.

**The model supplies the diagnosis; the policy supplies the next action.** That is the
exact division ROADMAP §10.3 draws, demonstrated on the arm that needed it most.

The cause of the model's failure is the **observation format**, not the science:
`render_state` emits each prior action and its status and nothing else —

```json
[{"action": "calibration", "status": "Warning"}]
```

A `Warning` does not say what to do about it. The model has no way to know the last
calibration was unresolved, that the unresolvedness is identifiability, and that the fix
is a different parameterisation; it must re-derive all of that from a status word. Arm D
succeeds because it is large enough to re-derive it. Arm B is not.

That points at the cheapest possible fix, and it is neither a bigger model nor more
training: **a state block carrying the calibration tier, the r² and the parameter
correlation**, so the re-plan is *inferable* from the observation rather than found by
trial. It needs a re-run of every arm to stay like-for-like, which is why it is the next
experiment rather than a patch.

This layer already demonstrates the shape of the answer. Its learned policy was
**confidently wrong** on the decisive step (confidence **0.0000** in `calibration`,
wanting `rank_candidates` at 0.99998) and the deterministic escalation + remediation made
it right.

**Protocol caveat.** `validate_results`, `report` and `stiffness_analysis` need a
Rosolver project directory the corpus does not have, so they fail for every arm that
reaches them. Deliberately not repaired; the "distinct action types" counts are a floor.

## Arm D + System One: the effect is family-specific (2026-12-11)

The policy was also scoped onto the **large untrained arm** (arm D), on the same 52
items, to separate "does the layer work?" from "does the layer work on this model?".

On **Arrhenius** — the family with the identifiability failure the layer recognises —
the policy-scoped run reaches **11/20 accepted** against arm D's **2/20** on the same 20
items. On **first-order kinetics**, where there is nothing to remediate, the
policy-scoped run scores **0/12** against arm D's **1/12**. On **kinematics**, the
easiest family, it scores **15/20** against arm D's **14/20** — no effect.

The complete run: **52/52 items, 26 accepted, 26 inconclusive, `verified_success` 0.500
(CI [0.000, 0.750])**, 12 repairs applied, 142 action overrides, 1 parse failure, 0
tool failures, 153 schema normalisations, mean 5.94 steps. Against arm D's 17/52, the
policy **adds nine accepted items**, and the per-family breakdown shows that
essentially all of the gain is the Arrhenius family it was built for.

That is the honest shape of the result and it cuts against a broad reading of the
layer. It is a **remediation layer**, not an improvement in general competence:

- On the trigger it recognises — an unresolved calibration `Warning` that the
  escalation gate attributes to identifiability — it **guarantees** a re-plan and an
  identifiable parameterisation, at 0.04 ms and independently of the LLM's size.
- Everywhere else it does nothing, and on kinetics enforcing it **costs** the model
  some of the freedom that let arm D find its own way to one accepted item: the
  enforcement layer overrides the model's action (142 overrides over 52 items), and
  on a family where there is nothing to remediate an override is pure cost.

The layer was never claimed to be a general-purpose planner, and the per-family
breakdown is what demonstrates the boundary of the guarantee.

The policy also does **not** move the experiment ceiling. Its run scores **26 accepted
items and 0/12 experiments**, because the four `arrhenius_001` experiments are
unanswerable for a *different* reason — their reference solutions are posed in the
unidentifiable form, so an experiment built on them cannot be accepted however good the
fit is. **The policy fixes what it can fix and the ceiling stays where the corpus puts
it.**

## The layer supplies one *argument*, not a missing capability (2026-12-11)

The arm E re-run (1.5B + SFT, repaired harness) located the trained model's failure at
the **argument** level, which sharpens what this layer is for.

Counting the calibration calls off the recorded trajectories:

| | arm E (1.5B + SFT) | arm D (large untrained) |
| --- | --- | --- |
| calibration calls | 38 | 108 |
| … carrying `free_params` | **15** | **107** |
| … carrying `fixed_params` | **0** | 63 |
| outcome: `Passed` | **0** | 31 |
| outcome: `Warning` | 5 | 74 |
| outcome: `Failed` | **33** | 3 |

Every one of arm E's 33 failures is the same error:

```
KeyError: "Missing data columns for variables ['A', 'Ea', 'R']."
```

**Without `free_params`, Rosolver fits every parameter named in `dims`** — so the
model asks it to fit `A`, `Ea` and `R` from a table of observed `k` and `T`, and it
fails on the first missing column.

The training data says why. The SFT train split contains **72 calibration examples
and zero Arrhenius ones**; every one of them is for a family whose parameterisation
is trivially enumerable, so every one carries an explicit `free_params` list. The
adapter learned "a calibration call has a `free_params` field" as a **shape** and
reproduces the shape on Arrhenius — but the Arrhenius parameterisation needs that
field to *distinguish* which of `A`, `Ea`, `R` are observed, and that distinction was
never in the training set.

So the division of labour is narrower and sharper than "the LLM does the science, the
policy does the workflow":

- The **workflow** half is demonstrated by arm B, which finds the `R` fix unaided on
  20/20 Arrhenius items and then cannot decide what to do about it. That is a
  genuine action-selection gap, and a policy closes it.
- The **argument** half is demonstrated by arm E, which names the right first action
  on 20/20 Arrhenius items (52/52 `action_match`, single-turn) and still cannot name
  the two fields that make the Arrhenius parameterisation identifiable. That is a
  **knowledge** gap, and the fix is a retrain on a curriculum containing the family.

The deterministic layer closes both, because it supplies the missing argument *and*
the missing action at once. That is why it works on a 1.5B model — and why its
guarantee should be read as "this argument, on this trigger" rather than "a trained
scientific planner". The retrain on the centred curriculum remains the open item,
and it is the item that would let the LLM own the argument itself.

## The trained model has the same loop-collapse as the base model (2026-12-11)

On **first-order kinetics** — 72 SFT calibration examples in the training split — the
arm E re-run scores **0/12**, not the 12/12 the original measurement claimed. All
twelve kinetics items run the identical six-step pattern `dimensional_analysis × 6`,
with byte-identical arguments, every step `Passed`.

Arm B loops on the same family too, using two or three actions (nine of its twelve
items run `simulation → stiffness_analysis → stiffness_analysis → simulation →
simulation → simulation`; three run a three-action variant). **So the loop-collapse
is a property of the observation format, not of the model's size.** `render_state`
emits `{"action", "status"}` and nothing else, so a second identical call looks
exactly like the first one.

The mechanism is structural. The SFT objective is next-token likelihood on a single
assistant turn: it has no term that rewards *advancing* the trajectory and no term
that penalises *repeating a successful call*. A model trained this way learns what a
good call looks like, not that a second identical call is worthless.

**The loop is family-specific, and the kinematics family proves it.** On
`kinematics_velocity_001` the arm E re-run scores **20/20** with a **five-action**
trajectory — `formulation → calibration → rank_candidates → dimensional_analysis →
scale_audit → scale_audit` — byte-identical across items but **not** a loop. The
model advances. So it is not that the 1.5B model cannot advance; it is that on the
kinetics family it picks a first action that **succeeds** and then has no signal to
move on.

**SFT does buy something real, and it is worth stating precisely.** On kinematics — a
family with a complete reference trajectory in the training split — the adapter
produces the **full five-action workflow**, byte-identically, and every item
accepted. The trained model *can* carry a multi-step trajectory to a verified outcome
when the curriculum contains one. What it cannot do is:

- reach a family the curriculum excluded (Arrhenius: **0/20**, and the calibration
  never reaches `Passed` because the `free_params`/`fixed_params` distinction was
  never taught); and
- escape a repeated successful call when the observation gives it no signal to
  (kinetics: **0/12**, `dimensional_analysis` six times).

**The first is a knowledge gap and the second is a harness gap**, and they need
different fixes. The knowledge gap is closed by a retrain on a curriculum that
contains the family; the harness gap by a state block that says something a model
can act on.

This voids the original arm E's 12/12 on kinetics for the same reason it voided arm
B's 0/52 — the original measurement was taken on a harness whose prompt did not
carry the tool schema, and the adapter supplied the schema from memory, but that
harness had no mechanism to expose the repetition. Two arms, two opposite-looking
original numbers, one shared cause: **the original harness was not like-for-like.**
The re-runs are.

**One nuance that survives the voiding.** The original arm E's **20/20 on kinematics
was correct**, and the re-run reproduces it exactly. The original measurement was
wrong about *kinetics* — a family it had a complete reference trajectory for — and
right about *kinematics*, where the workflow it learned is the one it executes.
**The training was not useless; the harness was unable to show it.**

The implication for this architecture is direct. The policy layer fixes the
*action* half of the problem; the observation format is what makes the *workflow*
half unreachable for a small model, and fixing that needs the state block to carry
the calibration tier, the r² and the parameter correlation — not a bigger model and
not more SFT.


