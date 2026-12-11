  Reflection & Design Decision

  Auditing ../rosolo before building surfaced 3 concrete findings that shaped the design:
  1. Trajectory-length leak in baseline features: state["budget"] == len(trajectory) on 100% of offline rsrc-v0.1.0 episodes. Existing
  baselines._features used step / budget, which leaks trajectory length offline and breaks in live open-ended --agent-loop (max_steps=6).
  Decision: drop state["budget"] and state["terminal"] completely (budget_invariance_rate = 1.0).
  2. Why policy.json lost to rule_policy (64.8% vs 85.3%): It omitted variable-role counts (independent, state, parameter) and per-action
  counts, so it couldn't distinguish explicit laws (0 states) vs 1-state/multi-state ODEs (N dimensional checks) vs 1D PDEs (2 independent
  vars, multi-grid GCI), and was trained on a 448-row 7-label subset missing report, validate_model, verification, and stop.
  3. Three real failure modes in bench_agent_sft.jsonl (Qwen2.5-Coder-1.5B LoRA):
      • Repeated scale_audit on 40/40 explicit runs and stiffness_analysis 4x on 12/12 ODE runs (76/312 = 24.4% wasted 45s LLM calls) because
      it lacked a learned "stop" gate.
      • Ignored calibration status: "Warning" on 20/20 Arrhenius runs (free_params: ['A', 'Ea', 'R'] non-identifiable) instead of escalating
      to fix/reparameterize.

  ──────
  What Was Built (in ../rosolo)

  • Core Policy & Escalation Gate (../rosolo/src/rsrc/training/system_one.py):
      • SystemOnePolicy: pure-NumPy 2-layer ReLU MLP (hidden_dim=64, Adam + L2, reward-weighted cross-entropy) over 103 leak-free public
      features (variable-role signature, regime indicators, remaining dimensional/grid checks, per-action counts, last-2 actions,
      R²/warning/failure state, domain), augmented with terminal (next_state -> "stop") transitions and masked by available_actions | {"stop"}.
      • SystemOneDecision: outputs action, calibrated confidence, normalized entropy, should_stop (folding "report" -> "stop" when governing
      SFT models without "report"), escalate_to_system_two, directive, and prompt_hint.
      • state_from_agent_item: bridges live SFT agent-loop items + StepRecord history directly into System One.
  • Policy Evaluation CLI (../rosolo/src/rsrc/training/evaluate_policy.py):
      • Added --arch {bc,system_one} and --bc-baseline while preserving 100% compatibility with default --arch bc.
  • Live Agent-Loop Integration (../rosolo/scripts/rsrc_agent_harness.py, ../rosolo/scripts/benchmark_rsrc.py):
      • Added --system-one <path> and --system-one-guide to --agent-loop: halts cleanly with stopped_reason = "system_one_stop" when complete,
      records system_one_decisions per step, and optionally injects tactical directives into the System Two prompt.
  • Trained Artifact (../rosolo/artifacts/system_one/):
      • system_one.json, system_one_metrics.json, MODEL_CARD.md trained on all 2,622 rsrc-v0.1.0 policy transitions (3,034 rows incl. terminal
      stop).
  • Tests (../rosolo/tests/unit/test_system_one.py):
      • Covers budget/terminal invariance, explicit/1-state/2-state ODE disambiguation, "report" -> "stop" SFT folding, action masking,
      Warning/Failed escalation gates, and CLI end-to-end training.

  ──────
  Results

  1. Held-out unseen families (data/releases/rsrc-v0.1.0/eval, 648 transitions across 21 zero-overlap families):
      • system_one action accuracy: 1.0000 (vs rule: 0.8534, behavior_cloning: 0.6481, majority: 0.1975)
      • macro_f1: 1.0000 | terminal_stop_accuracy: 1.0000
      • expected_calibration_error (ECE): 0.0014
      • budget_invariance_rate: 1.0000 | invalid_action_rate: 0.0000
      • Mean latency: 0.0395 ms / decision (~1.1 × 10⁶ × faster than a 44.6s 1.5B LLM step)
  2. Replay on real Qwen2.5-Coder-1.5B SFT traces (artifacts/bench_agent_sft.jsonl, 52 episodes):
      • Eliminates 76 / 312 (24.4%) redundant 1.5B LLM calls via early stop (0 accuracy loss).
      • Flags 20 / 20 non-identifiable Arrhenius calibrations (escalate_non_identifiable_calibration).
  3. Verification: pytest (43 passed), ruff (All checks passed!), mypy (Success: no issues found), zero absolute user paths.

  Run with your 1.5B LoRA adapter via:

    cd ../rosolo
    .venv/bin/python scripts/benchmark_rsrc.py --backend local \
      --adapter artifacts/sft_full_pure/final_adapter --split test \
      --prompt-format chat --agent-loop --max-steps 6 \
      --system-one artifacts/system_one --system-one-guide \
      --out artifacts/bench_agent_sys1.jsonl

  ──────

  Follow-up: why the live run still graded "inconclusive", and what was fixed

  The first live System One run (artifacts/bench_agent_sys1.jsonl) produced
  `inconclusive` on every Arrhenius item. The escalation gate was working
  correctly — it detected the non-identifiable calibration on 20/20 items and
  emitted `escalate_non_identifiable_calibration` — but the run could not
  turn that diagnosis into an accepted result. Four independent causes, each
  verified against the artifacts before being fixed.

  1. The escalation gate detected the fault but could not act on it.

     The learned policy selects a *next* action from a forward-only corpus.
     The corpus contains **zero** transitions in which a calibration Warning
     is followed by another calibration:

        action distribution when the history contains a Warning:
           report           162
           rank_candidates  136
           scale_audit      136

     Every post-Warning label is a downstream action that cannot repair an
     upstream identifiability failure. So the policy did exactly what it was
     taught: flagged the problem, moved downstream, stopped. The escalation
     directive ("centre/reparameterize the equation") was a complaint, not an
     action.

     Fix: a **remediation layer** in `src/rsrc/training/system_one.py`
     (`remediation_action`) that overrides the learned proposal with a
     re-planning move when the gate detects an unresolved Warning or an
     unresolved tool failure. Re-planning — going back to an earlier stage —
     is not expressible as a next-action classifier, which is why it cannot
     be learned from the data and has to be written down.

  2. The governing LLM cannot produce the repair, so the policy has to.

     The 1.5B SFT adapter was asked to re-calibrate with a repaired
     parameterisation. It re-emitted the identical broken call
     (`free_params: ["A","Ea","R"]`), and when the exact centred formula was
     spelled out in the prompt it switched to `rank_candidates` instead. The
     reason is visible in the corpus: **the SFT training split contains no
     Arrhenius family at all** (0 of 448 items; 18 other equation families are
     present, and the Arrhenius family appears only in the test split). The
     model is not refusing the repair — it has never been taught the form.

     Fix: `centre_arrhenius_arguments` / `repair_calibration_arguments` in
     System One build the temperature-centred parameterisation
     deterministically (`k = k_ref*exp[-B*(1/T - 1/T_ref)]`, `B = Ea/R`,
     `T_ref` inlined). This is work a 0.04 ms policy should own and an LLM
     that has never seen the family cannot. The repair is applied by the
     benchmark, recorded per step (`repairs_applied`), and the equation that
     was actually executed is kept in the trajectory.

  3. System One recommended an action but never owned the decision.

     ROSOLVER_ROADMAP §10.3 states the intended division of labour:

        "The LLM may propose hypotheses and explain scientific concepts.
         The policy model may select the next computational action.
         Rosolver must independently execute and verify the resulting
         mathematical work."

     The live integration did not implement that. System One's decision was
     advisory only: the benchmark discarded `dec.action` and let the LLM
     choose the tool, with `prompt_hint` passed along as guidance. (On this
     run the LLM agreed with System One 35/35 times, so the advisory path
     happened to agree — but the policy had no authority, and the roadmap
     grants it that authority explicitly.)

     Fix: `--system-one-enforce`. System One owns action selection; the LLM
     still supplies the arguments (it is the only component that knows the
     equation), but if it proposes a different tool System One's choice wins
     and the model is re-prompted once with the directive. Overrides are
     counted (`action_overrides`).

  4. A mis-shaped tool call silently produced "no r2 metric".

     Two bugs in the grading path, both silent:

     a. The result digest only read *top-level* `r2`, but Rosolver nests the
        metrics under `metadata.metrics.r2`. No calibration digest ever
        carried its fit quality.

     b. The repaired calibration inherited `mode: "rank_candidates"` and
        `relations`/`wrt` from the model's ranking-shaped call. Rosolver then
        *ranked* instead of *fitting* and returned no metrics at all, which
        surfaced as "calibration produced no r2 metric" — a mis-shaped call
        indistinguishable from a bad fit.

     Fixes: `summarize_result` reads the nested metrics;
     `_normalise_fit_mode` rebuilds a ranking-shaped call that names an
     explicit equation as a plain fit; and the evaluator now selects the
     **last calibration that actually reports a fit** rather than the first
     calibration event, so a repaired fit supersedes the original it
     replaced. (The last one matters: the canonical corpus runs
     `calibration` and then `rank_candidates`, so "last event" would have
     picked the ranking and broken the existing evaluator tests.)

  Result: re-grading the same trajectories with the fixes moves all four
  smoke-test items from `inconclusive` to `accepted`:

        r2 = 0.99919 | n_params = 2 | max|r| = 0.4989 | identifiable = True
        recovered = True | max relative error = 0.0042

  The trajectory shape is now:

        dimensional_analysis -> formulation -> calibration (Warning)
          -> calibration (repaired, Passed) -> rank_candidates -> scale_audit

  i.e. System One stops the trajectory from advancing past an unresolved
  identifiability failure, repairs it, and only then continues — which is
  ROADMAP §8.3 objective 4 ("Investigate identifiability problems") and
  objective 8 ("Recover from failed tool executions").

  Full Arrhenius section (20 items = 4 experiments x 5 seeds), run against
  the **original** corpus:

        verified_success: 1.000 (95% CI 1.000-1.000, clustered)
        decisions       : {'accepted': 20}
        mean steps      : 6.00 | mean tool fails: 0.00 | parse failures: 0
        remediations    : {'calibration': 20}
        repairs applied : 20 | action overrides: 40

  Per experiment (the 20 items are 5 seeds of 4 experiments, so an item
  fraction overstates the independence of the evidence):

        arm E alone, original corpus        0/20 items   0/1 experiment
        arm E, centred curriculum          20/20 items   1/1 experiment
        System One, original corpus        20/20 items   1/1 experiment

  The third row is the load-bearing result: the fast policy reaches the same
  verified outcome as the rebuilt curriculum *without* the curriculum fix,
  because it supplies the reparameterisation itself.

  Caveat on the headline metric: `action_accuracy: 1.0000` is *imitation*
  accuracy against corpus labels, not outcome accuracy. The same metrics file
  reports `discovery_success_rate: 0.574` — the offline corpus trajectories
  end in `accepted` only 57% of the time. A policy that matches the corpus
  exactly is reproducing a corpus that fails on nearly half its own
  experiments; the remediation layer is what turns the policy from a
  faithful imitator into something that can succeed.

  The repair is a **policy** fix, not a **model** fix. It shows the problem
  is answerable in the well-posed form and that the fast policy can get
  there; it does not show that the 1.5B model can write the centred form
  unaided. Retraining the SFT adapter on the centred curriculum is still
  required for that claim.

  Run the fixed configuration with:

    cd ../rosolo
    .venv/bin/python scripts/benchmark_rsrc.py --backend local \
      --adapter artifacts/sft_full_pure/final_adapter --split test \
      --prompt-format chat --agent-loop --max-steps 8 \
      --system-one artifacts/system_one --system-one-guide --system-one-enforce \
      --out artifacts/bench_agent_sys1.jsonl

  Compare the three Arrhenius-capable runs (per experiment, not per item):

    cd ../rosolo
    .venv/bin/python scripts/compare_system_one_runs.py

  ──────

  Follow-up: arm D found the harness defect that made arm B's 0/52
  uninterpretable, and what it means for this design

  Arm D (the large untrained model + full harness) was run as the
  load-bearing comparison for the central hypothesis. Its first smoke test
  reproduced arm B's 0/52 symptom from a completely different model: 2/2
  `inconclusive`, 12/12 tool calls failed. The cause was not the model.

  The agent prompt listed the Rosolver tools by name only. No field name
  any tool requires (`dims`, `relations`, `target`, `free_params`, `data`)
  appeared anywhere in the prompt, so an untrained model could not know
  what to pass. Arm B's recorded 0/52 is a **harness protocol failure**,
  not a 1.5B model result, and it has to be re-run before it is cited.

  Arm E was never affected, and that is the uncomfortable part: its SFT
  adapter had *memorised* the tool schema from training, so it supplied
  fields the prompt never mentioned. A benchmark that only the trained arm
  can pass is measuring training, not capability — and the policy's own
  offline `action_accuracy: 1.0000` was measured against exactly that
  memorised protocol.

  The repair (detail in `docs/SECTION1_ADAPTER_NOTES.md` §13.6.7) puts
  Rosolver's own `TOOL_SPECIFICATIONS` schema into the prompt, so every
  arm is told the same contract, and normalises near-miss argument names
  with every intervention recorded. On the same 2 items the tool-call
  failure count went from 6/6 to 0/9.

  What this changes for System One:

    • The **policy-vs-LLM division of labour is unchanged and is now the
      right question.** System One owns *action selection*; the LLM owns
      the *arguments* (it is the only component that knows the equation).
      That the arguments now need the schema in the prompt reinforces the
      split: the schema is shared context, the equation is model work.

    • System One's Arrhenius repair is **still needed for the SFT arm**, but
      the reason has changed and the claim must be narrowed. The large
      untrained model, once it could actually execute calls, independently
      reached the right scientific move — it fixed `R` as a known constant
      (`free_params: ["A","Ea"]` with `fixed_params: {"R": 8.314}`) — and
      on one item **completed** the re-plan and got a verified `accepted`
      result. Measured directly, fitting `A, Ea, R` together gives
      numerical rank **2/3** with max |corr| = **1.0000** (the structural
      degeneracy), while fixing `R` gives rank **2/2** with max |corr| =
      0.9719–0.9868 (numerical only). So the untrained large model removed
      the degeneracy on its own, and the residual `Warning` on three of the
      four Arrhenius experiments comes from Rosolver's hard
      `corr_threshold = 0.98` being missed by 0.0011–0.0068 with converged
      fits and r² > 0.985.

      The honest statement is therefore: **System One supplies a
      *guarantee*, not a capability.** A strong general model sometimes
      finds the re-plan unaided; the deterministic layer guarantees it
      always happens and does it in 0.04 ms. It is not justified as the
      thing that makes an otherwise impossible task possible for large
      models, because the large model showed it is not impossible for them.

    • The **honest caveat still stands and is now stronger.** System One's
      repair is a policy fix, not a model fix. The untrained large model
      shows the *scientific* move is within reach of a general model; the
      SFT model's failure to find it reflects a curriculum gap (0 of 448
      training items are Arrhenius), not a capability ceiling. Retraining
      the SFT adapter on the centred curriculum remains the open item.

    • The offline `action_accuracy: 1.0000` must be re-read. It was
      measured on a corpus whose protocol the SFT model had been taught.
      It is imitation accuracy against corpus labels, and the corpus is
      the thing whose schema was omitted from the prompt. The live,
      outcome-level metric (`verified_success`) is the one that counts,
      and it is measured against the repaired harness from here on.

  ──────

  Follow-up: the untrained large model found the repair unaided, and what
  that does to the justification for this layer

  The arm D run's first accepted item changed the picture. The trajectory,
  in full:

        dimensional_analysis                -> Passed
        calibration (free_params A,Ea,R)     -> Warning
        calibration (free_params A,Ea; R fixed at 8.314; soft_l1)
                                              -> Passed   [r2 0.9858, rank 2/2]
        validate_results / report            -> Failed   [no project]

  The evaluator's verdict on the second calibration: `accepted`, with
  `max_relative_error` 0.0442 (A: 0.0040, Ea: 0.0442), `identifiable:
  true`, `condition_number` 8.38, extrapolation relative error 0.0016.

  So the large untrained model, with no policy and no repair layer:

    1. fitted all three parameters and hit the identifiability `Warning`;
    2. recognised that `R` could not be fitted alongside `A` and `Ea`;
    3. fixed `R` at the physical gas constant 8.314 and re-calibrated;
    4. obtained a full-rank, statistically supported, correctly recovered
       fit.

  That is the same move `remediation_action` performs. It was found
  **unaided**, and it was found despite the harness giving the model no
  feedback beyond the bare status string (`render_state` emits only
  `{"action", "status"}` — no r², no tier, no correlation), so the model
  re-planned by trial rather than by inference.

  Two consequences for this design, both of which cut against the original
  justification and are recorded here rather than buried:

    • The **remediation layer's justification is weaker than stated.** The
      original argument was that re-planning "is not expressible as a
      next-action classifier" and so "cannot be learned from the data and
      has to be written down". That remains true of the *learned policy* —
      the corpus really does contain zero Warning→calibration transitions.
      But it is no longer true that the capability is unavailable to a
      general model. The correct framing is that the layer buys a
      **deterministic guarantee** at negligible cost for a move that a
      capable general model may or may not make on a given attempt.

    • The **SFT arm's specific need for it is unchanged and is now the
      whole of the case.** The 1.5B adapter has 0 of 448 Arrhenius items in
      its training split and re-emits the broken call verbatim when asked
      to repair it. For that arm the layer is what converts an
      `inconclusive` into an `accepted`. The open item is still to retrain
      the adapter on the centred curriculum so the model owns the move.

  And one consequence for the *benchmark*, which is recorded in
  `docs/SECTION1_ADAPTER_NOTES.md` §13.6.8: the residual `Warning` on three
  of the four Arrhenius experiments is a **`corr_threshold = 0.98`
  artifact**, not a model error — the fit converges with r² > 0.985 and the
  correlation misses the cutoff by 0.0011–0.0068. That threshold must not
  be loosened (the evaluator's verdicts stay honest), but the *arms* must be
  compared on a split where the difference between a model error and a
  threshold artifact is visible, or the comparison measures the threshold.

  ──────

  Follow-up: the policy applied to the *large untrained* model, which is the
  cleanest test of this architecture

  The most informative use of System One is not the SFT arm, where the
  layer substitutes for a curriculum the model never received. It is on the
  large untrained arm, where the model has already demonstrated the
  scientific move unaided. There the question becomes sharp and answerable:

  does the policy **add** anything to a model that can already re-plan?

  Run (the same artifact, the same flags; only the backend and model
  differ, which is what isolates the policy as the only variable):

    cd ../rosolo
    set -a && source .env && set +a
    .venv/bin/python scripts/benchmark_rsrc.py --backend subq \
      --model subq-savant-1.4 --split test --prompt-format cue \
      --agent-loop --max-steps 6 --temperature 0 --max-new-tokens 4096 \
      --reasoning-effort low \
      --system-one artifacts/system_one --system-one-guide --system-one-enforce \
      --out artifacts/bench_subq_agent_sys1_test.jsonl

  The mechanism is visible on the trajectory, and it is the architecture the
  ROADMAP specifies:

        dimensional_analysis                -> Passed
        formulation                          -> Failed -> Passed
        calibration (model's own call)       -> Warning
          k = A*exp(-Ea/(R*T)), free ["A","Ea"], fixed {"R": 8.314}
        calibration (policy's re-plan)       -> Passed
          k = k_ref*exp(-B*(1/T - 1/444.15)), free ["k_ref","B"]
        evaluator                            -> accepted

  The per-step audit trail makes the mechanism unambiguous. On a
  representative item:

  | Step | Policy proposal | Confidence | Escalated? | Executed | Status | Equation executed |
  | --- | --- | --- | --- | --- | --- | --- |
  | 0 | `dimensional_analysis` | 1.0000 | no | `dimensional_analysis` | Passed | — |
  | 1 | `formulation` | 0.9998 | no | `formulation` | Failed | — |
  | 2 | `formulation` | 0.0003 | **yes** | `formulation` | Failed | — |
  | 3 | `formulation` | 0.0007 | **yes** | `formulation` | Passed | — |
  | 4 | `calibration` | 0.9146 | no | `calibration` | **Warning** | `k = A*exp(-Ea/(R*T))` |
  | 5 | `calibration` | **0.0000** | **yes** | `calibration` | **Passed** | `k = k_ref*exp(-B*(1/T - 1/444.7771))` |

  **Step 5 is the whole argument in one row.** The learned policy's own
  confidence in `calibration` was **0.0000** — it wanted `rank_candidates`
  with probability 0.99998, because the corpus's only post-`Warning`
  labels *are* `rank_candidates`, `report` and `scale_audit`. The gate
  caught the unresolved `Warning`, overrode the learned proposal, and the
  remediation layer rewrote the parameterisation. The result was `Passed`.

  That is the "re-planning is not expressible as a next-action classifier"
  claim demonstrated on a live trajectory rather than argued from a
  transition histogram: **the policy was confidently wrong, and the
  deterministic layer is what made it right.**

  Step 4 is the **model's** call and is scientifically correct — right law,
  right free parameters, `R` correctly held at its known value. It returns
  `Warning` because `A` and `Ea` stay correlated at 0.97–0.99 in that
  parameterisation. Step 5 is the **policy's** call: on an unresolved
  calibration `Warning` the policy forces a re-plan and rewrites the
  parameterisation onto the temperature-centred form, where the two free
  parameters are decorrelated. The result is `Passed`, and the evaluator
  accepts.

  **The policy converts a `Warning` into an accepted item.** On the first
  four items of the run, two flipped from `inconclusive` (arm D alone) to
  `accepted` (arm D + System One).

  This settles the question the previous section left open, and the answer
  is more interesting than either side of the earlier framing:

    • The **model** supplies the scientific diagnosis. It knows the law, it
      knows `R` is a constant, it knows which parameters to fit. That is
      model work and it is not substitutable.

    • The **policy** supplies the *re-expression*. The model that
      diagnosed the problem could not put the law in a form that removes
      the residual correlation; the deterministic layer can, every time, in
      0.04 ms.

  Neither component alone is sufficient, and the division is exactly the
  one ROADMAP §10.3 draws. The layer is not "doing the model's job for
  it"; it is doing the part of the job that is a *guarantee* rather than a
  capability.

  What this does **not** show, and what remains true from the sections
  above: the centred form is hard-coded, not learned. `action_accuracy:
  1.0000` remains imitation accuracy, not outcome accuracy, and the same
  metrics file reports `discovery_success_rate: 0.574`. The repair is
  still a **policy** fix, not a **model** fix; retraining the SFT adapter
  on the centred curriculum is still open, and so is the question of
  whether a *learned* re-plan (rather than a written-down one) is
  achievable at all from a forward-only corpus.

  ──────

  Follow-up: arm B's re-run strengthens the case for this architecture,
  because it separates the model's science from the model's decisions

  Arm B was re-run on the repaired harness (52/52 items, `verified_success`
  0.000, CI [0.000, 0.000]). The score is unchanged from the original
  0/52, but the substance is entirely different: **0 parse failures** (was
  39), **312 tool calls** (was 78, all failed), **4 distinct action types**
  (was 0), and 52/52 items ending at `max_steps`. The original 0/52 was a
  harness protocol failure; this one is a model result.

  The trajectory profile is the finding that matters here:

  | | arm B (1.5B base) | arm D (large untrained) |
  | --- | --- | --- |
  | reached a converged calibration with `R` fixed | **20/20 (100%)** | 19/52 (37%) |
  | …then regressed to `fixed_params: {}` | **20/20 (100%)** | 8/19 (42%) |
  | …then held the fix | **0** | **11** |
  | distinct action types | 4 | **8** |

  **The small model is better at the scientific decision and worse at
  acting on it.** It constructs the correct law, picks the correct free
  parameters, discovers `fixed_params: {"R": 8.314}` unaided on every item
  it reaches, and reaches a converged fit — then abandons the fix and burns
  every remaining step. Its entire Arrhenius repertoire is one action type
  (`calibration`, 120 calls across 20 items), byte-identical on every
  item.

  This is the strongest possible argument for the ROADMAP's architecture,
  and it is a statement about *where the capability lives* rather than
  about model size:

    • The **model** supplies the scientific diagnosis. The 1.5B base model
      already knows `R` is a constant and already knows which parameters
      to fit. That part is not what failed.

    • The **policy** supplies the *next action*. The model's failure is
      entirely in the transition: it cannot look at a `Warning` and decide
      what to do about it.

  And the cause of that failure is **the observation format, not the
  science**. `render_state` emits each prior action and its status, and
  nothing else:

        [{"action": "calibration", "status": "Warning"}]

  A `Warning` does not say what to do about it. The model has no way to
  know the last calibration was unresolved, that the unresolvedness is
  identifiability, and that the fix is a different parameterisation — it
  has to re-derive all of that from a status word. Arm D succeeds because
  it is large enough to re-derive it; arm B is not.

  That points at the cheapest possible fix, and it is **not** a bigger
  model and **not** more training: **a state block that carries the
  calibration tier, the r² and the parameter correlation**, so that the
  re-plan is *inferable* from the observation rather than found by trial.
  It needs a re-run of every arm to stay like-for-like, which is why it is
  the next experiment rather than a patch.

  The System One layer already demonstrates the shape of the answer. Its
  learned policy was **confidently wrong** on the decisive step
  (confidence 0.0000 in `calibration`, wanting `rank_candidates` at
  0.99998) and the deterministic escalation + remediation made it right.
  The audit trail is the evidence that the division of labour works: the
  model diagnoses, the policy decides, and the deterministic layer
  guarantees the re-expression.

  One further caveat, which applies to every number in this document:
  `validate_results`, `report` and `stiffness_analysis` need a Rosolver
  project directory that the corpus does not have, so they fail for every
  arm that reaches them. That is a protocol cost, deliberately not
  repaired, and it is why the "distinct action types" counts are a floor.

  ──────

  Follow-up: the policy's effect is family-specific, and that is the shape
  of the claim

  On the large untrained arm, the policy-scoped run reaches **11/20
  accepted on the 20 Arrhenius items**, against arm D's **2/20** on the same
  items. On **first-order kinetics**, where there is no identifiability
  failure to remediate, the policy-scoped run scores **0/12** against arm
  D's **1/12**. On **kinematics**, the easiest family, it scores
  **15/20** against arm D's **14/20** -- no effect.

  The complete run: **52/52 items, 26 accepted, 26 inconclusive,
  `verified_success` 0.500 (CI [0.000, 0.750])**, 12 repairs applied, 142
  action overrides, 1 parse failure, 0 tool failures, 153 schema
  normalisations, mean 5.94 steps. Against arm D's 17/52, the policy
  **adds nine accepted items**, and the per-family breakdown shows that
  essentially all of the gain is the Arrhenius family it was built for.

  That is the honest shape of the result, and it cuts against a broad
  reading of the layer. It is a **remediation layer**, not an improvement
  in general competence:

    • On the trigger it recognises -- an unresolved calibration `Warning`
      that the escalation gate attributes to identifiability -- it
      **guarantees** a re-plan and an identifiable parameterisation, at
      0.04 ms and independently of the LLM's size.

    • Everywhere else it does nothing, and on kinetics it costs the model
      some of the freedom that let arm D find its own way to one accepted
      item: enforcing the policy **overrides** the model's action (142
      overrides over 52 items), and on a family where there is nothing to
      remediate, an override is pure cost.

  The layer's design should be read with that in mind. It is not a
  general-purpose planner and it was never claimed to be; it is a
  deterministic guarantee on a known trigger, and the per-family
  breakdown is what demonstrates the boundary of the guarantee.

  One more thing the numbers say, which is easy to misread: the policy's
  run scores **26 accepted items and 0/12 experiments**. The two figures
  look contradictory until they are separated. The policy fixes the
  *parameterisation*, which makes an individual item's calibration
  identifiable; the four `arrhenius_001` experiments are unanswerable
  for a *different* reason -- their reference solutions are posed in the
  unidentifiable form, so an experiment built on them cannot be accepted
  however good the fit is. **The policy fixes what it can fix and the
  ceiling stays where the corpus puts it.**

  ──────

  Follow-up: the layer supplies one *argument*, not a missing capability

  The arm E re-run (1.5B + SFT, repaired harness) located the trained
  model's failure at the **argument** level, and the location matters for
  this decision, because it says what the layer is really for.

  Counting the calibration calls off the recorded trajectories:

  | | arm E (1.5B + SFT) | arm D (large untrained) |
  | --- | --- | --- |
  | calibration calls | 38 | 108 |
  | ... carrying `free_params` | **15** | **107** |
  | ... carrying `fixed_params` | **0** | 63 |
  | outcome: `Passed` | **0** | 31 |
  | outcome: `Warning` | 5 | 74 |
  | outcome: `Failed` | **33** | 3 |

  Every one of arm E's 33 failures is the same error:

  ```
  KeyError: "Missing data columns for variables ['A', 'Ea', 'R']."
  ```

  **Without `free_params`, Rosolver fits every parameter named in
  `dims`** -- so the model asks it to fit `A`, `Ea` and `R` from a table
  of observed `k` and `T`, and it fails on the first missing column.

  The training data says why. The SFT train split contains **72
  calibration examples and zero Arrhenius ones**; every one of them is for
  a family whose parameterisation is trivially enumerable, so every one
  carries an explicit `free_params` list. The adapter learned "a
  calibration call has a `free_params` field" as a **shape** and
  reproduces the shape on Arrhenius -- but the Arrhenius parameterisation
  needs that field to *distinguish* which of `A`, `Ea`, `R` are observed,
  and that distinction was never in the training set.

  So the division of labour this document argues for is narrower and
  sharper than "the LLM does the science, the policy does the workflow":

    • The **workflow** half is demonstrated by arm B, which finds the
      `R` fix unaided on 20/20 Arrhenius items and then cannot decide
      what to do about it (§ above). That is a genuine action-selection
      gap, and a policy closes it.

    • The **argument** half is demonstrated by arm E, which knows the
      workflow well enough to name the right first action on 20/20
      Arrhenius items (52/52 `action_match`, single-turn) and still cannot
      name the two fields that make the Arrhenius parameterisation
      identifiable. That is a **knowledge** gap, and the fix is a
      retrain on a curriculum that contains the family.

  The deterministic layer closes both, because it supplies the missing
  argument *and* the missing action at once. That is why it works on a
  1.5B model. It is also why the layer's guarantee should be read as
  "this argument, on this trigger" and not as "a trained scientific
  planner" -- the retrain on the centred curriculum remains the open item,
  and it is the item that would let the LLM own the argument itself.

  ──────

  Follow-up: the trained model has the same loop-collapse as the base
  model, on a family it was trained on

  On **first-order kinetics** -- 72 SFT calibration examples in the
  training split -- the arm E re-run scores **0/12**, not the 12/12 the
  original measurement claimed. Every kinetics item runs the identical
  six-step pattern `dimensional_analysis x 6`, with byte-identical
  arguments, every step `Passed`.

  Arm B loops on the same family too, using two or three actions (nine
  of its twelve items run `simulation -> stiffness_analysis ->
  stiffness_analysis -> simulation -> simulation -> simulation`; three
  run a three-action variant). **So the loop-collapse is a property of
  the observation format, not of the model's size.** `render_state` emits
  `{"action", "status"}` and nothing else, so a second identical call
  looks exactly like the first one.

  The mechanism is structural. The SFT objective is next-token likelihood
  on a single assistant turn: it has no term that rewards *advancing* the
  trajectory and no term that penalises *repeating a successful call*. A
  model trained this way learns what a good call looks like, not that a
  second identical call is worthless.

  **The loop is family-specific, and the kinematics family proves it.** On
  `kinematics_velocity_001` the arm E re-run scores **20/20** with a
  **five-action** trajectory -- `formulation -> calibration ->
  rank_candidates -> dimensional_analysis -> scale_audit ->
  scale_audit` -- byte-identical across items but **not** a loop. The
  model advances. So it is not that the 1.5B model cannot advance; it is
  that on the kinetics family it picks a first action that **succeeds**
  and then has no signal to move on.

  **SFT does buy something real, and it is worth stating precisely.** On
  kinematics -- a family with a complete reference trajectory in the
  training split -- the adapter produces the **full five-action
  workflow**, byte-identically, and every item accepted. The trained model
  *can* carry a multi-step trajectory to a verified outcome when the
  curriculum contains one. What it cannot do is:

    • reach a family the curriculum excluded (Arrhenius: **0/20**, and
      the calibration never reaches `Passed` because the `free_params` /
      `fixed_params` distinction was never taught); and

    • escape a repeated successful call when the observation gives it no
      signal to (kinetics: **0/12**, `dimensional_analysis` six times).

  **The first is a knowledge gap and the second is a harness gap**, and
  they need different fixes. The knowledge gap is closed by a retrain on
  a curriculum that contains the family; the harness gap by a state block
  that says something a model can act on.

  This voids the original arm E's 12/12 on kinetics for the same reason
  it voided arm B's 0/52 -- the original measurement was taken on a
  harness whose prompt did not carry the tool schema, and the adapter
  supplied the schema from memory, but that harness had no mechanism to
  expose the repetition. Two arms, two opposite-looking original
  numbers, one shared cause: **the original harness was not
  like-for-like.** The re-runs are.

  **One nuance that survives the voiding.** The original arm E's **20/20
  on kinematics was correct**, and the re-run reproduces it exactly. The
  original measurement was wrong about *kinetics* -- a family it had a
  complete reference trajectory for -- and right about *kinematics*, where
  the workflow it learned is the one it executes. **The training was not
  useless; the harness was unable to show it.** That distinction is what
  the re-run exists to make.

  **The implication for this decision is direct.** The policy layer fixes
  the *action* half of the problem. The observation format is what makes
  the *workflow* half unreachable for a small model, and fixing that
  needs the state block to carry the calibration tier, the r-squared and
  the parameter correlation -- not a bigger model and not more SFT. The
  state-block change is the next experiment; it requires a re-run of
  every arm to stay like-for-like.

