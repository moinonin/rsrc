# RSRC / rosolo — Production Readiness Review

**Date:** 2026-12-11
**Scope:** the whole repository as it stands, not the plans.
**Method:** every document read, every module counted, the gates re-run,
and every numeric claim in the plans checked against the artifacts on disk.

This is a *grading* document. It says what is done, what is cosmetic, and
what will break the first time a user, a reviewer, or a repository depends
on it. The checklist in §6 is the actionable half.

---

## 1. What was measured

| Evidence | Value |
| --- | --- |
| Python source (`src/rsrc`) | 50 modules, ~9,200 lines |
| Scripts | 31 Python modules + 8 shell runners |
| Tests collected | ~227 (unit 201, integration 8, leakage 5, mathematical 9, reproducibility 4) |
| Registered seed families | **103** across **14** domains |
| Generated experiments | **2,484** (103 seeds), **520** with a recorded trajectory |
| Curated corpora | SFT 6,500 · policy 2,622 · eval 942 |
| **Train** splits actually used | SFT **1,184** (tool-selection subset **448**) · policy **96** |
| Release | `data/releases/rsrc-v0.1.0` — 4 shards, 11 hashed files, manifests, data card, quality report |
| Adapter actions | **18** (17 Rosolver tools + `stop`) |
| Solver-selection study | `docs/SOLVER_SELECTION.md`, `scripts/solver_selection_probe.py` (11 cases) |
| Runtime Rosolver | 0.6.0 (editable / git pin) |

---

## 2. Done — verified, not claimed

These are backed by artifacts or a gate that exits non-zero on drift.

| Area | State | Evidence |
| --- | --- | --- |
| Canonical schemas (Pydantic v2) + JSON Schema export | ✅ | `schemas/`, `test_schemas.py` |
| Seed registry with SymPy validation, units, fingerprints | ✅ | `test_registry.py`, 103 seeds load |
| Deterministic generator (RNG derived from seed+config hash) | ✅ | `test_determinism.py` byte-identical rerun |
| Observation engine (Gaussian, heteroscedastic, missing, outliers) | ✅ | `observations/generator.py`, per-observation metadata |
| Independent ground truth (analytic + numerical reference) | ✅ | `ground_truth/engine.py`, PDE finite-difference cross-check |
| Rosolver adapter over the real MCP surface | ✅ | 18 actions, `CapabilityError`, envelope normalisation |
| Execution runner with ledger + replay | ✅ | `execution/runner.py`, 520 trajectories |
| Corpus builders (SFT / policy / eval) and family-disjoint splits | ✅ | 6,500 / 2,622 / 942, leakage audit 0 |
| Immutable release export with hashes + refusal to overwrite | ✅ | `datasets/release.py`, `ReleaseError` |
| Evaluator with tool-call validity, formulation, dimensional checks | ✅ | `evaluation/evaluator.py` |
| Baselines: zero-shot hosted LLM, behaviour-cloning, rule policy | ✅ | `artifacts/sci-llm`, `artifacts/policy` model cards |
| System One fast policy (MLP + escalation gate) | ✅ | `training/system_one.py`, `artifacts/system_one` |
| LoRA SFT trainer with optional GRG/SGO penalty | ✅ | `scripts/sft_grg_rsrc.py`, `--lambda-sgo` |
| Section 1 arm programme (5 arms, 52-item benchmark) | ✅ | `docs/SECTION1_ADAPTER_NOTES.md` §13.6 |
| Decision rule + claim verifier + completion gate | ✅ | `apply_decision_rule.py`, `verify_section1_claims.py`, `section1_gate.py` |
| **Solver selection** (structural PSA + ODE stiffness) | ✅ new | `SOLVER_SELECTION.md`, probe exit 0, 16 tests |
| **Resolver install ownership** (probe / pip argv / CLI) | ✅ new | `adapters/solvers.py`, `rsrc solvers list\|probe\|install\|select` |
| Rosolver pin consistency guard | ✅ new | `test_the_rosolver_pin_agrees_across_pyproject_and_requirements` |

**Measured scientific result.** Training buys the curriculum and nothing
else: arm B (base) 0/52, arm E (SFT) 20/52, arm D (larger base) 17/52,
D+System One 26/52. The 1.5B SFT model beats a much larger untrained model
*inside its curriculum* and collapses outside it. That is a real, defensible
finding and it is recorded honestly, including the void 32/52 number.

---

## 3. Partial — present, but not production-grade

| Area | What exists | What is missing |
| --- | --- | --- |
| Agent loop | Harness with tool schema, reply format, System One hook | `render_state` emits only `{"action","status"}` — the agent cannot see classification, calibration tier, r² or correlation |
| Training data | 6,500 SFT / 2,622 policy records | Train split is **1,184 SFT / 96 policy** after family-disjoint splitting; the policy split is too small to train on |
| Holdout | 52 policy items | Only **12 distinct experiments / 3 seed families** → CIs span `[0,1]` |
| Model card | Written, hub-ready YAML | Metrics section is vague; no training-data hash, no eval table, no adapter commit |
| Solver selection | Registry + probe + dispatch | Licensing (`pip` only) and no unified selector across the two paths |
| Capability matrix | Generated | Says "10 of 15 actions" — stale against 18 |
| CI | Lint, type, test, smoke corpus | Pinned `rosolver==0.2.0` (now fixed); `ruff check scripts` is red (110 errors); no coverage gate; no solver-extras job |
| Reproducibility | Seed + config hash + file hashes | No end-to-end "clean-room" script that rebuilds the release and diffs hashes |

---

## 4. Not done — the blockers to calling this state of the art

### 4.1 The five MUST TODOs (§13.5.1) — all still open

1. **State block.** Without calibration tier / r² / correlation in the
   observation, every arm is blind to identifiability. This is the shared
   cause of three of the four arm failures.
2. **Arm B `chat` control.** The `cue` vs `chat` gap is the last
   two-variable comparison.
3. **Arm 2 (SFT + GRG, λ=0.1).** Without it the programme cannot attribute
   *any* effect to GRG.
4. **Seed-disjoint holdout** built from the 520 trajectories, rescoring
   every arm. Current holdout cannot support a production claim.
5. **Retrain on the centred-Arrhenius curriculum.** The train split has
   **zero** Arrhenius items; shipping a model that needs a deterministic
   patch is shipping the patch.

### 4.2 Data and model provenance

- The corpus was generated and evaluated on **Rosolver 0.2.0**. The code now
  needs 0.6.0. The release is therefore not reproducible with the current
  dependency — regeneration is mandatory, not optional.
- The adapter was trained before the curriculum fix and before the solver
  actions existed.
- No Hugging Face upload path exists at all: no push script, no dataset
  card repo, no `HF_TOKEN` in CI, no organisation/tag decisions.

### 4.3 Repository hygiene expected of a public tool

- No `LICENSE` file at the root (the adapter card says Apache-2.0; the repo
  itself says nothing).
- No root `README.md`.
- No coverage gate and no published coverage number.
- `.githeri/specs/rsrc.spec.yaml` still says Rosolver 0.2.0 and 15 tools.

---

## 5. Documentation drift (fix in one pass)

| Document | Says | Reality |
| --- | --- | --- |
| `docs/RSRC_PLAN.md` | 106 families, 12 domains | 103 families, 14 domains |
| `docs/SPRINTS.md` | 106 families; 15 actions | 103; 18 actions |
| `docs/STATUS.md` | "all 15 actions" | 18 actions |
| `docs/capability_matrix.md` | "10 of 15" | 10 of 18 |
| `data/releases/rsrc-v0.1.0/DATA_CARD.md` | "10 of 15 actions" | 10 of 18 |
| `.githeri/specs/rsrc.spec.yaml` | `rosolver 0.2.0`, 15 tools | 0.6.0, 17 tools |
| `artifacts/sft_full_pure/final_adapter/README.md` | 448 items, no eval numbers | still true of the *old* adapter; will be false after retrain |

`docs/SOLVER_SELECTION.md` and §13.5.1 are current and should be the model
for how the others are written.

---

## 6. Production checklist

Nothing below P0 ships without it. Each item has a command or a gate so
"done" is not a judgement call.

### Execution order (do not read the labels alphabetically)

| Step | Section | Why this position |
| --- | --- | --- |
| 1 | **P0** | Cheap, no data dependency, unblocks CI |
| 2 | **P1a** (code) | The state block and the centred curriculum are *input-format* changes; they must land before generation or the new corpus is built with the old format |
| 3 | **P2** | Regenerates every corpus artifact on Rosolver 0.6.0 |
| 4 | **P1b** (runs) | Every arm re-run measures the *new* corpus; running earlier measures stale data |
| 5 | **P3** | Needs final data + harness |
| 6 | **P4** | Nothing depends on it |

Four sequencing rules:

1. **Never regenerate before P1a.** `render_state` and the curriculum patch
   change the prompts; regenerating first means regenerating twice.
2. **Never re-run arms before P2.** The current corpus is 0.2.0 and the code
   is 0.6.0; a re-run on stale data is void on arrival.
3. **The seed-disjoint holdout split rule can be built during P2** — it is a
   split rule, not a measurement, so it does not wait for P1b.
4. **P3 waits for P1b.** Training on a corpus or harness that is about to
   change wastes a multi-hour run.

### P0 — make the repo correct and buildable (days)

- [x] Fix the integration test that hardcoded `0.2.0`
  (`tests/integration/test_rosolver_adapter.py`).
- [x] Pin Rosolver to the same git commit in `pyproject.toml`,
  `requirements.txt` and CI (`.github/workflows/ci.yml`).
- [ ] Add `LICENSE` (Apache-2.0, matching the adapter card).
- [ ] Add root `README.md`: what RSRC is, the two-path architecture,
  3-command quickstart, links to spec/sprints/solver selection.
- [ ] Add a coverage gate (`.venv/bin/pytest --cov=rsrc --cov-fail-under=…`)
  and publish the number. Start at the current value, ratchet only upward.
- [ ] **Fix the lint gate.** `ruff check src tests` is clean, but
  `ruff check scripts` reports **110** errors (80 auto-fixable), and
  `make lint` checks all three. The advertised lint gate has been red.
- [ ] Run the full suite green once:
  `PYTHONPATH=src .venv/bin/pytest tests -q`.

### P1a — close the measurement defects in code (before P2)

- [ ] `render_state`: add a structured state block per step —
  `problem_class`, suggested solvers, `calibration_tier`, `r2`,
  `parameter_correlation`, last error. Update `scripts/rsrc_agent_harness.py`
  and the corpus prompt builder together so train and eval stay identical.
- [ ] Patch the `arrhenius_001` curriculum with temperature centring
  (`T_ref`, `k_ref`) so the corpus teaches the reparameterised form.
- [ ] Confirm the state block appears in a regenerated sample **before**
  committing to a full generation run.

### P1b — close the measurement defects (after P2, on the new corpus)

- [ ] Re-run **every** arm on the new state block; archive the old artifacts
  (never delete — the benchmark is resumable).
- [ ] Arm B `chat` control, 52 items.
- [ ] Arm 2 = SFT + GRG (λ=0.1), identical seed/config as arm 1.
- [ ] Build the seed-disjoint holdout (≥12 families, ≥120 items), rescore
  all arms, report Wilson intervals.
- [ ] Show the retrained model writes `k = k_ref·exp[−B(1/T − 1/T_ref)]`
  with **no** deterministic patch.

### P2 — regenerate the corpus on Rosolver 0.6.0 (the requested work)

The order matters; each step's output feeds the next.

```bash
# 0. freeze the old release so it is never overwritten
#    (release export already refuses to overwrite)
# 1. regenerate experiments deterministically
PYTHONPATH=src .venv/bin/python -m rsrc.cli generate \
  --all --count 24 --random-seed 42 --json
# 2. re-run trajectories against the new adapter surface
PYTHONPATH=src .venv/bin/python scripts/run_trajectory_batch.py 520
# 3. rebuild curated corpora + family-disjoint splits
PYTHONPATH=src .venv/bin/python -m rsrc.cli dataset build --target all --json
# 4. quality gate (must pass)
PYTHONPATH=src .venv/bin/python -m rsrc.cli quality \
  --dataset data --require-trajectories --json
# 5. export the immutable release
PYTHONPATH=src .venv/bin/python -m rsrc.cli export --version 0.2.0
```

- [ ] Verify the new manifest records `rosolver_version: 0.6.0` and that
  seed fingerprints are unchanged where seeds were not edited.
- [ ] **Rebalance the splits before step 4**: policy train is 96 records.
  Either raise trajectory count per family (target ≥1,000 train
  transitions) or stop claiming "2,000+ policy transitions" for training.
- [ ] Re-run `scripts/verify_section1_claims.py` and
  `scripts/section1_gate.py` against the new artifacts.

### P3 — retrain, evaluate, publish (the deliverable)

```bash
# arm 1: plain SFT on the regenerated corpus, centred curriculum
PYTHONPATH=src .venv/bin/python scripts/sft_grg_rsrc.py \
  --model-id Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --train-file data/curated/sft.train.jsonl \
  --val-file data/curated/sft.validation.jsonl \
  --task-types tool_selection --prompt-format chat \
  --epochs 3 --lr 2e-4 --lora-r 16 --lora-alpha 32 \
  --device auto --output-dir artifacts/sft_v02

# arm 2: same run + GRG penalty (λ=0.1, pure dual-cosine)
PYTHONPATH=src .venv/bin/python scripts/sft_grg_rsrc.py \
  ... --lambda-sgo 0.1 --sgo-variant pure --output-dir artifacts/sft_grg_v02
```

- [ ] Score both adapters on the new seed-disjoint holdout.
- [ ] Score base, arm 1, arm 2, larger-base, and System One on the same
  held-out items; report point estimate **and** Wilson CI.
- [ ] Write the model card from the artifacts, not from memory: base model,
  train file hash, item counts per task type, hyperparameters, eval table,
  limitations (loop collapse, family-specificity).
- [x] Add `scripts/push_adapter_to_hub.py` (dry-run verified, refuses a
  non-adapter directory, fails closed without `HF_TOKEN`, uploads only the
  three PEFT files).
  - `huggingface_hub.HfApi().create_repo(...)` then `upload_folder`
    with `allow_patterns=[adapter_config.json, adapter_model.safetensors,
    README.md]`;
  - refuses to run without `HF_TOKEN`;
  - prints the resolved repo id and the commit sha;
  - **never** uploads `*.pt` full checkpoints or `data/`.
- [ ] Add `scripts/push_dataset_to_hub.py` for `rsrc-v0.2.0` (dataset card,
  manifest, JSONL shards; no raw restricted data).
- [ ] Tag the git commit that produced the published adapter
  (`git tag rsrc-v0.2.0`) so the card can cite it.

### P4 — state-of-the-art polish (after the above is green)

- [ ] **Doc drift sweep** (§5) — one commit, mechanical.
- [ ] **Agent-driven solver dispatch**: surface `classify_problem` output in
  the state block, then let the agent call `rsrc solvers select`. This is
  the whole point of the solver-selection work and it is currently
  invisible to the model.
- [ ] **Licence-aware install**: record the licence of each backend and
  warn on non-permissive ones (SCIP/Ipopt) before `--yes`.
- [ ] **Clean-room reproduction**: a script that rebuilds
  `rsrc-v0.2.0` from seeds + hashes and diffs; wire it into CI.
- [ ] **Solver extras CI job**: `pip install -e ".[dev,solvers]"` and run
  `scripts/solver_selection_probe.py`.
- [ ] **Held-out generalisation**: at least one family the model has never
  seen and that is *not* covered by the deterministic planner, to measure
  the real ceiling.
- [ ] **Failure taxonomy**: classify every failed item (schema error, wrong
  tool, wrong science, loop) and report the distribution — a single
  accuracy number hides the mechanism.

---

## 7. Definition of done (v0.2.0)

The release is production-grade when, on a clean checkout:

1. `pytest tests` is green and coverage is published.
2. `python -m rsrc.cli export --version 0.2.0` reproduces a release whose
   `MANIFEST.json` records Rosolver 0.6.0 and whose hashes match a
   clean-room rebuild.
3. Every arm has been re-run on the state-block harness and every claim in
   the docs is generated by `verify_section1_claims.py`.
4. The adapter is on the Hub with a card generated from the artifacts, a
   training-data hash, and an eval table with confidence intervals.
5. `rsrc solvers select` is reachable from the agent loop, so solver choice
   is a decision the model makes and the ledger records — not a constant.

Until (1)–(5) hold, the correct description of this repository is
**a rigorous research program with a release-shaped corpus**, not a
production scientific tool. The research half is genuinely strong; the
product half is one regeneration and one retrain away.

---

## 8. Verification log — 2026-12-11

| Gate | Result |
| --- | --- |
| `pytest tests` (unit + integration + leakage + mathematical + reproducibility) | **227 passed, 0 failed** |
| `scripts/section1_gate.py` | exit 0 (5/5 checks) |
| `scripts/verify_section1_claims.py` | exit 0 |
| `scripts/solver_selection_probe.py` | exit 0 (11 cases) |
| `ruff check src tests` | clean |
| `ruff check scripts` | **110 errors** (pre-existing; see P0) |
| `mypy src` | clean (50 files) |
| `rsrc solvers select <lp.yaml>` | `install_required → highspy>=1.7`, exit 1 (correct) |
| `scripts/push_adapter_to_hub.py --dry-run` | exit 0; rejects `data/` with exit 2 |

Changes made in this review (not committed): fixed the `0.2.0` assertion in
`tests/integration/test_rosolver_adapter.py`, pinned Rosolver in CI, added
`scripts/push_adapter_to_hub.py`, added this document, and linked it from
`docs/STATUS.md` and `docs/RSRC_PLAN.md`.

