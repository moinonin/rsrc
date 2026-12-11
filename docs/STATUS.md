# Project Status

**Updated:** Sprint 2 complete, Sprint 3 complete, Sprint 4 complete, Sprint 5 complete (rsrc-v0.1.0 exported), Sprint 6 baselines evaluated.

> **Production readiness:** see [`PRODUCTION_READINESS.md`](./PRODUCTION_READINESS.md)
> for the honest done / partial / missing breakdown and the v0.2.0 checklist
> (data regeneration, adapter retrain, Hub publication).

## Working today

- Installable `rsrc` package with Pydantic v2 canonical models, JSON Schema export.
- Seed registry with safe SymPy validation, units, constraints, and fingerprints.
- **103 seed families across 14 domains** — the Sprint 1 launch set, the Tier B
  scale set (`scripts/build_scale_seeds.py`), and PDE families with a new
  `pde` system type (analytic templates + an independent finite-difference
  reference in the ground-truth engine).
- End-to-end generator: parameter sampling → independent ground truth → noisy
  observations → canonical record → Parquet + JSONL + SQLite.
- Scenario matrix from `configs/generation.yaml` (`--scenario`, `--matrix`).
- Rosolver adapter over the real `rosolver.mcp.tools` surface (all 15 actions,
  typed `CapabilityError`/`ExecutionError`).
- Action planner: explicit-law, ODE, and PDE plans — dimensional analysis,
  formulation, model validation, screening, calibration, candidate ranking,
  simulation (incl. grid sweeps), MMS/GCI/conservation verification, scale
  audit, independent validation, and reporting.
- Trajectory runner with a per-run Rosolver `Project` ledger and byte-identical
  replay (`rsrc run --replay <experiment_id>`).
- Evaluator: calibration metrics, parameter recovery vs. independent ground
  truth, extrapolation error, identifiability, decision with explicit reason
  (`rsrc evaluate`).
- Corpus builders: `rsrc dataset build` emits RSRC-SFT, RSRC-POLICY, and
  RSRC-EVAL (isolated holdout families, robustness items) with family/lineage
  splits — the eval partition never enters any training export.
- Immutable release export: `rsrc export --version 0.1.0` writes
  `data/releases/rsrc-v0.1.0` with MANIFEST.json (file hashes, versions,
  leakage audit), QUALITY.md, and DATA_CARD.md; re-export is refused.
- Release quality gate: `rsrc quality --dataset data/releases/rsrc-v0.1.0`
  verifies file hashes, record schemas, tool-call validity, leakage, and dedup.
- Baselines (Sprint 6, CPU-only): rule, majority, and behavior-cloning policy
  models with `python -m rsrc.training.evaluate_policy`; zero-shot scientific
  LLM baseline via Ollama Cloud with `python -m rsrc.training.evaluate`.
- CLI: `seeds`, `generate`, `run [--replay]`, `evaluate`, `dataset build`,
  `export`, `stats`, `quality`, `schemas export`, `capability-matrix`, `llm`.
- Tests: schema, expression safety, ODE + PDE references, determinism, replay,
  leakage (policy state, SFT prompts, eval isolation), reward recomputation,
  evaluator decisions, corpus builders, CLI, real Rosolver calls.

## Generated artifacts (current `data/` snapshot)

| Metric | Value |
| --- | --- |
| Seeds | 103 across 14 domains |
| Experiments | 2,484 (standard scenario matrix) |
| Recorded trajectories | 520 (all families covered) |
| Rosolver actions | 3270, all dispatched to real `rosolver.mcp.tools` |
| Evaluation decisions | 265 accepted / 109 inconclusive / 146 rejected |
| SFT examples | 6500 (train/validation/test by family lineage) |
| Policy transitions | 2622 training + 648 held-out eval transitions |
| Eval items | 942 across 21 isolated holdout families |
| Release | `rsrc-v0.1.0` (MANIFEST + QUALITY.md + DATA_CARD.md) |

## Baseline results (held-out eval families)

| Policy | Action accuracy |
| --- | --- |
| Rule (plan-order) | 0.853395 |
| Behavior cloning (softmax) | 0.648148 |
| Majority | 0.197531 |

Invalid action rate 0.0; discovery success (accepted decisions on held-out
families) 0.574074. See `artifacts/policy/MODEL_CARD.md`.

The zero-shot scientific-LLM baseline is **blocked on Ollama Cloud credits**
(HTTP 402): the harness records the error and reports no fabricated metrics.
Re-run after topping up credits:

```bash
make test
PYTHONPATH=src .venv/bin/python -m rsrc.training.evaluate \
  --model artifacts/sci-llm --dataset data/releases/rsrc-v0.1.0/eval --limit 12
```

LoRA/QLoRA SFT (Sprint 6 task 3) requires TRL/PEFT and a GPU host; the decision
is recorded in `artifacts/sci-llm/MODEL_CARD.md`.

## Rosolver actions recorded

| Seed class | Actions |
| --- | --- |
| Explicit law | `check_dimensions`, `formulate`, `calibrate`, `rank_candidates`, `screen_candidates`, `check_scales`, `report` |
| ODE system | `check_dimensions` per state, `validate_model`, `simulate(ode)`, `verify(stiffness)`, `report` |
| PDE balance | `check_dimensions` per field, `simulate(pde)` + grid sweep, `verify(gci)`, `verify(mms)`, `verify(conservation_pde)`, `check_scales`, `validate_results`, `report` |

Every run records a Rosolver `Project` ledger (dataset + tool runs) under
`data/trajectories/<experiment>/project`; replays rebuild it deterministically.

## Verify

```bash
make test && make lint
make stats && make quality
make capability
PYTHONPATH=src .venv/bin/python -m rsrc.cli quality --dataset data/releases/rsrc-v0.1.0 --json
PYTHONPATH=src .venv/bin/python -m rsrc.cli run --replay <experiment_id>
```

## Not started yet

- Model fine-tuning (Sprint 6 task 3) — blocked on GPU host with TRL/PEFT.
- Zero-shot LLM metrics — blocked on Ollama Cloud credits (402).
- Tier C stretch families (Maxwell, Euler, turbulence models, Hodgkin-Huxley).
- External literature ingestion (deferred by spec; hook points only).

## Next

1. Re-run the LLM baseline once Ollama credits are available; record metrics in
   `artifacts/sci-llm/`.
2. Stand up a GPU host for the LoRA SFT curriculum and re-run the release
   checklist with the trained model card.
3. Consider `claim_audit` trajectories (needs a claims workspace per run).
