# Project Status

**Updated:** Sprint 1 complete + Sprint 2 first wave: catalog scale-out, corpus extraction, family splits.

## Working today

- Installable `rsrc` package with Pydantic v2 canonical models.
- Seed registry with safe SymPy validation, units, constraints, and fingerprints.
- **30 seed families across 10 domains** — the Sprint 1 launch set plus a
  script-generated first catalog wave (`scripts/build_catalog_seeds.py`).
- End-to-end generator: parameter sampling → independent ground truth → noisy
  observations → canonical record → Parquet + JSONL + SQLite.
- Scenario matrix from `configs/generation.yaml` (`--scenario`, `--matrix`).
- Rosolver adapter over the real `rosolver.mcp.tools` surface, with typed
  capability and execution errors.
- Action planner that turns public seed metadata and observations into Rosolver
  plans without reading ground truth.
- Trajectory runner: `rsrc run` executes plans through Rosolver and records
  replayable events.
- Corpus builders: `rsrc dataset build` emits RSRC-SFT examples and RSRC-POLICY
  transitions (with a versioned reward) from recorded trajectories.
- Family-level train/validation/test splits by equation fingerprint, with
  per-split dataset files and `splits.json`.
- CLI: `seeds list/show/validate`, `generate`, `run`, `dataset build`, `stats`,
  `schemas export`, `quality`.
- Tests: schema, expression safety, ODE reference, determinism, trajectory
  reproducibility, leakage, scenarios, splits, corpus builders, CLI, real
  Rosolver calls.

## Generated artifacts

Current `data/` snapshot:

| Metric | Value |
| --- | --- |
| Seeds | 30 across 10 domains |
| Experiments | 120 |
| Rosolver actions | 552, all Passed |
| Trajectories | 120 JSONL files + manifests |
| SFT examples | 1,464 (train 1,184 / validation 140 / test 140) |
| Policy transitions | 552 (train 448 / validation 52 / test 52) |
| Difficulty | L1 (40), L2 (68), L3 (12) |
| Ground truth | Isolated JSON + clean reference Parquet |
| Quality gate | pass (0 issues) |

```bash
make data      # generate 4 experiments per seed
make run       # execute through Rosolver
make dataset   # build SFT + policy corpora with splits
make stats && make quality
```

## Rosolver actions recorded

| Seed class | Actions |
| --- | --- |
| Explicit law | `check_dimensions`, `formulate`, `calibrate`, `rank_candidates`, `check_scales` |
| ODE system | `check_dimensions` per state, `simulate(ode)`, `verify(stiffness)` |

Every action is dispatched to a real `rosolver.mcp.tools` entry point; unknown
actions raise `CapabilityError` and failed calls stay failures in the record.

## Verify

```bash
make test
make stats
make quality
```

## Not started yet

- Remaining equation families from `SPRINTS.md` §11 (Tier B scale set, 106 total).
- PDE/Stefan simulation plans and `verify(mms|gci|conservation)` trajectories.
- Project ledger, `report` action, replay tooling.
- Evaluation harness and reward calibration (Sprint 4 refinement).
- Dataset release, dedup report, data card (Sprint 5).
- Model training (Sprint 6).

## Next sprint

Finish Sprint 2 scale-out and start Sprint 3 depth:

1. Add the Tier B seeds from `docs/SPRINTS.md` §11 to reach 60+ families.
2. Run the standard scenario matrix over the full catalog (≈ 6 experiments/seed).
3. Add duplicate-family reporting to the quality dashboard.
4. Add PDE/Stefan plans plus MMS/GCI/conservation verification trajectories.
5. Move toward 2,000 experiments, 12 domains, and 500 recorded trajectories.
