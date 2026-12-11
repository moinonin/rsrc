# RSRC Implementation Plan — At a Glance

**Full runway:** [`.githeri/plans/rsrc.plan.md`](../.githeri/plans/rsrc.plan.md)  
**Sprint guide:** [`SPRINTS.md`](./SPRINTS.md)  
**Specification:** [`RSRC_SPEC.md`](./RSRC_SPEC.md)  
**Roadmap:** [`ROSOLVER_ROADMAP.md`](./ROSOLVER_ROADMAP.md)  
**Production readiness:** [`PRODUCTION_READINESS.md`](./PRODUCTION_READINESS.md)

This page is the human entrypoint. The Githeri plan is the executable runway with stage-level gates; the sprint guide is the team's operating calendar.

---

## Outcome

By `rsrc-v0.1.0`:

- 106 registered equation families across 12 domains.
- 2,000+ reproducible experiments with independent ground truth.
- 500+ Rosolver trajectories and 1,000+ validated tool-use examples.
- 3,000+ SFT examples, 2,000+ policy transitions, 20+ isolated eval families.
- Two trained baselines (Scientific LLM + System One policy) evaluated on unseen families.
- Immutable release with manifest, quality report, and data card.

---

## Phases

| Phase | Sprint | Ship | Gate |
| --- | --- | --- | --- |
| 0 | S0 | Package skeleton, CI, ADRs, configs | `pytest` + CLI help |
| 1 | S1 | **Generation vertical slice:** generation-subset schemas, registry, 5 launch seeds, 20+ experiments | Deterministic rerun identical |
| 2 | S2 | Synthetic scale-out: 106 seeds, 2,000+ experiments, 12 domains | Quality + coverage pass |
| 3 | S3 | Rosolver adapter, 15 actions, 500+ trajectories | Replay + capability matrix |
| 4 | S4 | Evaluator, reward, SFT/policy/eval builders | Leakage + tool-call validity |
| 5 | S5 | Dedup, splits, immutable release | Clean-room hash match |
| 6 | S6 | Scientific LLM + policy baselines | Held-out eval reproducible |

Phases are sequential. A phase starts only after its predecessor gate passes on a clean checkout. Synthetic generation starts in Phase 1: only the contracts needed to generate are built before the first corpus exists; the rest are added as generation requires them.

---

## Critical path

```
Schemas → Seed registry → Ground truth → Observation generation
→ Rosolver adapter → Recorder → Evaluator → Corpus builders
→ Dedup/splits → Release → Training
```

The two items most likely to slip:

1. **Seed content.** 106 families with units, bounds, assumptions, and verified ground truth is content-heavy. Start with the Tier A mechanics/fluids/heat set, then expand.
2. **Independent ground truth for PDEs.** Reference solutions must be produced outside the discovery path, with MMS/GCI evidence. Budget extra time in S2.

---

## Data production rule

Every sprint from S1 onward ships a dataset delta:

| Sprint | Data delta |
| --- | --- |
| S1 | 20 experiments (5 seeds) |
| S2 | +2,000 experiments (106 seeds) |
| S3 | +500 trajectories, +3,000 tool executions |
| S4 | +3,000 SFT, +2,000 transitions, +20 eval families |
| S5 | Frozen `rsrc-v0.1.0` release |
| S6 | Baseline metrics + model cards |

No sprint closes on code alone from S1 onward. A manifest and reproducibility hash are required.

---

## First two weeks

1. Create `pyproject.toml`, package tree, CI, and the six ADRs.
2. Freeze only the generation-subset schema v1.0.0 (seed, experiment, observation, ground truth, SFT, policy, manifest).
3. Implement SymPy validation, unit checks, and fingerprinting.
4. Author `linear_001` and `damped_oscillator_001`.
5. Implement sampling, independent ground truth, and noisy observations.
6. Generate a 20-experiment corpus across five seeds and rerun for byte-identical hashes.
7. Add the public/evaluation/restricted leakage test.
8. Demo `rsrc generate` at the Sprint 1 review.

Commands:

```bash
python -m pytest -q
python -m rsrc.cli seeds validate --all
python -m rsrc.cli generate --seed linear_001 --count 4 --random-seed 42
```

---

## Verification ladder

```bash
# PR
ruff check src tests && mypy src
python -m pytest tests/unit tests/mathematical -q

# Nightly
python -m pytest tests/integration tests/reproducibility -q
python -m rsrc.cli generate --matrix smoke --count 50
python -m rsrc.cli run --input data/raw/smoke.jsonl --backend rosolver

# Release
python -m pytest tests -q
python -m rsrc.cli quality --dataset data/curated --json
python -m rsrc.cli export --version 0.1.0
```

Hard-fail conditions: any unverified accepted record, any leakage incident, any invalid tool call in accepted SFT data, any reproducibility mismatch, duplicate rate above 2%.

---

## Key risks

| Risk | Response |
| --- | --- |
| Ground truth contaminated by discovery | Separate reference implementation; MMS/GCI; evaluator-only access |
| Rosolver capability mismatch | Pin 0.2.0; capability snapshot; contract tests; explicit errors |
| Family leakage | Canonical fingerprints; lineage splits; CI leakage audit |
| Synthetic data too easy | Noise/missing/outlier/confounding ladder; unseen family eval |
| Policy reward hacking | Penalize false acceptance and premature stop; weight sensitivity audit |
| Scope creep into training | Gate S6 on the S5 release |

---

## Definition of done

`rsrc-v0.1.0` ships only when the manifest, quality report, and data card exist; all hard-fail metrics are green; a clean checkout regenerates the release hashes; and both models have reproducible held-out evaluations.
