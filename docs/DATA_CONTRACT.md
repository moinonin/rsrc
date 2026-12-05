# Data Contract

The canonical schema source is `src/rsrc/schemas/models.py` (Pydantic v2). JSON Schema files are exported to `schemas/`.

## Records

| Model | Schema file | Purpose |
| --- | --- | --- |
| `SeedSpec` | `seed.schema.json` | Versioned equation family |
| `ExperimentRecord` | `experiment.schema.json` | Canonical experiment |
| `ObservationRecord` | `observation.schema.json` | Public observation metadata |
| `CandidateEquation` | `candidate.schema.json` | Proposed equation and status |
| `EvaluationReport` | `evaluation.schema.json` | Independent scoring |
| `SFTRecord` | `sft.schema.json` | Instruction example |
| `PolicyTransition` | `policy.schema.json` | State-action-outcome transition |
| `DatasetManifest` | `manifest.schema.json` | Immutable release metadata |

## Splits

Splits are assigned in `src/rsrc/datasets/splits.py`:

1. Seeds are grouped by canonical mathematics fingerprint (family key).
2. Groups are ordered by a stable hash and cut into train/validation/test.
3. Every experiment inherits the split of its seed family; no experiment-level
   randomization is ever used.
4. `data/curated/splits.json` records the by-seed and by-fingerprint mapping;
   every manifest records the split of each included seed.

## Partitions

```
data/public/        # model-visible problems and observations
data/evaluation/    # ground truth and reference solutions
data/restricted/    # held-out seeds and test answers
data/raw/           # canonical records and index
```

## Invariants

1. Public problem records contain no equation, no true parameter value, and no reference solution.
2. Evaluation and restricted data are unreadable from public/training loaders.
3. Every accepted experiment has a unique ID and complete provenance.
4. Every record carries `schema_version`.
5. Unknown fields are rejected.
6. Same seed + config + global seed + versions ⇒ byte-identical records and observations.
7. Split assignment is by equation family and lineage, never by random experiment ID.
8. Trajectory events contain no true parameter values and no references into `data/evaluation/`.

## Versioning

- Schema version: `1.0.0`.
- Generator version: `1.0.0`.
- Seed version: per seed, starting at `1.0.0`.
- Rosolver version: pinned to `0.2.0`.
- Dataset releases are immutable; changes require a new version.

## Export

```bash
PYTHONPATH=src .venv/bin/python -m rsrc.cli schemas export --out schemas
```
