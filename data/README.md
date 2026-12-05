# Data Root

- `seeds/` — versioned YAML equation families (committed).
- `public/` — model-visible problems and observations (generated).
- `evaluation/` — ground truth and clean references (generated; evaluation-only).
- `restricted/` — held-out seeds and test answers (generated; never model-visible).
- `raw/` — canonical experiment JSONL and SQLite index (generated).
- `trajectories/`, `curated/`, `releases/` — later sprint outputs.

Regenerate the current corpus:

```bash
PYTHONPATH=src .venv/bin/python -m rsrc.cli generate --all --count 4 --random-seed 42
```
