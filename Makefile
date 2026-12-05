.PHONY: install test lint data run evaluate dataset release stats quality schemas capability clean

install:
	.venv/bin/pip install -e ".[dev]"

test:
	PYTHONPATH=src .venv/bin/python -m pytest -q

lint:
	.venv/bin/ruff check src tests scripts
	.venv/bin/mypy src

schemas:
	PYTHONPATH=src .venv/bin/python -m rsrc.cli schemas export --out schemas

catalog:
	PYTHONPATH=src .venv/bin/python scripts/build_catalog_seeds.py
	PYTHONPATH=src .venv/bin/python scripts/build_scale_seeds.py

data:
	PYTHONPATH=src .venv/bin/python -m rsrc.cli generate --all --count 4 --random-seed 42 --json

run:
	PYTHONPATH=src .venv/bin/python scripts/run_trajectory_batch.py 520

evaluate:
	PYTHONPATH=src .venv/bin/python -m rsrc.cli evaluate --json

dataset:
	PYTHONPATH=src .venv/bin/python -m rsrc.cli dataset build --target all --json

release:
	PYTHONPATH=src .venv/bin/python -m rsrc.cli export --version 0.1.0

stats:
	PYTHONPATH=src .venv/bin/python -m rsrc.cli stats --json

quality:
	PYTHONPATH=src .venv/bin/python -m rsrc.cli quality --dataset data --json

capability:
	PYTHONPATH=src .venv/bin/python -m rsrc.cli capability-matrix --out docs/capability_matrix.md

clean:
	rm -rf data/raw data/public data/evaluation data/restricted data/trajectories data/curated
