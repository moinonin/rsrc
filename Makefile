.PHONY: install test lint data run dataset stats quality schemas clean

install:
	.venv/bin/pip install -e ".[dev]"

test:
	PYTHONPATH=src .venv/bin/python -m pytest -q

lint:
	.venv/bin/ruff check src tests
	.venv/bin/mypy src

schemas:
	PYTHONPATH=src .venv/bin/python -m rsrc.cli schemas export --out schemas

catalog:
	PYTHONPATH=src .venv/bin/python scripts/build_catalog_seeds.py

data:
	PYTHONPATH=src .venv/bin/python -m rsrc.cli generate --all --count 4 --random-seed 42 --json

run:
	PYTHONPATH=src .venv/bin/python -m rsrc.cli run --json

dataset:
	PYTHONPATH=src .venv/bin/python -m rsrc.cli dataset build --target all --json

stats:
	PYTHONPATH=src .venv/bin/python -m rsrc.cli stats --json

quality:
	PYTHONPATH=src .venv/bin/python -m rsrc.cli quality --dataset data --require-trajectories --json

clean:
	rm -rf data/raw data/public data/evaluation data/restricted data/trajectories data/curated
