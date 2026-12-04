.PHONY: install dev-install lab test lint notebooks notebook-smoke check

install:
	python -m pip install -r requirements.txt
	python -m pip install -e .

dev-install:
	python -m pip install -r requirements-dev.txt
	python -m pip install -e .

lab:
	jupyter lab

test:
	python -m pytest

lint:
	ruff check src tests scripts

notebooks:
	python scripts/validate_notebooks.py

notebook-smoke:
	python scripts/execute_notebooks.py

check: test lint notebooks notebook-smoke

