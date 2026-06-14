.PHONY: help install dev lint type test smoke docker clean

help:
	@echo "targets: install dev lint type test smoke docker clean"

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

lint:
	ruff check .
	isort --check-only .
	black --check .

type:
	python -m mypy

test:
	python -m pytest

smoke:
	osteotwin evaluate --config configs/experiment/_smoke.yaml

docker:
	docker build -t osteotwin .

clean:
	rm -rf runs build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache
