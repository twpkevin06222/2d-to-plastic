.PHONY: install dev test test-gpu lint fmt models

install:
	uv sync

dev:
	uv run uvicorn img2print.api.app:app --reload --port 8000

test:
	uv run pytest -m "not gpu"

test-gpu:
	uv run pytest -m gpu

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src

fmt:
	uv run ruff check --fix .
	uv run ruff format .

models:
	uv run python scripts/download_models.py
