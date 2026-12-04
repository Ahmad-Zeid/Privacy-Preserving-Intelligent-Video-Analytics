.PHONY: setup check lint format test validate-fixtures

# One-time: create .venv with core + dev deps and install git hooks.
# Add team extras with e.g. `uv sync --extra perception`.
# --inexact keeps the extras you already installed.
setup:
	uv sync --inexact
	uv run pre-commit install

# Run this before every PR. CI runs the same thing.
check: lint test

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest -q

validate-fixtures:
	uv run python -m contracts.validate tracks contracts/fixtures/tracks.sample.jsonl
	uv run python -m contracts.validate ownership contracts/fixtures/ownership.sample.jsonl
	uv run python -m contracts.validate events contracts/fixtures/events.sample.jsonl
