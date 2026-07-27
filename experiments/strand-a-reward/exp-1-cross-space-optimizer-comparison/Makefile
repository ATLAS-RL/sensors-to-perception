SRC := exp1 scripts tests

.PHONY: all format lint test

all: lint test

format:
	uv run black $(SRC)
	uv run isort $(SRC)

lint:
	uv run black --check $(SRC)
	uv run isort --check-only $(SRC)
	uv run flake8 $(SRC)

test:
	uv run pytest -q
