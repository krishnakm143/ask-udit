.PHONY: install test lint eval run docker graph screenshots

install:
	pip install -e ".[dev]"

test:
	python -m pytest -q

lint:
	ruff check src tests

eval:
	python -m askudit.evaluate

run:
	askudit serve --port 8000

graph:
	askudit graph

docker:
	docker compose up --build

# requires node + playwright (chromium) and a running server on :8077 with ADMIN_TOKEN=devtoken
screenshots:
	node scripts/screenshots.cjs http://localhost:8077
