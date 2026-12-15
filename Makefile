.PHONY: install db-up migrate run ingest test

install:
	pip install -r requirements-dev.txt

db-up:
	docker compose up -d db

migrate:
	alembic upgrade head

run:
	uvicorn app.main:app --reload

ingest:
	python -m scripts.ingest --limit 200

test:
	pytest
