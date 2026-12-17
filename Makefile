VENV ?= .venv
PY = $(VENV)/bin/python

install:            ## create the virtualenv and install dev dependencies
	python3 -m venv $(VENV) && $(VENV)/bin/pip install -r requirements-dev.txt

test:               ## unit tests (no Ollama needed)
	$(PY) -m pytest

lint:
	$(VENV)/bin/ruff check . && $(VENV)/bin/ruff format --check .

ingest:             ## index data/docs into Chroma (needs Ollama)
	$(PY) -m app.ingestion

run:                ## start the API on http://localhost:8000 (docs on /docs)
	$(VENV)/bin/uvicorn app.api.main:app --reload

eval:               ## evaluate the agent (add MODELS="llama3.2:3b nordline-llama" to compare)
	$(PY) -m eval.run_eval --models $(or $(MODELS),llama3.2:3b)

up:                 ## full stack with Docker Compose
	docker compose up -d --build

.PHONY: install test lint ingest run eval up
