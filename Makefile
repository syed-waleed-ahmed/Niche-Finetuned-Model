# Convenience targets. On Windows without `make`, run the underlying commands
# directly (e.g. `python -m pytest`).
PY ?= python
CLI ?= $(PY) -m fastapi_assistant

.PHONY: help install dev train serve cli eval eval-rag data-validate rag-index lock test lint fmt \
        worker-test web-dev web-build web-test docker-build docker-run compose-up clean

help:
	@echo "Targets:"
	@echo "  install        Install with the serving extras"
	@echo "  dev            Install with dev + training extras"
	@echo "  train          Fine-tune the LoRA adapter (GPU recommended; see kaggle/)"
	@echo "  serve          Run the HTTP API"
	@echo "  cli            Interactive chat"
	@echo "  eval           Score the configured model on the eval set (gated vs eval/baseline.json)"
	@echo "  eval-rag       Score it with retrieved documentation in the prompt (not gated)"
	@echo "  data-validate  Dataset schema/code/duplicate/leakage checks"
	@echo "  rag-index      Build the local documentation index"
	@echo "  lock           Regenerate the hash-pinned locks of the image and of the evaluation container"
	@echo "  test / lint / fmt / worker-test"
	@echo "  web-dev        Run the web UI against a local API (http://localhost:5173)"
	@echo "  web-build      Build the web UI into web/dist (served by the edge Worker)"
	@echo "  web-test       Web UI typecheck + unit tests"
	@echo "  docker-build / docker-run / compose-up"

install:
	$(PY) -m pip install -e ".[serve]"

dev:
	$(PY) -m pip install -e ".[dev,train,postgres]"

train:
	$(CLI) train

serve:
	$(CLI) serve

cli:
	$(CLI) chat

eval:
	$(CLI) eval --report eval/report.json --markdown eval/report.md --baseline eval/baseline.json

eval-rag:
	$(CLI) eval --rag --report eval/report-rag.json --markdown eval/report-rag.md

data-validate:
	$(CLI) data validate

rag-index:
	$(CLI) rag build --target local

lock:
	$(PY) -m uv pip compile pyproject.toml --extra serve --universal --python-version 3.11 \
		--generate-hashes --no-header -o requirements/serve.txt
	$(PY) -m uv pip compile eval/sandbox/requirements.in -c requirements/serve.txt \
		--python-version 3.11 --python-platform linux \
		--generate-hashes --no-header -o eval/sandbox/requirements.txt

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests examples eval/sandbox
	$(PY) -m ruff format --check src tests examples eval/sandbox
	$(PY) -m mypy

fmt:
	$(PY) -m ruff format src tests examples eval/sandbox

worker-test:
	cd deploy/cloudflare-worker && npm ci && npm run typecheck && npm test

web-dev:
	cd web && npm install && npm run dev

web-build:
	cd web && npm ci && npm run build

web-test:
	cd web && npm ci && npm run typecheck && npm test

docker-build:
	docker build -t fastapi-assistant:latest .

docker-run:
	docker run --rm -p 8080:8080 -v hf-cache:/models/hf fastapi-assistant:latest

compose-up:
	docker compose up --build

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage build .cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
