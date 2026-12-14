# CLAUDE.md

Guidance for AI coding agents working in this repository. Read the doc for the area you touch:
[CONTRIBUTING](CONTRIBUTING.md), [architecture](docs/ARCHITECTURE.md), [decisions](docs/architecture/DECISIONS.md),
[what is live](docs/IMPLEMENTATION_STATUS.md), [runbook](docs/operations/RUNBOOK.md).

## What this is

`fastapi_assistant` (in `src/`): a LoRA fine-tune of Qwen2.5-Coder-1.5B-Instruct that answers FastAPI questions,
served as a native API (`POST /generate`) and an OpenAI-compatible one (`POST /v1/chat/completions`). Production runs
a quantized GGUF on llama.cpp (CPU) in a Docker image on Cloud Run, behind a Cloudflare Worker that also serves the
React web UI. The README links the live demo. Python 3.10 to 3.12 is supported; the production image uses 3.11.

## Environment

Python 3.12 virtualenv in `.venv/`, made with uv:

```bash
uv venv --seed --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev,train,postgres]" --torch-backend auto
```

(`--torch-backend auto` picks the CUDA build of torch that matches the local NVIDIA driver, or the CPU build when
there is none.) Serving extras (`llamacpp`, `rag`, `serve`) are not in this venv: add them when needed; CI installs
llama-cpp-python from the CPU wheel index named in .github/workflows/eval.yml. Run tools through the venv, not a
global Python.

The JS parts, `web/` and `deploy/cloudflare-worker/`, are separate npm projects with their own `package-lock.json`
(install with `npm ci`). CI uses Node 22; there is no `.nvmrc`. Where `make` is not installed (plain Windows), run
the commands behind the Makefile targets directly, as below.

## Commands

From the repository root:

```bash
.venv/Scripts/python -m pytest                      # whole suite: needs no model, network or database
.venv/Scripts/python -m pytest tests/test_api.py -k <keyword>   # one file or test
.venv/Scripts/python -m ruff check src tests examples
.venv/Scripts/python -m ruff format --check src tests examples  # fix with: ruff format src tests examples
.venv/Scripts/python -m mypy                        # configured to check src/fastapi_assistant only
.venv/Scripts/python -m fastapi_assistant data validate   # dataset schema, code, duplicates, train/eval leakage
.venv/Scripts/python -m fastapi_assistant serve     # also: chat, eval, train, export, rag, db, keys
.venv/Scripts/python -m fastapi_assistant export env model-release.json   # env vars for the pinned release
```

JS (each from its own folder, after `npm ci`): `npm run typecheck`, `npm test` (vitest; `npm test -- <pattern>` to
filter), plus `npm run build` and `npm run dev` (Vite on :5173, proxies the API to localhost:8000) in `web/`. The
Worker needs `web/dist` built before `wrangler dev` or `deploy`. Docs site: `pip install -r requirements/docs.txt`,
then `mkdocs build --strict`. Postgres tests: set `TEST_DATABASE_URL` and run `pytest -m postgres`.

CI enforces, on Python 3.10, 3.11 and 3.12: ruff check and format check, `data validate`, pytest with coverage
(mypy on 3.11 only). Separate jobs: Postgres+pgvector tests, Worker and web typecheck, tests and build, gitleaks over
full history, a container build with a boot-and-ask smoke test, then Trivy. Also Security (pip-audit, npm audit),
CodeQL and Docs (`--strict`). The Eval workflow runs on PRs that touch `model-release.json`, the eval set,
`prompts.py`, `engines/` or `evaluation.py`.

## Architecture in brief

- Entry points: `__main__.py` (argparse CLI, console script `fastapi-assistant`), `api.py` (`create_app` factory:
  routes, middleware, error mapping), `server.py` (runs uvicorn or hypercorn per `HTTP_SERVER`).
- A request: `api.py` middleware (request id, `X-Origin-Secret` check, metrics) -> `auth.py` -> `service.py`
  (`AssistantService`: optional retrieval from `retrieval.py`, token-accurate fit, a slot from `admission.py`, then
  the engine). Both APIs share that one path. See `docs/architecture/REQUEST_LIFECYCLE.md`.
- `engines/`: the `Engine` protocol in `base.py` and three backends, `transformers` (torch + LoRA), `llamacpp`
  (GGUF, production) and `remote` (any OpenAI-compatible server). `storage/` holds the in-memory store, the Postgres
  store and `migrations/*.sql` (shipped as package data).
- `prompts.py` is the only definition of the prompt format; training (`training.py`), eval (`evaluation.py`) and
  serving all call it.
- Config is `config.py` (`Settings`, pydantic-settings, read from env or `.env`, validated once); variable names are
  in `.env.example`. The deployed model is whatever `model-release.json` pins (adapter and GGUF revisions, GGUF
  SHA-256); merging a PR that changes it deploys it (`release.yml`), reverting rolls back.
- Training and release: `kaggle/pipeline.py`, run by `.github/workflows/train.yml`, which opens the release PR.
  Data is in `data/` (`fastapi_qa_train.jsonl`, `fastapi_qa_eval.jsonl`); committed baselines are in `eval/`.
- Edge and UI: `deploy/cloudflare-worker/src` (rate limit, answer cache, origin failover), `web/src`. Other origins
  and observability: `deploy/cloudrun`, `deploy/vm`, `deploy/hf-space`, `deploy/grafana`.

## Conventions

- Ruff: line length 100, rules E, F, I, UP, B, W, target py310 (so no syntax newer than 3.10). LF line endings,
  2-space indent except Python and SQL at 4 (`.editorconfig`). Pre-commit runs ruff on `src tests examples`, file
  hygiene and gitleaks.
- Commits: CONTRIBUTING asks for an imperative, sentence-case subject under about 72 characters, no trailing
  period; recent history also uses `docs:`, `ci:` and `chore(deps):` prefixes and a `(#NN)` suffix. One logical
  change per PR, branched from `main`. Update affected docs and add a line under `Unreleased` in `CHANGELOG.md`.
- Eval integrity, not negotiable: never edit `data/fastapi_qa_eval.jsonl` to raise a score, never hand-edit
  `eval/baseline*.json` or `.md` (only `fastapi-assistant eval` writes them), never train or tune on the eval set,
  and report eval output as the tool printed it. Details in CONTRIBUTING, "Evaluation integrity".
- Changing the `serve` extras or anything they pull in means regenerating the hash-pinned `requirements/serve.txt`
  in the same PR with `make lock` (here: run its `uv pip compile` line from the Makefile; the venv has no uv module).
  A new dependency needs a license entry in `docs/legal/LICENSE_AUDIT.md`.
- Workflows pin every action to a full commit SHA with a `# vX.Y.Z` comment and check out with
  `persist-credentials: false`, except the release job in `train.yml`, which pushes a branch.
- Ordinary tests never load a real model: use `FakeEngine` and the `make_settings` fixture in `tests/conftest.py`.
- Edit the root `CONTRIBUTING.md`, `CHANGELOG.md`, `SECURITY.md` and `MODEL_CARD.md`, not the mirror pages in
  `docs/project/`, which include them.

## Gotchas

- `Settings` reads `.env` from the working directory; tests build it with `_env_file=None` through the fixture, so a
  local `.env` must not leak into a test. `.env`, `outputs/` (LoRA checkpoint, RAG index) and `graphify-out/` are
  gitignored. Secrets come from the environment only (`API_KEY`, `HF_TOKEN`, `DATABASE_URL`, `ORIGIN_SHARED_SECRET`,
  `METRICS_TOKEN`, `REMOTE_API_KEY`, `SENTRY_DSN`); the repo has names, not values.
- `tests/test_postgres.py` drops and recreates the schema of whatever `TEST_DATABASE_URL` points at. Use a throwaway
  database only. Without that variable they skip, so a green local run does not cover Postgres (the curl example
  test also skips on Windows).
- The `torch` extra keeps a low floor (`>=2.2.0`) on purpose: GPU images ship a CUDA torch matched to torchvision,
  and a higher floor makes pip swap in a generic wheel that breaks it (comment in `pyproject.toml`).
- Dependabot ignores `huggingface-hub` majors and `loguru>=0.8` because fastembed pins them; bumping either makes
  the serving lock unresolvable and the image build fail (`.github/dependabot.yml`).
- `prompts.py`, `engines/` and `evaluation.py` changes can fail the eval gate (more than 0.02 below the baseline).
  If the eval set changes, `eval/baseline.json` must change in the same PR or the Eval workflow errors.
- The Dockerfile builds llama.cpp with `GGML_NATIVE=OFF` so an image built on one CPU does not crash on another, and
  the final image has no torch. Production uses hypercorn (HTTP/2) so Cloud Run reports disconnects (ADR-009).
- With neither `API_KEY` nor `DATABASE_URL` set the API accepts every caller (logged as a warning): local only.
  With `ORIGIN_SHARED_SECRET` set, all but `/health`, `/ready` and `/metrics` need the `X-Origin-Secret` header.
- `tests/test_grafana.py` checks every dashboard and alert query against the real metrics registry, so renaming a
  metric in `metrics.py` fails it until `deploy/grafana/` is updated.

## Knowledge graph

`graphify-out/` holds a locally generated graphify knowledge graph of this repository; it is gitignored.

- For architecture questions, read `graphify-out/GRAPH_REPORT.md` (most connected nodes and communities) before
  opening many files. Leave the folder out of searches and edits.
- After changing code, refresh it with `graphify update .` (AST only, no LLM calls).
