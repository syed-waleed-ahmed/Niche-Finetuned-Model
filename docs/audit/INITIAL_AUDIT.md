---
description: "Record of the audit of 2026-11-13, before the hardening release: inventory, checks, live baseline and findings F-01 to F-21 with evidence."
---

# Initial audit

This is the record of an audit made on 2026-11-13, before the hardening release. It
describes the repository and the live service on that day, when the live model was the base
TinyLlama. Both have changed since:

- the status of each finding: [security
  audit](../security/SECURITY_AUDIT.md#findings-of-the-initial-audit);
- what is live: [implementation status](../IMPLEMENTATION_STATUS.md);
- what was checked after the fixes: [final verification](FINAL_VERIFICATION.md).

| | |
| --- | --- |
| Date | 2026-11-13 |
| Commit | `155e580` (`main`), plus the uncommitted changes on `feat/production-hardening` |
| Live deployment | Cloud Run revision built from `684a10d`, edge Worker version `8ec9a2fc` |

## Method

Every finding names the command or the code path that produced it. Nothing was concluded
from documentation alone.

| Level | Meaning |
| --- | --- |
| P0 | Exploitable now, or data or secrets exposed. Fix before anything else. |
| P1 | Risk for correctness in production, abuse or cost. Fix in the hardening pass. |
| P2 | Gap in operation, maintenance or the supply chain. Fix or schedule. |
| P3 | Hygiene or documentation. Fix when convenient, or accept with a reason. |

## Repository inventory

151 tracked files in total.

| Area | Path | Size |
| --- | --- | --- |
| Python package | `src/fastapi_assistant/` | 32 modules, 4,895 lines |
| Python tests | `tests/` | 15 files, 1,625 lines |
| Edge Worker (TypeScript) | `deploy/cloudflare-worker/` | 9 source files, 55 tests |
| Web UI (React and Vite) | `web/` | 46 tests |
| TypeScript in total (Worker and web source) | | 3,251 lines |
| Deployment targets | `deploy/cloudrun`, `deploy/gcp`, `deploy/hf-space`, `deploy/vm`, `deploy/grafana` | |
| Training on Kaggle | `kaggle/` | |
| Data | `data/fastapi_qa_train.jsonl`, `data/fastapi_qa_eval.jsonl` | 351 and 108 rows |
| Evaluation baseline | `eval/baseline.json` | Composite 0.410 |
| Workflows | `ci`, `release`, `eval`, `train`, `uptime`, `codeql`, and Dependabot | 6 |
| Generated output | `graphify-out/`, tracked on purpose since `788c9e0` | 658 KB |

## Baseline checks

| Check | Command or source | Result |
| --- | --- | --- |
| Python tests with coverage | `python -m pytest --cov` | 93 passed, 2 skipped (Postgres only, run in CI), line coverage 79% |
| Lint | `ruff check src tests` | Clean |
| Format | `ruff format --check src tests` | 47 files clean |
| Types | `mypy src/fastapi_assistant --ignore-missing-imports` | 29 errors in 8 files (F-08), not run in CI |
| Worker | `npm run typecheck && npm test` | Types clean, 55 passed |
| Web UI | `npm run typecheck && npm test` | Types clean, 46 passed |
| Python dependencies | `pip-audit -r requirements/serve.txt` | 1 advisory: `diskcache` 5.6.3, PYSEC-2026-2447, no fixed version (F-09) |
| npm dependencies (Worker and web UI, production and development) | `npm audit` | 0 vulnerabilities |
| Secrets, full git history | gitleaks in CI with `fetch-depth: 0` | Passing on `155e580` |
| Static analysis | CodeQL | Passing, two open alerts for intended behaviour (F-15) |
| Container scan | Trivy in Release | Gate passing on `684a10d` (CRITICAL only). 13 HIGH, MEDIUM and LOW alerts open (F-20), and 1 false secret alert (F-21) |
| CI on `main` after the Dependabot updates | `gh run list` | Success on `155e580` |

Gaps in coverage: `storage/postgres.py` 0% locally (covered by the Postgres job in CI),
`cli.py` 0%, `__main__.py` 40%, `hub.py` 58%, `retrieval.py` 61%. The torch and llama.cpp
engines are excluded, because they need model weights.

## Live deployment baseline

A scripted end-to-end check against the public edge passed 15 of 15. It reads the API key
from a private file and never prints it.

| Check | Result |
| --- | --- |
| `GET /` (web UI) | 200, `text/html` |
| `GET /health` through the edge | 200, `model_loaded: true`, backend `llamacpp`, 683 ms |
| `GET /metrics` through the edge | 404 |
| `POST /generate` without a key | 401 from the edge |
| `POST /generate` with an invalid key | 401 from the origin |
| `POST /generate` at Cloud Run without the secret of the edge | 403 |
| `GET /metrics` at Cloud Run without a token | 401 |
| `POST /generate` with a valid key, 64 tokens | 200, 8.6 s (first call), 6.3 s (repeat) |
| Validation error | 422 |
| CORS preflight | 200, `access-control-allow-origin: *` |
| Native SSE stream | 200, 65 events with the done event, first token after 298 ms, 6.8 s in total |
| OpenAI SDK `models.list` | `["fastapi-assistant"]` |
| OpenAI SDK chat completion, 64 tokens | 7.3 s, `finish_reason: length` |
| OpenAI SDK streaming, 48 tokens | 48 chunks, first token after 1.06 s, 5.5 s in total |

One request generated about 8 to 10 tokens per second on Cloud Run (2 vCPU, Q4_K_M). These
figures are for single requests. What may be said about capacity is in the [capacity
statement](#capacity-statement).

## Findings

The column Action says what the hardening pass was to do. BLOCKED means: only the repository
owner could provide what was missing.

### P0

None found. Verified in particular:

- the origin refuses direct traffic without the secret of the edge (`hmac.compare_digest`,
  403);
- the origin refuses invalid keys;
- `/metrics` needs a token;
- no secret is in tracked files or in the git history (gitleaks, full history);
- clients get fixed error messages, not stack traces.

### P1

| ID | Finding | Evidence and cause | Action |
| --- | --- | --- | --- |
| F-01 | Token-dense input below the character limit gives a 500 | A prompt of 5,800 characters of hex tokens at `/v1/chat/completions` and a question of 3,990 characters at `/generate` gave `500 Generation failed`. Streaming gave a 200 and then a `server_error` event. The only guard was `max_input_chars = 6000`, while the context has 2,048 tokens and llama.cpp raises `ValueError` beyond it. Plain English is caught by the character check (a conversation of 15,900 characters got a 400). Code, identifiers and non-Latin scripts have one to two characters per token. The errors raised the 5xx rate that alerts watch, and wasted a slot. | Count the tokens before generating, answer `400 context_length_exceeded`, and lower `max_tokens` to the room left |
| F-02 | Request bodies have no limit at the edge and the origin | A JSON body of 2 MB was accepted end to end and answered with 200. The Worker read the body without a cap (`index.ts:174`; Cloudflare's own limit is 100 MB), and FastAPI parses a body before it checks the key. The edge checked only that a key was present, so any invented key was enough. | 413 above 64 KiB, at the edge (declared length and a count of the stream) and at the origin (before parsing) |
| F-03 | No rate limiting is active | No `X-RateLimit-*` headers, and `X-Cache: BYPASS`: both needed Upstash, which was not configured. Only `maxScale: 2` and the queue of the origin bounded the volume. Billing was enabled, and the budget alert does not cap. | A limiter in the memory of each isolate when Upstash is absent, which is weaker but never off. Upstash itself: BLOCKED |
| F-04 | The live model is the base TinyLlama, not the fine-tune | `FINETUNED_WEIGHTS=false`, `MODEL_VERSION=base-tinyllama-q4km`. Asked for a path parameter, it claimed a "`path` argument in the `Path` class", which is wrong. No training run had happened. The central claim of the project was not yet true in production. | BLOCKED: Kaggle and Hugging Face tokens. The pipeline (`train.yml`, `eval.yml`, `model-release.json`) was ready. |
| F-20 | The image has HIGH CVEs with fixes | Code scanning alerts #7 to #19. HIGH: `zlib1g` (#7, #8), `wheel` 0.45.1 (#19) and `jaraco.context` 5.3.0 (#10), both inside setuptools. MEDIUM and LOW: `pip` 24.0 (#11 to #16), `setuptools` 79.0.1 (#17, #18). The gate failed on CRITICAL only, the packaging tools came with `python:3.11-slim`, and Debian updates were not applied. | Apply Debian updates, remove pip, setuptools and wheel, and fail the release on HIGH (unfixed issues ignored) |
| F-21 | A false secret alert on the documentation index | Alert #20 (`jwt-token`) at `/models/rag_index/chunks.jsonl:1383`. FastAPI's security tutorial contains an example JWT. | Skip that directory in the scan, with the reason next to the setting. It holds only text. |

### P2

| ID | Finding | Evidence and cause | Action |
| --- | --- | --- | --- |
| F-05 | 5xx on `/v1/*` is labelled `invalid_request_error` | The response of F-01. `http_error` gave that label to every status except 401, 403 and 404. | 5xx to `server_error`, 429 and 503 to `overloaded`, other 4xx to `invalid_request_error` |
| F-06 | Cold starts download the GGUF of 0.7 GB from Hugging Face | `BAKE_MODEL=false` by default, and Release does not set it. So Hugging Face has to be available at run time. The download was pinned to a commit (`GGUF_REVISION`), but its hash was not checked. | Record the SHA-256 in `model-release.json` and check it at the load. Weights in the image would exceed the free 0.5 GB of Artifact Registry, a small recurring charge, so this was left to the owner. |
| F-07 | No browser security headers, and a header of the origin leaks | `_headers` set only `Cache-Control`. API responses had no `X-Content-Type-Options`. Clients got `x-cloud-trace-context`. | CSP, `X-Content-Type-Options`, `Referrer-Policy` and `frame-ancestors` for the web UI; `nosniff` and `no-store` on API responses; remove the trace header at the edge |
| F-08 | Types are not checked in CI | 29 mypy errors, none of them a confirmed bug: optional attributes that are filled at the load, `Literal` narrowing, a module-level `__getattr__`, and a retriever that is `None` only when retrieval is off | Type them, and add mypy to CI |
| F-09 | No dependency audit in CI | Trivy scanned the image and Dependabot opened pull requests, but nothing failed a pull request on a vulnerable dependency. `diskcache` 5.6.3 (PYSEC-2026-2447, unsafe deserialisation, no fix) comes with llama-cpp-python for `LlamaDiskCache`. The service never creates a disk cache, so the code is not reached. | A workflow with `pip-audit`, `npm audit` and dependency review. Accept `diskcache` with a documented exception. |
| F-10 | The edge is deployed by hand | Release skipped `deploy-edge`: no `CLOUDFLARE_ACCOUNT_ID`, no `CLOUDFLARE_API_TOKEN`. The live Worker came from a workstation and could differ from `main`. | BLOCKED: an API token of the owner. Workflow and `EDGE_ORIGINS` were in place. |
| F-11 | Only one origin is live | `EDGE_ORIGINS` listed only Cloud Run. The Hugging Face Space and the VM existed as configuration, and failover had never run in production. | Optional. The Space needed a Hugging Face token (BLOCKED). Document the limit. |
| F-12 | A dead origin costs every request the full timeout | `forwardWithFailover` asked the origins in order, each for up to `ORIGIN_TIMEOUT_MS` (60 s), without a memory of failures. When all failed, the edge answered 502 even after a timeout. | A circuit breaker in each isolate, and 504 when the last failure was a timeout |
| F-13 | Queue wait and time to first token are not measured | `metrics.py` had no histogram for the two numbers that explain latency under load. | Add `queue_wait_seconds` and `time_to_first_token_seconds` |
| F-14 | Governance files are missing | CONTRIBUTING, CODE_OF_CONDUCT, SECURITY, CHANGELOG, CITATION, MODEL_CARD, issue and pull request templates, `.editorconfig`, pre-commit | Write them |

### P3

All five were accepted.

| ID | Finding | Reason |
| --- | --- | --- |
| F-15 | Two open CodeQL alerts: #1 `py/clear-text-logging-sensitive-data` at `__main__.py:317`, and #2 `py/weak-sensitive-data-hashing` at `storage/base.py:25` | #1: `keys create` prints a new key once to the terminal of the operator, and the server never logs it. #2: API keys are 256-bit random values, not passwords. Guessing them is infeasible, and a slow hash would delay every request. Only the owner can dismiss the alerts. |
| F-16 | `/health` and `/ready` are public and show the backend and the model version | Little information, useful for monitoring |
| F-17 | Old entry points: `main.py`, `inference.py`, `cli.py` | Kept for compatibility (`cli.py` is behind `python -m fastapi_assistant chat`) |
| F-18 | CORS allows any origin | Authentication is a header, never a cookie, so this allows no cross-site request forgery. |
| F-19 | `graphify-out/` (658 KB of generated files) is tracked | A choice made in `788c9e0`. It is not part of the Docker build context. |

## Strengths confirmed

The hardening pass must not weaken these.

| Area | Strength |
| --- | --- |
| Supply chain | Serving lock with hashes (`pip wheel --require-hashes`); third-party GitHub Actions pinned to commit SHAs |
| Container | User without root rights (uid 10001); images for two architectures, scanned by Trivy |
| Deployment and secrets | Deployment without keys through Workload Identity Federation; secrets in Secret Manager; `maxScale` capped at 2; a budget alert |
| Requests and keys | Admission control with a limit on running and waiting requests (429 with `Retry-After`, 503 when the wait is over); API keys stored as SHA-256; fixed error messages |
| Model and evaluation | Model revisions pinned in `model-release.json`; an evaluation gate against a committed baseline |

## Capacity statement

No load test has been run against the public deployment, and none will be run without
control. The only measurements are of single requests:

- about 8 to 10 tokens per second;
- one generation at a time per instance (`MAX_CONCURRENCY=1`);
- at most 2 instances.

Until a controlled test says otherwise, the documented capacity is therefore "about two
concurrent generations, with further requests queued up to `MAX_QUEUE` and then rejected
with 429". No number of supported users is claimed. Later measurements are in the
[performance baseline](PERFORMANCE_BASELINE.md).
