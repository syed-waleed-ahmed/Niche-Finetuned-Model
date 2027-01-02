---
description: "Reference of the system's parts: external services, modules of the edge Worker, web UI and origin, where state is kept, and the invariants that a change must preserve."
---

# System architecture

The reference of components, modules, state and invariants, for engineers who change the
code. For how the parts work together, read the [overview](../ARCHITECTURE.md) first. What
is live is in the [implementation status](../IMPLEMENTATION_STATUS.md).

## External services

The edge Worker and one origin are enough to run the system. Everything marked optional can
be left out.

| Service | Used for | Required | Without it |
| --- | --- | --- | --- |
| Cloudflare Workers and Static Assets | Edge Worker, web UI | Yes, for the edge. An origin also runs alone | |
| Google Cloud Run | Origin and tools service | One host for the origin. A VM or a Hugging Face Space works too | |
| GitHub release, Hugging Face Hub | The weights, downloaded at start | One of the two, unless the file is on the local disk (`GGUF_PATH`) or baked into the image (`BAKE_MODEL=true`) | The model does not load |
| Upstash Redis | Shared rate limits, answer cache, monthly count | Optional | Limits per isolate, no cache, no monthly limit |
| Workers AI | Backup model | Optional | Callers get the error when no origin answers |
| Neon Postgres | API keys per user, usage, feedback, documentation index with pgvector | Optional | Only the static `API_KEY`. Usage is dropped, and of a rating only its value and the length of the comment are logged |
| Sentry | Errors of the service, result of the uptime check | Optional | Both are only in the logs |
| Grafana Cloud | Dashboards and alerts on `/metrics` | Optional | Metrics are exposed, but nobody collects them |

## Edge Worker

`deploy/cloudflare-worker/`, in TypeScript. `index.ts` runs the steps of a request in a
fixed order, and the other modules each do one of them.

| Module | Responsibility |
| --- | --- |
| `src/index.ts` | The request pipeline, one JSON log line per request, and the handler of the cron trigger |
| `src/config.ts` | Reads variables and secrets, with defaults for missing or invalid values |
| `src/routes.ts` | Sorts paths into protected (`/generate`, `/v1/*`, `/mcp`), public (probes and API docs), blocked (`/metrics`) and unknown (404) |
| `src/identity.ts` | Turns a key into the first 32 hex characters of its SHA-256, or takes the client's IP address. The key itself does not leave this module |
| `src/body.ts` | Buffers the body once, up to `MAX_REQUEST_BYTES`. It is hashed for the cache and can be sent to a second origin |
| `src/ratelimit.ts` | Fixed one-minute window in Redis, and `LocalRateLimiter` as the fallback in the memory of the isolate |
| `src/cache.ts` | Cache key from path and canonical JSON, which requests may use the cache, the marker of an accepted key |
| `src/stream.ts` | Lets the runtime pass a stream on, keeps a copy for the cache, and recognises a complete answer |
| `src/proxy.ts` | Headers for the origin, failover in order, circuit breaker, rewriting of `Location` |
| `src/backup.ts` | Asks the backup model and renders its answer in the format of the endpoint |
| `src/budget.ts` | Counts how long the origins work in a month |
| `src/uptime.ts` | Asks every service for a sign of life and reports to Sentry |
| `src/upstash.ts` | Client for the REST API of Upstash: several commands in one call, 2 s timeout |
| `src/http.ts` | Error format of the edge, security headers, check of a client's request id |
| `wrangler.toml` | Variables, cron trigger, Workers AI binding, and the folder of the built web UI (`web/dist`) |

Cloudflare answers a request for a built file of the web UI without calling the Worker.

## Web UI

`web/` holds a React application without a server part.

| Path | Responsibility |
| --- | --- |
| `web/src/api/` | Requests to both APIs, reading of event streams, code snippets to copy |
| `web/src/state/` | Settings and chats in `localStorage`, export of a chat, how an answer ended |
| `web/src/components/`, `web/src/hooks/` | The page: chats, answers with sources and what to correct in their code, feedback, settings |
| `web/public/_headers` | Content Security Policy and other headers for the static files |
| `web/scripts/` | Notices of the bundled packages, and `warm-cache.ts`, which asks the example questions after a deployment |

## Origin

The Python package `src/fastapi_assistant/`. The diagram shows how the modules that serve a
request depend on each other.

```mermaid
flowchart TB
    server --> api
    api --> limits
    api --> auth
    api --> service
    api --> mcp
    auth --> storage
    service --> scope
    service --> retrieval
    service --> prompts
    service --> admission
    service --> engines
    service --> answer_check
    service --> storage
    mcp --> retrieval
    mcp --> answer_check
    retrieval --> keyword_search
    retrieval --> docs_corpus
    answer_check --> apicheck
    engines --> prompts
    engines --> hub
```

### HTTP and request handling

| Module | Responsibility |
| --- | --- |
| `__main__.py` | The command line: `serve`, `chat`, `train`, `eval`, `run-code`, `gate`, `export`, `data`, `rag`, `db`, `keys` |
| `server.py` | Starts Uvicorn or Hypercorn (`HTTP_SERVER`), and keeps an HTTP/2 connection of Hypercorn 0.18 usable after an early answer ([ADR-009](DECISIONS.md#adr-009-serve-the-origin-over-http2-so-that-client-disconnects-reach-the-app)) |
| `api.py` | `create_app`, routes, middleware (origin lock, request id, access log, metrics, security headers), error formats. Engine, store and retriever can be passed in, which the tests do |
| `schemas.py` | Request and response models of both APIs |
| `limits.py` | Body limit before parsing. The rest of a refused body is read and dropped, up to 10 MiB or 10 s, so that the client can read the 413 |
| `auth.py` | Static key, keys from Postgres with a cache in memory, anonymous callers of a public demo |
| `service.py` | The one code path behind both APIs: scope, documentation, token budget, admission, generation, check of the answer, metrics, usage |
| `admission.py` | Generation slots and a bounded queue, with an estimate of the waiting time |
| `mcp.py` | The documentation search and the API check as tools of the Model Context Protocol ([ADR-010](DECISIONS.md#adr-010-write-the-mcp-endpoint-by-hand)) |
| `config.py` | All settings, read from the environment and validated at start |
| `metrics.py`, `logging_config.py` | Prometheus metrics, and log lines as text or JSON |

### Model

| Module | Responsibility |
| --- | --- |
| `prompts.py` | The only definition of the prompt format, for training, evaluation and serving |
| `engines/base.py` | The `Engine` contract, loading once under a lock, token budget (`fit`), time limit and cancellation (`Deadline`) |
| `engines/llamacpp_engine.py` | The production backend: a quantized GGUF on the CPU, one generation at a time under a lock |
| `engines/transformers_engine.py` | torch with the LoRA adapter, for the evaluation after training and for development |
| `engines/remote_engine.py` | An OpenAI-compatible server such as vLLM or TGI. It does not measure prompts in tokens, and an answer that is not streamed runs on when the client leaves |
| `engines/__init__.py` | Chooses the backend (`ENGINE_BACKEND`). `none` is a service without a model |
| `hub.py` | Finds the weights on disk, in the copy (`GGUF_MIRROR_URL`) or on the Hugging Face Hub, and checks their SHA-256 |

### Documentation and checks

| Module | Responsibility |
| --- | --- |
| `docs_corpus.py` | Downloads the FastAPI documentation of a pinned version and cuts it into passages |
| `retrieval.py`, `keyword_search.py` | Search by meaning (embeddings) and by words (BM25), merged by rank. The index is in files baked into the image, or in Postgres with pgvector |
| `scope.py` | Decides which questions are certainly not about FastAPI (`OFF_TOPIC_BELOW`) |
| `code_blocks.py` | Finds the Python code in an answer |
| `apicheck.py` | Compares code with the installed FastAPI, Starlette, Pydantic, pydantic-settings, HTTPX and Uvicorn. It parses the code and never runs it |
| `answer_check.py` | Turns these findings into `api_check`: what does not exist, similar names, missing imports, code that does not parse |

### Storage

| Module | Responsibility |
| --- | --- |
| `storage/base.py` | The `Store` contract, creation and hashing of keys |
| `storage/postgres.py` | Postgres with a pool that keeps no idle connection, so that the database can sleep |
| `storage/memory.py` | A store in memory for tests and development |
| `storage/migrations/` | SQL files, applied in order by `fastapi-assistant db migrate` |

### Offline

These modules are in the same package because they share the prompt format and the engines
with the service, which never calls them.

| Module | Responsibility |
| --- | --- |
| `data.py`, `datasets_tools.py` | Loading and validation of the rows, including overlap between training and evaluation |
| `training.py`, `export.py` | LoRA training, merging, publishing to the Hub, the release manifest |
| `evaluation.py`, `behavior.py` | Scores, the release gate, questions outside FastAPI and with planted instructions |
| `sandbox.py` | Runs the code of evaluated answers, each in a closed container of its own |
| `cli.py`, `inference.py` | Chat in the terminal, and an old import path that is kept for compatibility |

## Deployment and pipeline files

| Path | Responsibility |
| --- | --- |
| `Dockerfile` | One image for origin and tools service, without torch and without a compiler |
| `deploy/cloudrun/` | Templates of the two Cloud Run services, filled in by Release |
| `deploy/gcp/` | One-time setup of Google Cloud: accounts, federation, secrets, budget alert |
| `deploy/vm/`, `deploy/hf-space/` | Configuration of further origins |
| `deploy/grafana/` | Dashboard and alert rules |
| `kaggle/`, `scripts/` | Writing of rows, training, GGUF export, secrets, measurements |
| `eval/` | Baselines, reference reports, the benchmark and the container for the code of answers |
| `model-release.json` | The deployed weights: repository, file, tag and SHA-256 |
| `.github/workflows/` | `ci`, `security`, `codeql`, `eval` and `benchmark` on pull requests, `release` and `docs` from `main`, `rows` and `train` by hand, `uptime` on a schedule |

[Deployment architecture](DEPLOYMENT_ARCHITECTURE.md) and
[Model pipeline](MODEL_PIPELINE.md) explain how these files are used.

## State

| Place | What it holds | When it is lost |
| --- | --- | --- |
| Worker isolate | Fallback counters for at most 10,000 callers, circuit breakers for origins and tools service | When Cloudflare ends the isolate |
| Redis | The keys in the next table | When they expire |
| Origin and tools service | Documentation index, accepted and refused keys, metrics | When the instance ends |
| Origin | Model, queue, mean time of a generation, ids of the latest 1,000 answers | When the instance ends |
| Postgres | Keys, usage, feedback | Kept |
| GitHub release, Hugging Face Hub | The weights, under the tag of each model release | Kept |
| Browser | API key, settings and chats | When the user deletes them |

### Redis keys

| Key | Value | Lifetime |
| --- | --- | --- |
| `rl:<caller>:<minute>` | Requests of a caller in this minute. Tool calls count apart, under `rl:mcp:<caller>:<minute>` | 70 s |
| `c:<MODEL_VERSION>:<hash>` | The body of an answer. The hash covers the path and the body of the request | `CACHE_TTL_SECONDS` |
| `kv:<caller>` | An origin accepted this key | `KEY_VERIFIED_TTL_SECONDS` |
| `work:<YYYY-MM>` | Milliseconds that the origins worked for questions and tool calls | 40 days |

`<caller>` is the shortened hash of a key, or `ip:` and the address of a caller without one.

### Postgres tables

| Table | Content |
| --- | --- |
| `api_keys` | SHA-256 of the key, a short prefix to recognise it, a name, whether it is active |
| `usage_events` | One row per answer: request id, key, endpoint, tokens, latency, how it ended, model version. Question and answer only with `STORE_TRANSCRIPTS=true` |
| `feedback` | Rating and comment, joined to the answer by its request id. A rating for an unknown id is refused |
| `doc_chunks` | Documentation passages with their embeddings, only for `RAG_BACKEND=pgvector` |
| `schema_migrations` | The migrations that were applied |

## Signals

| Signal | Source | Destination |
| --- | --- | --- |
| Metrics | `/metrics` of origin and tools service: requests, queue, generation, answer checks, tool calls. The edge blocks this path | Grafana Cloud, or Alloy on a VM |
| Logs | One JSON line per request at the edge and at the origin, joined by the request id | Workers Logs, Cloud Logging |
| Errors | What the service logs as an error | Sentry |
| Uptime check | A cron trigger of the Worker asks origins, tools service and Redis every 5 minutes, without a generation | Worker log, Sentry |
| Uptime workflow | `uptime.yml` asks for a short answer through the edge every 4 hours | GitHub, by email when it fails |

Where to look for what is in the [runbook](../operations/RUNBOOK.md).

## Invariants

A change that breaks one of these breaks the system, often without an error.

1. **One prompt format.** Training, evaluation and serving build prompts only with
   `prompts.py`, and the GGUF contains the chat template of the same tokenizer. The Worker
   has a copy of the system prompt for the backup model, which a test compares
   (`tests/test_project_files.py`).
2. **Origins accept only the edge.** With `ORIGIN_SHARED_SECRET` set, every path except
   `/health`, `/ready` and `/metrics` needs the secret, and the Worker drops one that a
   client sends.
3. **Tokens before slots.** A prompt is counted with the tokenizer of the model before it
   may wait for a slot. It fits, is shortened, or is refused.
4. **No endless waiting.** The queue has a maximum length and a maximum time, and every slot
   is given back, also when the client leaves or the engine fails.
5. **The origin answers before the edge gives up.** `QUEUE_TIMEOUT_S` plus
   `GENERATION_TIMEOUT_S` is less than `ORIGIN_TIMEOUT_MS`
   ([timeouts](REQUEST_LIFECYCLE.md#timeouts-and-budgets)).
6. **The cache holds only complete, repeatable answers** and serves them only to callers who
   could get them from an origin.
7. **No code per chunk in the Worker.** The runtime passes a stream on. Code that runs for
   every chunk exceeds the CPU time of the free plan.
8. **Extras never fail a request.** When the documentation search, the scope check, the
   check of the answer or the usage record fails, the answer is still sent.
9. **Code from a model is not executed by the service.** Only the evaluation runs it, in
   closed containers.
10. **The deployed weights are named only in `model-release.json`** and are never committed
    to git.
11. **The list of secrets is the same** in `secret_access.sh`, `release.yml`, `service.yaml`
    and `tools.yaml`. A test compares them.
