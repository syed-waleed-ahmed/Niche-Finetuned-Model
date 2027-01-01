# System architecture

This document set describes the system as the code implements it, for engineers who
evaluate or contribute to the project. Every behaviour below is traced to a file in
the repository. Measured latency and throughput come from
[docs/audit/INITIAL_AUDIT.md](../audit/INITIAL_AUDIT.md) and
[docs/audit/PERFORMANCE_BASELINE.md](../audit/PERFORMANCE_BASELINE.md).

| Document | Covers |
| --- | --- |
| SYSTEM_ARCHITECTURE.md (this file) | Components, responsibilities, runtime topology |
| [REQUEST_LIFECYCLE.md](REQUEST_LIFECYCLE.md) | One `/v1/chat/completions` request through the edge and the origin, every status code |
| [DEPLOYMENT_ARCHITECTURE.md](DEPLOYMENT_ARCHITECTURE.md) | What is live, the Release pipeline, Cloud Run settings |
| [SECURITY_ARCHITECTURE.md](SECURITY_ARCHITECTURE.md) | Trust boundaries and the controls at each one |
| [MODEL_PIPELINE.md](MODEL_PIPELINE.md) | Data, training, export, eval gates, release and rollback of weights |
| [DECISIONS.md](DECISIONS.md) | Architecture decision records |

Related: [docs/ARCHITECTURE.md](../ARCHITECTURE.md) (the high-level design and
its scaling path), [docs/DEPLOYMENT.md](../DEPLOYMENT.md) (the setup runbook),
[docs/IMPLEMENTATION_STATUS.md](../IMPLEMENTATION_STATUS.md) (what is live today),
[README.md](../../README.md) (quickstart and API).

These documents describe the code on `main`. The Release workflow deploys both Cloud
Run and the edge Worker from there.

## What the system is

A FastAPI-specialised small language model served as an HTTP service with a native
API (`POST /generate`) and an OpenAI-compatible API (`/v1/chat/completions`,
`/v1/models`, `/v1/feedback`), and two tools for coding agents (`POST /mcp`). The model is Qwen2.5-Coder-1.5B-Instruct with a
LoRA fine-tune merged in, served as a quantized GGUF by llama.cpp on CPU. The deployed
release is `v2026.11.14-72d6b37`, pinned in `model-release.json`; how a release is made
is in [MODEL_PIPELINE.md](MODEL_PIPELINE.md).

## Context diagram

Dashed nodes and links are not in normal use: the backup model answers only while the origin
cannot be reached, the backup origins are optional and not deployed, and the Hub is asked for the weights only if their copy in the GitHub release
cannot be used. Everything else is live or in use, according to the
[implementation status](../IMPLEMENTATION_STATUS.md).

```mermaid
flowchart LR
    Client["API clients<br/>curl, OpenAI SDKs"]
    Browser["Browser"]

    subgraph CF["Cloudflare"]
        Assets["Static assets<br/>web UI build, web/dist"]
        Worker["Edge Worker<br/>deploy/cloudflare-worker"]
        AI["Workers AI<br/>backup model"]
    end

    Redis[("Upstash Redis<br/>optional, live")]
    Backup["Backup origins<br/>HF Space, Oracle VM<br/>config only, not deployed"]

    subgraph GCP["Google Cloud"]
        Run["Cloud Run origin<br/>FastAPI service, src/fastapi_assistant"]
        Tools["Cloud Run, tools only<br/>the same image without a model"]
        Engine["llama.cpp engine<br/>in-process, GGUF Q4_K_M"]
        SM[("Secret Manager")]
        AR[("Artifact Registry")]
    end

    PG[("Neon Postgres + pgvector<br/>optional, live")]
    Hub[("Hugging Face Hub<br/>GGUF at a pinned revision")]
    Mirror[("GitHub release<br/>copy of the GGUF")]
    GHA["GitHub Actions<br/>CI, Release, Security, Eval, Train"]
    GHCR[("GHCR<br/>multi-arch image")]
    Kaggle["Kaggle GPU kernel<br/>trains each model release"]

    Browser -->|"GET /, /assets"| Assets
    Browser -->|"same-origin API calls"| Worker
    Client -->|HTTPS| Worker
    Worker -->|"REST pipeline"| Redis
    Worker -->|"X-Origin-Secret"| Run
    Worker -->|"/mcp"| Tools
    Worker -.->|"failover"| Backup
    Worker -.->|"no origin answers"| AI
    Run --> Engine
    Run -->|"keys, usage, feedback"| PG
    Run -->|"download GGUF, verify SHA-256"| Mirror
    Run -.->|"fallback"| Hub
    GHA -->|"copy the pinned GGUF"| Mirror
    SM -->|"secrets as env vars"| Run
    AR -->|"amd64 image"| Run
    GHA -->|"build and push"| GHCR
    GHA -->|"copy image, sync secrets, deploy"| GCP
    GHA -->|"wrangler deploy, k6 smoke"| Worker
    GHA -->|"train.yml"| Kaggle
    Kaggle -->|"publish tagged GGUF"| Hub

    classDef optional stroke-dasharray: 5 5
    class Backup optional
```

## Components and responsibilities

### Edge (Cloudflare Worker)

| Module | Responsibility |
| --- | --- |
| `deploy/cloudflare-worker/src/index.ts` | The request pipeline: route check, key presence, body cap, rate limit, cache lookup, forward, normalisation of non-JSON platform errors, cache write-back, response header hygiene. One JSON log line per request. |
| `src/routes.ts` | Classifies paths as `protected` (`/generate`, `/v1/*`), `public` (`/health`, `/ready`, `/docs`, `/redoc`, `/openapi.json`), `blocked` (`/metrics`) or `unknown` (404 at the edge, so scanners never wake a scaled-to-zero origin). |
| `src/identity.ts` | Reads the key from `X-API-Key` or `Authorization: Bearer`. The rate-limit identity is the first 32 hex characters of the key's SHA-256, or `ip:<CF-Connecting-IP>` for anonymous calls. The raw key never leaves this module. |
| `src/body.ts` | Buffers the request body once, capped at `MAX_REQUEST_BYTES` (64 KiB). Checks the declared length first, then counts streamed bytes. |
| `src/ratelimit.ts` | Fixed one-minute window: `INCR` plus `EXPIRE 70` on Redis, or `LocalRateLimiter` (per isolate, at most 10,000 identities) when Upstash is absent or fails. |
| `src/upstash.ts` | Minimal Upstash REST client: one `/pipeline` HTTP call per use, 2 s timeout (`REDIS_TIMEOUT_MS`). |
| `src/cache.ts` | Shared answer cache keyed by `MODEL_VERSION` and the SHA-256 of path plus canonical JSON body. Verified-key marker `kv:<identity>`. Decides which requests may use the cache. |
| `src/stream.ts` | Passes a streamed answer on chunk by chunk and keeps a copy, which is read at the end and may be cached if the answer is complete. |
| `src/proxy.ts` | Builds forwarded headers (strips hop-by-hop, `cf-*` and client-supplied `x-origin-secret`; sets the real secret, `x-request-id`, `x-forwarded-for`). Ordered failover across `ORIGINS`, per-isolate `CircuitBreaker`, `Location` rewrite. |
| `src/http.ts` | Edge error envelope `{"error": {"message", "type"}}`, `X-Content-Type-Options: nosniff`, strips `x-cloud-trace-context`, `server`, `via`, `alt-svc` from origin responses. |
| `src/config.ts` | Parses `[vars]` and secrets with defaults (`DEFAULTS`). |
| `wrangler.toml` | Worker name `fastapi-assistant-edge`; `[assets] directory = "../../web/dist"`, so built UI files are answered by Cloudflare without invoking the Worker. |

### Web UI

| Path | Responsibility |
| --- | --- |
| `web/src/` | React + Vite UI: chats, streaming answers, sources, usage, what to correct in the code of an answer, `Retry-After` handling, feedback, client snippets. The API key and the chats are kept in browser `localStorage` (`web/src/state/settings.ts`, `web/src/state/chatStorage.ts`). |
| `web/public/_headers` | CSP and other browser security headers for the static files. |

### Origin (Python package `src/fastapi_assistant/`)

| Module | Responsibility |
| --- | --- |
| `api.py` | App factory `create_app`, routes, middleware (origin lock, request id, access log, metrics, security headers), error mapping to the native or OpenAI envelope. |
| `limits.py` | `BodySizeLimitMiddleware`: 413 before the body is parsed; the rest of the body is read and dropped, within limits. |
| `auth.py`, `storage/` | Static `API_KEY` (constant-time compare) and per-user keys stored as SHA-256 hashes in Postgres, with an in-process TTL cache. Usage events and feedback. SQL migrations in `storage/migrations/`. |
| `service.py` | One code path for both APIs: scope check, retrieval, token budget (`fit`, `fit_chat`), admission, generation, API check, metrics, usage accounting. |
| `scope.py` | Declines questions that are certainly not about FastAPI, before a generation (`OFF_TOPIC_BELOW`). |
| `answer_check.py`, `apicheck.py` | Compare the code of every answer with the installed libraries, without running it (`api_check`; `ANSWER_CHECK`). The evaluation uses `apicheck.py` too. |
| `mcp.py` | `POST /mcp`: the documentation search and the API check as tools of the Model Context Protocol ([ADR-010](DECISIONS.md#adr-010-write-the-mcp-endpoint-by-hand); `MCP_ENABLED`). |
| `admission.py` | Bounded concurrency plus a bounded wait queue. 429 or 503 with `Retry-After`. |
| `engines/base.py` | `Engine` contract, load-once lifecycle, `Deadline` (timeout and cancellation), `fit` (prompt token budget). |
| `engines/llamacpp_engine.py` | Production backend: GGUF on CPU, real tokenizer for `fit`, one generation at a time under a lock. |
| `engines/transformers_engine.py` | torch + LoRA adapter; used for training-time evaluation and development. |
| `engines/remote_engine.py` | Forwards to an OpenAI-compatible server (vLLM, TGI). Not used in production. |
| `hub.py` | Resolves the GGUF or adapter from local disk, a checked copy (`GGUF_MIRROR_URL`) or the Hugging Face Hub at a pinned revision; `verify_sha256` fails the load on a mismatch. |
| `retrieval.py`, `keyword_search.py`, `docs_corpus.py` | Documentation index (local NumPy index baked into the image, or pgvector), searched by meaning and by words (BM25). Passages in the prompt are opt-in per request. The scope check uses the index for every question, unless `OFF_TOPIC_BELOW` is 0. |
| `prompts.py` | The only definition of the prompt format, shared by training, evaluation and serving. Client system messages are dropped. |
| `metrics.py` | Prometheus registry per app instance: request, generation, tokens/s, queue depth and wait, time to first token, admission and prompt rejections, answer checks and what they found, declined questions. |
| `config.py` | Pydantic settings from the environment, validated at startup. |
| `evaluation.py`, `behavior.py`, `sandbox.py`, `datasets_tools.py`, `training.py`, `export.py` | Offline model pipeline: eval harness and gate, questions from other fields and planted instructions, closed containers for the code of the answers, dataset validation, LoRA training, merge and Hub publishing. The training rows are written outside the package, by `scripts/rows/`. |
| `__main__.py` | CLI: `serve`, `chat`, `train`, `eval`, `run-code`, `gate`, `export`, `data`, `rag`, `db`, `keys`. |

### Deployment and pipeline

| Path | Responsibility |
| --- | --- |
| `Dockerfile` | Two-stage image: wheels built from the hash-pinned `requirements/serve.txt`, runtime as uid 10001 with no pip, setuptools or wheel. Weights are not baked in (`BAKE_MODEL=false`); the RAG index is (`BAKE_RAG_INDEX=true`). |
| `deploy/cloudrun/service.yaml` | Cloud Run service template, rendered by Release. |
| `deploy/gcp/bootstrap.sh` | One-time GCP setup: Artifact Registry, service accounts, Workload Identity Federation, budget alert. |
| `deploy/hf-space/`, `deploy/vm/` | Backup origin configurations. Not deployed (F-11). |
| `deploy/grafana/` | Dashboard and alert rules. |
| `.github/workflows/` | `ci`, `release`, `security`, `codeql`, `eval`, `train`, `docs`, `uptime`. |
| `kaggle/pipeline.py`, `scripts/export_gguf.sh` | GPU training, merge, GGUF conversion and quantisation. |
| `model-release.json` | The deployed weights, pinned to a Hub revision and SHA-256. |

## Runtime topology and state

| Tier | Where it runs | State it holds | Scaling unit |
| --- | --- | --- | --- |
| Static UI | Cloudflare Workers Static Assets | None | Cloudflare |
| Edge Worker | Cloudflare isolates | Per isolate: `LocalRateLimiter` counters and `CircuitBreaker` state. Lost when the isolate is recycled. | Cloudflare |
| Shared edge state | Upstash Redis (optional) | Rate counters `rl:*`, cached answers `c:*`, verified-key markers `kv:*` | One database |
| Origin | Cloud Run instance, 2 vCPU, 4 GiB | Read-only model weights and documentation index, auth TTL cache, admission counters, ids of the last 1,000 answers, metrics registry | Instances: `minScale 0`, `maxScale` from `CLOUD_RUN_MAX_INSTANCES` (default 2) |
| Persistence | Neon Postgres (optional) | `api_keys`, `usage_events`, `feedback`, `doc_chunks` | One database; compute scales to zero |
| Weights | Hugging Face Hub, copy in a GitHub release | GGUF at a pinned revision | Downloaded on cold start |

The origin is stateless apart from caches, so capacity grows by adding instances or
origins. Inside one instance, one generation runs at a time: `MAX_CONCURRENCY=1` in
`deploy/cloudrun/service.yaml`, and `LlamaCppEngine` holds a lock around each
generation.

## Invariants

1. The prompt format lives only in `src/fastapi_assistant/prompts.py`. Training,
   evaluation and serving all call it; the GGUF converter embeds the same tokenizer
   chat template (`scripts/export_gguf.sh`).
2. Every request to an origin, except `/health`, `/ready` and `/metrics`, must carry
   the shared `X-Origin-Secret` when `ORIGIN_SHARED_SECRET` is set (`api.py`).
3. A prompt is measured in tokens before it takes an admission slot: it is rejected,
   or shortened if it is a chat, and its answer budget is clamped (`service.fit`,
   `service.fit_chat`, `engines/base.py`).
4. Deployed weights are named only by `model-release.json` (repository, file,
   revision, SHA-256). Weights are never committed to git.
5. Overload is answered quickly with 429 or 503 and `Retry-After`, never with an
   unbounded queue (`admission.py`).

## Measured performance and capacity

Single requests to a warm Cloud Run instance (2 vCPU, Q4_K_M):

| Measurement | Value | Measured with |
| --- | --- | --- |
| Streaming time to first token | 1.5 s (1.0 to 5.6 s) | Median of ten live questions, 2026-12-29 |
| Decode throughput, one request | 15 tokens/s (11 to 19) | The same questions |
| One uncached answer | 7.7 s for 102 tokens (5.3 to 17.6 s) | The same questions |
| Decode throughput, slower case | 7.6 tokens/s | Grafana, mean over an hour in November 2026 |

Capacity follows from the configuration: one generation per instance, at most
`CLOUD_RUN_MAX_INSTANCES` instances (one on the live public demo), further requests
queued up to `MAX_QUEUE` and then rejected with 429. No load test has been run, so no
figure for supported users is claimed. Two one-off burst probes and what they showed
about scale-out are recorded in
[docs/audit/PERFORMANCE_BASELINE.md](../audit/PERFORMANCE_BASELINE.md).
