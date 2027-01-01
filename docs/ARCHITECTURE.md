# Architecture

This document describes the FastAPI Assistant as a production system: a small
fine-tuned language model served behind an edge layer, across several free-tier
origins, with a gated model-release pipeline. It is written for an HLD review: it
states responsibilities, data flow, the scaling and failure model, and the
trade-offs behind each decision.

Detailed companion documents live in [architecture/](architecture/):
[system](architecture/SYSTEM_ARCHITECTURE.md),
[request lifecycle](architecture/REQUEST_LIFECYCLE.md),
[deployment](architecture/DEPLOYMENT_ARCHITECTURE.md),
[security](architecture/SECURITY_ARCHITECTURE.md),
[model pipeline](architecture/MODEL_PIPELINE.md) and
[decision records](architecture/DECISIONS.md). What is live today, as opposed to
designed, is in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

## Goals and non-goals

**Goals**

- Answer FastAPI questions with a fine-tuned small model behind a stable HTTP API
  (native and OpenAI-compatible).
- Run at zero cost on free tiers, while keeping the architecture that scales by
  adding capacity rather than by redesign.
- Make model quality a release gate: a fine-tune must beat its own base model on a
  held-out evaluation, and a release may score no more than 0.02 below the model it
  replaces.
- Degrade gracefully: overload produces fast, explicit back-pressure (429 +
  `Retry-After`), not timeouts; a failed origin is routed around.

**Non-goals**

- High-throughput multi-tenant inference on free hardware. One CPU replica produces
  8 to 15 tokens/s (the deployed Qwen model on a 2-vCPU Cloud Run instance; see
  [audit/PERFORMANCE_BASELINE.md](audit/PERFORMANCE_BASELINE.md)); capacity grows with
  replicas or a GPU server ([Scaling path](#scaling-path)), not inside this process.
- General-purpose chat. The service answers FastAPI questions with one system
  prompt.

## System overview

```mermaid
flowchart LR
    Client["Clients<br/>curl, OpenAI SDKs, apps"]
    Browser["Browser<br/>web UI (web/)"]

    subgraph Edge["Cloudflare Worker (edge)"]
        Assets["static assets<br/>(built web UI)"]
        W["key check, rate limit,<br/>shared answer cache,<br/>origin failover, origin lock"]
    end

    Redis[("Upstash Redis<br/>rate counters,<br/>cached answers")]

    subgraph Origins["Origins (same image, stateless)"]
        CR["Cloud Run<br/>primary, scale-to-zero"]
        VM["Oracle Ampere VM<br/>backup, via Cloudflare Tunnel"]
        HF["HF Space<br/>optional backup"]
    end

    PG[("Neon Postgres<br/>API keys, usage,<br/>feedback, pgvector")]
    Hub[("Hugging Face Hub<br/>versioned adapter + GGUF")]
    Obs["Grafana Cloud + Sentry"]

    Client -->|HTTPS| W
    Browser -->|GET /| Assets
    Browser -->|same-origin API calls| W
    W <--> Redis
    W -->|X-Origin-Secret| CR
    W -.->|on 429, 502, 503, 504<br/>or a timeout| VM
    W -.-> HF
    CR & VM & HF --> PG
    CR & VM & HF -->|pinned revision| Hub
    CR & VM -.-> Obs
```

Model build pipeline (offline):

```mermaid
flowchart LR
    Docs["FastAPI docs<br/>(pinned release)"] --> Write["rows.yml<br/>an open model writes rows"]
    Write --> Choose["rules, closed containers<br/>+ data validate"]
    Choose --> Data[("data/*.jsonl")]
    Data --> Train["Kaggle GPU<br/>LoRA fine-tune"]
    Train --> G1{"beats base<br/>model?"}
    G1 -->|yes| Export["merge + GGUF Q4_K_M"]
    Export --> Hub[("HF Hub<br/>tagged release")]
    Hub --> G2{"CI eval gate<br/>(production backend)"}
    G2 -->|yes| PR["PR: model-release.json<br/>+ eval/baseline.json<br/>+ eval/best.json"]
    PR --> Deploy["merge = deploy"]
```

## Components

| Component | Responsibility |
| --- | --- |
| `deploy/cloudflare-worker` | Edge: API-key presence check, per-key and per-IP rate limits, shared answer cache, ordered origin failover, injects `X-Origin-Secret`. Also serves the built web UI as static assets. |
| `web/` | Browser UI (React + TypeScript, no server): chats kept in the browser, streaming answers with sources, usage and edge headers, what to correct in the code of an answer, `Retry-After` handling, feedback, both APIs, copyable client snippets. Same hostname as the API, so there is no CORS surface and no extra host. |
| `api.py` | App factory, routes (`/generate`, `/v1/chat/completions`, `/v1/models`, `/v1/feedback`, `/mcp`, probes, `/metrics`), middleware (request id, origin lock, access log, metrics), error mapping. |
| `service.py` | One code path for both APIs: scope check, retrieval, token budget, admission, generation, API check, metrics, usage accounting. |
| `scope.py` | Decides which questions are certainly not about FastAPI and get a fixed reply. |
| `admission.py` | Bounded concurrency plus bounded wait queue; rejects with `Retry-After`. |
| `engines/` | `Engine` contract with three backends: `transformers` (torch + LoRA), `llamacpp` (GGUF on CPU, production), `remote` (OpenAI-compatible server such as vLLM). |
| `prompts.py` | The single definition of the prompt format, shared by training, evaluation, and serving. |
| `retrieval.py`, `keyword_search.py`, `docs_corpus.py` | Documentation index (local NumPy or pgvector), searched by meaning (embeddings) and by words (BM25), and the docs loader/chunker. |
| `auth.py`, `storage/` | Static key or per-user hashed keys in Postgres (TTL-cached), usage events, feedback, SQL migrations. |
| `evaluation.py`, `behavior.py`, `sandbox.py` | Eval harness and release gate, the questions from other fields and with planted instructions, and the closed containers that run the code of the answers. |
| `answer_check.py`, `apicheck.py` | `api_check` of a served answer, and the check behind it that the evaluation uses too. It compares the FastAPI, Starlette, Pydantic, pydantic-settings, HTTPX and Uvicorn calls in an answer with the installed versions, without running the code. |
| `mcp.py` | The documentation search and the API check as tools for coding agents, over the Model Context Protocol (`POST /mcp`). It does not use the model. |
| `datasets_tools.py` | Dataset validation (including train/eval leakage). |
| `training.py`, `export.py`, `kaggle/`, `scripts/export_gguf.sh` | Fine-tuning, merging, GGUF conversion, Hub publishing, release manifest. |

The most important invariant: **the prompt format lives in `prompts.py` only.**
Training, evaluation, and serving all call `build_messages` / `normalize_chat`, and
the GGUF converter embeds the same tokenizer chat template. If any of them diverged,
quality would silently collapse.

## Request lifecycle

```mermaid
sequenceDiagram
    participant C as Client
    participant W as Worker
    participant R as Upstash
    participant O as Origin
    participant A as Admission
    participant E as Engine

    C->>W: POST /generate (X-API-Key)
    W->>W: no key? 401 (no Redis, no origin)
    W->>R: pipeline: INCR rate counter, GET cached answer, GET key marker
    alt over limit
        W-->>C: 429 + Retry-After
    else cache hit and key verified recently
        W-->>C: 200 cached (X-Cache: HIT)
    else
        W->>O: forward + X-Origin-Secret
        O->>O: origin secret, key auth (Postgres, TTL cache)
        opt certainly not about FastAPI
            O-->>W: 200 fixed reply (no slot, no model)
        end
        O->>O: retrieve docs (optional), count prompt tokens
        O->>A: acquire slot
        alt queue full
            A-->>W: 429 + Retry-After
            W->>O: try next origin
        else slot granted
            A->>E: generate (worker thread, deadline)
            E-->>O: answer + token counts
            O->>O: compare its code with the installed libraries
            O-->>W: 200 JSON (or SSE stream)
            W->>R: SET cache, SET key marker (waitUntil)
            W-->>C: 200 (X-Cache: MISS)
        end
    end
```

Streaming responses (`stream: true`) are passed through unbuffered, and a complete one
is copied into the cache on the way. If the client disconnects, a cancellation event
stops the engine at the next token and the slot is released, for streamed and
non-streaming requests alike. This is why Cloud Run talks HTTP/2 to the container: over
HTTP/1.1 it does not report a disconnect
([architecture/DECISIONS.md](architecture/DECISIONS.md), ADR-009).

## Back-pressure and concurrency

- An origin runs at most `MAX_CONCURRENCY` generations (1 on CPU) and lets at most
  `MAX_QUEUE` more wait, each for at most `QUEUE_TIMEOUT_S`. Anything beyond is
  rejected immediately with 429 and a `Retry-After` estimated from the moving
  average service time. So is a request whose estimated wait is over that limit.
- A caller that disconnects while it waits leaves the queue.
- Overload is therefore visible (metric `assistant_admission_rejections_total`),
  cheap (no work done), and actionable: the edge retries the next origin, and
  clients back off.
- Each generation has a wall-clock budget (`GENERATION_TIMEOUT_S`) enforced inside
  the decode loop (`finish_reason: "timeout"`), so one long request cannot hold a
  slot indefinitely.
- Model loading is load-once under a lock and runs in the background at startup.
  `/ready` is non-blocking: 503 until loaded, so platform probes never time out
  while weights download.

## Caching and its safety rule

The edge caches answers in Redis for `CACHE_TTL_SECONDS`, keyed by a namespace and the
canonical request body, and shared across users (answers do not depend on the caller).
A streamed answer is stored as the text of its event stream, and only when the origin
marked it complete. A shared cache must not become an authentication bypass,
so a hit is served only to a key the origin accepted within the last
`KEY_VERIFIED_TTL_SECONDS`, and unknown keys always reach the origin. The public demo
(`REQUIRE_API_KEY=false`) needs no key for an answer, so there everybody gets hits. A request
for a sampled answer (`temperature` above 0) and one from a page on another origin bypass the
cache.

The namespace is the Worker's `MODEL_VERSION`: the model version plus the commit. Every
deployed commit has its own, so an answer is never older than the prompt, the defaults
and the documentation index in use. A replayed answer keeps the request id it was generated
under, so ratings of it are joined to that request.

## Data model (Postgres)

| Table | Purpose |
| --- | --- |
| `api_keys` | `key_hash` (SHA-256, unique), display prefix, active flag. Plaintext keys are shown once and never stored. |
| `usage_events` | Per request: key, endpoint, status, prompt/completion tokens, latency, finish reason, model version. Question/answer text only if `STORE_TRANSCRIPTS=true`. |
| `feedback` | Rating (+1/-1) and comment, joined to usage by request id (a rating without a recorded answer is refused): the raw material for the next dataset iteration. |
| `doc_chunks` | Documentation chunks with `vector(384)` embeddings and an HNSW cosine index (pgvector backend). |

Migrations are ordered SQL files applied by `fastapi-assistant db migrate`.

## Scaling path

The origins are stateless (in memory are only the read-only model and documentation index,
the short-lived auth cache and the ids of the last answers), so capacity scales by
replication. In order of cost:

1. **Cache** (free): repeated questions never reach a model.
2. **More free origins**: Cloud Run instances (`maxScale`), the Oracle VM, a Space.
   The edge fails over on 429, 502, 503, 504 and timeouts, so replicas absorb each other's load.
3. **Paid CPU capacity**: raise `maxScale`; no code change.
4. **GPU inference server**: run vLLM or TGI with the merged model and set
   `ENGINE_BACKEND=remote`. Continuous batching raises throughput by orders of
   magnitude; the service keeps auth, admission, metrics, and the API contract.
5. **Bigger base model**: the training pipeline is base-model agnostic
   (`BASE_MODEL_NAME`); the eval gate decides whether it ships.

## Model lifecycle and release gates

1. Data: an open model writes the training rows from the pinned docs and programs choose
   among them (`rows.yml`, see
   [Training rows](architecture/MODEL_PIPELINE.md#training-rows)), then `data validate`
   (schema, parseable code, duplicates, eval leakage) in CI.
2. Train on a free Kaggle GPU (`train.yml` -> `kaggle/pipeline.py`).
3. Gate 1 (Kaggle): the fine-tune must beat the base model on the eval set.
4. Export: merge, convert, quantize to Q4_K_M, push adapter and GGUF to the Hub
   under an immutable tag.
5. Gate 2 (CI, `eval.yml`): score the GGUF with the production backend; it must not
   regress more than 0.02 against the model on `main` or the best release so far, nor get
   worse beyond chance in score, invented APIs or code that runs.
6. Release: a PR updates `model-release.json` (pinned revisions), `eval/baseline.json`,
   `eval/best.json` and the score tables in the README and the model card. Merging deploys;
   reverting rolls back.

## Observability

- Metrics (`/metrics`, Prometheus): request rate/latency by route template,
  generation latency, time to first token, tokens/s, prompt/completion tokens, finish
  reasons, queue depth and wait, in-flight, admission rejections, too-long prompts,
  retrieval latency, answer checks and what they found, declined questions, model loaded,
  build info. Scraped by Alloy on the VM, and by Grafana Cloud's metrics endpoint job for
  Cloud Run. Dashboard and alert rules live in `deploy/grafana/`.
- Logs: one JSON line per request with request id, status, and duration; the Worker
  logs cache status, origin, attempts, and rate-limit identity type (never keys).
- Errors: Sentry (optional), with release `fastapi-assistant@<version>+<model>`.
- Uptime: a cron trigger of the Worker asks the services and Redis every 5 minutes and reports
  to a cron monitor in Sentry (`src/uptime.ts`). Every 4 hours a GitHub workflow asks for a short
  answer through the edge (`uptime.yml`).

## Security

- Edge rejects missing keys, except on the public demo, which limits requests without a key
  by IP address; origins validate keys (hashed, constant-time static
  comparison) and reject requests without the shared origin secret.
- CORS never allows credentials; auth is header-based.
- Secrets live in Secret Manager / Worker secrets / GitHub secrets; CI deploys
  through Workload Identity Federation (no long-lived cloud keys). Third-party
  Actions are pinned to commit SHAs.
- Images: non-root user, no compiler or packaging tools, Debian security updates
  applied, hash-pinned dependencies, Trivy scan (fails on fixable high and critical
  CVEs), CodeQL, gitleaks, pip-audit, npm audit, dependency review, Dependabot.
- Generated code runs only in the evaluation (`fastapi-assistant run-code`), each answer
  in a container of its own without network, privileges or a writable file system.

## Failure modes

| Failure | Behavior |
| --- | --- |
| Origin overloaded | 429 + `Retry-After`; edge tries the next origin. |
| Origin down or slow | Edge times out (`ORIGIN_TIMEOUT_MS`) and fails over. If every origin fails: 504 after a timeout, otherwise 502. |
| Model not loaded yet | `/ready` 503 (platform holds traffic). A request that arrives anyway waits for the load, and gets 503 + `Retry-After` if it fails. |
| Weights download fails | Load state `failed`; retried on the next `/ready` or request. |
| Postgres unavailable | Static-key requests keep working. A database key that was accepted recently works for `KEY_CACHE_STALE_S` (300 s) more, any other gets 503, and so does a rating. Usage writes are logged and dropped. |
| Retrieval fails | Answer without context; logged and counted. |
| Redis unavailable or not configured | No shared cache; rate limiting falls back to per-isolate in-memory counters (weaker, never off); traffic still flows. |
| Generation exceeds budget | Truncated with `finish_reason: "timeout"`. |
| Bad model release | Blocked by the eval gates; otherwise revert `model-release.json`. |

## Decision log

- **llama.cpp GGUF for production, torch for training.** Q4_K_M is about 1 GB for the
  deployed 1.5B model and several times faster than fp32 torch on CPU, which is what
  makes free CPU instances usable. torch remains the reference backend for training-time
  eval.
- **Admission control over unbounded queuing.** Fast 429s keep latency honest and
  let the edge spread load; unbounded queues only move the timeout elsewhere.
- **Shared edge cache with a verified-key rule.** Maximizes hit rate across users
  without letting cache hits bypass authentication.
- **Release manifest in git.** Deployed weights are a reviewed, revertable change
  pinned to immutable Hub tags, not "latest".
- **Eval gate on the production backend.** Quantization changes outputs; gating the
  fp16 adapter alone would not catch a bad GGUF.
- **OpenAI-compatible API.** Existing SDKs and tools work unchanged, and the same
  contract fronts a future vLLM backend.
- **Retrieval through the training `context` slot, opt-in by default.** RAG uses the
  exact layout the model saw for context examples, and its effect is measured by
  `eval --rag`, not assumed. On the base model it raised keyword recall (+0.08) but
  lowered code validity (-0.13) and added about 60% latency. On the current model a gain is
  not proven either (12 against 9 fully right answers of 96 development questions). So it
  ships opt-in per request until a release shows a net gain.
- **Passages from the documentation, not short API entries.** Imports and single calls taken
  from the examples bring the same names into a prompt of a third of the length. In four
  variants they made the answers worse (6 to 11 of 96 fully right; code that parses, exists
  and does not fail in 35% to 47% of the answers, against 59% without any): the model copies
  every line it is shown, also the ones that do not belong to the question.
- **Tell the reader what is wrong; do not rewrite the answer.** The API check found
  something in 19 of the 96 answers to the development questions. Written again with
  documentation, 12 of the 19 had nothing left that the checks could find, but only 2 had
  every name the question needs and 7 had none: the model copies valid code that does not fit
  the question, and the mistake can no longer be seen. So the response names the problem and
  the similar names that exist (`api_check`). A clean check is not shown as a success either:
  of 57 answers without a finding, 9 were fully right.
- **The documentation index decides what is not about FastAPI, not the model.** The system
  prompt asks the model to say so, but it answered all 16 such questions of the evaluation.
  The similarity of the nearest passage costs one embedding (about 10 ms) and saves the
  generation. The embedding runs on one thread: with more, idle threads of ONNX Runtime kept
  a core of the Cloud Run instance busy for 4 to 5 s, and the answer started that much later.
  The limit, `OFF_TOPIC_BELOW`, is below every one of 737 questions about FastAPI
  (the nearest is at 0.618), because turning one away is worse than answering a strange one.
  So most questions about other programming pass. Other languages always pass: the embedding
  model reads only English, and rates a question about FastAPI in Italian at 0.586. Neither the
  similarity to the training questions nor a classifier on the embeddings separated them
  clearly better. `fastapi-assistant rag scope` measures it, and CI fails if a question about
  FastAPI is declined, because a new index moves every similarity.
- **App factory with injected engine/store/retriever.** The full HTTP surface is
  tested without a model, database, or network.
