---
description: "What the FastAPI Niche Assistant consists of, how a request flows through it, how it behaves under load and during failures, and how it scales."
---

# Architecture

This page explains how the FastAPI Niche Assistant is built: its parts, the way of a
request, and what happens under load or when something fails. Read it first if you want to
understand or change the system. The [detailed pages](#detailed-pages) hold the reference
for each part.

## What the system does

A small language model, fine-tuned on FastAPI questions, answers over an HTTP API of its own
and over an OpenAI-compatible one. Around the model, the service searches the FastAPI
documentation, compares the code of each answer with the installed libraries, and offers
both as tools for coding agents.

Four goals shape the design:

- **Free tiers.** Everything runs without cost at low traffic, and the cost of high traffic
  has a limit.
- **Growth by adding capacity.** Origins hold no state that must survive, so more of them,
  or a GPU server behind them, need no redesign.
- **Explicit overload.** A busy service refuses a request quickly and says when to retry.
  Requests do not pile up until they time out.
- **Measured releases.** A new model is released only if it passes the release gate, an
  evaluation on questions that it was not trained on.

It is not a general chat model, and it is not built for many parallel users on free
hardware: one CPU instance writes one answer at a time
([measured speed](audit/PERFORMANCE_BASELINE.md#the-deployed-model)).

## System overview

Dashed lines are used only when the part before them fails, or belong to optional parts.

```mermaid
flowchart LR
    Client["API clients<br/>and coding agents"]
    Browser["Browser"]

    subgraph CF["Cloudflare"]
        UI["Web UI<br/>static files"]
        Worker["Edge Worker<br/>key check, limits, cache,<br/>failover, origin lock"]
        AI["Backup model<br/>Workers AI"]
    end

    Redis[("Upstash Redis<br/>counters, cached answers")]

    subgraph Run["Google Cloud Run, one image"]
        Origin["Origin<br/>FastAPI service with the model<br/>(llama.cpp on CPU)"]
        Tools["Tools service<br/>the same image<br/>without the model"]
    end

    More["Further origins<br/>VM, Hugging Face Space<br/>(optional)"]
    PG[("Neon Postgres<br/>keys, usage, feedback")]
    Copy[("GitHub release<br/>copy of the weights")]
    Hub[("Hugging Face Hub<br/>weights")]

    Browser -->|"page"| UI
    Browser -->|"API calls"| Worker
    Client --> Worker
    Worker <--> Redis
    Worker -->|"questions"| Origin
    Worker -->|"/mcp"| Tools
    Worker -.-> More
    Worker -.->|"no origin answers"| AI
    Origin --> PG
    Tools --> PG
    Origin -->|"at start, SHA-256 checked"| Copy
    Origin -.-> Hub
```

[Implementation status](IMPLEMENTATION_STATUS.md) says which of these parts are live.

## Components

| Component | Responsibility | Code |
| --- | --- | --- |
| Edge Worker | The public entrance. Rejects what no origin has to see, limits callers, answers repeated questions from the cache, and forwards the rest with a shared secret | `deploy/cloudflare-worker/` |
| Web UI | Chat in the browser on the hostname of the API, so it needs no CORS and no host of its own. Chats and the API key stay in the browser | `web/` |
| Origin | The FastAPI service with the model: authentication, documentation search, token budget, admission, generation, check of the code in an answer | `src/fastapi_assistant/` |
| Tools service | The same image without a model (`ENGINE_BACKEND=none`). Serves the two tools at `/mcp`, so that their calls do not wait for an answer that is being written | `deploy/cloudrun/tools.yaml` |
| Backup model | A larger open model on Workers AI. Answers callers of a public demo who send no key, while no origin can be reached | `deploy/cloudflare-worker/src/backup.ts` |
| Redis (optional) | Rate-limit counters, cached answers, and the count for the monthly limit, shared by all Worker isolates | `deploy/cloudflare-worker/src/upstash.ts` |
| Postgres (optional) | API keys per user as hashes, usage events, feedback | `src/fastapi_assistant/storage/` |
| Model pipeline | Writes training rows, trains on Kaggle, runs the release gate, publishes the weights. Runs offline, not in the service | `kaggle/`, `scripts/`, `.github/workflows/` |

## How a request flows

1. Cloudflare serves the files of the web UI directly. Every other request reaches the edge
   Worker.
2. The Worker refuses unknown paths, a missing key where one is required, and bodies over 64
   KiB. None of these wakes an origin.
3. One call to Redis counts the request and looks for a cached answer. A caller over the
   limit gets a 429, a cache hit is answered at once.
4. The Worker forwards the request to the first origin that is available. The origin checks
   the shared secret and the key.
5. A question that is clearly not about FastAPI gets a fixed reply. For any other, the
   origin adds documentation if the request asks for it, and counts the prompt in tokens. A
   prompt that does not fit the context of the model is refused here.
6. The request waits for a free slot, then the model writes the answer, as a stream if the
   client asked for one. When the client leaves, the generation stops.
7. The origin compares the code of the answer with the installed libraries and adds what it
   finds (`api_check`). The Worker passes the answer on and stores it if it may be cached.

[Request lifecycle](architecture/REQUEST_LIFECYCLE.md) has every step and status code, and
the [API reference](API.md) has the endpoints.

## Back-pressure

An origin runs `MAX_CONCURRENCY` generations at a time, one on a CPU. `MAX_QUEUE` more
requests may wait, each for at most `QUEUE_TIMEOUT_S`. Everything beyond that is refused at
once with a 429 and a `Retry-After`, and so is a request whose expected wait is longer than
the timeout. The estimate comes from how long recent generations took.

Each generation has a time budget (`GENERATION_TIMEOUT_S`) that is checked at every token,
so no request can hold the slot for long. A caller that disconnects leaves the queue or
stops its generation.

On Cloud Run the queue matters only in the first seconds of an answer. While the model uses
the CPU fully, Cloud Run holds further requests in front of the instance itself
([ADR-003](architecture/DECISIONS.md#adr-003-cloud-run-with-request-based-billing-and-a-maxscale-cap-as-the-primary-origin)).

## The caching rule

Answers do not depend on the caller, so all callers share one cache. Two rules keep it safe:

- **The cache is no way around authentication.** When keys are required, a hit is served
  only to a key that an origin accepted within the last five minutes
  (`KEY_VERIFIED_TTL_SECONDS`). Any other key goes to the origin. A public demo needs no
  key, so there everybody gets hits.
- **Only an answer that a repeat should get again is stored.** That excludes sampled answers
  (`temperature` above 0), answers that were cut off by the time limit, incomplete streams
  and answers of the backup model.

Each deployed commit has its own namespace in the cache. An answer is therefore never older
than the model, the prompt and the documentation index in use.

## Failure modes

| Failure | What happens |
| --- | --- |
| Origin is at capacity | 429 with `Retry-After`. The edge tries the next origin, if there is one |
| Origin does not answer | The edge tries the next origin and, after three failures in a row, skips this one for 30 s while another is available. Without another origin the backup model answers callers of a public demo who send no key. Everybody else gets a 504 after a timeout, otherwise a 502 |
| The time of the month is used up (`ORIGIN_SECONDS_PER_MONTH`) | Cached answers go on. The backup model answers where it may, other calls get a 503 |
| Tools service does not answer | The edge sends the call to the origin, which has the same tools |
| Model is still loading | `/ready` is 503. A question waits for the load, and gets a 503 if the load fails |
| Copy of the weights is missing or damaged | The origin takes the file from the Hugging Face Hub. A file with a wrong hash is never loaded, and the load is tried again at the next request |
| Redis fails or is not configured | No cache and no monthly limit. Each Worker isolate counts requests itself, so limits are weaker but never off |
| Postgres fails | The static key works. A database key that was accepted recently works for five minutes more (`KEY_CACHE_STALE_S`), any other gets a 503, and so does a rating. Usage events are lost |
| Documentation search fails | The answer is written without documentation, and no question is declined |
| A generation takes too long | The answer ends where it is, marked as cut off, and is not cached |
| A new model is worse | The release gate stops it. Otherwise a revert of `model-release.json` brings the old one back ([model rollback](operations/ROLLBACK.md#model-rollback)) |

## Scaling path

An origin keeps only what it can load or learn again: the model, the documentation index, a
short cache of accepted keys and the ids of its latest answers. Capacity therefore grows by
adding origins. In order of cost:

1. **Cache.** A repeated question does not reach a model. This costs nothing.
2. **More instances of the origin.** Raise `CLOUD_RUN_MAX_INSTANCES`, and with it
   `ORIGIN_SECONDS_PER_MONTH` at the edge, which otherwise stops at the free amount.
3. **More origins.** Add a VM or a Hugging Face Space to `EDGE_ORIGINS`. The edge goes
   through the list in order, on network errors, timeouts, 429, 502, 503 and 504.
4. **A GPU server.** Run vLLM or TGI with the merged model and set `ENGINE_BACKEND=remote`.
   The service keeps authentication, admission, metrics and the API, and the server answers
   several requests at once.
5. **A larger base model.** The pipeline takes another base model (`BASE_MODEL_NAME`), and
   the release gate decides whether the result ships.

What each step costs is in [cost management](operations/COST_MANAGEMENT.md).

## Detailed pages

| Page | Covers |
| --- | --- |
| [System architecture](architecture/SYSTEM_ARCHITECTURE.md) | Modules, external services, state and invariants |
| [Request lifecycle](architecture/REQUEST_LIFECYCLE.md) | One request step by step, streaming, timeouts, status codes |
| [Deployment architecture](architecture/DEPLOYMENT_ARCHITECTURE.md) | The Release pipeline, Cloud Run settings, the container image |
| [Security architecture](architecture/SECURITY_ARCHITECTURE.md) | Trust boundaries and the control at each one |
| [Model pipeline](architecture/MODEL_PIPELINE.md) | Training rows, training, release gate, release of the weights |
| [Decisions](architecture/DECISIONS.md) | Why it is built this way, with the alternatives |
| [Configuration](CONFIGURATION.md) | Every environment variable and its default |
