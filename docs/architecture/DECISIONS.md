---
description: "Architecture decision records: why the system is built this way, what follows from each decision, and which alternatives were not taken."
---

# Architecture decisions

Why the system is built the way it is, for anyone who wants to change it. Each record states
the context, the decision, what follows from it and what was not chosen. Measurements in a
record are from the time of the decision. `F-01` to `F-21` are findings of the
[initial audit](../audit/INITIAL_AUDIT.md).

| ADR | Decision | Status |
| --- | --- | --- |
| [001](#adr-001-keep-the-current-repository-layout) | Keep the current repository layout | Accepted, 2026-11-13 |
| [002](#adr-002-serve-a-q4_k_m-gguf-with-llamacpp-on-cpu) | Serve a quantized model with llama.cpp on a CPU | Accepted, 2026-11-13 |
| [003](#adr-003-cloud-run-with-request-based-billing-and-a-maxscale-cap-as-the-primary-origin) | Cloud Run with a cap on instances as the primary origin | Accepted, 2026-11-13, extended 2026-12-28 and 2027-01-01 |
| [004](#adr-004-a-cloudflare-worker-as-the-edge) | A Cloudflare Worker in front of the origins | Accepted, 2026-11-13 |
| [005](#adr-005-upstash-and-neon-are-optional) | Redis and Postgres are optional | Accepted, 2026-11-13 |
| [006](#adr-006-token-accurate-prompt-budgeting-before-admission) | Count the prompt in tokens before admission | Accepted, 2026-11-13 |
| [007](#adr-007-weights-are-not-baked-into-the-image) | Download the weights at start | Accepted, 2026-11-13, extended 2026-12-22 |
| [008](#adr-008-fall-back-to-in-isolate-rate-limiting-instead-of-failing-open) | Limit requests in the isolate when Redis is away | Accepted, 2026-11-13 |
| [009](#adr-009-serve-the-origin-over-http2-so-that-client-disconnects-reach-the-app) | HTTP/2 between Cloud Run and the service | Accepted, 2026-11-14 |
| [010](#adr-010-write-the-mcp-endpoint-by-hand) | An MCP endpoint without FastMCP | Accepted, 2026-12-31 |
| [011](#adr-011-let-another-model-answer-while-the-origin-is-away) | A backup model on Workers AI | Accepted, 2027-01-01 |
| [012](#adr-012-limit-the-month-at-the-edge-by-the-time-the-origins-work) | A monthly limit at the edge | Accepted, 2027-01-01 |

Decisions without a record of their own are under [Smaller decisions](#smaller-decisions).

## ADR-001: Keep the current repository layout

**Status.** Accepted, 2026-11-13.

**Context.** A monorepo layout (`apps/`, `packages/`, `ml/`, `infra/`) was proposed.

**Decision.** Keep the layout: service, edge Worker, web UI, training and deployment in a
folder each. Training, evaluation and serving stay in one Python package, because they share
`prompts.py`, `evaluation.py` and `engines/`.

**Consequences.**

- Paths stay valid in the workflows, in `wrangler.toml`, in the `Dockerfile` and in the
  setup of the VM, which downloads files from `main` by URL.
- The serving package contains the source of the training modules. Their heavy dependencies
  are an extra (`[train]`), and the image installs only the `serve` lock.

**Alternatives.** The monorepo layout needs one more package for the shared code. A second
family of models, or a service with code of its own, is a reason to look at it again.

## ADR-002: Serve a Q4_K_M GGUF with llama.cpp on CPU

**Status.** Accepted, 2026-11-13.

**Context.** The free hosts offer small CPU instances. torch with a LoRA adapter makes the
image large and is slow on a CPU.

**Decision.** Merge the adapter into the base model, convert it to GGUF, quantize it to
`Q4_K_M` and serve it with llama-cpp-python (`ENGINE_BACKEND=llamacpp`). The torch backend
stays for the evaluation after training, and the `remote` backend for a GPU server.

**Consequences.**

- The image has neither torch nor a compiler, and the model file is about 1 GB.
- One process writes one answer at a time, so `MAX_CONCURRENCY` is 1. Capacity grows with
  instances and origins
  ([measured speed](../audit/PERFORMANCE_BASELINE.md#the-deployed-model)).
- The context has 2,048 tokens, which makes ADR-006 necessary.
- Quantization changes answers, so the release gate scores the GGUF on llama.cpp.
- llama.cpp is built with `GGML_NATIVE=OFF`, so an image does not depend on the CPU of the
  machine that built it. The `arm64` image uses the dot product instructions
  (`armv8.2-a+dotprod`), which doubled the speed of writing on a Neoverse V3 (9.8 to 19.5
  tokens/s). A CPU without them, such as that of a Raspberry Pi 4, cannot run it.

**Alternatives.**

- A GPU server costs money all the time, also when nobody asks.
- AVX-512 on `amd64` made reading a prompt 1.2 to 1.8 times as fast on three CPUs (December
  2026), but writing only 1 to 6% faster, and the answers differed from those that the
  release gate had scored.

## ADR-003: Cloud Run with request-based billing and a maxScale cap as the primary origin

**Status.** Accepted, 2026-11-13. Concurrency raised on 2026-12-28, tools moved to their own
service on 2027-01-01.

**Context.** The primary origin needs HTTPS without a server to look after, no cost while
idle, and a bound on spending. A budget alert of Google Cloud only sends emails.

**Decision.**

- Run on Cloud Run with request-based billing, `minScale: 0`, and `maxScale` from
  `CLOUD_RUN_MAX_INSTANCES` (default 2), with 2 vCPU and 4 GiB.
- Let eight requests into an instance (`containerConcurrency: 8`): one that runs, three that
  wait, and four that the service refuses itself, at once and with a computed `Retry-After`.
  At 4, Cloud Run held the next request for about 10 s and then refused it in plain text.
- Serve the tools at `/mcp` from a second service, `fastapi-assistant-tools`, with the same
  image but without a model, 1 vCPU, 1 GiB and at most one instance. The edge asks it first,
  and the origin if it does not answer.
- Deploy from the Release workflow through Workload Identity Federation.

**Consequences.**

- `maxScale` bounds the worst case. To lower it to 1 is the emergency brake.
- A cold start downloads, checks and loads the weights, within the 240 s of the startup
  probe. The uptime check of the edge comes every 5 minutes and usually keeps an instance
  running.
- Scaling out is slow. While a second instance starts, Cloud Run can refuse requests itself
  ([measured](../audit/PERFORMANCE_BASELINE.md)). The edge turns that into the error format
  of the API.
- Cloud Run accepts calls from anybody, so the origin secret keeps others out, not IAM.
- While an answer is written, everything else waits. On the live service (2027-01-01)
  `/health` took 16.7 s beside an answer and a tool call up to 17.7 s, against half a second
  without one. The same image in a container with two CPUs answered within 0.12 s. This fits
  Google's
  [adaptive concurrency](https://docs.cloud.google.com/run/docs/about-instance-autoscaling):
  an instance that uses its CPU almost fully gets fewer requests at a time, and llama.cpp
  uses both CPUs fully. So the queue and the quick 429 of the service matter there only in
  the first seconds of an answer.

**Alternatives.**

- More CPU than llama.cpp uses would end that waiting. Four vCPU for two threads use up the
  free vCPU-seconds twice as fast.
- `minScale: 1` avoids cold starts, but the instance is billed while idle.

## ADR-004: A Cloudflare Worker as the edge

**Status.** Accepted, 2026-11-13.

**Context.** Scanners, calls without a key and oversized bodies should not wake an origin
that has scaled to zero. Clients need one address for the API and the web UI, also with
several origins behind it.

**Decision.** Put a Worker in front of the origins. It checks path, key presence and body
size, limits requests, answers from a shared cache, fails over between origins and adds the
origin secret. Its static assets are the web UI.

**Consequences.**

- The web UI calls the API on its own hostname.
- The edge cannot tell whether a key is valid. So it serves a cached answer only to a key
  that an origin accepted within 300 s, except on a public demo, which needs no key.
- Streamed answers are cached too, because the web UI streams. The runtime copies the stream
  with `tee()`, and the copy is read once, at the end. Only the origin knows whether an
  answer is complete, so it marks a complete stream with the comment `: complete`. Nothing
  else is stored.
- The Release workflow deploys the Worker. A manual deployment lasts until the next release.
- Failover and circuit breaker are tested, but only one origin is deployed (F-11).

**Alternatives.** Copying a stream chunk by chunk in the Worker's code took 76 to 176 ms of
CPU time per answer, where the free plan allows 10 ms and a stream that is only passed on
takes 2 ms. Reading the copy with `text()` from the start held back the client's chunks
until the end.

## ADR-005: Upstash and Neon are optional

**Status.** Accepted, 2026-11-13.

**Context.** Each managed service brings another account, another credential and another way
to fail.

**Decision.** The edge and one origin are a complete deployment. Redis and Postgres add to
it.

| Missing | Behaviour |
| --- | --- |
| Redis | Limits per isolate, no cache, no monthly limit |
| Postgres | Only the static `API_KEY`. Usage is dropped, ratings are only logged |
| A value for an optional secret | Release stores the word `disabled`, which the service reads as not set |
| pgvector | The documentation index is in files in the image |

**Consequences.**

- Without them there are no shared limits, no keys per user and no history.
- A failure of either at runtime degrades in the same way. A database key that was accepted
  recently works for `KEY_CACHE_STALE_S` more, and any other gets a 503, never a 401.

**Alternatives.** None recorded.

## ADR-006: Token-accurate prompt budgeting before admission

**Status.** Accepted, 2026-11-13.

**Context.** The context of the model has 2,048 tokens, and the only guard was a limit of
6,000 characters. Code, identifiers and other scripts than Latin need many tokens per
character. Such prompts failed inside llama.cpp, as a 500 or as an error in the middle of a
stream (F-01).

**Decision.**

- Count the prompt with the tokenizer of the model before the request may wait for a slot.
  The tokens of the chat template are estimated too high on purpose: 8 per message and 8
  more.
- At least 16 tokens must remain for the answer. If not, a chat loses its oldest turns
  first. A last question that is too long alone gets a 400 with the code
  `context_length_exceeded`.
- Lower the length of the answer to the room that is left.

**Consequences.**

- A mistake of the client is a 4xx, and a stream gets it before its first byte.
- A prompt that would fit by a few tokens can be refused.
- A request that arrives while the model loads waits here, because the tokenizer comes with
  the model.
- The `remote` backend does not know its context and skips the check.

**Alternatives.** The character limit alone lets dense prompts through. It stays as a cheap
first filter.

## ADR-007: Weights are not baked into the image

**Status.** Accepted, 2026-11-13. Extended by the copy in a GitHub release on 2026-12-22.

**Context.** The model file is about 1 GB, and Artifact Registry stores 0.5 GB for free
(F-06).

**Decision.**

- Download the file when the service starts, at the revision in `model-release.json`, and
  check its SHA-256 before loading it.
- Take it from the copy that Release keeps as an asset of a GitHub release, and from the
  Hugging Face Hub only if that fails. The Hub limits downloads per IP address, which Cloud
  Run's customers share: on 2026-12-22 it asked for waits of up to 269 s, longer than the
  startup probe allows.

**Consequences.**

- The image stays small, and each cold start pays for the download and the check.
- New instances need GitHub or the Hub. Running ones need neither.
- The digest of an image does not identify its weights. The recorded hash does.
- A rollback needs the earlier file, on the Hub under its tag or in its GitHub release.

**Alternatives.** `BAKE_MODEL=true` puts the weights into the image. Starts are faster, and
the storage is billed every month.

## ADR-008: Fall back to in-isolate rate limiting instead of failing open

**Status.** Accepted, 2026-11-13.

**Context.** Limits depended on Redis alone. Without it the Worker let everything through,
on a project with billing enabled (F-03).

**Decision.** When Redis is not configured or does not answer, count the same one-minute
window in the memory of the isolate, for at most 10,000 callers.

**Consequences.**

- Limits are never off, and clients see the same status and headers.
- Each isolate counts alone, so the real limit is a multiple of the configured one, and a
  new isolate starts at zero. Redis stays the recommended setup.
- The request log says which counter was used (`rl_scope`: `redis` or `local`).

**Alternatives.** Letting requests through while Redis is away leaves only `maxScale` and
the queue of the origin as a bound.

## ADR-009: Serve the origin over HTTP/2 so that client disconnects reach the app

**Status.** Accepted, 2026-11-14.

**Context.** An instance writes one answer at a time, so a generation has to stop when its
caller leaves. Over HTTP/1.1, Cloud Run does not tell the container that a client has gone
([Google's guide](https://cloud.google.com/run/docs/troubleshooting)). A request right
behind an abandoned one waited 59.8 s, and 58.4 s behind a stream: the whole time limit.

**Decision.**

- The image serves with Hypercorn, which speaks HTTP/1.1 and cleartext HTTP/2 on one port,
  and the Cloud Run service names its port `h2c`. Uvicorn is the default outside the image.
- The service watches the connection itself while a request waits and while its answer is
  written, for streams as well. It does not rely on the response layer to end a generation.
- The Worker aborts its request to the origin when the client's request is aborted
  (`enable_request_signal`).

**Consequences.**

- An abandoned generation stops at the next token, and its slot is free again. The request
  behind it was answered in 1.3 s, and 2.2 s behind a stream.
  `scripts/check_abandoned_request.sh` repeats the measurement.
- Two servers are supported, and six small packages join the lock. Probes and other hosts
  use HTTP/1.1.
- Callers share a connection, so a fault of the server with one request can reach the
  others. Hypercorn 0.18 stops reading from a connection when it has answered a request
  before its body came, which a 403 or a 405 does
  ([report](https://github.com/pgjones/hypercorn/issues/389)).
  `src/fastapi_assistant/server.py` corrects that: it drops what comes late, counts it for
  the flow control, and empties the queue of a closed stream. Hypercorn 0.19 needs no
  correction, but it needs Python 3.13, and the image has 3.11.

**Alternatives.** Uvicorn speaks only HTTP/1.1. WebSockets, which Google names as the other
way, would change the API.

## ADR-010: Write the MCP endpoint by hand

**Status.** Accepted, 2026-12-31.

**Context.** The documentation search and the API check help with code from any model.
Coding agents call such tools over the Model Context Protocol (MCP). Both tools answer from
memory, without a session, a stream or a sign-in of their own.

**Decision.**

- `POST /mcp` is a route of the service (`src/fastapi_assistant/mcp.py`): one JSON-RPC
  message in, one JSON response out. It keeps no session, so any instance can answer any
  call.
- It speaks version 2026-07-28, in which each request stands alone, and the two before it
  that begin with `initialize` (2025-11-25 and 2025-06-18).
- Key, origin lock, size limit and metrics are those of the rest of the API.

**Consequences.**

- A new version of the protocol means a change here. The tests run the official client
  against a real server.
- Resources, prompts, event streams and OAuth are not offered.
- At most two calls run at a time, and the edge limits them apart from the questions.

**Alternatives.** FastAPI can serve MCP itself with `app.mcp()`, which builds on FastMCP. It
would add 36 packages to the lock for two tools. It does not apply FastAPI's dependencies to
them, so the check of the key would exist twice.

## ADR-011: Let another model answer while the origin is away

**Status.** Accepted, 2027-01-01.

**Context.** The demo has one origin, so an outage turned every question into an error.

**Decision.**

- While no origin can be reached, the edge asks Qwen2.5-Coder-32B on Workers AI. The account
  exists already, 10,000 neurons a day are free, which is about 150 answers, and a call
  beyond that fails and is not billed on the Workers Free plan.
- It is a backup and not a second model to choose. The demo is there to show the fine-tuned
  one, so a model that is starting or busy keeps its questions.
- Every answer names the model that wrote it: in the body, in `X-Served-By: backup`, and in
  the web UI.
- Only callers without a key get it, because the edge cannot tell whether a key is valid.

**Consequences.**

- Such an answer has no documentation, no `api_check` and no rating. It is never cached, and
  its quality is not measured.
- `/health` has the status `backup` then. The Uptime workflow asks for `ok`, so an outage is
  still noticed.
- Cloudflare processes these questions itself.
- Other projects on the account share the allowance.

**Alternatives.** A second origin with the fine-tuned model, for free: a Docker Space on
Hugging Face needs a paid plan, a free GPU Space allowed 8 runs a day (2027-01-01), and an
Oracle VM may be taken back when it is idle.

## ADR-012: Limit the month at the edge, by the time the origins work

**Status.** Accepted, 2027-01-01.

**Context.** Google Cloud has no switch that stops spending. `maxScale: 1` bounds the cost,
but one instance that is busy for a whole month takes 29 times the free allowance.

**Decision.**

- The edge counts how long the origins take for questions and tool calls, and stops asking
  them at `ORIGIN_SECONDS_PER_MONTH`. A refusal there costs nothing, while one of the
  service would start an instance first.
- The demo has 60,000 s, two thirds of the free 90,000 s of an instance with 2 vCPU and 4
  GiB. The rest is for what the edge does not see: starts without a caller, scrapes of the
  metrics, probes and the checks of a release.
- The count is in Redis, so all isolates share it.

**Consequences.**

- At the limit, cached answers still work, and the backup model answers callers without a
  key. Everybody else gets a 503, the owner included, until the variable is raised or the
  month ends.
- The count is an estimate, rather too high than too low: requests that wait for each other
  are billed once and counted each.
- While Redis fails, nothing is counted and nobody is stopped. `maxScale` and the budget
  alert still hold.
- The Uptime workflow and the smoke test of a release need an answer with a key, so they
  fail in such a month. That is how the owner hears of it.

**Alternatives.** Google's own way is to turn off billing for the project, which stops
everything in it.

## Smaller decisions

### Refuse early instead of queueing without a limit

A full queue, or an expected wait over the timeout, is a 429 at once. A queue without a
limit only moves the timeout to the client, and the edge could not try another origin in
time.

### An OpenAI-compatible API

Existing SDKs and tools work unchanged, and a GPU server such as vLLM speaks the same format
behind the service.

### The release manifest is in git

`model-release.json` names the deployed weights by tag and SHA-256. A new model is therefore
a pull request that can be reviewed and reverted, not whatever is newest on the Hub.

### The release gate scores the production backend

A score of the adapter in fp16 says nothing about a broken GGUF. The deployed model scored
0.6716 in fp16 on a GPU and 0.6663 as a GGUF on llama.cpp, on the same 108 questions
([Gate 2](MODEL_PIPELINE.md#gate-2-production-backend-eval)).

### Documentation in the prompt is opt-in

A passage goes into the prompt in the same place where the training rows have their context.
With it, the base TinyLlama named more of the needed APIs (+0.080) but wrote less valid code
(-0.128) and took 58% longer. For the deployed model no gain is proven: 12 fully right
answers of 96 against 9 without. So a request has to ask for it
([measurements](../EVALUATION.md#documentation-in-the-prompt)).

### Passages, not short API entries

Imports and single calls taken from the examples bring the same names into a prompt of a
third of the length. In four variants (December 2026) 6 to 11 of 96 answers were fully
right. Code that parses, uses no invented API and does not fail when it runs was in 35% to
47% of them, against 59% without documentation. The model copies every line it is shown,
also those that do not fit the question.

### Tell the reader what is wrong, do not rewrite the answer

The API check found something in 19 of 96 answers. Written again with documentation, 12 of
the 19 had nothing left to find, but only 2 had every name that the question needs, and 7
had none. The mistake was hidden rather than corrected. So the response names the problem
and similar names that exist (`api_check`). A check without a finding is not shown as a
success either: of 57 answers without a finding whose code did not fail when it ran, 9 were
fully right ([measurements](../EVALUATION.md#correcting-answers-and-reranking-passages)).

### The documentation index decides what is not about FastAPI

The system prompt asks the model to say so, but it answered all 16 such questions of the
evaluation. The similarity of the nearest passage costs about 10 ms and saves a generation.

- To turn away a real question is worse than to answer a strange one. So the limit
  (`OFF_TOPIC_BELOW`, 0.59) is below all 737 questions about FastAPI that it was chosen
  with. The nearest was at 0.618.
- Most questions about other programming therefore pass: 12 of 60 were declined, against 34
  of 40 about everyday matters.
- Questions that name FastAPI or a part of it, such as Pydantic, always pass. So do
  questions in other languages: the embedding model reads only English and rated an Italian
  question about FastAPI at 0.586.
- A new index moves every similarity. CI measures the rule in the image and fails if a
  question about FastAPI is declined.

### Embeddings run on one thread

With more threads, those of ONNX Runtime kept a CPU of the Cloud Run instance busy for 4 to
5 s after each question, and the answer started that much later.

### The app is built by a factory

`create_app` takes the engine, the store and the retriever as arguments. The tests run the
whole HTTP API without a model, a database or a network.
