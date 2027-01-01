# Architecture decisions

Short records of the decisions that shape the system. Each states the context, the
decision, and its consequences, with the files that implement it. Earlier design
notes are in [docs/ARCHITECTURE.md](../ARCHITECTURE.md#decision-log); the findings
referenced as F-nn are in [docs/audit/INITIAL_AUDIT.md](../audit/INITIAL_AUDIT.md).

| ADR | Decision | Status |
| --- | --- | --- |
| [ADR-001](#adr-001-keep-the-current-repository-layout) | Keep the current repository layout | Accepted |
| [ADR-002](#adr-002-serve-a-q4_k_m-gguf-with-llamacpp-on-cpu) | Serve a Q4_K_M GGUF with llama.cpp on CPU | Accepted |
| [ADR-003](#adr-003-cloud-run-with-request-based-billing-and-a-maxscale-cap-as-the-primary-origin) | Cloud Run with request-based billing and a `maxScale` cap | Accepted |
| [ADR-004](#adr-004-a-cloudflare-worker-as-the-edge) | A Cloudflare Worker as the edge | Accepted |
| [ADR-005](#adr-005-upstash-and-neon-are-optional) | Upstash and Neon are optional | Accepted |
| [ADR-006](#adr-006-token-accurate-prompt-budgeting-before-admission) | Token-accurate prompt budgeting before admission | Accepted |
| [ADR-007](#adr-007-weights-are-not-baked-into-the-image) | Weights are not baked into the image | Accepted |
| [ADR-008](#adr-008-fall-back-to-in-isolate-rate-limiting-instead-of-failing-open) | Fall back to in-isolate rate limiting instead of failing open | Accepted |
| [ADR-009](#adr-009-serve-the-origin-over-http2-so-that-client-disconnects-reach-the-app) | Serve the origin over HTTP/2 so that client disconnects reach the app | Accepted |
| [ADR-010](#adr-010-write-the-mcp-endpoint-by-hand) | Write the MCP endpoint by hand | Accepted |

ADR-001 to ADR-008 were recorded on 2026-11-13, ADR-009 on 2026-11-14 and ADR-010 on
2026-12-31. ADR-003 was updated on 2026-12-28 and 2027-01-01.

---

## ADR-001: Keep the current repository layout

**Context.** A restructure into a monorepo layout (`apps/`, `packages/`, `ml/`) was
proposed as a target shape, not as a requirement. The current layout already
separates each concern:

| Concern | Current location | Proposed equivalent |
| --- | --- | --- |
| Inference service | `src/fastapi_assistant/` | `apps/api` |
| Edge Worker | `deploy/cloudflare-worker/` | `apps/edge` |
| Web UI | `web/` | `apps/web` |
| Training, data, eval | `kaggle/`, `scripts/`, `data/`, `eval/`, plus training modules in the package | `ml/` |
| Deployment and CI | `deploy/`, `.github/` | `infra/` |

Many paths are load-bearing:

- `deploy/cloudflare-worker/wrangler.toml` serves `../../web/dist`;
- `ci.yml`, `release.yml` and `security.yml` use `deploy/cloudflare-worker` and `web`
  as working directories and lockfile paths;
- `eval.yml` triggers on files in `src/fastapi_assistant/` by path, for example
  `prompts.py` and `engines/**`, and on `requirements/serve.txt`;
- `Dockerfile` copies `src` and `requirements/serve.txt`, and `.dockerignore`
  excludes `deploy`, `web`, `kaggle`, `data` and `eval` from the build context;
- `config.py` locates `data/` and `outputs/` relative to the repository root;
- `kaggle/pipeline.py` calls `scripts/export_gguf.sh`;
- `deploy/vm/cloud-init.yaml` downloads `deploy/vm/*` by URL from `main`;
- `.github/dependabot.yml` lists directories.

**Decision.** Keep the current layout.

Training, evaluation and serving stay in one Python package because they must share
`prompts.py`, `evaluation.py` and `engines/` (invariant 1 in
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md)). Splitting them into `ml/` and
`apps/api` would need a third shared package and would gain no function.

**Consequences.**
- No churn in CI paths, the Docker context, imports, the VM bootstrap URLs or the
  documentation.
- Training modules (`training.py`, `export.py`) ship as source in the serving package.
  Their heavy dependencies are an optional extra (`[train]` in `pyproject.toml`), and the
  production image installs only the `serve` lock.
- Revisit if a second deployable service or a second model family is added.

---

## ADR-002: Serve a Q4_K_M GGUF with llama.cpp on CPU

**Context.** The origin runs on small CPU instances (Cloud Run, 2 vCPU, 2 GiB;
4 GiB since the Qwen release). The torch + LoRA path needs torch in the image and is slow
on CPU. A GPU server costs money continuously.

**Decision.**
- Merge the adapter into the base model and convert it to GGUF, quantised to
  `Q4_K_M` (about 0.7 GB for TinyLlama-1.1B when this was decided; about 1 GB for the
  deployed Qwen2.5-Coder-1.5B release).
- Serve it with llama-cpp-python (`ENGINE_BACKEND=llamacpp`).
- Keep the torch backend for training-time evaluation, and the `remote` backend for
  a future GPU server.

Implemented in `engines/llamacpp_engine.py`, `scripts/export_gguf.sh` and the
`Dockerfile`.

**Consequences.**
- The image has no torch and no compiler.
- Decoding runs at 8 to 15 tokens/s per request on Cloud Run with the Qwen model
  ([measurements](../audit/PERFORMANCE_BASELINE.md#the-deployed-model)).
- One generation runs at a time per process (an engine lock), so
  `MAX_CONCURRENCY=1`. Capacity grows only with instances or origins.
- The context is 2,048 tokens (`LLAMACPP_N_CTX`), which makes prompt budgeting
  necessary (ADR-006).
- Quantisation changes outputs, so the release gate scores the GGUF on llama.cpp,
  not the fp16 adapter (`eval.yml`).
- llama.cpp is built with `GGML_NATIVE=OFF`, so that an image does not depend on the CPU
  of the machine that built it. What it may use is fixed for each architecture:
  - `amd64`: up to AVX2, which Cloud Run promises. With AVX-512 as well, an answer was
    written only 1 to 6% faster on GitHub's runners (EPYC 9V45 and 9V74, Xeon 6975P-C, two
    threads, December 2026), and a prompt was read 1.2 to 1.8 times as fast. The answers
    were others than those that the release gate had scored, so it stays off.
  - `arm64`: the dot product instructions (`armv8.2-a+dotprod`). On a Neoverse V3 they made
    writing twice as fast (9.8 to 19.5 tokens/s) and reading a prompt three times. Ampere A1,
    Graviton2 and later, Apple silicon and the Raspberry Pi 5 have them. A CPU without them,
    such as that of the Raspberry Pi 4, cannot run the image.

---

## ADR-003: Cloud Run with request-based billing and a maxScale cap as the primary origin

**Context.** The primary origin needs:
- HTTPS without managing servers;
- scale to zero when idle;
- a hard bound on spend. A GCP budget alert notifies but does not stop spending.

**Decision.**
- Run the service on Cloud Run with `run.googleapis.com/cpu-throttling: "true"`
  (request-based billing) and `minScale: 0`.
- Set `maxScale` from `CLOUD_RUN_MAX_INSTANCES` (default 2), with 2 vCPU, 2 GiB (4 GiB
  since the Qwen release) and `containerConcurrency: 4` (8 since the update below).
- Deploy from Release through Workload Identity Federation
  (`deploy/cloudrun/service.yaml`, `.github/workflows/release.yml`,
  `deploy/gcp/bootstrap.sh`).

**Consequences.**
- Worst-case spend is bounded by `maxScale`. Lowering it to 1 is the emergency
  brake.
- Documented capacity is about two concurrent generations; further requests queue up to
  `MAX_QUEUE` and are then rejected with 429
  ([audit](../audit/INITIAL_AUDIT.md#capacity-statement)).
- Cold starts include the GGUF download, hash check and load. The startup probe
  allows up to 240 s. The uptime check of the edge asks every 5 minutes, which usually keeps
  an instance running. Cloud Run may stop an idle one at any time, and the next request then
  meets a cold start.
- Scale-out is not instant. While a second instance starts, Cloud Run's front end
  can refuse requests itself with a plain-text 429
  ([docs/audit/PERFORMANCE_BASELINE.md](../audit/PERFORMANCE_BASELINE.md)); the edge
  rewrites it into the API's JSON error with a `Retry-After`.
- Ingress is `all` with `allUsers` as invoker, so the origin secret, not IAM, is what
  blocks direct use (ADR-004).
- The GCP project must have billing enabled, even within the free tier.

**Update, 2026-12-28: `containerConcurrency` is 8 instead of 4.**
- 4 was exactly one running generation plus `MAX_QUEUE=3` waiting. With those places
  taken, Cloud Run's front end holds the next request itself, for about 10 s, and then
  refuses it with a plain-text 429. The app's own 429, immediate and with a computed
  `Retry-After`, could hardly occur. `/health` calls and `/metrics` scrapes took places
  from the same four.
- The four extra places let such a request reach the app, which answers it. No more
  generations run or wait: `MAX_CONCURRENCY` and `MAX_QUEUE` are unchanged.
- The trade-off: with `maxScale` above 1, Cloud Run scales out later, because it sees
  free places on an instance whose queue is full. It aims at
  [60% of the maximum concurrency](https://docs.cloud.google.com/run/docs/about-instance-autoscaling)
  by default, which is 4.8 requests instead of 2.4, and one instance admits only four
  generations. Scale-out then depends mostly on the CPU load, its other signal, and more
  requests can get a 429 before a second instance starts. With `maxScale` 1, as on the
  live demo, there is nothing to scale out to.

**Update, 2027-01-01: on Cloud Run the eight places are not used while an answer is written.**
- Measured on the live service: a request that arrives while an answer is being streamed waits
  until the answer is finished, whatever it asks for. `/health` took 16.7 s, straight to the
  origin as well as through the edge, and a call of a tool at `/mcp` up to 17.7 s. Without an
  answer beside them they take about half a second. The same image in a container with two
  CPUs answered all of them within 0.12 s beside an answer, so the service does not block.
- It fits what Google calls
  [adaptive concurrency tuning](https://docs.cloud.google.com/run/docs/about-instance-autoscaling):
  for each second in which an instance uses more than 90% of its CPU, Cloud Run gives it one
  request less at a time, and llama.cpp uses both CPUs fully. It cannot be turned off. With
  `maxScale` 1 the next request then waits in front of the instance, for 10 s or 3.5 times the
  usual start of an instance, whichever is longer, and after that gets a 429 from Cloud Run.
- So on Cloud Run the queue and the quick 429 of the service matter only in the first seconds
  of an answer. They work as described on any other host.
- More CPU than llama.cpp uses would avoid it. Four vCPU for two threads use up the free
  vCPU-seconds twice as fast, so it stays as it is for the questions.
- The tools at `/mcp` do not need the model, so they have a service of their own,
  `fastapi-assistant-tools` (`deploy/cloudrun/tools.yaml`): the same image with
  `ENGINE_BACKEND=none`, one vCPU and 1 GiB, at most one instance. The edge asks it first and
  the service with the model if it does not answer. It scales to zero on its own, so the first
  call after a pause waits for its start, which loads no model.

---

## ADR-004: A Cloudflare Worker as the edge

**Context.**
- A scaled-to-zero origin should not wake for scanners, unauthenticated calls or
  oversized bodies.
- Clients need one stable hostname for the API and the UI.
- Several origins should be usable behind it.

**Decision.** Put a Worker in front of the origins (`deploy/cloudflare-worker/src/`).
It does, in order:
1. route allowlisting;
2. a key presence check;
3. a 64 KiB body cap;
4. rate limiting;
5. a shared answer cache with a verified-key rule;
6. ordered failover with a per-isolate circuit breaker;
7. origin-secret injection.

The web UI is served from the same Worker as static assets.

**Consequences.**
- Unknown paths and missing keys are answered without waking the origin.
- The edge has no key store, so the origin remains the authority on key validity.
  A cache hit is served only to a key the origin accepted within 300 s
  (`src/cache.ts`), except on the public demo, where no key is needed.
- Streamed answers are cached too, because the web UI streams by default. The Worker
  splits the stream with `tee()`, lets the runtime pipe one branch to the client, and
  reads the other once, after the end. Copying every chunk in code took 76 to 176 ms of
  CPU time per answer in production, against 2 ms for a stream that is only passed on.
  Two details matter. Reading the second branch with `text()` from the start holds the
  client's chunks back until the end. Without the pipe, a client that leaves goes
  unnoticed, and the origin generates to the end.
- Only the origin knows whether a stream is complete, so it marks one that is
  (`: complete`). Without the mark nothing is stored.
- One hostname serves the UI and the API, so the UI makes same-origin calls.
- Failover and the circuit breaker are unit-tested but have not run in production,
  because only one origin is configured (F-11).
- Release deploys the Worker from `main` (F-10, resolved in #15), so the live Worker
  tracks `main`. A manual deploy is an emergency fallback and lasts until the next
  Release.

---

## ADR-005: Upstash and Neon are optional

**Context.** Each extra managed service adds an account, a credential and a failure
mode. The owner has not created the Upstash credentials (F-03), and the service must
work without them.

**Decision.** The system runs with only the edge and one origin.

| Missing piece | Behaviour | Code |
| --- | --- | --- |
| Upstash not configured | Per-isolate rate limiting; cache `BYPASS` | `src/config.ts` (`upstash: null`), `src/index.ts` |
| Upstash failing at runtime | The same fallback, for that request | `src/index.ts` |
| Neon not configured | Static `API_KEY` only; usage events dropped; feedback logged | `storage/__init__.py` `create_store`, `service.py` `record_usage`, `record_feedback` |
| Optional secrets absent | Release stores `disabled`, which `config.py` treats as unset | `release.yml`, `config.py` `_unset_placeholders` |
| No pgvector | The local documentation index is baked into the image (`BAKE_RAG_INDEX=true`) | `Dockerfile`, `retrieval.py` |

**Consequences.**
- A working deployment needs no database or Redis.
- Until they are configured, there is no shared rate limit, no shared cache, no
  per-user keys and no usage or feedback history.
- When Postgres is configured but unreachable, the static key keeps working and
  per-user keys fail closed with 503 `store_unavailable`, except that a key accepted
  recently works for `KEY_CACHE_STALE_S` (300 s) more (`auth.py`).

---

## ADR-006: Token-accurate prompt budgeting before admission

**Context.** The only guard on prompt size was a 6,000-character cap, but the model
context is 2,048 tokens. Code, identifiers and non-Latin text tokenize densely and
slipped through. llama.cpp then raised, which surfaced as a 500, or as a 200
followed by an in-band error on streams, and wasted an admission slot (F-01).

**Decision.**
- `service.fit` runs before `service.admit` and calls `Engine.fit`
  (`engines/base.py`).
- The llama.cpp engine counts tokens with the loaded tokenizer and over-estimates
  template overhead: 8 tokens per message plus 8 (`engines/llamacpp_engine.py`).
- If fewer than 16 tokens remain, a chat first loses its oldest turns. If the last question
  alone does not fit, the request is rejected with 400 and `code: context_length_exceeded`.
  Otherwise `max_tokens` is clamped to the room left.
- A backstop maps llama.cpp's own overflow error to the same exception.
- Rejections are counted in `assistant_prompt_too_long_total`.

**Consequences.**
- Client mistakes are 4xx, not 5xx.
- Streaming clients get the 400 before any 200.
- Oversized prompts never take a slot.
- Tokenising costs some CPU per request, outside the generation lock.
- The deliberate over-estimate can reject a prompt that would have fit by a few
  tokens.
- A request that arrives while the model loads waits in `fit`, because the
  tokenizer needs the loaded model.
- Engines that cannot measure their context (`remote`) skip the check.
- The character cap stays as a cheap first filter.
- CI asserts the 400 on a token-dense prompt (`ci.yml`, `image` job).

---

## ADR-007: Weights are not baked into the image

**Context.** The GGUF is about 1 GB (0.7 GB for the earlier TinyLlama releases), and
Artifact Registry's free storage is 0.5 GB (F-06). Baking the weights in would make
every stored image exceed it, a small recurring charge. Downloading at start makes the
Hugging Face Hub a runtime dependency and lengthens cold starts.

**Decision.**
- Keep `BAKE_MODEL=false` (the `Dockerfile` default; Release does not override it).
- Download the GGUF at the revision pinned in `model-release.json` on first load, from
  the copy that Release keeps as a GitHub release asset (`GGUF_MIRROR_URL`), or else
  from the Hub. The Hub limits downloads per IP address, and Cloud Run's are shared: on
  2026-12-22 its 429s asked for waits of up to 269 s, past the startup probe's 240 s.
- Verify its SHA-256 (`GGUF_SHA256`) before use, failing closed on a mismatch
  (`hub.py` `verify_sha256`).
- `BAKE_MODEL=true` remains available for deployments where cold-start time matters
  more.

**Consequences.**
- The image stays small, and the Artifact Registry cleanup policy keeps two images.
- Every cold start pays the download and the hash check (covered by the startup
  probe).
- New instances need GitHub or the Hub to be reachable; running ones need neither.
- Integrity comes from the recorded hash rather than the image digest.
- A rollback needs the previous file to still exist on the Hub, which the immutable
  release tags provide, or as a `weights-<model version>` release.

---

## ADR-008: Fall back to in-isolate rate limiting instead of failing open

**Context.** Rate limiting depended entirely on Upstash. Without it the Worker
applied no limit at all, so load was bounded only by `maxScale` and the origin's
admission queue, on a project with billing enabled (F-03).

**Decision.**
- When Upstash is not configured, or its pipeline call fails, count the same fixed
  one-minute window per identity in the isolate's memory: `LocalRateLimiter` in
  `deploy/cloudflare-worker/src/ratelimit.ts`.
- The limiter holds at most 10,000 identities, evicting old windows first.
- Each request logs `rl_scope` (`redis` or `local`).

**Consequences.**
- Rate limiting is never off, and clients see the same `429` and `X-RateLimit-*`
  headers either way.
- It is weaker than a shared limiter:
  - each Cloudflare isolate counts separately, so the effective limit is a multiple
    of the configured one;
  - counts reset when an isolate is recycled.
- Upstash remains the recommended configuration.

## ADR-009: Serve the origin over HTTP/2 so that client disconnects reach the app

**Context.** A generation is the expensive part of a request, and one instance runs one
at a time. When a caller gives up (closes the tab, presses Stop, times out), the
generation should stop. The app could do that (#26), but on the live service it never
learned that the caller had left: Cloud Run does not pass a client's disconnect on to
the container over HTTP/1.1 ([Google's troubleshooting
guide](https://cloud.google.com/run/docs/troubleshooting)); Google recommends HTTP/2 or
WebSockets. Measured after #37, a request sent right behind an abandoned generation
waited 59.8 s (non-streaming) and 58.4 s (streamed), the full `GENERATION_TIMEOUT_S`.

**Decision.**
- The image serves with Hypercorn (`HTTP_SERVER=hypercorn`), which speaks HTTP/1.1
  and cleartext HTTP/2 (h2c) on the same port. Uvicorn remains the default for local
  use (`src/fastapi_assistant/server.py`).
- The Cloud Run service names its port `h2c`, so the front end talks HTTP/2 to the
  container and resets a request's stream when its client goes away.
- The app does not rely on the response layer to end an abandoned request. Both
  `service.complete` and `service.stream` watch the connection themselves; for a
  stream, the watch also closes the engine's generator and releases the slot.
- The Worker aborts its origin request when the incoming request's `signal` aborts
  (`enable_request_signal`).

**Consequences.**
- An abandoned generation stops within a token (streamed requests: within about a
  second) wherever the disconnect is reported, and frees the slot for the next caller.
- Two ASGI servers are supported. HTTP/1.1 clients, probes, the image's health check
  and the other deploy targets (VM, Hugging Face Space) are unaffected, because
  Hypercorn serves both protocols.
- Six pure-Python packages join the serving lock: hypercorn, h2, hpack, hyperframe,
  priority and wsproto (all MIT).
- The HTTP/2 path is covered by `tests/test_http2.py`, which speaks h2c to a real
  Hypercorn server and resets streams. The live effect is measured with
  `scripts/check_abandoned_request.sh`. After #38 the request behind an abandoned
  generation was answered in 1.3 s (non-streaming) and 2.2 s (streamed), against
  59.8 s and 58.4 s before.
- Callers share a connection, so a fault of the server on one request can reach the others.
  Hypercorn 0.18 stopped reading from a connection when it had answered a request before its
  body had come ([report](https://github.com/pgjones/hypercorn/issues/389)).
  `src/fastapi_assistant/server.py` corrects that until the image has Python 3.13, which
  Hypercorn 0.19 needs.
- Rollback: revert the change that set the port name and `HTTP_SERVER`; the service
  then runs as before, without disconnect reporting.

---

## ADR-010: Write the MCP endpoint by hand

**Context.** The documentation search and the API check help with code from any model, so
coding agents should be able to call them. Agents call tools over the Model Context Protocol
(MCP). FastAPI 0.169 can serve MCP itself, with `app.mcp()`, which builds on FastMCP. The
service needs two tools that answer from memory, without a session, a stream or a sign-in of
their own.

**Decision.**
- `POST /mcp` is a route of the service, in `src/fastapi_assistant/mcp.py`: one JSON-RPC
  message in, one JSON response out. No session is kept, so any instance can answer any call.
- It speaks version 2026-07-28, in which every request stands alone, and the two versions
  before it that open with `initialize` (2025-11-25 and 2025-06-18).
- The key, the origin lock, the size limit and the metrics are those of the rest of the API.
  `app.mcp()` does not apply FastAPI dependencies to its tools, so the check of the API key
  would have to be written a second time as a FastMCP authentication provider.
- `app.mcp()` would add 36 packages to the serving lock, for two tools. The endpoint adds none.
- The tests run the official client (`mcp`, a development dependency) against a real server,
  in both forms of the protocol.

**Consequences.**
- A new version of the protocol means a change here. Clients that ask for a version the
  server does not have are told which ones it has.
- Resources, prompts, streams of events and OAuth are not offered. A tool that needs one of
  them is a reason to look at `app.mcp()` again.
- The edge limits their calls apart from the questions, and at most two run at a time.
- The tools can share an instance with the model, as on a server of your own. On Cloud Run they
  have a service without it, because a call would wait there while an answer is written (the
  last update of ADR-003).

## ADR-011: Let another model answer while the origin is away

**Context.** The demo has one origin. A second one with the fine-tuned model is not to be had
for free without limits that defeat it: a Docker Space on Hugging Face needs a paid plan, a
free GPU Space allows a few runs a day (8 for the owner's account on 2027-01-01), and an Oracle
VM may be taken back when it is idle.

**Decision.**
- When no origin can be reached, the edge asks Qwen2.5-Coder-32B on Workers AI. The Worker and
  the account exist already. The free allowance is 10,000 neurons a day, about 150 answers, and
  a call beyond it fails and is not billed on the Workers Free plan.
- It is a backup, not a second model to choose from. The demo is there to show the fine-tuned
  one, so a model that is starting or busy keeps its questions.
- Every answer says which model wrote it: in the body, in `X-Served-By: backup`, and in the web
  UI under the answer. Ratings are not offered, because no origin knows the answer.
- Only callers without a key get it. The edge cannot tell whether a key is valid.

**Consequences.**
- During an outage a visitor gets an answer that is not checked and has no sources. Its quality
  is not measured here.
- The allowance belongs to the account, so other projects on it use it too.
- `/health` at the edge has the status `backup` instead of an error. The Uptime workflow
  asks for `ok`, so an outage still shows there, and `/ready` still fails.
- The questions that it answers are processed by Cloudflare, which carries them to the origin
  anyway.

## ADR-012: Limit the month at the edge, by the time the origins work

**Context.** Google Cloud has no switch that stops spending: a budget only sends emails.
`maxScale 1` bounds the cost, but one instance that is busy for a whole month takes 29 times
the free allowance. Google's own way to stop is to turn off billing for the project, which
stops everything in it.

**Decision.**
- The edge counts how long the origins take for questions and tool calls, and stops asking them
  at `ORIGIN_SECONDS_PER_MONTH`. A refusal at the edge costs nothing, while one of the service
  would start an instance first.
- The limit of the demo is 60,000 s. Cloud Run gives away 90,000 s of an instance with 2 vCPU
  and 4 GiB. The rest is for what the edge does not count: starts without a caller, the scrapes
  of Grafana, `/health`, and the checks that a release makes before it gets traffic.
- The count lives in Redis, next to the rate limits, so all isolates share it.

**Consequences.**
- It is an estimate. Requests that wait for each other are billed once and counted each, and a
  tool call counts as much as if it ran on the larger service. The bill is the truth: compare
  the count with `billable_instance_time` now and then.
- While Redis fails nothing is counted and nobody is stopped. `maxScale 1` and the budget alert
  still hold.
- The owner's key is stopped too. To go on in such a month, raise the variable and deploy.
- The generation of the Uptime workflow and the edge smoke test of a release go through the edge
  with a key. They are counted, and they fail in a month that is used up. That is how the owner
  hears of it. A release is deployed by then.
