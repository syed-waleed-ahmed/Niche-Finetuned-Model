# Performance baseline

Every figure is an observed run from a single client, not a statistical benchmark. No
sustained load test has been run, and none should be run against the public deployment
without a plan, a time window and a cost check.

## The deployed model

Measured on 2026-12-29 on the live demo with `v2026.11.14-72d6b37`: ten different questions
to `POST /generate`, streamed, one after another, with the default settings (temperature 0, no
documentation), none answered from the cache. Cloud Run, 2 vCPU and 4 GiB, `maxScale: 1`,
warm instance.

| | Median | Range |
|---|---|---|
| First word at the client | 1.5 s | 1.0 to 5.6 s |
| Tokens per second after that | 15 | 11 to 19 |
| Length of the answer | 102 tokens | 66 to 196 |
| Whole answer | 7.7 s | 5.3 to 17.6 s |

The speed varies between days: over an hour in November 2026, Grafana showed a mean of 7.6
tokens/s for the same model. Limits such as the generation timeout are therefore calculated
with 7.6. Documentation in the prompt adds 5 to 14 s before the first word (five questions on
the same day, 165 to 345 more prompt tokens each).

## First measurements, with TinyLlama

The rest of this document is from 2026-11-13, before the present model. It shows how the
service behaves under a burst, which does not depend on the model. The setup:

- **Edge:** Cloudflare Worker.
- **Origin:** Cloud Run, 2 vCPU and 2 GiB per instance, `maxScale: 2`,
  `containerConcurrency: 4`, `MAX_CONCURRENCY=1`, `MAX_QUEUE=3`.
- **Model:** TinyLlama-1.1B-Chat Q4_K_M with llama.cpp, `n_ctx` 2048.

## Single requests (warm instance)

| Request | Result |
|---|---|
| `GET /health` through the edge | 683 ms (includes edge and TLS setup from the client) |
| `POST /generate`, 64 new tokens, blocking | 8.6 s first call, 6.3 s repeat |
| OpenAI SDK chat completion, 64 tokens | 7.3 s, `finish_reason: length` |
| Native SSE stream, 64-token budget | time to first token 298 ms, 6.8 s total, 65 events |
| OpenAI SDK stream, 48 tokens | time to first token 1.06 s, 5.5 s total |
| `POST /generate` with retrieval, 128 tokens | 521 prompt tokens (retrieved context included) |

Implied decode rate for one request: roughly 8 to 10 tokens per second.

## Concurrency probes

Two controlled, one-off bursts of short requests (32 new tokens each), one minute apart:

| Burst | Outcome | Latencies |
|---|---|---|
| 6 simultaneous, one warm instance | 2 x 200, 4 x 429 | 200s at 3.8 s and 7.2 s; the 429s all at about 10.5 s |
| 4 simultaneous, a minute later | 4 x 200 | 3.5, 5.8, 8.8, 11.9 s (served one after another) |

### What the probes show

1. **One generation at a time per instance.** The 4-request burst finished in a
   staircase, about 3 s per 32-token answer. That is `MAX_CONCURRENCY=1`: the queue
   holds the others, so latency grows linearly with queue position.
2. **Scale-out is not instant.** In the 6-request burst, Cloud Run routed part of the
   burst towards a second instance that was still starting.
   - **What the client saw:** after about 10 seconds, Cloud Run's front end answered
     those requests itself with `429 Rate exceeded.` (plain text, no `Retry-After`).
   - **Why:** a cold instance has to download and load the model before it is ready.
     The application's own queue never saw those requests.
3. **The app's admission control behaves as designed once traffic reaches it.** It
   returned no 429 or 503 in either burst.

### Changes made because of this

- **Edge:** the Worker now rewrites a non-JSON 429, 502, 503 or 504 from the origin's
  platform into the API's JSON error shape (`overloaded` or `upstream_unavailable`).
  It adds `Retry-After: 10` when the platform sent none and logs
  `upstream_normalized: true`. Clients see one error contract, whichever layer refused
  the request.
- **New metrics:** `assistant_queue_wait_seconds` and
  `assistant_time_to_first_token_seconds` make the staircase visible without probing.

### Options not taken (they cost money or need owner approval)

| Option | Effect | Cost |
|---|---|---|
| `minScale: 1` | No cold start for the first instance | An always-allocated instance, billed while idle |
| Higher `maxScale` | More parallel generations during bursts | Raises the worst-case bill |
| Bake weights into the image | Shorter cold start (no 0.7 GB download; about 1 GB for the Qwen release) | Image exceeds Artifact Registry's 0.5 GB free storage |

## After the hardening release (same day)

Measured after PR #13 was deployed (Cloud Run revision built from `b146406`, Worker
from `main`), with the same 64-token requests as above:

| When | Per-request speed at the origin (`x-process-time-ms`) |
|---|---|
| First samples after the deploy | 12.3 to 13.6 s per 64-token answer, about 5 tokens/s |
| Samples a few minutes later | 2.6 to 3.2 s per answer of up to 48 tokens, about 15 to 18 tokens/s |

The code path did not change speed. The CI eval, which runs the same llama.cpp
workload on GitHub runners, has a p50 of 5.8 to 7.0 s per 256-token answer both before
and after the hardening commits. The image's llama.cpp build was a cache hit in both
releases (same base image digest, identical wheel).

The spread therefore comes from the platform: which host an instance lands on, and
how long it has been warm. Plan capacity against the low end, about 5 tokens/s per
request.

## Capacity statement

From this evidence:

- **Concurrency:** the deployment serves about one generation at a time per instance,
  with at most 2 instances.
- **Short bursts:** a burst of a few short requests completes, serially.
- **Larger bursts:** a burst that forces a cold scale-out can see some requests refused
  with 429 and a retry hint while the second instance starts.

No number of supported users is claimed. Establishing one needs a controlled load test
(see `tests/load/k6.js`), with an explicit request budget, against a non-production
copy or an agreed window.
