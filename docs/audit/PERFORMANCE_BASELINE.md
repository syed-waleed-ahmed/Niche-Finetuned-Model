---
description: "Measured speed of the live service: time to the first word, tokens per second, behaviour under a burst, and what can be said about capacity."
---

# Performance baseline

This page holds the measured speed of the live service, for everyone who sets a limit, plans
capacity or compares a change. Each measurement has its date, its model and its setup.

Every figure is an observed run of a single client, not a statistical benchmark. No
sustained load test has been run. Do not run one against the public deployment without a
plan, a time window and a cost check.

## The deployed model

Measured on 2026-12-29 on the live demo.

| Setup | |
| --- | --- |
| Model | `v2026.11.14-72d6b37`, Q4_K_M, llama.cpp |
| Origin | Cloud Run, 2 vCPU and 4 GiB, `maxScale: 1`, warm instance |
| Requests | Ten different questions to `POST /generate`, streamed, one after another, with the default settings (temperature 0, no documentation); none answered from the cache |

| Result | Median | Range |
| --- | --- | --- |
| First word at the client | 1.5 s | 1.0 to 5.6 s |
| Tokens per second after that | 15 | 11 to 19 |
| Length of the answer | 102 tokens | 66 to 196 |
| Whole answer | 7.7 s | 5.3 to 17.6 s |

- **Documentation in the prompt** adds 5 to 14 s before the first word: five questions on
  the same day, with 165 to 345 more prompt tokens each.
- **The speed differs between days.** Over an hour in November 2026, Grafana showed a mean
  of 7.6 tokens per second for the same model. Limits such as the generation timeout are
  calculated with 7.6.

## Measurements with TinyLlama

Made on 2026-11-13 and 2026-11-14, with the models that were live then. The speed is not
that of the present model. How the service behaves under a burst does not depend on the
model.

| Setup | |
| --- | --- |
| Model | TinyLlama-1.1B-Chat Q4_K_M, llama.cpp, `n_ctx` 2048 |
| Origin | Cloud Run, 2 vCPU and 2 GiB per instance, `maxScale: 2`, `containerConcurrency: 4`, `MAX_CONCURRENCY=1`, `MAX_QUEUE=3` |
| Edge | Cloudflare Worker |

### Single requests

On a warm instance:

| Request | Result |
| --- | --- |
| `GET /health` through the edge | 683 ms, with the TLS setup of the client |
| `POST /generate`, 64 new tokens, not streamed | 8.6 s first call, 6.3 s repeat |
| OpenAI SDK chat completion, 64 tokens | 7.3 s, `finish_reason: length` |
| Native SSE stream, at most 64 tokens | First token after 298 ms, 6.8 s in total, 65 events |
| OpenAI SDK stream, 48 tokens | First token after 1.06 s, 5.5 s in total |
| `POST /generate` with documentation, 128 tokens | 521 prompt tokens with the documentation |

That is about 8 to 10 tokens per second for one request.

### Concurrency probes

Two single bursts of short requests, 32 new tokens each, one minute apart:

| Burst | Outcome | Latency |
| --- | --- | --- |
| 6 at once, one warm instance | 2 x 200, 4 x 429 | The 200s after 3.8 s and 7.2 s, all 429s after about 10.5 s |
| 4 at once, a minute later | 4 x 200 | 3.5, 5.8, 8.8 and 11.9 s |

- **One generation at a time per instance.** The four requests finished one after another,
  about 3 s for each answer of 32 tokens. The queue holds the others, so latency grows with
  the place in the queue.
- **A second instance does not help at once.** Cloud Run sent a part of the six requests to
  an instance that was still downloading and loading the model. After about 10 s its front
  end refused them itself, with `429 Rate exceeded.` in plain text and without
  `Retry-After`. The queue of the application never saw them.
- **The application refused nothing** in either burst.

Two changes followed. The edge turns a 429, 502, 503 or 504 of the platform that is not JSON
into the JSON error of the API, with `Retry-After: 10` if the platform sent none
(`upstream_normalized: true` in its log). The metrics `assistant_queue_wait_seconds` and
`assistant_time_to_first_token_seconds` show the queue without a probe.

### After the hardening release

The same requests on the same day, after #13 was deployed (Cloud Run revision built from
`b146406`):

| When | Time at the origin (`x-process-time-ms`) | Speed |
| --- | --- | --- |
| First samples after the deployment | 12.3 to 13.6 s per answer of 64 tokens | About 5 tokens per second |
| A few minutes later | 2.6 to 3.2 s per answer of up to 48 tokens | About 15 to 18 tokens per second |

The release did not change the speed of the code. The evaluation in CI, which runs the same
llama.cpp work on GitHub's runners, had a median of 5.8 to 7.0 s per answer of 256 tokens
before and after it, and both releases used the identical llama.cpp wheel. The difference
comes from the platform: the host that an instance gets, and how long it has been warm. Plan
with the low end.

### Abandoned requests and cached answers

Measured live on 2026-11-14:

| Case | Time |
| --- | --- |
| Request sent right behind an abandoned generation, origin on HTTP/1.1 | 59.8 s (not streamed), 58.4 s (streamed) |
| The same with the origin on HTTP/2 ([ADR-009](../architecture/DECISIONS.md#adr-009-serve-the-origin-over-http2-so-that-client-disconnects-reach-the-app)) | 1.3 s (not streamed), 2.2 s (streamed, twice) |
| First token in the web UI after Stop and a new question, HTTP/2 | 0.8 s |
| Repeated request, answered from the edge cache | 0.24 s, against 3.9 s the first time |

## Ways to more capacity

| Option | Effect | Cost |
| --- | --- | --- |
| `minScale: 1` | No cold start for the first instance | An instance that is billed while idle |
| Higher `maxScale` | More generations at the same time in a burst | A higher worst case ([cost](../operations/COST_MANAGEMENT.md#the-hard-limits)) |
| Weights in the image | A shorter cold start, without the download (0.7 GB with TinyLlama, about 1 GB with the deployed model) | The image exceeds the free 0.5 GB of Artifact Registry |

The live service uses none of them.

## Capacity statement

- **At the same time:** one generation per instance. The live service has at most one
  instance with the model, and the bursts were measured with at most two.
- **Short bursts:** a few short requests complete one after another.
- **Larger bursts:** requests beyond the queue get a 429 with a retry hint. Where a second
  instance is allowed, requests can also be refused while it starts.

No number of supported users is claimed. That needs a load test with control
(`tests/load/k6.js`), a fixed number of requests, and a copy of the service or an agreed
time window.
