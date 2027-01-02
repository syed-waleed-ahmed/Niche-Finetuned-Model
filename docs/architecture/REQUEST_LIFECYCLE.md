---
description: "The way of one request through the edge Worker and the origin: every step, the source of every status code, streaming, and the time limits."
---

# Request lifecycle

This page follows one `POST /v1/chat/completions` request from the edge Worker to the engine
and back, in the order in which the code runs. It is for engineers who debug or change this
path. What a client sees is in the [API reference](../API.md).

- The **edge Worker** is the Cloudflare Worker that receives every request
  (`deploy/cloudflare-worker/src/`).
- An **origin** is a server behind it that runs the FastAPI service
  (`src/fastapi_assistant/`).
- The **tools service** is the same service without the model. It answers `/mcp`.
- The **backup model** is a model on Cloudflare Workers AI that answers while no origin can.

Values are those of the deployment, from `wrangler.toml` and `deploy/cloudrun/service.yaml`.
[Timeouts and budgets](#timeouts-and-budgets) also has the defaults of the code.

## Sequence

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant W as Edge Worker
    participant R as Upstash Redis
    participant O as Origin checks
    participant A as Admission
    participant E as Engine (llama.cpp)

    C->>W: POST /v1/chat/completions
    Note over W: path, key present, size of the body
    opt refused
        W-->>C: 404, 405, 401 or 413
    end
    W->>R: one pipeline: count the request, read answer, key marker and month
    R-->>W: values (without Redis the isolate counts by itself)
    opt over the rate limit
        W-->>C: 429 rate_limited
    end
    opt stored answer, and the key is known or not needed
        W-->>C: 200, X-Cache HIT
    end
    W->>O: forward with X-Origin-Secret and X-Request-ID
    opt no origin answers
        W-->>C: answer of the backup model, or 502, 503, 504
    end
    Note over O: origin secret, size, key, schema
    opt refused
        O-->>C: 403, 413, 401 or 400
    end
    opt certainly not about FastAPI
        O-->>C: 200 with a fixed reply
    end
    Note over O: shorten the conversation, count the tokens of the prompt
    O->>A: ask for a slot
    opt no slot
        A-->>C: 429 or 503 overloaded
    end
    A->>E: generate in a worker thread
    alt stream
        E-->>C: one chunk per token
    else JSON
        E-->>O: whole text
    end
    Note over O: slot free again, check the code of the answer
    O-->>C: last chunk or JSON body, with api_check
    W-)R: after the response: store key marker and answer
```

Responses of the origin pass through the edge Worker, which the diagram leaves out.

## Edge steps

All steps are in `handle` in `src/index.ts`, with the details in the files named here.

| Step | What happens | Code |
| --- | --- | --- |
| 1. Route | `/metrics` and paths outside the API get 404. `/mcp` takes only `POST` and `OPTIONS`, others get 405. The files of the web UI never reach the Worker: Cloudflare serves them from `web/dist` | `routes.ts` |
| 2. Key present | `/generate`, `/v1/*` and `/mcp` without a key get 401 while `REQUIRE_API_KEY` is true. The edge does not know whether a key is valid, the origin does | `identity.ts` |
| 3. Identity | The bucket of the rate limit is a hash of the key, otherwise the client's IP address. `/mcp` has a bucket of its own | `identity.ts` |
| 4. Body | Read up to `MAX_REQUEST_BYTES`, above that 413. A declared length is refused before reading. The body is kept, so that it can be hashed for the cache and sent to a second origin | `body.ts` |
| 5. Redis | One pipeline call counts the request (`rl:`) and reads the stored answer (`c:`), the key marker (`kv:`) and the work of the month (`work:`), as far as the request needs them | `upstash.ts` |
| 6. Rate limit | 429 above the limit, with `Retry-After`. If Redis fails or is not configured, each isolate counts in its memory | `ratelimit.ts` |
| 7. Cache | A stored answer ends the request here ([The cache](#the-cache)) | `cache.ts` |
| 8. Origins | The request goes to the first origin that is available ([Failover](#failover)) | `proxy.ts` |
| 9. Backup model | It answers when no origin could, for callers who may have it ([Backup model](#backup-model)) | `backup.ts` |
| 10. Platform errors | A 429, 502, 503 or 504 that is not JSON comes from the platform in front of the origin. The edge sends the same status as a JSON error, with the platform's `Retry-After` or 10 s, and logs `upstream_normalized` | `index.ts` |
| 11. Headers | Removes headers of the platform, adds `X-Cache`, `X-Served-By`, `X-Request-ID`, `nosniff` and the rate-limit headers, and rewrites `Location` to the edge's host name | `http.ts`, `proxy.ts` |
| 12. Write-back | After the response (`waitUntil`) the key marker and the answer go to Redis | `cache.ts`, `stream.ts` |

`X-Request-ID` is the client's own value if it has only letters, digits and `._:-` and at
most 128 characters, otherwise a new UUID. Origin and edge log it, which is how a request is
followed through both.

### The cache

A request can be answered from the cache if all of this is true:

- it is a `POST` to `/generate` or `/v1/chat/completions` with a JSON object as its body;
- `temperature` is absent, null or 0, and `stream` is absent, null or a boolean;
- it does not come from a web page on another site, because a stored answer has no CORS
  headers;
- Redis answered.

The entry is found by `MODEL_VERSION` and a hash of path and body, so a stream and a JSON
answer are two entries. When keys are required, a hit is served only if the key has a
marker: an origin accepted it within the last `KEY_VERIFIED_TTL_SECONDS` (300). Any other
key goes to the origin. The marker is written when such a request gets a 2xx answer from an
origin.

An answer is stored for `CACHE_TTL_SECONDS` (one day) if it is a JSON body of up to 64 KiB
with status 200, or a complete stream of up to 256 KiB. An origin prevents it with
`Cache-Control: no-store`, which it sends when an answer was cut off by the time limit.

### Failover

`/mcp` goes to `TOOLS_ORIGINS` first and then to `ORIGINS`, every other path to `ORIGINS`.
They are tried in the order of the list.

- **Next origin.** A network error, a timeout, or a 429, 502, 503 or 504 sends the request
  to the next one. The response of the last one is returned, whatever it is. A deployment
  with one origin therefore passes its 429 and 503 to the client.
- **Circuit breaker.** Three network errors or timeouts in a row open the circuit of an
  origin for 30 s. It is then skipped while another one is available. If all are open, the
  [backup model](#backup-model) answers where it may, and for other callers all origins are
  tried. Any HTTP response closes a circuit, even a 503. The state belongs to one isolate,
  and the tools service has a breaker of its own.
- **Added headers.** `X-Origin-Secret`, `X-Request-ID` and `X-Forwarded-For`. Headers with
  which a client could pretend to be the edge are removed.

### Monthly limit

The edge adds up how long the origins work on questions and tool calls in a month, from
asking an origin to the end of its answer. Above `ORIGIN_SECONDS_PER_MONTH` (60,000) it
sends them no more of these requests until the next month, which starts at midnight Pacific
Time. The backup model answers where it may, and other callers get a 503 of the type
`monthly_limit`. Without Redis there is no count and no limit
([ADR-012](DECISIONS.md#adr-012-limit-the-month-at-the-edge-by-the-time-the-origins-work)).

### Backup model

`BACKUP_MODEL` answers when no origin sent a response, when the last response is an error of
the platform (not JSON, and not a 429), when every circuit of `ORIGINS` is open, or when the
month is used up. In the last two cases the origins are not asked at all.

It answers only on a public deployment (`REQUIRE_API_KEY=false`), only callers without a
key, and not web pages on other sites. It refuses `stop`, `tools`, `functions` and
`response_format`. The answer has at most 384 tokens, comes in one piece even for a stream,
and is not cached. If the backup model fails too, the client gets the error that it would
have had without it
([ADR-011](DECISIONS.md#adr-011-let-another-model-answer-while-the-origin-is-away)).

## Origin steps

Middleware runs first, from the outside in: `request_context`, `BodySizeLimitMiddleware`,
`CORSMiddleware`. The route handler is `chat_completions` in `api.py`.

| Step | What happens | Code |
| --- | --- | --- |
| 1. Origin lock | With `ORIGIN_SHARED_SECRET` set, a request without the same `X-Origin-Secret` gets 403. `/health`, `/ready` and `/metrics` are exempt | `api.py` `request_context` |
| 2. Body | 413 above `MAX_REQUEST_BYTES`, before JSON and key are looked at. The rest of the body is then read and dropped, up to 10 MiB or 10 s, because some clients read the answer only after they have sent everything | `limits.py` |
| 3. Key | The static `API_KEY`, otherwise a lookup in Postgres with a cache of `KEY_CACHE_TTL_S` (60 s). 401 for a wrong key. `PUBLIC_DEMO=true` lets callers without a key in | `auth.py` |
| 4. Schema | A wrong field or a last message above `MAX_INPUT_CHARS` is a 400. So is malformed JSON, which is refused even before step 3 | `schemas.py`, `api.py` |
| 5. Scope | If a documentation index is loaded, a question that is certainly not about FastAPI gets a fixed reply, without slot and model. An error in this check lets the question pass | `scope.py` |
| 6. Retrieval | Only if `RAG_ENABLED` is true (it is false on Cloud Run). `/generate` has the field `use_retrieval` for it. An error means no documentation, not a failed request | `service.py` `retrieve` |
| 7. Conversation | System and developer messages of the client are dropped, and the last `MAX_CHAT_TURNS` messages are kept, fewer if they are longer than `MAX_INPUT_CHARS` together. The last one must come from the user, otherwise 400 | `prompts.py` `normalize_chat` |
| 8. Token budget | Counts the prompt with the model's tokenizer. With less than 16 tokens left in the context window, the conversation loses its oldest turns. If the last question alone is too long, it is a 400 with the code `context_length_exceeded`. Otherwise `max_tokens` is lowered to what fits | `service.py` `fit_chat` |
| 9. Admission | `MAX_CONCURRENCY` generations run and `MAX_QUEUE` requests wait. A full queue, or an expected wait above `QUEUE_TIMEOUT_S`, is a 429 at once. A wait that reaches this time is a 503 | `admission.py` |
| 10. Generation | In a worker thread that holds the slot. Every token checks the time limit and whether the client is still there | `service.py`, `engines/` |
| 11. Answer check | After the slot is free again, the code of the answer is compared with the installed libraries (`api_check`). An error in the check leaves the result out | `service.py` `check` |
| 12. Response | JSON, or the last events of the stream. Usage is written in a background task after it | `api.py` |

Three details matter when you debug:

- **While the model loads**, a request waits in step 8, because counting needs the
  tokenizer. If loading fails, it gets a 503 `model_not_ready` with `Retry-After: 30`.
- **While Postgres is away**, a database key that was accepted recently works for
  `KEY_CACHE_STALE_S` (300 s) more. Any other database key gets a 503 `store_unavailable`.
  The static key is not affected.
- **If neither `API_KEY` nor `DATABASE_URL` is set**, the origin asks nobody for a key.

### Other endpoints

`POST /generate` takes the same way. It has one question instead of a conversation, so step
7 does not apply and step 8 has no turns to leave out. Its errors have FastAPI's shape
(`{"detail": ...}`), and an invalid request is a 422.

`POST /mcp` passes the same checks at the edge and steps 1 to 3 of the origin, and then ends
in `mcp.py`. It needs no slot, because no tool uses the model. Two calls run at a time, and
one that waits longer than 5 s is told that the server is busy. An error that an agent can
put right, such as a missing argument, is a result with `isError`, so that its model reads
it. Errors of the protocol are JSON-RPC errors.

## Where status codes come from

The [API reference](../API.md#errors) says what each code means for a client. This table
says which part sends it. "Edge, for the platform" is step 10 of the edge. A 200 comes from
the part that `X-Served-By` names.

| Status | Type | Sent by | Condition | Code |
| --- | --- | --- | --- | --- |
| 400 | `invalid_request_error` | Origin | Steps 4, 7 and 8 | `api.py`, `prompts.py` |
| 401 | `authentication_error` | Edge | No key while one is required | `index.ts` |
| 401 | `authentication_error` | Origin | Key missing or wrong | `auth.py` |
| 403 | `detail` only | Origin | Wrong or missing `X-Origin-Secret` | `api.py` |
| 403 | `detail` only | Origin | `/mcp` called by a web page whose site is not allowed | `mcp.py` |
| 404 | `not_found` | Edge | `/metrics` or an unknown path | `routes.ts` |
| 404 | `not_found` | Origin | A rating for a request id without an answer | `service.py` |
| 405 | `method_not_allowed` | Edge | `/mcp` with a method other than `POST` | `index.ts` |
| 413 | `request_too_large` | Edge | Body above the limit | `body.ts` |
| 413 | `invalid_request_error` | Origin | The same, for a request that the edge let through or never saw | `limits.py` |
| 422 | `detail` list | Origin | Invalid request to `/generate` | `schemas.py` |
| 429 | `rate_limited` | Edge | Requests per minute used up | `ratelimit.ts` |
| 429 | `overloaded` | Origin | Queue full, or the expected wait is too long | `admission.py` |
| 429 | `overloaded` | Edge, for the platform | Cloud Run refuses: an instance is starting, or has been busy for too long | `index.ts` |
| 499 | `client_closed_request` | Edge or origin | The client left before its answer. Only in logs and metrics | `index.ts`, `service.py` |
| 500 | `server_error` | Origin | The engine failed | `api.py` |
| 500 | `edge_error` | Edge | Uncaught exception in the Worker | `index.ts` |
| 502 | `upstream_unavailable` | Edge | No origin configured, or the last attempt failed on the network | `index.ts` |
| 502, 503, 504 | `upstream_unavailable` | Edge, for the platform | The platform answered instead of the origin | `index.ts` |
| 503 | `monthly_limit` | Edge | The time of the month is used up. No `Retry-After` | `index.ts` |
| 503 | `overloaded` | Origin | No slot within `QUEUE_TIMEOUT_S` | `admission.py` |
| 503 | `model_not_ready` | Origin | The model could not be loaded | `api.py` |
| 503 | `store_unavailable` | Origin | Postgres is away: a key cannot be checked or a rating not stored | `auth.py`, `service.py` |
| 504 | `upstream_timeout` | Edge | The last attempt sent no headers within `ORIGIN_TIMEOUT_MS` | `proxy.ts` |

Errors of the edge are `{"error": {"message", "type"}}`. Errors of the origin have a `code`
too under `/v1/*`, and are `{"detail": ...}` elsewhere.

## Streaming

- **Slot first.** The origin waits for its slot before it starts the response. A 429 or 503
  is therefore a real status and never an event in a stream.
- **Chunks.** The first has the role, then comes one per token, then one with
  `finish_reason` and `api_check`, then `data: [DONE]`. `stream_options.include_usage` adds
  one with the token counts. `/generate` sends the events `token`, `done` and `error`
  instead. The slot is free as soon as the engine ends, before the last chunks go out.
- **Mark of a complete stream.** The comment line `: complete` comes before the last event
  if the answer is whole or ended at its token limit. It is missing after the time limit or
  an error. The edge needs it, because the status is long sent by then and the OpenAI format
  calls a timeout `length` too. SSE clients skip comments.
- **Errors after the start** are events in the stream, of the type `invalid_request_error`
  (`context_length_exceeded`) or `server_error`. Under `/v1`, `[DONE]` follows.
- **At the edge.** The body passes through without waiting. On a cache miss a copy is read
  once, after the stream has ended. It is stored only with `: complete`, with the last event
  of the endpoint at its end, and without an error event. Keep it so: code that runs for
  every chunk does not fit the CPU time of the free plan. A hit sends the stored text at
  once.

### When the client leaves

A disconnect has to reach the engine, or it computes an answer for nobody and the next
request waits. On Cloud Run that takes three steps:

1. The Worker aborts its request to the origin and logs `client_gone` with the status 499. A
   copy for the cache is dropped after 250 ms.
2. Cloud Run resets the HTTP/2 stream to the container. Over HTTP/1.1 it would not tell the
   container, so the image serves cleartext HTTP/2 with Hypercorn
   ([ADR-009](DECISIONS.md#adr-009-serve-the-origin-over-http2-so-that-client-disconnects-reach-the-app)).
3. The service cancels the engine at its next token. If a stream has not ended one second
   later, the service closes it and frees the slot itself.

A request that still waits for a slot leaves the queue, and the engine never starts for it.
To measure the way on a running service, use `scripts/check_abandoned_request.sh`.

## Timeouts and budgets

| Limit | Deployed | Default in the code | Covers |
| --- | --- | --- | --- |
| `REDIS_TIMEOUT_MS` | 2 s | constant | One pipeline call to Upstash |
| `ORIGIN_TIMEOUT_MS` | 150 s | 60 s | Wait for the headers of one origin, never the body of a stream |
| Backup model | 45 s | constant | One call to Workers AI |
| `QUEUE_TIMEOUT_S` | 60 s | 30 s | Wait for a slot |
| `MAX_CONCURRENCY` | 1 | 1 | Generations at a time in one instance |
| `MAX_QUEUE` | 3 | 8 | Requests that wait for a slot |
| `GENERATION_TIMEOUT_S` | 60 s | 120 s | One generation. The answer ends there |
| `MAX_NEW_TOKENS_LIMIT` | 384 | 1,024 | The largest `max_tokens` that is served |
| `LLAMACPP_N_CTX` | 2,048 | 2,048 | Tokens of prompt and answer together |
| `MAX_REQUEST_BYTES` | 65,536 | 65,536 | The body of a request, at the edge and at the origin |
| `MAX_INPUT_CHARS` | 6,000 | 6,000 | The last message, and the whole conversation that is kept |
| `MAX_CHAT_TURNS` | 6 | 6 | Messages of a conversation that are kept |
| `DISCONNECT_GRACE_S` | 1 s | constant | From the disconnect to the forced end of a stream |
| `timeoutSeconds` | 300 s | none | The whole request on Cloud Run, with its stream |

An origin that answers in JSON sends its headers only after the generation. Queue and
generation must therefore end before the edge gives up:

```text
QUEUE_TIMEOUT_S + GENERATION_TIMEOUT_S < ORIGIN_TIMEOUT_MS
60 s            + 60 s                 < 150 s
```

Keep this true when you change one of the three, or clients get a 504 for answers that are
almost ready. At 7.6 tokens per second, the slowest hour measured, the 384 tokens take about
50 seconds. A slower answer ends at 60 s. Both reach the client with the `finish_reason`
`length`.

[Configuration](../CONFIGURATION.md) describes every variable of the origin, and
`deploy/cloudflare-worker/README.md` those of the edge.
