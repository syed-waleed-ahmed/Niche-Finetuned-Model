# Edge Worker

`fastapi-assistant-edge` is the Cloudflare Worker that receives every request and passes it
to the origins, the services that run the model. This page is for whoever configures,
changes or deploys it. What a client sends and gets is in the [API
reference](../../docs/API.md), and the reasons for the design are in
[ADR-004](../../docs/architecture/DECISIONS.md#adr-004-a-cloudflare-worker-as-the-edge).

## Request flow

A request for a file of the web UI (`/`, `/assets/*`, `/favicon.svg`) is answered by
Cloudflare from `web/dist` and never runs this code. Everything else goes through these
steps:

1. **Route.** `/metrics` and unknown paths get a 404. `/mcp` takes `POST` only, other
   methods get a 405.
2. **Key.** With `REQUIRE_API_KEY=true`, `/generate`, `/v1/*` and `/mcp` get a 401 without
   `X-API-Key` or `Authorization: Bearer`. The edge sees only that a key is there. The
   origin decides whether it is valid. CORS preflights need no key.
3. **Size.** A body over `MAX_REQUEST_BYTES` gets a 413.
4. **Redis.** One pipeline counts the request and reads what the next steps need: the cached
   answer, the marker of an accepted key, and the work of the month.
5. **Rate limit.** Over the limit: 429 of the type `rate_limited`, with `Retry-After`.
6. **Cache.** A hit is answered from Redis, for `stream: true` as an event stream that
   arrives in one piece.
7. **Origin.** The request is [forwarded](#origins-and-failover) with `X-Origin-Secret`,
   unless the [monthly limit](#monthly-limit) is reached.
8. **Backup.** Without a usable answer from an origin, the [backup model](#backup-model) is
   asked where that is allowed.

Writes to Redis happen in `waitUntil`, so no caller waits for them. Each request writes one
JSON line to the log. Its fields are in the [runbook](../../docs/operations/RUNBOOK.md).

## Origins and failover

Origins are asked in the order of `ORIGINS`. Calls to `/mcp` go to `TOOLS_ORIGINS` first,
then to `ORIGINS`.

- The next origin is asked after a network error, a timeout, or a 429, 502, 503 or 504. Any
  other status is returned as it is.
- The timeout (`ORIGIN_TIMEOUT_MS`) covers the wait for the response headers. A stream that
  has started is passed on without buffering and never retried.
- An origin with 3 network errors or timeouts in a row is skipped for 30 seconds while
  another one is available. Each isolate (a running copy of the Worker) counts for itself.
- A 429, 502, 503 or 504 that is not JSON comes from the platform in front of an origin. The
  edge turns it into the JSON error format and adds `Retry-After: 10` if it is missing.
- When the client disconnects, the request to the origin is aborted too, so that it can stop
  generating.

## Rate limits

Requests are counted in fixed windows of one minute, per API key or, without one, per IP
address. Public paths are always counted per IP address, and `/mcp` is counted apart from
everything else. In Redis a key appears only as the first 32 hex characters of its SHA-256.
The key itself is never stored or logged.

Without Upstash, or when it does not answer within 2 seconds, the isolate counts in its own
memory and the cache is bypassed. That limit is weaker, because every isolate counts
separately and forgets its counts when it is recycled
([ADR-008](../../docs/architecture/DECISIONS.md#adr-008-fall-back-to-in-isolate-rate-limiting-instead-of-failing-open)).

## Cache safety

All callers share the cache, but only an origin can validate a key. Keep these rules when
you change `src/cache.ts` or `src/stream.ts`.

**What is looked up.** `POST /generate` and `POST /v1/chat/completions`, except a request:

- with a `temperature` above 0, because a repeat is meant to differ;
- from a page on another origin, because a hit has no CORS headers and the browser would
  refuse it.

**The key** is `c:{MODEL_VERSION}:{sha256(path + canonical JSON)}`. Canonical JSON has
sorted object keys, so their order does not matter. Every field counts, but `stream` absent,
`null` and `false` are the same. `stream: true` has an entry of its own.

**Who gets a hit.** With `REQUIRE_API_KEY=true`, only a key with the marker `kv:{identity}`.
It is written after an origin answered that key with a 2xx, and lives for
`KEY_VERIFIED_TTL_SECONDS`. A revoked key loses the cache within that time. With
`REQUIRE_API_KEY=false` everybody gets hits.

**What is stored.** Only a 200 without `Cache-Control: no-store`, which an origin sets on an
answer that was cut off:

- JSON up to 64 KiB;
- an event stream up to 256 KiB, if it is complete: it has the comment line `: complete`,
  ends with the last event of its endpoint (`event: done`, or `data: [DONE]` on `/v1`) and
  contains no error event. If the client leaves more than 250 ms before the end, nothing is
  stored.

An answer is replayed as it was. The `request_id` or completion `id` in it belongs to the
request that it was generated for, and a rating names that answer. The header `X-Request-ID`
is that of the current request.

To drop every cached answer, deploy with another `MODEL_VERSION`.

## Monthly limit

`ORIGIN_SECONDS_PER_MONTH` limits how long the origins work for questions and tool calls in
a month, so that Cloud Run stays inside its free allowance
([COST_MANAGEMENT.md](../../docs/operations/COST_MANAGEMENT.md#the-hard-limits),
[ADR-012](../../docs/architecture/DECISIONS.md#adr-012-limit-the-month-at-the-edge-by-the-time-the-origins-work)).

- The time from asking an origin to the end of its answer is added to `work:{YYYY-MM}` in
  Redis, in milliseconds. The month begins at 08:00 UTC on its first day, midnight Pacific
  Standard Time, as Google's billing month does.
- When the limit is reached, no question and no tool call is forwarded. Cached answers still
  work. The backup model answers where it is allowed to, and everybody else gets a 503 of
  the type `monthly_limit`.
- Without Upstash there is no limit. While Redis fails, requests are forwarded and not
  counted.

## Backup model

`BACKUP_MODEL` names a model on Workers AI that answers while no origin can be reached or
the monthly limit is reached
([ADR-011](../../docs/architecture/DECISIONS.md#adr-011-let-another-model-answer-while-the-origin-is-away)).
No origin can be reached when none sent a response, or when the last response is an error
that is neither JSON nor a 429, such as an error page of the platform. A model that is
starting or busy answers with JSON of its own and keeps its questions.

The backup answers `POST /generate` and `POST /v1/chat/completions`, and while no origin can
be reached also `GET /health`, with the status `backup`. It does not answer:

- with `REQUIRE_API_KEY=true`, or a caller that sends a key, because only an origin can
  check it;
- a page on another origin, which needs the CORS headers of an origin;
- a request with `stop`, `tools`, `functions` or `response_format`.

Its answer has the format of the endpoint and names the model that wrote it. It has at most
384 tokens, no documentation and no `api_check`, and is never cached. A stream arrives in
one piece. If the backup fails too, for example because the free allowance of the day is
used up, the client gets the error of the origin or of the monthly limit.

## Uptime check

A cron trigger runs `src/uptime.ts` every 5 minutes. With the secret of the edge, it asks at
once:

- `/ready` and `/v1/models` of each origin in `ORIGINS`;
- a `ping` to `/mcp` of each service in `TOOLS_ORIGINS`;
- a `PING` to Redis.

The result is one log line (`event: "uptime"`). With `SENTRY_DSN` set it also goes to the
cron monitor `edge-uptime` in Sentry, which the first check creates. Sentry opens an issue
after two failures in a row or when the checks stop coming, and closes it after the next
success.

No check generates text, and none counts towards the monthly limit. The interval is shorter
than the 15 minutes after which Cloud Run stops an idle instance, so the checks also keep
the services warm. What to do after an alert is in the
[runbook](../../docs/operations/RUNBOOK.md#the-uptime-check).

## Configuration

Variables are in `[vars]` of `wrangler.toml` or passed with `--var NAME:value`. A number
that is missing, invalid or not above 0 gets the default of the code. The variables of the
service are in [CONFIGURATION.md](../../docs/CONFIGURATION.md).

| Variable | Default | Meaning |
| --- | --- | --- |
| `ORIGINS` | empty | Base URLs of the origins, separated by commas, primary first. Empty: every API call gets a 502 |
| `TOOLS_ORIGINS` | empty | The same for `/mcp`, asked before `ORIGINS`: a service without the model ([`tools.yaml`](../cloudrun/tools.yaml)) |
| `REQUIRE_API_KEY` | `true` | Refuse calls without a key at the edge. `false` is for a public demo and needs `PUBLIC_DEMO=true` at the origins |
| `RATE_LIMIT_PER_MINUTE` | `20` | Requests per minute and API key |
| `RATE_LIMIT_PER_MINUTE_ANON` | `10` | Requests per minute and IP address, without a key and on public paths |
| `RATE_LIMIT_PER_MINUTE_MCP` | `60` | Calls of `/mcp` per minute and key or IP address |
| `MAX_REQUEST_BYTES` | `65536` | Largest request body. Keep it equal to the setting of the origins |
| `MODEL_VERSION` | `v1` | First part of every cache key, used for nothing else. Change it with everything that changes answers |
| `CACHE_TTL_SECONDS` | `86400` | Lifetime of a cached answer |
| `KEY_VERIFIED_TTL_SECONDS` | `300` | Lifetime of the marker of an accepted key |
| `ORIGIN_TIMEOUT_MS` | `150000` in `wrangler.toml`, `60000` in the code | Wait for the response headers of an origin. It must exceed `QUEUE_TIMEOUT_S` plus `GENERATION_TIMEOUT_S` of the origin, 60 s each on Cloud Run |
| `ORIGIN_SECONDS_PER_MONTH` | `60000` in `wrangler.toml`, `0` in the code | The [monthly limit](#monthly-limit). `0`: none |
| `BACKUP_MODEL` | `@cf/qwen/qwen2.5-coder-32b-instruct` in `wrangler.toml`, empty in the code | The [backup model](#backup-model). Empty: none |

| Secret | Meaning |
| --- | --- |
| `ORIGIN_SHARED_SECRET` | Sent as `X-Origin-Secret`. It must equal `ORIGIN_SHARED_SECRET` of every origin |
| `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN` | Address and token of the Upstash REST API. Without them there is no cache, no monthly limit and only the weaker rate limit |
| `SENTRY_DSN` | Gets the result of the uptime check. Without it the result is only logged |

`wrangler.toml` also binds Workers AI as `AI`, sets the cron trigger, and serves
`../../web/dist` as static assets.

## Limits of the free plans

**Redis commands.** Upstash's free plan limits the commands per month
([COST_MANAGEMENT.md](../../docs/operations/COST_MANAGEMENT.md)). With
`REQUIRE_API_KEY=true`:

| Request | Before the response | After it | Commands |
| --- | --- | --- | --- |
| 401, 404, 405 or 413 | none | none | 0 |
| Public path, preflight, `/v1/models`, `/v1/feedback` | `INCR`, `EXPIRE` | none | 2 |
| Tool call, or a question that cannot be cached | `INCR`, `EXPIRE`, `GET` work | `INCRBY` work, `EXPIRE` | 5 |
| Cache hit | `INCR`, `EXPIRE`, `GET` answer, `GET` marker, `GET` work | none | 5 |
| Cache miss with a complete answer | the same 5 | `SET` answer, `SET` marker if absent, `INCRBY` work, `EXPIRE` | 8 or 9 |
| Uptime check | `PING` | none | 1 |

With `REQUIRE_API_KEY=false` a hit takes 4 commands and a miss 7, because no marker is read
or written. With `ORIGIN_SECONDS_PER_MONTH=0` the commands for the work are left out. A
request makes at most 4 calls to Upstash: one before the response, and up to 3 after it.

**CPU time.** Cloudflare's free plan allows 10 ms per request. Keep code out of the path of
a stream: the runtime copies the bytes, and the copy for the cache is read once, at the end.
Code that runs for every chunk takes 76 to 176 ms per answer, measured in production. To
check a change, run `npx wrangler tail --format json` and read `cpuTime` of a long answer
with `X-Cache: MISS`.

## Local development

CI uses Node.js 22. The tests run in plain Node.js, with a Redis in memory and stand-ins for
the origins, which `createHandler()` in `src/index.ts` takes as arguments.

```bash
npm ci
npm run typecheck
npm test
```

To run the Worker itself, start the service on port 8000, then:

```bash
(cd ../../web && npm ci && npm run build)   # wrangler needs web/dist
npm run dev -- --var ORIGINS:http://localhost:8000 --var REQUIRE_API_KEY:false
```

It listens on `http://localhost:8787`. Secrets for it go into `.dev.vars`, which git
ignores. Open `http://localhost:8787/cdn-cgi/local/scheduled` to run the uptime check once.

The npm scripts start their tools through `node ./node_modules/...`, because the `.cmd`
files of npm on Windows fail in a folder with `&` in its path. If `npx wrangler` fails for
that reason, use `node ./node_modules/wrangler/bin/wrangler.js`.

## Deployment

The Release workflow (`.github/workflows/release.yml`) deploys the Worker from `main`:

| Job | What it does |
| --- | --- |
| `deploy-edge` | Builds `web/`, runs `wrangler deploy` and uploads the secrets that are set. Runs when the repository variable `CLOUDFLARE_ACCOUNT_ID` exists, and needs the secret `CLOUDFLARE_API_TOKEN` |
| `smoke-edge` | Runs the k6 smoke test through the edge, when `EDGE_URL` is set |
| `smoke-backup` | Starts the Worker without an origin and asks the real backup model (`test/real-backup.sh`). A failure does not fail the release |
| `warm-cache` | Asks the example questions of the web UI, so that the cache has their answers, when `EDGE_URL` is set. A failure does not fail the release |

It takes `ORIGINS` from the repository variable `EDGE_ORIGINS` and `TOOLS_ORIGINS` from the
tools service that the same run deployed. `REQUIRE_API_KEY` is `false` while the repository
variable `PUBLIC_DEMO` is `true`. `MODEL_VERSION` is
`<model_version>-<first 12 characters of the commit>`, so every deployed commit starts with
an empty cache.

Where each account and value goes is in
[DEPLOYMENT.md](../../docs/DEPLOYMENT.md#edge-cloudflare-worker-and-upstash). To replace the
live Worker when Release cannot run, follow the
[runbook](../../docs/operations/RUNBOOK.md#deploy-the-worker-by-hand-emergency-fallback).

### Deploy to your own account by hand

`wrangler deploy` sets every variable to its value in `wrangler.toml`, where `ORIGINS` is
empty. Always pass `ORIGINS` and `MODEL_VERSION`.

1. Set `ORIGIN_SHARED_SECRET` on every origin.
2. Log in and set the secrets. Only the first one is needed:

    ```bash
    npx wrangler login
    npx wrangler secret put ORIGIN_SHARED_SECRET
    npx wrangler secret put UPSTASH_REDIS_REST_URL
    npx wrangler secret put UPSTASH_REDIS_REST_TOKEN
    npx wrangler secret put SENTRY_DSN
    ```

3. Build the web UI with `npm ci && npm run build` in `web/`, then deploy. For a public demo
   add `--var REQUIRE_API_KEY:false`. If the [tools service](../cloudrun/tools.yaml)
   runs too, add `--var TOOLS_ORIGINS:<its URL>`, otherwise `/mcp` goes to the origin:

    ```bash
    npx wrangler deploy --var ORIGINS:<origin URLs, comma-separated> --var MODEL_VERSION:<model_version>-<commit>
    ```

4. Check it. With Upstash, the second identical question returns `X-Cache: HIT`:

    ```bash
    EDGE=https://fastapi-assistant-edge.<your-subdomain>.workers.dev
    curl -i "$EDGE/health"
    curl -i "$EDGE/generate" -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
      -d '{"question": "How do I declare a path parameter?"}'
    ```

5. Watch the log with `npx wrangler tail`, or in the Cloudflare dashboard.
