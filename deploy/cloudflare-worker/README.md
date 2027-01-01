# fastapi-assistant-edge (Cloudflare Worker)

Edge layer in front of the FastAPI inference service. Each origin replica runs a
1.5B model on CPU, so an uncached answer takes many seconds: 5 to 18 s for ten live
questions. The Worker:

- **rate limits** per API key (or per client IP when anonymous) in a fixed one-minute
  window;
- serves a **shared answer cache** for `POST /generate` and
  `POST /v1/chat/completions`, streamed or not;
- **fails over** across `ORIGINS` in order (Cloud Run first, then backups);
- lets **a backup model** on Workers AI answer the callers of a public demo while no origin
  can be reached (`src/backup.ts`);
- **locks the origins**: it adds `X-Origin-Secret`, and origins reject requests without
  it;
- **serves the web UI** (`web/dist`, see `web/README.md`) as static assets on the same
  hostname.

It fits the Workers free plan: one Upstash pipeline call before the origin, at most
two after (inside `waitUntil`), and only hashing/small JSON work on the CPU path. A
streamed answer is passed on by the runtime, and its copy for the cache is read once, at
the end. Keep it that way: code that ran for every chunk took 76 to 176 ms of CPU time per
answer in production, and the free plan allows 10 ms per request. To check it, run
`wrangler tail --format json` and read `cpuTime` for a long answer with `x-cache: MISS`.

## Request flow

0. Static assets first: a `GET` whose path matches a file built from `web/` is served
   by Cloudflare's asset layer and never reaches this code. `wrangler dev` and
   `wrangler deploy` therefore need `npm run build` in `web/` beforehand.
1. `/metrics` and unknown paths: 404 at the edge (no Redis, no origin). `/mcp` with
   another method than `POST`: 405, because it has no stream of events to offer.
2. `/generate`, `/v1/*`, `/mcp` without `X-API-Key` / `Authorization: Bearer`: 401 at the
   edge (when `REQUIRE_API_KEY=true`). CORS preflights (`OPTIONS`) skip this check.
   A body over `MAX_REQUEST_BYTES`: 413.
3. One Upstash `/pipeline`: `INCR` + `EXPIRE 70` on `rl:{identity}:{epochMinute}`
   (`rl:mcp:{identity}:…` for `/mcp`), plus `GET` of the cache entry and key marker for
   cacheable requests.
4. Over the limit: 429 `{"error": {"message", "type": "rate_limited"}}` with
   `Retry-After`.
5. Cache hit allowed: answer from Redis (`X-Cache: HIT`), as JSON or, for
   `stream: true`, as an event stream that arrives all at once.
6. Otherwise forward. Failover on network error, timeout, 429, 502, 503, 504; any other
   status (including 400/401/500) is returned as is. SSE bodies are streamed, never
   buffered; one that may be cached is copied while it passes (`src/stream.ts`).
   While `ORIGIN_SECONDS_PER_MONTH` is used up, questions and tool calls are not forwarded
   (`src/budget.ts`). The time from asking an origin to the end of its answer counts, in
   `work:{YYYY-MM}`, where the month begins at midnight Pacific Time as Google's does.
   Without an answer of the backup the client gets a 503 of the type `monthly_limit`.
7. No origin can be reached, or the month is used up: `BACKUP_MODEL` answers `POST /generate` and
   `POST /v1/chat/completions`, and `GET /health` has the status `backup`.
   - An origin cannot be reached when every attempt failed without a response, or when the last one got
     an error that is not JSON and not a 429: a page of the platform, which says that nothing
     runs there. A model that is starting or busy answers with JSON of its own, so it still
     gets its questions.
   - Only for callers without a key on a public demo (`REQUIRE_API_KEY=false`), because only
     an origin can check a key, and not for pages on another origin, which need its CORS
     headers.
   - The answer has the format of the endpoint and names the model that wrote it. It has no
     documentation and no `api_check`, is never cached, and arrives in one piece even as a
     stream: passing it on token by token would take too much CPU time. At most 384 tokens.
   - If the backup fails too, for example because the free allowance of the day is used up,
     the client gets the error of the origin.

Identity is the first 32 hex chars of SHA-256(API key), or `ip:<CF-Connecting-IP>`;
the raw key is never logged or stored. Public paths (`/health`, `/ready`, `/docs`,
`/redoc`, `/openapi.json`) and preflights are always limited per IP with the anon limit.

Response headers added: `X-Cache: HIT|MISS|BYPASS`, `X-Served-By: origin-<i>`
(`tools-<i>` for a service in `TOOLS_ORIGINS`, `edge-cache` or `backup`), `X-Request-ID` (client value kept if log-safe, else generated),
`X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset` (Unix seconds).

## Configuration

| Name | Kind | Default | Meaning |
|---|---|---|---|
| `ORIGINS` | var | (required) | Comma-separated origin base URLs, primary first |
| `TOOLS_ORIGINS` | var | empty | The same for `/mcp`, asked before `ORIGINS`: a service without the model, where a call does not wait for an answer. Release sets the URL of `deploy/cloudrun/tools.yaml` |
| `AI` | binding | `[ai]` in `wrangler.toml` | Workers AI, for `BACKUP_MODEL` |
| `BACKUP_MODEL` | var | `@cf/qwen/qwen2.5-coder-32b-instruct` in `wrangler.toml`, else empty | The model that answers while no origin can be reached. Empty: none |
| `ORIGIN_SHARED_SECRET` | secret | (required) | Sent as `X-Origin-Secret`; must match the origins |
| `UPSTASH_REDIS_REST_URL` | secret | unset | Upstash REST URL; unset disables the cache and the shared rate limit (the per-isolate fallback applies) |
| `UPSTASH_REDIS_REST_TOKEN` | secret | unset | Upstash REST token |
| `SENTRY_DSN` | secret | unset | Gets the result of the uptime check; unset: it is only logged |
| `RATE_LIMIT_PER_MINUTE` | var | `20` | Requests/minute per API key |
| `RATE_LIMIT_PER_MINUTE_ANON` | var | `10` | Requests/minute per IP (anonymous and public paths) |
| `RATE_LIMIT_PER_MINUTE_MCP` | var | `60` | Requests/minute to `/mcp` per API key, or per IP without one. Counted apart from the others: agents call the tools often, and no call generates text |
| `CACHE_TTL_SECONDS` | var | `86400` | Lifetime of a cached answer |
| `ORIGIN_TIMEOUT_MS` | var | `150000` | Per-origin wait for response headers before failover. Must exceed the origin's queue plus generation budget (60 s + 60 s on Cloud Run); the code default is `60000` |
| `ORIGIN_SECONDS_PER_MONTH` | var | `60000` in `wrangler.toml`, else `0` | How long the origins may work for questions and tool calls in a month. `0`, or no Upstash: no limit. While Redis fails, requests are forwarded and not counted |
| `MODEL_VERSION` | var | `v1` | Cache namespace, used for nothing else; change it to invalidate every cached answer. Release sets `<model_version>-<first 12 characters of the commit>`, so every deployed commit starts an empty cache |
| `REQUIRE_API_KEY` | var | `true` | Reject keyless calls to protected paths at the edge. Release sets it to `false` while the repository variable `PUBLIC_DEMO` is on |
| `KEY_VERIFIED_TTL_SECONDS` | var | `300` | Lifetime of the "origin accepted this key" marker |
| `MAX_REQUEST_BYTES` | var | `65536` | Largest accepted request body; 413 above it. Matches the origin's cap |

Redis errors or timeouts (2 s) skip the cache (`X-Cache: BYPASS`) and the error is
logged. Rate limiting falls back to the same fixed one-minute window counted in the
isolate's memory (`LocalRateLimiter`, at most 10,000 identities), so it is never off;
the request log records `rl_scope` as `redis` or `local`. The fallback is weaker than
the shared counter: each isolate counts separately, so the effective limit is a
multiple of the configured one, and counts reset when an isolate is recycled. The
same fallback applies when Upstash is not configured.

## Uptime check

The cron trigger in `wrangler.toml` runs `src/uptime.ts` every 5 minutes. It asks each of `ORIGINS`
for `/ready` and `/v1/models`, each of `TOOLS_ORIGINS` for a `ping`, and Redis, all at once and
with the secret of the edge. It writes one line to the log (`event: "uptime"`) and sends the result
to the cron monitor `edge-uptime` in Sentry, which the first check creates: an issue is opened after
two failures in a row, or when the checks stop coming, and closed after the next success. A free
account on Cloudflare has 5 cron triggers, and one on Sentry has one cron monitor.

The checks are not counted towards `ORIGIN_SECONDS_PER_MONTH`. To run one locally, start
`wrangler dev` and open `http://localhost:8787/cdn-cgi/handler/scheduled`.

## Cache-safety rule

The cache is shared across users, but only the origin can validate a key. So:

- Cache key: `c:{MODEL_VERSION}:{sha256(path + canonical JSON)}`; canonical JSON sorts
  object keys recursively, so key order never matters. Every field counts, except that
  `stream` absent, null and false are the same. `stream: true` has an entry of its own.
- A request for a sampled answer (`temperature` above 0) bypasses the cache. Without a
  `temperature` the origin's default applies.
- A hit is served only if `kv:{identity}` exists. That marker is written (TTL
  `KEY_VERIFIED_TTL_SECONDS`) only after the origin returned 2xx for that key, so a
  revoked key loses cache access within that TTL. With `REQUIRE_API_KEY=false` hits
  are served to anyone.
- Only `200` responses are stored: JSON up to 64 KB, an event stream up to 256 KB. Error
  responses never are, and neither is an answer the origin marks
  `Cache-Control: no-store` because it was cut off.
- A stream is stored only when it is known to be complete: the origin sent the comment
  line `: complete`, the text ends with the endpoint's last event (`event: done`, or
  `data: [DONE]` on `/v1`), and there was no error event. An origin that sends no such
  line gets no stream cached. Nothing is stored when the client leaves before the end.
- Cache hits are answered at the edge and carry no origin CORS headers. A request from a
  page on another origin (its `Origin` header is not the edge's) therefore bypasses the
  cache; a browser would refuse the hit.
- An answer is replayed as it was: the `request_id` or completion `id` in it, and a
  rating that uses it, belong to the request it was generated for. The `X-Request-ID`
  header is the one of the current request.

## Upstash command budget per request

| Request | Before origin | After origin | Commands |
|---|---|---|---|
| 401 (no key), 404, `/metrics` | none | none | 0 |
| Public path, preflight, `/v1/models` or feedback | INCR, EXPIRE | none | 2 |
| Tool call, or a question that is not cacheable | INCR, EXPIRE, GET work | INCRBY work, EXPIRE | 5 |
| Cacheable, HIT | INCR, EXPIRE, GET entry, GET marker, GET work | none | 5 |
| Cacheable, MISS, origin 200 | same 5 | SET entry (+ SET marker if absent), INCRBY work, EXPIRE | 8-9 |

With `REQUIRE_API_KEY=false`, as on the public demo, no key marker is read, and one is written
only for a request with a key: a HIT then needs 4 commands. With `ORIGIN_SECONDS_PER_MONTH` at
0, the commands for `work` are left out.

Each row is at most four HTTP subrequests to Upstash: the lookup, the answer, the marker and
the work, each written when it is known. At ~5 commands per request the
500k/month free tier covers roughly 100k requests/month (~3k/day), well below the
Workers limit of 100k/day, so Upstash is the quota to watch.

## Local development

```bash
npm ci
npm test            # vitest in plain Node (no workerd needed)
npm run typecheck   # tsc --noEmit, strict
```

`fetch` and the Redis client are injected via `createHandler()` in `src/index.ts`, so
the tests use an in-memory Redis and mocked origins. Source layout: `index.ts`,
`config.ts`, `routes.ts`, `identity.ts`, `body.ts`, `ratelimit.ts`, `budget.ts`, `cache.ts`,
`stream.ts`, `upstash.ts`, `proxy.ts`, `backup.ts`, `uptime.ts`, `http.ts`.

The npm scripts call `node ./node_modules/...` directly: Windows `.cmd` shims break
when the checkout path contains `&`. If `npx` fails for that reason, use
`node ./node_modules/wrangler/bin/wrangler.js` in place of `npx wrangler`.

## Deploy

**In this repository, CI deploys the Worker on every release.** The Release workflow
(`.github/workflows/release.yml`, job `deploy-edge`) builds `web/`, runs
`wrangler deploy` with `ORIGINS` from the `EDGE_ORIGINS` repository variable,
`TOOLS_ORIGINS` from the Cloud Run deployment and `MODEL_VERSION` from `model-release.json` and the commit, uploads `ORIGIN_SHARED_SECRET` (and the
Upstash secrets and `SENTRY_DSN` when they are set), then runs a k6 smoke test through the edge
(`smoke-edge`). It needs the `CLOUDFLARE_API_TOKEN` secret and the
`CLOUDFLARE_ACCOUNT_ID` variable.

Use the manual steps below for your own account, for local testing, or as an emergency
fallback when Release cannot run. `wrangler deploy` replaces every var with the values
in `wrangler.toml`, where `ORIGINS` is empty on purpose, so always pass
`--var ORIGINS:...` and `--var MODEL_VERSION:...` (see
[RUNBOOK.md](../../docs/operations/RUNBOOK.md#deploy-the-worker-by-hand-emergency-fallback)).
The next Release replaces a manual deploy.

1. Set `ORIGIN_SHARED_SECRET` on every origin replica (FastAPI setting
   `origin_shared_secret`).
2. Log in and set the secrets:

   ```bash
   npx wrangler login
   npx wrangler secret put ORIGIN_SHARED_SECRET
   npx wrangler secret put UPSTASH_REDIS_REST_URL
   npx wrangler secret put UPSTASH_REDIS_REST_TOKEN
   npx wrangler secret put SENTRY_DSN
   ```

3. Build the web UI (`npm ci && npm run build` in `web/`), then deploy and smoke-test:

   ```bash
   npx wrangler deploy --var ORIGINS:<origin URLs, comma-separated> --var MODEL_VERSION:<model_version>-<commit>
   curl -i https://fastapi-assistant-edge.<your-subdomain>.workers.dev/health
   curl -i -X POST https://fastapi-assistant-edge.<your-subdomain>.workers.dev/generate \
     -H "X-API-Key: $KEY" -H "Content-Type: application/json" -d '{"question":"hi"}'
   ```

   Send the second request twice: the repeat should return `X-Cache: HIT`.
4. Watch logs with `npx wrangler tail` (one JSON line per request) or in the dashboard
   (observability is enabled). To drop every cached answer, deploy with another `MODEL_VERSION`.
