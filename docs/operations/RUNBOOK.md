# Runbook

Day-to-day operation of the FastAPI assistant: how to check that it works, where the
logs and metrics are, and how to do the routine tasks. For outages use
[INCIDENT_RESPONSE.md](INCIDENT_RESPONSE.md); to undo a change use
[ROLLBACK.md](ROLLBACK.md).

## What is running

| Layer | What | Where it is defined |
|---|---|---|
| Edge | Cloudflare Worker `fastapi-assistant-edge`, which also serves the web UI from `web/dist` | `deploy/cloudflare-worker/`, `web/` |
| Origin | Cloud Run service `fastapi-assistant` in `us-central1`: Hypercorn serving HTTP/2 (h2c) to Cloud Run's front end, llama.cpp on CPU, 2 vCPU and 4 GiB per instance, `minScale 0`, `maxScale` from the `CLOUD_RUN_MAX_INSTANCES` variable (1 on the live public demo) | `deploy/cloudrun/service.yaml`, `.github/workflows/release.yml` |
| Tools at `/mcp` | Cloud Run service `fastapi-assistant-tools`: the same image without a model, 1 vCPU and 1 GiB, `minScale 0`, `maxScale 1`. The edge sends `/mcp` there (`X-Served-By: tools-0`), and to the origin above if it does not answer (`origin-0`) | `deploy/cloudrun/tools.yaml`, `.github/workflows/release.yml` |
| Model | The fine-tuned release `v2026.11.14-72d6b37` (Qwen2.5-Coder-1.5B-Instruct with a merged LoRA fine-tune), Q4_K_M GGUF of about 1 GB, downloaded from its copy in a GitHub release, or from the Hugging Face Hub at its release tag if that fails, and checked against a SHA-256. To roll back to the previous release, `v2026.11.13-2b04940` (a TinyLlama 1.1B Chat fine-tune), revert release pull request #53 as described in [ROLLBACK.md](ROLLBACK.md#model-rollback) | `model-release.json` |
| Uptime check | A cron trigger of the edge Worker, every 5 minutes: asks both Cloud Run services and Redis, and reports to Sentry ([what it covers](#the-uptime-check)) | `deploy/cloudflare-worker/src/uptime.ts` |
| Uptime workflow | GitHub Actions through the edge, every 4 hours: `GET /health`, then the authenticated `GET /v1/models` and a short `POST /generate` when `SMOKE_API_KEY` is set | `.github/workflows/uptime.yml` |
| Secrets | GitHub Actions secrets, copied into Google Secret Manager by Release; four Worker secrets (the origin secret, the Upstash URL and token, and the Sentry DSN) | `scripts/setup_secrets.sh` |

**Connected services:**

- **Upstash Redis:** the edge answer cache (`x-cache: MISS`, then `HIT`) and rate
  limits shared across isolates (`rl_scope: "redis"`).
- **Neon Postgres** (database `fastapi_assistant`): per-user keys, usage and feedback.
  The static `API_KEY` still works.
- **Grafana Cloud:** a Metrics Endpoint job scrapes `/metrics` every minute; the
  dashboard and the rules in `deploy/grafana/alerts.yaml` are loaded as Grafana-managed
  rules (folder "FastAPI Assistant") that email the owner when they fire.
- **Sentry:** the project `fastapi-assistant` gets what either Cloud Run service logs as an
  error. The environment says which one: `cloud-run` with the model, `cloud-run-tools` without.
  Its cron monitor `edge-uptime` gets the result of the [uptime check](#the-uptime-check).

**Edge deploys run in CI.** The Release workflow deploys the Worker and the web UI from
`main` (job `deploy-edge`, with `ORIGINS` from the `EDGE_ORIGINS` variable and
`MODEL_VERSION` from `model-release.json` plus the commit), then runs a k6 smoke test
through the edge (`smoke-edge`). A merge to `main` therefore redeploys Cloud Run and the
Worker together. A [manual deploy](#deploy-the-worker-by-hand-emergency-fallback) is an
emergency fallback only.

**Paging.** Four signals reach a person, all by email:

- GitHub's notification for a failed run of the Uptime workflow;
- Grafana Cloud, when one of the rules from `deploy/grafana/alerts.yaml` fires;
- Sentry, for an issue that it rates as high priority, such as a failed uptime check;
- the GCP budget alert emails (at 50% and 100% of the budget).

## Session setup

Run from the repository root in bash (Git Bash on Windows). Every command in the
operations docs assumes these variables. None of them prints a secret, the GCP
project id or the Cloud Run hostname.

```bash
export REGION=us-central1 SERVICE=fastapi-assistant
export EDGE_URL=https://fastapi-assistant-edge.fastapi-assistant-edge.workers.dev

# gcloud project for this shell only, read from the repository variable without echoing it.
export CLOUDSDK_CORE_PROJECT="$(gh variable get GCP_PROJECT_ID)"

# Origin URL, kept in a variable. Do not paste it into tickets or docs.
export CLOUD_RUN_URL="$(gcloud run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')"

# API key and metrics token, read from Secret Manager into the environment (not echoed).
export FA_API_KEY="$(gcloud secrets versions access latest --secret api-key)"
export METRICS_TOKEN="$(gcloud secrets versions access latest --secret metrics-token)"

# wrangler through node: the .cmd shim breaks on paths that contain "&".
wr() { (cd deploy/cloudflare-worker && node ./node_modules/wrangler/bin/wrangler.js "$@"); }

# The project virtualenv (the repository does not assume a working global python or jq).
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
```

Notes:

- You can also type the API key at a hidden prompt instead:
  `read -rs FA_API_KEY; export FA_API_KEY`.
- `scripts/setup_secrets.sh` keeps a copy of the metrics token in
  `~/.config/fastapi-assistant/metrics_token`.
- In non-interactive mode, the script also writes the API key to
  `~/.config/fastapi-assistant/api_key`.
- Secret Manager matches what Cloud Run uses only after a Release has synced it.
- `curl -H "X-API-Key: $FA_API_KEY"` puts the key on the curl command line. Run these
  checks on a single-user machine.

## Health and readiness endpoints

| Endpoint | Through the edge | Direct to Cloud Run | Meaning |
|---|---|---|---|
| `GET /health` | Public. Rate limited per client IP with the anonymous limit (10 per minute). | Open; no origin secret needed. | **Liveness.** 200 while the process runs, *even when the model failed to load*. The body has `status: "ok"`, `model_loaded`, `uses_adapter`, `backend`, `model_version`, `load_state` (`idle`, `loading`, `ready` or `failed`) and `access` (`public` or `key`). Cloud Run's liveness probe calls it every 30 s. |
| `GET /ready` | Public, same limit | Open | **Readiness.** 200 with `status: "ready"` once the GGUF has been downloaded, hash-checked and loaded. Otherwise 503 with `{"detail": "Model not ready: <load_state>"}`. A 503 call also starts a load if none is running, so a failed load is retried. Cloud Run's startup probe calls it every 5 s and allows 48 failures (240 s) before it restarts the instance. |
| `GET /metrics` | 404 (blocked at the edge) | Needs `Authorization: Bearer $METRICS_TOKEN`; otherwise 401 | Prometheus text for **one** instance (see [Metrics](#metrics)). |

**`/health` in the logs.** The web UI calls `/health` every 30 seconds per open tab
(`web/src/hooks/useHealth.ts`), so `/health` traffic in the logs is normal.

### The uptime check

Two checks look after the service. Both send an email when something is wrong.

**Every 5 minutes, from the edge** (`src/uptime.ts`). A cron trigger of the Worker asks at once:

- `GET /ready` of the service with the model, which answers 200 only with the model loaded;
- `GET /v1/models` of the same service, which fails if its secret differs from that of the edge;
- a `ping` to `/mcp` of the service for the tools, which needs the secret too;
- Redis. Without it nothing counts towards the [monthly limit](COST_MANAGEMENT.md#the-hard-limits).

It waits as long as a user's request would (`ORIGIN_TIMEOUT_MS`), because a service that is
writing an answer lets everything else wait. The result goes to the cron monitor `edge-uptime`
in Sentry, which opens an issue after two failures in a row and closes it after the next success.
It opens one too when the checks stop coming, so a Worker that no longer runs is noticed.

Sentry does not say what failed. That is in the Worker's log, one line per check:

```bash
wr tail --format json --search uptime   # live; older ones are in the dashboard
```

`failures` then has for example `origin-0 /ready: HTTP 503` or `tools-0 /mcp: fetch failed`.
Without the Worker secret `SENTRY_DSN` the check only writes to this log.

**Every 4 hours, from outside** (`uptime.yml`). GitHub Actions does what a user does, through the
edge: `/health`, then, with the `SMOKE_API_KEY` secret, `/v1/models` with that key and a question
with `max_new_tokens` 16. It fails if the answer is empty. The temperature of that request is above
0, because the edge would answer it from its cache otherwise. While no origin can be reached,
`/health` at the edge answers 200 with the status `backup` (the backup model answers the demo).
The workflow asks for the status `ok`, so it fails then.

GitHub starts scheduled runs late and skips some, and it disables them in a public repository
after 60 days without activity. See the last runs with
`gh run list --workflow uptime.yml --limit 5`.

Neither check covers streaming or the quality of an answer.

## Checking the edge and the origin

Run these in order. The expected results are what a healthy deployment returns.

```bash
# 1. Web UI is served by the edge (static assets).
curl -sS -o /dev/null -w '%{http_code} %{content_type}\n' "$EDGE_URL/"

# 2. Edge reaches an origin instance; the body shows the deployed model.
curl -sS "$EDGE_URL/health"; echo
curl -sS -o /dev/null -w 'ready: %{http_code}\n' "$EDGE_URL/ready"

# 3. Keyless API calls stop at the edge (401), unless PUBLIC_DEMO is on (200; /health
#    then reports "access": "public").
curl -sS -o /dev/null -w 'no key: %{http_code}\n' -X POST "$EDGE_URL/generate" \
  -H 'Content-Type: application/json' -d '{"question":"hi","max_new_tokens":8}'

# 4. End to end with a valid key (short answer to keep cost down); print headers only.
curl -sS -D - -o /dev/null -X POST "$EDGE_URL/generate" \
  -H "X-API-Key: $FA_API_KEY" -H 'Content-Type: application/json' \
  -d '{"question":"How do I declare a path parameter?","max_new_tokens":32}'

# 5. The origin refuses traffic that did not come through the edge.
curl -sS -w '\ndirect: %{http_code}\n' -X POST "$CLOUD_RUN_URL/generate" \
  -H 'Content-Type: application/json' -d '{"question":"hi"}'

# 6. Metrics are locked at the origin and hidden at the edge.
curl -sS -o /dev/null -w 'metrics, no token: %{http_code}\n' "$CLOUD_RUN_URL/metrics"
curl -sS -o /dev/null -w 'metrics at edge: %{http_code}\n' "$EDGE_URL/metrics"
```

| Check | Healthy result |
|---|---|
| 1 | `200 text/html` |
| 2 | 200 JSON with `model_loaded: true` and `load_state: "ready"` on a warm instance; `ready: 200` |
| 3 | `no key: 200` on the live public demo; `no key: 401` (edge body type `authentication_error`) with `PUBLIC_DEMO=false` |
| 4 | `HTTP 200` with `x-request-id`, `x-served-by: origin-0`, `x-cache: MISS` (`HIT` when the same deterministic request is repeated), and `x-ratelimit-limit`, `x-ratelimit-remaining` and `x-ratelimit-reset`. |
| 5 | `{"detail":"Direct origin access is not allowed"}`, `direct: 403` |
| 6 | `metrics, no token: 401`, `metrics at edge: 404` |

**Cold starts.** The first request after an idle period starts a new instance. The
instance downloads the 1 GB GGUF, verifies its SHA-256 and loads it before Cloud Run
routes traffic to it. The edge waits at most 150 s (`ORIGIN_TIMEOUT_MS`) for response
headers, so a cold start slower than that shows up as a 504. Check 2 is the cheapest way
to warm an instance before testing.

The instance downloads the copy in the GitHub release `weights-<model version>`
(`GGUF_MIRROR_URL`) and falls back to the Hub. The copy comes first because the Hub limits
downloads per IP address, and Cloud Run's are shared. In the night of 2026-12-22, with the
Hub as the only source, all six starts were first answered with 429 and a wait of 7 to
269 s. The two longest waits (245 and 269 s) outlasted the startup probe's 240 s and failed
the deploy.

**Burst testing.** Do not send bursts to test capacity. The only capacity evidence is
in [../audit/PERFORMANCE_BASELINE.md](../audit/PERFORMANCE_BASELINE.md) (one-off
probes).

## Logs

### Correlating a request

Every request has one id across both layers:

1. The Worker keeps a client `X-Request-ID` if it is log-safe (`[A-Za-z0-9._:-]`,
   1 to 128 characters). Otherwise it generates a UUID.
2. It forwards that id to the origin.
3. The origin logs it as `request_id` and returns it in `x-request-id`.

Start from the `x-request-id` the client saw.

### Worker logs

Workers observability is enabled (`[observability]` in `wrangler.toml`). Recent history
is in the Cloudflare dashboard (Workers, `fastapi-assistant-edge`, Logs). For live
logs:

```bash
wr tail --format pretty                         # every invocation
wr tail --format json --search upstream_failures  # origin attempts that failed
wr tail --format json --search upstream_normalized
wr tail --format json --search <request-id>
wr tail --status error                          # invocations that threw
```

The Worker writes one JSON line per request (`event: "request"`):

| Field | Meaning |
|---|---|
| `request_id` | The correlation id above. |
| `method`, `path`, `status`, `duration_ms` | The request and the status the client received. |
| `rl_identity` | `key` (counted per SHA-256 of the API key) or `ip` (anonymous and public paths). Neither the key nor the IP is logged. |
| `rl_key_id` | Only with `rl_identity: key`: the first 12 hex characters of the SHA-256 of the key that was presented, valid or not. Use it to tell callers apart and to find the key to revoke. For a key you hold, `printf '%s' "$KEY" \| sha256sum \| cut -c1-12` prints the same value. |
| `rl_scope` | `redis`: the shared Upstash counter. `local`: the per-isolate fallback counter. `local` means Upstash failed for that request; see `redis_error` (for example `upstash pipeline HTTP 401` after a wrong token). |
| `cache` | `HIT`, `MISS` or `BYPASS` (not cacheable: another endpoint, a `temperature` above 0, a page on another origin; or Upstash failed). A stream that stays `MISS` on every repeat was not complete, or its origin does not send the line `: complete`. `null` when the request ended before the cache step (404, 401, 413, edge 429). |
| `origin_index` | Index in `ORIGINS` of the origin that answered (0 is Cloud Run). `null` when none did. |
| `attempts` | How many origin fetches were made. |
| `upstream_failures` | One entry per failed attempt, for example `origin-0: timeout after 150000 ms`, `origin-0: TypeError: ...`, or `origin-0: HTTP 503`. An HTTP status is recorded only when another origin was tried after it. |
| `skipped_origins` | Origins skipped because their circuit breaker was open: 3 consecutive network failures or timeouts open it for 30 s. With a single origin nothing is skipped, because the last origin is always tried, unless the backup model can answer. |
| `over_monthly_limit` | `true` when no origin was asked because `ORIGIN_SECONDS_PER_MONTH` is used up ([COST_MANAGEMENT.md](COST_MANAGEMENT.md#the-hard-limits)). |
| `backup` | `answered` when the backup model answered because no origin could be reached or the month is used up (`X-Served-By: backup`), `failed` when it could not either; `backup_error` has the reason, for example a used-up allowance. |
| `client_gone` | `true`, with `status: 499`, when the client disconnected before an origin answered. The Worker aborted its origin request; the origin is not counted as failed and no backup origin is tried. |
| `upstream_normalized` | `true` when the origin's platform (Cloud Run's front end) answered 429, 502, 503 or 504 with a non-JSON body. The edge rewrote it into the JSON error shape and added `Retry-After: 10` when it was missing. |
| `redis_error` | Upstash transport or command errors (only when Upstash is configured). |
| `error` | An exception inside the Worker. The client got `500 Internal edge error` (`edge_error`). |

A separate `event: "cache_write_error"` line means an answer could not be written to
the cache (only with Upstash). A line with `event: "uptime"` is a run of the
[uptime check](#the-uptime-check); `report_error` in it says why Sentry did not take the result.

### Cloud Run logs

The image sets `LOG_JSON=true`, so each application log line is a JSON object on
stdout. Its fields are:

- always: `ts`, `level`, `severity`, `logger`, `message`;
- per request: `request_id`, `method`, `path`, `status_code`, `duration_ms`;
- on errors: `exc_info`.

`severity` carries the same value as `level`, and Cloud Logging maps it to the entry's
severity, so both `severity>=ERROR` and `jsonPayload.level="ERROR"` work as filters.
The queries below use `jsonPayload.level`.

```bash
BASE='resource.type="cloud_run_revision" AND resource.labels.service_name="fastapi-assistant"'

# One request, end to end on the origin.
gcloud logging read "$BASE AND jsonPayload.request_id=\"<request-id>\"" --freshness 1d --format json

# Application errors in the last hour (load failures, generation failures, unhandled errors).
gcloud logging read "$BASE AND jsonPayload.level=\"ERROR\"" --freshness 1h --limit 50 --format json

# Model loading: download, checksum, load time.
gcloud logging read "$BASE AND (jsonPayload.message:\"Fetching\" OR jsonPayload.message:\"Verified sha256\" OR jsonPayload.message:\"Model ready\" OR jsonPayload.message:\"Failed to load\")" --freshness 1d --limit 20

# Cloud Run's own request log (the platform view, including requests it refused itself).
gcloud logging read "$BASE AND log_id(\"run.googleapis.com/requests\") AND httpRequest.status>=429" --freshness 1h --limit 50
```

Useful application messages:

| Message | Meaning |
|---|---|
| `request` | One line per HTTP request, with status and duration. |
| `Fetching the GGUF from the mirror <url>` | Cold-start download started. |
| `The GGUF mirror failed, using the Hub instead` | The copy was missing, unreachable or did not match its SHA-256. |
| `Fetching <file> from <repo>@<revision>` | Download from the Hub started. |
| `Rate limited. Waiting N s before retry` | The Hub answered 429; see "Cold starts" under [Checking the edge and the origin](#checking-the-edge-and-the-origin). |
| `Verified sha256 of <file> in N s` | Integrity check passed. |
| `Model ready (backend=llamacpp, ...) in N s` | Instance can serve. |
| `Failed to load model (llamacpp backend)` | Load failed. `exc_info` has the cause, for example `Checksum mismatch for ...`. |
| `Generation failed` / `Streaming generation failed` | An engine error. The client got 500, or an SSE `error` event after a 200. |
| `Retrieval failed; answering without context` | Retrieval degraded; the answer was still produced. |
| `Could not tell whether the question is about FastAPI; answering it` | The scope check failed; the question was answered like any other. |
| `The answer could not be checked` | The API check failed; the answer went out without `api_check`. |
| `feedback rating=... comment_chars=...` | Feedback, logged only when no database is connected. Only the rating and the comment length are logged, never the comment text. |

## Metrics

Grafana Cloud scrapes `/metrics` every minute, so use its dashboard for trends. For a
reading right now, ask Cloud Run directly:

```bash
curl -sS "$CLOUD_RUN_URL/metrics" -H "Authorization: Bearer $METRICS_TOKEN" | grep -E '^assistant_'
```

Caveats:

- Each call reaches whichever instance Cloud Run picks. Values are per instance.
- Counters reset when an instance stops, and instances scale to zero when idle. Treat
  a reading as a snapshot of one instance since it started.
- For a histogram, `_sum / _count` gives the mean.

The names come from `src/fastapi_assistant/metrics.py`.

| Metric | Type, labels | Normal | Investigate when |
|---|---|---|---|
| `assistant_model_loaded` | gauge | 1 on any instance that is serving | 0 on an instance that receives traffic |
| `assistant_build_info` | info: `backend`, `model`, `model_version` | Matches `model-release.json` | Version differs from what was released |
| `assistant_inflight_generations` | gauge | 0 or 1 (`MAX_CONCURRENCY=1`) | Stuck at 1 with no traffic in the logs. A generation whose client has gone stops within about two seconds. |
| `assistant_queue_depth` | gauge | 0 | At 3 (`MAX_QUEUE`), the next request on that instance is rejected with 429 |
| `assistant_queue_wait_seconds` | histogram | Near 0 when idle; otherwise about queue position times generation time | A p95 above 20 s for 15 minutes (the `AssistantLongQueueWait` rule). `QUEUE_TIMEOUT_S=60` turns a 60 s wait into a 503; the edge waits 150 s (`ORIGIN_TIMEOUT_MS`), so it does not give up first. |
| `assistant_time_to_first_token_seconds` | histogram, `endpoint` | Streaming only. On a warm instance the first word reaches a client after about 1.5 s (1.0 to 5.6 s, ten questions on 2026-12-29). Excludes queue wait. | Several seconds or more: CPU contention or long prompts (retrieval adds prompt tokens) |
| `assistant_generation_duration_seconds` | histogram, `endpoint`, `stream` | Scales with tokens: 8 to 15 tokens per second for one request | p95 above 60 s (the `AssistantSlowGenerations` rule) |
| `assistant_generation_tokens_per_second` | histogram | 7.6 (mean over an hour) to 15 measured on Cloud Run | Mean below 4 (the `AssistantThroughputDrop` rule) |
| `assistant_generation_finish_total` | counter, `reason` | Mostly `stop` and `length` | Any `timeout` (hit `GENERATION_TIMEOUT_S`, 60 s on Cloud Run); many `cancelled` (clients disconnecting before their answer is complete) |
| `assistant_generation_errors_total` | counter | 0 | Any increase. Find the matching `Generation failed` log line. |
| `assistant_admission_rejections_total` | counter, `reason` = `queue_full`, `wait_too_long`, `queue_timeout` or `caller_gone` (the client left the queue) | 0 | Any sustained rate (the `AssistantSaturated` rule, which leaves out `caller_gone`) |
| `assistant_prompt_too_long_total` | counter | Rare | A rising count: clients send prompts that do not fit the 2,048-token context. Each gets `400 context_length_exceeded`. A client bug or probing, not a server fault. |
| `assistant_http_requests_total` | counter, `route`, `method`, `status` | 5xx near 0, apart from `/ready`, which answers 503 while an instance loads the model | 5xx above 5% of requests, without `/health`, `/ready` and `/metrics` (the `AssistantHighErrorRate` rule) |
| `assistant_http_request_duration_seconds` | histogram, `route` | Time to response headers (for streams, until the stream starts); about queue wait plus generation time for blocking calls | Much larger than queue wait plus generation time: time is lost elsewhere (tokenizing, retrieval, the database) |
| `assistant_prompt_tokens_total`, `assistant_completion_tokens_total` | counters | | Sudden growth with no matching traffic change |
| `assistant_answer_checks_total` | counter, `result` = `nothing_found`, `problems`, `no_code` or `failed` | In the evaluation, 55 of 245 answers with code use something that does not exist; forgotten imports come on top | Any `failed`: find the `could not be checked` log line. The answer itself is not affected. |
| `assistant_answer_problems_total` | counter, `kind` | | A new model or FastAPI version that changes the mix |
| `assistant_declined_questions_total` | counter | Questions outside FastAPI | A jump right after a release: real questions may be turned away. `OFF_TOPIC_BELOW=0` answers everything; `fastapi-assistant rag scope` shows which known questions are affected |
| `assistant_mcp_tool_calls_total` | counter, `tool`, `result` = `ok`, `invalid`, `busy` or `failed` | Mostly `ok` | Any `failed`: find the `An MCP tool failed` log line. Many `busy`: more calls than the instance can take. `MCP_ENABLED=false` turns the tools off |
| `assistant_retrieval_duration_seconds` | histogram | Only when a request sets `use_retrieval` | p95 of several seconds |

**Not visible here.** Platform 429s from Cloud Run's front end never reach the
application. They show up only in the Worker logs (`upstream_normalized`) and in
Cloud Run's request log.

**Cloud Run's own metrics** (request count, latencies, instance count, billable
instance time) are in Cloud Monitoring and need no setup.

## Routine tasks

### Rotate all generated secrets

`scripts/setup_secrets.sh` generates **new** values every time it runs:

| Secret | Where the new value goes |
|---|---|
| `ORIGIN_SHARED_SECRET` | Worker secret and GitHub secret |
| `METRICS_TOKEN` | GitHub secret and the local file |
| `API_KEY` | GitHub secret |
| `SMOKE_API_KEY` | GitHub secret (set to the new API key unless a database is configured) |

Upstash and Neon prompts can be skipped with Enter. Skipping leaves the existing
values in place.

1. Tell API key holders that the key changes. Every client using the static key gets
   401 once the new key is deployed.
2. Log in: `gh auth status` and `wr whoami`.
3. Run `bash scripts/setup_secrets.sh`. The new API key is printed once.
4. **Immediately** deploy Cloud Run with the new values:

   ```bash
   gh workflow run release.yml --ref main
   gh run watch "$(gh run list --workflow release.yml --limit 1 --json databaseId -q '.[0].databaseId')"
   ```

   Between step 3 and the end of this Release, the Worker already sends the new origin
   secret but Cloud Run still expects the old one. Every API call gets 403 during that
   window, while `/health` stays green. Do this in a quiet period.
5. Verify with [the checks](#checking-the-edge-and-the-origin). Check 4 must return 200
   with the new key.
6. [Clean up old secret versions](#clean-up-old-secret-manager-versions).

If the Release fails before `Deploy Cloud Run` (build, or the Trivy gate), the 403s
continue. Fix the Release, or restore the previous origin secret as described in
[ROLLBACK.md](ROLLBACK.md#secret-rotation-rollback).

### Rotate one secret

The script cannot rotate a single value. To rotate one, do by hand what it does.
Example for the origin secret:

```bash
secret="$("$PY" -c 'import secrets, sys; sys.stdout.write(secrets.token_hex(32))')"
printf '%s' "$secret" | gh secret set ORIGIN_SHARED_SECRET
printf '%s' "$secret" | wr secret put ORIGIN_SHARED_SECRET
unset secret
gh workflow run release.yml --ref main
```

For the API key, use `fa_` followed by 64 hex characters and set only the GitHub
secret `API_KEY`. Update `SMOKE_API_KEY` too if it held the old key. For the metrics
token, set `METRICS_TOKEN`.

Release adds a Secret Manager version only when a value changed.

### Clean up old Secret Manager versions

Rotation leaves earlier versions enabled. The Secret Manager free tier counts active
versions (see [COST_MANAGEMENT.md](COST_MANAGEMENT.md)), and old values remain
readable while they exist.

1. List the versions: `gcloud secrets versions list origin-shared-secret`.
2. Disable the older ones:
   `gcloud secrets versions disable <N> --secret origin-shared-secret`.
3. After a day without problems, destroy them:
   `gcloud secrets versions destroy <N> --secret origin-shared-secret`.

Destroying is permanent and removes the option to restore that value
([ROLLBACK.md](ROLLBACK.md#secret-rotation-rollback)). The secrets are
`origin-shared-secret`, `api-key`, `metrics-token`, `database-url` and `sentry-dsn`.

### Issue and revoke database keys

Neon is configured (`DATABASE_URL` in Secret Manager). Locally the CLI needs the
same URL in `DATABASE_URL`, or it exits with `DATABASE_URL is not set`.
`"$PY" -m fastapi_assistant` is the same CLI as `fastapi-assistant`; use either.

```bash
read -rs DATABASE_URL; export DATABASE_URL        # paste the Neon URL at the hidden prompt
"$PY" -m fastapi_assistant keys create <name>     # key printed once
"$PY" -m fastapi_assistant keys list              # id, display prefix, status, name
"$PY" -m fastapi_assistant keys revoke fa_AbC123  # revoke by display prefix
unset DATABASE_URL
```

How long a revoked key keeps working:

- each origin instance caches a positive lookup for `KEY_CACHE_TTL_S` (60 s), and
  relies on it for `KEY_CACHE_STALE_S` (300 s) more while Postgres is unreachable;
- with Upstash, the edge may serve cached answers to that key for up to
  `KEY_VERIFIED_TTL_SECONDS` (300 s).

The static `API_KEY` cannot be revoked. [Rotate it](#rotate-one-secret) instead.

### Deploy a code change

1. Merge the PR to `main`. The Release workflow then:
   - builds and scans the image (it fails on fixable HIGH or CRITICAL CVEs);
   - keeps a copy of the pinned GGUF in a GitHub release (`mirror-weights`);
   - copies the amd64 image to Artifact Registry;
   - syncs the secrets;
   - deploys Cloud Run;
   - polls `/health` and `/ready`;
   - builds `web/` and deploys the Worker with its static assets (`deploy-edge`);
   - runs the k6 smoke test through the edge (`smoke-edge`);
   - asks the example questions of the web UI once, so that the edge cache has their
     answers (`warm-cache`). While it runs, for up to a few minutes, visitors share the
     queue with it.

   Merges that change only `**.md`, `docs/**`, `eval/**` or `tests/load/**` do not
   trigger it.
2. Watch it: `gh run list --workflow release.yml --limit 3`, then `gh run watch <id>`.
3. Verify with [the checks](#checking-the-edge-and-the-origin).

### Deploy a new model release

1. Normal path (the credentials are configured):
   1. Run the "Train on Kaggle" workflow. It trains, publishes the GGUF and runs the
      eval gate. It publishes with the `HF_TOKEN` GitHub secret; attaching the token to
      the kernel on Kaggle as well is optional
      ([../DEPLOYMENT.md](../DEPLOYMENT.md#accounts-and-where-each-value-goes)).
   2. It opens a PR that changes `model-release.json`, `eval/baseline.json` (and `.md`),
      `eval/best.json` and the score tables in the README and the model card.
   3. Review the eval table and merge. Release deploys it.
2. Manual pin, for example a different published GGUF:
   1. Edit `model-release.json`: `repo_id`, `filename`, a commit `revision` and its
      `sha256`.
   2. Compute the hash from the exact file at that revision:

      ```bash
      "$PY" -c "import json; from pathlib import Path; from huggingface_hub import hf_hub_download; from fastapi_assistant.hub import sha256_file; g = json.load(open('model-release.json'))['gguf']; print(sha256_file(Path(hf_hub_download(g['repo_id'], g['filename'], revision=g['revision']))))"
      ```

   3. Open a PR. The "Model eval gate" workflow runs on PRs that touch
      `model-release.json`.
   4. Merge. Release deploys it.
3. A wrong `sha256` makes the new revision fail its startup probe. The deploy fails
   and the previous revision keeps serving (see INCIDENT_RESPONSE.md, "Checksum
   mismatch").
4. The answer cache is namespaced by the Worker's `MODEL_VERSION`. Release's
   `deploy-edge` job sets it to the model version plus the commit, so every deployed
   commit starts an empty cache and no manual step is needed.
5. Verify. `curl -sS "$EDGE_URL/health"` must show the new `model_version`.

### Deploy the Worker by hand (emergency fallback)

Release deploys the Worker on every run. Deploy by hand only when Release cannot, for
example during a Cloudflare token problem or a CI outage. The next Release run
replaces whatever you deploy here with `main`.

`wrangler deploy` **replaces all vars** with those in `wrangler.toml`, where
`ORIGINS = ""`, unless you pass them. A deploy without
`--var ORIGINS:...` makes every API call return `502 No origin configured`. Always
pass both `--var ORIGINS:...` and `--var MODEL_VERSION:...`, as below. While
`PUBLIC_DEMO` is on, also pass `--var REQUIRE_API_KEY:false`, as Release does;
otherwise the edge asks every caller for a key.
Without `--var TOOLS_ORIGINS:...` (the URL of the Cloud Run service `fastapi-assistant-tools`)
the tools at `/mcp` work too, from the service with the model.

```bash
git switch main && git pull --ff-only
(cd deploy/cloudflare-worker && npm ci)
(cd web && npm ci && npm run build)                  # the Worker serves web/dist
ORIGINS="$(gh variable get EDGE_ORIGINS)"            # Cloud Run URL; not echoed
MODEL_VERSION="$("$PY" -c "import json; print(json.load(open('model-release.json'))['model_version'])")"
MODEL_VERSION="$MODEL_VERSION-$(git rev-parse --short=12 HEAD)"   # cache namespace, as Release sets it
wr deploy --dry-run --var "ORIGINS:$ORIGINS" --var "MODEL_VERSION:$MODEL_VERSION"
wr deploy --var "ORIGINS:$ORIGINS" --var "MODEL_VERSION:$MODEL_VERSION" \
  --message "main@$(git rev-parse --short HEAD)"
unset ORIGINS
```

Then:

1. Run `wr deployments list` and confirm the new version.
2. Rerun [the checks](#checking-the-edge-and-the-origin).

The `--message` records which commit is live, so a manual deploy can be told apart
from a Release deploy in `wr deployments list`. Secrets carry over between deploys.

### Change the instance cap

The cap is the repository variable `CLOUD_RUN_MAX_INSTANCES` (default 2). It is the
only hard spending limit. Raising it costs money beyond the free tier and needs owner
approval.

```bash
gh variable set CLOUD_RUN_MAX_INSTANCES --body 1      # persists across Releases
gcloud run services update "$SERVICE" --region "$REGION" --max-instances 1   # applies now
```

A manual `gcloud` change alone is overwritten by the next Release. Set the variable as
well.

## Known gaps

- **Metric alerts only send email.** There is no phone or chat paging, and the rules
  in Grafana are a copy of `deploy/grafana/alerts.yaml`: reload them after changing it.
- **An answer is asked for only every 4 hours.** A model that is loaded but writes nothing goes
  unnoticed until then ([The uptime check](#the-uptime-check)).
- **On Cloud Run everything waits while an answer is written**, `/health` and the metrics scrape
  too, except the tools at `/mcp`, which have a service of their own. A slow `/health` is no
  fault by itself
  ([DECISIONS.md](../architecture/DECISIONS.md), ADR-003).
- **Metrics are per instance and short-lived** ([Metrics](#metrics)). Those of the tools service
  are not scraped; its calls are in the Worker's and Cloud Run's request logs.
- **A manual Worker deploy drifts from `main` until the next Release.** Use
  `wr deployments list` and the deploy message to see what is live.
- **Keyless abuse cannot be attributed.** Worker logs record part of a key's hash
  (`rl_key_id`), but not the client IP, and the origin sees only the edge.

## Related documents

- [INCIDENT_RESPONSE.md](INCIDENT_RESPONSE.md)
- [ROLLBACK.md](ROLLBACK.md)
- [COST_MANAGEMENT.md](COST_MANAGEMENT.md)
- [BACKUP_AND_RECOVERY.md](BACKUP_AND_RECOVERY.md)
- [../security/SECURITY_AUDIT.md](../security/SECURITY_AUDIT.md)
- [../DEPLOYMENT.md](../DEPLOYMENT.md)
- [../audit/INITIAL_AUDIT.md](../audit/INITIAL_AUDIT.md)
- [../audit/PERFORMANCE_BASELINE.md](../audit/PERFORMANCE_BASELINE.md)
