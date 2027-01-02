---
description: "How to run the live service: session setup, checks of the edge and the origin, logs, metrics, alerts and routine tasks."
---

# Runbook

For whoever operates the live service: how to check that it works, where logs and metrics
are, and how to do the routine tasks. For an outage go to [Incident
response](INCIDENT_RESPONSE.md), to undo a change go to [Rollback](ROLLBACK.md).

## What is running

| Part | What it is | Defined in |
| --- | --- | --- |
| Edge Worker | Cloudflare Worker `fastapi-assistant-edge`. Serves the web UI, limits and caches requests, and forwards them | `deploy/cloudflare-worker/`, `web/` |
| Origin | Cloud Run service `fastapi-assistant` in `us-central1`: the API with the model on CPU, 2 vCPU and 4 GiB, scales to zero. At most `CLOUD_RUN_MAX_INSTANCES` instances, 1 on the live demo | `deploy/cloudrun/service.yaml` |
| Tools service | Cloud Run service `fastapi-assistant-tools`: the same image without a model, for `/mcp`. 1 vCPU and 1 GiB, scales to zero, at most 1 instance. If it does not answer, the edge asks the origin | `deploy/cloudrun/tools.yaml` |
| Model | The release `v2026.11.14-72d6b37`, a GGUF file of about 1 GB. An instance downloads it when it starts, from a GitHub release or else from the Hugging Face Hub, and checks its SHA-256 | `model-release.json` |
| Backup model | Qwen2.5-Coder-32B on Workers AI. Answers callers without a key while the origin cannot be reached or the month is used up | `BACKUP_MODEL` in `wrangler.toml` |
| Upstash Redis | Shared rate limits, the answer cache and the count for the [monthly limit](COST_MANAGEMENT.md#the-hard-limits) | `deploy/cloudflare-worker/src/` |
| Neon Postgres | Database `fastapi_assistant`: keys per user, usage and ratings | `src/fastapi_assistant/storage/` |
| Grafana Cloud | Scrapes `/metrics` of the origin every minute. Has the dashboard and the [alert rules](#alerts) | `deploy/grafana/` |
| Sentry | Gets the errors of both Cloud Run services (environments `cloud-run` and `cloud-run-tools`) and the result of the [uptime check](#the-uptime-check) | `api.py`, `uptime.ts` |
| Secrets | GitHub Actions secrets are the source. Release copies them to Google Secret Manager and to the Worker | `scripts/setup_secrets.sh` |

A merge to `main` starts the Release workflow, which deploys both Cloud Run services and
then the edge Worker
([stages](../architecture/DEPLOYMENT_ARCHITECTURE.md#release-workflow-stages)).
[Implementation status](../IMPLEMENTATION_STATUS.md) says what is live and what is optional.

## Session setup

Every command in the operations pages expects this session. Run it from the repository root
in bash (Git Bash on Windows), after `gh auth login`, `gcloud auth login` and `npm ci` in
`deploy/cloudflare-worker`. It prints no secret, project id or Cloud Run address.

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

- Log in to Cloudflare once with `wr login`.
- Without access to Secret Manager, type the key at a hidden prompt:
  `read -rs FA_API_KEY; export FA_API_KEY`.
- `curl -H "X-API-Key: $FA_API_KEY"` puts the key on the command line of `curl`. Work on a
  computer that nobody else uses.
- The output of `gcloud` and `wr versions view` can contain the project id or the address of
  the origin. Do not paste it into an issue.

## Checking the edge and the origin

Run the checks in order. They cost a few short answers.

```bash
# 1. The edge serves the web UI.
curl -sS -o /dev/null -w '%{http_code} %{content_type}\n' "$EDGE_URL/"

# 2. The edge reaches the origin, and the model is loaded.
curl -sS "$EDGE_URL/health"; echo
curl -sS -o /dev/null -w 'ready: %{http_code}\n' "$EDGE_URL/ready"

# 3. A call without a key.
curl -sS -o /dev/null -w 'no key: %{http_code}\n' -X POST "$EDGE_URL/generate" \
  -H 'Content-Type: application/json' -d '{"question":"hi","max_new_tokens":8}'

# 4. A call with a key, end to end (short, to keep the cost down). Prints the headers only.
curl -sS -D - -o /dev/null -X POST "$EDGE_URL/generate" \
  -H "X-API-Key: $FA_API_KEY" -H 'Content-Type: application/json' \
  -d '{"question":"How do I declare a path parameter?","max_new_tokens":32}'

# 5. The origin refuses a call that did not come through the edge.
curl -sS -w '\ndirect: %{http_code}\n' -X POST "$CLOUD_RUN_URL/generate" \
  -H 'Content-Type: application/json' -d '{"question":"hi"}'

# 6. The metrics need a token at the origin and are hidden at the edge.
curl -sS -o /dev/null -w 'metrics, no token: %{http_code}\n' "$CLOUD_RUN_URL/metrics"
curl -sS -o /dev/null -w 'metrics at edge: %{http_code}\n' "$EDGE_URL/metrics"

# 7. The tools service answers at /mcp.
curl -sS -D - -X POST "$EDGE_URL/mcp" -H "X-API-Key: $FA_API_KEY" \
  -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":1,"method":"ping"}'; echo
```

| Check | Good result | Otherwise |
| --- | --- | --- |
| 1 | `200 text/html` | The edge is down |
| 2 | `"status":"ok"`, `"model_loaded":true`, `"load_state":"ready"` and the version from `model-release.json`; then `ready: 200` | `"status":"backup"`: no origin can be reached. `ready: 503`: the model is loading or has failed to load (`load_state`) |
| 3 | `no key: 200` on the public demo, `no key: 401` with `PUBLIC_DEMO=false` | On the public demo a 200 can also come from the backup model, so check 4 decides |
| 4 | `200` with `x-request-id`, `x-served-by: origin-0`, `x-cache: MISS` and the `x-ratelimit-*` headers. A repeat gives `x-cache: HIT` and `x-served-by: edge-cache` | [Symptoms, causes and actions](INCIDENT_RESPONSE.md#symptoms-causes-and-actions) |
| 5 | `{"detail":"Direct origin access is not allowed"}` and `direct: 403` | 200 or 401: the origin runs without its secret. Treat it as SEV1 |
| 6 | `metrics, no token: 401`, `metrics at edge: 404` | 200: the metrics are public. Set `METRICS_TOKEN` and run Release |
| 7 | `200`, `x-served-by: tools-0` and an empty `result` | `origin-0`: the tools service did not answer, and the origin took over |

A first request after a pause can take tens of seconds, because an instance starts,
downloads the model and loads it. The edge waits at most 150 s (`ORIGIN_TIMEOUT_MS`), then
answers 504. Run check 2 first to start an instance.

While an answer is written, every other request to that instance waits, `/health` and
`/metrics` too
([ADR-003](../architecture/DECISIONS.md#adr-003-cloud-run-with-request-based-billing-and-a-maxscale-cap-as-the-primary-origin)).
A slow `/health` alone is no fault.

Do not send bursts to test the capacity. What is known about it is in the
[performance baseline](../audit/PERFORMANCE_BASELINE.md#capacity-statement).

### What the probes mean

| Endpoint | Answers 200 when | Used by |
| --- | --- | --- |
| `/health` | The process runs, even if the model failed to load. `load_state` is `idle`, `loading`, `ready` or `failed` | Cloud Run every 30 s (liveness), the web UI every 30 s per visible tab, the Uptime workflow |
| `/ready` | The model is downloaded, verified and loaded. A 503 also starts a load if none runs, so a failed load is tried again. The tools service asks for the documentation index instead | Cloud Run every 5 s at the start, for at most 240 s, and the uptime check |

Both are public at the edge, with the limit for callers without a key (10 a minute per IP
address).

## The uptime check

Two checks watch the service. Both send an email when something is wrong.

**From the edge, every 5 minutes** (`deploy/cloudflare-worker/src/uptime.ts`). A cron
trigger of the Worker asks all of these at once:

| Asked | Fails when |
| --- | --- |
| `GET /ready` of the origin | The origin is down or the model is not loaded |
| `GET /v1/models` of the origin | The origin secret differs from that of the edge (403) |
| `ping` to `/mcp` of the tools service | The service is down, or its secret differs |
| `PING` to Redis | Upstash fails. Then nothing counts towards the monthly limit |

- It sends no API key, so a 401 counts as an answer.
- It waits for each answer as long as for a user's request (150 s), because a service that
  is writing an answer lets everything else wait.
- The result goes to the Sentry monitor `edge-uptime`. Sentry opens an issue after two
  failures in a row, or when the checks stop coming, and closes it after the next success.
- Sentry does not say what failed. The Worker's log does, for example
  `"failures":["origin-0 /ready: HTTP 503"]`:

    ```bash
    wr tail --format json --search uptime   # live; older runs are in the Cloudflare dashboard
    ```

- Without the Worker secret `SENTRY_DSN` the result is only in this log. `report_error` in
  it says why Sentry did not take a result.

**From outside, every 4 hours** (`.github/workflows/uptime.yml`). GitHub Actions asks the
edge for `/health`, then with `SMOKE_API_KEY` for `/v1/models` and for an answer of 16
tokens. It fails when the status is not `ok` (also while the backup model answers) or the
answer is empty.

```bash
gh run list --workflow uptime.yml --limit 5   # the last runs
gh workflow run uptime.yml                    # run it now
```

GitHub starts scheduled runs late, skips some, and turns them off in a public repository
after 60 days without activity.

Neither check covers streaming or the quality of an answer.

## Logs

The edge and the origin log the same request id. Take it from the `x-request-id` header that
the caller saw. The edge keeps an id that the client sends if it has 1 to 128 characters of
`A-Z a-z 0-9 . _ : -`.

### Worker logs

```bash
wr tail --format pretty                             # every request
wr tail --format json --search <request-id>         # one request
wr tail --format json --search upstream_failures    # attempts at an origin that failed
wr tail --format json --search upstream_normalized  # errors of Cloud Run's front end
wr tail --status error                              # exceptions in the Worker
```

`wr tail` shows live requests only. The last days are in the Cloudflare dashboard (Workers,
`fastapi-assistant-edge`, Logs).

Each request is one JSON line with `event: "request"`:

| Field | Meaning |
| --- | --- |
| `request_id`, `method`, `path`, `status`, `duration_ms` | The request and what the client received |
| `rl_identity` | `key`, or `ip` for a caller without a key and for public paths. Neither value is logged |
| `rl_key_id` | First 12 hex characters of the SHA-256 of the key that was sent, valid or not. For a key that you hold, `printf '%s' "$KEY" \| sha256sum \| cut -c1-12` prints the same |
| `rl_scope` | `redis`: the shared counter. `local`: Upstash failed, and this isolate counts alone |
| `cache` | `HIT`, `MISS`, or `BYPASS` when the request cannot be cached or Upstash failed. `null` when the edge answered earlier (401, 404, 405, 413, 429) |
| `attempts`, `origin_index` | How many services were asked, and which one answered, counted from 0. `null`: none. For `/mcp` the tools service is 0 and the origin 1 |
| `upstream_failures` | One entry per failed attempt, such as `origin-0: timeout after 150000 ms`. Numbered like `origin_index`, so for `/mcp` `origin-0` is the tools service. An HTTP status is listed only if another service was asked after it |
| `skipped_origins` | Services left out because three attempts in a row failed without an answer, for 30 s. A single origin is skipped only if the backup model can answer |
| `over_monthly_limit` | `true`: no origin was asked, because `ORIGIN_SECONDS_PER_MONTH` is used up |
| `backup`, `backup_error` | `answered` or `failed`: what became of the question to the backup model, and why it failed |
| `upstream_normalized` | `true`: Cloud Run's front end refused the request (429, 502, 503 or 504), and the edge turned its page into a JSON error |
| `client_gone` | `true` with status 499: the client left before an answer came. The edge stopped its request to the origin |
| `redis_error` | What Upstash said, for example `upstash pipeline HTTP 401` after a wrong token |
| `error` | An exception in the Worker. The client got `500 Internal edge error` |

Other lines have `event: "uptime"` (a run of the uptime check) or
`event: "cache_write_error"`.

### Cloud Run logs

Every line of the service is a JSON object with `ts`, `level`, `severity`, `logger` and
`message`. Lines about a request also have `request_id`, `method`, `path`, `status_code` and
`duration_ms`. Errors have `exc_info`.

```bash
# For the tools service, use service_name="fastapi-assistant-tools".
BASE='resource.type="cloud_run_revision" AND resource.labels.service_name="fastapi-assistant"'

# One request.
gcloud logging read "$BASE AND jsonPayload.request_id=\"<request-id>\"" --freshness 1d --format json

# Errors of the service in the last hour.
gcloud logging read "$BASE AND jsonPayload.level=\"ERROR\"" --freshness 1h --limit 50 --format json

# Starts: download, checksum, loading.
gcloud logging read "$BASE AND (jsonPayload.message:\"Fetching\" OR jsonPayload.message:\"Verified sha256\" OR jsonPayload.message:\"Model ready\" OR jsonPayload.message:\"Failed to load\")" --freshness 1d --limit 20

# Cloud Run's own request log, with the requests that it refused itself.
gcloud logging read "$BASE AND log_id(\"run.googleapis.com/requests\") AND httpRequest.status>=429" --freshness 1h --limit 50
```

| Message | Meaning |
| --- | --- |
| `Fetching the GGUF from the mirror ...` | The download from the GitHub release has started |
| `The GGUF mirror failed, using the Hub instead` | That copy is missing, out of reach or has a wrong SHA-256 |
| `Fetching <file> from <repo>@<revision>` | The download from the Hub has started |
| `Rate limited. Waiting N s` | The Hub answered 429. It limits downloads per IP address, and those of Cloud Run are shared |
| `Verified sha256 of <file> in N s` | The file is the released one |
| `Model ready (backend=llamacpp, ...) in N s` | The instance can answer |
| `Failed to load model (llamacpp backend)` | `exc_info` has the cause |
| `Generation failed`, `Streaming generation failed` | The client got a 500, or an error event in a stream |
| `API key lookup failed`, `Failed to record usage`, `Failed to record feedback` | Postgres is away or refuses |
| `Retrieval failed; answering without context` | The documentation search failed, the question was answered |
| `Could not tell whether the question is about FastAPI; answering it` | The check of the topic failed, the question was answered |
| `The answer could not be checked` | The answer went out without `api_check` |
| `An MCP tool failed` | A call of a tool failed |

## Metrics

Use the dashboard in Grafana Cloud for trends. For a reading at this moment:

```bash
curl -sS "$CLOUD_RUN_URL/metrics" -H "Authorization: Bearer $METRICS_TOKEN" | grep -E '^assistant_'
```

- The values are those of one instance since its start. Counters begin at 0 with each new
  one.
- For a histogram, `_sum / _count` is the mean.
- What Cloud Run's front end refuses is not in them. It is in the Worker's log
  (`upstream_normalized`) and in Cloud Run's request log.
- The tools service is not scraped. Its calls are in the logs.
- Request counts, latencies and instances of Cloud Run itself are in Cloud Monitoring.

`src/fastapi_assistant/metrics.py` defines the metrics:

| Metric | Labels | Normal | Look closer when |
| --- | --- | --- | --- |
| `assistant_model_loaded` | | 1 | 0 on an instance that gets traffic |
| `assistant_build_info` | `backend`, `model`, `model_version` | As in `model-release.json` | Another version |
| `assistant_inflight_generations` | | 0 or 1 | Stays at 1 without traffic |
| `assistant_queue_depth` | | 0 | 3: the next request gets a 429 |
| `assistant_queue_wait_seconds` | histogram | Near 0 when idle | A 95th percentile above 20 s. At 60 s a request gets a 503 |
| `assistant_time_to_first_token_seconds` | histogram, `endpoint` | [1 to 6 s](../audit/PERFORMANCE_BASELINE.md#the-deployed-model), streams only, without the wait in the queue | Longer with short prompts |
| `assistant_generation_duration_seconds` | histogram, `endpoint`, `stream` | Grows with the length of the answer | Near 60 s (`GENERATION_TIMEOUT_S`) |
| `assistant_generation_tokens_per_second` | histogram | [7.6 to 15](../audit/PERFORMANCE_BASELINE.md#the-deployed-model) on average | A mean below 4 |
| `assistant_generation_finish_total` | `reason` | `stop`, some `length` | Any `timeout`. Many `cancelled`: clients leave before the end |
| `assistant_generation_errors_total` | | 0 | Any increase: find `Generation failed` in the log |
| `assistant_admission_rejections_total` | `reason`: `queue_full`, `wait_too_long`, `queue_timeout`, `caller_gone` | 0 | A lasting rate. `caller_gone` is a client that left the queue |
| `assistant_prompt_too_long_total` | | Rare | It grows: a client sends prompts that do not fit into 2,048 tokens |
| `assistant_http_requests_total` | `route`, `method`, `status` | No 5xx, except 503 of `/ready` during a start | 5xx on other routes |
| `assistant_http_request_duration_seconds` | histogram, `route` | Wait in the queue plus generation. For a stream, the time until it starts | Much more than that |
| `assistant_prompt_tokens_total`, `assistant_completion_tokens_total` | | | They grow without more requests |
| `assistant_answer_checks_total` | `result`: `nothing_found`, `problems`, `no_code`, `failed` | `problems` is common with this model | Any `failed` |
| `assistant_answer_problems_total` | `kind` | | The mix changes after a release |
| `assistant_declined_questions_total` | | Questions outside FastAPI | A jump after a release. `fastapi-assistant rag scope` shows which known questions are declined, `OFF_TOPIC_BELOW=0` answers all |
| `assistant_mcp_tool_calls_total` | `tool`, `result`: `ok`, `invalid`, `busy`, `failed` | `ok` | `failed` or many `busy`. Grafana sees only the calls that the origin took |
| `assistant_retrieval_duration_seconds` | histogram | Only with `use_retrieval` | Several seconds |

### Alerts

The rules are in `deploy/grafana/alerts.yaml`. Grafana Cloud has a copy of them: load them
again after a change ([deployment guide](../DEPLOYMENT.md)).

| Rule | Fires when | For |
| --- | --- | --- |
| `AssistantHighErrorRate` | More than 5% of requests end in 5xx, probes and scrapes left out | 10 min |
| `AssistantSaturated` | More than 0.05 requests a second are refused by the queue | 15 min |
| `AssistantLongQueueWait` | The 95th percentile of the wait is above 20 s | 15 min |
| `AssistantSlowGenerations` | The 95th percentile of a generation is above 60 s | 15 min |
| `AssistantThroughputDrop` | The mean speed is below 4 tokens a second | 30 min |
| `AssistantModelNotLoaded` | An instance runs without a loaded model | 10 min |
| `AssistantTimeouts` | Generations end at `GENERATION_TIMEOUT_S` | 30 min |

Everything reaches the owner by email. There is no phone or chat paging.

| Sender | About |
| --- | --- |
| Sentry | The uptime check, and errors of the services that it rates as high priority |
| GitHub | A failed run of the Uptime workflow or of Release |
| Grafana Cloud | The rules above |
| Google Cloud | 50% and 100% of the [budget](COST_MANAGEMENT.md#watching-spend) |

## Routine tasks

### Deploy a code change

1. Merge the pull request to `main`. Changes only to Markdown files, `docs/`, `eval/` or
   `tests/load/` do not start a Release. To start one by hand:
   `gh workflow run release.yml --ref main`.
2. Watch it:

    ```bash
    gh run watch "$(gh run list --workflow release.yml --limit 1 --json databaseId -q '.[0].databaseId')"
    ```

3. Run [the checks](#checking-the-edge-and-the-origin).

Every deployed commit starts with an empty answer cache. At its end, Release asks the
example questions of the web UI to fill it, and visitors share the queue with it for a few
minutes.

### Deploy a new model release

The normal way is the "Train on Kaggle" workflow, which trains, publishes, runs the
evaluation gate and opens a pull request ([model
pipeline](../architecture/MODEL_PIPELINE.md#gate-2-production-backend-eval)). Read the
evaluation in it and merge. Release deploys the model.

To pin another published GGUF file by hand:

1. Edit `gguf` in `model-release.json`: `repo_id`, `filename`, and as `revision` a commit or
   a tag that is never moved. Give `model_version` a new value.
2. Compute the SHA-256 of exactly that file and put it into `gguf.sha256`:

    ```bash
    "$PY" -c "import json; from pathlib import Path; from huggingface_hub import hf_hub_download; from fastapi_assistant.hub import sha256_file; g = json.load(open('model-release.json'))['gguf']; print(sha256_file(Path(hf_hub_download(g['repo_id'], g['filename'], revision=g['revision']))))"
    ```

3. Open a pull request. The "Model eval gate" workflow scores the model.
4. Merge, and check that `curl -sS "$EDGE_URL/health"` shows the new `model_version`.

With a wrong `sha256` the new revision never becomes ready, the deploy fails, and the
previous revision keeps serving.

### Deploy the Worker by hand (emergency fallback)

Only when Release cannot, for example while GitHub Actions is down. The next Release
replaces what you deploy here.

`wrangler deploy` replaces all variables with those of `wrangler.toml`. There `ORIGINS` is
empty, so a deploy without `--var ORIGINS:...` makes calls fail with
`502 No origin configured`, and `REQUIRE_API_KEY` is `true`, which closes the public demo.
Pass all four variables, as Release does:

```bash
git switch main && git pull --ff-only
(cd deploy/cloudflare-worker && npm ci)
(cd web && npm ci && npm run build)                  # the Worker serves web/dist

ORIGINS="$(gh variable get EDGE_ORIGINS)"            # not echoed
TOOLS_ORIGINS="$(gcloud run services describe fastapi-assistant-tools --region "$REGION" --format='value(status.url)')"
REQUIRE_API_KEY=true; [ "$(gh variable get PUBLIC_DEMO)" = true ] && REQUIRE_API_KEY=false
MODEL_VERSION="$("$PY" -c "import json; print(json.load(open('model-release.json'))['model_version'])")"
MODEL_VERSION="$MODEL_VERSION-$(git rev-parse --short=12 HEAD)"   # cache namespace, as Release sets it
[ -n "$ORIGINS" ] || echo "STOP: EDGE_ORIGINS is empty"

vars=(--var "ORIGINS:$ORIGINS" --var "TOOLS_ORIGINS:$TOOLS_ORIGINS"
  --var "MODEL_VERSION:$MODEL_VERSION" --var "REQUIRE_API_KEY:$REQUIRE_API_KEY")
wr deploy --dry-run "${vars[@]}"
wr deploy "${vars[@]}" --message "main@$(git rev-parse --short HEAD)"
unset ORIGINS TOOLS_ORIGINS vars
```

Then confirm the new version with `wr deployments list` and run [the
checks](#checking-the-edge-and-the-origin). The message tells a manual deploy from one of
Release. Secrets of the Worker stay as they are. With an empty `TOOLS_ORIGINS` the origin
answers `/mcp` too.

### Rotate all generated secrets

`scripts/setup_secrets.sh` makes new values each time it runs without options:

| Secret | Where the script puts it |
| --- | --- |
| `ORIGIN_SHARED_SECRET` | Worker and GitHub |
| `METRICS_TOKEN` | GitHub and `~/.config/fastapi-assistant/metrics_token` |
| `API_KEY` | GitHub. Printed once, or with `--non-interactive` saved to `~/.config/fastapi-assistant/api_key` |
| `SMOKE_API_KEY` | GitHub: the new API key, or a new database key if you enter the Neon URL |

From step 3 to the end of the Release, the Worker sends the new origin secret and Cloud Run
still expects the old one. Every API call gets a 403 in that time, while `/health` stays
green. Choose a quiet hour, unless a secret has leaked.

1. Tell everybody who uses the static key that it changes.
2. Check the logins: `gh auth status` and `wr whoami`.
3. Run `bash scripts/setup_secrets.sh`. Press Enter at the questions for Upstash and Neon to
   keep those values.
4. Deploy at once:

    ```bash
    gh workflow run release.yml --ref main
    gh run watch "$(gh run list --workflow release.yml --limit 1 --json databaseId -q '.[0].databaseId')"
    ```

    The new run takes some seconds to appear in the list.

5. Run the [session setup](#session-setup) again for the new values, then
   [the checks](#checking-the-edge-and-the-origin). Check 4 must give 200.
6. Put the new metrics token into the scrape job in Grafana Cloud. Until then its scrapes
   get a 401.
7. [Clean up the old versions](#clean-up-old-secret-manager-versions).

If the Release fails before it has deployed Cloud Run, the 403s go on. Repair the Release,
or put the old value back ([secret rotation
rollback](ROLLBACK.md#secret-rotation-rollback)).

To add Upstash or Neon without a rotation, run
`bash scripts/setup_secrets.sh --storage-only` and then Release.

### Rotate one secret

Do by hand what the script does. For the origin secret:

```bash
secret="$("$PY" -c 'import secrets, sys; sys.stdout.write(secrets.token_hex(32))')"
printf '%s' "$secret" | gh secret set ORIGIN_SHARED_SECRET
printf '%s' "$secret" | wr secret put ORIGIN_SHARED_SECRET
unset secret
gh workflow run release.yml --ref main
```

For the static API key:

```bash
secret="fa_$("$PY" -c 'import secrets, sys; sys.stdout.write(secrets.token_hex(32))')"
printf '%s' "$secret" | gh secret set API_KEY
unset secret
gh workflow run release.yml --ref main
```

- If `SMOKE_API_KEY` held the old key, set it too before the `unset`.
- For the metrics token use `token_hex(24)` and the GitHub secret `METRICS_TOKEN`, then
  update the scrape job in Grafana Cloud.
- Afterwards follow steps 4 to 7 [above](#rotate-all-generated-secrets).
- Do not edit Secret Manager directly. The next Release puts the value from GitHub back.

### Clean up old Secret Manager versions

A rotation leaves the old versions enabled. They can still be read, and they count towards
the [free allowance](COST_MANAGEMENT.md#free-allowances). The secrets are
`origin-shared-secret`, `api-key`, `metrics-token`, `database-url` and `sentry-dsn`. For
each:

```bash
gcloud secrets versions list origin-shared-secret
gcloud secrets versions disable <N> --secret origin-shared-secret   # every version but the newest
gcloud secrets versions destroy <N> --secret origin-shared-secret   # after a day without problems
```

Destroying cannot be undone, and the value is then gone for a
[rollback](ROLLBACK.md#secret-rotation-rollback). After a leak, do not wait the day.

### Issue and revoke database keys

Needs the project installed with its `postgres` extra (`pip install -e ".[postgres]"`) and
the URL of the Neon database:

```bash
read -rs DATABASE_URL; export DATABASE_URL        # paste the Neon URL at the hidden prompt
"$PY" -m fastapi_assistant keys create <name>     # the key is printed once
"$PY" -m fastapi_assistant keys list              # id, display prefix, status, name
"$PY" -m fastapi_assistant keys revoke fa_AbC123  # by display prefix
unset DATABASE_URL
```

`keys revoke` answers `Revoked 1 key(s)`. A revoked key still works for a short time:

| Where | How long |
| --- | --- |
| At an origin instance that has accepted it before | 60 s (`KEY_CACHE_TTL_S`), and 300 s more while Postgres is away (`KEY_CACHE_STALE_S`) |
| For cached answers at the edge | 300 s (`KEY_VERIFIED_TTL_SECONDS`). On the public demo cached answers need no key |

The static `API_KEY` cannot be revoked. [Rotate it](#rotate-one-secret).

### Change the instance cap

`CLOUD_RUN_MAX_INSTANCES` bounds the cost. Raising it is a
[decision of the owner](COST_MANAGEMENT.md#changes-that-cost-money).

```bash
gh variable set CLOUD_RUN_MAX_INSTANCES --body 1      # for every later Release
gcloud run services update "$SERVICE" --region "$REGION" --max-instances 1   # at once
```

Set both. The next Release overwrites a change made only with `gcloud`.

## Known gaps

- A model that is loaded but writes nothing goes unnoticed for up to 4 hours, because only
  the Uptime workflow asks for an answer.
- Abuse without a key cannot be traced. The Worker's log has no IP address, and the origin
  sees only the edge.
- A Worker that was deployed by hand can differ from `main` until the next Release. Compare
  the message in `wr deployments list`.
