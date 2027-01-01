# Cost management

The deployment is built to run inside free tiers. This document lists:

- the free-tier limits that matter;
- the guardrails in this repository that keep usage inside them;
- how to watch spend;
- which changes cost money.

Commands assume the session setup in [RUNBOOK.md](RUNBOOK.md#session-setup).

**How to read the numbers.**

- **[vendor, re-check]** marks a vendor's free-tier figure as understood in November
  2026. Vendors change these. Confirm each one on the vendor's pricing page before you
  rely on it.
- **Derived** numbers are arithmetic on those figures and on this deployment's
  configuration or measurements.
- No prices are given here. Price any overage on the vendor's page.

**No capacity claim.** Nothing in this document is a claim about how many users the
service supports. The only capacity evidence is the set of one-off probes in
[../audit/PERFORMANCE_BASELINE.md](../audit/PERFORMANCE_BASELINE.md).

## The hard limits

**The edge stops asking Cloud Run when it worked 60,000 seconds in a month**
(`ORIGIN_SECONDS_PER_MONTH` in `deploy/cloudflare-worker/wrangler.toml`;
[ADR-012](../architecture/DECISIONS.md#adr-012-limit-the-month-at-the-edge-by-the-time-the-origins-work)).

- That is two thirds of the free 90,000 seconds of the service with the model. It counts
  questions and tool calls, from asking the service to the end of its answer.
- Starts without a caller, the scrapes of Grafana, `/health` and the checks that a release makes
  before it gets traffic are not counted. The remaining third is for them.
- Then the backup model answers callers without a key, and others get a 503 of the type
  `monthly_limit`. Cached answers still work. The count starts again with Google's billing
  month, at midnight Pacific Time.
- The uptime check then fails at its generation, which is how you hear of it. So does the edge
  smoke test of a release, after everything is deployed.
- It needs Upstash. While Redis fails, nothing is counted and nobody is stopped.
- To see the count, read the key `work:<YYYY-MM>` (milliseconds) in the data browser of the
  Upstash console.

**`maxScale` caps what is left.**

- Cloud Run never runs more than `CLOUD_RUN_MAX_INSTANCES` instances (default 2,
  rendered into `deploy/cloudrun/service.yaml`). The live deployment sets it to 1,
  because it runs as a public demo that serves requests without a key.
- The GCP budget created by `deploy/gcp/bootstrap.sh` only notifies:
  - default `BUDGET_USD=5`;
  - emails at 50% and 100%;
  - it never stops spending.
- Nothing caps spend on the other vendors except their own free-plan behaviour.

## Free-tier limits that matter

| Service | Free allowance | What uses it here | When exceeded |
|---|---|---|---|
| Cloud Run, request-based billing | 180,000 vCPU-seconds, 360,000 GiB-seconds and 2 million requests per month per billing account [vendor, re-check]; a small monthly outbound data allowance [vendor, re-check] | Every request that reaches the origin: API calls, `/health` from the uptime probe and from open UI tabs, and instance start-up (model download and load) | Billed per unit beyond the allowance. [The arithmetic](#cloud-run-what-consumes-the-allowance) is below. |
| Cloudflare Workers, Free plan | 100,000 requests per day, 10 ms CPU per invocation [vendor, re-check]. Requests that Workers Static Assets serves (the web UI files) are free and do not count [vendor, re-check]. Workers Logs has a daily event allowance and a few days of retention [vendor, re-check]. | Every API call, `/health` and `/ready` call, and edge-generated 401, 404, 413 or 429 counts as one Worker request | Not billed on the Free plan. Further requests fail until the daily reset [vendor, re-check], and the whole edge goes down with them: API and probe. |
| Cloudflare Workers AI | 10,000 neurons per day for the account [vendor, re-check]. An answer of the backup model with 600 tokens in and 300 out takes about 63, so that is about 150 answers. | `BACKUP_MODEL`, only while no origin can be reached. Other projects on the account share the allowance. | Not billed on the Workers Free plan: calls fail until 00:00 UTC, and the client gets the error of the origin |
| Artifact Registry | 0.5 GB of storage per month [vendor, re-check] | One amd64 image per Release. The cleanup policy keeps the two most recent versions and deletes older ones after a day. | Billed per GB-month above 0.5 GB |
| Secret Manager | 6 active secret versions and 10,000 access operations per month [vendor, re-check] | 5 secrets (`origin-shared-secret`, `api-key`, `metrics-token`, `database-url`, `sentry-dsn`). Every rotation adds versions. Each new Cloud Run instance reads all 5 at start; each Release reads them to compare. | Billed per version and per 10,000 operations above the allowance |
| Cloud Logging and Monitoring | A monthly log-ingestion allowance per project; Google Cloud's own metrics are free [vendor, re-check] | One JSON line per request plus Cloud Run's request log | Billed per GiB ingested above the allowance |
| Cloud Billing budgets | Free | One budget | |
| GitHub Actions | Standard GitHub-hosted runners, including the `ubuntu-24.04-arm` runner used by Release, are free for public repositories [vendor, re-check] | CI, Security, CodeQL, Docs, Model eval gate (about 40 minutes when a change can affect answers), Release (amd64 and arm64 builds, Worker deploy and k6 smoke test), Train (polls the Kaggle kernel, up to 330 minutes per run), and Uptime (at most 4,320 runs per 30 days; GitHub started 82 in the 30 days to 2026-12-22) | Free while the repository is public; see [Watching spend](#watching-spend) |
| GitHub Container Registry | Free for public packages [vendor, re-check] | Multi-arch images, tagged `sha-<12>` and `latest` | Private packages count against account storage [vendor, re-check] |
| Hugging Face Hub | Free public model repositories [vendor, re-check] | GGUF download at a cold start when the copy in the GitHub release fails; Release downloads a new model's GGUF once to make that copy | Not billed. Availability and download limits are outside our control (see [BACKUP_AND_RECOVERY.md](BACKUP_AND_RECOVERY.md)). |
| Kaggle | A weekly GPU quota, not officially published (about 30 hours per week is commonly cited) [vendor, re-check] | Training, about 1.5 hours per run with both evaluations and the export | The kernel stops |

Optional services. Upstash Redis, Neon Postgres, Grafana Cloud and Sentry are connected, on
their free plans.

| Service | Free allowance | Usage pattern in this repository |
|---|---|---|
| Upstash Redis | A monthly command allowance (`docs/DEPLOYMENT.md` cites about 500,000 commands per month) [vendor, re-check] | 0 to 9 commands per Worker request (table in `deploy/cloudflare-worker/README.md`). A cached answer takes at most 64 KB, a streamed one at most 256 KB, and expires after `CACHE_TTL_SECONDS` (one day). An HTTP error from Upstash, such as a quota error, makes the Worker fall back to the in-memory limiter, with no cache. |
| Neon Postgres | A storage limit per project (about 0.5 GB) and a monthly compute allowance; compute scales to zero when idle [vendor, re-check] | Key lookups (cached 60 s per instance), usage and feedback inserts. The connection pool keeps no idle connections (`min_size=0`), so an idle origin does not keep the database awake. |
| Sentry | Developer plan event quota [vendor, re-check] | Errors only, not the 503 of a service that starts; tracing is off (`SENTRY_TRACES_SAMPLE_RATE` defaults to 0) |
| Grafana Cloud | Active-series, log and retention limits (`docs/DEPLOYMENT.md` cites 10k series, 50 GB logs, 14-day retention) [vendor, re-check] | 20 metric families in `metrics.py`, each with a few bounded labels |

## Cloud Run: what consumes the allowance

The configuration (`deploy/cloudrun/service.yaml`) is:

| Setting | Value |
|---|---|
| CPU and memory per instance | 2 vCPU, 4 GiB |
| Billing | Request-based (`run.googleapis.com/cpu-throttling: "true"`) |
| `minScale` | 0 |
| `maxScale` | 2 by default; 1 on the live deployment (`CLOUD_RUN_MAX_INSTANCES`) |
| `containerConcurrency` | 8 |
| `MAX_CONCURRENCY` | 1 |
| `MAX_QUEUE` | 3 |

**What request-based billing charges for** [vendor, re-check]:

- time during which an instance is processing at least one request, rounded up to
  100 ms;
- instance start-up and shutdown time.

An idle instance is not billed. Requests that overlap on one instance are billed once,
for wall-clock time. An instance working through its queue costs the same as one long
request.

Derived from the allowance:

| Quantity | Arithmetic | Result |
|---|---|---|
| Billable instance time covered by the vCPU allowance | 180,000 vCPU-s / 2 vCPU | 90,000 s, about **25 hours** per month |
| Billable instance time covered by the memory allowance | 360,000 GiB-s / 4 GiB | 90,000 s, about 25 hours per month |
| Limiting allowance | | vCPU-seconds and GiB-seconds run out together (about 25 hours) |
| Worst case at `maxScale 2`, both instances busy for a 30-day month | 2 x 2 vCPU x 2,592,000 s | 10,368,000 vCPU-s, about **58 times** the free vCPU allowance |
| Worst case at `maxScale 1` (the live setting) | 1 x 2 vCPU x 2,592,000 s, and 1 x 4 GiB x 2,592,000 s | 5,184,000 vCPU-s and 10,368,000 GiB-s, each about 29 times the free allowance |

Per-request examples come from ten live answers of the deployed model
([../audit/PERFORMANCE_BASELINE.md](../audit/PERFORMANCE_BASELINE.md#the-deployed-model)). On
a slower day the same answers take about twice as long.

| Request | Measured duration | vCPU-seconds if alone on the instance |
|---|---|---|
| The median answer, 102 tokens | 7.7 s | about 15 |
| The longest one, 196 tokens | 17.6 s | about 35 |

Other inputs:

- **Cold starts.** Every cold start is billable. It includes downloading and hashing
  the 1 GB GGUF and loading it. The log lines `Verified sha256 of ... in N s` and
  `Model ready ... in N s` give the time for each start.
- **Probe traffic.** It is cheap per request but continuous:
  - the uptime probe sends at most 4,320 `/health` calls per 30 days (one every
    10 minutes, plus up to 3 retries when a run fails), and as many authenticated
    `/v1/models` calls and generations of 16 tokens when `SMOKE_API_KEY` is set. If all
    of them ran, at about 5 s each on 2 vCPU, the generations would take 43,000 of the
    180,000 free vCPU-seconds. GitHub skips most scheduled runs,
    so the real number is far lower (82 runs in the 30 days to 2026-12-22);
  - each UI tab left open sends one `/health` every 30 seconds, about 86,400 calls
    per 30 days.

  Both are far below 2 million requests. Each call can also keep an instance warm or
  start one.

**The tools for coding agents** run in a service of their own (`deploy/cloudrun/tools.yaml`)
with 1 vCPU and 1 GiB, and take from the same allowance:

- a call of half a second costs half a vCPU-second, so 10,000 calls a month take about 3% of
  the free vCPU-seconds;
- the worst case, its one instance busy for a 30-day month, is 2,592,000 vCPU-seconds, about 14
  times the free allowance, on top of that of the service with the model. The edge's limit of
  60 calls a minute per caller and `maxScale 1` bound it.

**Long generations.** A non-streaming request with a large `max_new_tokens`
(lowered to 384 on Cloud Run) generates for at most `GENERATION_TIMEOUT_S` (60 s
there). The edge waits 150 s, longer than queue plus generation, so that time always
produces an answer rather than a 504.

**Abandoned generations.** A generation whose client has gone stops within about two
seconds, streamed or not, because the origin is served over HTTP/2. Over HTTP/1.1, Cloud
Run does not report a client's disconnect to the container, and an abandoned request
would run, and bill, to the end of its budget
([ADR-009](../architecture/DECISIONS.md#adr-009-serve-the-origin-over-http2-so-that-client-disconnects-reach-the-app)).

## Guardrails in this repository

| Guardrail | Where | What it protects |
|---|---|---|
| `maxScale` from `CLOUD_RUN_MAX_INSTANCES` (default 2) | `service.yaml`, `release.yml` | Hard cap on parallel billable instances |
| `minScale 0` and request-based billing | `service.yaml` | No charge while idle |
| One generation per instance, a queue of 3, and `containerConcurrency 8` | `service.yaml` | Excess load is refused quickly (429 or 503) instead of piling up billable work |
| `QUEUE_TIMEOUT_S=60`, `GENERATION_TIMEOUT_S=60` (sum under the edge's 150 s) | `service.yaml`, `config.py`, `wrangler.toml` | Bound how long one request can hold an instance |
| `ORIGIN_SECONDS_PER_MONTH` | `budget.ts`, `wrangler.toml` | Stops questions and tool calls when two thirds of the free month are used |
| Budget alert at 50% and 100% of `BUDGET_USD` (default 5 USD) | `deploy/gcp/bootstrap.sh` | Early warning only |
| Edge returns 404 for unknown paths and `/metrics` | `deploy/cloudflare-worker/src/routes.ts` | Scanners never wake a scaled-to-zero origin |
| Edge returns 401 when no key is sent, with `PUBLIC_DEMO=false` | `deploy/cloudflare-worker/src/index.ts` | Keyless traffic never reaches Cloud Run. The live demo is public, so there the per-IP limit and `maxScale 1` bound it instead. |
| 64 KiB body cap at the edge and the origin | `body.ts`, `limits.py` | Large bodies are refused before parsing |
| Per-key and per-IP rate limits | `ratelimit.ts` | Bounds a single client. Shared across isolates through Upstash; per isolate only if Upstash fails. |
| Questions that are clearly not about FastAPI get a fixed reply | `scope.py` (`OFF_TOPIC_BELOW`) | No generation for them |
| Prompt token check before admission | `engines/base.py` (`fit`) | Over-long prompts get a 400 without taking a queue slot |
| Weights not baked into the image (`BAKE_MODEL=false`) | `Dockerfile`, Release does not set it | The 1 GB GGUF alone exceeds Artifact Registry's 0.5 GB free storage |
| Artifact Registry cleanup policy: keep 2 versions, delete older after a day | `deploy/gcp/bootstrap.sh` | Keeps image storage near the free allowance |
| Secret Manager version added only when a value changed | `release.yml`, "Sync secrets" | Rotations, not deploys, create versions |
| Uptime probe every 10 minutes, not more often | `uptime.yml` | Keeps probe volume to at most about 4,300 runs per month (three requests each with `SMOKE_API_KEY` set, one of them a generation of 16 tokens) |
| Build artifacts kept for 1 day | `release.yml` (`retention-days: 1`) | Minimal artifact storage |

## Watching spend

**GCP billing.**

1. Find the billing account and list its budgets:

   ```bash
   BA="$(gcloud billing projects describe "$CLOUDSDK_CORE_PROJECT" --format='value(billingAccountName)')"
   gcloud billing budgets list --billing-account "${BA#billingAccounts/}"
   unset BA
   ```

   `bootstrap.sh` creates the budget with `|| true`. Re-running it can add a second
   budget with the same name, or fail silently. Confirm that exactly one exists.
2. In the Cloud console, open Billing, then Reports. Filter by the project and group by
   service.
3. In Cloud Monitoring, chart the Cloud Run metric
   `run.googleapis.com/container/billable_instance_time` for the service. Billable
   instance time is [what consumes the
   allowance](#cloud-run-what-consumes-the-allowance).

**Artifact Registry.**
`gcloud artifacts repositories describe fastapi-assistant --location us-central1`
reports the repository size. Compare it with 0.5 GB.

**Secret Manager.** Count enabled versions per secret
([RUNBOOK.md](RUNBOOK.md#clean-up-old-secret-manager-versions) explains how to clean
up):

```bash
for s in origin-shared-secret api-key metrics-token database-url sentry-dsn; do
  printf '%s: ' "$s"; gcloud secrets versions list "$s" --filter='state=ENABLED' --format='value(name)' | wc -l
done
```

**Cloudflare.** In the dashboard, Workers & Pages, `fastapi-assistant-edge`, Metrics
shows daily requests, errors and CPU time. Compare daily requests with 100,000.

**GitHub Actions.** Free while the repository is public. If it ever becomes private:

- Actions minutes are metered, with each job rounded up to a minute [vendor, re-check];
- the Uptime workflow alone could use up to 4,320 minutes per 30 days, more than the
  minutes included with GitHub Free for private repositories [vendor, re-check].

In that case, lower the probe frequency or move the probe elsewhere first.

## When a budget alert fires

1. **50% alert.** Find the cause:
   - which service (billing report);
   - when (billable instance time);
   - who (Worker logs: one path or identity type dominating, `upstream_normalized`
     bursts).

   Expected causes include a deliberate test, a cold-start pattern, or storage over
   0.5 GB.
2. **100% alert, or a 50% alert with no explanation and usage still rising.** Contain
   first:
   - cap at one instance, or remove public invocation
     ([INCIDENT_RESPONSE.md](INCIDENT_RESPONSE.md#containment-switches));
   - then fix the cause: rotate a leaked key, lower edge rate limits, or delete images
     and secret versions.
3. Record what happened. If the budget amount no longer fits, raise `BUDGET_USD`
   deliberately. That is an owner decision.

## Changes that cost money

Each of these needs owner approval, because it moves usage beyond the free tiers or
raises the worst case.

| Change | Benefit | Cost effect |
|---|---|---|
| `minScale 1` | No cold start for the first instance | One instance kept running, and billed, while idle |
| `maxScale` above 2 | More parallel generations during bursts. The burst 429s measured on 2026-11-13 came from Cloud Run scaling out (see PERFORMANCE_BASELINE.md). | Raises [the worst case](#cloud-run-what-consumes-the-allowance) linearly |
| Bake weights into the image (`BAKE_MODEL=true`, needs a Release change) | Faster cold starts; no download at start | Image storage above 0.5 GB |
| More CPU or memory per instance | Faster generation per request | Fewer free billable hours (the 25-hour figure shrinks) |
| Workers Paid plan | Removes the 100,000-requests-per-day ceiling | Monthly plan fee |
| Paid Upstash, Neon, Sentry or Grafana tiers | Higher quotas | Monthly fees |
| GPU inference (`ENGINE_BACKEND=remote` against a GPU server) | Much higher throughput | A GPU server; not a free tier |

The backup origins (audit F-11) are not deployed. The Oracle VM is free within its own limits;
the Hugging Face Docker Space needs a paid plan.
