---
description: "How the service stays inside the free plans of its vendors: limits, guardrails, and how to watch and react to cost."
---

# Cost management

For the owner of a deployment. This page has the limits that keep the service inside free
plans, what uses them up, how to watch the spending, and which changes cost money. Commands
expect the [session setup](RUNBOOK.md#session-setup) of the runbook.

Free allowances are vendor figures, read in November 2026, and in January 2027 for Workers
AI and the cron monitor of Sentry. Vendors change them: check the vendor's page before you
rely on one. This page gives no prices. It is also no statement about how many users the
service can take; the measurements are in the [performance
baseline](../audit/PERFORMANCE_BASELINE.md).

## The hard limits

Google Cloud has no switch that stops spending at an amount. These limits of the project
bound it:

| Limit | Live value | Where | What it stops |
| --- | --- | --- | --- |
| Work per month | 60,000 s, of 90,000 s that are free | `ORIGIN_SECONDS_PER_MONTH` in `deploy/cloudflare-worker/wrangler.toml` | Questions and tool calls to Cloud Run, for the rest of the month |
| Instances of the model service | 1 (default 2) | Repository variable `CLOUD_RUN_MAX_INSTANCES` | More billable instances at the same time |
| Instances of the tools service | 1 | `deploy/cloudrun/tools.yaml` | The same |

The budget alert is not a limit. It sends an email at 50% and at 100% of `BUDGET_USD`
(default 5) and stops nothing. At the other vendors only their own free plans limit the use.

**How the limit per month works**
([ADR-012](../architecture/DECISIONS.md#adr-012-limit-the-month-at-the-edge-by-the-time-the-origins-work)):

- The edge adds up the time from sending a question or a tool call to the end of its answer,
  with at least 100 ms for each.
- It does not see starts without a caller, scrapes of the metrics, `/health`, the uptime
  check and the checks of a release. The remaining 30,000 s are for those.
- At the limit, cached answers still work and the backup model answers callers without a
  key. Everybody else gets a 503 of the type `monthly_limit`.
- The Uptime workflow and the edge smoke test of a release then fail. That is how you hear
  of it.
- The count starts again with Google's billing month, at midnight Pacific Time (UTC-8).
- It needs Upstash. While Redis fails, nothing is counted and nobody is stopped.
- `0` turns the limit off.

What to do when it is reached is in the
[incident response](INCIDENT_RESPONSE.md#monthly-limit).

## Free allowances

"When used up" says whether it costs money or stops the service.

| Service | Free allowance | What uses it | When used up |
| --- | --- | --- | --- |
| Cloud Run | 180,000 vCPU-seconds, 360,000 GiB-seconds and 2 million requests a month, per billing account | [See below](#what-uses-the-cloud-run-allowance) | Costs money |
| Artifact Registry | 0.5 GB | One amd64 image per Release. The two newest stay | Costs money |
| Secret Manager | 6 active versions and 10,000 accesses a month | 5 secrets. Each new version counts until it is destroyed. Starts and Releases read them | Costs money |
| Cloud Logging | A monthly amount per project | One line per request, and the request log of Cloud Run | Costs money |
| Cloudflare Workers | 100,000 requests a day, 10 ms CPU each. Files of the web UI are free | Every API call, `/health`, `/ready`, and refusals of the edge | Requests fail until the next day |
| Workers AI | 10,000 neurons a day for the whole account, about 150 answers of the backup model (600 tokens in and 300 out take about 63) | The backup model, and other projects on the account | The backup model fails until 00:00 UTC |
| Upstash Redis | About 500,000 commands a month | 0 to 9 commands per request ([table](../../deploy/cloudflare-worker/README.md#limits-of-the-free-plans)) | No cache and no monthly limit, and each Worker instance counts its own rate limit |
| Neon Postgres | About 0.5 GB, and a monthly compute time. Sleeps when idle | Lookups of keys, usage and ratings. The pool keeps no idle connection open | Without the database, database keys fail. The static key works |
| Grafana Cloud | 10,000 series, 50 GB of logs, 14 days of history | The 21 metric families of the model service | No effect on the service |
| Sentry | A number of events, and one cron monitor | Errors, and the uptime check. Tracing is off | No effect on the service |
| GitHub Actions | Free for public repositories | All workflows | See [Watching spend](#watching-spend) for a private one |
| GitHub Container Registry | Free for public packages | The images of each Release | |
| Hugging Face Hub | Free for public models | A start whose copy of the weights in the GitHub release fails | |
| Kaggle | A weekly GPU quota, about 30 hours, which Kaggle does not publish | Training, and writing of training rows | The run stops |

Upstash is likely to be the first to run out: at about 5 commands a request, 500,000
commands are 100,000 requests in a month, while the Worker may take 100,000 in a day.

### What uses the Cloud Run allowance

With request-based billing, an instance costs while it starts, while it shuts down, and
while it works on at least one request, rounded up to 100 ms. An idle instance costs
nothing. Requests that overlap on one instance are billed once.

| Service | Size | Free time if it were alone | Busy for a whole month of 30 days |
| --- | --- | --- | --- |
| Model service | 2 vCPU, 4 GiB | 90,000 s, 25 hours a month | 29 times the allowance. With two instances 58 times |
| Tools service | 1 vCPU, 1 GiB | 180,000 s, 50 hours a month | 14 times the allowance |

Both take from the same allowance. For the model service its two parts, vCPU and memory, run
out together.

What one request takes:

| Request | Time | Share of the allowance |
| --- | --- | --- |
| Median answer, 102 tokens ([measured 2026-12-29](../audit/PERFORMANCE_BASELINE.md#the-deployed-model)) | 7.7 s | 15 vCPU-seconds |
| Longest answer of that test, 196 tokens | 17.6 s | 35 vCPU-seconds |
| The longest that the settings allow | 60 s (`GENERATION_TIMEOUT_S`) | 120 vCPU-seconds |
| 10,000 tool calls of 0.5 s | 5,000 s | 3% |

On a slow day the same answers take about twice as long. A start comes on top: the instance
downloads and checks 1 GB of weights. The log lines `Verified sha256 of` and `Model ready`
give the times of each start.

What runs all the time, in 30 days:

| Traffic | Requests | Share of the allowance |
| --- | --- | --- |
| Uptime check of the edge, every 5 minutes | 8,640 runs | 1% for the model service, 0.5% for the tools service |
| Uptime workflow, every 4 hours | 180 answers of 16 tokens, about 5 s each | 1% |
| Scrape by Grafana, if it runs every minute | 43,200 | 5% |
| One tab of the web UI that stays visible, every 30 s | 86,400, and 172,800 commands at Upstash | 10% |

These are calculated with the minimum of 100 ms, not measured.

## Guardrails

| Guardrail | Where | Effect |
| --- | --- | --- |
| No instance without traffic, billing per request | `service.yaml`, `tools.yaml` | Idle time is free |
| One generation at a time, a queue of 3 | `service.yaml` | Too much load is refused, not stored up |
| 60 s in the queue and 60 s for an answer, less than the 150 s of the edge | `service.yaml`, `wrangler.toml` | One request cannot hold an instance for long |
| A generation stops when its client has gone | HTTP/2 to the container ([ADR-009](../architecture/DECISIONS.md#adr-009-serve-the-origin-over-http2-so-that-client-disconnects-reach-the-app)) | Nobody pays for an answer that no one reads |
| 404 for unknown paths and `/metrics`, 401 for a missing key unless the demo is public | `routes.ts`, `index.ts` | Scanners do not start an instance |
| [Rate limits](../API.md) per key and per address | `ratelimit.ts` | One caller cannot use up the month |
| 64 KiB per request body, and a check of the prompt length before the queue | `body.ts`, `limits.py`, `engines/base.py` | No work for requests that must fail |
| Fixed reply to questions that are clearly not about FastAPI | `scope.py` | No generation |
| Cache of answers for a day | `wrangler.toml` | A repeated question costs nothing at the origin |
| The uptime check generates nothing | `uptime.ts` | An answer of 16 tokens every 5 minutes would take about 43,000 s a month |
| Weights are not in the image | `BAKE_MODEL=false` in `Dockerfile` | The 1 GB file alone is over the 0.5 GB of Artifact Registry |
| Only the two newest images stay, older ones go after a day | Cleanup policy in `bootstrap.sh` | Storage stays small |
| A secret gets a new version only when its value changed | `release.yml` | Releases do not add versions |

## Watching spend

**Cloud Run and the total.** In the Google Cloud console:

1. Billing, Reports: filter by the project, group by service.
2. Cloud Monitoring: chart `run.googleapis.com/container/billable_instance_time` for both
   services. That is the time that uses the allowance.
3. Compare it with the count of the edge: the key `work:<YYYY-MM>` in the data browser of
   the Upstash console, in milliseconds. If the billed time is far higher, something else
   than questions keeps the instances busy.

**The budget.** There must be exactly one. `bootstrap.sh` goes on when its creation fails,
and a second run can add another.

```bash
BA="$(gcloud billing projects describe "$CLOUDSDK_CORE_PROJECT" --format='value(billingAccountName)')"
gcloud billing budgets list --billing-account "${BA#billingAccounts/}"
unset BA
```

**Stored images.** The size should be near 0.5 GB or below.

```bash
gcloud artifacts repositories describe fastapi-assistant --location us-central1
```

**Secret versions.** The sum of enabled versions should be 6 or less. If not,
[clean up](RUNBOOK.md#clean-up-old-secret-manager-versions).

```bash
for s in origin-shared-secret api-key metrics-token database-url sentry-dsn; do
  printf '%s: ' "$s"; gcloud secrets versions list "$s" --filter='state=ENABLED' --format='value(name)' | wc -l
done
```

**Other vendors.**

- Cloudflare: Workers & Pages, `fastapi-assistant-edge`, Metrics. Compare the requests per
  day with 100,000.
- Upstash: the commands of the month, in its console.
- GitHub Actions: only if the repository becomes private. Minutes are then metered and each
  job is rounded up to a minute, so the Uptime workflow alone takes at least 180 a month.

## When a budget alert fires

1. **At 100%, or at 50% while the use still rises and you do not know why: contain first.**
   [Cap at one instance, or stop all traffic to Cloud
   Run](INCIDENT_RESPONSE.md#containment-switches).
2. Find the cause:
    - which service, in the billing report;
    - when, in the billable instance time;
    - who, in the [Worker logs](RUNBOOK.md#logs): one path or one kind of caller that stands
      out.
3. Remove it: revoke or rotate a leaked key, lower the rate limits of the edge, delete
   images or secret versions. A test that you ran yourself needs nothing.
4. Write down what happened. To raise `BUDGET_USD` or `ORIGIN_SECONDS_PER_MONTH` is a
   decision of the owner.

## Changes that cost money

Each of these leaves the free plans or raises the worst case, so the owner decides.

| Change | Gain | Cost |
| --- | --- | --- |
| `minScale: "1"` | No wait for a start | One instance is billed all the time |
| A higher `CLOUD_RUN_MAX_INSTANCES` | More answers at the same time | The worst case grows with each instance |
| A higher `ORIGIN_SECONDS_PER_MONTH` | More answers in a month | Near 90,000 s nothing is left for starts and scrapes. Above it, each second is billed |
| Weights in the image (`BAKE_MODEL=true`, and a change of `release.yml`) | No download at a start | Storage over the 0.5 GB |
| More CPU or memory | Faster answers | Fewer free hours |
| Workers Paid plan | No limit of 100,000 requests a day | A monthly fee. That calls over the free amount of Workers AI are not billed is known for the Free plan only |
| Paid plan at Upstash, Neon, Sentry or Grafana | Higher quotas | A monthly fee |
| A GPU server (`ENGINE_BACKEND=remote`) | Many more answers | The server |
