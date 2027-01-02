---
description: "What runs where, how a commit on main becomes a running service, how secrets reach it, and how the two Cloud Run services and the image are set up."
---

# Deployment architecture

This page describes what runs where and how a commit on `main` becomes a running service. It
is for engineers who want to understand or change the deployment. To set up a copy of your
own, follow the [deployment guide](../DEPLOYMENT.md).

## What runs where

| Part | Platform | Defined in | Needed |
| --- | --- | --- | --- |
| Edge Worker with the web UI, `fastapi-assistant-edge` | Cloudflare Workers | `deploy/cloudflare-worker/`, `web/` | Yes, for a public address |
| Model service, `fastapi-assistant`: the origin with the model | Google Cloud Run | `deploy/cloudrun/service.yaml` | Yes |
| Tools service, `fastapi-assistant-tools`: `/mcp` without the model | Google Cloud Run | `deploy/cloudrun/tools.yaml` | Release deploys it with the model service |
| Secrets, image copy, login of the workflow | Secret Manager, Artifact Registry, Workload Identity Federation | `deploy/gcp/bootstrap.sh` | Yes |
| Weights | Hugging Face Hub, with a copy in a GitHub release | `model-release.json` | Yes |
| Rate-limit counters, answer cache, monthly limit | Upstash Redis | GitHub secrets | No |
| Keys per user, usage, feedback | Neon Postgres | GitHub secret | No |
| Backup model | Cloudflare Workers AI | `BACKUP_MODEL` in `wrangler.toml` | No |
| Dashboard and alerts | Grafana Cloud | `deploy/grafana/` | No |
| Error reports and uptime monitor | Sentry | GitHub secret | No |
| Backup origins | A VM, or a Hugging Face Space | `deploy/vm/`, `deploy/hf-space/` | No |

Training runs on Kaggle and is part of the [model pipeline](MODEL_PIPELINE.md).

## Live versus configured

The live deployment uses every part of the table except the backup origins. For these the
repository has only the configuration, so `ORIGINS` names Cloud Run alone. The failover of
the Worker is covered by unit tests (`deploy/cloudflare-worker/test/`) and has never run in
production (finding F-11 of the [initial audit](../audit/INITIAL_AUDIT.md)).

The live demo also differs from the defaults in two repository variables: `PUBLIC_DEMO=true`
lets callers without a key in, and `CLOUD_RUN_MAX_INSTANCES=1` limits the cost.
[Implementation status](../IMPLEMENTATION_STATUS.md) lists the state of every part.

## Delivery pipeline

```mermaid
flowchart TB
    Push["push to main, or started by hand"] --> Build

    subgraph Release["release.yml"]
        Build["build<br/>amd64 and arm64"]
        Publish["publish<br/>one tag for both"]
        Scan["scan<br/>Trivy"]
        Mirror["mirror-weights"]
        DeployRun["deploy-cloudrun"]
        DeployEdge["deploy-edge"]
        Smoke["smoke-edge<br/>k6 through the edge"]
        Backup["smoke-backup"]
        Warm["warm-cache"]
        Build --> Publish --> Scan --> DeployRun --> DeployEdge --> Smoke --> Warm
        Mirror --> DeployRun
        DeployEdge --> Backup
    end

    GHCR[("GHCR<br/>image for both platforms")]
    Copy[("GitHub release<br/>copy of the weights")]
    Publish --> GHCR
    Mirror --> Copy

    subgraph GCP["Google Cloud"]
        AR[("Artifact Registry<br/>amd64 image")]
        SM[("Secret Manager")]
        CR["Cloud Run<br/>model service and tools service"]
    end

    DeployRun -->|"copies the image"| AR
    DeployRun -->|"adds changed secrets"| SM
    DeployRun -->|"rendered service.yaml and tools.yaml"| CR
    AR --> CR
    SM --> CR
    Copy -->|"at start"| CR

    Worker["Edge Worker and web UI"]
    DeployEdge --> Worker
```

## Release workflow stages

`.github/workflows/release.yml` runs on a push to `main` and by hand. A push that changes
only Markdown files or files under `docs/`, `eval/` or `tests/load/` does not start it. Two
runs never overlap, and a newer one waits instead of stopping the older one.

| Job | Runs if | What it does | Stops the release |
| --- | --- | --- | --- |
| `build` | Always | Builds the image for amd64 and arm64, each on a runner of that type, and pushes both to GHCR by digest | On an error |
| `publish` | After `build` | Joins them under the tags `sha-<12 characters>` and `latest` | On an error |
| `scan` | After `publish` | Trivy reports to code scanning, then looks for vulnerabilities that have a fix. `/models/rag_index` is left out, because the documentation in it contains an example token | On a fixable HIGH or CRITICAL one |
| `mirror-weights` | `GCP_PROJECT_ID` is set | Copies the GGUF of `model-release.json` to the GitHub release `weights-<model version>`, unless the file is there already | Never. Without the copy the service downloads from the Hub |
| `deploy-cloudrun` | `GCP_PROJECT_ID` is set | Logs in without a key file, copies the amd64 image to Artifact Registry, syncs the secrets, renders and deploys both services, then asks each for `/health` and `/ready` | If a service does not become ready |
| `deploy-edge` | `CLOUDFLARE_ACCOUNT_ID` is set, and nothing failed before | Builds `web/` and runs `wrangler deploy` with the variables and secrets of the edge | On an error |
| `smoke-edge` | `EDGE_URL` is set and `deploy-edge` succeeded | One k6 user asks through the edge for a minute (`tests/load/k6.js`) | If the limits of the test are exceeded. The new version is live by then |
| `smoke-backup` | `deploy-edge` succeeded | Starts the Worker on the runner without an origin, so that the real backup model has to answer | Never. Its free daily allowance may be used up |
| `warm-cache` | After `smoke-edge` | Asks the example questions of the web UI, because every deployed commit starts with an empty cache. Without Redis it has no effect | Never |

`deploy-edge` checks only the variable, so the secret `CLOUDFLARE_API_TOKEN` must exist too.
`deploy-cloudrun`, `deploy-edge` and `smoke-backup` use the GitHub environment `production`.

### Secrets flow

The encrypted secrets of the GitHub repository are the source. `scripts/setup_secrets.sh`
creates them, and Release copies them on every run:

| GitHub secret | Secret Manager | Worker secret | If it is missing |
| --- | --- | --- | --- |
| `ORIGIN_SHARED_SECRET` | `origin-shared-secret` | Yes | Release fails |
| `API_KEY` | `api-key` | No | Release fails |
| `METRICS_TOKEN` | `metrics-token` | No | Release fails |
| `DATABASE_URL` | `database-url` | No | The value `disabled`, which the service treats as unset |
| `SENTRY_DSN` | `sentry-dsn` | Yes | `disabled` on Cloud Run, left out at the edge |
| `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN` | No | Yes | Left out. Both must be set to count |

Secret Manager gets a new version only if the value changed. A value that is edited there by
hand is overwritten by the next release. Both Cloud Run services read all five secrets as
environment variables when an instance starts.

Access is granted for each secret and not for the project (`deploy/gcp/secret_access.sh`).
The account that deploys may read secrets and add versions, and the account of the services
may read them. A new secret needs its name in that script, and a run of it, before a release
can fill it. Google accepts the login of the workflow only from `refs/heads/main` of this
repository.

## Cloud Run services

Both services run the same image, read the same secrets and use the same service account, so
a key works on both. Both are open to the internet (`ingress: all`, `allUsers` may invoke).
The origin secret keeps direct callers out, with a 403.

| Setting | Model service | Tools service |
| --- | --- | --- |
| `minScale` | 0 | 0 |
| `maxScale` | `CLOUD_RUN_MAX_INSTANCES`, default 2 | 1 |
| CPU and memory | 2 vCPU, 4 GiB | 1 vCPU, 1 GiB |
| `containerConcurrency` | 8 | 16 |
| `timeoutSeconds` | 300 | 60 |
| Startup probe | `/ready` every 5 s, 48 failures allowed | `/ready` every second, 60 failures allowed |
| Liveness probe | `/health` every 30 s | `/health` every 30 s |
| Model | From `model-release.json` | None (`ENGINE_BACKEND=none`) |

Reasons for the less obvious settings:

- **Scale to zero and request-based billing** (`cpu-throttling: true`). CPU is billed only
  while a request is served
  ([ADR-003](DECISIONS.md#adr-003-cloud-run-with-request-based-billing-and-a-maxscale-cap-as-the-primary-origin)).
  `maxScale` bounds the cost. The budget alert only notifies.
- **4 GiB for the model service.** With 2 GiB an instance ran at 99% of its memory.
- **Concurrency 8.** One generation runs and three requests wait. The other places let the
  service itself answer further requests with a 429, and `/health` and `/metrics`.
- **Two services.** While an answer is written, the CPU of the model service is busy and
  Cloud Run holds further requests back. Tool calls would wait with them.
- **Port type `h2c`.** Only over HTTP/2 does Cloud Run tell the container that a client has
  left
  ([ADR-009](DECISIONS.md#adr-009-serve-the-origin-over-http2-so-that-client-disconnects-reach-the-app)).
- **240 s for the start of the model service.** In this time it downloads the weights,
  checks their SHA-256 and loads them. The tools service is ready when its documentation
  index is loaded.

Admission and generation limits are in [Request
lifecycle](REQUEST_LIFECYCLE.md#timeouts-and-budgets). Grafana scrapes only the model
service. A scrape every minute would start the tools service again and again.

## Container image

The `Dockerfile` has two stages:

- **`builder`** builds wheels from `requirements/serve.txt` with `--require-hashes` and
  compiles llama.cpp with `GGML_NATIVE=OFF`. The result does not depend on the CPU of the
  build machine: amd64 needs AVX2, arm64 the dot product instructions of ARMv8.2
  ([ADR-002](DECISIONS.md#adr-002-serve-a-q4_k_m-gguf-with-llamacpp-on-cpu)).
- **`runtime`** has Debian with its security updates, the installed wheels and the
  documentation index (`/models/rag_index`), no pip, and the user id 10001.
  `SECURITY_UPDATES_DATE` is the date of the build, so the layer with the updates comes from
  the build cache for one day at most.

The weights are not in the image
([ADR-007](DECISIONS.md#adr-007-weights-are-not-baked-into-the-image)). Its defaults name
the official GGUF of the base model with revision and SHA-256, so the image starts without
further settings, as it does in CI. Release replaces them with the values of
`model-release.json`.

## Edge

`deploy/cloudflare-worker/wrangler.toml` has the Worker, its variables and the folder of the
web UI. Release passes the four variables that differ between deployments:

| Variable | Value from Release |
| --- | --- |
| `ORIGINS` | `EDGE_ORIGINS`. Empty in the file on purpose: without an origin every API call gets a 502 |
| `TOOLS_ORIGINS` | The URL of the tools service that the same run deployed. If it is empty, `/mcp` goes to `ORIGINS` |
| `MODEL_VERSION` | Model version and commit. It is the namespace of the answer cache, so each deployed commit starts with an empty one |
| `REQUIRE_API_KEY` | `false` if `PUBLIC_DEMO` is `true`, otherwise `true` |

A `wrangler deploy` by hand must pass them too, and the next release replaces it
([runbook](../operations/RUNBOOK.md#deploy-the-worker-by-hand-emergency-fallback)). Every
five minutes a cron trigger of the Worker checks the origins, the tools service and Redis
([uptime check](../operations/RUNBOOK.md#the-uptime-check)).

## Backup origins

| Origin | Files | How it runs |
| --- | --- | --- |
| VM | `deploy/vm/` | Docker Compose with the service, a Cloudflare Tunnel without open ports, and Grafana Alloy for metrics and logs. Made for an Ampere (arm64) VM of Oracle Cloud |
| Hugging Face Docker Space | `deploy/hf-space/` | The published image as user id 1000 |

An origin takes part once its URL is in `EDGE_ORIGINS` and Release has run ([how to add
one](../DEPLOYMENT.md#backup-origin)).

## Other workflows

| Workflow | Starts | Purpose |
| --- | --- | --- |
| `ci.yml` | Push and pull request | Lint, types, tests, data validation and score tables. Tests with Postgres, tests of Worker and web UI, secret scan, and the image on both platforms: start, answers, refusals, Trivy |
| `security.yml` | Push, pull request, weekly | pip-audit, npm audit, and the dependency review of a pull request |
| `codeql.yml` | Push, pull request, weekly | CodeQL for Python, JavaScript and TypeScript, and workflows |
| `eval.yml` | Pull requests that can change answers, by hand, and from `train.yml` | [Gate 2](MODEL_PIPELINE.md#gate-2-production-backend-eval) |
| `rows.yml` | By hand | Writes and chooses [training rows](MODEL_PIPELINE.md#training-rows). A pull request that changes its scripts runs them with a stand-in for the model |
| `train.yml` | By hand | [Training](MODEL_PIPELINE.md#training-on-kaggle) up to the release pull request |
| `benchmark.yml` | By hand, and pull requests that add a model | The [public benchmark](../BENCHMARK.md) |
| `docs.yml` | Pull request and push that change the documentation, by hand | Builds the documentation site, and publishes it from `main` |
| `uptime.yml` | Every 4 hours, if `EDGE_URL` is set | `/health` through the edge, then `/v1/models` and a short answer with `SMOKE_API_KEY` |

## Rollout and rollback of code

A merge to `main` produces an image `sha-<12 characters>`, a new revision of both Cloud Run
services, and a new version of the Worker. Cloud Run sends traffic to a revision only after
its startup probe has succeeded.

To go back, revert the commit: Release builds and deploys the state before it
([steps](../operations/ROLLBACK.md#redeploy-an-older-commit-through-release)). Artifact
Registry keeps the two latest images, so an older revision of Cloud Run may have no image
any more. The way back to an older model is in the [model
pipeline](MODEL_PIPELINE.md#rollback).
