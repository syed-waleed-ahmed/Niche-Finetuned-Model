# Deployment architecture

What runs where, how a commit on `main` becomes a running revision, and which parts
are configured but not deployed. Step-by-step setup lives in
[docs/DEPLOYMENT.md](../DEPLOYMENT.md); this document describes the result.

## Live versus configured

This document set describes the code on `main`; Release deploys both Cloud Run and the
Worker from there. The evidence in the table refers to the
[initial audit](../audit/INITIAL_AUDIT.md), the
[final verification](../audit/FINAL_VERIFICATION.md) and the
[implementation status](../IMPLEMENTATION_STATUS.md).

| Component | Status | Evidence |
| --- | --- | --- |
| Edge Worker `fastapi-assistant-edge` with the web UI, at https://fastapi-assistant-edge.fastapi-assistant-edge.workers.dev | Live. Deployed by Release (`deploy-edge`) from `main`. | `.github/workflows/release.yml`; implementation status |
| Cloud Run service `fastapi-assistant` | Live, deployed by Release from `main` | Audit header; `.github/workflows/release.yml` |
| Cloud Run service `fastapi-assistant-tools`, the tools at `/mcp` without the model | Deployed by Release from `main`, from the same image | `deploy/cloudrun/tools.yaml`; `.github/workflows/release.yml` |
| Model | The fine-tuned release `v2026.11.14-72d6b37`: a LoRA fine-tune of Qwen2.5-Coder-1.5B-Instruct as a Q4_K_M GGUF (about 1 GB) | `model-release.json` (`"finetuned": true`) |
| Authentication | Public demo (`PUBLIC_DEMO=true`): no key needed, limited per IP address. The static owner key (Secret Manager) and the per-user keys (Neon) are accepted too; origin locked to the edge | Implementation status |
| Secret Manager, Artifact Registry, Workload Identity Federation, budget alert | Live | [Audit](../audit/INITIAL_AUDIT.md#strengths-confirmed); `deploy/gcp/bootstrap.sh` |
| Upstash Redis (shared rate limit and cache) | Live (database `fastapi-assistant-edge`, free tier). If it fails, rate limiting falls back to per-isolate counters and the cache is skipped. | Implementation status |
| Neon Postgres (per-user keys, usage, feedback) | Live (database `fastapi_assistant`, free plan) | Implementation status |
| Grafana Cloud | Live: a Metrics Endpoint job scrapes Cloud Run `/metrics`, and the dashboard and the alert rules in `deploy/grafana/` are loaded, with alerts emailed to the owner | Implementation status; [RUNBOOK.md](../operations/RUNBOOK.md#what-is-running) |
| Sentry | Live: both services report their errors, and the edge its uptime check | `SENTRY_DSN` secret; `_init_sentry` in `api.py`; `deploy/cloudflare-worker/src/uptime.ts` |
| `uptime.yml` | Live: `EDGE_URL` is set | Implementation status |
| Release jobs `deploy-edge`, `smoke-edge` | Live: `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` are set. | Final verification, check 20; `release.yml` |
| Backup model on Workers AI | Deployed with the Worker | `BACKUP_MODEL` in `deploy/cloudflare-worker/wrangler.toml`; [ADR-011](DECISIONS.md#adr-011-let-another-model-answer-while-the-origin-is-away) |
| Backup origins: Hugging Face Space, Oracle VM | Configuration only, not deployed. `ORIGINS` lists Cloud Run only. | F-11; `deploy/hf-space/`, `deploy/vm/` |
| Train on Kaggle | Configured: the Kaggle API token and username, `HF_NAMESPACE`, and `HF_TOKEN` attached to the kernel on Kaggle. It trained the deployed model (Train run 43622001406). | `.github/workflows/train.yml`; [MODEL_PIPELINE.md](MODEL_PIPELINE.md#current-state) |

## Delivery pipeline

All the jobs below run on every Release. A deploy job is skipped only when its
platform variable is not set ([Release workflow stages](#release-workflow-stages)).

```mermaid
flowchart TB
    Push["push to main, or manual dispatch"] --> Build

    subgraph Release["release.yml"]
        Build["build<br/>amd64 and arm64 on native runners<br/>push by digest"]
        Publish["publish<br/>multi-arch manifest<br/>tags sha-12 and latest"]
        Scan["scan<br/>Trivy SARIF upload<br/>gate: fixable HIGH and CRITICAL"]
        Mirror["mirror-weights<br/>GGUF copy in a GitHub release<br/>runs if GCP_PROJECT_ID is set"]
        DeployRun["deploy-cloudrun<br/>runs if GCP_PROJECT_ID is set"]
        DeployEdge["deploy-edge<br/>runs if CLOUDFLARE_ACCOUNT_ID is set"]
        Smoke["smoke-edge<br/>k6 smoke, runs if EDGE_URL is set"]
        Warm["warm-cache<br/>example questions, runs if EDGE_URL is set"]
        Build --> Publish --> Scan --> DeployRun --> DeployEdge --> Smoke --> Warm
        Mirror --> DeployRun
    end

    GHCR[("GHCR<br/>multi-arch image")]
    Publish --> GHCR

    subgraph GCP["Google Cloud project"]
        AR[("Artifact Registry<br/>amd64 image")]
        SM[("Secret Manager")]
        CR["Cloud Run<br/>fastapi-assistant<br/>fastapi-assistant-tools"]
    end

    DeployRun -->|"Workload Identity Federation"| GCP
    DeployRun -->|"copy amd64 digest"| AR
    DeployRun -->|"add version only if changed"| SM
    DeployRun -->|"service.yaml and tools.yaml, rendered from model-release.json"| CR
    AR --> CR
    SM --> CR

    Worker["Cloudflare Worker<br/>plus web/dist assets"]
    DeployEdge -->|"wrangler deploy"| Worker
    Smoke -->|"k6 through the edge"| Worker
```

## Release workflow stages

`.github/workflows/release.yml` runs on every push to `main` (skipped when every
changed file is Markdown or under `docs/`, `eval/` or `tests/load/`)
and on manual dispatch. Runs never overlap (`concurrency: release`, not cancelled).

| Job | Runs when | What it does | Gate |
| --- | --- | --- | --- |
| `build` | Always | Builds `linux/amd64` on `ubuntu-24.04` and `linux/arm64` on `ubuntu-24.04-arm` from the same `Dockerfile`; pushes each by digest to GHCR. | Build must succeed |
| `publish` | After `build` | Creates one multi-arch manifest tagged `sha-<12 chars>` and `latest`. | |
| `scan` | After `publish` | Trivy scans the published image twice: once to upload SARIF to code scanning, once with `exit-code: 1` on fixable `CRITICAL,HIGH` (`ignore-unfixed: true`). `/models/rag_index` is skipped because the baked documentation contains an example JWT (F-21). | Fails the release on a fixable HIGH or CRITICAL CVE |
| `mirror-weights` | `vars.GCP_PROJECT_ID` set | Copies the GGUF pinned in `model-release.json` to the GitHub release `weights-<model version>`, with its NOTICE and licence, unless that release already holds a file with the same SHA-256. | A failure is a warning: the service then downloads from the Hub |
| `deploy-cloudrun` | `vars.GCP_PROJECT_ID` set; after `scan` and `mirror-weights` | Authenticates with Workload Identity Federation (no key file). Copies the amd64 image into Artifact Registry. Syncs five secrets into Secret Manager. Renders `deploy/cloudrun/service.yaml` and `tools.yaml` with `envsubst` from repository variables and `fastapi-assistant export env model-release.json`. Deploys both services, grants `allUsers` the invoker role on them, then polls `/health` and `/ready` of each. | Smoke: `/ready` of both must answer 200 |
| `deploy-edge` | `vars.CLOUDFLARE_ACCOUNT_ID` set; not after a failure | Builds `web/` and runs `wrangler deploy` with `MODEL_VERSION` (the cache namespace: the model version from `model-release.json` plus the commit), `ORIGINS` from `vars.EDGE_ORIGINS`, and `TOOLS_ORIGINS`, the URL of the tools service that was just deployed. Uploads the Worker secret `ORIGIN_SHARED_SECRET`, plus `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN` only when both GitHub secrets are set. Authenticates with `secrets.CLOUDFLARE_API_TOKEN`; the job condition checks only the account ID variable, so the token must exist too or `wrangler` fails. | |
| `smoke-edge` | `vars.EDGE_URL` set and `deploy-edge` succeeded | `k6 run -e SCENARIO=smoke tests/load/k6.js` through the edge. | k6 thresholds |
| `smoke-backup` | `deploy-edge` succeeded | Runs the Worker on the runner without an origin (`deploy/cloudflare-worker/test/real-backup.sh`), so that the real backup model on Workers AI has to answer a question. | No: its free daily allowance may be used up |
| `warm-cache` | After `smoke-edge`, under the same conditions | Asks the web UI's example questions through the edge (`web/scripts/warm-cache.ts`), because every deployed commit starts with an empty answer cache. Takes up to a few minutes of the one instance; without Upstash it changes nothing. | None: a failure does not fail the run |

Both deploy jobs use the `production` GitHub environment.

### Secrets flow

GitHub encrypted secrets are the source of truth; they are created by
`scripts/setup_secrets.sh` and never printed (except the operator's own API key,
once). `deploy-cloudrun` copies them into Secret Manager, adding a version only when
the value changed. Cloud Run reads them as environment variables.

| Secret Manager name | Environment variable | Required |
| --- | --- | --- |
| `origin-shared-secret` | `ORIGIN_SHARED_SECRET` | Yes. The sync fails if the GitHub secret is missing. |
| `api-key` | `API_KEY` | Yes |
| `metrics-token` | `METRICS_TOKEN` | Yes |
| `database-url` | `DATABASE_URL` | No. `disabled` placeholder, treated as unset by `config.py`. |
| `sentry-dsn` | `SENTRY_DSN` | No. A `disabled` placeholder when it is not set. |

`deploy/gcp/bootstrap.sh` grants the deployer service account `roles/run.admin` and
`roles/artifactregistry.writer` on the project. Access to secrets is granted on each of
the five secrets and not on the project (`deploy/gcp/secret_access.sh`): the deployer
may read them and add versions (`roles/secretmanager.secretAccessor`,
`roles/secretmanager.secretVersionAdder`), and the runtime service account may read
them (`roles/secretmanager.secretAccessor`). A new secret therefore needs its name in
that script, and the script to be run, before a release can fill it. The Workload
Identity provider accepts tokens only from this repository's `refs/heads/main`.

## Cloud Run service

Values from `deploy/cloudrun/service.yaml` after rendering.

| Setting | Value | Why |
| --- | --- | --- |
| `minScale` | 0 | Scale to zero when idle |
| `maxScale` | `CLOUD_RUN_MAX_INSTANCES`, default 2 | The only hard spending limit; the budget alert only notifies |
| `cpu-throttling` | `true` | Request-based billing: CPU billed only while serving requests |
| `startup-cpu-boost` | `true` | Faster cold start (model load) |
| Execution environment | `gen2` | |
| CPU, memory | 2 vCPU, 4 GiB | With the 1 GB Qwen GGUF, an instance with 2 GiB ran at 99% of its memory; `LLAMACPP_N_THREADS=2` |
| `containerConcurrency` | 8 | One running generation plus `MAX_QUEUE=3` waiting, and four more places so that the app itself answers further requests (429 with `Retry-After`), `/health` and `/metrics`. While an answer is written, Cloud Run sends the instance no further request, because its CPU is busy (ADR-003) |
| Container port | `h2c` (8080) | Cloud Run talks cleartext HTTP/2 to the container, which is how it reports a client's disconnect. The image serves it with Hypercorn (`HTTP_SERVER=hypercorn`); see [DECISIONS.md](DECISIONS.md), ADR-009 |
| `timeoutSeconds` | 300 | Whole request, including a stream |
| `MAX_CONCURRENCY`, `MAX_QUEUE`, `QUEUE_TIMEOUT_S` | 1, 3, 60 | Admission control (`admission.py`) |
| `GENERATION_TIMEOUT_S`, `MAX_NEW_TOKENS_LIMIT` | 60, 384 | The most time and tokens for one answer |
| `RAG_ENABLED` | `false` | Retrieval opt-in per request |
| Startup probe | `GET /ready` every 5 s, timeout 3 s, 48 failures allowed | Up to 240 s for download, SHA-256 check and load |
| Liveness probe | `GET /health` every 30 s, timeout 5 s | |
| Ingress | `all`, with `allUsers` as invoker | The origin secret, not IAM, blocks direct use (403) |
| Template label | `model-version` | Each revision is labelled with the release it serves |

Model environment (`MODEL_VERSION`, `GGUF_REPO_ID`, `GGUF_FILENAME`, `GGUF_REVISION`,
`GGUF_SHA256`, `FINETUNED_WEIGHTS`, `LLAMACPP_CHAT_FORMAT`) comes from
`model-release.json` through `export.manifest_env`. `GGUF_MIRROR_URL` is built in
`release.yml` from the model version; it names the copy that `mirror-weights` keeps.

### The service for the tools

`deploy/cloudrun/tools.yaml` runs the same image as `fastapi-assistant-tools`, with
`ENGINE_BACKEND=none`: it serves the probes, `/metrics` and `/mcp`, and loads the documentation
index but no model. It differs from the table above in these settings:

| Setting | Value | Why |
| --- | --- | --- |
| `maxScale` | 1 | One instance takes the calls of the demo, and bounds the cost |
| CPU, memory | 1 vCPU, 1 GiB | The index and its embedding model are small: with these limits the container in CI is ready 1.3 s after its start and uses about 260 MiB |
| `containerConcurrency` | 16 | Two calls run at a time, and others wait at most 5 s in the app, which then answers that it is busy |
| `timeoutSeconds` | 60 | No call takes long |
| Startup probe | `GET /ready` every second, 60 failures allowed | Without a model, `/ready` asks for the documentation index |

It reads the same five secrets with the same service account, so a key works on both. Grafana
does not scrape it: a scrape every minute would start it again and again for a few calls.

## Container image

`Dockerfile`, two stages:

| Stage | Content |
| --- | --- |
| `builder` (`python:3.11-slim`) | `build-essential` and `cmake`; `pip wheel --require-hashes -r requirements/serve.txt`; llama.cpp compiled with `GGML_NATIVE=OFF`, so that the image does not depend on the CPU of the machine that built it: `amd64` needs AVX2, `arm64` the dot product instructions of ARMv8.2 (ADR-002). |
| `runtime` (`python:3.11-slim`) | Debian security updates applied (CI and Release pass the date as `SECURITY_UPDATES_DATE`, so the build cache reuses that layer for one day at most); `libgomp1`; wheels installed offline from the first stage, without a copy in the image; documentation index baked at `/models/rag_index` (`BAKE_RAG_INDEX=true`); GGUF not baked (`BAKE_MODEL=false`); pip, setuptools and wheel uninstalled; runs as uid 10001; `HEALTHCHECK` on `/health`. |

Defaults baked into the image name the official Qwen Q4_K_M GGUF
(`Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF`, the base model without a fine-tune), with its
revision and SHA-256, so the image boots without extra configuration (CI relies on this
in its container smoke test). Release overrides them with the values from
`model-release.json`, which names the fine-tuned GGUF. Why weights are downloaded rather
than baked: [DECISIONS.md](DECISIONS.md), ADR-007.

## Edge deployment

`deploy/cloudflare-worker/wrangler.toml` defines the Worker, its `[vars]` defaults
(`RATE_LIMIT_PER_MINUTE` 20, `RATE_LIMIT_PER_MINUTE_ANON` 10,
`RATE_LIMIT_PER_MINUTE_MCP` 60, `CACHE_TTL_SECONDS` 86,400, `ORIGIN_TIMEOUT_MS` 150,000,
`REQUIRE_API_KEY` true,
`KEY_VERIFIED_TTL_SECONDS` 300, `MAX_REQUEST_BYTES` 65,536) and the static assets
directory `../../web/dist`. `ORIGINS` is empty in the file on purpose; an unset value
fails closed with 502. `TOOLS_ORIGINS` is empty too; without it `/mcp` goes to `ORIGINS`. Secrets (`ORIGIN_SHARED_SECRET`, Upstash URL and token) are set
with `wrangler secret put`, never in the file.

Release deploys the Worker on every run, passing `ORIGINS`, `TOOLS_ORIGINS`, `MODEL_VERSION` and
`REQUIRE_API_KEY` (`false` while `PUBLIC_DEMO` is on), so the live Worker and its cache
namespace track `main`: each deployed commit starts an empty cache. A manual
`wrangler deploy` is an emergency fallback only; it must pass the same vars
([docs/operations/RUNBOOK.md](../operations/RUNBOOK.md#deploy-the-worker-by-hand-emergency-fallback)),
and the next Release replaces it.

## Backup origins (not deployed)

| Origin | Files | Shape |
| --- | --- | --- |
| Hugging Face Docker Space | `deploy/hf-space/Dockerfile`, `README.md` | Runs the published GHCR image unchanged as uid 1000. Hugging Face offers Docker Spaces on paid plans only. |
| Oracle Cloud Always Free VM | `deploy/vm/cloud-init.yaml`, `docker-compose.yml`, `config.alloy`, `.env.example` | `app`, `cloudflared` (outbound-only tunnel, no inbound ports) and Grafana Alloy (metrics and logs). `MAX_QUEUE=4`. |

To activate one, append its URL to `EDGE_ORIGINS` and re-run Release, which redeploys
the Worker. The Worker's failover and circuit breaker are unit-tested
(`deploy/cloudflare-worker/test/`) but have not run in production (F-11).

## Other workflows

| Workflow | Trigger | Purpose |
| --- | --- | --- |
| `ci.yml` | Push and PR to `main` | Python 3.11 and 3.12 tests, ruff, mypy (3.11), `data validate`, score tables against `eval/baseline.json`; Postgres + pgvector integration; Worker and web typecheck and tests; web build; gitleaks over full history; container build, boot, real answer, 401, 400 for a token-dense prompt, 413 for a 70 KB body, no question about FastAPI declined (`rag scope`), Trivy. |
| `security.yml` | Push, PR, weekly | pip-audit on `requirements/serve.txt`, npm audit (Worker, web), dependency review on PRs |
| `codeql.yml` | Push, PR, weekly | CodeQL for Python, JavaScript/TypeScript and Actions |
| `eval.yml` | PRs touching the model, eval data, prompts, engines, `service.py`, retrieval (`retrieval.py`, `keyword_search.py`, `docs_corpus.py`), `config.py`, evaluation, `eval/sandbox`, `requirements/serve.txt` or the workflow itself; manual; called by `train.yml` | Model eval gate, see [MODEL_PIPELINE.md](MODEL_PIPELINE.md) |
| `train.yml` | Manual | Kaggle training to a release PR; the `push_only` input creates or updates the kernel without running it |
| `docs.yml` | PRs and pushes to `main` that touch the documentation, manual | Builds the documentation site; publishes it to GitHub Pages from `main` |
| `uptime.yml` | Every 4 hours, if `EDGE_URL` is set | `GET /health` through the edge, then the authenticated `GET /v1/models` and a short `POST /generate` when `SMOKE_API_KEY` is set |

## Rollout and rollback of service code

A merge to `main` produces a new image tagged `sha-<12>` and a new Cloud Run
revision. Release deploys a revision only after the Trivy gate passes, and the job
fails if `/ready` does not answer. To roll back service code, revert the commit;
Release rebuilds and redeploys. Artifact Registry keeps the two most recent images
(cleanup policy in `deploy/gcp/bootstrap.sh`). Model rollouts and rollbacks are
covered in [MODEL_PIPELINE.md](MODEL_PIPELINE.md).
