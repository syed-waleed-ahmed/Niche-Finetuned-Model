---
description: "Trust boundaries of the FastAPI Niche Assistant and the controls in the code: authentication, limits, secrets, integrity, supply chain and logging."
---

# Security architecture

This page describes the security controls and where they are in the code, for reviewers and
for anyone who changes them. Threats, findings and remaining risks are in the
[security audit](../security/SECURITY_AUDIT.md). To report a vulnerability, follow the
[security policy](../../SECURITY.md).

Where the tables name a file without its folder, a `.py` file is in `src/fastapi_assistant/`
and a `.ts` file in `deploy/cloudflare-worker/src/`.

## Trust boundaries

```mermaid
flowchart LR
    Client["API clients, coding agents<br/>and browsers"]
    Direct["Direct callers of the<br/>Cloud Run URL"]
    subgraph Edge["Edge Worker"]
        Worker["Path, key presence, body size,<br/>rate limit, monthly limit"]
    end
    subgraph Origin["Cloud Run: origin and tools service"]
        Lock["Origin secret"]
        App["Body size, API key, schema,<br/>token budget, admission"]
    end
    Backup["Backup model on Workers AI"]
    Redis[("Redis")]
    Postgres[("Postgres")]
    Weights[("GitHub release,<br/>Hugging Face Hub")]
    CI["GitHub Actions"]
    SM[("Secret Manager")]

    Client --> Worker
    Worker -->|"adds the secret"| Lock
    Direct -->|"no secret: 403"| Lock
    Lock --> App
    Worker -.->|"outage or monthly limit"| Backup
    Worker -.-> Redis
    App -.->|"hash of the key"| Postgres
    Weights -->|"SHA-256 checked"| App
    CI -->|"federated identity, main only"| SM
    SM --> App
```

| Boundary | Controls | Code |
| --- | --- | --- |
| Internet to edge | Only listed paths (others 404), key presence, body size, rate limit | `index.ts`, `routes.ts` |
| Internet to origin | Cloud Run accepts every caller (ingress `all`, invoker `allUsers`), so the origin secret is the barrier | `api.py`, `deploy/cloudrun/` |
| Edge to origin | The Worker adds the secret and removes what the client sent as `X-Origin-Secret`, `X-Forwarded-For`, `X-Request-ID`, `cf-*` or hop-by-hop header | `proxy.ts` |
| Origin to weights | Pinned file, SHA-256 checked before loading | `hub.py` |
| Origin to Postgres | Keys are stored and looked up as hashes. TLS comes from the connection string (`sslmode=require`) | `storage/`, `auth.py` |
| Edge to Redis and to Workers AI | HTTPS with a token for Redis, a binding of the Worker for Workers AI | `upstash.ts`, `backup.ts` |
| GitHub Actions to Google Cloud | Workload Identity Federation for this repository and `refs/heads/main` only, no service account key | `deploy/gcp/bootstrap.sh` |

## Authentication

What a client sends and gets back is in the [API reference](../API.md#authentication).

### Origin secret

With `ORIGIN_SHARED_SECRET` set, every request needs the same value in `X-Origin-Secret`, or
it gets a 403 before its body is read. Exempt are `/health` and `/ready`, for the probes,
and `/metrics`, which has its own token. The comparison takes constant time, as all
comparisons of secrets do (`auth.py`, `secrets_match`).

### API keys

| Aspect | Implementation |
| --- | --- |
| Edge | Checks only that a key is present, and not even that with `REQUIRE_API_KEY=false`. The first 128 bits of its SHA-256 name the caller for the rate limit |
| Static key | `API_KEY`, `fa_` and 32 random bytes in hex |
| Database keys | `fa_` and 32 random bytes in base64url. Postgres has only the SHA-256. The command `fastapi-assistant keys create` prints the key once |
| Revocation | Works within `KEY_CACHE_TTL_S` (60 s), for which an accepted key is cached. A rejected key is cached for at most 10 s |
| Postgres away | A key that was accepted recently works for `KEY_CACHE_STALE_S` (300 s) more. Any other gets a 503 |
| Public demo | With `PUBLIC_DEMO=true` a request without a key is served as `anonymous`. A key that is sent must be valid |
| No key configured | Without `API_KEY` and `DATABASE_URL` every caller is `anonymous`, and the log has a warning |
| Placeholder | `API_KEY` with a value such as `change-me` or `disabled` stops the start |

SHA-256 without salt or stretching is enough here. The keys are 256-bit random values and
not passwords, so a slow hash adds no protection (F-15 in the audit).

### Metrics

The edge answers `/metrics` with 404. The origin asks for `Authorization: Bearer` with
`METRICS_TOKEN`, if one is set.

## Browser-facing controls

| Control | Value | Code |
| --- | --- | --- |
| CORS | `CORS_ALLOW_ORIGINS`, default `*`, without credentials. Keys travel in a header and never in a cookie, so another site cannot use a visitor's key | `api.py` |
| Headers of the origin | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` | `api.py` |
| Headers of the edge | Adds `nosniff`. Removes `server`, `via`, `alt-svc` and `x-cloud-trace-context` | `http.ts` |
| Content Security Policy of the web UI | Scripts, styles and fonts only from its own host, images also from `data:`. No plugins, and no other site can frame it. Requests may go to any HTTPS address, because the settings let a user choose another deployment | `web/public/_headers` |
| Model output | Markdown without raw HTML. Remote images are blocked by the policy | `web/src/components/Markdown.tsx` |

The web UI keeps the API key and the chats in `localStorage`, in separate entries. The key
is in no chat, export or code example. A script injected into the page could read both,
which is why the policy allows no inline script and no foreign one.

## Input and resource limits

Rate limits and status codes are in the [API reference](../API.md#rate-limits), and the
variables behind these values in the [configuration](../CONFIGURATION.md).

| Limit | Value | Where |
| --- | --- | --- |
| Request body | 65,536 bytes, declared or streamed | Edge and origin |
| Requests per minute | Per key, or per IP address without one. Tool calls are counted apart | Edge |
| Time of the origins per month | `ORIGIN_SECONDS_PER_MONTH` | Edge |
| Schema | 100 messages of 8,000 characters, a question of 4,000, a comment of 2,000 | Origin |
| Conversation | The last 6 messages and 6,000 characters | Origin |
| System prompt | The service uses its own and drops that of the client. Control tokens of the chat template are neutralized in the text, so a message cannot open a system turn | Origin |
| Prompt tokens | At least 16 of the 2,048 tokens must remain for the answer | Origin |
| Length of an answer | `MAX_NEW_TOKENS_LIMIT`, 384 on Cloud Run | Origin |
| Queue | One generation, three waiting, 60 s at most | Origin |
| Generation time | 60 s on Cloud Run, checked at each token | Origin |
| Tools at `/mcp` | Code of 20,000 characters, parsed and never run. A query of 500 characters. Two calls at a time. A web page needs an origin that CORS allows | Tools service |
| Spending | `maxScale` of each service. The budget alert only sends an email | Cloud Run |

Error messages to clients are fixed texts. The reason of a failed load is only in the log.

## Secrets

| Secret | Kept in | Used by |
| --- | --- | --- |
| `ORIGIN_SHARED_SECRET` | Worker, GitHub, Secret Manager | Edge, origin and tools service |
| `API_KEY` | GitHub, Secret Manager | Origin and tools service |
| `METRICS_TOKEN` | GitHub, Secret Manager, a private local file | Origin and tools service, metrics scraper |
| `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN` | Worker, GitHub | Edge |
| `DATABASE_URL` | GitHub, Secret Manager | Origin and tools service |
| `SENTRY_DSN` | GitHub, Secret Manager, Worker | Origin, tools service, uptime check of the edge |
| `SMOKE_API_KEY` | GitHub | Checks after a release, warming of the cache, Uptime workflow |
| `CLOUDFLARE_API_TOKEN` | GitHub | Deployment of the Worker |
| `KAGGLE_API_TOKEN` or `KAGGLE_KEY`, `HF_TOKEN` | GitHub, `HF_TOKEN` also in the Kaggle kernel | Training pipeline |

- `scripts/setup_secrets.sh` generates the first three from 32, 32 and 24 random bytes.
  Release stops if one of them is missing.
- No secret is in a tracked file. The service templates name entries of Secret Manager.
- The runtime account can read its five entries, and the deploying account can read them and
  add versions. Neither has a role for the secrets of the whole project
  (`deploy/gcp/secret_access.sh`).

Where each value is set is in
[Accounts](../DEPLOYMENT.md#accounts-and-where-each-value-goes), and how to replace one in
the [runbook](../operations/RUNBOOK.md#rotate-all-generated-secrets).

## Model integrity

- `model-release.json` names the weights by repository, file, tag and SHA-256.
- The service checks the hash of the downloaded file before it loads it (`hub.py`). A copy
  in the GitHub release that does not match is ignored. If the file from the Hub does not
  match, the load fails, `/ready` stays at 503, and Cloud Run sends no traffic to the
  instance.
- Without `GGUF_SHA256` the copy in the GitHub release is ignored and the file from the Hub
  is not checked. Release always sets it.
- The training pipeline never moves an existing tag on the Hub (`export.py`).

## Supply chain

| Control | Effect |
| --- | --- |
| `requirements/serve.txt` with hashes, `pip wheel --require-hashes` | The image build fails on a package with another hash |
| `npm ci` | The Worker and the web UI are built from their lock files |
| GitHub Actions pinned to a commit | A moved tag cannot change a workflow |
| `permissions` in every workflow | The token of a job has only the rights it needs |
| Trivy, in CI and before each release | Fails on HIGH and CRITICAL vulnerabilities of the image that have a fix |
| CodeQL | Python, JavaScript and TypeScript, and the workflows |
| gitleaks | Fails on a secret anywhere in the history |
| pip-audit | Fails on a known vulnerability in the serving packages, except [two accepted ones](../../SECURITY.md#accepted-risks) |
| npm audit | Fails on any advisory in a production package, and on a high one in any other |
| Dependency review | Fails a pull request that adds a package with a high vulnerability |
| Dependabot | Weekly updates of packages, base images and actions |
| The image | No compiler, pip, setuptools or wheel, Debian updates applied, user 10001 |
| Code written by the model | The evaluation runs it in containers, in a CI job whose token can only read |

## Logging and privacy

| Data | Treatment |
| --- | --- |
| API keys | In no log. The edge logs the first 12 hex characters of the hash |
| IP addresses | Not in the request log of the edge. The Redis counter of a caller without a key has the address in its name and expires after 70 s |
| Questions and answers | Not in the logs. Stored in Postgres only with `STORE_TRANSCRIPTS=true` (default `false`) |
| Cached answers | In Redis for `CACHE_TTL_SECONDS` (24 h). The answer of `/generate` contains its question |
| Questions during an outage or over the monthly limit | Sent to Workers AI, if the caller has no key |
| Feedback | Rating and comment in Postgres. Without a database, the log has the rating and the length of the comment |
| Error reports | To Sentry, if configured: the error, its place in the code, path and method. No body, headers, cookies, query string, client address or local variables (`tests/test_sentry.py`) |
| Request ids | An id from the client is used only if it matches `[A-Za-z0-9._:-]{1,128}`, so it cannot forge a log line |

## Known limits

- **The edge does not know whether a key is valid.** Each invented key has its own rate
  limit. The origin rejects it before any work of the model. On a public demo a wrong key
  still gets a cached answer.
- **Without Redis each isolate counts alone**, so the real rate limit is a multiple of the
  configured one
  ([ADR-008](DECISIONS.md#adr-008-fall-back-to-in-isolate-rate-limiting-instead-of-failing-open)).
- **A control is off when its value is missing:** the origin secret, the API key, the
  metrics token and the hash of the weights. Release makes sure that Cloud Run has all four.
- **A merge to `main` is a deployment.** The deploying account can change every Cloud Run
  service of its project.
- **The probes are public** and show the backend and the version of the model.
- **Prompt injection is possible.** It changes only the text of the answer, because the
  model has no tools and no access to data.
