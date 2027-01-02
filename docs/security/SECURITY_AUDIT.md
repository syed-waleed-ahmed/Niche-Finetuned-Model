---
description: "Security audit of the FastAPI Niche Assistant: assets, trust boundaries, STRIDE threat model, status of every finding and open recommendations."
---

# Security audit

This page is for reviewers who want to know what can go wrong in this system, which control
answers each threat, and what risk is left. How the controls are built is described in the
[security architecture](../architecture/SECURITY_ARCHITECTURE.md), how to report a
vulnerability in the [security policy](../../SECURITY.md).

| | |
| --- | --- |
| Audit | 2026-11-13, on commits `f262379` and `e438345`, merged in #13 (`b146406`) |
| Statuses and controls | Checked against the code of version 2.6.1 on 2027-01-02 |
| Live service | A public demo (`PUBLIC_DEMO=true`): requests without a key are served, 10 a minute per IP address, by at most one Cloud Run instance with the model |

## Scope and method

| Area | Paths |
| --- | --- |
| Edge Worker | `deploy/cloudflare-worker/` |
| Web UI | `web/`, with its headers in `web/public/_headers` |
| Origin and tools service | `src/fastapi_assistant/`, `deploy/cloudrun/` |
| Container image | `Dockerfile`, `requirements/serve.txt` |
| Google Cloud setup | `deploy/gcp/bootstrap.sh`, `deploy/gcp/secret_access.sh` |
| Secrets tooling | `scripts/setup_secrets.sh` |
| Delivery | `.github/workflows/`, `.github/dependabot.yml`, `model-release.json` |

**Method.** Manual review of these paths, and the evidence of the [initial
audit](../audit/INITIAL_AUDIT.md): tests, `pip-audit`, `npm audit`, gitleaks over the full
history, CodeQL, Trivy and scripted live checks. The branch ruleset and the environments
were read from the public GitHub API on 2027-01-02.

**Not done.** No penetration test and no load test. Google Cloud organisation policies, the
settings of the Cloudflare account and the accounts of the other vendors were not reviewed.

**Residual risk** is rated Low, Medium or High from likelihood and impact for this
deployment: a demo on free tiers that needs no account and asks for no personal data.

## Assets

| Asset | Why it matters |
| --- | --- |
| `API_KEY` (static, shared) and database keys | Use of the model at a higher rate limit than without a key. A leak of the static key affects everyone who uses it. |
| `ORIGIN_SHARED_SECRET` | Lets a caller bypass the edge and every limit in it |
| `METRICS_TOKEN` | Read access to the operational metrics |
| `DATABASE_URL` | Full control of keys, usage and feedback: whoever holds it can issue keys |
| Upstash REST token | Write access to the rate counters, the monthly counter and the cached answers that callers get |
| Right to deploy: `main`, the Release workflow, the deployer account | Changes the code, the model and the secrets in production |
| Integrity of the model | The weights decide every answer, and llama.cpp parses the file |
| Availability and the billing account | All callers share the computing time, and it costs money beyond the free tiers |
| Questions, answers and comments | Questions and answers are not stored by default (`STORE_TRANSCRIPTS=false`). A cacheable answer stays in the edge cache for up to 24 hours. Comments of ratings are stored in Postgres. |

## Trust boundaries

```mermaid
flowchart LR
    subgraph Z0["Untrusted: Internet"]
        Browser["Browser with the web UI<br/>API key and chats in localStorage"]
        Client["API clients and coding agents"]
        Direct["Direct callers of Cloud Run"]
    end

    subgraph Z1["Cloudflare"]
        Assets["Static web UI<br/>with CSP"]
        Worker["Edge Worker<br/>routes, 64 KiB cap, rate limits,<br/>cache, failover, monthly limit"]
        AI["Workers AI<br/>backup model"]
    end

    subgraph Z2["Google Cloud project"]
        Origin["Origin<br/>secret of the edge, API key,<br/>64 KiB cap, admission, llama.cpp"]
        Tools["Tools service<br/>same image, no model"]
        SM[("Secret Manager")]
        AR[("Artifact Registry")]
    end

    subgraph Z3["Model files"]
        GHR[("GitHub release")]
        HF[("Hugging Face Hub")]
    end

    subgraph Z4["GitHub"]
        GHA["Actions: Release on main"]
        GHSec[("Secrets and variables")]
    end

    subgraph Z5["Managed services"]
        Redis[("Upstash Redis")]
        PG[("Neon Postgres")]
        Sentry["Sentry"]
        Grafana["Grafana Cloud"]
    end

    Operator["Workstation of the owner"]

    Browser -->|TB1| Assets
    Browser -->|TB1| Worker
    Client -->|TB1| Worker
    Direct -.->|"TB2, no secret: 403"| Origin
    Worker -->|"TB2, X-Origin-Secret"| Origin
    Worker -->|"TB2, X-Origin-Secret"| Tools
    Grafana -->|"TB2, metrics token"| Origin
    Origin -->|"TB3, SHA-256 checked"| GHR
    Origin -.->|"TB3, fallback"| HF
    GHSec --> GHA
    GHA -->|"TB4, OIDC"| SM
    GHA -->|"TB4, image"| AR
    SM --> Origin
    SM --> Tools
    AR --> Origin
    AR --> Tools
    Operator -->|TB5| GHSec
    Operator -->|TB5| Worker
    Worker -->|TB7| Redis
    Worker -->|TB7| AI
    Worker -->|TB7| Sentry
    Origin -->|TB7| PG
    Origin -->|TB7| Sentry
    Tools -->|TB7| PG
    Tools -->|TB7| Sentry
```

| Boundary | What crosses it | Main controls |
| --- | --- | --- |
| TB1: Internet to edge | Web UI files, API calls with or without a key, scanners | 404 for unknown paths and `/metrics`; 401 without a key on protected paths, except in the public demo; 413 above 64 KiB; [rate limits](../API.md#rate-limits) per key and per IP address; the client's `x-origin-secret`, `x-forwarded-for` and `cf-*` headers are dropped and its request id is checked. The web UI files carry a CSP. |
| TB2: Edge to Cloud Run | Forwarded requests and metric scrapes, over public URLs | `X-Origin-Secret`, compared in constant time, on every path except `/health`, `/ready` and `/metrics`. `/metrics` needs its own bearer token. The origin checks the API key and the body size itself. |
| TB3: Origin to the model files | The GGUF, downloaded when an instance starts | Pinned release tag, and a SHA-256 that is checked before the file is loaded (`hub.py`) |
| TB4: GitHub to Google Cloud | Images, revisions, secret values | Workload Identity Federation that accepts only this repository on `refs/heads/main`; no long-lived keys; actions pinned to commit SHAs; a Trivy gate before the deployment |
| TB5: Owner to the secret stores | Generated secrets | `setup_secrets.sh` pipes the values to `gh` and `wrangler` and prints only the API key, once |
| TB6: Model output to the browser (not drawn) | Answers, rendered as Markdown | No raw HTML, no remote images ([details](#prompt-injection-and-model-output)) |
| TB7: Edge and origin to managed services | Rate counters, cached answers, key hashes, usage, comments, error reports, questions for the backup model | A credential for each service, kept in the Worker's secrets or in Secret Manager. Keys are looked up by their SHA-256. Error reports carry nothing of the request. |

## Threat model

The tables follow STRIDE. IDs such as F-02 and O-4 refer to the [status of the
findings](#status-of-the-findings).

### Spoofing

| ID | Threat | Controls | Residual risk |
| --- | --- | --- | --- |
| S1 | Use of the API with a stolen or invented key | A key that is sent must be valid, also in the public demo: `hmac.compare_digest` against the static key, or a lookup of the SHA-256 in Postgres (`auth.py`). Keys are 256-bit random values. | **Medium.** All users of the static key share it, so a leak means a new key for everyone. Database keys can be revoked one by one. In the public demo the edge serves a cached answer without checking the key. |
| S2 | Calling Cloud Run directly | 403 without the secret of the edge. The Worker never forwards a client's `x-origin-secret`. | **Low.** The secret is static and shared by all origins, without a rotation schedule. |
| S3 | Forged client identity or request id | The Worker sets `x-forwarded-for` itself and accepts only short request ids with safe characters. No security decision at the origin depends on them. | **Low** |
| S4 | A fork, pull request or other branch gets the right to deploy | The identity provider checks the repository and `refs/heads/main` (`bootstrap.sh`). Deploy jobs exist only in Release. | **Medium.** Whoever gets a commit onto `main` deploys (E3). The ruleset of `main` requires a pull request and eight checks, but no approval. The `production` environment has no protection rules. |

### Tampering

| ID | Threat | Controls | Residual risk |
| --- | --- | --- | --- |
| T1 | Substituted or corrupted weights | The SHA-256 is in `model-release.json`. A mismatch in the GitHub copy makes the origin take the file from the Hub, a mismatch there fails the load, and the revision never becomes ready (F-06). | **Low.** The hash proves identity, not origin. Whoever controls the training run or the Hugging Face token could publish a bad file with a matching hash in the release pull request. Its review and the eval gate are the controls, and the gate is not a required check. |
| T2 | Malicious or vulnerable Python dependency | The image installs from `requirements/serve.txt` with `--require-hashes`. `pip-audit` runs on pull requests and weekly, Dependabot and Trivy watch too. | **Low.** The base image is pinned by tag, not by digest. The deploy job installs the package with unpinned dependencies to render its configuration. |
| T3 | Compromised GitHub Action | Every action is pinned to a full commit SHA (O-10), and Dependabot updates the pins. | **Low** |
| T4 | Image changed between build and deployment | Release copies the amd64 image by digest into Artifact Registry, and Cloud Run runs that copy. | **Low.** The scan gates the deployment, not the publication: the image is in the public registry before it is scanned. |
| T5 | Poisoned answer cache | The cache key holds the model version, the commit, the path and the whole body. Only complete 200 answers are stored, up to 64 KiB, or 256 KiB for a stream that the origin marked complete. Model text cannot forge that mark (`stream.ts`). With keys required, a hit goes only to a key that the origin accepted within 300 s. | **Low.** Callers who send the same request share an answer, by design. |
| T6 | Oversized or malformed bodies | 64 KiB cap at the edge and at the origin, before parsing (F-02). After a refusal the origin reads at most 10 MiB or 10 s more and keeps nothing. Every field has limits. | **Low** |

### Repudiation

| ID | Threat | Controls | Residual risk |
| --- | --- | --- | --- |
| R1 | Abuse that cannot be attributed | Edge and origin log the same request id. Usage records carry the id of a database key. The Worker logs the first 12 characters of the key's SHA-256 (O-5). | **Medium.** The static key is shared, and the IP address of a caller without a key is not logged, to keep personal data out of the logs. |

### Information disclosure

| ID | Threat | Controls | Residual risk |
| --- | --- | --- | --- |
| I1 | Secrets in the source, the history or CI logs | gitleaks over the full history. Release pipes values into Secret Manager without printing them. | **Low** for secrets. Release prints the project id, the runtime account and the Cloud Run URLs in its public log (O-1). |
| I2 | Internal details in errors | Fixed messages. Load errors are only logged, and the edge answers with a general `edge_error`. | **Low** |
| I3 | Probes show the backend and the model version | Accepted (F-16) | **Low** |
| I4 | Headers of the infrastructure | The edge removes `x-cloud-trace-context`, `server`, `via` and `alt-svc`. | **Low** |
| I5 | Theft of the API key from the browser | The key is in `localStorage`. The CSP allows only scripts of the site, answers render without raw HTML, and the page cannot be framed. | **Low.** A script that runs in the page, for example of a browser extension, can read the key. `connect-src https:` is wide, so that the web UI can use another deployment, and would not stop it from being sent away. |
| I6 | Exposure of questions, answers and comments | Questions and answers are not stored by default. Without a database only the rating and the length of a comment are logged (O-7). Error reports leave out everything that came with the request (`tests/test_sentry.py`). | **Low.** Comments of up to 2,000 characters are stored in Postgres. Cacheable answers stay in Upstash for up to 24 hours, and a `/generate` answer without streaming repeats its question. While the origin is away, Workers AI processes the questions of callers without a key. |
| I7 | Leak of metrics | 404 at the edge, a bearer token at the origin | **Low** |

### Denial of service and cost

| ID | Threat | Controls | Residual risk |
| --- | --- | --- | --- |
| D1 | Floods of requests | Rate limits shared through Upstash (F-03). One generation runs, three wait for at most 60 s, and others get a 429 at once. `maxScale` is 1 on the live service, 2 by default. | **Medium.** Anyone can occupy the single instance without a key, held back only by the limit per IP address. Every invented key has a counter of its own and reaches the origin, which answers with a 401. While Upstash fails, each isolate of the Worker counts alone. |
| D2 | Long generations that hold the only slot | 60 s per generation on Cloud Run. Queue and generation together fit into the 150 s that the edge waits. A generation stops when its caller leaves (O-2). | **Low.** Cloud Run reports a disconnect only over HTTP/2, which the origin uses ([ADR-009](../architecture/DECISIONS.md#adr-009-serve-the-origin-over-http2-so-that-client-disconnects-reach-the-app)). |
| D3 | Prompts with many tokens in few characters | The tokenizer of the model counts before admission: 400 `context_length_exceeded` (F-01) | **Low** |
| D4 | An origin that is away or slow | After three failures in a row the edge treats an origin as away for 30 s (F-12). Callers without a key then get the backup model. | **Low.** Callers with a key get an error during an outage. The free allowance of the backup model is limited, and calls beyond it fail. |
| D5 | The daily request limit of the Workers Free plan | Cloudflare's platform protection. Refusals at the edge are cheap but count. | **Medium.** Past the limit the edge fails until the daily reset. |
| D6 | The model file cannot be downloaded at a start | The copy in the GitHub release comes first, the Hub second. Running instances keep serving. | **Medium.** The weights are not in the image, to stay within free storage ([ADR-007](../architecture/DECISIONS.md#adr-007-weights-are-not-baked-into-the-image)). |
| D7 | Cost | The edge sends no more questions and tool calls to Cloud Run after 60,000 s of work in a month ([ADR-012](../architecture/DECISIONS.md#adr-012-limit-the-month-at-the-edge-by-the-time-the-origins-work)). `maxScale` is the hard limit behind it. A budget sends emails. | **Medium.** The monthly limit needs Upstash and does not count probes, metric scrapes and starts. Without it, one busy instance takes about 29 times the free allowance ([arithmetic](../operations/COST_MANAGEMENT.md#the-hard-limits)). |
| D8 | Tool calls at `/mcp` that take the processor | 60 calls a minute per key or IP address, two at a time, at most 20,000 characters of code and 20 explained problems | **Low.** On Cloud Run the tools run in a service without the model. Elsewhere a caller at the limit can slow a generation. The code is parsed and never run. |

### Elevation of privilege

| ID | Threat | Controls | Residual risk |
| --- | --- | --- | --- |
| E1 | Code execution in the origin container | User 10001 without root rights. No compiler, pip, setuptools or wheel in the image. Debian security updates at build time. CI and Release fail on HIGH and CRITICAL CVEs that have a fix (F-20). | **Low.** Code in the container could read the service's five secrets, and no other secret of the project (`secret_access.sh`). |
| E2 | Unsafe deserialisation in `diskcache` | The code is never reached ([accepted advisories](#accepted-advisories)) | **Low** |
| E3 | Abuse of the right to deploy | Only workflows on `main` get it. | **Medium.** The deployer account has `run.admin` and `artifactregistry.writer` on the project and can act as the runtime account. A merged workflow change can deploy anything to Cloud Run and read or replace the five secrets (O-4). |
| E4 | Prompt injection that gains abilities | The model has no tools, network access or write access. `system` messages of clients are dropped. | **Low.** It can change only the text of an answer ([details](#prompt-injection-and-model-output)). |
| E5 | Authentication that is off without anyone noticing | Release refuses an empty `API_KEY`. The service does not start with a placeholder as its key (O-3). | **Low.** Without `API_KEY` and `DATABASE_URL` the origin accepts every caller and logs a warning. |
| E6 | Issuing keys with `DATABASE_URL` | `keys create` needs a direct connection to the database. | **Low.** Treat `DATABASE_URL` as an administrator credential. |

## Status of the findings

"Fixed" means: merged into `main` and deployed by Release. Where no other pull request or
date is named, the fix is in #13.

### Findings of the initial audit

Evidence and cause of each finding are in the [initial
audit](../audit/INITIAL_AUDIT.md#findings).

| ID | Level | Finding | Status | Control or reason |
| --- | --- | --- | --- | --- |
| F-01 | P1 | Token-dense input gave a 500 | Fixed | Tokens are counted before admission. CI asserts the 400 on the real image. |
| F-02 | P1 | Request bodies without a limit | Fixed | 64 KiB in `body.ts` and `limits.py`. CI asserts the 413. |
| F-03 | P1 | No rate limiting | Fixed (2026-11-14) | Counters in Upstash, and a counter in each isolate when Upstash fails |
| F-04 | P1 | The live model was the base TinyLlama | Fixed (#33) | A fine-tuned release is live ([model card](../../MODEL_CARD.md#model-details)). |
| F-05 | P2 | 5xx labelled `invalid_request_error` | Fixed | 5xx is `server_error`, a refusal by admission is `overloaded`. |
| F-06 | P2 | The GGUF was downloaded without a check | Fixed | SHA-256 before the load. The download itself is a choice (D6). |
| F-07 | P2 | No security headers, and a trace header leaked | Fixed | `web/public/_headers`, `api.py`, `http.ts` |
| F-08 | P2 | Types not checked in CI | Fixed | mypy runs in CI. |
| F-09 | P2 | No dependency audit in CI | Fixed | `security.yml`: `pip-audit`, `npm audit` and dependency review |
| F-10 | P2 | The edge was deployed by hand | Fixed (#15) | Release deploys the Worker and tests it. A deployment by hand is the [emergency fallback](../operations/RUNBOOK.md#deploy-the-worker-by-hand-emergency-fallback). |
| F-11 | P2 | Only one origin | Mitigated | The backup model answers callers without a key during an outage ([ADR-011](../architecture/DECISIONS.md#adr-011-let-another-model-answer-while-the-origin-is-away)). Failover between origins is covered by tests only. |
| F-12 | P2 | A dead origin cost every request the full timeout | Fixed | Circuit breaker, and 504 `upstream_timeout` |
| F-13 | P2 | Queue wait and time to first token not measured | Fixed | `assistant_queue_wait_seconds`, `assistant_time_to_first_token_seconds` |
| F-14 | P2 | Governance files missing | Fixed | The files are in the repository, and private vulnerability reporting is enabled. |
| F-15 | P3 | Two CodeQL alerts | Accepted | Intended: `keys create` prints a new key once, and a fast hash is right for 256-bit random keys. Both alerts are dismissed. |
| F-16 | P3 | Public probes | Accepted | Little information, and monitoring needs them |
| F-17 | P3 | Old entry points | Accepted | Kept for compatibility |
| F-18 | P3 | CORS allows any origin | Accepted | Authentication uses headers, never cookies. |
| F-19 | P3 | Generated files in the repository | Fixed (2.3.0) | `graphify-out/` is not in the repository. |
| F-20 | P1 | HIGH CVEs with a fix in the image | Fixed | Debian updates, no packaging tools, and a gate on HIGH and CRITICAL in CI and Release |
| F-21 | P1 | False secret alert on the documentation index | Fixed | The scan skips `/models/rag_index`, with the reason in `release.yml`. |

### Observations of this audit

| ID | Level | Observation | Status | Evidence |
| --- | --- | --- | --- | --- |
| O-1 | Low | Release prints the project id, the runtime account and the Cloud Run URLs in its public log. The secret of the edge protects the origins, so this alone gives no access. | **Open** | `release.yml`: `cat service.rendered.yaml tools.rendered.yaml`, and the smoke test of the origins |
| O-2 | Medium | The origin went on generating for callers that had left. | Fixed (#13, #26, #38) | Time limits that fit into the edge's timeout, cancellation on disconnect (`tests/test_disconnect.py`), HTTP/2. The effect is [measured](../audit/PERFORMANCE_BASELINE.md#abandoned-requests-and-cached-answers). |
| O-3 | Low | A placeholder as `API_KEY` turned authentication off. | Fixed | `config.py` rejects it at the start. An origin without authentication logs a warning. |
| O-4 | Medium | The deployer could administer every secret and Cloud Run service of the project. | Fixed for secrets (2026-12-31), open for Cloud Run | `secret_access.sh` grants access to the five secrets only. `roles/run.admin` stays on the project (`bootstrap.sh`). |
| O-5 | Low | The Worker's log did not show which key was used. | Fixed (#27) | `rl_key_id` in `index.ts`. The IP address is left out on purpose. |
| O-6 | Low | A command error of Redis let requests through without a limit. | Fixed | `index.ts` counts in the isolate when the reply cannot be used. |
| O-7 | Low | Without a database, comments were written to the log. | Fixed | `service.record_feedback` logs the rating and the length. |
| O-8 | Low | JSON logs had no `severity`, so filters of Cloud Logging missed errors. | Fixed | `logging_config.py` |
| O-9 | Low | The uptime check called only `/health`, which needs no secret. | Fixed | `uptime.yml` calls `/v1/models` with a key and asks for a short answer. `uptime.ts` checks the services with the secret of the edge every five minutes. |
| O-10 | Low | GitHub's own actions were pinned to tags. | Fixed (#40) | Commit SHAs in all workflows |

The state of the code scanning alerts after the hardening release is in the [final
verification](../audit/FINAL_VERIFICATION.md#updates-after-the-verification).

## Accepted advisories

`pip-audit` in `.github/workflows/security.yml` ignores two reviewed advisories. Why they
are accepted, and when the exceptions end, is in the security policy:

- [`diskcache`, PYSEC-2026-2447](../../SECURITY.md#diskcache-pysec-2026-2447)
- [Pillow, GHSA-rr9w-vmjp-9cg9](../../SECURITY.md#pillow-ghsa-rr9w-vmjp-9cg9)

Both rest on code that is never reached. A search of `src/`, `kaggle/`, `scripts/` and
`main.py` finds no use of `diskcache`, `LlamaDiskCache`, `set_cache`, `pickle`, `PIL` or
`ImageMath`.

## Prompt injection and model output

**What the model reads:**

- the fixed system prompt of the service;
- the question or conversation, without `system` messages of the client;
- on request, passages of the FastAPI documentation from an index that is built into the
  image.

The documentation comes from the tag of the FastAPI version in `requirements/serve.txt`. It
is the only retrieved text, so an indirect injection needs a change of FastAPI's
documentation at that tag and a new image.

**What an injection can do.** A user can steer the answer, also with invented `assistant`
turns at `/v1/chat/completions`. Control tokens of the chat template in the text are
neutralized (`prompts.neutralize_markers`), so the text cannot open a system turn. The model
has no tools and no access to the network, files or the database. An injection changes only
the text of the answer to the same request.

**Answers are untrusted text.** The model gives wrong answers, also in code that parses
([limits](../../MODEL_CARD.md#limitations-and-risks)). Review an answer before you run it,
and never pipe it into a shell or `eval`. Programs that pass answers on, such as agents,
must treat them as untrusted input. Known errors in the code are reported in the [answer
check](../API.md#answer-check), which never runs the code.

**Code of evaluated answers is run** by `fastapi-assistant run-code`. Each answer gets a new
container without network, capabilities or a writable root file system, with an unprivileged
user and limits on memory, processes and time (`sandbox.py`). In CI this is a job of its own
with a read-only token.

**In the web UI:**

- `react-markdown` shows raw HTML of an answer as text;
- links open in a new tab with `noopener noreferrer`;
- `img-src 'self' data:` blocks remote images, and with them tracking pixels.

An answer can still contain a link to any site, also to a phishing page.

**Moderation.** There is none. Questions that are clearly not about FastAPI get a [fixed
reply](../API.md#questions-outside-fastapi), which is a filter of topics and not of content.
A service for a wider audience needs a usage policy.

## Recommendations

Open, the most valuable first:

1. **Protect the `production` environment** (S4, E3). A merge to `main` deploys with the
   right to read and replace the service's secrets. Require an approval for the environment,
   and limit it to `main`. This is a setting of the owner and costs nothing.
2. **Fail closed without authentication** (E5). Refuse to start when `ORIGIN_SHARED_SECRET`
   is set but neither `API_KEY` nor `DATABASE_URL` is.
3. **Keep infrastructure identifiers out of the public logs** (O-1). Remove the `cat` of the
   rendered files, or mask the values with `::add-mask::`.
4. **Keep an offline copy of the weights** with its SHA-256 (D6). Both present copies, on
   the Hugging Face Hub and in the GitHub release `weights-<model version>`, are in accounts
   of the owner.
5. **Set a rotation schedule** for the secret of the edge and the API key (S1, S2), and
   destroy the replaced versions ([runbook](../operations/RUNBOOK.md#rotate-one-secret)).
