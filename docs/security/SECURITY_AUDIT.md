# Security audit

Date: 2026-11-13. This document is the security view of the system. It covers:

- the trust boundaries;
- a STRIDE threat model, with mitigations and residual risk;
- the status of every finding from
  [../audit/INITIAL_AUDIT.md](../audit/INITIAL_AUDIT.md);
- the observations of this audit;
- prompt-injection and model-output risks;
- recommendations, ordered by value.

The scope, the method and the tables of findings and observations are the record of the
audit, with the status of each point. The other sections describe the service as it runs
today: a public demo (`PUBLIC_DEMO=true`), whose edge and origin serve requests without a
key, limited to 10 a minute per IP address, on at most one Cloud Run instance (`maxScale` 1).

## Scope and method

**In scope:**

| Area | Paths |
|---|---|
| Edge Worker | `deploy/cloudflare-worker/` |
| Web UI | `web/`, including `web/public/_headers` |
| Origin service | `src/fastapi_assistant/` (`api.py`, `auth.py`, `limits.py`, `admission.py`, `service.py`, `engines/`, `hub.py`, `config.py`, `storage/`, `prompts.py`) |
| Container image | `Dockerfile` |
| Cloud Run service | `deploy/cloudrun/service.yaml` |
| Google Cloud bootstrap | `deploy/gcp/bootstrap.sh` |
| Secrets tooling | `scripts/setup_secrets.sh` |
| Workflows | `.github/workflows/` (`ci`, `release`, `security`, `codeql`, `train`, `eval`, `uptime`) |
| Dependabot | `.github/dependabot.yml` |
| Model pin | `model-release.json` |

**Code state.** Reviewed on 2026-11-13 on the hardening branch
(`feat/production-hardening`) at `f262379` and `e438345`, which is merged into `main`
(#13, `b146406`). The statuses in this document are those of `main`.

**Live state.** At the time of the audit, as recorded in
[INITIAL_AUDIT.md](../audit/INITIAL_AUDIT.md#live-deployment-baseline) and in
[../audit/PERFORMANCE_BASELINE.md](../audit/PERFORMANCE_BASELINE.md).

**Method.**

- Manual review of the code paths and configuration listed above.
- Evidence reused from INITIAL_AUDIT: the tests, `pip-audit`, `npm audit`, gitleaks
  over the full history, CodeQL, Trivy, and the scripted live checks.
- The concurrency probes in PERFORMANCE_BASELINE.
- Wrangler's rollback and secret behaviour, checked against the wrangler version
  installed in `deploy/cloudflare-worker/node_modules`.

**Not done:**

- no penetration test, and no load test;
- no new live probes for this document;
- no review of settings outside the repository: GitHub branch protection and
  environment rules, GCP organisation policies, the Cloudflare account, and the
  practices of the third-party Hugging Face repository that hosted the weights served
  at that time.

Where a conclusion depends on those settings, it says so.

Residual risk is rated **Low**, **Medium** or **High**, from likelihood and impact for
this deployment: a public demo API on free tiers that needs no account and asks for no
personal data.

## Assets

| Asset | Why it matters |
|---|---|
| `API_KEY` (static, shared) and database keys | Grant use of the model and its compute, with a higher rate limit than calls without a key. The static key is shared, so a leak affects every client that uses it. |
| `ORIGIN_SHARED_SECRET` | Lets a caller bypass the edge (rate limits, key presence check, body cap) and talk to Cloud Run directly |
| `METRICS_TOKEN` | Read access to operational metrics |
| `DATABASE_URL` | Full control of keys, usage and feedback: anyone with it can mint keys |
| Upstash REST token | Read and write access to the rate counters and the answer cache: anyone with it can change the cached answers that callers get |
| Deploy authority: GitHub `main`, the Release workflow, and the deployer service account | Changes code, the model and secrets in production |
| Model integrity | The weights decide every answer; a substituted GGUF is code running inside llama.cpp's parser |
| Availability and the billing account | Compute is shared by all users and costs money beyond free tiers |
| User inputs and outputs | Questions, answers and feedback comments. No transcripts are kept by default (`STORE_TRANSCRIPTS=false`), but the answer to a cacheable request stays in the edge cache for up to 24 hours, and a `/generate` answer that is not streamed repeats its question. Feedback comments are stored in Postgres and never logged. |

## Trust boundaries

```mermaid
flowchart LR
    subgraph Z0["Untrusted: Internet"]
        Browser["Browser + web UI<br/>(API key in localStorage)"]
        Client["API clients<br/>(curl, OpenAI SDKs)"]
        Attacker["Scanners and abusers"]
    end

    subgraph Z1["Cloudflare edge"]
        Assets["Static assets<br/>web/dist + CSP headers"]
        Worker["Worker fastapi-assistant-edge<br/>key presence (off in public demo mode),<br/>64 KiB cap, rate limit, answer cache,<br/>failover, header hygiene"]
        WSecret[("Worker secrets<br/>ORIGIN_SHARED_SECRET,<br/>Upstash URL and token,<br/>Sentry DSN")]
    end

    subgraph Z2["Google Cloud project"]
        GFE["Cloud Run front end<br/>public invoker, ingress all"]
        Origin["Origin container, uid 10001<br/>origin-secret check, API key auth,<br/>64 KiB cap, admission, llama.cpp"]
        SM[("Secret Manager")]
        AR[("Artifact Registry")]
    end

    subgraph Z3["Model supply chain"]
        GHR[("GitHub release<br/>copy of the GGUF")]
        HF[("Hugging Face Hub<br/>GGUF at the release tag,<br/>fallback")]
    end

    subgraph Z4["CI/CD"]
        GHA["GitHub Actions<br/>Release on main"]
        GHSec[("GitHub secrets<br/>and variables")]
        GHCR[("GHCR images")]
    end

    subgraph Z5["Managed data services"]
        Redis[("Upstash Redis<br/>rate counters,<br/>answer cache")]
        PG[("Neon Postgres<br/>key hashes, usage,<br/>feedback")]
    end

    Operator["Owner workstation<br/>setup_secrets.sh, wrangler, gcloud"]

    Browser -->|"TB1 HTTPS"| Assets
    Browser -->|"TB1 HTTPS, API key optional"| Worker
    Client -->|"TB1 HTTPS, API key optional"| Worker
    Attacker -->|"TB1"| Worker
    Attacker -.->|"TB2 direct call without secret: 403"| GFE
    WSecret --- Worker
    Worker -->|"TB2 HTTPS + X-Origin-Secret"| GFE
    GFE --> Origin
    Worker -->|"TB7 HTTPS + REST token"| Redis
    Origin -->|"TB7 connection string"| PG
    SM -->|"secrets as env at instance start"| Origin
    AR -->|"image"| Origin
    Origin -->|"TB3 HTTPS download,<br/>SHA-256 verified"| GHR
    Origin -.->|"TB3 if the copy fails"| HF
    GHSec --> GHA
    GHA -->|"TB4 OIDC via WIF, main only"| SM
    GHA -->|"TB4 deploy revision"| GFE
    GHA -->|"TB4 push image"| AR
    GHA --> GHCR
    Operator -->|"TB5"| GHSec
    Operator -->|"TB5"| WSecret
```

| Boundary | What crosses it | Main controls |
|---|---|---|
| TB1: Internet to edge | Static file requests, API calls with or without a key, probes, scanners | **API paths:** 404 for unknown paths and `/metrics`; 401 when no key is sent on protected paths, except in public demo mode; 413 above 64 KiB; per-key and per-IP fixed-window limits; request-id sanitising; removal of the `x-origin-secret`, `x-forwarded-for`, `x-request-id` and `cf-*` request headers. **Web UI files:** CSP and the other browser security headers. |
| TB2: Edge to origin | Forwarded requests over the public Cloud Run URL | `X-Origin-Secret` compared in constant time (`hmac.compare_digest`) on every path except `/health`, `/ready` and `/metrics`; `/metrics` needs its own bearer token. The origin also validates the API key and caps the body. The edge strips `x-cloud-trace-context`, `server`, `via` and `alt-svc` from responses. |
| TB3: Origin to the weights (GitHub release, then Hugging Face Hub) | The GGUF weights, downloaded at cold start | Pinned release tag and a SHA-256 checked before load, which fails closed on a mismatch (`hub.verify_sha256`) |
| TB4: CI/CD to Google Cloud | Images, Cloud Run revisions, secret values | Workload Identity Federation: no long-lived keys; the provider accepts only this repository on `refs/heads/main`. Hash-pinned Python dependencies. Every action pinned to a commit SHA. Trivy gate on fixable HIGH and CRITICAL. |
| TB5: Operator to secret stores | Generated secrets | `setup_secrets.sh` generates the values locally and pipes them to `gh` and `wrangler`, printing only the API key once |
| TB6: Model output to the browser (not drawn) | Answer text rendered as Markdown | `react-markdown` without raw HTML; strict `img-src`; links open with `noopener noreferrer` ([Prompt injection and model-output risks](#prompt-injection-and-model-output-risks)) |
| TB7: Edge to Upstash, origin to Neon | Rate counters and cached answers; key lookups, usage events and feedback | Each side has its own credential, kept in the Worker's secrets and in Secret Manager. Keys are looked up only by their SHA-256. A counter for calls without a key has the caller's IP address in its name and expires after 70 s. |

## STRIDE threat model

The tables describe `main`, which Release deploys to Cloud Run and to the Worker. Items
marked "edge" are enforced by the Worker.

### Spoofing

| ID | Threat | Mitigations | Residual risk |
|---|---|---|---|
| S1 | Use of the API without a valid key | In public demo mode, requests without a key are served by design, so this row covers keyed access. The origin checks a key that is sent against the static key with `hmac.compare_digest`, or by a SHA-256 hash lookup in Postgres (`auth.py`), and answers 401 to a wrong one. Keys are 256-bit random values. With `PUBLIC_DEMO=false`, the edge rejects missing keys (401). | **Medium.** The static key is shared by every client that uses it. A leak means rotating it for everyone, and abuse cannot be tied to a client. Per-user keys in Neon can be revoked one by one. In public demo mode the edge serves a cached answer without checking the key, so a wrong key gets it too. |
| S2 | Bypassing the edge by calling Cloud Run directly | Origin secret check returns 403 (verified live). The Worker never forwards a client-supplied `x-origin-secret`. | **Low.** The secret is static, with no rotation schedule, and shared by all origins. Leaking it removes every edge control. |
| S3 | Forging client identity or ids through headers | The Worker drops client `x-forwarded-for`, `x-request-id` (replaced by a sanitised or generated id) and `cf-*`. The origin only logs these values; it makes no security decision on them. | **Low** |
| S4 | A fork, a pull request or a non-`main` branch obtaining deploy credentials | The WIF provider condition is `assertion.repository == '<repo>' && assertion.ref == 'refs/heads/main'` (`bootstrap.sh`). Deploy jobs run only in Release, on pushes to `main` or dispatches. | **Medium.** Anyone who can get a commit onto `main` deploys with the deployer's rights (E3). The "Protect main" ruleset guards `main` (O-4); protection rules for the `production` environment were not reviewed. |

### Tampering

| ID | Threat | Mitigations | Residual risk |
|---|---|---|---|
| T1 | Substituted or corrupted weights: Hugging Face account compromise, a moved revision, a corrupted download | Revision pinned to the release tag, plus SHA-256 verification before load (F-06), which also catches a moved tag. A mismatch fails the load, and a new revision never becomes ready. The hash is in `model-release.json`, which is reviewed in PRs and checked by the eval gate. | **Low.** The hash proves identity, not provenance. A compromised training pipeline or Hugging Face token at training time could publish a malicious GGUF together with a matching hash in the release PR. PR review and the eval gate are the controls. |
| T2 | Malicious or vulnerable Python dependency | `pip wheel --require-hashes` from `requirements/serve.txt`; `pip-audit` on PRs and weekly (`security.yml`); Dependabot; Trivy | **Low** |
| T3 | Compromised GitHub Action | Every action, GitHub's own included, is pinned to a full commit SHA (O-10). Dependabot watches the `github-actions` ecosystem. | **Low** |
| T4 | Tampered image between build and deploy | Release copies the scanned amd64 digest into Artifact Registry under the commit tag. Cloud Run pulls from Artifact Registry with the runtime identity. | **Low** |
| T5 | Poisoning of the edge answer cache (Upstash) | The cache key is the model version and commit, path and canonical JSON body. Only 200 responses are stored: JSON up to 64 KiB, and streams up to 256 KiB that the origin marked complete. Model text cannot forge that mark, because it is JSON-encoded and never starts a line. When keys are required, hits are served only to keys the origin accepted within 300 s; in public demo mode they are served to every caller. | **Low.** Answers are shared across callers who send the same request, by design. |
| T6 | Oversized or malformed bodies | 64 KiB cap at the edge (declared length and a streaming count) and at the origin (ASGI middleware before parsing) (F-02). The origin reads on after the refusal, without keeping anything, for at most 10 MiB or 10 s. Pydantic bounds on every field. | **Low** |

### Repudiation

| ID | Threat | Mitigations | Residual risk |
|---|---|---|---|
| R1 | Abuse that cannot be attributed | A request id is shared by Worker and origin logs. Database keys carry a `key_id` in usage events. The Worker logs a 12-character prefix of the key's SHA-256 (`rl_key_id`, O-5), so requests can be grouped by key. | **Medium.** With one static key shared by its clients (S1), and no IP logged for anonymous calls, abuse cannot be traced to a person. Origin logs see only the edge. Workers Logs retention is short. |

### Information disclosure

| ID | Threat | Mitigations | Residual risk |
|---|---|---|---|
| I1 | Secrets in source, history or CI output | gitleaks over the full history in CI. Release pipes secret values into Secret Manager without echoing them. `setup_secrets.sh` prints only the new API key, once. | **Low** for secret values. **Note:** Release prints the rendered service spec, which contains the GCP project id and the runtime service-account address, and the smoke step contains the Cloud Run URL. Both land in Actions logs that anyone with read access can see (O-1). |
| I2 | Internal details in error responses | Fixed client messages; load errors are logged, not returned; the edge returns a generic `edge_error`; validation errors are summarised | **Low** |
| I3 | Probe responses reveal backend and model version | Accepted (F-16): low sensitivity, useful for monitoring | **Low** |
| I4 | Infrastructure headers | The edge strips `x-cloud-trace-context`, `server`, `via` and `alt-svc` (F-07, edge) | **Low** |
| I5 | Theft of the API key from the browser | The key is held in `localStorage`. CSP is `script-src 'self'` with no inline scripts. `react-markdown` renders no raw HTML. `frame-ancestors 'none'` and `X-Frame-Options: DENY`. | **Low.** Any script execution in the page (an XSS bug, a malicious browser extension) can read the key. `connect-src https:` is deliberately broad, so the Settings page can target other deployments, which means the CSP would not stop exfiltration once a script runs. |
| I6 | Exposure of user content | Transcripts are not stored by default. A report to Sentry carries the error and the place in the code, and nothing that came with the request (`tests/test_sentry.py`). | **Low.** Feedback comments (up to 2,000 characters) are stored in Postgres. Without a database, only the rating and the comment length are logged (O-7, fixed). The answer to a cacheable request stays in Upstash for up to 24 hours (`CACHE_TTL_SECONDS`), for `/generate` without streaming together with the question. |
| I7 | Metrics leakage | `/metrics` is 404 at the edge and needs a bearer token, compared in constant time, at the origin | **Low** |

### Denial of service (including cost)

| ID | Threat | Mitigations | Residual risk |
|---|---|---|---|
| D1 | Request floods exhausting compute or budget | Per-key and per-IP limits, shared across isolates through Upstash (F-03); key presence check at the edge (not in public demo mode); admission control (1 running, 3 queued, then 429; 503 after 60 s); `containerConcurrency` 8; `maxScale` 1 on the live public demo (2 by default); budget alert | **Medium.** In public demo mode anyone can occupy the single instance without a key, held back only by the per-IP limit of 10 a minute; the cost stays bounded by `maxScale` 1 (D7). One valid key can keep the instance busy too. Every made-up key gets its own bucket and reaches the origin (cheap 401, but billable requests). While Upstash fails, each Cloudflare isolate counts on its own, so the effective limits are higher. The burst behaviour in PERFORMANCE_BASELINE was measured on 2026-11-13 with `maxScale` 2 and `containerConcurrency` 4. |
| D2 | Long generations holding the only slot | `GENERATION_TIMEOUT_S=60` on Cloud Run, inside the edge's 150 s timeout together with the 60 s queue wait, so every generation ends in an answer; a generation stops when its client's disconnect reaches the app, streaming or not; the origin is served over HTTP/2 so that Cloud Run reports disconnects (ADR-009) | **Low.** The protection depends on HTTP/2: over HTTP/1.1, Cloud Run does not pass a client's disconnect on to the container ([Google's troubleshooting guide](https://cloud.google.com/run/docs/troubleshooting)), and an abandoned generation keeps the slot (O-2). Measured live over HTTP/2 on 2026-11-14, the request behind an abandoned generation was answered in 1.3 s (non-streaming) and 2.2 s (streamed, twice); in the web UI, the first token after Stop came in 0.8 s. |
| D3 | Token-dense prompts | Token count with the loaded tokenizer before admission; 400 `context_length_exceeded` (F-01) | **Low** |
| D4 | A dead or slow origin stalling every request | Per-isolate circuit breaker; 504 on timeout (F-12, edge) | **Low** (a single origin today, so the breaker mostly affects logging) |
| D5 | Exhausting the Workers Free plan daily request limit | Cloudflare's platform protections. Edge 404s and 401s are cheap but still count. | **Medium.** Past the limit, the whole edge (API and probes) fails until the daily reset. |
| D6 | Hugging Face unavailable at cold start | New instances use the copy in the GitHub release first; running instances keep serving | **Medium** (F-06 residual: weights are downloaded, not baked, to stay in free storage) |
| D7 | Denial of wallet | `maxScale` hard cap; budget alerts; request-based billing | **Medium.** The worst case is about 29 times the free vCPU allowance per month at the live `maxScale` of 1, and about 58 times at the default of 2 ([../operations/COST_MANAGEMENT.md](../operations/COST_MANAGEMENT.md)). Alerts notify a person; nothing stops spending automatically. |
| D8 | Calls of the tools at `/mcp` taking the processor from a generation | 60 calls a minute per key or IP; two run at a time; at most 20,000 characters of code and 20 explained problems, which bounds the slowest check (long code with thousands of invented names) | **Low.** On Cloud Run the tools have a service of their own, so no generation runs beside them. Elsewhere a caller at the limit can slow one. The code is parsed with `ast` and never run. |

### Elevation of privilege

| ID | Threat | Mitigations | Residual risk |
|---|---|---|---|
| E1 | Code execution in the origin container | Non-root uid 10001. No compiler, pip, setuptools or wheel in the image. Debian security updates applied at build. Release fails on fixable HIGH and CRITICAL CVEs (F-20). gen2 sandbox. | **Low.** If code does run, the runtime service account can read the service's five secrets, and no other of the project (`secret_access.sh`). The secrets are also in the process environment. |
| E2 | Unsafe deserialisation (`diskcache`, PYSEC-2026-2447) | [Unreachable](#accepted-advisory-diskcache-pysec-2026-2447) | **Low** |
| E3 | Abuse of CI deploy rights | WIF limited to `main` | **Medium.** The deployer account has project-level `run.admin` and `artifactregistry.writer`, and can act as the runtime account (`bootstrap.sh`). A merged workflow change can deploy anything to Cloud Run, and read the service's five secrets or add a version to them, but reach no other secret (O-4). |
| E4 | Prompt injection gaining capabilities | The model has no tools, no network access and no write access. Retrieval reads only the documentation index baked at build time. Client `system` messages are dropped (`prompts.normalize_chat`). | **Low.** The only effect is on [the answer text](#prompt-injection-and-model-output-risks). |
| E5 | Authentication silently disabled | Release refuses an empty `API_KEY` | **Low.** A placeholder `API_KEY` (`disabled`, `none`, `null`, `change-me`) stops the service at startup. An empty one means unset; with no `DATABASE_URL` either, the origin accepts any caller and logs a warning (O-3, fixed). |
| E6 | Key minting by anyone holding `DATABASE_URL` | `keys create` needs a direct database connection | **Low.** Treat `DATABASE_URL` as an administrator credential. |

## Findings from the initial audit

Source: [../audit/INITIAL_AUDIT.md](../audit/INITIAL_AUDIT.md).

**What "fixed" means.** "Fixed" means fixed in code that is merged into `main` and
deployed by Release, to Cloud Run and to the Worker. Where a row names no other pull
request, version or date, the fix is in #13 (`b146406`). The edge parts are: the edge half
of F-02, F-03, F-07's header stripping, F-12, and the 429 normalisation.

| ID | Sev | Finding | Status | Notes |
|---|---|---|---|---|
| F-01 | P1 | Token-dense input under the character limit caused a 500 | Fixed | `fit` counts tokens before admission: 400 `context_length_exceeded`, `max_tokens` clamped; the CI image test asserts 400 |
| F-02 | P1 | Unbounded request bodies | Fixed | 64 KiB at the edge (`body.ts`) and the origin (`limits.py`); the CI image test asserts 413 |
| F-03 | P1 | No rate limiting live | Fixed (2026-11-14) | Upstash is connected, so the limits are shared across isolates; the in-isolate fallback limiter covers Upstash failures. The command budget is in `deploy/cloudflare-worker/README.md`. |
| F-04 | P1 | Live model is the base TinyLlama | Fixed (#33) | The first fine-tuned release, `v2026.11.13-2b04940`, passed both eval gates (0.546 against the base model's 0.402 with the production backend) and was deployed; `v2026.11.14-72d6b37`, a Qwen2.5-Coder-1.5B fine-tune, replaced it in #53. The first training runs exposed Kaggle environment problems, fixed in #15 and #16. |
| F-20 | P1 | HIGH CVEs with fixes in the image | Fixed | `apt-get upgrade`, packaging tools removed, Release gate on HIGH and CRITICAL (ignoring unfixed). All 14 Trivy code-scanning alerts (#7 to #20) are closed as fixed by the scan of the deployed image. |
| F-21 | P1 | False-positive secret alert on the RAG index | Fixed | `skip-dirs: /models/rag_index` with the reason next to it in `release.yml` |
| F-05 | P2 | 5xx labelled `invalid_request_error` | Fixed | 5xx is `server_error`; admission rejections are `overloaded` |
| F-06 | P2 | Cold start downloads the GGUF unchecked | Fixed for integrity | SHA-256 recorded and verified. The weights are downloaded by choice (baking costs storage), first from the copy in the GitHub release and only then from the Hub; see D6. |
| F-07 | P2 | No browser security headers; trace header leaked | Fixed | UI: CSP, `nosniff`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, COOP. API: `nosniff`, `X-Frame-Options`, `Referrer-Policy`. Edge strips `x-cloud-trace-context`. |
| F-08 | P2 | Type checking not enforced | Fixed | mypy runs in CI |
| F-09 | P2 | Dependency audit not in CI | Fixed | `security.yml`: `pip-audit`, `npm audit`, dependency review on PRs, weekly schedule. Dependabot alert #1 (`diskcache`) is dismissed with [the reason](#accepted-advisory-diskcache-pysec-2026-2447). |
| F-10 | P2 | Edge deploys are manual | Fixed (#15) | The `CLOUDFLARE_API_TOKEN` secret and `CLOUDFLARE_ACCOUNT_ID` variable are set. Release deploys the Worker (`deploy-edge`) and runs the k6 smoke test (`smoke-edge`); both succeeded in Release run 43460008003. A manual `wrangler deploy` is an emergency fallback ([RUNBOOK.md](../operations/RUNBOOK.md#deploy-the-worker-by-hand-emergency-fallback)). |
| F-11 | P2 | Only one origin live | Mitigated | While the origin cannot be reached, a model on Workers AI answers callers without a key ([ADR-011](../architecture/DECISIONS.md#adr-011-let-another-model-answer-while-the-origin-is-away)). Callers with a key still get errors then. A second origin needs a VM or a paid Hugging Face plan; failover code is unit-tested only. |
| F-12 | P2 | A dead primary costs every request the full timeout; timeouts reported as 502 | Fixed | Circuit breaker (3 failures, 30 s); 504 `upstream_timeout` (edge) |
| F-13 | P2 | No queue-wait or TTFT metrics | Fixed | `assistant_queue_wait_seconds`, `assistant_time_to_first_token_seconds`, plus `assistant_prompt_too_long_total` |
| F-14 | P2 | Open-source governance files missing | Fixed | CONTRIBUTING, CODE_OF_CONDUCT, SECURITY, CHANGELOG, CITATION, MODEL_CARD, issue and PR templates merged in #13. Private vulnerability reporting is enabled. |
| F-15 | P3 | Two CodeQL alerts (key printed once by the CLI; fast hash for API keys) | Accepted | Intended behaviour. Keys are 256-bit random values, so a fast hash is correct. The owner dismissed both alerts as "won't fix". |
| F-16 | P3 | Public probes | Accepted | Low sensitivity; needed for uptime checks |
| F-17 | P3 | Legacy entry points | Accepted | Kept for backward compatibility |
| F-18 | P3 | CORS allows any origin | Accepted | Header authentication, never cookies, so no CSRF exposure |
| F-19 | P3 | `graphify-out/` tracked | Fixed (2.3.0) | The generated files are no longer in the repository |

**Also fixed in #13, from the performance probes.** In a 6-request burst, Cloud Run's front
end answered part of the requests itself, with plain-text `429 Rate exceeded.` and no
`Retry-After`, while a second instance was starting. The Worker rewrites non-JSON 429, 502,
503 and 504 responses from the origin's platform into the JSON error shape, adds
`Retry-After: 10` when it is missing, and logs `upstream_normalized: true` (edge). This is
an availability and contract fix, not a security fix. The probes are the only capacity
evidence; no user capacity is claimed.

**Alert state after the merges (2026-11-13).**

| Source | State |
|---|---|
| CodeQL #1 and #2 | Dismissed by the owner as "won't fix" (F-15) |
| CodeQL #3 (`py/stack-trace-exposure`) | Introduced and fixed within #14; closed as fixed |
| Trivy #7 to #20 (image) | All 14 closed as fixed by the scan of the deployed image (F-20) |
| Dependabot #1 (`diskcache`, PYSEC-2026-2447) | [Dismissed](#accepted-advisory-diskcache-pysec-2026-2447) |
| Private vulnerability reporting | Enabled |

## Observations from this review

These are not in the initial audit. Each one cites the code that showed it or that fixes
it; the status says what holds today.

| ID | Rating | Observation | Evidence |
|---|---|---|---|
| O-1 | Low | The GCP project id, the runtime service-account address and the Cloud Run URL appear in Release logs, which anyone with read access to the repository's Actions can see. The origin is protected by the shared secret, so this is not exploitable by itself, but it publishes values the operations docs treat as private. | `release.yml`: `cat service.rendered.yaml`; the `Smoke test the origin` step expands the URL |
| O-2 | Low (was Medium) | The origin could go on generating after the edge had returned 504, or after its caller had left. **Status:** Fixed. In #13: `GENERATION_TIMEOUT_S=60` and `QUEUE_TIMEOUT_S=60` on Cloud Run fit inside the edge's `ORIGIN_TIMEOUT_MS=150000`. In #26 and #38: a generation is cancelled, and its slot released, when its caller's disconnect reaches the service, streaming or not. Cloud Run passes a disconnect on only over HTTP/2, so #38 serves the origin that way (ADR-009). Measured live on 2026-11-14, a request sent right behind an abandoned generation waited 59.8 s (non-streaming) and 58.4 s (streamed) over HTTP/1.1, and was answered in 1.3 s and 2.2 s over HTTP/2. | `schemas.py` (`le=1024`); `service.complete` watches the connection and passes a cancel event to `engine.generate`; `tests/test_disconnect.py` |
| O-3 | Low | Placeholder values (`""`, `disabled`, `none`, `null`) for `API_KEY` silently disable origin authentication when no database is configured. Release rejects only an empty value. **Status:** Fixed (merged in #13): a placeholder `API_KEY` is rejected at startup, an empty one means unset, and an origin with no authentication logs a warning. | `config.py` `_unset_placeholders`; `auth.Authenticator.enabled`; `release.yml` "Sync secrets" |
| O-4 | Medium | The deployer service account holds project-wide `roles/secretmanager.admin` and `roles/run.admin`. Its protection is only as strong as the branch protection on `main`. **Status:** Fixed for the secrets on 2026-12-31: the deployer may read the service's five secrets and add versions, the runtime account may read them, and neither has a Secret Manager role on the project. A release with these roles succeeded the same day. `roles/run.admin` stays on the project. The "Protect main" ruleset is active: pull requests and the core CI and security checks are required, and force-pushes and deletion are blocked, with admin bypass only through a pull request. | `secret_access.sh`, `bootstrap.sh` |
| O-5 | Low | Worker request logs omitted the key identity (a truncated SHA-256 that is already computed) and the client IP, so abuse could not be attributed. **Status:** Fixed for keys (#27): the log records `rl_key_id`, the first 12 hex characters of the key's SHA-256. The IP is deliberately not logged, to keep personal data out of the logs. | `deploy/cloudflare-worker/src/index.ts` `RequestLog`; `test/worker.test.ts` ("logging") |
| O-6 | Low (latent) | With Upstash configured, if the pipeline returns HTTP 200 but the `INCR` reply is an error, the request proceeds with no rate limit. Errors at the HTTP level correctly fall back to the local limiter. **Status:** Fixed (merged in #13): an unusable `INCR` reply falls back to the in-isolate limiter (test: "rate limit when Redis replies with a command error"). | `index.ts`: `rateLimit` stays null when `toCount` returns null |
| O-7 | Low | Without a database, feedback comments are logged at INFO, including the user's text. **Status:** Fixed (merged in #13): only the rating and the comment length are logged. | `api.py`, `feedback` |
| O-8 | Low | JSON logs use `level`, not `severity`, so Cloud Logging severity filters and log-based alerts miss application errors. **Status:** Fixed (merged in #13): JSON log lines also carry `severity`. | `logging_config.py` |
| O-9 | Low | The uptime probe checks only `/health`, which is exempt from the origin secret. An origin-secret mismatch or broken authentication does not fail it. **Status:** Fixed (merged in #13): the uptime workflow also calls the authenticated `/v1/models` through the edge with `SMOKE_API_KEY`, and asks for a generation of 16 tokens. | `uptime.yml`; `api.py` `_OPEN_PATHS` |
| O-10 | Low | First-party actions are pinned to major-version tags, not SHAs. This is consistent with the initial audit, which claims SHA pinning for third-party actions only. **Status:** Fixed (#40): every action, first- and third-party, is pinned to a full commit SHA with its version in a comment, and Dependabot's `github-actions` updates keep the pins current. | `.github/workflows/*.yml` |

## Accepted advisory: `diskcache` PYSEC-2026-2447

| | |
|---|---|
| Package | `diskcache==5.6.4`, hash-pinned in `requirements/serve.txt`. It changes only the version number and the publishing of 5.6.3, so the advisory still applies (see [SECURITY.md](../../SECURITY.md)) |
| Advisory | PYSEC-2026-2447: unsafe deserialisation of cached values. No fixed release exists. |
| Why it is installed | It is a dependency of `llama-cpp-python`, for its optional `LlamaDiskCache` prompt cache |
| Why it is unreachable | The service never constructs `LlamaDiskCache` or any `diskcache` cache, and never calls `Llama.set_cache`. A search of `src/`, `kaggle/` and `main.py` finds no `diskcache`, `set_cache`, `LlamaDiskCache` or `pickle` use. Exploiting the advisory needs an attacker who can write to a cache directory the process reads. No such directory exists in the image, and the container runs as a non-root user. |
| How it is recorded | `security.yml` runs `pip-audit ... --ignore-vuln PYSEC-2026-2447`, with the reason written next to the flag. Dependabot alert #1 for this advisory is dismissed. |
| Revisit when | A fixed `diskcache` release ships (then upgrade and remove the ignore); any code starts using a llama.cpp cache; or `llama-cpp-python` drops or replaces the dependency |

The same job ignores one more reviewed advisory, GHSA-rr9w-vmjp-9cg9 in Pillow; see
[SECURITY.md](../../SECURITY.md#ghsa-rr9w-vmjp-9cg9-cve-2026-137940-pillow-1300).

## Prompt injection and model-output risks

**Inputs the model sees:**

- the service's fixed system prompt;
- the user's question or conversation (client `system` messages are dropped; at most
  `MAX_CHAT_TURNS`, 6 by default, are kept);
- optionally, documentation passages retrieved from the index baked at build time
  from the FastAPI release that `requirements/serve.txt` pins.

No third-party or user-controlled document is retrieved, so indirect prompt injection
through retrieval needs a change to the FastAPI docs at a pinned tag and a rebuild.

**What injection can and cannot do.** A user can steer the answer, including by
supplying fabricated `assistant` turns on `/v1/chat/completions`. Chat-template control
tokens in the text (`<|im_start|>`) are neutralized (`prompts.neutralize_markers`), so
the text cannot open a system turn of its own. The model has no tools, functions, network,
file or database access. Injection can therefore only change the text returned to the
same user, or, with the shared cache, to someone who sends the same request.

**Answers are untrusted text.** The deployed model is a fine-tuned
Qwen2.5-Coder-1.5B-Instruct and is known to give wrong FastAPI answers, including in
code that parses ([MODEL_CARD.md](../../MODEL_CARD.md)). Treat every answer, especially
code, as untrusted:

- review it before running;
- never pipe it into a shell or `eval`.

The evaluation runs generated code (`fastapi-assistant run-code`). Every answer gets a new
container without network, capabilities or a writable file system, as an unprivileged user
and with limits on memory, processes and time. In CI this is a job of its own, whose token
can only read this public repository.

**Rendering in the web UI:**

- answers are rendered with `react-markdown` without `rehype-raw`, so raw HTML in an
  answer is shown as text, not executed;
- links open in a new tab with `noopener noreferrer`;
- the CSP sets `img-src 'self' data:`, so an answer cannot embed a remote image. That
  rules out tracking pixels and data exfiltration through image URLs.

A model can still output a clickable link to any `https` site, including a phishing
page. Clicking it is a user action.

**Downstream consumers.** OpenAI-compatible clients may feed answers into other
systems, such as agents and code generators. Those integrations must treat the output
as untrusted input.

**No content moderation** is applied. That is acceptable for a technical Q&A
demonstration. Add a usage policy before opening the service more widely.

## Recommendations, ordered by value

These are open:

1. **Protect the `production` environment.** Merging to `main` is equivalent to deploying
   with the rights to read and replace the service's secrets (S4, E3, O-4). `main` itself is protected by the
   "Protect main" ruleset, which:
   - requires pull requests;
   - requires the checks Python 3.11 and 3.12, Postgres + pgvector integration,
     Cloudflare Worker, Web UI, Container build smoke test and scan, Secret scan, and
     pip-audit;
   - blocks force-pushes and deletion;
   - allows the admin to bypass only through a pull request.

   Protection rules for the `production` environment are a separate setting. It costs
   nothing and is an owner setting.
2. **Fail closed on missing authentication.** Refuse to start when
   `ORIGIN_SHARED_SECRET` is set but neither a real `API_KEY` nor a `DATABASE_URL` is
   configured (O-3).
3. **Stop publishing infrastructure identifiers in Actions logs** (O-1). Drop the
   `cat` of the rendered spec, or mask the values with `::add-mask::`.
4. **Keep an offline, verified copy of the model weights** (D6, F-11). The weights are in
   the owner's Hugging Face namespace (`HF_NAMESPACE`), and Release keeps a copy in the
   GitHub release `weights-<model version>`.
5. **Set a rotation schedule** for the origin secret and the API key. Destroy
   superseded Secret Manager versions
   ([RUNBOOK.md](../operations/RUNBOOK.md#rotate-one-secret)).

The audit's other recommendations are done. The tables above record them (F-03, F-10, F-15,
O-2 and O-5 to O-10), Neon provides per-user keys (S1), and the alert rules in
`deploy/grafana/alerts.yaml` are loaded in Grafana Cloud.
