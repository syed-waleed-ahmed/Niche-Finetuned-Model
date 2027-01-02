---
description: "Record of the verification of the hardening release on 2026-11-13: 23 checks with evidence, residual risks, owner actions and later updates."
---

# Final verification

This is the record of the verification of the hardening release (#13) on 2026-11-13, with
two updates from the days after it. It shows a reviewer what was checked and with which
evidence. It does not describe the service of today: see the [implementation
status](../IMPLEMENTATION_STATUS.md) for what is live, and the [security
audit](../security/SECURITY_AUDIT.md) for the status of each finding.

| | |
| --- | --- |
| Commit verified | `05129c5`, the head of `feat/production-hardening`, merged into `main` as `b146406` (#13) |
| Live deployment before the merge | Cloud Run from `155e580`, Worker `8ec9a2fc` |
| Live deployment after the merge | Cloud Run from `b146406`, Worker from `main` (item 18) |
| Follow-ups | #14, #15 and #16, merged on the same day (`main` at `eced3bb`) |

## Method

Each item was checked by a command, a CI run or a request to the live service, and its
evidence was written down at the time.

| Status | Meaning |
| --- | --- |
| PASS | Verified with the evidence shown |
| PASS WITH LIMITATIONS | Verified, with a stated and accepted gap |
| BLOCKED | Needs something that only the repository owner can provide |
| FAIL | Verified as broken |

**No item is FAIL.** An item that was BLOCKED first and passed later shows both.

## Code quality and tests

| # | Check | Status | Evidence |
| --- | --- | --- | --- |
| 1 | Python tests | PASS | Local: 134 passed, 3 skipped (2 need Postgres, 1 needs POSIX bash). CI: Python 3.10, 3.11 and 3.12 and the Postgres and pgvector job pass. |
| 2 | Lint, format, types | PASS | `ruff check` and `ruff format --check` are clean on `src`, `tests` and `examples`. `mypy` finds nothing in 33 files (29 errors in the baseline). All run in CI. |
| 3 | Edge Worker | PASS | `tsc --noEmit` is clean, 75 tests pass (55 in the baseline). |
| 4 | Web UI | PASS | Types are clean, 46 tests pass. The build writes `THIRD_PARTY_NOTICES.txt` for 110 production packages. |
| 5 | Examples | PASS | `tests/test_examples.py` runs each example against a real uvicorn server, and the curl example runs in CI on Linux. All three ended with 0 against the live edge. |
| 6 | Documentation | PASS | All 12 Mermaid diagrams in 8 files parse with Mermaid 11, and all 136 relative links resolve. New files contain no secrets, Cloud Run hostname, project id or email address. |

## Security and supply chain

| # | Check | Status | Evidence |
| --- | --- | --- | --- |
| 7 | Container build and a test with the real model | PASS | CI run 43417061327 starts the image, downloads the GGUF and logs "Verified sha256 of tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf in 0.4s". It answers with documentation and sources, and gives 401 without a key. A token-dense prompt gives 400 ("The prompt is 3546 tokens; the model's context window is 2048 tokens, including at least 16 for the answer"), a body of 70 KB gives 413. |
| 8 | Vulnerabilities in the image | PASS | The Trivy gate in CI fails on HIGH and CRITICAL CVEs with a fix, and passed on the new image. Debian updates are applied, pip, setuptools and wheel are removed. Release uses the same rule. |
| 9 | Dependency audits | PASS WITH LIMITATIONS | `pip-audit` on the serving lock passes with one documented exception, PYSEC-2026-2447 (`diskcache`, no fix, code not reached). `npm audit` finds 0 vulnerabilities for the Worker and the web UI. Dependency review passes. |
| 10 | Secret scan | PASS | gitleaks passes in CI over the full history. No secret value was printed or committed during the work. |
| 11 | Static analysis | PASS WITH LIMITATIONS | CodeQL passes for Python, JavaScript/TypeScript and Actions. Two alerts are open for intended behaviour: #1, the CLI prints a new key once, and #2, 256-bit random keys are hashed with SHA-256. Dismissed later ([update](#updates-after-the-verification)). |
| 12 | Threat model | PASS | `docs/security/SECURITY_AUDIT.md` has a STRIDE analysis and a status for every finding. Five observations were fixed on the branch (O-3, O-6, O-7, O-8, O-9). |
| 13 | Licenses | PASS WITH LIMITATIONS | `docs/legal/LICENSE_AUDIT.md`. Notices come with the image, the web bundle and future model folders. Not verified: the Debian packages, the native libraries in `psycopg-binary`, and the terms of the model provider for drafted dataset rows. The dataset is not cleared for a publication of its own. |

## Model quality

| # | Check | Status | Evidence |
| --- | --- | --- | --- |
| 14 | Evaluation gate | PASS | CI answered the 108 held-out questions with llama.cpp in 24 minutes: composite 0.4023 (keyword recall 0.4321, code validity 0.4904, ROUGE-L 0.2891, median latency 6.86 s). The gate allows 0.02 below the committed baseline of 0.410. Evaluation data and baseline were not changed. |
| 15 | Held-out discipline | PASS | Training does not read the evaluation file. Checkpoints are selected on a slice of the training file. Covered by tests. No model had been trained with the old behaviour. |
| 16 | Fine-tuned model in production | BLOCKED, then PASS | It needed Kaggle and Hugging Face credentials (F-04), and the base TinyLlama was live, labelled as such. A defect that would have failed the first training run was fixed. `v2026.11.13-2b04940` passed both gates and went live with #33 ([update](#updates-after-the-verification)). |

## Deployment

| # | Check | Status | Evidence |
| --- | --- | --- | --- |
| 17 | Live stack before the merge | PASS | 15 of 15 scripted checks against the public edge: health, web UI, `/metrics` hidden, 401 without a key and with a wrong one, 403 at the origin, metrics token required, generate, 422, CORS, native SSE, and list, chat and stream with the OpenAI SDK. |
| 18 | Hardened code live | PASS | See [below](#item-18-the-hardened-code-live). |
| 19 | Capacity | PASS WITH LIMITATIONS | Two controlled bursts ([performance baseline](PERFORMANCE_BASELINE.md#concurrency-probes)). One generation at a time per instance, at most 2 instances. During a scale-out the platform answered with 429 in plain text, which the edge normalises. No number of users is claimed. |
| 20 | Deployment of the edge from CI | BLOCKED, then PASS | It needed `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` (F-10). With both set, `deploy-edge` and `smoke-edge` succeeded in Release run 43460008003 (#15). |
| 21 | Shared rate limits, cache, keys per user | PASS (2026-11-14) | Release run 43625595256 deployed Upstash and Neon. A repeated request came from the cache (0.24 s against 3.9 s), and the smoke test passed with a key from the database. |
| 22 | Backup origin | BLOCKED | Optional. It needs a Hugging Face token or a VM (F-11). |
| 23 | Monitoring services | BLOCKED | Optional. Sentry and Grafana Cloud were not connected. Metrics, JSON logs with `severity` and the uptime probe work without them. |

### Item 18: the hardened code live

Release run 43435695506 succeeded: build, a scan that fails on HIGH, and the Cloud Run
deployment. The Worker was deployed from `main` with `ORIGIN_TIMEOUT_MS` 150000 and
`MAX_REQUEST_BYTES` 65536 in its bindings. Afterwards the 15 checks of item 17 passed again,
and so did the new ones:

| Request | Result |
| --- | --- |
| Token-dense prompt | 400 (3,560 tokens, counted by the live model); streamed: 400 before the stream |
| Body of 70 KB | 413 at the edge |
| Fallback rate limit | `x-ratelimit-limit: 20` |
| Security headers on responses | `nosniff`, `DENY`, `no-referrer` |
| Headers of the origin | `x-cloud-trace-context` and the `Server` of the origin are removed (Cloudflare adds its own) |
| Web UI | Served with a CSP and its notices file. Chrome reports no violation, and the badge says "base model". |
| Invented key | 401 |

## Residual risks

| Risk | State on 2026-11-13 | Later |
| --- | --- | --- |
| Abandoned requests that are not streamed | A caller that left did not stop its generation, which ran for up to 60 s. | #26 and #38 stop it and free its slot. Over HTTP/1.1, Cloud Run never reported the disconnect (measured after #37: 59.8 s, streamed 58.4 s), so #38 serves the origin over HTTP/2. Measured live after #38: 1.3 s and 2.2 s. |
| Key check at the edge | The edge checks only that a key is present. Each invented key gets its own rate limit, and the origin refuses it after it has read the body, at most 64 KiB. | |
| Fallback rate limit | It counts per isolate, so the effective limit is a multiple of the configured one. | |
| Rights of the deployer | The account has project-wide roles for Secret Manager and Cloud Run (O-4). | The ruleset "Protect main" requires pull requests and passing checks and blocks force-pushes. The role for Secret Manager was replaced by access to the service's five secrets on 2026-12-31 (#191). |

## Owner actions

| Action | Outcome |
| --- | --- |
| Merge #13 | Done, and #14 to #16 |
| Create the Cloudflare API token | Done, Release deploys the Worker since #15 |
| Add the credentials for training | Done, the first fine-tune is live since #33 |
| Dismiss CodeQL #1 and #2 and Dependabot #1 | Done |
| Enable private vulnerability reporting | Done |
| Protect `main` with a ruleset (O-4) | Done |
| Upstash, Neon, Sentry, Grafana Cloud, backup origin (optional) | Upstash, Neon and Grafana Cloud done on 2026-11-14. Sentry and a backup origin open |
| Publish `v2.0.0` at `684a10d`, `v2.1.0` and `v2.2.0` | Done on 2026-11-13 |

## Updates after the verification

### After #14, #15 and #16 (2026-11-13)

| Topic | What happened |
| --- | --- |
| Edge (item 20, F-10) | Resolved. Every Release deploys the Worker from `main`, and `wrangler deploy` by hand is for emergencies. |
| Training (item 16, F-04) | The secrets and variables for Kaggle and Hugging Face are set. The first runs failed on the Kaggle image: the Kaggle CLI needs `six` without declaring it (#15), the CUDA build of `torch` was replaced, and an incompatible `torchao` blocked LoRA (#16). A later run trained `v2026.11.13-2b04940`, and CI published it (Train run 43489041415, `publish_only`, #23). |
| Gates of that model | Gate 1 on the Kaggle GPU: 0.538 against 0.383 for the base model. Gate 2 in CI with llama.cpp: 0.5463 against 0.4023. |
| Its release | Release run 43514221696 (#33) deployed it, and every job succeeded, also the k6 test through the edge. `/health` reported `v2026.11.13-2b04940` and `"uses_adapter": true`, the web UI showed "Fine-tuned", and a question without a key was answered in 5.4 s. |
| Code scanning | The owner dismissed CodeQL #1 and #2 as "won't fix" (F-15). CodeQL #3 (`py/stack-trace-exposure`) came and was fixed within #14. All 14 Trivy alerts on the image (#7 to #20) were closed as fixed by the scan of the deployed image. Dependabot #1 (`diskcache`, PYSEC-2026-2447) was dismissed. |
| Repository | Private vulnerability reporting and the ruleset "Protect main" are active: pull requests, the core CI and security checks, no force-push, no deletion. |
| Releases | `v2.0.0` at `684a10d`, `v2.1.0` at `6518441`, `v2.2.0` at `c4d1041` |
| Still open | The project-wide roles of the deployer (O-4), and items 21 to 23 |

### After the Qwen release (2026-11-15)

- **Model (item 16).** `v2026.11.14-72d6b37` replaced `v2026.11.13-2b04940` with #53. It is
  a LoRA fine-tune of Qwen2.5-Coder-1.5B-Instruct, trained by Train run 43622001406 from
  `72d6b37` (#44) on 502 rows, with the same 108 evaluation questions.
- **Gates.** Gate 1 on the Kaggle GPU: 0.6716 against 0.5576 for the base Qwen model. Gate 2
  in CI with llama.cpp: 0.6663 against 0.5463 for the TinyLlama fine-tune.
- **Release.** Release run 43696171917 deployed it. `/health` reported
  `"model_version":"v2026.11.14-72d6b37"` and `"uses_adapter":true`.
- **Speed.** About 7.6 tokens per second on Cloud Run (Grafana, mean over an hour).
