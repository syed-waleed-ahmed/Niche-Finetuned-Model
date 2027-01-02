---
description: "Which parts of the system are live, how each is configured, and what is prepared but not deployed."
---

# Implementation status

Which parts of this repository run in the live deployment, as of 2027-01-02. Use it to tell
what is deployed from what is only configured here. Every merge to `main` that changes the
service is deployed, so the live service can be ahead of the last
[release](../CHANGELOG.md).

## Live

### Serving

| Part | State |
| --- | --- |
| Edge Worker and web UI | https://fastapi-assistant-edge.fastapi-assistant-edge.workers.dev |
| Origin | Cloud Run service `fastapi-assistant` in `us-central1`. At most one instance, none when idle |
| Model | `v2026.11.14-72d6b37`, pinned by tag and SHA-256 in `model-release.json` ([model card](../MODEL_CARD.md), [speed](audit/PERFORMANCE_BASELINE.md#the-deployed-model)) |
| Answer check and scope check | On for every answer ([API](API.md#answer-check)) |
| Documentation search | On request (`use_retrieval`), because [no gain is proven](EVALUATION.md#documentation-in-the-prompt) for this model |
| Tools for coding agents | `/mcp`, in the Cloud Run service `fastapi-assistant-tools`, which has no model |
| Backup model | Qwen2.5-Coder-32B on Workers AI answers callers without a key while the origin is away or the monthly limit is used up ([ADR-011](architecture/DECISIONS.md#adr-011-let-another-model-answer-while-the-origin-is-away)) |
| Documentation site | https://syed-waleed-ahmed.github.io/Niche-Finetuned-Model/ |

### Access and limits

| Part | State |
| --- | --- |
| Access | Public demo: callers without a key are served, a wrong key is refused. The origin accepts only requests of the edge |
| Keys per user, usage, ratings | Neon Postgres |
| Rate limits and answer cache | Upstash Redis, shared by all locations of the edge ([limits](API.md#rate-limits)) |
| Monthly limit | The edge stops asking Cloud Run after 60,000 seconds of work in a month ([ADR-012](architecture/DECISIONS.md#adr-012-limit-the-month-at-the-edge-by-the-time-the-origins-work)) |

### Operation

| Part | State |
| --- | --- |
| Deployment | The Release workflow, with every merge to `main` that changes the service |
| Metrics and alerts | Grafana Cloud scrapes `/metrics` every minute. The dashboard and the 7 alert rules of `deploy/grafana/` are loaded and send emails |
| Error reports | Sentry, for both Cloud Run services, without anything that came with the request |
| Uptime check | The edge asks both services and Redis every 5 minutes, and Sentry sends an email after two failures in a row. A workflow asks for a short answer every 4 hours ([runbook](operations/RUNBOOK.md#the-uptime-check)) |
| Protection of `main` | A ruleset requires a pull request and the CI and security checks, and forbids force pushes and deletion |
| Vulnerability reports | Private reporting is on. Two CodeQL alerts and two Dependabot alerts are dismissed with a [reason](../SECURITY.md#accepted-risks) |

## Prepared, not deployed

| Part | What it needs |
| --- | --- |
| Backup origin with the same model on a VM ([`deploy/vm/`](../deploy/vm/)) | A small virtual machine |
| Backup origin as a Hugging Face Space ([`deploy/hf-space/`](../deploy/hf-space/)) | A paid plan: the free quota allows about 8 answers a day |

The service works without them.
