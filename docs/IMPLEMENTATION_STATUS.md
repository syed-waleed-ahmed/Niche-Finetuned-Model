# Implementation status

What runs in the live deployment and what is optional. Last updated 2027-01-02. Every merge to
`main` that changes the service is deployed, so the live service can be ahead of the last
release, 2.6.1: the [changelog](../CHANGELOG.md) lists the difference under Unreleased.

## What is live

| Component | State |
|---|---|
| Edge Worker and web UI | Live at https://fastapi-assistant-edge.fastapi-assistant-edge.workers.dev, deployed by the Release workflow from `main` (`deploy-edge`), followed by a k6 smoke test through the edge (`smoke-edge`) |
| Documentation website | Live at https://syed-waleed-ahmed.github.io/Niche-Finetuned-Model/, deployed by the Docs workflow from `main` |
| Origin | Cloud Run `fastapi-assistant` in us-central1, deployed by the Release workflow from `main`, `maxScale: 1` (`CLOUD_RUN_MAX_INSTANCES=1`, to bound the cost of keyless traffic), scale to zero |
| Model | The fine-tuned release `v2026.11.14-72d6b37` (`finetuned: true`): a LoRA fine-tune of Qwen2.5-Coder-1.5B-Instruct as a Q4_K_M GGUF (986,048,160 bytes), pinned to its Hub tag and SHA-256. Live since 2026-11-15; `/health` reports `"model_version":"v2026.11.14-72d6b37"` and `"uses_adapter":true`. On Cloud Run it generates 8 to 15 tokens/s ([measured](audit/PERFORMANCE_BASELINE.md#the-deployed-model)). Its answers are often wrong ([scores](../MODEL_CARD.md#results-deployed-model)) |
| Checks around an answer | Live: the code of every answer is compared with the installed libraries (`api_check`), and the web UI shows what does not exist. Questions that clearly have nothing to do with FastAPI get a fixed reply without the model |
| Documentation search | Live, by words and by meaning, over the documentation of the installed FastAPI. Only on request (`use_retrieval`), because the current model [gains little from it](../MODEL_CARD.md#limits-of-documentation-with-this-model) |
| Tools for coding agents | Live at `/mcp` (`MCP_ENABLED=true`): the documentation search and the API check over the Model Context Protocol, 60 calls per minute per key or IP. They run in a Cloud Run service of their own, without the model (`fastapi-assistant-tools`) |
| Access | Public demo (`PUBLIC_DEMO=true`): requests without a key are served, 10 per minute per IP at the edge; `/health` reports `"access": "public"`. A wrong key is still rejected. The static owner API key (Secret Manager) still works, and the origin is locked to the edge with a shared secret |
| Uptime check | The edge Worker asks both Cloud Run services and Redis every 5 minutes and reports to a cron monitor in Sentry, which emails the owner after two failures in a row. Every 4 hours a GitHub workflow asks for a short answer through the edge |
| Branch protection | "Protect main" ruleset: pull requests and the core CI and security checks required, no force-push or deletion |
| Rate limiting | Live and shared across isolates through Upstash Redis (20 per minute per key, 10 per IP for anonymous calls). A per-isolate counter takes over if Upstash fails (`rl_scope: "local"`) |
| Answer cache | Live (Upstash): an identical deterministic request is answered from the edge. Complete streamed answers are cached too, requests with a `temperature` above 0 are not, and every deployed commit starts an empty cache |
| Per-user keys, usage, feedback storage | Live (Neon Postgres, database `fastapi_assistant`): migrations applied; the CI smoke-test key is a database key |
| Dashboards and alert rules | Live: A Grafana Cloud Metrics Endpoint job scrapes the Cloud Run `/metrics` every minute with `METRICS_TOKEN`; the dashboard (`deploy/grafana/dashboard.json`) and the 7 rules in `deploy/grafana/alerts.yaml` are loaded in the stack as Grafana-managed rules, routed to an email contact point (a test notification was delivered) |
| Error tracking | Live (Sentry, both Cloud Run services): what the service logs as an error, without anything that came with the request |
| Monthly limit | The edge stops asking Cloud Run after 60,000 s of work in a month, two thirds of what is free ([ADR-012](architecture/DECISIONS.md#adr-012-limit-the-month-at-the-edge-by-the-time-the-origins-work)) |
| Backup model | Qwen2.5-Coder-32B on Workers AI answers callers without a key while the origin cannot be reached ([ADR-011](architecture/DECISIONS.md#adr-011-let-another-model-answer-while-the-origin-is-away)) |
| Backup origins | Not deployed (Hugging Face Space and VM configurations exist) |
| Code scanning and reporting | CodeQL alerts #1 and #2 are dismissed as "won't fix" (intended behaviour, F-15), and Dependabot alert #1 (`diskcache`) because the code it is about is never reached ([reason](security/SECURITY_AUDIT.md#accepted-advisory-diskcache-pysec-2026-2447)). Private vulnerability reporting is enabled |

## Optional, owner's choice

Each item needs an account or a decision that only the repository owner can make.
None of them is required for the service to work.

| Item | Why blocked | What to do |
|---|---|---|
| Backup origin (F-11) | Needs a VM, or a Hugging Face Space on a paid plan | See `deploy/vm/` or `deploy/hf-space/` |
