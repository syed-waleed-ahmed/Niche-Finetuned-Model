# Implementation status

What runs in the live deployment and what is optional. Last updated 2026-12-29. Every merge to
`main` that changes the service is deployed, so the live service is ahead of the last release,
2.5.0: the [changelog](../CHANGELOG.md) lists the difference under Unreleased.

## What is live

| Component | State |
|---|---|
| Edge Worker and web UI | Live at https://fastapi-assistant-edge.fastapi-assistant-edge.workers.dev (the UI as rebuilt in #146), deployed by the Release workflow from `main` (`deploy-edge`), followed by a k6 smoke test through the edge (`smoke-edge`) |
| Documentation website | Live at https://syed-waleed-ahmed.github.io/Niche-Finetuned-Model/, deployed by the Docs workflow from `main` |
| Origin | Cloud Run `fastapi-assistant` in us-central1, deployed by the Release workflow from `main`, `maxScale: 1` (`CLOUD_RUN_MAX_INSTANCES=1`, to bound the cost of keyless traffic), scale to zero |
| Model | The fine-tuned release `v2026.11.14-72d6b37` (`finetuned: true`): a LoRA fine-tune of Qwen2.5-Coder-1.5B-Instruct as a Q4_K_M GGUF (986,048,160 bytes), pinned to its Hub tag and SHA-256. Live since 2026-11-15, deployed by Release run 43696171917 after #53; `/health` reports `"model_version":"v2026.11.14-72d6b37"` and `"uses_adapter":true`. It replaced `v2026.11.13-2b04940` (a TinyLlama-1.1B-Chat fine-tune, deployed from #33), which scored lower in the production eval ([scores](../MODEL_CARD.md#results-deployed-model)). On Cloud Run it generates about 7.6 tokens/s. Its answers are better but still often wrong ([MODEL_CARD.md](../MODEL_CARD.md)) |
| Checks around an answer | Live: the code of every answer is compared with the installed libraries (`api_check`), and the web UI shows what does not exist (#163, #165). Questions that clearly have nothing to do with FastAPI get a fixed reply without the model (#166) |
| Documentation search | Live, by words and by meaning, over the documentation of the installed FastAPI. Only on request (`use_retrieval`), because the current model [gains little from it](../MODEL_CARD.md#limits-of-documentation-with-this-model) |
| Access | Public demo (`PUBLIC_DEMO=true`): requests without a key are served, 10 per minute per IP at the edge; `/health` reports `"access": "public"`. A wrong key is still rejected. The static owner API key (Secret Manager) still works, and the origin is locked to the edge with a shared secret |
| Uptime probe | GitHub Actions through the edge (`EDGE_URL` is set): `/health`, plus the authenticated `/v1/models` and a short generation. Scheduled every 10 minutes, but GitHub skips most scheduled runs: 82 ran in the 30 days to 2026-12-22, 1 to 6 a day |
| Branch protection | "Protect main" ruleset: pull requests and the core CI and security checks required, no force-push or deletion |
| Rate limiting | Live and shared across isolates through Upstash Redis (20 per minute per key, 10 per IP for anonymous calls). A per-isolate counter takes over if Upstash fails (`rl_scope: "local"`) |
| Answer cache | Live (Upstash): an identical deterministic request is answered from the edge. Complete streamed answers are cached too, requests with a `temperature` above 0 are not, and every deployed commit starts an empty cache |
| Per-user keys, usage, feedback storage | Live (Neon Postgres, database `fastapi_assistant`): migrations applied; the CI smoke-test key is a database key |
| Dashboards and alert rules | Live: A Grafana Cloud Metrics Endpoint job scrapes the Cloud Run `/metrics` every minute with `METRICS_TOKEN`; the dashboard (`deploy/grafana/dashboard.json`) and the 7 rules in `deploy/grafana/alerts.yaml` are loaded in the stack as Grafana-managed rules, routed to an email contact point (a test notification was delivered) |
| Error tracking | Off (no Sentry DSN) |
| Backup origins | Not deployed (Hugging Face Space and VM configurations exist) |
| Code scanning and reporting | CodeQL alerts #1 and #2 dismissed as "won't fix" (intended behaviour, F-15); #3 fixed in #14. The 14 Trivy image alerts (#7 to #20) are closed as fixed by the scan of the deployed image. Dependabot alert #1 (`diskcache`) dismissed. Private vulnerability reporting is enabled. |

## Optional, owner's choice

Each item needs an account or a decision that only the repository owner can make.
None of them is required for the service to work.

| Item | Why blocked | What to do |
|---|---|---|
| Error tracking | Needs a Sentry project | Set the `SENTRY_DSN` secret |
| Backup origin (F-11) | Needs a Hugging Face Space or a VM | See `deploy/hf-space/` or `deploy/vm/` |
