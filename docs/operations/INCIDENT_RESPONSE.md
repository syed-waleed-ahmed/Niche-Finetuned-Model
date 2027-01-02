---
description: "What to do when the live service fails: first steps, symptoms with cause and action, containment switches, communication and the review."
---

# Incident response

For whoever handles an outage, an abuse or a leak. Commands expect the
[session setup](RUNBOOK.md#session-setup) of the runbook.

The project has one maintainer and no on-call rotation. The incident lead is the repository
owner, or whoever has the access to Google Cloud, Cloudflare and GitHub that the action
needs. Alerts come [by email only](RUNBOOK.md#alerts).

## Severity levels

| Level | Meaning | Examples | Response |
| --- | --- | --- | --- |
| SEV1 | Nobody can use the API, a secret is exposed, or the cost rises without an end in sight | Every call with a key fails, the edge is down, a key or the origin secret has leaked, budget alert at 100% | Start now. Contain first, investigate later |
| SEV2 | Some requests fail or are slow, or one feature is broken | Bursts of 429, 503 or 504, streaming broken while other calls work, the uptime check fails now and then | Start within hours. Roll back if a recent change fits |
| SEV3 | Little or no effect on users | A new advisory for a dependency, one failed scheduled workflow, single 500s, budget alert at 50% with a known cause | Open an issue |

Raise the level if the effect grows, or if the cause is unknown after 15 minutes. Treat
every suspected leak as SEV1 until it is ruled out.

## First 15 minutes

1. **Write a log.** Start time in UTC, what you see, what you do. Keep it private if
   security is involved.
2. **See what is broken.** Run checks 2 to 7 of the
   [runbook](RUNBOOK.md#checking-the-edge-and-the-origin):

    | Result | What is broken |
    | --- | --- |
    | No answer, or an error page of Cloudflare | The edge |
    | `/health` has the status `backup`, or is a 502, 503 or 504 | The origin. Callers without a key may get answers of the backup model, callers with a key get errors |
    | `/health` is 200, calls with a valid key get 403 | The origin secret differs between edge and origin |
    | `/health` is 200, calls with a valid key get 401 | The API key |
    | `/health` is 200, calls get 5xx | The generation, the queue or the database |
    | Only check 7 fails, or says `origin-0` | The tools service |

3. **See what changed.** Most incidents follow a change:

    ```bash
    gh run list --workflow release.yml --limit 5     # deploys and secret syncs
    git fetch && git log origin/main --oneline -5
    wr deployments list                              # Worker deploys, rollbacks, secret changes
    gcloud run revisions list --service fastapi-assistant --region us-central1 --limit 5
    gcloud secrets versions list origin-shared-secret --limit 3
    gcloud secrets versions list api-key --limit 3
    ```

    Did somebody run `scripts/setup_secrets.sh`? It changes the Worker at once, and the
    origin only with the next Release.

4. **Read the logs of one failed request.** Take its `x-request-id`:
    - Worker: `wr tail --format json --search <id>`, or the Cloudflare dashboard for a past
      one. Look at `status`, `upstream_failures`, `upstream_normalized`, `over_monthly_limit`
      and `origin_index`;
    - origin: [Cloud Run logs](RUNBOOK.md#cloud-run-logs). Look at `exc_info`.
5. **Find the symptom** in the [tables below](#symptoms-causes-and-actions).
6. **Contain it:**
    - a recent change fits the start time: [roll it back](ROLLBACK.md) and debug later;
    - abuse or cost: use a [containment switch](#containment-switches);
    - a leak: rotate [that secret](RUNBOOK.md#rotate-one-secret) or
      [all of them](RUNBOOK.md#rotate-all-generated-secrets).
7. **Decide after 15 minutes** and write it down: contained and watching, rollback running,
   or blocked because only the owner can act.

## Symptoms, causes and actions

First find out who wrote the error:

| Error | Written by |
| --- | --- |
| `{"error": {"message", "type"}}` without `code` | The edge. With `"upstream_normalized": true` in its log, it replaced an error page of Cloud Run |
| `{"detail": ...}`, or under `/v1` `{"error": {..., "code"}}` | The service |
| A 403 or 404 that is not JSON | Google, before an instance was reached |
| An answer with `X-Served-By: backup` | The backup model. The origin is the problem |

On the public demo, callers without a key get the backup model in place of most errors about
an unreachable origin. Test with a key.

### Errors of the edge

| Error | Likely cause | Action |
| --- | --- | --- |
| 401 `authentication_error`, "Missing API key" | The client sends neither `X-API-Key` nor `Authorization: Bearer`. If everybody gets it on the public demo, the Worker runs with `REQUIRE_API_KEY=true` | Correct the client. For the demo, run Release, or [deploy the Worker by hand](RUNBOOK.md#deploy-the-worker-by-hand-emergency-fallback) with all variables |
| 413 `request_too_large` | The body is over 64 KiB (`MAX_REQUEST_BYTES`). A legitimate request is far smaller | None |
| 429 `rate_limited` | The caller is over [its limit](../API.md#rate-limits). With `rl_scope: "local"`, Upstash fails and each isolate counts alone | Ask the caller to wait for `Retry-After`. If the key has leaked, rotate or revoke it. For a real need, raise the limit in `wrangler.toml` and merge |
| 502 "No origin configured" | `ORIGINS` of the Worker is empty: a deploy by hand without it, or a Release while the variable `EDGE_ORIGINS` was empty | [Roll the Worker back](ROLLBACK.md#worker-and-web-ui-rollback). Then set `EDGE_ORIGINS` and run Release |
| 502 "No origin available" | The network cannot reach Cloud Run: the service was deleted, its address has changed, or Google has an incident | `gcloud run services describe fastapi-assistant --region us-central1`. With a new address, set `EDGE_ORIGINS` and run Release |
| 502 or 503 `upstream_unavailable`, `upstream_normalized: true` | Cloud Run could not start an instance: a broken revision, a failed start, a quota | [Model does not load](#model-does-not-load). If a deploy caused it, [roll back the revision](ROLLBACK.md#cloud-run-send-traffic-to-a-previous-revision) |
| 429 `overloaded`, `upstream_normalized: true` | Another answer is being written, and Cloud Run let the request wait too long ([capacity](#capacity)) | None for a burst: clients try again after `Retry-After` |
| 504 `upstream_timeout` | No answer within 150 s | [Timeouts](#timeouts-and-cold-starts) |
| 503 `monthly_limit` | Cloud Run has worked `ORIGIN_SECONDS_PER_MONTH` this month. `over_monthly_limit` is `true` in the log | [Monthly limit](#monthly-limit) |
| 500 `edge_error` | An exception in the Worker, in `error` of its log | If it began with a deploy, [roll the Worker back](ROLLBACK.md#worker-and-web-ui-rollback) |

### Errors of the service

| Error | Likely cause | Action |
| --- | --- | --- |
| 401 "Invalid API key" | The key is not the current one: it was rotated, or a database key was revoked | Give the caller the current key over a private channel. If the rotation was a mistake, [undo it](ROLLBACK.md#secret-rotation-rollback) |
| 403 "Direct origin access is not allowed" | The edge sends another origin secret than the origin expects | [Origin secret differs](#origin-secret-differs) |
| 400 `context_length_exceeded` | The prompt does not fit into the 2,048 tokens of the model with room for an answer | None. In a surge, find the client |
| 429 "Server is at capacity" | One generation runs and three requests wait, or the wait would be longer than 60 s | [Capacity](#capacity) |
| 503 "Timed out waiting for capacity" | The request waited 60 s (`QUEUE_TIMEOUT_S`) | [Capacity](#capacity) |
| 503 "Model not ready" | The model is loading, or its load failed (`load_state` in `/health`) | Loading: wait. Failed: [Model does not load](#model-does-not-load) |
| 503 "API keys cannot be checked right now" or "The rating could not be stored right now", type `store_unavailable` under `/v1` | Postgres cannot be reached: an outage at Neon, a suspended project, a changed password | Check the Neon console and `exc_info`. The static key and callers without a key work on. Recently used database keys work for 300 s more |
| 500 "Generation failed", or an error event in a stream | An error of llama.cpp | Read `exc_info`. If it began with a deploy, [roll back the revision](ROLLBACK.md#cloud-run-send-traffic-to-a-previous-revision) |
| `/mcp`: "The server is busy" | Two tool calls run, and this one waited 5 s | None for a burst |

### Other signs

| Sign | Likely cause | Action |
| --- | --- | --- |
| Answers have `X-Served-By: backup` | The origin cannot be reached, or the month is used up | Find the cause with a call that has a key. The backup needs nothing from you |
| `backup: "failed"` in the Worker's log | The daily allowance of Workers AI is used up, or the model failed (`backup_error`) | Repair the origin. The [allowance](COST_MANAGEMENT.md#free-allowances) starts again at 00:00 UTC |
| `/mcp` answers with `X-Served-By: origin-0` | The tools service does not answer. Calls wait while the origin writes an answer | Check its revisions and logs under the name `fastapi-assistant-tools`. Roll it back or run Release |
| Sentry opens an issue for `edge-uptime` | Two [uptime checks](RUNBOOK.md#the-uptime-check) in a row failed, or none came | Read `failures` in the Worker's log. If no checks come, the Worker or its cron trigger does not run |
| The Uptime workflow fails at its generation only | The model writes nothing, or the month is used up | Run check 4 |
| `redis_error` in the Worker's log, no cache hits | Upstash fails, its quota is used up, or the token is wrong (`HTTP 401`) | Check the Upstash console. Meanwhile there is no cache, and the monthly limit does not count. For a new token run `bash scripts/setup_secrets.sh --storage-only`, then Release |
| `/health` is slow, everything else works | An answer is being written | None |
| A budget alert, or billing that you do not expect | See [When a budget alert fires](COST_MANAGEMENT.md#when-a-budget-alert-fires) | Contain first if it still rises |

### Origin secret differs

`/health` stays green and the uptime check reports `origin-0 /v1/models: HTTP 403`.

| Cause | Action |
| --- | --- |
| The Worker has a new secret, and no Release has brought it to Cloud Run (or it failed earlier) | `gh workflow run release.yml --ref main` |
| The Worker was rolled back to a version from before a rotation | Put the current value on the Worker with the command below. If wrangler refuses because the latest version is not deployed, [deploy the Worker by hand](RUNBOOK.md#deploy-the-worker-by-hand-emergency-fallback) first |
| Release deployed Cloud Run, and its `deploy-edge` job failed | Repair that job and run Release again. It sets the value on the Worker |

```bash
gcloud secrets versions access latest --secret origin-shared-secret | wr secret put ORIGIN_SHARED_SECRET
```

Then run check 4.

### Timeouts and cold starts

A new instance downloads 1 GB, verifies it and loads it. The first request after a pause
therefore takes tens of seconds. The uptime check usually keeps an instance running, but
Cloud Run may stop an idle one at any time.

The origin can wait 60 s in its queue and generate for 60 s, which fits into the 150 s of
the edge. So a 504 means one of these:

1. An instance is still starting. The [log](RUNBOOK.md#cloud-run-logs) shows `Fetching ...`
   without `Model ready ...`. Wait for `/ready`.
2. The origin hangs. Look for the request id in its log. If nothing moves, [send traffic to
   the previous revision](ROLLBACK.md#cloud-run-send-traffic-to-a-previous-revision).
3. Somebody has changed a timeout. `QUEUE_TIMEOUT_S` plus `GENERATION_TIMEOUT_S`
   (`service.yaml`) must stay below `ORIGIN_TIMEOUT_MS` (`wrangler.toml`).

Ways to avoid cold starts [cost money](COST_MANAGEMENT.md#changes-that-cost-money).

### Model does not load

The log has `Failed to load model (llamacpp backend)` with the cause in `exc_info`. An
instance that never becomes ready gets no traffic, so clients mostly see
`upstream_unavailable` or a 504.

| Cause in the log | Action |
| --- | --- |
| A download error, or `Rate limited. Waiting N s` after `The GGUF mirror failed` | The copy in the GitHub release is missing or out of reach, and the Hub limits downloads. Check that `gh release view "weights-<model version>"` lists the file, then run Release, whose job "Mirror the weights" makes the copy. If the Hub has lost the file too: [weights unavailable](BACKUP_AND_RECOVERY.md#model-weights-unavailable-on-the-hugging-face-hub) |
| `Checksum mismatch for <file>: expected sha256 <a>, got <b>` | See below |
| Out of memory | The file lives in the memory of the instance: 4 GiB in `service.yaml`, for a model of 1 GB. [Roll back the model](ROLLBACK.md#model-rollback) or raise the limit |

Every call of `/ready` tries a failed load again, so a short fault of the network repairs
itself.

**Checksum mismatch.** Never remove or change `sha256` to get a deploy through. Compute the
hash of the pinned file ([how](RUNBOOK.md#deploy-a-new-model-release)):

- it equals `gguf.sha256` in `model-release.json`: the download was damaged. Run Release
  again;
- it differs because the release file has a wrong hash, name or revision: correct it in a
  pull request;
- it differs from a hash that was reviewed: somebody has replaced the file. Treat it as
  SEV1, leave the old revision running, do not deploy, and compare with the SHA-256 that
  Hugging Face shows for that file at that revision.

### Monthly limit

Cloud Run has answered questions and tool calls for 60,000 s this month. Until the next one
begins at midnight Pacific Time, the backup model answers callers without a key, others get
the 503, and cached answers still work ([the hard
limits](COST_MANAGEMENT.md#the-hard-limits)).

1. Find out from the Worker's log whether one caller (`rl_key_id`) or many used the time.
2. Cut off an abuser.
3. To go on this month, raise `ORIGIN_SECONDS_PER_MONTH` in `wrangler.toml` and merge.
   Beyond 90,000 s in all Google bills, so this is a decision of the owner.

Until then, every Release fails at its edge smoke test. Everything is deployed by that
point.

### Capacity

An instance writes one answer at a time, and the demo has one instance. While it writes,
Cloud Run sends it no further request. The next one waits in front of it and gets a plain
429 from Cloud Run if that takes too long
([ADR-003](../architecture/DECISIONS.md#adr-003-cloud-run-with-request-based-billing-and-a-maxscale-cap-as-the-primary-origin)).
The queue of the service itself, with its exact `Retry-After`, matters only in the first
seconds of an answer.

Single bursts need no action. If refusals last, look for one caller that takes everything,
then decide with the owner about [more
capacity](COST_MANAGEMENT.md#changes-that-cost-money). How many users the service can take
has not been measured.

### A Release fails

Until the step that deploys, the previous revision and the previous Worker keep serving.

| Where it stops | Action |
| --- | --- |
| "Block on fixable high and critical CVEs" | Update the package that Trivy names |
| `GitHub secret for <name> is missing` | Set that one secret ([rotate one secret](RUNBOOK.md#rotate-one-secret)) |
| `No access to the secret <name>` | Run the command below while no Release runs, wait a few minutes, run Release again |
| The Google login, on a branch | Only `main` may deploy |
| "Deploy Cloud Run", `failed the configured startup probe checks` | [Model does not load](#model-does-not-load). Traffic stays on the previous revision |
| "Edge smoke test (k6)" | Cloud Run and the Worker are already deployed. Run the checks, and [roll back](ROLLBACK.md) if they fail |

```bash
PROJECT_ID="$CLOUDSDK_CORE_PROJECT" bash deploy/gcp/secret_access.sh
```

"The backup model answers" and "Warm the answer cache" may fail without an effect on the
release.

## Containment switches

For a cause that is still unknown while cost or abuse grows. All of them can be undone.

### Stop all traffic to Cloud Run

```bash
gh workflow disable release.yml     # a deploy would add the binding again
for service in fastapi-assistant fastapi-assistant-tools; do
  gcloud run services remove-iam-policy-binding "$service" --region us-central1 \
    --member allUsers --role roles/run.invoker
done
```

If a Release is running (`gh run list --workflow release.yml --limit 3`), stop it with
`gh run cancel <run-id>`, or it opens the services again.

Google then refuses every request with a 403 before an instance starts, so nothing is billed
for it. The web UI stays up. On the public demo the backup model answers callers without a
key. Callers with a key, `/mcp` and `/ready` get the 403, and the uptime check reports it.

Undo:

```bash
for service in fastapi-assistant fastapi-assistant-tools; do
  gcloud run services add-iam-policy-binding "$service" --region us-central1 \
    --member allUsers --role roles/run.invoker
done
gh workflow enable release.yml
```

### Close the public demo

```bash
gh variable set PUBLIC_DEMO --body false
gh workflow run release.yml --ref main
```

From the end of that Release, the edge answers 401 to callers without a key, and the backup
model is off. To do it at once, [deploy the Worker by
hand](RUNBOOK.md#deploy-the-worker-by-hand-emergency-fallback) after setting the variable.
Undo it with `--body true` and a Release.

### Cap at one instance

```bash
gh variable set CLOUD_RUN_MAX_INSTANCES --body 1
gcloud run services update fastapi-assistant --region us-central1 --max-instances 1
```

The live demo runs with 1 already.

### Throttle at the edge

Lower one of these in `deploy/cloudflare-worker/wrangler.toml` and merge. If Release cannot
run, [deploy the Worker by hand](RUNBOOK.md#deploy-the-worker-by-hand-emergency-fallback).

| Variable | Limits |
| --- | --- |
| `RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_PER_MINUTE_ANON`, `RATE_LIMIT_PER_MINUTE_MCP` | Requests per caller |
| `ORIGIN_SECONDS_PER_MONTH` | The work of Cloud Run in this month. Do not set `0`: that turns the limit off |

### Cut off a leaked key

Static key: [rotate `API_KEY`](RUNBOOK.md#rotate-one-secret). Database key:
[`keys revoke`](RUNBOOK.md#issue-and-revoke-database-keys).

## Communication

- Tell the people who have an API key and those who rely on the demo. There is no status
  page. For an outage of more than an hour, open a GitHub issue and pin it.
- Keep a security incident private until the fix is deployed, and follow the
  [security policy](../../SECURITY.md).
- Never write secret values, the address of the Cloud Run service or the project id into
  issues, chats or commit messages.
- Write when it starts, when the cause is known, when it is contained and when it is over.
  For a SEV1 at least once an hour.

```text
[SEV<n>] <short title> - <investigating | identified | mitigated | resolved>
Started: <YYYY-MM-DD HH:MM UTC>   Updated: <HH:MM UTC>
Impact: <who or what is affected, e.g. "all /generate calls return 403">
Cause (if known): <one line>
Action taken / next step: <one line>
Next update by: <HH:MM UTC>
```

## Review

Write one within a week after every SEV1 and SEV2. It is blameless: it records what the
system and the process allowed, not who made a mistake. Keep it with the issue, or in
private for a security incident. Bring what it teaches into the runbook, this page and the
alert rules.

```markdown
# Incident review: <title>

- Severity: SEV<n>
- Start / detection / mitigation / resolution (UTC): <times>
- Detected by: <uptime check | budget alert | user report | operator>
- Duration of user impact: <minutes>

## Summary
<Two or three sentences: what happened and what users saw.>

## Timeline
| Time (UTC) | Event |
|---|---|

## Root cause
<The technical cause, and the condition that let it reach production.>

## What went well / what did not

## Detection gap
<Why it was not caught earlier. Example: the uptime check does not cover streaming.>

## Actions
| Action | Owner | Type (prevent / detect / mitigate) | Due | Issue |
|---|---|---|---|---|

## Evidence
<Request ids, log queries, workflow run ids. No secret values.>
```
