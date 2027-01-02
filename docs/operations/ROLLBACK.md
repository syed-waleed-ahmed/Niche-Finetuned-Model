---
description: "How to undo a bad deploy, model, Worker version or secret rotation, fastest way first."
---

# Rollback

For whoever has to undo a change on the live service. Commands expect the
[session setup](RUNBOOK.md#session-setup) of the runbook.

## Choose the mechanism

| What went wrong | Fastest safe way | Takes |
| --- | --- | --- |
| A deploy of Cloud Run: code, image, settings or model | [Send traffic to a previous revision](#cloud-run-send-traffic-to-a-previous-revision) | Seconds, no build |
| The model | The same, then [model rollback](#model-rollback) | Seconds, then a Release |
| The Worker or the web UI | [`wrangler rollback`](#worker-and-web-ui-rollback) to an explicit version | Seconds |
| A secret rotation that broke traffic | [Restore the previous value](#secret-rotation-rollback) | A Release |
| Anything on `main` | [Revert it](#redeploy-an-older-commit-through-release) | A Release |

**Then repair `main`.** The first two ways and `wrangler rollback` do not change it, and the
next merge deploys it again. Revert or fix on `main` before anything else is merged. To stop
deploys until then, run `gh workflow disable release.yml`, and afterwards
`gh workflow enable release.yml`.

## Cloud Run: send traffic to a previous revision

Each revision fixes the image, the model with its hash, and the settings of `service.yaml`.
So this brings back code and model together.

1. List the revisions, newest first. `ACTIVE` marks those that get traffic.

    ```bash
    gcloud run revisions list --service fastapi-assistant --region us-central1 --limit 10
    ```

2. Look at a candidate. The tag of its image is `sha-` and the first 12 characters of the
   commit. Its label `model-version` is the model version with hyphens in place of dots.

    ```bash
    gcloud run revisions describe <revision> --region us-central1 \
      --format='yaml(metadata.labels, metadata.creationTimestamp, spec.containers[0].image)'
    ```

3. Check that its image still exists. Artifact Registry keeps the two newest and deletes
   older ones after a day. A revision without its image cannot start new instances.

    ```bash
    gcloud artifacts docker images list "us-central1-docker.pkg.dev/$CLOUDSDK_CORE_PROJECT/fastapi-assistant/app" --include-tags
    ```

    For an older commit, [run its Release again](#run-an-earlier-release-again). That copies
    the image from GHCR once more.

4. Send all traffic to it, and confirm:

    ```bash
    gcloud run services update-traffic fastapi-assistant --region us-central1 \
      --to-revisions <revision>=100
    gcloud run services describe fastapi-assistant --region us-central1 --format='yaml(status.traffic)'
    ```

5. If the tools at `/mcp` are affected, do the same for the service
   `fastapi-assistant-tools`.
6. [Verify](#verify-after-any-rollback).

- **Secrets do not go back.** A revision reads the newest version of every secret when an
  instance starts.
- **The edge cache stays.** The Worker goes on serving cached answers of the newer revision
  until the next Release ([model rollback](#model-rollback), step 4).
- **The pin stays.** Traffic does not follow a new Release by itself. When the repaired
  version is deployed, return to normal and confirm again as in step 4:

    ```bash
    gcloud run services update-traffic fastapi-assistant --region us-central1 --to-latest
    ```

## Redeploy an older commit through Release

### Revert on `main` (preferred)

`main` then equals what is live.

```bash
git switch main && git pull --ff-only
git switch -c revert/<short-name>
git revert <bad-commit-sha>            # a merge commit needs: git revert -m 1 <sha>
git push -u origin HEAD
gh pr create --fill --base main
```

After the merge, Release builds, scans and deploys Cloud Run, the Worker and the web UI.
Watch it with `gh run list --workflow release.yml --limit 1` and `gh run watch <run-id>`. A
revert that changes only Markdown, `docs/`, `eval/` or `tests/load/` starts no Release.

### Run an earlier Release again

Faster, but `main` still has the bad change, so revert it afterwards.

```bash
gh run list --workflow release.yml --branch main --status success --limit 10
gh run rerun <run-id-of-the-last-good-release>
gh run watch <run-id-of-the-last-good-release>
```

- It deploys the commit of that run: Cloud Run with its model, the Worker and the web UI.
- It uses the secrets and variables of today.
- It builds and scans the image again. If a fixable CVE of level HIGH or CRITICAL has become
  known since, the scan stops it. Use a previous revision then.
- GitHub allows a rerun only for a limited time. For an older commit, revert.
- A Release from another branch fails at the Google login, because only `main` may deploy.

## Model rollback

`model-release.json` names the file, the release tag on the Hugging Face Hub, which is never
moved, and the SHA-256. Restoring the old file therefore brings back the same weights, and
nothing is trained again.

1. **At once:** [send traffic to a revision](#cloud-run-send-traffic-to-a-previous-revision)
   that served the old model, if its image still exists.
2. **On `main`:** bring back the old `model-release.json`. The release before
   `v2026.11.14-72d6b37` is `v2026.11.13-2b04940`, a TinyLlama 1.1B fine-tune. Commit
   `595f758` (pull request #53) replaced it, so take the file from the commit before that:

    ```bash
    git switch main && git pull --ff-only
    git switch -c revert/model
    git checkout 595f758^ -- model-release.json
    git commit -m "Roll back the model to v2026.11.13-2b04940"
    git push -u origin HEAD && gh pr create --fill --base main
    ```

    Leave the files in `eval/` as they are: the questions are newer than that release. For a
    later release whose evaluation used the present questions,
    [revert](#revert-on-main-preferred) its pull request as a whole.

3. **The gate:** the pull request starts the "Model eval gate", which refuses a model that
   is worse than the one on `main`
   ([rules](../architecture/MODEL_PIPELINE.md#gate-2-production-backend-eval)). For
   `v2026.11.13-2b04940` expect that: it scored lower. Going back in spite of it is a
   decision of the owner. Step 1 holds meanwhile.
4. **The edge cache:** the Release after the merge starts an empty cache. After step 1
   alone, the Worker serves cached answers of the newer model for up to a day. To stop that
   sooner, [deploy the Worker by
   hand](RUNBOOK.md#deploy-the-worker-by-hand-emergency-fallback) with the old model version
   in `MODEL_VERSION`.
5. **Verify:** `curl -sS "$EDGE_URL/health"` shows the old `model_version`, and so does
   `assistant_build_info` in the [metrics](RUNBOOK.md#metrics).

## Worker and web UI rollback

The web UI is part of the Worker, so both go back together. The next Release deploys `main`
again.

1. List the deployments with their version ids. Each change of a secret is a deployment too.

    ```bash
    wr deployments list
    wr deployments status          # the version that serves
    wr versions view <version-id>  # a candidate; shows the address of the origin
    ```

2. Roll back. Always give the version id: without it, wrangler chooses one itself, which can
   be the one of a changed secret and not the code that you want.

    ```bash
    wr rollback <version-id> --message "rollback: <reason>"
    ```

3. If wrangler says that secrets have changed since that version, the old version may have
   an old `ORIGIN_SHARED_SECRET`, and every API call would get a 403. After a rotation,
   cancel and go forward instead (step 4). If you confirm, run [check
   4](RUNBOOK.md#checking-the-edge-and-the-origin) at once.
4. To go forward, check out the last good commit and
   [deploy it by hand](RUNBOOK.md#deploy-the-worker-by-hand-emergency-fallback), without the
   `git switch main` line.

After a rollback, `wr secret put` refuses to change a secret until the newest version is
deployed again. Deploy first (step 4), or use `wr versions secret put` and then
`wr versions deploy`.

## Secret rotation rollback

Only when a rotation broke traffic. Never bring back a value that has leaked.

Values in GitHub and in the Worker cannot be read. Secret Manager keeps the old ones until
they are [destroyed](RUNBOOK.md#clean-up-old-secret-manager-versions). The pipe takes the
value from there without showing it:

```bash
gcloud secrets versions list origin-shared-secret          # find the last good version
gcloud secrets versions access <N> --secret origin-shared-secret | gh secret set ORIGIN_SHARED_SECRET
gcloud secrets versions access <N> --secret origin-shared-secret | wr secret put ORIGIN_SHARED_SECRET
gh workflow run release.yml --ref main                      # GitHub -> Secret Manager -> Cloud Run
```

Release sees that GitHub and Secret Manager differ and adds the restored value as the newest
version.

For `api-key` and `metrics-token`, leave out the `wr` line, because the Worker has neither.
With `api-key`, restore `SMOKE_API_KEY` too if it held the same key. With `metrics-token`,
put the value into the scrape job in Grafana Cloud.

## Verify after any rollback

1. Run [all checks](RUNBOOK.md#checking-the-edge-and-the-origin). Check 2 must show the
   expected `model_version`, check 4 must give 200 and check 5 must give 403.
2. Confirm what serves:

    ```bash
    gcloud run services describe fastapi-assistant --region us-central1 --format='yaml(status.traffic)'
    wr deployments status
    ```

3. Watch for 15 minutes. `wr tail --format pretty` shows no new 403 or 5xx, and the
   [query for errors](RUNBOOK.md#cloud-run-logs) finds nothing new.
4. Run the check from outside: `gh workflow run uptime.yml`, then
   `gh run list --workflow uptime.yml --limit 1`.
5. Write into the incident log what was rolled back, to which version and when, and what has
   to follow on `main`.
