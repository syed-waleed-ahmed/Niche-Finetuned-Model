---
description: "What state the system has, what protects it, and how to recover each part or rebuild the whole stack."
---

# Backup and recovery

For whoever has lost something, or wants to be ready for it: what state there is, what
protects it, and how to get it back. Commands expect the [session
setup](RUNBOOK.md#session-setup) of the runbook.

Code, settings and the pinned model are in Git, and running instances keep nothing of value.
What needs care are the secrets and the Neon database.

## State inventory

| State | Main copy | Other copies | If it is lost |
| --- | --- | --- | --- |
| Code, workflows, deploy files, datasets, evaluation reports, dashboard and alert rules | GitHub, `main` | Every clone | [Repository](#repository) |
| Container images | GHCR, tagged `sha-<12>` and `latest` | The two newest in Artifact Registry | Run Release again. A new build has the same pinned Python packages, and the Debian updates of its day |
| Weights of the deployed model | Hugging Face repository and tag in `model-release.json` | GitHub release `weights-<model version>`, which instances try first | [Weights](#model-weights-unavailable-on-the-hugging-face-hub) |
| Adapter and weights of older releases | The owner's Hugging Face repositories, one tag per release | None made by this project | Train again from the data and code in Git |
| Documentation index | Inside the image | | The next image build makes it again |
| `ORIGIN_SHARED_SECRET`, `API_KEY`, `METRICS_TOKEN`, `DATABASE_URL`, `SENTRY_DSN` | GitHub secrets, which nobody can read back | Secret Manager, every version that was not destroyed. Readable | [Secrets](#secrets) |
| `SMOKE_API_KEY`, `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN` | GitHub secrets | None that can be read. Upstash shows its two in its console | [Secrets](#secrets) |
| `CLOUDFLARE_API_TOKEN`, `KAGGLE_API_TOKEN`, `HF_TOKEN` | GitHub secrets | None | Issue a new one at the vendor and set it. Nothing that serves requests needs them |
| Repository variables ([list](../DEPLOYMENT.md#accounts-and-where-each-value-goes)) | GitHub | Your private record of `gh variable list` | Set them again. `bootstrap.sh` prints the four of Google Cloud |
| Google Cloud: registry, accounts, federation, access to secrets, budget | `deploy/gcp/bootstrap.sh` | | Run it again |
| Cloud Run services | `deploy/cloudrun/` | Older revisions | Run Release |
| Edge Worker and web UI | `deploy/cloudflare-worker/`, `web/` | Older versions at Cloudflare | [Worker](#cloudflare-worker-or-account) |
| Neon Postgres: hashes of keys, usage, ratings | Neon | Neon's point-in-time restore, and your exports | [Neon database](#neon-database) |
| Upstash Redis: counters, cached answers, the count of the monthly limit | Upstash | Not needed | Nothing to restore. The count of the month begins again at 0, so watch the [cost](COST_MANAGEMENT.md#watching-spend) until it ends |
| Logs | Cloud Logging, Cloudflare, GitHub Actions, each for a limited time | | Gone. Export what a review needs |
| Metrics | Grafana Cloud | | Gone |

## Recovery targets

These are targets. No restore drill has been run on this deployment, so the real times are
unknown. Replace them with the results of a [drill](#restore-drill).

| Event | Data that may be lost | Time to recover | Depends on |
| --- | --- | --- | --- |
| Bad deploy | None | 15 minutes | [Rollback](ROLLBACK.md) |
| Secret leaked or lost | None | 1 hour, and the time to hand out the new key | `setup_secrets.sh`, Release |
| Weights gone from the Hub | None, while another verified copy exists | No outage while the GitHub release has the copy | A copy that you control |
| Cloudflare account or Worker lost | None | 1 hour. Another account means another address | Git, Secret Manager |
| Google Cloud project lost | None: GitHub has the secrets | 4 hours | Billing account, `bootstrap.sh`, Release |
| Neon data damaged | What came after the restore point | 1 hour | Neon console |
| Upstash lost | Nothing of value | No outage | |
| Everything | Neon data since the last export | 1 working day | [Rebuild](#rebuild-the-whole-stack-from-scratch) |

## Routine protection

| Task | When | How |
| --- | --- | --- |
| Mirror the repository | Weekly, and before a risky change to it | [Repository](#repository) |
| Write down the repository variables | After each change | `gh variable list` into a private file: it contains the project id |
| Keep a verified copy of the weights | With each model release | Download the pinned file, [compare its hash](RUNBOOK.md#deploy-a-new-model-release), store it outside GitHub and Hugging Face |
| Keep old secret versions for one rotation, then destroy them | After each rotation | [Clean up](RUNBOOK.md#clean-up-old-secret-manager-versions) |
| Export the Neon data | On a schedule of the owner's choice | `pg_dump` with the connection string, stored outside Neon |
| Rehearse a restore | Twice a year, and after large changes | [Restore drill](#restore-drill) |

## Recovery procedures

### Repository

```bash
git clone --mirror <repository URL> fastapi-assistant.git        # make a mirror
git -C fastapi-assistant.git remote update                       # refresh it
git -C fastapi-assistant.git push --mirror <new repository URL>  # restore into a new, empty repository
```

If the owner or the name is different afterwards:

1. Set the [variables](../DEPLOYMENT.md#accounts-and-where-each-value-goes) and the
   [secrets](#secrets) again. For `setup_secrets.sh` run `export REPO=<owner>/<name>`,
   because it has a default repository.
2. Let Google Cloud accept the new repository. `bootstrap.sh` leaves an existing provider as
   it is, so change its condition first:

    ```bash
    gcloud iam workload-identity-pools providers update-oidc github --location global \
      --workload-identity-pool github \
      --attribute-condition "assertion.repository == '<owner>/<name>' && assertion.ref == 'refs/heads/main'"
    ```

    Then run `bootstrap.sh` with the new `GITHUB_REPO`
    ([step 2 of the rebuild](#rebuild-the-whole-stack-from-scratch)).

3. Take the access from the old repository: look at the deployer account with
   `gcloud iam service-accounts get-iam-policy`, and remove the principal set of the old
   repository with `gcloud iam service-accounts remove-iam-policy-binding`.

### Model weights unavailable on the Hugging Face Hub

An outage follows only if the copy in the GitHub release is gone too. Then a start logs
`The GGUF mirror failed, using the Hub instead` and `Failed to load model`, and new
revisions never become ready. Instances that run keep serving until Cloud Run stops them.

1. Do not deploy. Every deploy starts new instances.
2. Find a copy whose SHA-256 equals `gguf.sha256` in `model-release.json`: the GitHub
   release `weights-<model version>`, your own copy, or `~/.cache/huggingface/hub` on a
   computer that has run the model. Check it with `sha256sum <file>`.
3. Put it back:
    - **The GitHub release is missing it:** upload it there under the `filename` of
      `model-release.json`. Instances try this address first.

        ```bash
        gh release upload "weights-<model version>" <file> --clobber
        ```

        If the release itself is gone, create it first:

        ```bash
        gh release create "weights-<model version>" --latest=false \
          --title "Model weights <model version>"
        ```

    - **The Hub repository is gone:** upload the file to a repository that the owner
      controls, change `repo_id` and `revision` in `model-release.json`, keep `sha256`, and
      merge.

4. The same `sha256` proves that it is the same model. Never change the hash to fit a file
   that you have not verified.

### Secrets

**One has leaked.** Rotate [that one](RUNBOOK.md#rotate-one-secret) or
[all](RUNBOOK.md#rotate-all-generated-secrets), then
[destroy the old versions](RUNBOOK.md#clean-up-old-secret-manager-versions).

**GitHub has lost them, Secret Manager has them.** Copy them over without showing them. The
service and its clients notice nothing.

```bash
gcloud secrets versions access latest --secret origin-shared-secret | gh secret set ORIGIN_SHARED_SECRET
gcloud secrets versions access latest --secret api-key       | gh secret set API_KEY
gcloud secrets versions access latest --secret api-key       | gh secret set SMOKE_API_KEY
gcloud secrets versions access latest --secret metrics-token | gh secret set METRICS_TOKEN
gcloud secrets versions access latest --secret database-url  | gh secret set DATABASE_URL
gcloud secrets versions access latest --secret sentry-dsn    | gh secret set SENTRY_DSN
```

Take the two Upstash values from its console with
`bash scripts/setup_secrets.sh --storage-only`, and issue new tokens for Cloudflare, Kaggle
and Hugging Face.

**Secret Manager has lost them, GitHub has them.** Create the five secrets and the access to
them. Release alone cannot create a secret. Do not run the script while a Release deploys.

```bash
PROJECT_ID="$CLOUDSDK_CORE_PROJECT" bash deploy/gcp/secret_access.sh
```

Wait two minutes, because new access can need that long and sometimes seven. Then run
Release, which fills the secrets: `gh workflow run release.yml --ref main`.

**Both are lost.** Run `secret_access.sh` as above, then [rotate all generated
secrets](RUNBOOK.md#rotate-all-generated-secrets) and enter the values of Upstash and Neon
when the script asks. Set `SENTRY_DSN` with `gh secret set SENTRY_DSN`.

### Neon database

1. In the Neon console, restore the branch to a moment before the damage. How far back that
   goes depends on the plan.
2. If the connection string is different afterwards: `gh secret set DATABASE_URL`, paste it
   at the prompt, and run Release.
3. Apply the migrations. Those that are applied already are skipped.

    ```bash
    read -rs DATABASE_URL; export DATABASE_URL
    "$PY" -m fastapi_assistant db migrate
    ```

4. **Revoke keys again.** A key that was revoked after the restore point is active again.
   Compare `keys list` with the incident log and use
   [`keys revoke`](RUNBOOK.md#issue-and-revoke-database-keys).
5. `unset DATABASE_URL`.

While the database is away, the static key and callers without a key work on. A database key
that was used recently works for 300 s more (`KEY_CACHE_STALE_S`), any other gets a 503.
Usage records of that time are lost, and ratings are refused.

### Cloudflare Worker or account

In the same account, run Release: `gh workflow run release.yml --ref main`. Its job
`deploy-edge` deploys the Worker from Git and sets its secrets from GitHub. If that job
fails because the Worker is gone, create it with its secret first:

```bash
gcloud secrets versions access latest --secret origin-shared-secret | wr secret put ORIGIN_SHARED_SECRET
```

In a new account:

1. Create an API token from the template "Edit Cloudflare Workers".
2. `gh secret set CLOUDFLARE_API_TOKEN` and paste it at the prompt. Then
   `gh variable set CLOUDFLARE_ACCOUNT_ID --body <account id>`.
3. `wr login`, then create the Worker with the command above, and run Release.
4. The address of the Worker is new: `gh variable set EDGE_URL --body <new URL>`, and tell
   the clients.

### Rebuild the whole stack from scratch

After the loss of the Google Cloud project, or for a second copy. You need:

- a Google Cloud billing account and a Cloudflare account;
- admin rights on the GitHub repository;
- `gcloud`, `gh`, Node 22 and bash (Git Bash on Windows);
- a Python 3.11 virtualenv in `.venv` with the project: `pip install -e ".[postgres]"`.

1. Create a project and link the billing account, in the console or with
   `gcloud projects create <id>` and
   `gcloud billing projects link <id> --billing-account <account>`. Then use it in this
   shell: `export CLOUDSDK_CORE_PROJECT=<id>`.
2. Set up Google Cloud. The script makes the registry, the accounts, the federation for
   `main`, the empty secrets and the budget alert. It can run again without harm, but look
   for a second budget afterwards ([watching spend](COST_MANAGEMENT.md#watching-spend)).

    ```bash
    PROJECT_ID=<id> BILLING_ACCOUNT=<account> GITHUB_REPO=<owner>/<name> REGION=us-central1 \
      bash deploy/gcp/bootstrap.sh
    ```

3. Store the four values that it prints, each with `gh variable set <name> --body <value>`:
   `GCP_PROJECT_ID`, `GCP_REGION`, `GCP_WIF_PROVIDER`, `GCP_DEPLOY_SA`. Set
   `CLOUD_RUN_MAX_INSTANCES` to `1`, and `PUBLIC_DEMO` to `true` for a demo without keys.
4. If Cloudflare is new too, do steps 1 and 2 of
   [Cloudflare Worker or account](#cloudflare-worker-or-account).
5. Only if the GitHub secrets are gone, make new ones. Run `export REPO=<owner>/<name>`
   first if the repository has another name.

    ```bash
    (cd deploy/cloudflare-worker && npm ci)
    gh auth login
    wr login
    bash scripts/setup_secrets.sh
    ```

6. Deploy. The first start downloads the model. The Worker of this run still has an old or
   empty `EDGE_ORIGINS`, which the next steps correct, so its edge smoke test can fail.

    ```bash
    gh workflow run release.yml --ref main
    gh run watch "$(gh run list --workflow release.yml --limit 1 --json databaseId -q '.[0].databaseId')"
    ```

7. Give the edge the address of the origin, and deploy again:

    ```bash
    gh variable set EDGE_ORIGINS --body "$(gcloud run services describe fastapi-assistant --region us-central1 --format='value(status.url)')"
    gh workflow run release.yml --ref main
    ```

8. If the address of the Worker is new, set `EDGE_URL` as above. The Uptime workflow and the
   edge smoke test need it.
9. Run the [session setup](RUNBOOK.md#session-setup) again, then [all
   checks](RUNBOOK.md#checking-the-edge-and-the-origin) and `gh workflow run uptime.yml`.
10. Point the scrape job in Grafana Cloud at the new address and token.
11. Give the clients the new key, and the new address if there is one.

## Restore drill

Use a separate Google Cloud project and another name for the Worker, so that the live
service is not touched.

1. Measure the time of steps 1 to 9 of the [rebuild](#rebuild-the-whole-stack-from-scratch).
2. Measure a rollback of a revision and one of the Worker.
3. Restore a Neon branch to an earlier moment and revoke the keys again.
4. Write the date and the times into [Recovery targets](#recovery-targets).
5. Delete the project and the Worker, so that they cost nothing.
