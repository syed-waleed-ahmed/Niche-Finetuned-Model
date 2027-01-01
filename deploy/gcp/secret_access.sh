#!/usr/bin/env bash
# Who may read and write the service's secrets in Secret Manager. Safe to re-run.
#
#   PROJECT_ID=my-proj bash deploy/gcp/secret_access.sh
#
# Creates the five secrets without a value and grants access on each of them: the
# deployer may read and add versions, the runtime account may read. Neither gets a
# role on the project, so neither can reach another secret of it. A setup in which
# they still have such a role loses it at the end. bootstrap.sh runs this script.
#
# Do not run it while a release is deploying.
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}"
RUN_SA="fastapi-assistant-run@$PROJECT_ID.iam.gserviceaccount.com"
DEPLOY_SA="github-deployer@$PROJECT_ID.iam.gserviceaccount.com"
# The names that release.yml writes and deploy/cloudrun/service.yaml reads.
SECRETS=(origin-shared-secret api-key metrics-token database-url sentry-dsn)
# IAM changes usually work within two minutes, but can take seven.
WAIT_SECONDS=${WAIT_SECONDS:-420}

grant() { # secret, account, role
  gcloud secrets add-iam-policy-binding "$1" --project "$PROJECT_ID" --condition=None --quiet \
    --member "serviceAccount:$2" --role "$3" >/dev/null
}

has_project_role() { # account, role
  [ -n "$(gcloud projects get-iam-policy "$PROJECT_ID" --flatten='bindings[].members' \
    --filter="bindings.role=$2 AND bindings.members=serviceAccount:$1" \
    --format='value(bindings.role)')" ]
}

for secret in "${SECRETS[@]}"; do
  gcloud secrets describe "$secret" --project "$PROJECT_ID" >/dev/null 2>&1 ||
    gcloud secrets create "$secret" --project "$PROJECT_ID" --replication-policy automatic
  grant "$secret" "$DEPLOY_SA" roles/secretmanager.secretAccessor
  grant "$secret" "$DEPLOY_SA" roles/secretmanager.secretVersionAdder
  grant "$secret" "$RUN_SA" roles/secretmanager.secretAccessor
  echo "$secret: access granted"
done

project_roles=()
for binding in "$DEPLOY_SA roles/secretmanager.admin" "$RUN_SA roles/secretmanager.secretAccessor"; do
  read -r account role <<<"$binding"
  if has_project_role "$account" "$role"; then project_roles+=("$binding"); fi
done

if [ "${#project_roles[@]}" -gt 0 ]; then
  echo "Waiting $WAIT_SECONDS seconds for the new access before the project roles go"
  sleep "$WAIT_SECONDS"
  for binding in "${project_roles[@]}"; do
    read -r account role <<<"$binding"
    gcloud projects remove-iam-policy-binding "$PROJECT_ID" --condition=None --quiet \
      --member "serviceAccount:$account" --role "$role" >/dev/null
    echo "removed from the project: $role of $account"
  done
fi
echo "Done: both accounts reach only ${#SECRETS[@]} secrets"
