#!/usr/bin/env bash
# Runs the Worker without an origin and asks it a question, so that the real backup model on
# Workers AI has to answer. Needs CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID, and takes
# about 30 of the 10,000 free neurons of the day.
set -euo pipefail
: "${CLOUDFLARE_API_TOKEN:?}" "${CLOUDFLARE_ACCOUNT_ID:?}"

mkdir -p ../../web/dist
node ./node_modules/wrangler/bin/wrangler.js dev --port 8787 --var REQUIRE_API_KEY:false \
  > wrangler.log 2>&1 &
# The log of wrangler can name the account, and the logs of this repository are public. So
# only its error lines are shown, without the account's id and addresses.
show_errors() {
  kill %1 2>/dev/null || true
  grep -i error wrangler.log | sed -E "s/$CLOUDFLARE_ACCOUNT_ID/<account>/g; s/[^ ]+@[^ ]+/<address>/g" || true
}
trap show_errors EXIT
timeout 90 bash -c 'until curl -fsS localhost:8787/health; do sleep 1; done'
echo
curl -fsS --max-time 60 localhost:8787/generate -H 'content-type: application/json' \
  -d '{"question": "How do I declare a path parameter?"}' -o answer.json
cat answer.json
echo
jq -e '(.answer | contains("@app.get")) and .usage.completion_tokens > 0 and .uses_adapter == false' answer.json
