/**
 * Asks the example questions of the empty chat through the edge, so that its answer cache
 * has them before the first visitor clicks one. Release runs it after a deployment, which
 * starts with an empty cache.
 *
 *   EDGE_URL=https://... [API_KEY=...] node scripts/warm-cache.ts
 *
 * The cache is keyed on the request body, so the bodies come from the code that the page
 * itself uses. One question at a time: the service generates one answer at a time.
 */
import { DEFAULT_ANSWER_SETTINGS, endpointPath, generateRequest } from "../src/api/requests.ts";
import { EXAMPLES } from "../src/examples.ts";

const edge = process.env.EDGE_URL?.replace(/\/+$/, "");
if (!edge) throw new Error("EDGE_URL is not set");
const key = process.env.API_KEY;
const url = edge + endpointPath(DEFAULT_ANSWER_SETTINGS.mode);

let failed = 0;
for (const { question } of EXAMPLES) {
  const started = Date.now();
  let outcome: string;
  try {
    const response = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(key ? { Authorization: `Bearer ${key}` } : {}),
      },
      body: JSON.stringify(generateRequest(question, DEFAULT_ANSWER_SETTINGS)),
      // A full queue and a generation, which take at most 60 s each on Cloud Run.
      signal: AbortSignal.timeout(150_000),
    });
    // The edge stores a stream only once it has passed completely.
    const whole = (await response.text()).includes("\n\n: complete\n");
    if (!response.ok || !whole) failed++;
    const cache = response.headers.get("x-cache") ?? "no cache";
    outcome = `${response.status} ${cache}${whole ? "" : ", not a complete answer"}`;
  } catch (error) {
    failed++;
    outcome = String(error);
  }
  console.log(`${outcome} (${((Date.now() - started) / 1000).toFixed(1)} s): ${question}`);
}
console.log(`${EXAMPLES.length - failed} of ${EXAMPLES.length} example answers are ready`);
process.exitCode = failed ? 1 : 0;
