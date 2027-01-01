import { describe, expect, it } from "vitest";
import { createScheduled, type Env } from "../src/index";
import { checkInUrl } from "../src/uptime";
import {
  baseEnv,
  FakeRedis,
  hang,
  json,
  mockFetch,
  networkError,
  NOW,
  ORIGIN_0,
  type OriginHandler,
} from "./helpers";

const TOOLS = "https://tools.test";
const SENTRY = "https://o1.ingest.sentry.test";
const CRON = "*/5 * * * *";

/** One run of the check on a deployment in which everything answers, unless `routes` says otherwise. */
async function check(routes: Record<string, OriginHandler> = {}, env: Partial<Env> = {}) {
  const redis = new FakeRedis();
  const logs: Record<string, unknown>[] = [];
  const healthy = {
    [ORIGIN_0]: () => json({ status: "ready" }),
    [TOOLS]: () => json({ jsonrpc: "2.0", id: 1, result: {} }),
    [SENTRY]: () => json({}, 202),
  };
  // The first prefix that matches answers, so the exceptions come before the rest.
  const { fetch, calls } = mockFetch({ ...routes, ...healthy, ...routes });
  const run = (client: FakeRedis | null = redis) =>
    createScheduled({
      fetch,
      redis: client,
      now: () => NOW,
      log: (entry) => logs.push(entry),
      randomId: () => "generated-id",
    })(
      { cron: CRON },
      baseEnv({
        ORIGINS: ORIGIN_0,
        TOOLS_ORIGINS: TOOLS,
        SENTRY_DSN: "https://public@o1.ingest.sentry.test/42",
        ORIGIN_TIMEOUT_MS: "20",
        ...env,
      }),
    );
  return { run, redis, calls, logs };
}

describe("the uptime check", () => {
  it("asks every service with the secret of the edge, and tells Sentry that all is well", async () => {
    const { run, redis, calls, logs } = await check();
    await run();
    const report = calls.pop();
    expect(calls.map((c) => `${c.method} ${c.url}`).sort()).toEqual([
      `GET ${ORIGIN_0}/ready`,
      `GET ${ORIGIN_0}/v1/models`,
      `POST ${TOOLS}/mcp`,
    ]);
    for (const call of calls) expect(call.headers.get("x-origin-secret")).toBe("the-real-secret");
    expect(redis.calls).toEqual([[["PING"]]]);

    expect(report?.url).toBe(`${SENTRY}/api/42/cron/edge-uptime/public/`);
    expect(report?.headers.get("x-origin-secret")).toBeNull();
    expect(JSON.parse(report?.body ?? "")).toMatchObject({
      status: "ok",
      monitor_config: { schedule: { type: "crontab", value: CRON }, failure_issue_threshold: 2 },
    });
    expect(logs).toEqual([{ event: "uptime", ok: true, duration_ms: 0, request_id: "generated-id" }]);
  });

  it.each<[string, Record<string, OriginHandler>, string]>([
    ["the model is not loaded", { [`${ORIGIN_0}/ready`]: () => json({}, 503) }, "origin-0 /ready: HTTP 503"],
    ["the secrets differ", { [`${ORIGIN_0}/v1`]: () => json({}, 403) }, "origin-0 /v1/models: HTTP 403"],
    ["the tools cannot be reached", { [TOOLS]: networkError }, "tools-0 /mcp: fetch failed"],
    ["a service hangs", { [`${ORIGIN_0}/ready`]: hang }, "origin-0 /ready: The operation was aborted due to timeout"],
  ])("reports a failure when %s", async (_, routes, failure) => {
    const { run, calls, logs } = await check(routes);
    await run();
    expect(JSON.parse(calls.pop()?.body ?? "")).toMatchObject({ status: "error" });
    expect(logs).toMatchObject([{ ok: false, failures: [failure] }]);
  });

  it("reports that Redis fails, because nothing counts towards the monthly limit then", async () => {
    const { run, redis, logs } = await check();
    redis.fail = new Error("upstash pipeline HTTP 401");
    await run();
    expect(logs).toMatchObject([{ ok: false, failures: ["redis: upstash pipeline HTTP 401"] }]);
  });

  it("takes a 401 for an answer, and needs neither Redis nor a service for the tools", async () => {
    const { run, logs } = await check({ [`${ORIGIN_0}/v1`]: () => json({}, 401) }, { TOOLS_ORIGINS: "" });
    await run(null);
    expect(logs).toMatchObject([{ ok: true }]);
  });

  it("only writes to the log without Sentry, or when Sentry does not take the result", async () => {
    const without = await check({}, { SENTRY_DSN: "" });
    await without.run();
    expect(without.calls).toHaveLength(3);
    expect(without.logs).toMatchObject([{ ok: true }]);

    const refused = await check({ [SENTRY]: () => json({}, 429) });
    await refused.run();
    expect(refused.logs).toMatchObject([{ ok: true, report_error: "HTTP 429" }]);
  });

  it("knows what a DSN looks like", () => {
    expect(checkInUrl("https://key@sentry.test/7")).toBe("https://sentry.test/api/7/cron/edge-uptime/key/");
    for (const wrong of ["", "disabled", "https://sentry.test/7", "https://key@sentry.test"]) {
      expect(checkInUrl(wrong)).toBeNull();
    }
  });
});
