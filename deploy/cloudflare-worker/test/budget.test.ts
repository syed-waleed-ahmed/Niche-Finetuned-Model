import { describe, expect, it } from "vitest";
import { monthKey, workCommands } from "../src/budget";
import {
  FakeRedis,
  NOW,
  ORIGIN_0,
  baseEnv,
  get,
  harness,
  json,
  mockFetch,
  networkError,
  openSse,
  post,
  type OriginHandler,
} from "./helpers";

const KEY = "work:2023-11";
const QUESTION = { question: "What does Depends do?" };
const TOOLS = "https://tools.test";
const TOOL_CALL = { jsonrpc: "2.0", id: 1, method: "tools/list" };
const BACKUP = {
  AI: { run: async () => ({ response: "It declares a dependency.", usage: {} }) },
  BACKUP_MODEL: "@cf/qwen/qwen2.5-coder-32b-instruct",
};

/** A public demo whose origin may work for 100 s a month, and a clock that the test moves. */
function demo(origin: OriginHandler, env: object = {}) {
  const clock = { now: NOW };
  const redis = new FakeRedis();
  const origins = mockFetch({ [ORIGIN_0]: origin, [TOOLS]: origin });
  const h = harness(
    { fetch: origins.fetch, redis, now: () => clock.now },
    baseEnv({
      ORIGINS: ORIGIN_0,
      REQUIRE_API_KEY: "false",
      ORIGIN_SECONDS_PER_MONTH: "100",
      ...env,
    }),
  );
  return { ...h, redis, clock, origin: origins.calls };
}

/** An origin that needs `ms` for a JSON answer. */
const taking = (ms: number, clock: () => { now: number }): OriginHandler => () => {
  clock().now += ms;
  return json({ answer: "A dependency." });
};

describe("the month of the count", () => {
  it("begins at midnight Pacific Time, as Google's billing month", () => {
    expect(monthKey(Date.UTC(2027, 1, 1, 7, 59))).toBe("work:2027-01");
    expect(monthKey(Date.UTC(2027, 1, 1, 8))).toBe("work:2027-02");
  });

  it("counts at least what Cloud Run bills for a request", () => {
    expect(workCommands("k", 3)).toEqual([
      ["INCRBY", "k", 100],
      ["EXPIRE", "k", String(40 * 86_400)],
    ]);
  });
});

describe("the monthly limit", () => {
  it("counts how long the origin takes for an answer, and nothing for a hit", async () => {
    const h: ReturnType<typeof demo> = demo(taking(7_500, () => h.clock));
    await h.run(post("/generate", QUESTION));
    await h.ctx.flush();
    expect(h.redis.store.get(KEY)).toBe("7500");
    expect(h.redis.ttl.get(KEY)).toBe(40 * 86_400);

    const hit = await h.run(post("/generate", QUESTION));
    expect(hit.headers.get("x-cache")).toBe("HIT");
    await h.ctx.flush();
    expect(h.redis.store.get(KEY)).toBe("7500");
  });

  it.each([
    ["one that is cached", {}],
    ["one that is not", { temperature: 0.5 }],
  ])("counts a stream to its end: %s", async (_, extra) => {
    const stream = openSse();
    const h = demo(() => stream.response);
    const res = await h.run(post("/generate", { ...QUESTION, stream: true, ...extra }));
    const text = res.text();
    stream.push('event: token\ndata: {"delta":"A"}\n\n');
    h.clock.now += 9_000;
    stream.push(": complete\n\nevent: done\ndata: {}\n\n");
    stream.close();
    expect(await text).toContain("event: done");
    await h.ctx.flush();
    expect(h.redis.store.get(KEY)).toBe("9000");
  });

  it("counts a stream that its client left, and stops the origin", async () => {
    const stream = openSse();
    const h = demo(() => stream.response);
    const res = await h.run(post("/generate", { ...QUESTION, stream: true, temperature: 0.5 }));
    h.clock.now += 2_000;
    await res.body?.cancel();
    stream.push("event: token\ndata: {}\n\n");
    await h.ctx.flush();
    expect(h.redis.store.get(KEY)).toBe("2000");
    expect(stream.cancelled).toHaveLength(1);
  });

  it("counts the calls of the tools, but not the public pages", async () => {
    const h: ReturnType<typeof demo> = demo(taking(400, () => h.clock), { TOOLS_ORIGINS: TOOLS });
    await h.run(post("/mcp", TOOL_CALL));
    await h.run(get("/health"));
    await h.ctx.flush();
    expect(h.redis.store.get(KEY)).toBe("400");
  });

  it("asks no origin once it is reached, and still serves the cache", async () => {
    const h: ReturnType<typeof demo> = demo(taking(1_000, () => h.clock), { TOOLS_ORIGINS: TOOLS });
    await h.run(post("/generate", QUESTION));
    await h.ctx.flush();
    h.redis.store.set(KEY, "100000");
    for (const request of [post("/generate", { question: "Another one?" }), post("/mcp", TOOL_CALL)]) {
      const res = await h.run(request);
      expect(res.status).toBe(503);
      expect(res.headers.get("retry-after")).toBeNull();
      expect(await res.json()).toMatchObject({ error: { type: "monthly_limit" } });
    }
    expect(h.origin).toHaveLength(1);
    expect(h.logs.at(-1)).toMatchObject({ over_monthly_limit: true, attempts: 0 });
    expect((await h.run(post("/generate", QUESTION))).headers.get("x-cache")).toBe("HIT");
    expect((await h.run(get("/health"))).status).toBe(200);
    await h.ctx.flush();
    expect(h.redis.store.get(KEY)).toBe("100000");
  });

  it("lets the backup model answer then", async () => {
    const h = demo(() => json({}), BACKUP);
    h.redis.store.set(KEY, "100000");
    const res = await h.run(post("/generate", QUESTION));
    expect(res.status).toBe(200);
    expect(res.headers.get("x-served-by")).toBe("backup");
    expect(h.origin).toHaveLength(0);
  });

  it("starts again with the next month", async () => {
    const h = demo(() => json({ answer: "A dependency." }));
    h.redis.store.set(KEY, "100000");
    h.clock.now = Date.UTC(2023, 11, 1, 8);
    expect((await h.run(post("/generate", QUESTION))).status).toBe(200);
  });

  it("counts an origin that did not answer", async () => {
    const h: ReturnType<typeof demo> = demo(() => {
      h.clock.now += 30_000;
      return networkError();
    });
    expect((await h.run(post("/generate", QUESTION))).status).toBe(502);
    await h.ctx.flush();
    expect(h.redis.store.get(KEY)).toBe("30000");
  });

  it("is off without a number, and does not stop anybody while Redis fails", async () => {
    const off = demo(() => json({}), { ORIGIN_SECONDS_PER_MONTH: "0" });
    off.redis.store.set(KEY, "100000");
    expect((await off.run(post("/generate", QUESTION))).status).toBe(200);
    expect(off.redis.commands).not.toContain(`GET ${KEY}`);

    const failing = demo(() => json({}));
    failing.redis.fail = new Error("down");
    expect((await failing.run(post("/generate", QUESTION))).status).toBe(200);
  });
});
