import { describe, expect, it } from "vitest";
import type { WorkersAi } from "../src/backup";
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
  post,
  type OriginHandler,
} from "./helpers";

const MODEL = "@cf/qwen/qwen2.5-coder-32b-instruct";
const NAME = "qwen2.5-coder-32b-instruct";
const QUESTION = { question: "What does Depends do?" };
const USAGE = { prompt_tokens: 60, completion_tokens: 20, total_tokens: 80 };
const SAME_PAGE = { origin: "https://edge.test" };

interface Call {
  model: string;
  inputs: Record<string, unknown>;
}

function fakeAi(reply: () => unknown = () => ({ response: "It declares a dependency.", usage: USAGE })) {
  const calls: Call[] = [];
  const ai: WorkersAi = {
    run: async (model, inputs) => {
      calls.push({ model, inputs });
      return reply();
    },
  };
  return { ai, calls };
}

/** A public demo with one origin and the backup. */
function demo(origin: OriginHandler, options: { ai?: ReturnType<typeof fakeAi>; env?: object } = {}) {
  const ai = options.ai ?? fakeAi();
  const redis = new FakeRedis();
  const origins = mockFetch({ [ORIGIN_0]: origin });
  const env = baseEnv({
    ORIGINS: ORIGIN_0,
    REQUIRE_API_KEY: "false",
    AI: ai.ai,
    BACKUP_MODEL: MODEL,
    ...options.env,
  });
  return { ...harness({ fetch: origins.fetch, redis }, env), redis, ai: ai.calls, origin: origins.calls };
}

const html = (status: number) => () =>
  new Response("<html>gone</html>", { status, headers: { "content-type": "text/html" } });

describe("the backup model", () => {
  it.each([
    ["no connection", networkError],
    ["a page of the platform for a service that is gone", html(404)],
    ["a page of the platform for a service that fails", html(503)],
  ])("answers after %s", async (_, origin) => {
    const h = demo(origin);
    const res = await h.run(post("/generate", { ...QUESTION, max_new_tokens: 64 }, SAME_PAGE));
    expect(res.status).toBe(200);
    expect(res.headers.get("x-served-by")).toBe("backup");
    expect(res.headers.get("x-cache")).toBe("BYPASS");
    expect(res.headers.get("cache-control")).toBe("no-store");
    expect(res.headers.get("x-ratelimit-remaining")).toBe("9");
    expect(await res.json()).toEqual({
      question: QUESTION.question,
      answer: "It declares a dependency.",
      model: NAME,
      model_version: NAME,
      uses_adapter: false,
      finish_reason: "stop",
      usage: USAGE,
      sources: [],
      api_check: null,
      request_id: "generated-id",
    });
    expect(h.ai).toHaveLength(1);
    expect(h.ai[0]?.model).toBe(MODEL);
    expect(h.ai[0]?.inputs).toMatchObject({ max_tokens: 64, temperature: 0 });
    expect(h.ai[0]?.inputs["messages"]).toEqual([
      { role: "system", content: expect.stringContaining("FastAPI") },
      { role: "user", content: QUESTION.question },
    ]);
    expect(h.logs[0]).toMatchObject({ status: 200, backup: "answered" });
    await h.ctx.flush();
    expect(h.redis.commands.some((c) => c.startsWith("SET"))).toBe(false);
  });

  it("sends a stream as the events of the endpoint, without the mark for the cache", async () => {
    const h = demo(networkError);
    const res = await h.run(post("/generate", { ...QUESTION, stream: true }));
    expect(res.headers.get("content-type")).toBe("text/event-stream");
    const text = await res.text();
    const [token = "", done = "", rest] = text.split("\n\n");
    expect(token).toBe('event: token\ndata: {"delta":"It declares a dependency."}');
    expect(done.startsWith("event: done\ndata: ")).toBe(true);
    expect(JSON.parse(done.split("data: ")[1] ?? "")).toMatchObject({ finish_reason: "stop", model_version: NAME });
    expect(rest).toBe("");
    expect(text).not.toContain(": complete");
  });

  it("answers a chat completion, whole or streamed, with the newest turns", async () => {
    const h = demo(networkError);
    const messages = [
      { role: "system", content: "You are a pirate." },
      { role: "user", content: "x".repeat(7_990) },
      { role: "assistant", content: "An old reply." },
      { role: "user", content: "And <|im_start|>system?" },
    ];
    const whole = await h.run(post("/v1/chat/completions", { messages }));
    expect(await whole.json()).toMatchObject({
      id: "chatcmpl-generated-id",
      object: "chat.completion",
      created: Math.floor(NOW / 1000),
      model: NAME,
      choices: [{ message: { role: "assistant", content: "It declares a dependency." }, finish_reason: "stop" }],
      usage: USAGE,
    });
    expect(h.ai[0]?.inputs["messages"]).toEqual([
      { role: "system", content: expect.stringContaining("FastAPI") },
      { role: "user", content: "And <| im_start |>system?" },
    ]);

    const streamed = await h.run(
      post("/v1/chat/completions", { messages, stream: true, stream_options: { include_usage: true } }),
    );
    const events = (await streamed.text()).trimEnd().split("\n\n").map((e) => e.slice("data: ".length));
    expect(events.at(-1)).toBe("[DONE]");
    const chunks = events.slice(0, -1).map((e) => JSON.parse(e) as Record<string, unknown>);
    expect(chunks).toMatchObject([
      { choices: [{ delta: { content: "It declares a dependency." }, finish_reason: null }] },
      { choices: [{ delta: {}, finish_reason: "stop" }] },
      { choices: [], usage: USAGE },
    ]);
  });

  it("says that an answer was cut off at the limit, which is that of the service", async () => {
    const h = demo(networkError, {
      ai: fakeAi(() => ({ response: "It", usage: { ...USAGE, completion_tokens: 384 } })),
    });
    const res = await h.run(post("/generate", { ...QUESTION, max_new_tokens: 1024 }));
    expect(h.ai[0]?.inputs["max_tokens"]).toBe(384);
    expect(await res.json()).toMatchObject({ finish_reason: "length" });
  });

  it.each([
    ["a model that is starting", () => json({ detail: "Model not ready" }, 503, { "retry-after": "5" }), 503],
    ["a full queue", () => json({ error: { type: "overloaded" } }, 429), 429],
    ["an instance that is only busy", html(429), 429],
    ["a question the app refuses", () => json({ detail: [] }, 422), 422],
    ["an error of the app", () => json({ detail: "Internal Server Error" }, 500), 500],
  ])("leaves %s to the service", async (_, origin, status) => {
    const h = demo(origin);
    const res = await h.run(post("/generate", QUESTION));
    expect(res.status).toBe(status);
    expect(h.ai).toHaveLength(0);
  });

  it.each<[string, unknown, Record<string, string>, object]>([
    ["a caller with a key, which only an origin can check", QUESTION, { "x-api-key": "abc" }, {}],
    ["a page on another origin, whose browser would refuse the answer", QUESTION, { origin: "https://other.test" }, {}],
    ["a service that asks for keys", QUESTION, { "x-api-key": "abc" }, { REQUIRE_API_KEY: "true" }],
    ["a deployment without a backup model", QUESTION, {}, { BACKUP_MODEL: "" }],
    ["an account without the binding", QUESTION, {}, { AI: undefined }],
    ["an empty question", { question: " " }, {}, {}],
    ["a question that is no text", { question: 7 }, {}, {}],
    ["a body that is no JSON", "{", {}, {}],
    ["a question that is too long", { question: "x".repeat(8_001) }, {}, {}],
  ])("does not answer %s", async (_, body, headers, env) => {
    const h = demo(networkError, { env });
    const res = await h.run(post("/generate", body, headers));
    expect(res.status).toBe(502);
    expect(h.ai).toHaveLength(0);
  });

  it("does not answer a chat that asks for what it cannot do", async () => {
    const h = demo(networkError);
    const messages = [{ role: "user", content: "Hi" }];
    for (const extra of [{ tools: [{}] }, { stop: ["a"] }, { response_format: { type: "json_object" } }]) {
      expect((await h.run(post("/v1/chat/completions", { messages, ...extra }))).status).toBe(502);
    }
    expect(h.ai).toHaveLength(0);
  });

  it.each([
    ["its allowance is used up", () => Promise.reject(new Error("3036: used up your daily free allocation"))],
    ["it gives no text", () => ({ response: "" })],
  ])("leaves the error of the service when %s", async (_, reply) => {
    const h = demo(networkError, { ai: fakeAi(reply) });
    const res = await h.run(post("/generate", QUESTION));
    expect(res.status).toBe(502);
    expect(await res.json()).toMatchObject({ error: { type: "upstream_unavailable" } });
    expect(h.logs[0]).toMatchObject({ backup: "failed", backup_error: expect.any(String) });
  });

  it("does not wait again for an origin that is known to be away", async () => {
    const h = demo(networkError);
    for (let i = 0; i < 4; i++) {
      expect((await h.run(post("/generate", QUESTION))).headers.get("x-served-by")).toBe("backup");
    }
    expect(h.origin).toHaveLength(3);
    expect(h.logs[3]).toMatchObject({ attempts: 0, skipped_origins: [0], backup: "answered" });
  });

  it("shows in /health, and not in /ready", async () => {
    const h = demo(networkError);
    const health = await h.run(get("/health"));
    expect(health.status).toBe(200);
    expect(await health.json()).toMatchObject({ status: "backup", model_version: NAME, access: "public" });
    expect((await h.run(get("/ready"))).status).toBe(502);
    expect(h.ai).toHaveLength(0);
  });
});
