import { describe, expect, it } from "vitest";
import { cacheKey } from "../src/cache";
import { StreamRecorder } from "../src/stream";
import {
  ABC_KEY_ID,
  EDGE,
  FakeRedis,
  ORIGIN_0,
  baseEnv,
  harness,
  json,
  mockFetch,
  openSse,
  post,
  sse,
} from "./helpers";

const KEY = { "x-api-key": "abc" };
const MARKER = ": complete\n\n";
const CAP = 256 * 1024;

const ASK = { question: "How do I declare a path parameter?", stream: true };
const TOKENS = ['event: token\ndata: {"delta": "Use "}\n\n', 'event: token\ndata: {"delta": "`{id}`"}\n\n'];
const DONE = 'event: done\ndata: {"finish_reason": "stop", "request_id": "first-id"}\n\n';
const ANSWER = [...TOKENS, MARKER, DONE];

const CHAT = { messages: [{ role: "user", content: "hi" }], stream: true };
const CHAT_CHUNK = 'data: {"id": "chatcmpl-first-id", "choices": [{"index": 0, "delta": {"content": "Hi"}}]}\n\n';
const CHAT_USAGE = 'data: {"id": "chatcmpl-first-id", "choices": [], "usage": {"total_tokens": 3}}\n\n';
const CHAT_ANSWER = [CHAT_CHUNK, CHAT_USAGE, MARKER, "data: [DONE]\n\n"];

const askKey = (): Promise<string> => cacheKey("test-v1", "/generate", ASK);

/** Runs one streamed `/generate` call against `response` and returns what was cached. */
async function cachedAfter(response: Response): Promise<{ text: string; cached: string | undefined }> {
  const redis = new FakeRedis();
  const h = harness({ fetch: mockFetch({ [ORIGIN_0]: () => response }).fetch, redis });
  const res = await h.run(post("/generate", ASK, KEY));
  expect(res.headers.get("x-cache")).toBe("MISS");
  const text = await res.text();
  await h.ctx.flush();
  return { text, cached: redis.store.get(await askKey()) };
}

describe("caching a streamed answer", () => {
  for (const [path, body, chunks] of [
    ["/generate", ASK, ANSWER],
    ["/v1/chat/completions", CHAT, CHAT_ANSWER],
  ] as const) {
    it(`stores a complete ${path} stream verbatim and serves the repeat from it`, async () => {
      const redis = new FakeRedis();
      const origin = mockFetch({ [ORIGIN_0]: () => sse(chunks) });
      const h = harness({ fetch: origin.fetch, redis });

      const miss = await h.run(post(path, body, KEY));
      expect(miss.headers.get("x-cache")).toBe("MISS");
      expect(await miss.text()).toBe(chunks.join(""));
      await h.ctx.flush();
      const key = await cacheKey("test-v1", path, body);
      expect(redis.store.get(key)).toBe(chunks.join(""));
      expect(redis.ttl.get(key)).toBe(86_400);

      const hit = await h.run(post(path, body, { ...KEY, "x-request-id": "second-id" }));
      expect(hit.status).toBe(200);
      expect(hit.headers.get("content-type")).toBe("text/event-stream");
      expect(hit.headers.get("cache-control")).toBe("no-cache");
      expect(hit.headers.get("x-cache")).toBe("HIT");
      expect(hit.headers.get("x-served-by")).toBe("edge-cache");
      expect(hit.headers.get("x-content-type-options")).toBe("nosniff");
      expect(hit.headers.get("x-request-id")).toBe("second-id");
      expect(hit.headers.get("x-ratelimit-remaining")).toBe("18"); // a hit counts too
      // The ids inside stay those of the request the answer was generated for.
      expect(await hit.text()).toBe(chunks.join(""));
      expect(origin.calls).toHaveLength(1);
    });
  }

  it("keeps streamed and JSON answers to one question apart", async () => {
    const redis = new FakeRedis();
    const { stream: _, ...plain } = ASK;
    const origin = mockFetch({
      [ORIGIN_0]: (call) => (call.body?.includes('"stream":true') ? sse(ANSWER) : json({ answer: "Use it" })),
    });
    const h = harness({ fetch: origin.fetch, redis });
    await (await h.run(post("/generate", ASK, KEY))).text();
    await h.ctx.flush();
    const asJson = await h.run(post("/generate", plain, KEY));
    expect(asJson.headers.get("x-cache")).toBe("MISS");
    expect(await asJson.json()).toEqual({ answer: "Use it" });
  });

  it("hands each chunk on while the origin is still generating", async () => {
    // Without a cache the body is passed on as it is; with one it is also recorded.
    for (const redis of [null, new FakeRedis()]) {
      const live = openSse();
      const h = harness({ fetch: mockFetch({ [ORIGIN_0]: () => live.response }).fetch, redis });
      const reader = (await h.run(post("/generate", ASK, KEY))).body!.getReader();
      for (const chunk of TOKENS) {
        live.push(chunk);
        expect(new TextDecoder().decode((await reader.read()).value)).toBe(chunk);
      }
    }
  });

  it("stores the answer with its last event, not before", async () => {
    const live = openSse();
    const redis = new FakeRedis();
    const h = harness({ fetch: mockFetch({ [ORIGIN_0]: () => live.response }).fetch, redis });
    const reader = (await h.run(post("/generate", ASK, KEY))).body!.getReader();
    live.push(TOKENS.join("") + MARKER);
    await reader.read();
    await h.ctx.flush();
    expect(redis.store.has(await askKey())).toBe(false);

    live.push(DONE);
    await reader.read();
    live.close();
    expect((await reader.read()).done).toBe(true);
    await h.ctx.flush();
    expect(redis.store.get(await askKey())).toBe(ANSWER.join(""));
  });

  it("stores an answer whose reader leaves at the last event, before the stream closes", async () => {
    const live = openSse();
    const redis = new FakeRedis();
    const h = harness({ fetch: mockFetch({ [ORIGIN_0]: () => live.response }).fetch, redis });
    const reader = (await h.run(post("/generate", ASK, KEY))).body!.getReader();
    live.push(ANSWER.join(""));
    await reader.read();
    await reader.cancel();
    await h.ctx.flush();
    expect(redis.store.get(await askKey())).toBe(ANSWER.join(""));
  });

  it("keeps characters whose bytes arrive in different chunks", async () => {
    const text = 'event: token\ndata: {"delta": "caf\u00e9 \u2192 \u{1f680}"}\n\n' + MARKER + DONE;
    const bytes = new TextEncoder().encode(text);
    const { text: seen, cached } = await cachedAfter(sse(Array.from(bytes, (b) => Uint8Array.of(b))));
    expect(seen).toBe(text);
    expect(cached).toBe(text);
  });
});

describe("streams that are not cached", () => {
  const error = 'event: error\ndata: {"message": "Generation failed"}\n\n';
  const cases: [string, string[], Record<string, string>?][] = [
    ["has no completion marker (an older origin, or an answer that was cut off)", [...TOKENS, DONE]],
    ["ends before the last event", [...TOKENS, MARKER]],
    ["ends inside the last event", [...TOKENS, MARKER, DONE.slice(0, -1)]],
    ["ends with an error event", [...TOKENS, error]],
    ["has an error event before the last one", [...TOKENS, error, MARKER, DONE]],
    ["goes on after the last event", [...TOKENS, MARKER, DONE + TOKENS[0]]],
    ["only quotes the marker in model text", [...TOKENS, 'event: token\ndata: {"delta": "\\n: complete\\n"}\n\n', DONE]],
    ["is marked no-store", ANSWER, { "cache-control": "no-store" }],
  ];
  for (const [name, chunks, headers] of cases) {
    it(`does not store a stream that ${name}`, async () => {
      const { text, cached } = await cachedAfter(sse(chunks, headers));
      expect(text).toBe(chunks.join(""));
      expect(cached).toBeUndefined();
    });
  }

  it("does not store a chat stream with an in-band error", async () => {
    const redis = new FakeRedis();
    const failed = 'data: {"error": {"message": "Generation failed", "type": "server_error"}}\n\n';
    const chunks = [CHAT_CHUNK, failed, MARKER, "data: [DONE]\n\n"];
    const h = harness({ fetch: mockFetch({ [ORIGIN_0]: () => sse(chunks) }).fetch, redis });
    expect(await (await h.run(post("/v1/chat/completions", CHAT, KEY))).text()).toBe(chunks.join(""));
    await h.ctx.flush();
    expect(redis.store.has(await cacheKey("test-v1", "/v1/chat/completions", CHAT))).toBe(false);
  });

  it("does not store a JSON body sent for a streaming request", async () => {
    const { cached } = await cachedAfter(json({ answer: "not a stream" }));
    expect(cached).toBeUndefined();
  });

  it("does not store a stream over the size cap, and still delivers all of it", async () => {
    const token = `event: token\ndata: {"delta": "${"x".repeat(1000)}"}\n\n`;
    const chunks = [...Array<string>(Math.ceil(CAP / 1000)).fill(token), MARKER, DONE];
    const { text, cached } = await cachedAfter(sse(chunks));
    expect(text).toBe(chunks.join(""));
    expect(cached).toBeUndefined();
  });

  it("stores a stream that is over the JSON cap but under its own", async () => {
    const token = `event: token\ndata: {"delta": "${"x".repeat(1000)}"}\n\n`;
    const chunks = [...Array<string>(100).fill(token), MARKER, DONE];
    expect((await cachedAfter(sse(chunks))).cached).toBe(chunks.join(""));
  });

  it("passes on an origin that breaks off, and stores nothing", async () => {
    const live = openSse();
    const redis = new FakeRedis();
    const h = harness({ fetch: mockFetch({ [ORIGIN_0]: () => live.response }).fetch, redis });
    const reader = (await h.run(post("/generate", ASK, KEY))).body!.getReader();
    live.push(TOKENS[0]!);
    await reader.read();
    live.fail(new Error("connection reset"));
    await expect(reader.read()).rejects.toThrow("connection reset");
    await h.ctx.flush();
    expect(redis.store.has(await askKey())).toBe(false);
  });
});

describe("a client that disconnects during a stream", () => {
  it("cancels the origin's body, stores nothing and leaves no work pending", async () => {
    const live = openSse();
    const redis = new FakeRedis();
    const h = harness({ fetch: mockFetch({ [ORIGIN_0]: () => live.response }).fetch, redis });
    const reader = (await h.run(post("/generate", ASK, KEY))).body!.getReader();
    live.push(TOKENS[0]!);
    await reader.read();
    const waiting = reader.read(); // the next token is still being generated
    await reader.cancel("client disconnected");
    expect((await waiting).done).toBe(true);
    expect(live.cancelled).toEqual(["client disconnected"]);
    await h.ctx.flush(); // hangs if a waitUntil promise never settles
    expect(h.ctx.pending).toHaveLength(1); // only the key marker
    expect(redis.store.has(await askKey())).toBe(false);
  });
});

describe("rules a cached stream shares with a JSON answer", () => {
  it("is not served to a key without the verified marker, nor replaced for it", async () => {
    const redis = new FakeRedis();
    redis.store.set(await askKey(), ANSWER.join(""));
    const other = [TOKENS[0]!, MARKER, DONE];
    let accepted = false;
    const origin = mockFetch({
      [ORIGIN_0]: () => (accepted ? sse(other) : json({ detail: "Invalid API key" }, 401)),
    });
    const h = harness({ fetch: origin.fetch, redis });

    expect((await h.run(post("/generate", ASK, KEY))).status).toBe(401);
    await h.ctx.flush();
    expect(redis.store.has(`kv:${ABC_KEY_ID}`)).toBe(false);

    accepted = true;
    const res = await h.run(post("/generate", ASK, KEY));
    expect(res.headers.get("x-cache")).toBe("MISS");
    expect(await res.text()).toBe(other.join(""));
    await h.ctx.flush();
    expect(redis.store.get(`kv:${ABC_KEY_ID}`)).toBe("1");
    expect(redis.store.get(await askKey())).toBe(ANSWER.join(""));
    expect((await h.run(post("/generate", ASK, KEY))).headers.get("x-cache")).toBe("HIT");
  });

  it("is served to anyone when no key is required", async () => {
    const redis = new FakeRedis();
    redis.store.set(await askKey(), ANSWER.join(""));
    const h = harness({ fetch: mockFetch({}).fetch, redis }, baseEnv({ REQUIRE_API_KEY: "false" }));
    const res = await h.run(post("/generate", ASK, { origin: EDGE }));
    expect(res.headers.get("x-cache")).toBe("HIT");
    expect(await res.text()).toBe(ANSWER.join(""));
  });

  it("is bypassed at a temperature above 0 and for a page on another origin", async () => {
    const redis = new FakeRedis();
    const h = harness({ fetch: mockFetch({ [ORIGIN_0]: () => sse(ANSWER) }).fetch, redis });
    for (const request of [
      post("/generate", { ...ASK, temperature: 0.7 }, KEY),
      post("/generate", ASK, { ...KEY, origin: "https://elsewhere.test" }),
    ]) {
      const res = await h.run(request);
      expect(res.headers.get("x-cache")).toBe("BYPASS");
      expect(await res.text()).toBe(ANSWER.join(""));
    }
    await h.ctx.flush();
    expect(redis.commands.filter((c) => !/^(INCR|EXPIRE) /.test(c))).toEqual([]);
  });

  it("does not depend on Redis: a failed read bypasses, a failed write is logged", async () => {
    const redis = new FakeRedis();
    const h = harness({ fetch: mockFetch({ [ORIGIN_0]: () => sse(ANSWER) }).fetch, redis });
    redis.fail = new Error("connection reset");
    const bypass = await h.run(post("/generate", ASK, KEY));
    expect(bypass.headers.get("x-cache")).toBe("BYPASS");
    expect(await bypass.text()).toBe(ANSWER.join(""));

    redis.fail = null;
    const miss = await h.run(post("/generate", ASK, KEY));
    redis.fail = new Error("quota exceeded");
    expect(await miss.text()).toBe(ANSWER.join(""));
    await h.ctx.flush();
    expect(h.logs.at(-1)).toMatchObject({ event: "cache_write_error", error: "quota exceeded" });
  });
});

describe("StreamRecorder", () => {
  const encode = (text: string): Uint8Array => new TextEncoder().encode(text);

  it("returns the answer once, with the chunk that completes it", () => {
    const recorder = new StreamRecorder("/generate", CAP);
    expect(recorder.push(encode(TOKENS[0]! + MARKER))).toBeNull();
    expect(recorder.push(encode(DONE))).toBe(TOKENS[0]! + MARKER + DONE);
    expect(recorder.push(encode(DONE))).toBeNull();
  });

  it("counts bytes, not characters, against the cap", () => {
    const text = `event: token\ndata: {"delta": "\u2192"}\n\n${MARKER}${DONE}`;
    const size = encode(text).byteLength;
    expect(new StreamRecorder("/generate", size).push(encode(text))).toBe(text);
    expect(new StreamRecorder("/generate", size - 1).push(encode(text))).toBeNull();
  });

  it("accepts the marker directly above the last event", () => {
    const text = `${TOKENS[0]!}: complete\n${DONE}`;
    expect(new StreamRecorder("/generate", CAP).push(encode(text))).toBe(text);
  });

  it("does not take a delta that is the word error for an error", () => {
    const text = `event: token\ndata: {"delta": "error"}\n\n${MARKER}${DONE}`;
    expect(new StreamRecorder("/generate", CAP).push(encode(text))).toBe(text);
  });

  it("expects the last event of the endpoint it records", () => {
    expect(new StreamRecorder("/generate", CAP).push(encode(CHAT_ANSWER.join("")))).toBeNull();
    expect(new StreamRecorder("/v1/chat/completions", CAP).push(encode(ANSWER.join("")))).toBeNull();
  });
});
