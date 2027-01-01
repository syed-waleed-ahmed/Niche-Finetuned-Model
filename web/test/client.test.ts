import { afterEach, describe, expect, it, vi } from "vitest";

import {
  ApiError,
  askChat,
  askNative,
  getHealth,
  joinUrl,
  retryAfterSeconds,
  sendFeedback,
  type AnswerEvent,
} from "../src/api/client";
import { WRONG_ARGUMENT, checkOf, doneEvent, json, sse, tokenEvent } from "./helpers";

const config = { baseUrl: "", apiKey: "fa_test" };

async function collect(iter: AsyncIterable<AnswerEvent>): Promise<AnswerEvent[]> {
  const out: AnswerEvent[] = [];
  for await (const item of iter) out.push(item);
  return out;
}

function mockFetch(response: Response | (() => Response)) {
  const fn = vi.fn(async () => (typeof response === "function" ? response() : response));
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("helpers", () => {
  it("joins base URLs without duplicate slashes", () => {
    expect(joinUrl("", "/generate")).toBe("/generate");
    expect(joinUrl("https://edge.example/", "/v1/models")).toBe("https://edge.example/v1/models");
  });

  it("reads Retry-After as seconds or as an HTTP date", () => {
    expect(retryAfterSeconds(new Headers({ "retry-after": "7" }))).toBe(7);
    expect(retryAfterSeconds(new Headers())).toBeNull();
    const now = Date.UTC(2026, 0, 1, 0, 0, 0);
    const later = new Date(now + 30_000).toUTCString();
    expect(retryAfterSeconds(new Headers({ "retry-after": later }), () => now)).toBe(30);
  });
});

describe("askNative", () => {
  it("streams token events and finishes with the done payload", async () => {
    const fetchMock = mockFetch(
      sse(
        [
          'event: token\ndata: {"delta": "Use "}\n\n',
          'event: token\ndata: {"delta": "status_code"}\n\n',
          'event: done\ndata: {"finish_reason": "stop", "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}, "sources": [{"url": "https://fastapi.tiangolo.com/x/", "heading": "X", "score": 0.8}], "request_id": "abc", "model_version": "v1"}\n\n',
        ],
        { "x-request-id": "abc", "x-cache": "BYPASS" },
      ),
    );

    const events = await collect(askNative(config, { question: "q", stream: true }));

    expect(events[0]).toMatchObject({ kind: "meta", meta: { requestId: "abc", cache: "BYPASS" } });
    expect(events.filter((e) => e.kind === "delta").map((e) => (e.kind === "delta" ? e.text : ""))).toEqual([
      "Use ",
      "status_code",
    ]);
    expect(events.at(-1)).toMatchObject({
      kind: "done",
      finishReason: "stop",
      usage: { total_tokens: 7 },
      sources: [{ heading: "X" }],
      requestId: "abc",
      modelVersion: "v1",
    });

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/generate");
    expect(new Headers(init.headers).get("x-api-key")).toBe("fa_test");
    expect(JSON.parse(init.body as string)).toEqual({ question: "q", stream: true });
  });

  it("treats a JSON body to a streaming request as a complete (cached) answer", async () => {
    mockFetch(
      json(
        {
          question: "q",
          answer: "cached answer",
          model: "m",
          model_version: "v1",
          uses_adapter: true,
          finish_reason: "stop",
          usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
          sources: [],
          request_id: "orig",
        },
        { headers: { "x-cache": "HIT", "x-request-id": "edge" } },
      ),
    );
    const events = await collect(askNative(config, { question: "q", stream: true }));
    expect(events.map((e) => e.kind)).toEqual(["meta", "delta", "done"]);
    expect(events[0]).toMatchObject({ meta: { cache: "HIT" } });
    expect(events[1]).toMatchObject({ text: "cached answer" });
    // Feedback must attach to the answer that was actually generated.
    expect(events[2]).toMatchObject({ requestId: "orig" });
  });

  it("raises an ApiError with Retry-After on 429", async () => {
    mockFetch(
      json(
        { detail: "Queue full" },
        { status: 429, headers: { "retry-after": "3", "x-request-id": "r1" } },
      ),
    );
    const error = await collect(askNative(config, { question: "q" })).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    const apiError = error as ApiError;
    expect(apiError.status).toBe(429);
    expect(apiError.retryAfterS).toBe(3);
    expect(apiError.isRetryable).toBe(true);
    const limit = new ApiError("used up", { status: 503, errorType: "monthly_limit" });
    expect(limit.isRetryable).toBe(false);
    expect(apiError.message).toBe("Queue full");
    expect(apiError.requestId).toBe("r1");
  });

  it("maps 401 to authentication_error from either error shape", async () => {
    mockFetch(json({ detail: "Invalid API key" }, { status: 401 }));
    const native = (await collect(askNative(config, { question: "q" })).catch((e: unknown) => e)) as ApiError;
    expect(native.errorType).toBe("authentication_error");

    mockFetch(
      json(
        { error: { message: "Missing API key", type: "authentication_error", code: 401 } },
        { status: 401 },
      ),
    );
    const openai = (await collect(askChat(config, { messages: [] })).catch((e: unknown) => e)) as ApiError;
    expect(openai.errorType).toBe("authentication_error");
    expect(openai.message).toBe("Missing API key");
  });

  it("surfaces an in-stream error event", async () => {
    mockFetch(sse(['event: error\ndata: {"message": "Model not ready: loading"}\n\n']));
    const error = (await collect(askNative(config, { question: "q", stream: true })).catch(
      (e: unknown) => e,
    )) as ApiError;
    expect(error.errorType).toBe("model_not_ready");
    expect(error.message).toContain("loading");
  });

  it("replays a cached stream with the id of the recorded answer", async () => {
    mockFetch(
      sse([tokenEvent("cached"), ": complete\n\n", doneEvent("orig")], { "x-cache": "HIT", "x-request-id": "edge" }),
    );
    const events = await collect(askNative(config, { question: "q", stream: true }));
    expect(events.map((e) => e.kind)).toEqual(["meta", "delta", "done"]);
    expect(events.at(-1)).toMatchObject({ requestId: "orig" });
  });

  it("fails when the stream ends without a done event", async () => {
    mockFetch(sse(['event: token\ndata: {"delta": "partial"}\n\n']));
    const error = (await collect(askNative(config, { question: "q", stream: true })).catch(
      (e: unknown) => e,
    )) as ApiError;
    expect(error.errorType).toBe("incomplete_stream");
  });
});

describe("askChat", () => {
  const messages = [{ role: "user" as const, content: "hi" }];
  const usage = { prompt_tokens: 9, completion_tokens: 2, total_tokens: 11 };
  const event = (extra: object) =>
    `data: ${JSON.stringify({
      id: "chatcmpl-req42",
      object: "chat.completion.chunk",
      created: 1,
      model: "fastapi-assistant",
      ...extra,
    })}\n\n`;
  const chunk = (delta: Record<string, string>, finish: string | null = null, extra: object = {}) =>
    event({ choices: [{ index: 0, delta, finish_reason: finish }], ...extra });

  it("streams OpenAI chunks until [DONE] and derives the request id", async () => {
    mockFetch(
      sse([chunk({ role: "assistant" }), chunk({ content: "Hello" }), chunk({}, "length"), "data: [DONE]\n\n"]),
    );
    const events = await collect(askChat(config, { messages, stream: true }));
    expect(events.map((e) => e.kind)).toEqual(["meta", "delta", "done"]);
    // A server that ignores `stream_options` reports no usage.
    expect(events.at(-1)).toMatchObject({ finishReason: "length", requestId: "req42", sources: [], usage: null });
  });

  it("asks for the token usage of a stream, which arrives in a chunk without choices", async () => {
    const fetchMock = mockFetch(
      sse([
        chunk({ role: "assistant" }, null, { usage: null }),
        chunk({ content: "Hello" }, null, { usage: null }),
        chunk({}, "stop", { usage: null }),
        event({ choices: [], usage }),
        ": complete\n\n",
        "data: [DONE]\n\n",
      ]),
    );
    const events = await collect(askChat(config, { messages, stream: true }));
    expect(events.map((e) => e.kind)).toEqual(["meta", "delta", "done"]);
    expect(events.at(-1)).toMatchObject({ finishReason: "stop", requestId: "req42", usage });
    const [, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(JSON.parse(init.body as string)).toMatchObject({ stream: true, stream_options: { include_usage: true } });
  });

  it("returns a buffered completion when not streaming", async () => {
    const fetchMock = mockFetch(
      json({
        id: "chatcmpl-1",
        object: "chat.completion",
        created: 1,
        model: "fastapi-assistant",
        choices: [{ index: 0, message: { role: "assistant", content: "Answer" }, finish_reason: "stop" }],
        usage,
      }),
    );
    const events = await collect(askChat(config, { messages }));
    expect(events[1]).toMatchObject({ kind: "delta", text: "Answer" });
    expect(events[2]).toMatchObject({ kind: "done", requestId: "1", usage });
    const [, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(JSON.parse(init.body as string)).not.toHaveProperty("stream_options");
  });

  it("rates the recorded answer: on a cache hit the header names another request", async () => {
    const headers = { "x-cache": "HIT", "x-request-id": "edge-1" };
    mockFetch(sse([chunk({ content: "Hello" }), chunk({}, "stop"), "data: [DONE]\n\n"], headers));
    const streamedEvents = await collect(askChat(config, { messages, stream: true }));
    expect(streamedEvents.at(-1)).toMatchObject({ requestId: "req42" });

    mockFetch(
      json(
        {
          id: "chatcmpl-req43",
          object: "chat.completion",
          created: 1,
          model: "fastapi-assistant",
          choices: [{ index: 0, message: { role: "assistant", content: "Answer" }, finish_reason: "stop" }],
          usage,
        },
        { headers },
      ),
    );
    const buffered = await collect(askChat(config, { messages }));
    expect(buffered.at(-1)).toMatchObject({ requestId: "req43" });
  });

  it("raises on an error chunk inside the stream", async () => {
    mockFetch(sse(['data: {"error": {"message": "Generation failed", "type": "server_error"}}\n\n']));
    const error = (await collect(askChat(config, { messages: [], stream: true })).catch((e: unknown) => e)) as ApiError;
    expect(error.errorType).toBe("server_error");
  });
});

describe("the check of the code", () => {
  const usage = { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 };
  const messages = [{ role: "user" as const, content: "hi" }];
  const choice = { index: 0, finish_reason: "stop" };
  const chunk = (delta: object, finish: string | null, extra: object = {}) =>
    `data: ${JSON.stringify({ id: "chatcmpl-1", choices: [{ index: 0, delta, finish_reason: finish }], ...extra })}\n\n`;

  /** The last event of a whole answer that carries `extra`, from each kind of response. */
  const last = {
    "/generate": async (extra: object) => {
      mockFetch(json({ answer: "a", finish_reason: "stop", usage, sources: [], request_id: "r", model_version: "v1", ...extra }));
      return (await collect(askNative(config, { question: "q" }))).at(-1);
    },
    "/generate, streamed": async (extra: object) => {
      mockFetch(sse([tokenEvent("a"), ": complete\n\n", doneEvent("r", "stop", 1, extra)]));
      return (await collect(askNative(config, { question: "q", stream: true }))).at(-1);
    },
    "/v1/chat/completions": async (extra: object) => {
      mockFetch(json({ id: "chatcmpl-1", choices: [{ ...choice, message: { role: "assistant", content: "a" } }], usage, ...extra }));
      return (await collect(askChat(config, { messages }))).at(-1);
    },
    "/v1/chat/completions, streamed": async (extra: object) => {
      const usageChunk = `data: ${JSON.stringify({ id: "chatcmpl-1", choices: [], usage })}\n\n`;
      mockFetch(sse([chunk({ content: "a" }, null), chunk({}, "stop", extra), usageChunk, "data: [DONE]\n\n"]));
      return (await collect(askChat(config, { messages, stream: true }))).at(-1);
    },
  };

  it.each(Object.entries(last))("comes with the end of an answer: %s", async (_, end) => {
    expect(await end({ api_check: checkOf(WRONG_ARGUMENT) })).toMatchObject({
      kind: "done",
      finishReason: "stop",
      apiCheck: checkOf(WRONG_ARGUMENT),
    });
    expect(await end({ api_check: checkOf() })).toMatchObject({ apiCheck: checkOf() });
  });

  it.each(Object.entries(last))("may be missing, null or malformed: %s", async (_, end) => {
    for (const extra of [{}, { api_check: null }, { api_check: "ok" }, { api_check: { problems: [{}] } }]) {
      expect(await end(extra)).toMatchObject({ kind: "done", finishReason: "stop", usage: { completion_tokens: 1 }, apiCheck: null });
    }
  });
});

describe("feedback and health", () => {
  it("posts feedback with the key and returns response metadata", async () => {
    const fetchMock = mockFetch(json({ status: "recorded" }, { headers: { "x-request-id": "f1" } }));
    const meta = await sendFeedback(config, { request_id: "abc", rating: 1 });
    expect(meta.requestId).toBe("f1");
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/v1/feedback");
    expect(JSON.parse(init.body as string)).toEqual({ request_id: "abc", rating: 1 });
  });

  it("reads health and rate-limit headers", async () => {
    mockFetch(
      json(
        { status: "ok", model_loaded: false, uses_adapter: true, backend: "llamacpp", model_version: "v1", load_state: "loading" },
        { headers: { "x-ratelimit-limit": "10", "x-ratelimit-remaining": "9", "x-ratelimit-reset": "1798200060" } },
      ),
    );
    const { health, meta } = await getHealth({ baseUrl: "https://edge.example", apiKey: "" });
    expect(health.load_state).toBe("loading");
    expect(meta.rateLimit).toEqual({ limit: 10, remaining: 9, reset: 1_798_200_060 });
  });
});
