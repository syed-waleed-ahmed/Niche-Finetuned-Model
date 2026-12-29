import { vi } from "vitest";

import type { ApiCheck, ApiProblem, HealthResponse } from "../src/api/types";
import { DEFAULT_ANSWER_SETTINGS } from "../src/api/requests";
import { COMPACT_QUERY, NARROW_QUERY } from "../src/hooks/useMediaQuery";
import { newAnswer, type Answer, type Chat } from "../src/state/chat";

export type Handler = (url: string, init: RequestInit) => Response | Promise<Response>;

export const HEALTH: HealthResponse = {
  status: "ok",
  model_loaded: true,
  uses_adapter: true,
  backend: "llamacpp",
  model_version: "v2026.11.12",
  load_state: "loaded",
};

export const EXAMPLE = "How do I return a 201 status code from a POST endpoint?";

export function json(body: unknown, init: ResponseInit = {}): Response {
  const headers = new Headers(init.headers);
  headers.set("content-type", "application/json");
  return new Response(JSON.stringify(body), { ...init, headers });
}

export function sse(chunks: string[], headers: Record<string, string> = {}): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
      controller.close();
    },
  });
  return new Response(stream, {
    status: 200,
    headers: { "content-type": "text/event-stream", ...headers },
  });
}

export function tokenEvent(text: string): string {
  return `event: token\ndata: ${JSON.stringify({ delta: text })}\n\n`;
}

export function doneEvent(
  requestId: string,
  finishReason = "stop",
  tokens = 12,
  extra: object = {},
): string {
  return `event: done\ndata: ${JSON.stringify({
    finish_reason: finishReason,
    usage: { prompt_tokens: 40, completion_tokens: tokens, total_tokens: 40 + tokens },
    sources: [
      {
        url: "https://fastapi.tiangolo.com/tutorial/response-status-code/",
        heading: "Response Status Code",
        score: 0.81,
      },
    ],
    request_id: requestId,
    model_version: "v2026.11.12",
    ...extra,
  })}\n\n`;
}

/** A whole streamed answer, as `POST /generate` sends it. */
export function streamed(text: string, requestId = "req", done = doneEvent(requestId)): Response {
  return sse([tokenEvent(text), ": complete\n\n", done], {
    "x-request-id": requestId,
  });
}

/** A streamed answer that the test writes piece by piece, and that can be aborted. */
export function openStream(init: RequestInit) {
  const encoder = new TextEncoder();
  let controller: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({
    start(c) {
      controller = c;
    },
  });
  init.signal?.addEventListener("abort", () =>
    controller.error(new DOMException("aborted", "AbortError")),
  );
  return {
    response: new Response(body, { headers: { "content-type": "text/event-stream" } }),
    write: (chunk: string) => controller.enqueue(encoder.encode(chunk)),
    end: () => controller.close(),
  };
}

export function answered(question: string, content: string, extra: Partial<Answer> = {}): Answer {
  return {
    ...newAnswer(question, DEFAULT_ANSWER_SETTINGS, 1000),
    content,
    status: "done",
    finishReason: "stop",
    finishedAt: 2000,
    ...extra,
  };
}

export const WRONG_ARGUMENT: ApiProblem = {
  kind: "unknown_argument",
  message: "FastAPI() has no argument 'max_request_size'",
  similar: ["max_body_size"],
  fix: null,
};

export const MISSING_IMPORT: ApiProblem = {
  kind: "missing_import",
  message: "RedirectResponse is used but not imported",
  similar: [],
  fix: "from fastapi.responses import RedirectResponse",
};

/** The check of an answer's code, as the server sends it. */
export function checkOf(...problems: ApiProblem[]): ApiCheck {
  return { fastapi_version: "0.169.2", problems };
}

/** A chat with one version per answer. */
export function chatOf(id: string, answers: Answer[], extra: Partial<Chat> = {}): Chat {
  return {
    id,
    title: answers[0]?.question ?? "",
    createdAt: 1000,
    updatedAt: 1000,
    exchanges: answers.map((answer, i) => ({ id: `${id}-${i}`, versions: [answer], shown: 0 })),
    ...extra,
  };
}

/** Stub fetch with one handler per URL; returns every call made. */
export function install(handlers: Record<string, Handler>) {
  const calls: { url: string; init: RequestInit }[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      calls.push({ url, init });
      const handler = handlers[url];
      if (!handler) return new Response("not found", { status: 404 });
      return handler(url, init);
    }),
  );
  return calls;
}

/** A Storage that lives in memory, for the tests of what is saved. */
export function memoryStorage(): Storage {
  const data = new Map<string, string>();
  return {
    get length() {
      return data.size;
    },
    clear: () => data.clear(),
    getItem: (k) => data.get(k) ?? null,
    key: (i) => [...data.keys()][i] ?? null,
    removeItem: (k) => void data.delete(k),
    setItem: (k, v) => void data.set(k, String(v)),
  };
}

/** Emulate the width of the window. "compact" has room for one side panel only. */
export function setViewport(width: "narrow" | "compact" | "wide") {
  const matching = { narrow: [NARROW_QUERY, COMPACT_QUERY], compact: [COMPACT_QUERY], wide: [] }[width];
  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    writable: true,
    value: (query: string) => ({
      matches: (matching as string[]).includes(query),
      media: query,
      onchange: null,
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
      addListener: () => undefined,
      removeListener: () => undefined,
      dispatchEvent: () => false,
    }),
  });
}
