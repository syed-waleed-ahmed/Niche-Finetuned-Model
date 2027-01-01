/**
 * Answers from another model while the service with the fine-tuned one cannot be reached.
 *
 * Workers AI runs that model, on the free daily allowance of the account. It answers from
 * what it learned in training: there is no documentation in the prompt and no check of the
 * code. So every answer names the model that wrote it, and none goes into the shared cache.
 *
 * An answer is sent in one piece, also to a client that asked for a stream. Passing it on
 * token by token would take code that runs for every chunk (see src/stream.ts).
 */

import { parseJsonObject } from "./cache";

/** The part of the Workers AI binding that is used here. */
export interface WorkersAi {
  run(
    model: string,
    inputs: Record<string, unknown>,
    options?: { signal?: AbortSignal },
  ): Promise<unknown>;
}

/** The same as SYSTEM_PROMPT in src/fastapi_assistant/prompts.py; a test there compares them. */
const SYSTEM_PROMPT =
  "You are a senior Python engineer specialized in the FastAPI web framework. " +
  "Answer questions concisely and correctly, and include minimal runnable code " +
  "examples where they help. If a question is outside FastAPI, say so briefly.";

/** As the live service, which lowers a higher limit to this one. */
const MAX_TOKENS = 384;
/** Of all turns together. It bounds what one question takes from the daily allowance. */
const MAX_CHARS = 8_000;
const TIMEOUT_MS = 45_000;

/** What a client may ask for that this model is not asked to do. */
const UNSUPPORTED_FIELDS = ["stop", "tools", "functions", "response_format"];

interface Turn {
  role: "user" | "assistant";
  content: string;
}

export interface BackupQuestion {
  turns: Turn[];
  maxTokens: number;
  temperature: number;
  stream: boolean;
  withUsage: boolean;
}

export interface BackupAnswer {
  text: string;
  finishReason: "stop" | "length";
  usage: { prompt_tokens: number; completion_tokens: number; total_tokens: number };
}

/** A control token of a chat template that somebody typed becomes ordinary text. */
function neutralizeMarkers(text: string): string {
  return text.replace(/<\|([^\s<>|]+)\|>/g, "<| $1 |>");
}

/** The newest turns that fit, from a user's question to a user's question; null without one. */
function newestTurns(messages: unknown): Turn[] | null {
  if (!Array.isArray(messages)) return null;
  const turns: Turn[] = [];
  let chars = 0;
  for (const message of messages.toReversed()) {
    const { role, content } = (message ?? {}) as Record<string, unknown>;
    if (role !== "user" && role !== "assistant") continue;
    if (typeof content !== "string") return null;
    chars += content.length;
    if (chars > MAX_CHARS) break;
    turns.unshift({ role, content: neutralizeMarkers(content) });
  }
  while (turns[0]?.role === "assistant") turns.shift();
  const last = turns.at(-1);
  return last?.role === "user" && last.content.trim() ? turns : null;
}

/** What a request asks the model, or null when this module cannot answer it. */
export function readQuestion(pathname: string, body: ArrayBuffer | null): BackupQuestion | null {
  const request = parseJsonObject(body);
  if (!request || UNSUPPORTED_FIELDS.some((field) => request[field])) return null;
  const turns = newestTurns(
    pathname === "/generate"
      ? [{ role: "user", content: request["question"] }]
      : request["messages"],
  );
  if (!turns) return null;
  const limit = Number(
    request["max_new_tokens"] ?? request["max_completion_tokens"] ?? request["max_tokens"],
  );
  const temperature = Number(request["temperature"] ?? 0);
  const streamOptions = request["stream_options"] as { include_usage?: unknown } | null | undefined;
  return {
    turns,
    maxTokens: limit >= 1 ? Math.min(Math.floor(limit), MAX_TOKENS) : MAX_TOKENS,
    temperature: temperature >= 0 && temperature <= 2 ? temperature : 0,
    stream: request["stream"] === true,
    withUsage: streamOptions?.include_usage === true,
  };
}

/** Rejects when the model gives no answer, for example because the allowance is used up. */
export async function askBackup(
  ai: WorkersAi,
  model: string,
  question: BackupQuestion,
): Promise<BackupAnswer> {
  const reply = (await ai.run(
    model,
    {
      messages: [{ role: "system", content: SYSTEM_PROMPT }, ...question.turns],
      max_tokens: question.maxTokens,
      temperature: question.temperature,
    },
    { signal: AbortSignal.timeout(TIMEOUT_MS) },
  )) as { response?: unknown; usage?: Partial<BackupAnswer["usage"]> } | null;
  const text = reply?.response;
  if (typeof text !== "string" || !text.trim()) throw new Error("the backup gave no text");
  const prompt = reply?.usage?.prompt_tokens ?? 0;
  const completion = reply?.usage?.completion_tokens ?? 0;
  return {
    text,
    finishReason: completion >= question.maxTokens ? "length" : "stop",
    usage: {
      prompt_tokens: prompt,
      completion_tokens: completion,
      total_tokens: prompt + completion,
    },
  };
}

/** `@cf/qwen/qwen2.5-coder-32b-instruct` without the path. */
function shortName(model: string): string {
  return model.slice(model.lastIndexOf("/") + 1);
}

function sse(data: unknown, event = ""): string {
  const payload = typeof data === "string" ? data : JSON.stringify(data);
  return `${event && `event: ${event}\n`}data: ${payload}\n\n`;
}

/** The body the endpoint would have sent: JSON, or the whole text of an event stream. */
export function renderAnswer(
  pathname: string,
  question: BackupQuestion,
  answer: BackupAnswer,
  about: { model: string; requestId: string; now: number },
): string {
  const { text, finishReason, usage } = answer;
  const name = shortName(about.model);
  if (pathname === "/generate") {
    const end = {
      finish_reason: finishReason,
      usage,
      sources: [],
      api_check: null,
      request_id: about.requestId,
      model_version: name,
    };
    if (question.stream) return sse({ delta: text }, "token") + sse(end, "done");
    const asked = question.turns[0]?.content;
    return JSON.stringify({ question: asked, answer: text, model: name, uses_adapter: false, ...end });
  }
  const base = {
    id: `chatcmpl-${about.requestId}`,
    created: Math.floor(about.now / 1000),
    model: name,
  };
  if (!question.stream) {
    const message = { role: "assistant", content: text };
    return JSON.stringify({
      ...base,
      object: "chat.completion",
      choices: [{ index: 0, message, finish_reason: finishReason }],
      usage,
    });
  }
  const chunk = (choices: unknown[], extra: Record<string, unknown> = {}): string =>
    sse({ ...base, object: "chat.completion.chunk", choices, ...extra });
  const delta = { role: "assistant", content: text };
  return (
    chunk([{ index: 0, delta, finish_reason: null }]) +
    chunk([{ index: 0, delta: {}, finish_reason: finishReason }]) +
    (question.withUsage ? chunk([], { usage }) : "") +
    sse("[DONE]")
  );
}

/** What `/health` says while this model answers. A monitor sees the outage in `status`. */
export function renderHealth(model: string): string {
  return JSON.stringify({
    status: "backup",
    model_loaded: true,
    uses_adapter: false,
    backend: "workers-ai",
    model_version: shortName(model),
    load_state: "ready",
    access: "public",
  });
}
