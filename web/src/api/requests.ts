/**
 * The request bodies this page sends, built from the answer settings. Pure functions
 * whose only imports are types, so a script can build the very same request (the edge
 * cache is keyed on the body).
 */

import type { ChatCompletionRequest, ChatMessage, GenerateRequest } from "./types";

export type EndpointMode = "generate" | "chat";

export interface AnswerSettings {
  mode: EndpointMode;
  stream: boolean;
  temperature: number;
  topP: number;
  maxNewTokens: number;
  /** null: let the server decide (its RAG_ENABLED default). */
  useRetrieval: boolean | null;
}

export const DEFAULT_ANSWER_SETTINGS: AnswerSettings = {
  mode: "generate",
  stream: true,
  // Greedy decoding: the server's default, and what makes an answer cacheable.
  temperature: 0,
  topP: 0.9,
  // The server's default too. No answer of the evaluation is longer.
  maxNewTokens: 384,
  useRetrieval: null,
};

export const MODEL_ID = "fastapi-assistant";

/** The body of `POST /generate`. */
export function generateRequest(question: string, settings: AnswerSettings): GenerateRequest {
  return {
    question,
    temperature: settings.temperature,
    top_p: settings.topP,
    max_new_tokens: settings.maxNewTokens,
    ...(settings.stream ? { stream: true } : {}),
    ...(settings.useRetrieval === null ? {} : { use_retrieval: settings.useRetrieval }),
  };
}

/** The body of `POST /v1/chat/completions`. */
export function chatRequest(
  messages: ChatMessage[],
  settings: AnswerSettings,
): ChatCompletionRequest {
  return {
    model: MODEL_ID,
    messages,
    temperature: settings.temperature,
    top_p: settings.topP,
    max_tokens: settings.maxNewTokens,
    ...(settings.stream ? { stream: true } : {}),
  };
}

export function endpointPath(mode: EndpointMode): string {
  return mode === "generate" ? "/generate" : "/v1/chat/completions";
}
