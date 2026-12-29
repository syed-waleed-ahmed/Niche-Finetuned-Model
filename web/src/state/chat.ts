/**
 * The chats and the reducer that changes them. A chat is a list of exchanges; an
 * exchange holds every version of one question and its answer (a regenerated answer or
 * an edited question adds a version) and says which one is shown. Free of React and of
 * storage, so it is easy to test.
 */

import type { ResponseMeta } from "../api/client";
import type { AnswerSettings } from "../api/requests";
import type { ApiCheck, ChatMessage, Source, Usage } from "../api/types";

export type AnswerStatus = "pending" | "streaming" | "done" | "error" | "stopped";

export interface Failure {
  message: string;
  type: string;
  /** The HTTP status, or 0 when no response arrived. */
  status: number;
}

export interface Answer {
  id: string;
  /** The question as asked for this version. */
  question: string;
  content: string;
  status: AnswerStatus;
  error: Failure | null;
  meta: ResponseMeta | null;
  finishReason: string | null;
  usage: Usage | null;
  sources: Source[];
  /** Null when the code of this answer was not checked. */
  apiCheck: ApiCheck | null;
  requestId: string | null;
  modelVersion: string | null;
  /** The settings as sent. Null for a conversation saved before they were kept. */
  settings: AnswerSettings | null;
  /** The temperature was raised from 0, because greedy decoding repeats its answer. */
  resampled: boolean;
  /** How often the request was sent: a 429 or 503 is repeated. */
  attempts: number;
  /** When the last attempt was sent. */
  startedAt: number;
  firstTokenAt: number | null;
  finishedAt: number | null;
  rating: 1 | -1 | null;
  /** The server no longer knows this answer, so it cannot be rated. */
  ratingClosed: boolean;
}

export interface Exchange {
  id: string;
  versions: Answer[];
  shown: number;
}

export interface Chat {
  id: string;
  title: string;
  createdAt: number;
  /** When the last question was sent; chats are listed by it. */
  updatedAt: number;
  exchanges: Exchange[];
}

export interface ChatsState {
  chats: Chat[];
  /** Null: a new chat, which exists only once its first question is sent. */
  activeId: string | null;
}

export type ChatAction =
  | { type: "ask"; chatId: string; exchangeId: string; answer: Answer; at: number }
  | { type: "version"; chatId: string; exchangeId: string; answer: Answer; at: number }
  | { type: "attempt"; chatId: string; answerId: string; at: number }
  | { type: "meta"; chatId: string; answerId: string; meta: ResponseMeta }
  | { type: "delta"; chatId: string; answerId: string; text: string; at: number }
  | {
      type: "done";
      chatId: string;
      answerId: string;
      at: number;
      finishReason: string;
      usage: Usage | null;
      sources: Source[];
      apiCheck: ApiCheck | null;
      requestId: string | null;
      modelVersion: string | null;
    }
  | { type: "failed"; chatId: string; answerId: string; at: number; error: Failure }
  | { type: "stopped"; chatId: string; answerId: string; at: number }
  | { type: "rated"; chatId: string; answerId: string; rating: 1 | -1 | "closed" }
  | { type: "show"; chatId: string; exchangeId: string; index: number }
  | { type: "open"; chatId: string | null }
  | { type: "rename"; chatId: string; title: string }
  | { type: "remove"; chatIds: string[] }
  | { type: "put"; chat: Chat };

export const MAX_TITLE = 80;

export function newId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) return crypto.randomUUID();
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export function newAnswer(
  question: string,
  settings: AnswerSettings | null,
  at: number,
  resampled = false,
): Answer {
  return {
    id: newId(),
    question,
    content: "",
    status: "pending",
    error: null,
    meta: null,
    finishReason: null,
    usage: null,
    sources: [],
    apiCheck: null,
    requestId: null,
    modelVersion: null,
    settings,
    resampled,
    attempts: 1,
    startedAt: at,
    firstTokenAt: null,
    finishedAt: null,
    rating: null,
    ratingClosed: false,
  };
}

/** A chat's first title: the start of its first question, on one line. */
export function titleFrom(question: string): string {
  const line = question.replace(/\s+/g, " ").trim();
  return line.length <= MAX_TITLE ? line : `${line.slice(0, MAX_TITLE - 1).trimEnd()}…`;
}

export function isRunning(answer: Answer): boolean {
  return answer.status === "pending" || answer.status === "streaming";
}

/** The version of an exchange that is on screen. */
export function shownAnswer(exchange: Exchange): Answer {
  const answer = exchange.versions[exchange.shown] ?? exchange.versions.at(-1);
  if (!answer) throw new Error("an exchange has at least one version");
  return answer;
}

export function lastExchange(chat: Chat | null | undefined): Exchange | null {
  return chat?.exchanges.at(-1) ?? null;
}

/** The answer being written in this chat, if there is one. */
export function runningAnswer(chat: Chat | null | undefined): Answer | null {
  return lastExchange(chat)?.versions.find(isRunning) ?? null;
}

function mapChat(state: ChatsState, chatId: string, update: (chat: Chat) => Chat): ChatsState {
  return { ...state, chats: state.chats.map((c) => (c.id === chatId ? update(c) : c)) };
}

function mapAnswer(
  state: ChatsState,
  { chatId, answerId }: { chatId: string; answerId: string },
  update: (answer: Answer) => Answer,
): ChatsState {
  return mapChat(state, chatId, (chat) => ({
    ...chat,
    exchanges: chat.exchanges.map((x) =>
      x.versions.some((v) => v.id === answerId)
        ? { ...x, versions: x.versions.map((v) => (v.id === answerId ? update(v) : v)) }
        : x,
    ),
  }));
}

export function chatsReducer(state: ChatsState, action: ChatAction): ChatsState {
  switch (action.type) {
    case "ask": {
      const exchange: Exchange = { id: action.exchangeId, versions: [action.answer], shown: 0 };
      if (!state.chats.some((c) => c.id === action.chatId)) {
        const chat: Chat = {
          id: action.chatId,
          title: titleFrom(action.answer.question),
          createdAt: action.at,
          updatedAt: action.at,
          exchanges: [exchange],
        };
        return { chats: [chat, ...state.chats], activeId: chat.id };
      }
      return mapChat(state, action.chatId, (chat) => ({
        ...chat,
        updatedAt: action.at,
        exchanges: [...chat.exchanges, exchange],
      }));
    }
    case "version":
      return mapChat(state, action.chatId, (chat) => ({
        ...chat,
        updatedAt: action.at,
        exchanges: chat.exchanges.map((x) => {
          if (x.id !== action.exchangeId) return x;
          // A failure without any text is not worth a version of its own.
          const kept = x.versions.filter((v) => v.content !== "" || v.status === "done");
          return { ...x, versions: [...kept, action.answer], shown: kept.length };
        }),
      }));
    case "attempt":
      return mapAnswer(state, action, (a) => ({
        ...a,
        status: "pending",
        meta: null,
        attempts: a.attempts + 1,
        startedAt: action.at,
      }));
    case "meta":
      return mapAnswer(state, action, (a) => ({ ...a, meta: action.meta, status: "streaming" }));
    case "delta":
      return mapAnswer(state, action, (a) => ({
        ...a,
        content: a.content + action.text,
        status: "streaming",
        firstTokenAt: a.firstTokenAt ?? action.at,
      }));
    case "done":
      return mapAnswer(state, action, (a) => ({
        ...a,
        status: "done",
        finishedAt: action.at,
        finishReason: action.finishReason,
        usage: action.usage,
        sources: action.sources,
        apiCheck: action.apiCheck,
        requestId: action.requestId ?? a.meta?.requestId ?? null,
        modelVersion: action.modelVersion,
      }));
    case "failed":
      return mapAnswer(state, action, (a) => ({
        ...a,
        status: "error",
        finishedAt: action.at,
        error: action.error,
      }));
    case "stopped":
      return mapAnswer(state, action, (a) => ({
        ...a,
        status: "stopped",
        finishedAt: action.at,
        finishReason: "cancelled",
        requestId: a.meta?.requestId ?? null,
      }));
    case "rated":
      return mapAnswer(state, action, (a) =>
        action.rating === "closed"
          ? { ...a, ratingClosed: true }
          : { ...a, rating: action.rating },
      );
    case "show":
      return mapChat(state, action.chatId, (chat) => ({
        ...chat,
        exchanges: chat.exchanges.map((x) =>
          x.id === action.exchangeId && x.versions[action.index] ? { ...x, shown: action.index } : x,
        ),
      }));
    case "open":
      return { ...state, activeId: action.chatId };
    case "rename": {
      const title = titleFrom(action.title);
      return title ? mapChat(state, action.chatId, (chat) => ({ ...chat, title })) : state;
    }
    case "remove":
      return {
        chats: state.chats.filter((c) => !action.chatIds.includes(c.id)),
        activeId: state.activeId && action.chatIds.includes(state.activeId) ? null : state.activeId,
      };
    case "put":
      return state.chats.some((c) => c.id === action.chat.id)
        ? mapChat(state, action.chat.id, () => action.chat)
        : { ...state, chats: [...state.chats, action.chat] };
  }
}

/** `/v1` history from earlier exchanges: the shown versions that have an answer. */
export function historyFrom(exchanges: Exchange[]): ChatMessage[] {
  return exchanges.map(shownAnswer).flatMap((a): ChatMessage[] =>
    (a.status === "done" || a.status === "stopped") && a.content.trim()
      ? [
          { role: "user", content: a.question },
          { role: "assistant", content: a.content },
        ]
      : [],
  );
}

/** The chat with an answer that will never go on (reload, delete and undo) ended. */
export function endUnfinished(chat: Chat): Chat {
  if (!runningAnswer(chat)) return chat;
  return {
    ...chat,
    exchanges: chat.exchanges.map((x) => ({
      ...x,
      versions: x.versions.map((v) =>
        isRunning(v)
          ? { ...v, status: "stopped", finishReason: "interrupted" }
          : v,
      ),
    })),
  };
}
