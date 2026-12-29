/**
 * Chats in localStorage, one key per chat: a finished answer rewrites one chat rather
 * than all of them, and two open tabs do not overwrite each other's chats. The chat on
 * screen is remembered per tab, in sessionStorage. No credentials are stored here (the
 * API key lives with the settings).
 */

import { parseApiCheck } from "../api/check";
import type { ResponseMeta } from "../api/client";
import type { Source, Usage } from "../api/types";
import {
  endUnfinished,
  newAnswer,
  newId,
  titleFrom,
  type Answer,
  type AnswerStatus,
  type Chat,
  type Exchange,
} from "./chat";

const VERSION = 1;
export const CHAT_KEY_PREFIX = "fastapi-assistant.chat.v1.";
export const ACTIVE_CHAT_KEY = "fastapi-assistant.active-chat.v1";
/** The single conversation that earlier versions kept in sessionStorage. */
export const OLD_CONVERSATION_KEY = "fastapi-assistant:conversation:v1";

/** Past either limit the oldest chats go first. */
export const MAX_CHATS = 100;
/** Characters of JSON; browsers allow about 2.5 to 5 million per site. */
export const MAX_CHARS = 2_000_000;

const STATUSES: ReadonlySet<string> = new Set<AnswerStatus>([
  "pending",
  "streaming",
  "done",
  "error",
  "stopped",
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isAnswer(value: unknown): value is Answer {
  return (
    isRecord(value) &&
    typeof value["id"] === "string" &&
    typeof value["question"] === "string" &&
    typeof value["content"] === "string" &&
    typeof value["startedAt"] === "number" &&
    STATUSES.has(String(value["status"])) &&
    Array.isArray(value["sources"])
  );
}

function isExchange(value: unknown): value is Exchange {
  return (
    isRecord(value) &&
    typeof value["id"] === "string" &&
    typeof value["shown"] === "number" &&
    Array.isArray(value["versions"]) &&
    value["versions"].length > 0 &&
    value["versions"].every(isAnswer)
  );
}

/** Answers saved by earlier versions have no check of their code. */
function withCheck(exchange: Exchange): Exchange {
  return {
    ...exchange,
    versions: exchange.versions.map((v) => ({ ...v, apiCheck: parseApiCheck(v.apiCheck) })),
  };
}

/** A stored chat, or null when the text is not one that this version can read. */
export function parseChat(raw: string | null): Chat | null {
  if (!raw) return null;
  try {
    const value: unknown = JSON.parse(raw);
    if (!isRecord(value) || value["version"] !== VERSION) return null;
    const { id, title, createdAt, updatedAt, exchanges } = value;
    if (
      typeof id !== "string" ||
      typeof title !== "string" ||
      typeof createdAt !== "number" ||
      typeof updatedAt !== "number" ||
      !Array.isArray(exchanges) ||
      !exchanges.length ||
      !exchanges.every(isExchange)
    ) {
      return null;
    }
    // No request outlives its page, so an answer saved half-written has ended.
    return endUnfinished({
      id,
      title,
      createdAt,
      updatedAt,
      exchanges: exchanges.map(withCheck),
    });
  } catch {
    return null;
  }
}

function chatKeys(storage: Storage): string[] {
  const keys: string[] = [];
  for (let i = 0; i < storage.length; i++) {
    const key = storage.key(i);
    if (key?.startsWith(CHAT_KEY_PREFIX)) keys.push(key);
  }
  return keys;
}

export function loadChats(storage: Storage | null): Chat[] {
  if (!storage) return [];
  try {
    return chatKeys(storage)
      .map((key) => parseChat(storage.getItem(key)))
      .filter((chat) => chat !== null)
      .sort((a, b) => b.updatedAt - a.updatedAt);
  } catch {
    return [];
  }
}

export function removeChat(id: string, storage: Storage | null): void {
  try {
    storage?.removeItem(CHAT_KEY_PREFIX + id);
  } catch {
    // Storage is blocked: there was nothing to remove.
  }
}

export interface SaveResult {
  saved: boolean;
  /** Chats deleted to make room, oldest first. */
  dropped: string[];
}

/** Save one chat, deleting the oldest others while the limits or the quota are exceeded. */
export function saveChat(chat: Chat, all: readonly Chat[], storage: Storage | null): SaveResult {
  const dropped: string[] = [];
  if (!storage) return { saved: false, dropped };
  const oldest = all.filter((c) => c.id !== chat.id).sort((a, b) => a.updatedAt - b.updatedAt);
  const dropOldest = (): boolean => {
    const next = oldest.shift();
    if (!next) return false;
    removeChat(next.id, storage);
    dropped.push(next.id);
    return true;
  };

  const text = JSON.stringify({ version: VERSION, ...chat });
  try {
    const sizes = new Map(
      oldest.map((c) => [c.id, storage.getItem(CHAT_KEY_PREFIX + c.id)?.length ?? 0]),
    );
    let total = text.length + [...sizes.values()].reduce((sum, n) => sum + n, 0);
    while (oldest.length && (oldest.length + 1 > MAX_CHATS || total > MAX_CHARS)) {
      total -= sizes.get(oldest[0]?.id ?? "") ?? 0;
      dropOldest();
    }
  } catch {
    return { saved: false, dropped };
  }
  for (;;) {
    try {
      storage.setItem(CHAT_KEY_PREFIX + chat.id, text);
      return { saved: true, dropped };
    } catch {
      // The quota is shared with the rest of the site, so it can end before MAX_CHARS.
      if (!storageHasChats(storage) || !dropOldest()) return { saved: false, dropped };
    }
  }
}

function storageHasChats(storage: Storage): boolean {
  try {
    return chatKeys(storage).length > 0;
  } catch {
    return false;
  }
}

export function loadActiveChat(storage: Storage | null): string | null {
  try {
    return storage?.getItem(ACTIVE_CHAT_KEY) ?? null;
  } catch {
    return null;
  }
}

export function saveActiveChat(id: string | null, storage: Storage | null): void {
  try {
    if (id) storage?.setItem(ACTIVE_CHAT_KEY, id);
    else storage?.removeItem(ACTIVE_CHAT_KEY);
  } catch {
    // Blocked storage: a reload opens a new chat instead.
  }
}

// -- the conversation of earlier versions ------------------------------------------

function oldAnswer(question: string, turn: Record<string, unknown>): Answer {
  const text = (key: string) => (typeof turn[key] === "string" ? (turn[key] as string) : null);
  const time = (key: string) => (typeof turn[key] === "number" ? (turn[key] as number) : null);
  const status = turn["status"] as AnswerStatus;
  return {
    ...newAnswer(question, null, time("startedAt") ?? Date.now()),
    content: text("content") ?? "",
    status,
    error:
      status === "error"
        ? {
            message: text("error") ?? "The request failed",
            type: text("errorType") ?? "server_error",
            status: 0,
          }
        : null,
    meta: isRecord(turn["meta"]) ? (turn["meta"] as unknown as ResponseMeta) : null,
    finishReason: text("finishReason"),
    usage: isRecord(turn["usage"]) ? (turn["usage"] as unknown as Usage) : null,
    sources: Array.isArray(turn["sources"]) ? (turn["sources"] as Source[]) : [],
    requestId: text("requestId"),
    modelVersion: text("modelVersion"),
    firstTokenAt: time("firstTokenAt"),
    finishedAt: time("finishedAt"),
    rating: turn["feedback"] === 1 || turn["feedback"] === -1 ? turn["feedback"] : null,
  };
}

/** The conversation an earlier version left in this tab, as a chat; null without one. */
export function readOldConversation(session: Storage | null): Chat | null {
  try {
    const turns: unknown = JSON.parse(session?.getItem(OLD_CONVERSATION_KEY) ?? "null");
    if (!Array.isArray(turns)) return null;
    const exchanges: Exchange[] = [];
    for (let i = 0; i + 1 < turns.length; i += 2) {
      const user: unknown = turns[i];
      const reply: unknown = turns[i + 1];
      if (
        !isRecord(user) ||
        !isRecord(reply) ||
        typeof user["content"] !== "string" ||
        !["done", "stopped", "error"].includes(String(reply["status"]))
      ) {
        return null;
      }
      exchanges.push({ id: newId(), versions: [oldAnswer(user["content"], reply)], shown: 0 });
    }
    const first = exchanges[0]?.versions[0];
    const last = exchanges.at(-1)?.versions[0];
    if (!first || !last) return null;
    return {
      id: newId(),
      title: titleFrom(first.question),
      createdAt: first.startedAt,
      updatedAt: last.startedAt,
      exchanges,
    };
  } catch {
    return null;
  }
}

export function forgetOldConversation(session: Storage | null): void {
  try {
    session?.removeItem(OLD_CONVERSATION_KEY);
  } catch {
    // Blocked storage held no conversation.
  }
}
