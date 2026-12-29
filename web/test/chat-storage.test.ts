import { describe, expect, it } from "vitest";

import {
  CHAT_KEY_PREFIX,
  MAX_CHARS,
  MAX_CHATS,
  OLD_CONVERSATION_KEY,
  forgetOldConversation,
  loadActiveChat,
  loadChats,
  parseChat,
  readOldConversation,
  removeChat,
  saveActiveChat,
  saveChat,
} from "../src/state/chatStorage";
import { WRONG_ARGUMENT, answered, chatOf, checkOf, memoryStorage } from "./helpers";

const chat = (id: string, updatedAt = 1000, text = "a") =>
  chatOf(id, [answered(`question ${id}`, text)], { updatedAt });

describe("saved chats", () => {
  it("are loaded as they were, newest first", () => {
    const storage = memoryStorage();
    const chats = [chat("old", 1), chat("new", 2)];
    for (const c of chats) expect(saveChat(c, chats, storage)).toEqual({ saved: true, dropped: [] });
    expect(loadChats(storage)).toEqual([chats[1], chats[0]]);
    removeChat("old", storage);
    expect(loadChats(storage).map((c) => c.id)).toEqual(["new"]);
  });

  it("end an answer that was cut short by the page closing", () => {
    const storage = memoryStorage();
    const running = chatOf("c", [answered("q", "half", { status: "streaming", finishReason: null })]);
    saveChat(running, [running], storage);
    expect(loadChats(storage)[0]?.exchanges[0]?.versions[0]).toMatchObject({
      content: "half",
      status: "stopped",
      finishReason: "interrupted",
    });
  });

  it("keep the check of an answer's code", () => {
    const storage = memoryStorage();
    const checked = chatOf("c", [
      answered("q", "a", { apiCheck: checkOf(WRONG_ARGUMENT) }),
      answered("q", "b", { apiCheck: checkOf() }),
    ]);
    saveChat(checked, [checked], storage);
    expect(loadChats(storage)).toEqual([checked]);
  });

  it("load without a check when they are older than it, or when it is damaged", () => {
    const { apiCheck: _, ...old } = answered("q", "a");
    const saved = (answer: object) =>
      JSON.stringify({ version: 1, ...chatOf("c", []), exchanges: [{ id: "x", versions: [answer], shown: 0 }] });
    expect(saved(old)).not.toContain("apiCheck");
    for (const answer of [old, { ...old, apiCheck: { problems: "many" } }]) {
      expect(parseChat(saved(answer))?.exchanges[0]?.versions[0]).toStrictEqual({ ...old, apiCheck: null });
    }
  });

  it("make room by count: the oldest goes first", () => {
    const storage = memoryStorage();
    const chats = Array.from({ length: MAX_CHATS + 1 }, (_, i) => chat(`c${i}`, i));
    const dropped = chats.flatMap((c, i) => saveChat(c, chats.slice(0, i + 1), storage).dropped);
    expect(dropped).toEqual(["c0"]);
    expect(loadChats(storage)).toHaveLength(MAX_CHATS);
  });

  it("make room by size", () => {
    const storage = memoryStorage();
    const big = "x".repeat(MAX_CHARS * 0.4);
    const chats = [chat("a", 1, big), chat("b", 2, big), chat("c", 3, big)];
    const dropped = chats.flatMap((c, i) => saveChat(c, chats.slice(0, i + 1), storage).dropped);
    expect(dropped).toEqual(["a"]);
    expect(loadChats(storage).map((c) => c.id)).toEqual(["c", "b"]);
  });

  it("make room when the browser's quota ends earlier", () => {
    const storage = memoryStorage();
    const chats = [chat("a", 1), chat("b", 2), chat("c", 3)];
    const set = storage.setItem.bind(storage);
    storage.setItem = (key, value) => {
      if (storage.length >= 2 && storage.getItem(key) === null) throw new Error("QuotaExceededError");
      set(key, value);
    };
    const results = chats.map((c, i) => saveChat(c, chats.slice(0, i + 1), storage));
    expect(results.at(-1)).toEqual({ saved: true, dropped: ["a"] });
  });

  it("say so when nothing can be stored", () => {
    const c = chat("a");
    expect(saveChat(c, [c], null).saved).toBe(false);
    const full = memoryStorage();
    full.setItem = () => {
      throw new Error("QuotaExceededError");
    };
    expect(saveChat(c, [c], full)).toEqual({ saved: false, dropped: [] });
    const blocked = memoryStorage();
    blocked.getItem = () => {
      throw new Error("SecurityError");
    };
    blocked.setItem = blocked.getItem as Storage["setItem"];
    expect(saveChat(c, [c], blocked).saved).toBe(false);
    expect(loadChats(null)).toEqual([]);
  });

  it("are skipped when damaged or written by another version", () => {
    const storage = memoryStorage();
    const good = chat("good");
    saveChat(good, [good], storage);
    storage.setItem(`${CHAT_KEY_PREFIX}bad`, "{not json");
    storage.setItem(`${CHAT_KEY_PREFIX}future`, JSON.stringify({ version: 9, ...good, id: "future" }));
    storage.setItem(`${CHAT_KEY_PREFIX}empty`, JSON.stringify({ version: 1, ...good, exchanges: [] }));
    storage.setItem("something-else", "1");
    expect(loadChats(storage).map((c) => c.id)).toEqual(["good"]);
    expect(parseChat(null)).toBeNull();
    expect(parseChat(JSON.stringify({ version: 1, ...good, exchanges: [{ id: "x", shown: 0, versions: [{}] }] }))).toBeNull();
  });
});

describe("the chat on screen", () => {
  it("is remembered per tab, and a new chat is not", () => {
    const session = memoryStorage();
    saveActiveChat("c", session);
    expect(loadActiveChat(session)).toBe("c");
    saveActiveChat(null, session);
    expect(loadActiveChat(session)).toBeNull();
    expect(loadActiveChat(null)).toBeNull();
  });
});

describe("the conversation of an earlier version", () => {
  const turn = (extra: object) => ({
    id: "a",
    role: "assistant",
    content: "Use `status_code`.",
    status: "done",
    error: null,
    finishReason: "stop",
    usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 },
    sources: [],
    requestId: "r1",
    modelVersion: "v1",
    startedAt: 1000,
    firstTokenAt: 1100,
    finishedAt: 2000,
    feedback: 1,
    ...extra,
  });

  it("becomes a chat", () => {
    const session = memoryStorage();
    session.setItem(
      OLD_CONVERSATION_KEY,
      JSON.stringify([
        { id: "u", role: "user", content: "first" },
        turn({}),
        { id: "u2", role: "user", content: "second" },
        turn({ status: "error", content: "", error: "Queue full", errorType: "rate_limit", startedAt: 5000, feedback: null }),
      ]),
    );
    const old = readOldConversation(session);
    expect(old).toMatchObject({ title: "first", createdAt: 1000, updatedAt: 5000 });
    expect(old?.exchanges.map((x) => x.versions[0])).toMatchObject([
      { question: "first", content: "Use `status_code`.", rating: 1, requestId: "r1", settings: null },
      { question: "second", status: "error", error: { message: "Queue full", type: "rate_limit" } },
    ]);
    // It must be readable once it is saved in the new form.
    const storage = memoryStorage();
    if (old) saveChat(old, [old], storage);
    expect(loadChats(storage)).toEqual([old]);
    forgetOldConversation(session);
    expect(readOldConversation(session)).toBeNull();
  });

  it("is ignored when it is damaged", () => {
    const session = memoryStorage();
    for (const value of ["{not json", "{}", "[]", '[{"role":"user"},{"role":"assistant"}]']) {
      session.setItem(OLD_CONVERSATION_KEY, value);
      expect(readOldConversation(session)).toBeNull();
    }
    expect(readOldConversation(null)).toBeNull();
  });
});
