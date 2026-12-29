import { describe, expect, it } from "vitest";

import { DEFAULT_ANSWER_SETTINGS } from "../src/api/requests";
import {
  MAX_TITLE,
  chatsReducer,
  endUnfinished,
  historyFrom,
  newAnswer,
  runningAnswer,
  shownAnswer,
  titleFrom,
  type Answer,
  type ChatsState,
} from "../src/state/chat";
import { MISSING_IMPORT, WRONG_ARGUMENT, answered, chatOf, checkOf } from "./helpers";

const EMPTY: ChatsState = { chats: [], activeId: null };

const meta = {
  status: 200,
  requestId: "hdr-id",
  cache: "MISS",
  servedBy: "origin-0",
  processTimeMs: 12,
  rateLimit: { limit: null, remaining: null, reset: null },
  retryAfterS: null,
};

function asked(question = "q"): { state: ChatsState; answer: Answer; target: { chatId: string; answerId: string } } {
  const answer = newAnswer(question, DEFAULT_ANSWER_SETTINGS, 1000);
  const state = chatsReducer(EMPTY, { type: "ask", chatId: "c", exchangeId: "x", answer, at: 1000 });
  return { state, answer, target: { chatId: "c", answerId: answer.id } };
}

function latest(state: ChatsState): Answer {
  const exchange = state.chats[0]?.exchanges.at(-1);
  if (!exchange) throw new Error("no exchange");
  return shownAnswer(exchange);
}

const done = {
  finishReason: "stop",
  usage: null,
  sources: [],
  apiCheck: null,
  requestId: null,
  modelVersion: null,
};

describe("asking", () => {
  it("creates the chat with its first question, named after it", () => {
    const { state } = asked("How do I\n return a 201?");
    expect(state.activeId).toBe("c");
    expect(state.chats).toHaveLength(1);
    expect(state.chats[0]?.title).toBe("How do I return a 201?");
    expect(runningAnswer(state.chats[0])?.status).toBe("pending");
  });

  it("adds later questions to the same chat and keeps its title", () => {
    const { state } = asked("first");
    const answer = newAnswer("second", DEFAULT_ANSWER_SETTINGS, 5000);
    const next = chatsReducer(state, { type: "ask", chatId: "c", exchangeId: "x2", answer, at: 5000 });
    expect(next.chats).toHaveLength(1);
    expect(next.chats[0]).toMatchObject({ title: "first", updatedAt: 5000 });
    expect(next.chats[0]?.exchanges).toHaveLength(2);
  });

  it("shortens a long title", () => {
    const title = titleFrom("word ".repeat(60));
    expect(title.length).toBeLessThanOrEqual(MAX_TITLE);
    expect(title.endsWith("…")).toBe(true);
  });
});

describe("an answer being written", () => {
  it("accumulates deltas and records the first-token time", () => {
    const { state, target } = asked();
    let next = chatsReducer(state, { type: "meta", ...target, meta });
    next = chatsReducer(next, { type: "delta", ...target, text: "Hel", at: 1200 });
    next = chatsReducer(next, { type: "delta", ...target, text: "lo", at: 1300 });
    expect(latest(next)).toMatchObject({ content: "Hello", status: "streaming", firstTokenAt: 1200 });
    expect(latest(next).meta?.requestId).toBe("hdr-id");
  });

  it("falls back to the header request id when the end carries none", () => {
    const { state, target } = asked();
    let next = chatsReducer(state, { type: "meta", ...target, meta });
    next = chatsReducer(next, { type: "done", ...target, at: 2000, ...done });
    expect(latest(next)).toMatchObject({ status: "done", requestId: "hdr-id", finishedAt: 2000 });
  });

  it("is marked as cancelled when it is stopped, with the text so far", () => {
    const { state, target } = asked();
    let next = chatsReducer(state, { type: "delta", ...target, text: "partial", at: 1100 });
    next = chatsReducer(next, { type: "stopped", ...target, at: 1500 });
    expect(latest(next)).toMatchObject({ status: "stopped", finishReason: "cancelled", content: "partial" });
  });

  it("counts attempts, and times the last one", () => {
    const { state, target } = asked();
    let next = chatsReducer(state, { type: "meta", ...target, meta });
    next = chatsReducer(next, { type: "attempt", ...target, at: 9000 });
    expect(latest(next)).toMatchObject({ status: "pending", meta: null, attempts: 2, startedAt: 9000 });
  });

  it("does not touch other chats", () => {
    const other = chatOf("other", [answered("a", "b")]);
    const { state, target } = asked();
    const next = chatsReducer({ ...state, chats: [...state.chats, other] }, {
      type: "delta",
      ...target,
      text: "x",
      at: 1100,
    });
    expect(next.chats[1]).toBe(other);
  });
});

describe("versions", () => {
  const again = (state: ChatsState, question: string) =>
    chatsReducer(state, {
      type: "version",
      chatId: "c",
      exchangeId: "x",
      answer: newAnswer(question, DEFAULT_ANSWER_SETTINGS, 3000),
      at: 3000,
    });

  it("are added next to an answer, and the new one is shown", () => {
    const { state, target } = asked();
    let next = chatsReducer(state, { type: "delta", ...target, text: "one", at: 1100 });
    next = chatsReducer(next, { type: "done", ...target, at: 2000, ...done });
    next = again(next, "edited");
    expect(next.chats[0]?.exchanges[0]).toMatchObject({ shown: 1 });
    expect(latest(next).question).toBe("edited");
    next = chatsReducer(next, { type: "show", chatId: "c", exchangeId: "x", index: 0 });
    expect(latest(next)).toMatchObject({ question: "q", content: "one" });
  });

  it("each keep the check of their own code", () => {
    const { state, target } = asked();
    const apiCheck = checkOf(WRONG_ARGUMENT, MISSING_IMPORT);
    let next = chatsReducer(state, { type: "done", ...target, at: 2000, ...done, apiCheck });
    expect(latest(next).apiCheck).toEqual(apiCheck);
    next = again(next, "q");
    expect(latest(next).apiCheck).toBeNull();
    next = chatsReducer(next, { type: "show", chatId: "c", exchangeId: "x", index: 0 });
    expect(latest(next).apiCheck).toEqual(apiCheck);
  });

  it("replace a failure that has no text, but not a partial answer", () => {
    const { state, target } = asked();
    const error = { message: "busy", type: "server_error", status: 503 };
    const failed = chatsReducer(state, { type: "failed", ...target, at: 1500, error });
    expect(again(failed, "q").chats[0]?.exchanges[0]?.versions).toHaveLength(1);

    let partial = chatsReducer(state, { type: "delta", ...target, text: "half", at: 1100 });
    partial = chatsReducer(partial, { type: "failed", ...target, at: 1500, error });
    expect(again(partial, "q").chats[0]?.exchanges[0]?.versions).toHaveLength(2);
  });

  it("cannot be left by asking for one that does not exist", () => {
    const { state } = asked();
    const next = chatsReducer(state, { type: "show", chatId: "c", exchangeId: "x", index: 7 });
    expect(next.chats[0]?.exchanges[0]?.shown).toBe(0);
  });
});

describe("the list", () => {
  it("renames, but not to nothing", () => {
    const { state } = asked();
    expect(chatsReducer(state, { type: "rename", chatId: "c", title: "  New  name " }).chats[0]?.title).toBe(
      "New name",
    );
    expect(chatsReducer(state, { type: "rename", chatId: "c", title: "  " })).toBe(state);
  });

  it("opens a new chat when the one on screen is removed, and can put it back", () => {
    const { state } = asked();
    const chat = state.chats[0];
    if (!chat) throw new Error("no chat");
    const removed = chatsReducer(state, { type: "remove", chatIds: ["c"] });
    expect(removed).toEqual(EMPTY);
    expect(chatsReducer(removed, { type: "put", chat }).chats).toEqual([chat]);
  });

  it("ends an answer whose request no longer runs", () => {
    const { state } = asked();
    const chat = state.chats[0];
    if (!chat) throw new Error("no chat");
    const ended = endUnfinished(chat);
    expect(runningAnswer(ended)).toBeNull();
    expect(ended.exchanges[0]?.versions[0]).toMatchObject({ status: "stopped", finishReason: "interrupted" });
  });
});

describe("historyFrom", () => {
  it("sends the shown versions that have an answer, in order", () => {
    const { exchanges } = chatOf("c", [
      answered("Q1", "A1"),
      answered("Q2", "", { status: "error" }),
      answered("Q3", "A3 part", { status: "stopped" }),
      answered("Q4", "", { status: "pending" }),
    ]);
    exchanges[0]?.versions.push(answered("Q1 edited", "A1 again"));
    if (exchanges[0]) exchanges[0].shown = 1;
    expect(historyFrom(exchanges)).toEqual([
      { role: "user", content: "Q1 edited" },
      { role: "assistant", content: "A1 again" },
      { role: "user", content: "Q3" },
      { role: "assistant", content: "A3 part" },
    ]);
  });
});
