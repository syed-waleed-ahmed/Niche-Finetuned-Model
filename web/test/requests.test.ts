import { describe, expect, it } from "vitest";

import { DEFAULT_ANSWER_SETTINGS, chatRequest, generateRequest } from "../src/api/requests";
import { EXAMPLES } from "../src/examples";

describe("request bodies", () => {
  it("for a question with the default settings", () => {
    expect(generateRequest("q", DEFAULT_ANSWER_SETTINGS)).toEqual({
      question: "q",
      temperature: 0,
      top_p: 0.9,
      max_new_tokens: 256,
      stream: true,
    });
  });

  it("send retrieval only when it was chosen, and streaming only when it is on", () => {
    const settings = { ...DEFAULT_ANSWER_SETTINGS, stream: false };
    expect(generateRequest("q", settings)).not.toHaveProperty("stream");
    expect(generateRequest("q", settings)).not.toHaveProperty("use_retrieval");
    expect(generateRequest("q", { ...settings, useRetrieval: false })).toHaveProperty("use_retrieval", false);
  });

  it("for a conversation", () => {
    const messages = [{ role: "user" as const, content: "q" }];
    expect(chatRequest(messages, { ...DEFAULT_ANSWER_SETTINGS, mode: "chat" })).toEqual({
      model: "fastapi-assistant",
      messages,
      temperature: 0,
      top_p: 0.9,
      max_tokens: 256,
      stream: true,
    });
  });
});

describe("examples", () => {
  it("are plain, distinct questions", () => {
    expect(new Set(EXAMPLES.map((e) => e.question)).size).toBe(EXAMPLES.length);
    for (const { question, topic } of EXAMPLES) {
      expect(question).toBe(question.trim());
      expect(topic).not.toBe("");
    }
  });
});
