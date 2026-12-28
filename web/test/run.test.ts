import { describe, expect, it } from "vitest";

import { DEFAULT_ANSWER_SETTINGS } from "../src/api/requests";
import { runRows, tokensPerSecond } from "../src/state/run";
import { answered } from "./helpers";

const meta = {
  status: 200,
  requestId: "r",
  cache: "MISS",
  servedBy: "origin-1",
  processTimeMs: null,
  rateLimit: { limit: null, remaining: null, reset: null },
  retryAfterS: null,
};
const usage = { prompt_tokens: 40, completion_tokens: 30, total_tokens: 70 };
const measured = answered("q", "a", {
  meta,
  usage,
  requestId: "r1",
  modelVersion: "v1",
  startedAt: 1000,
  firstTokenAt: 1500,
  finishedAt: 4500,
});
const row = (answer: Parameters<typeof runRows>[0], label: string) =>
  runRows(answer).find((r) => r.label === label);

describe("run details", () => {
  it("list what was sent and what came back", () => {
    expect(runRows(measured).map((r) => [r.label, r.value])).toEqual([
      ["Model", "v1"],
      ["Endpoint", "POST /generate"],
      ["Temperature", "0"],
      ["Token limit", "384"],
      ["Retrieval", "Server default"],
      ["Tokens", "40 in, 30 out"],
      ["First token", "500 ms"],
      ["Total time", "3.5 s"],
      ["Speed", "10.0 tokens/s"],
      ["Finish reason", "stop"],
      ["Edge cache", "MISS"],
      ["Served by", "origin-1"],
      ["Request id", "r1"],
    ]);
  });

  it("give no speed where it would mislead: a replay, or an answer that came at once", () => {
    expect(tokensPerSecond({ ...measured, meta: { ...meta, cache: "HIT" } })).toBeNull();
    const buffered = { ...measured, settings: { ...DEFAULT_ANSWER_SETTINGS, stream: false } };
    expect(tokensPerSecond(buffered)).toBeNull();
    expect(row(buffered, "First token")).toBeUndefined();
    expect(tokensPerSecond({ ...measured, usage: null })).toBeNull();
  });

  it("say that the temperature was raised for another version", () => {
    const again = {
      ...measured,
      resampled: true,
      settings: { ...DEFAULT_ANSWER_SETTINGS, temperature: 0.7 },
    };
    expect(row(again, "Temperature")).toMatchObject({ value: "0.7", note: expect.stringContaining("Raised from 0") });
  });

  it("leave out what is not known", () => {
    const old = answered("q", "a", { settings: null });
    expect(runRows(old).map((r) => r.label)).toEqual(["Total time", "Finish reason"]);
  });
});
