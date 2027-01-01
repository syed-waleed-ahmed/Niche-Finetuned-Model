import { describe, expect, it } from "vitest";

import { DEFAULT_ANSWER_SETTINGS } from "../src/api/requests";
import type { Answer } from "../src/state/chat";
import { describeFailure, describeOutcome, nextTokenLimit, type FailureContext } from "../src/state/outcome";
import { answered } from "./helpers";

const context: FailureContext = { online: true, hasKey: false, baseUrl: "" };
const failure = (status: number, type = "server_error", message = "Something") => ({ status, type, message });

describe("describeFailure", () => {
  it("asks for a key, or for another one, on a 401", () => {
    expect(describeFailure(failure(401, "authentication_error"), context)).toMatchObject({
      title: "This server needs an API key",
      steps: ["key", "retry"],
    });
    expect(describeFailure(failure(401), { ...context, hasKey: true }).title).toBe("The API key was not accepted");
  });

  it("tells a missing connection from an unreachable server", () => {
    const network = failure(0, "network_error", "Failed to fetch");
    expect(describeFailure(network, { ...context, online: false }).title).toBe("You are offline");
    expect(describeFailure(network, context)).toMatchObject({
      title: "The API could not be reached",
      steps: ["retry"],
    });
    const other = describeFailure(network, { ...context, baseUrl: "https://edge.example" });
    expect(other.text).toContain("https://edge.example");
    expect(other.steps).toContain("connection");
  });

  it.each([
    ["model_not_ready", 503, "The model is still starting"],
    ["store_unavailable", 503, "The server cannot reach its database"],
    ["incomplete_stream", 200, "The connection closed before the answer was complete"],
    ["upstream_timeout", 504, "The model server did not answer in time"],
    ["upstream_unavailable", 502, "The model server cannot be reached"],
    ["rate_limit_error", 429, "Too many requests"],
    ["server_error", 503, "The server is busy"],
    ["server_error", 500, "The answer could not be generated"],
  ])("%s (%i): %s, and offers to try again", (type, status, title) => {
    expect(describeFailure(failure(status, type), context)).toMatchObject({ title, steps: ["retry"] });
  });

  it("offers nothing when the month is used up, because trying again does not help", () => {
    expect(describeFailure(failure(503, "monthly_limit"), context)).toMatchObject({
      title: "The demo has used up its computing time for this month",
      steps: [],
    });
  });

  it("offers to change a question that was rejected, which would fail again", () => {
    const outcome = describeFailure(failure(422, "invalid_request_error", "question: too long."), context);
    expect(outcome).toMatchObject({ text: "question: too long.", steps: ["edit"] });
  });

  it("points at the base URL when there is no API behind it", () => {
    const outcome = describeFailure(failure(404, "not_found"), { ...context, baseUrl: "https://x.example" });
    expect(outcome.steps).toEqual(["connection"]);
  });
});

describe("describeOutcome", () => {
  const cutOff = (maxNewTokens: number, completionTokens: number | null): Answer =>
    answered("q", "text", {
      finishReason: "length",
      settings: { ...DEFAULT_ANSWER_SETTINGS, maxNewTokens },
      usage:
        completionTokens === null
          ? null
          : { prompt_tokens: 1, completion_tokens: completionTokens, total_tokens: completionTokens + 1 },
    });

  it("has nothing to say about an answer that ended normally or still runs", () => {
    expect(describeOutcome(answered("q", "a"), context)).toBeNull();
    expect(describeOutcome(answered("q", "a", { status: "streaming" }), context)).toBeNull();
  });

  it("offers a higher limit for an answer cut off by its own", () => {
    expect(describeOutcome(cutOff(256, 256), context)).toMatchObject({
      title: "Cut off at the limit of 256 tokens",
      steps: ["raise-limit"],
    });
    expect(describeOutcome(cutOff(256, null), context)?.steps).toEqual(["raise-limit"]);
  });

  it("does not offer what cannot help: the server's limit, or the highest one", () => {
    expect(describeOutcome(cutOff(1024, 384), context)).toMatchObject({
      title: "Cut off after 384 tokens",
      steps: ["edit"],
    });
    expect(describeOutcome(cutOff(1024, 1024), context)?.steps).toEqual(["edit"]);
  });

  it("tells a time limit, a stop and a closed page apart", () => {
    expect(describeOutcome(answered("q", "a", { finishReason: "timeout" }), context)?.title).toContain("time limit");
    const stopped = (finishReason: string, content: string) =>
      describeOutcome(answered("q", content, { status: "stopped", finishReason }), context)?.text;
    expect(stopped("cancelled", "a")).toBe("You stopped this answer before it was complete.");
    expect(stopped("cancelled", "")).toBe("You stopped this question before an answer began.");
    expect(stopped("interrupted", "a")).toBe("The page was closed before this answer was complete.");
  });

  it("raises the limit first to what the live service allows, then further", () => {
    expect([40, 256, 384, 512, 1000].map(nextTokenLimit)).toEqual([384, 384, 768, 1024, 1024]);
  });
});
