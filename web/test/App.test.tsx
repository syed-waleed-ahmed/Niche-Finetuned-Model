import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { App } from "../src/App";
import { STORAGE_KEY } from "../src/state/settings";
import {
  EXAMPLE,
  HEALTH,
  doneEvent,
  install,
  json,
  openStream,
  sse,
  streamed,
  tokenEvent,
} from "./helpers";

const field = () => screen.getByLabelText("Your FastAPI question");
const answer = () => screen.getByRole("article", { name: "Answer" });
const details = () => screen.getByRole("complementary", { name: "Answer details" });
const body = (call: { init: RequestInit } | undefined) => JSON.parse(call?.init.body as string);

/** Fail a test that logs an error, such as a React warning. */
let errors: ReturnType<typeof vi.spyOn>;

beforeEach(() => {
  errors = vi.spyOn(console, "error");
  window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ version: 2, apiKey: "fa_test" }));
});

afterEach(() => {
  expect(errors).not.toHaveBeenCalled();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("asking a question", () => {
  it("streams the answer and shows its sources and the numbers of its run", async () => {
    const calls = install({
      "/health": () => json(HEALTH),
      "/generate": () =>
        sse([tokenEvent("Set `status_code=201` on the decorator."), ": complete\n\n", doneEvent("req-1")], {
          "x-request-id": "req-1",
          "x-cache": "MISS",
        }),
    });
    const user = userEvent.setup();
    render(<App />);
    await user.type(field(), "How do I return a 201?{Enter}");

    expect(await screen.findByText(/on the decorator/)).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "How do I return a 201?", level: 2 })).toBeInTheDocument();
    expect(await within(answer()).findByRole("link", { name: /Response Status Code/ })).toBeInTheDocument();
    expect(field()).toHaveValue("");
    // The live region reports the end once, not every token.
    expect(screen.getByText("Answer complete, with 1 source.")).toBeInTheDocument();
    expect(body(calls.find((c) => c.url === "/generate"))).toEqual({
      question: "How do I return a 201?",
      temperature: 0,
      top_p: 0.9,
      max_new_tokens: 384,
      stream: true,
    });

    expect(screen.queryByRole("complementary", { name: "Answer details" })).toBeNull();
    await user.click(within(answer()).getByRole("button", { name: "Details" }));
    expect(within(details()).getByText("40 in, 12 out")).toBeInTheDocument();
    expect(within(details()).getByText("MISS")).toBeInTheDocument();
    expect(within(details()).getByText("req-1")).toBeInTheDocument();
    expect(within(details()).getByText("0.81")).toBeInTheDocument();
    await user.click(within(details()).getByRole("button", { name: "Close details" }));
    expect(screen.queryByRole("complementary", { name: "Answer details" })).toBeNull();
  });

  it("sends on Enter, and starts a new line on Shift+Enter", async () => {
    const calls = install({ "/health": () => json(HEALTH), "/generate": () => streamed("ok") });
    const user = userEvent.setup();
    render(<App />);
    await user.type(field(), "one{Shift>}{Enter}{/Shift}two");
    expect(field()).toHaveValue("one\ntwo");
    expect(calls.some((c) => c.url === "/generate")).toBe(false);
    await user.keyboard("{Enter}");
    await screen.findByText("ok");
    expect(body(calls.find((c) => c.url === "/generate")).question).toBe("one\ntwo");
  });

  it("does not send an empty question or one that is too long", async () => {
    const calls = install({ "/health": () => json(HEALTH) });
    const user = userEvent.setup();
    render(<App />);
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
    await user.click(field());
    await user.paste("x".repeat(4001));
    expect(screen.getByText("4001 / 4000")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
    await user.keyboard("{Enter}");
    expect(calls.some((c) => c.url === "/generate")).toBe(false);
  });

  it("stops on request, keeps the text so far and offers to ask again", async () => {
    let stream: ReturnType<typeof openStream> | undefined;
    install({
      "/health": () => json(HEALTH),
      "/generate": (_, init) => {
        stream = openStream(init);
        return stream.response;
      },
    });
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: EXAMPLE }));
    await waitFor(() => expect(stream).toBeDefined());
    stream?.write(tokenEvent("Half of"));
    expect(await screen.findByText("Half of")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Send" })).toBeNull();

    await user.click(screen.getByRole("button", { name: "Stop" }));
    expect(await screen.findByText("You stopped this answer before it was complete.")).toBeInTheDocument();
    expect(screen.getByText("Half of")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Ask again" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Send" })).toBeInTheDocument();
    // The server does not record an answer that was stopped, so it cannot be rated.
    expect(screen.queryByRole("group", { name: "Rate this answer" })).toBeNull();
  });

  it("uses the /v1 endpoint with the earlier turns in conversation mode", async () => {
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ version: 2, apiKey: "fa_test", mode: "chat", stream: false }),
    );
    const calls = install({
      "/health": () => json(HEALTH),
      "/v1/chat/completions": () =>
        json({
          id: "chatcmpl-r9",
          object: "chat.completion",
          created: 1,
          model: "fastapi-assistant",
          choices: [{ index: 0, message: { role: "assistant", content: "Reply" }, finish_reason: "stop" }],
          usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
        }),
    });
    const user = userEvent.setup();
    render(<App />);
    await user.type(field(), "first{Enter}");
    await screen.findByText("Reply");
    await user.type(field(), "second{Enter}");
    await waitFor(() => expect(screen.getAllByText("Reply")).toHaveLength(2));

    const sent = calls.filter((c) => c.url === "/v1/chat/completions");
    expect(sent).toHaveLength(2);
    expect(body(sent[1])).toMatchObject({
      model: "fastapi-assistant",
      messages: [
        { role: "user", content: "first" },
        { role: "assistant", content: "Reply" },
        { role: "user", content: "second" },
      ],
      max_tokens: 384,
    });
  });
});

describe("when the server does not answer", () => {
  it("counts down Retry-After on a 429, then asks again by itself", async () => {
    let attempts = 0;
    install({
      "/health": () => json(HEALTH),
      "/generate": () => {
        attempts += 1;
        return attempts === 1
          ? json({ detail: "Queue full" }, { status: 429, headers: { "retry-after": "3" } })
          : streamed("After the wait.");
      },
    });
    // The seconds pass when the test says so: on the real clock, a slow computer looks
    // for the countdown after it is gone.
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    render(<App />);
    await user.click(screen.getByRole("button", { name: EXAMPLE }));

    expect(await screen.findByText(/Trying again in/)).toHaveTextContent("Trying again in 3 s");
    expect(screen.getByText("Attempt 2 of 3")).toBeInTheDocument();
    await vi.advanceTimersByTimeAsync(1000);
    expect(screen.getByText(/Trying again in/)).toHaveTextContent("Trying again in 2 s");
    expect(attempts).toBe(1);
    await vi.advanceTimersByTimeAsync(2000);
    expect(await screen.findByText("After the wait.")).toBeInTheDocument();
    expect(attempts).toBe(2);
    expect(screen.queryByText(/Trying again in/)).toBeNull();
  });

  it("can be stopped while it waits, without another request", async () => {
    const calls = install({
      "/health": () => json(HEALTH),
      "/generate": () =>
        json(
          { error: { message: "loading", type: "model_not_ready", code: 503 } },
          { status: 503, headers: { "retry-after": "30" } },
        ),
    });
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: EXAMPLE }));
    expect(await screen.findByText(/The model is starting, which takes tens of seconds/)).toBeInTheDocument();
    expect(screen.getByText("Attempt 2 of 6")).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(await screen.findByText("You stopped this question before an answer began.")).toBeInTheDocument();
    expect(calls.filter((c) => c.url === "/generate")).toHaveLength(1);
  });

  it("asks for a key after a 401, goes to the key field, and tries again with the new key", async () => {
    const calls = install({
      "/health": () => json(HEALTH),
      "/generate": (_, init) =>
        new Headers(init.headers).get("x-api-key") === "fa_new"
          ? streamed("With the new key.")
          : json({ detail: "Invalid API key" }, { status: 401 }),
    });
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: EXAMPLE }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("The API key was not accepted");
    expect(alert).toHaveTextContent("401 authentication_error");
    await user.click(within(alert).getByRole("button", { name: "Enter API key" }));
    const dialog = screen.getByRole("dialog", { name: "Settings" });
    const key = within(dialog).getByLabelText(/^API key/);
    expect(key).toHaveFocus();
    await user.clear(key);
    await user.type(key, "fa_new");
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    await user.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("With the new key.")).toBeInTheDocument();
    expect(calls.filter((c) => c.url === "/generate")).toHaveLength(2);
    // The failure had no text, so the answer takes its place instead of a second version.
    expect(screen.queryByRole("group", { name: "Versions of this answer" })).toBeNull();
  });

  it("says that an answer is incomplete when its stream breaks off", async () => {
    install({ "/health": () => json(HEALTH), "/generate": () => sse([tokenEvent("Only the begin")]) });
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: EXAMPLE }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "The connection closed before the answer was complete",
    );
    expect(screen.getByText("Only the begin")).toBeInTheDocument();
  });

  it("tells that the device is offline", async () => {
    vi.spyOn(navigator, "onLine", "get").mockReturnValue(false);
    install({
      "/health": () => Promise.reject(new TypeError("Failed to fetch")),
      "/generate": () => Promise.reject(new TypeError("Failed to fetch")),
    });
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ version: 2, apiKey: "fa_test" }));
    const user = userEvent.setup();
    render(<App />);
    expect(screen.getByText(/You are offline. Saved chats can be read/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: EXAMPLE }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Try again when this device is connected.");
  });
});

describe("the code of a request", () => {
  it("follows the draft and never contains the key", async () => {
    install({ "/health": () => json(HEALTH) });
    const user = userEvent.setup();
    render(<App />);
    await user.type(field(), "What does Depends do?");
    await user.click(screen.getByRole("button", { name: "Answer details" }));

    const panel = within(details()).getByRole("tabpanel");
    await waitFor(() => expect(panel).toHaveTextContent("What does Depends do?"));
    // user-event installs a working clipboard stub on setup().
    await user.click(await within(panel).findByRole("button", { name: "Copy code" }));
    const copied = await navigator.clipboard.readText();
    expect(copied).toContain("curl");
    expect(copied).toContain("What does Depends do?");
    expect(copied).not.toContain("fa_test");

    await user.click(within(details()).getByRole("tab", { name: "Python" }));
    await waitFor(() => expect(within(details()).getByRole("tabpanel")).toHaveTextContent("import requests"));
    expect(details()).not.toHaveTextContent("fa_test");
  });

  it("is that of the answer on display, with the settings it was asked with", async () => {
    install({ "/health": () => json(HEALTH), "/generate": () => streamed("ok") });
    const user = userEvent.setup();
    render(<App />);
    await user.type(field(), "Asked question{Enter}");
    await screen.findByText("ok");
    await user.type(field(), "Another draft");
    await user.click(within(answer()).getByRole("button", { name: "Details" }));
    await waitFor(() => expect(within(details()).getByRole("tabpanel")).toHaveTextContent("Asked question"));
    expect(details()).not.toHaveTextContent("Another draft");
  });
});
