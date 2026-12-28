import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { App } from "../src/App";
import { EXAMPLES } from "../src/examples";
import { DOCS_URL, GITHUB_URL } from "../src/links";
import { STORAGE_KEY } from "../src/state/settings";
import { EXAMPLE, HEALTH, install, json, setViewport, streamed } from "./helpers";

const NEEDS_KEY = "This server needs an API key";
const PUBLIC = /Public demo: no key needed/;
const empty = () => screen.getByRole("region", { name: "Ask about FastAPI" });
const field = () => screen.getByLabelText("Your FastAPI question");

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("a new chat", () => {
  it("shows the state of the model, the examples and the links", async () => {
    install({ "/health": () => json({ ...HEALTH, access: "public" }) });
    render(<App />);
    expect(within(empty()).getByText("Checking the service")).toBeInTheDocument();
    expect(await within(empty()).findByText("v2026.11.12, fine-tuned, ready")).toBeInTheDocument();
    expect(within(empty()).getAllByRole("button").map((b) => b.textContent)).toEqual(
      EXAMPLES.map((e) => e.question + e.topic),
    );
    expect(screen.getByRole("link", { name: /^Docs/ })).toHaveAttribute("href", DOCS_URL);
    expect(screen.getByRole("link", { name: /^GitHub/ })).toHaveAttribute("href", GITHUB_URL);
    expect(screen.getByRole("link", { name: /^API reference/ })).toHaveAttribute(
      "href",
      `${window.location.origin}/docs`,
    );
    expect(screen.getByText(/A small model writes these answers and makes mistakes/)).toBeInTheDocument();
  });

  it.each([
    [{ uses_adapter: false, model_loaded: false }, "v2026.11.12, base model, not fine-tuned, starting", "Starting"],
    [{ model_loaded: false, load_state: "failed" }, "v2026.11.12, fine-tuned, failed to load", "Failed to load"],
  ])("says so when the model is not ready: %o", async (health, sentence, short) => {
    install({ "/health": () => json({ ...HEALTH, ...health }) });
    render(<App />);
    expect(await within(empty()).findByText(sentence)).toBeInTheDocument();
    expect(within(screen.getByRole("banner")).getByText(short)).toBeInTheDocument();
  });

  it("says so when the service does not respond", async () => {
    install({ "/health": () => Promise.reject(new TypeError("Failed to fetch")) });
    render(<App />);
    expect(await within(empty()).findByText(/The service does not respond/)).toBeInTheDocument();
    expect(within(screen.getByRole("banner")).getByText("Unreachable")).toBeInTheDocument();
  });
});

describe("access", () => {
  it("public: asks without a key and says so", async () => {
    const calls = install({
      "/health": () => json({ ...HEALTH, access: "public" }),
      "/generate": () => streamed("Pass status_code=201."),
    });
    const user = userEvent.setup();
    render(<App />);
    expect(await screen.findByText(PUBLIC)).toBeInTheDocument();
    expect(screen.queryByText(NEEDS_KEY)).toBeNull();

    await user.click(screen.getByRole("button", { name: EXAMPLE }));
    expect(await screen.findByText(/status_code=201/)).toBeInTheDocument();
    const generate = calls.find((c) => c.url === "/generate");
    expect(new Headers(generate?.init.headers).has("x-api-key")).toBe(false);
  });

  it.each([
    ["key", { access: "key" as const }],
    ["absent (an older server)", {}],
  ])("%s: asks for the key instead of sending a request that would fail", async (_, access) => {
    const calls = install({
      "/health": () => json({ ...HEALTH, ...access }),
      "/generate": () => streamed("Pass status_code=201."),
    });
    const user = userEvent.setup();
    render(<App />);
    expect(await within(empty()).findByText(NEEDS_KEY)).toBeInTheDocument();
    expect(screen.queryByText(PUBLIC)).toBeNull();

    // Picking an example keeps the question and moves to the key field; nothing is sent.
    await user.click(screen.getByRole("button", { name: EXAMPLE }));
    const key = within(screen.getByRole("dialog", { name: "Settings" })).getByLabelText(/^API key/);
    expect(key).toHaveFocus();
    expect(calls.some((c) => c.url === "/generate")).toBe(false);
    await user.type(key, "fa_new");
    await user.click(screen.getByRole("button", { name: "Close" }));

    expect(screen.queryByText(NEEDS_KEY)).toBeNull();
    expect(screen.getByText("With your API key")).toBeInTheDocument();
    expect(field()).toHaveValue(EXAMPLE);
    await user.click(screen.getByRole("button", { name: "Send" }));
    expect(await screen.findByText(/status_code=201/)).toBeInTheDocument();
    const generate = calls.find((c) => c.url === "/generate");
    expect(new Headers(generate?.init.headers).get("x-api-key")).toBe("fa_new");
  });

  it("has a button that goes straight to the key", async () => {
    install({ "/health": () => json({ ...HEALTH, access: "key" }) });
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole("button", { name: "Enter API key" }));
    expect(screen.getByLabelText(/^API key/)).toHaveFocus();
  });

  it("uses a saved key without asking for it", async () => {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ apiKey: "fa_saved" }));
    const calls = install({
      "/health": () => json({ ...HEALTH, access: "key" }),
      "/generate": () => streamed("ok"),
    });
    const user = userEvent.setup();
    render(<App />);
    expect(await screen.findByText("With your API key")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: EXAMPLE }));
    await screen.findByText("ok");
    const generate = calls.find((c) => c.url === "/generate");
    expect(new Headers(generate?.init.headers).get("x-api-key")).toBe("fa_saved");
  });

  it("asks for the key on a narrow screen too", async () => {
    setViewport("narrow");
    install({ "/health": () => json({ ...HEALTH, access: "key" }) });
    const user = userEvent.setup();
    render(<App />);
    await within(empty()).findByText(NEEDS_KEY);
    await user.click(screen.getByRole("button", { name: EXAMPLE }));
    await waitFor(() => expect(screen.getByLabelText(/^API key/)).toHaveFocus());
  });
});
