import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { App } from "../src/App";
import { CHAT_KEY_PREFIX, OLD_CONVERSATION_KEY, loadChats, saveChat } from "../src/state/chatStorage";
import type { Chat } from "../src/state/chat";
import { STORAGE_KEY } from "../src/state/settings";
import { HEALTH, answered, chatOf, install, json, openStream, setViewport, streamed, tokenEvent } from "./helpers";

const field = () => screen.getByLabelText("Your FastAPI question");
const list = () => screen.getByRole("navigation", { name: "Chats" });
const rows = () => [...list().querySelectorAll(".chat-row__title")].map((el) => el.textContent);
const row = (title: string) => within(list()).getByRole("button", { name: title });
const title = () => within(screen.getByRole("banner")).getByRole("heading", { level: 1 });
const stored = () => loadChats(window.localStorage).map((c) => c.title);

const DAY = 86_400_000;

function save(...chats: Chat[]) {
  for (const chat of chats) saveChat(chat, chats, window.localStorage);
}

function twoChats() {
  const now = Date.now();
  save(
    chatOf("cors", [answered("CORS error from Vite", "Add CORSMiddleware.")], { updatedAt: now }),
    chatOf("status", [answered("Return a 201", "Set `status_code=201` on the decorator.")], {
      updatedAt: now - 60 * DAY,
    }),
  );
}

async function choose(user: ReturnType<typeof userEvent.setup>, chat: string, item: string) {
  await user.click(within(list()).getByRole("button", { name: `Actions for ${chat}` }));
  await user.click(screen.getByRole("menuitem", { name: item }));
}

beforeEach(() => {
  window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ version: 2, apiKey: "fa_secret" }));
  install({ "/health": () => json(HEALTH), "/generate": () => streamed("The answer.", "req-9") });
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("saved chats", () => {
  it("survive a reload, open where the tab left off, and never contain the key", async () => {
    const user = userEvent.setup();
    const first = render(<App />);
    await user.type(field(), "How do I return a 201?{Enter}");
    await screen.findByText("The answer.");
    await waitFor(() => expect(stored()).toEqual(["How do I return a 201?"]));
    for (let i = 0; i < window.localStorage.length; i++) {
      const key = window.localStorage.key(i) ?? "";
      if (key !== STORAGE_KEY) expect(window.localStorage.getItem(key)).not.toContain("fa_secret");
    }
    first.unmount();

    render(<App />);
    expect(title()).toHaveTextContent("How do I return a 201?");
    expect(await screen.findByText("The answer.")).toBeInTheDocument();
    // An old answer is not announced as if it had just been given.
    expect(screen.queryByText(/^Answer complete/)).toBeNull();
  });

  it("take over the conversation that an earlier version kept for the tab", async () => {
    window.sessionStorage.setItem(
      OLD_CONVERSATION_KEY,
      JSON.stringify([
        { id: "u", role: "user", content: "Old question" },
        { id: "a", role: "assistant", content: "Old answer.", status: "done", startedAt: 1000, sources: [] },
      ]),
    );
    render(<App />);
    expect(await screen.findByText("Old answer.")).toBeInTheDocument();
    expect(stored()).toEqual(["Old question"]);
    expect(window.sessionStorage.getItem(OLD_CONVERSATION_KEY)).toBeNull();
  });

  it("keep what was written when the page closes mid-answer", async () => {
    let stream: ReturnType<typeof openStream> | undefined;
    install({
      "/health": () => json(HEALTH),
      "/generate": (_, init) => {
        stream = openStream(init);
        return stream.response;
      },
    });
    const user = userEvent.setup();
    const page = render(<App />);
    await user.type(field(), "Long question{Enter}");
    await waitFor(() => expect(stream).toBeDefined());
    stream?.write(tokenEvent("Half of it"));
    await screen.findByText("Half of it");
    act(() => void window.dispatchEvent(new Event("pagehide")));
    page.unmount();

    render(<App />);
    expect(await screen.findByText("Half of it")).toBeInTheDocument();
    expect(screen.getByText("The page was closed before this answer was complete.")).toBeInTheDocument();
  });

  it("are not promised when the browser refuses to store them", async () => {
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("full", "QuotaExceededError");
    });
    const user = userEvent.setup();
    render(<App />);
    await user.type(field(), "Question{Enter}");
    expect(await screen.findByText("The answer.")).toBeInTheDocument();
    expect(await screen.findByText(/This browser does not store chats/)).toBeInTheDocument();
  });

  it("follow a change made in another tab", () => {
    twoChats();
    render(<App />);
    const key = `${CHAT_KEY_PREFIX}cors`;
    const send = (newValue: string | null) =>
      act(() => void window.dispatchEvent(new StorageEvent("storage", { key, newValue })));
    send(JSON.stringify({ version: 1, ...chatOf("cors", [answered("q", "a")], { title: "Renamed elsewhere" }) }));
    expect(rows()).toContain("Renamed elsewhere");
    send(null);
    expect(rows()).toEqual(["Return a 201"]);
  });
});

describe("the chat list", () => {
  it("is grouped by age and opens a chat", async () => {
    twoChats();
    const user = userEvent.setup();
    render(<App />);
    expect(title()).toHaveTextContent("New chat");
    expect(within(list()).getAllByRole("heading").map((h) => h.textContent)).toEqual(["Today", "Older"]);
    await user.click(row("Return a 201"));
    expect(title()).toHaveTextContent("Return a 201");
    expect(row("Return a 201")).toHaveAttribute("aria-current", "page");
    expect(await screen.findByText(/on the decorator/)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /^New chat/ }));
    expect(title()).toHaveTextContent("New chat");
    expect(field()).toHaveFocus();
  });

  it("moves the chat that was asked something to the top", async () => {
    twoChats();
    const user = userEvent.setup();
    render(<App />);
    expect(rows()).toEqual(["CORS error from Vite", "Return a 201"]);
    await user.click(row("Return a 201"));
    await user.type(field(), "And a 204?{Enter}");
    await screen.findByText("The answer.");
    expect(rows()).toEqual(["Return a 201", "CORS error from Vite"]);
  });

  it("finds text in titles and answers", async () => {
    twoChats();
    const user = userEvent.setup();
    render(<App />);
    const search = screen.getByRole("searchbox", { name: "Search chats" });
    await user.type(search, "decorator");
    expect(rows()).toEqual(["Return a 201"]);
    expect(list().querySelector("mark")).toHaveTextContent("decorator");
    await user.clear(search);
    await user.type(search, "nothing like it");
    expect(screen.getByText("No chats found")).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(search).toHaveValue("");
    expect(rows()).toHaveLength(2);

    await user.type(search, "cors{Enter}");
    expect(title()).toHaveTextContent("CORS error from Vite");
  });

  it("renames a chat, from its row and from the top bar", async () => {
    twoChats();
    const user = userEvent.setup();
    render(<App />);
    await user.click(row("CORS error from Vite"));
    await choose(user, "CORS error from Vite", "Rename");
    await user.keyboard("CORS{Enter}");
    expect(title()).toHaveTextContent("CORS");
    expect(row("CORS")).toHaveFocus();
    expect(stored()).toContain("CORS");

    await user.click(screen.getByRole("button", { name: "Actions for this chat" }));
    await user.click(screen.getByRole("menuitem", { name: "Rename" }));
    await user.keyboard("Something else{Escape}");
    expect(title()).toHaveTextContent("CORS");
    expect(screen.getByRole("button", { name: "Actions for this chat" })).toHaveFocus();
  });

  it("deletes a chat, and brings it back on Undo", async () => {
    twoChats();
    const user = userEvent.setup();
    render(<App />);
    await user.click(row("CORS error from Vite"));
    await choose(user, "CORS error from Vite", "Delete");
    expect(rows()).toEqual(["Return a 201"]);
    expect(stored()).toEqual(["Return a 201"]);
    expect(title()).toHaveTextContent("New chat");
    // The focus goes to the next row instead of getting lost.
    expect(row("Return a 201")).toHaveFocus();

    await user.click(screen.getByRole("button", { name: "Undo" }));
    expect(rows()).toEqual(["CORS error from Vite", "Return a 201"]);
    expect(stored()).toHaveLength(2);
    expect(title()).toHaveTextContent("CORS error from Vite");
    expect(screen.queryByText("Chat deleted")).toBeNull();
  });

  it("keeps Undo within reach of a drawer", async () => {
    setViewport("narrow");
    twoChats();
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: "Show chats" }));
    const drawer = screen.getByRole("dialog", { name: "Chats" });
    await choose(user, "CORS error from Vite", "Delete");
    await user.click(within(drawer).getByRole("button", { name: "Undo" }));
    expect(rows()).toHaveLength(2);
  });

  it("deletes everything only after a confirmation", async () => {
    twoChats();
    const user = userEvent.setup();
    render(<App />);
    const ask = async () => {
      await user.click(screen.getByRole("button", { name: "Settings" }));
      await user.click(screen.getByRole("tab", { name: "Chats" }));
      await user.click(screen.getByRole("button", { name: "Delete all chats" }));
      return screen.getByRole("dialog", { name: "Delete all chats?" });
    };
    const dialog = await ask();
    expect(dialog).toHaveTextContent("All 2 chats are deleted from this browser. This cannot be undone.");
    expect(within(dialog).getByRole("button", { name: "Cancel" })).toHaveFocus();
    await user.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(stored()).toHaveLength(2);

    await user.click(within(await ask()).getByRole("button", { name: "Delete all" }));
    expect(stored()).toEqual([]);
    expect(screen.getByText("Your chats will be listed here.")).toBeInTheDocument();
    // Settings are not chats.
    expect(window.localStorage.getItem(STORAGE_KEY)).toContain("fa_secret");
  });

  it("downloads a chat as Markdown", async () => {
    twoChats();
    const create = vi.fn((_: Blob) => "blob:test");
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: create, revokeObjectURL: vi.fn() }));
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    const user = userEvent.setup();
    render(<App />);
    await choose(user, "Return a 201", "Download as Markdown");
    expect((click.mock.contexts[0] as HTMLAnchorElement).download).toMatch(/return-a-201\.md$/);
    expect(await create.mock.calls[0]?.[0].text()).toContain("**You:** Return a 201");
  });
});

describe("an answer in the background", () => {
  it("goes on while another chat is open", async () => {
    let stream: ReturnType<typeof openStream> | undefined;
    twoChats();
    install({
      "/health": () => json(HEALTH),
      "/generate": (_, init) => {
        stream = openStream(init);
        return stream.response;
      },
    });
    const user = userEvent.setup();
    render(<App />);
    await user.type(field(), "Slow question{Enter}");
    await waitFor(() => expect(stream).toBeDefined());
    expect(within(list()).getByRole("button", { name: /Slow question.*answering/ })).toBeInTheDocument();

    await user.click(row("Return a 201"));
    // This chat is free to be asked something.
    expect(screen.getByRole("button", { name: "Send" })).toBeInTheDocument();
    await act(async () => {
      stream?.write(tokenEvent("Finished meanwhile."));
      stream?.write('event: done\ndata: {"finish_reason": "stop", "sources": [], "request_id": "r"}\n\n');
      stream?.end();
    });
    await waitFor(() => expect(within(list()).queryByText(/answering/)).toBeNull());
    await user.click(row("Slow question"));
    expect(await screen.findByText("Finished meanwhile.")).toBeInTheDocument();
  });
});
