import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { App } from "../src/App";
import { STORAGE_KEY, loadSettings } from "../src/state/settings";
import { THEME_STORAGE_KEY } from "../src/state/theme";
import { EXAMPLE, HEALTH, doneEvent, install, json, openStream, setViewport, sse } from "./helpers";

const field = () => screen.getByLabelText("Your FastAPI question");
const button = (name: string | RegExp) => screen.getByRole("button", { name });
const rail = () => screen.queryByRole("navigation", { name: "Chats" });

async function openSettings(user: ReturnType<typeof userEvent.setup>, tab: string) {
  await user.click(button("Settings"));
  await user.click(screen.getByRole("tab", { name: tab }));
  return screen.getByRole("dialog", { name: "Settings" });
}

beforeEach(() => {
  window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ version: 2, apiKey: "fa_test" }));
  install({ "/health": () => json(HEALTH) });
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("theme", () => {
  it("cycles system, light and dark, and is kept", async () => {
    const user = userEvent.setup();
    render(<App />);
    const root = document.documentElement;
    const toggle = button("Theme: System");
    expect(root).not.toHaveAttribute("data-theme");

    await user.click(toggle);
    expect(root).toHaveAttribute("data-theme", "light");
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("light");
    expect(toggle).toHaveAccessibleName("Theme: Light");
    await user.click(toggle);
    expect(root).toHaveAttribute("data-theme", "dark");
    await user.click(toggle);
    expect(root).not.toHaveAttribute("data-theme");
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("system");
  });

  it("is restored on load, and can be chosen in the settings", async () => {
    window.localStorage.setItem(THEME_STORAGE_KEY, "dark");
    const user = userEvent.setup();
    render(<App />);
    expect(document.documentElement).toHaveAttribute("data-theme", "dark");
    const dialog = await openSettings(user, "Appearance");
    expect(within(dialog).getByRole("radio", { name: "Dark" })).toBeChecked();
    await user.click(within(dialog).getByRole("radio", { name: "Light" }));
    expect(document.documentElement).toHaveAttribute("data-theme", "light");
  });

  it("still works when storage throws", async () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError");
    });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError");
    });
    const user = userEvent.setup();
    render(<App />);
    await user.click(button("Theme: System"));
    expect(document.documentElement).toHaveAttribute("data-theme", "light");
  });
});

describe("the chat list panel", () => {
  it("can be hidden on a wide screen, and stays hidden after a reload", async () => {
    const user = userEvent.setup();
    const page = render(<App />);
    expect(rail()).toBeInTheDocument();
    await user.click(button("Hide chats"));
    expect(rail()).toBeNull();
    page.unmount();

    render(<App />);
    expect(rail()).toBeNull();
    await user.click(button("Show chats"));
    expect(rail()).toBeInTheDocument();
  });

  it("is a drawer on a narrow screen: Escape closes it and gives the focus back", async () => {
    setViewport("narrow");
    const user = userEvent.setup();
    render(<App />);
    expect(rail()).toBeNull();
    await user.click(button("Show chats"));
    const drawer = screen.getByRole("dialog", { name: "Chats" });
    expect(drawer).toContainElement(document.activeElement as HTMLElement);
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(button("Show chats")).toHaveFocus();

    // A click beside the drawer closes it too, a click in it does not.
    await user.click(button("Show chats"));
    await user.click(screen.getByText("FastAPI Assistant"));
    expect(screen.getByRole("dialog", { name: "Chats" })).toBeInTheDocument();
    await user.click(screen.getByRole("dialog", { name: "Chats" }));
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});

describe("the details panel", () => {
  it("is a drawer where there is no room beside the chat", async () => {
    setViewport("compact");
    const user = userEvent.setup();
    render(<App />);
    expect(rail()).toBeInTheDocument();
    await user.click(button("Answer details"));
    const drawer = screen.getByRole("dialog", { name: "Answer details" });
    await user.click(within(drawer).getByRole("button", { name: "Close details" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(button("Answer details")).toHaveFocus();
  });
});

describe("settings", () => {
  it("move between their sections with the arrow keys", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(button("Settings"));
    expect(screen.getByRole("tab", { name: "Answers" })).toHaveFocus();
    await user.keyboard("{ArrowDown}");
    expect(screen.getByRole("tab", { name: "Access" })).toHaveFocus();
    expect(screen.getByRole("tab", { name: "Access" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tabpanel", { name: "Access" })).toBeInTheDocument();
    await user.keyboard("{ArrowUp}{ArrowUp}");
    expect(screen.getByRole("tab", { name: "Service" })).toHaveFocus();
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(button("Settings")).toHaveFocus();
  });

  it("are applied as they are changed, within the limits of the API", async () => {
    const user = userEvent.setup();
    render(<App />);
    const dialog = await openSettings(user, "Answers");
    const limit = within(dialog).getByRole("spinbutton", { name: "Token limit" });
    await user.clear(limit);
    // Nothing is changed while the field is empty.
    expect(loadSettings().maxNewTokens).toBe(256);
    await user.type(limit, "5000");
    await user.tab();
    expect(limit).toHaveValue(1024);
    await user.click(within(dialog).getByRole("radio", { name: "Conversation" }));
    expect(within(dialog).getByRole("combobox", { name: "Documentation retrieval" })).toBeDisabled();
    expect(loadSettings()).toMatchObject({ maxNewTokens: 1024, mode: "chat", apiKey: "fa_test" });

    await user.click(within(dialog).getByRole("button", { name: "Reset to the defaults" }));
    expect(loadSettings()).toMatchObject({ maxNewTokens: 256, mode: "generate", apiKey: "fa_test" });
  });

  it("show the key only on request", async () => {
    const user = userEvent.setup();
    render(<App />);
    const dialog = await openSettings(user, "Access");
    const key = within(dialog).getByLabelText(/^API key/);
    expect(key).toHaveAttribute("type", "password");
    await user.click(within(dialog).getByRole("button", { name: "Show" }));
    expect(key).toHaveAttribute("type", "text");
  });

  it("report the service, with the rate limit from the latest answer", async () => {
    const reset = Date.UTC(2026, 11, 25, 12, 1) / 1000;
    const calls = install({
      "/health": () => json(HEALTH),
      "/generate": () =>
        sse([doneEvent("req-3")], {
          "x-ratelimit-limit": "20",
          "x-ratelimit-remaining": "19",
          "x-ratelimit-reset": String(reset),
        }),
    });
    const user = userEvent.setup();
    render(<App />);
    await user.click(button(EXAMPLE));
    await screen.findByText(/^Answer complete/);
    const dialog = await openSettings(user, "Service");
    const time = new Date(reset * 1000).toLocaleTimeString();
    expect(within(dialog).getByText(`19 of 20 left this minute, resets at ${time}`)).toBeInTheDocument();
    expect(within(dialog).getByText("llamacpp")).toBeInTheDocument();

    const checks = () => calls.filter((c) => c.url === "/health").length;
    const before = checks();
    await user.click(within(dialog).getByRole("button", { name: "Check now" }));
    expect(checks()).toBe(before + 1);
  });
});

describe("keyboard shortcuts", () => {
  it("Ctrl+K goes to the search, also when the list is hidden", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(field());
    await user.keyboard("{Control>}k{/Control}");
    expect(screen.getByRole("searchbox", { name: "Search chats" })).toHaveFocus();

    await user.click(button("Hide chats"));
    await user.keyboard("{Control>}k{/Control}");
    expect(screen.getByRole("searchbox", { name: "Search chats" })).toHaveFocus();
  });

  it("Alt+N starts a new chat and goes to the question", async () => {
    const user = userEvent.setup();
    render(<App />);
    button("Theme: System").focus();
    await user.keyboard("{Alt>}n{/Alt}");
    expect(field()).toHaveFocus();
    expect(field()).toHaveValue("");
  });

  it("? lists the shortcuts, but is only a character while typing", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.type(field(), "Why?");
    expect(field()).toHaveValue("Why?");
    expect(screen.queryByRole("dialog")).toBeNull();

    button("Theme: System").focus();
    await user.keyboard("?");
    const dialog = screen.getByRole("dialog", { name: "Keyboard shortcuts" });
    expect(dialog).toHaveTextContent("Search chats");
    // Shortcuts rest while a dialog is open.
    await user.keyboard("{Control>}k{/Control}");
    expect(dialog).toContainElement(document.activeElement as HTMLElement);
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("Escape closes a dialog before it stops an answer", async () => {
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
    await user.click(button(EXAMPLE));
    await waitFor(() => expect(stream).toBeDefined());
    await user.click(button("Settings"));
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(button("Stop")).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(await screen.findByText(/You stopped this question/)).toBeInTheDocument();
  });
});
