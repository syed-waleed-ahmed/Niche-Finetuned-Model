import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { App } from "../src/App";
import { STORAGE_KEY } from "../src/state/settings";
import { HEALTH, doneEvent, install, json, streamed, type Handler } from "./helpers";

const field = () => screen.getByLabelText("Your FastAPI question");
const versions = () => screen.getByRole("group", { name: "Versions of this answer" });
const details = () => screen.getByRole("complementary", { name: "Answer details" });

/** The bodies sent to an address, in order. */
function bodies(calls: { url: string; init: RequestInit }[], url: string) {
  return calls.filter((c) => c.url === url).map((c) => JSON.parse(c.init.body as string));
}

/** Ask one question, answered by the texts in turn. */
async function start(texts: string[], handlers: Record<string, Handler> = {}) {
  let n = 0;
  const calls = install({
    "/health": () => json({ ...HEALTH, access: "public" }),
    "/generate": () => {
      const text = texts[n] ?? "no more answers";
      n += 1;
      return streamed(text, `req-${n}`);
    },
    ...handlers,
  });
  const user = userEvent.setup();
  render(<App />);
  await user.type(field(), "What is Depends?{Enter}");
  await screen.findByRole("group", { name: "Rate this answer" });
  return { user, calls };
}

beforeEach(() => {
  window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ version: 2 }));
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("another version of an answer", () => {
  it("raises a temperature of 0, says so, and keeps both answers", async () => {
    const { user, calls } = await start(["First answer.", "Second answer."]);
    await user.click(screen.getByRole("button", { name: "Regenerate" }));
    expect(await screen.findByText("Second answer.")).toBeInTheDocument();
    expect(bodies(calls, "/generate").map((b) => b.temperature)).toEqual([0, 0.7]);
    expect(bodies(calls, "/generate")[1].question).toBe("What is Depends?");

    expect(versions()).toHaveTextContent("2 / 2");
    await user.click(await screen.findByRole("button", { name: "Details" }));
    expect(within(details()).getByText("Raised from 0, so that the answer differs")).toBeInTheDocument();

    await user.click(within(versions()).getByRole("button", { name: "Previous version" }));
    expect(screen.getByText("First answer.")).toBeInTheDocument();
    expect(screen.queryByText("Second answer.")).toBeNull();
    expect(versions()).toHaveTextContent("1 / 2");
    expect(within(versions()).getByRole("button", { name: "Previous version" })).toBeDisabled();
    // The setting itself stays as it is.
    await user.type(field(), "Next question{Enter}");
    await screen.findByText("no more answers");
    expect(bodies(calls, "/generate")[2].temperature).toBe(0);
  });

  it("uses the temperature from the settings when it is above 0", async () => {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ version: 2, temperature: 0.4 }));
    const { user, calls } = await start(["First answer.", "Second answer."]);
    await user.click(screen.getByRole("button", { name: "Regenerate" }));
    await screen.findByText("Second answer.");
    expect(bodies(calls, "/generate").map((b) => b.temperature)).toEqual([0.4, 0.4]);
  });

  it("is offered for the last answer only", async () => {
    const { user } = await start(["First answer.", "Second answer."]);
    await user.type(field(), "And yield?{Enter}");
    await screen.findByText("Second answer.");
    await waitFor(() => expect(screen.getAllByRole("button", { name: "Copy answer as Markdown" })).toHaveLength(2));
    expect(screen.getAllByRole("button", { name: "Regenerate" })).toHaveLength(1);
    expect(screen.getAllByRole("button", { name: "Edit question" })).toHaveLength(1);
  });
});

describe("editing the last question", () => {
  it("asks the new wording and keeps the earlier version", async () => {
    const { user, calls } = await start(["First answer.", "Second answer."]);
    await user.click(screen.getByRole("button", { name: "Edit question" }));
    const editor = screen.getByRole("textbox", { name: "Edit question" });
    expect(editor).toHaveFocus();
    // The form is the only way to ask again while it is open.
    expect(screen.queryByRole("button", { name: "Regenerate" })).toBeNull();
    await user.clear(editor);
    await user.type(editor, "What does Depends do?{Enter}");

    expect(await screen.findByText("Second answer.")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "What does Depends do?", level: 2 })).toBeInTheDocument();
    expect(bodies(calls, "/generate")[1]).toMatchObject({ question: "What does Depends do?", temperature: 0 });

    await user.click(within(versions()).getByRole("button", { name: "Previous version" }));
    expect(screen.getByRole("heading", { name: "What is Depends?", level: 2 })).toBeInTheDocument();
    expect(screen.getByText("First answer.")).toBeInTheDocument();
  });

  it("is left with Escape, which gives the focus back", async () => {
    const { user, calls } = await start(["First answer."]);
    await user.click(screen.getByRole("button", { name: "Edit question" }));
    await user.keyboard("more{Escape}");
    expect(screen.getByRole("heading", { name: "What is Depends?", level: 2 })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Edit question" })).toHaveFocus();
    expect(bodies(calls, "/generate")).toHaveLength(1);
  });
});

describe("an answer cut off by its token limit", () => {
  it("can be asked again with a higher one, which is kept", async () => {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ version: 3, maxNewTokens: 256 }));
    let n = 0;
    const { user, calls } = await start([], {
      "/generate": () =>
        n++ === 0 ? streamed("Cut", "r1", doneEvent("r1", "length", 256)) : streamed("Whole answer.", "r2"),
    });
    expect(screen.getByText("Cut off at the limit of 256 tokens")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Raise the limit to 384 and ask again" }));
    expect(await screen.findByText("Whole answer.")).toBeInTheDocument();
    expect(bodies(calls, "/generate").map((b) => b.max_new_tokens)).toEqual([256, 384]);
    expect(screen.getByText(/temperature 0, 384 tokens/)).toBeInTheDocument();
  });
});

describe("an answer cut off by the server before that limit", () => {
  it("offers to change the question, since a higher limit would not help", async () => {
    await start([], { "/generate": () => streamed("Cut", "r1", doneEvent("r1", "length", 200)) });
    expect(screen.getByText("Cut off after 200 tokens")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Raise the limit/ })).toBeNull();
  });
});

describe("copying an answer", () => {
  it("copies its Markdown", async () => {
    const { user } = await start(["Use `Depends`:\n\n```python\nx = Depends(f)\n```"]);
    await user.click(screen.getByRole("button", { name: "Copy answer as Markdown" }));
    expect(await navigator.clipboard.readText()).toBe("Use `Depends`:\n\n```python\nx = Depends(f)\n```");
    expect(await screen.findByText("Copied to the clipboard")).toBeInTheDocument();
  });
});

describe("rating an answer", () => {
  it("sends the rating once, together with its comment", async () => {
    const { user, calls } = await start(["First answer."], {
      "/v1/feedback": () => json({ status: "recorded" }),
    });
    const bad = screen.getByRole("button", { name: "Bad answer" });
    await user.click(bad);
    const comment = screen.getByRole("textbox", { name: "Comment, optional" });
    expect(comment).toHaveFocus();
    expect(bodies(calls, "/v1/feedback")).toEqual([]);
    await user.type(comment, "Wrong import{Enter}");

    expect(await screen.findByText("Rating sent")).toBeInTheDocument();
    expect(bodies(calls, "/v1/feedback")).toEqual([
      { request_id: "req-1", rating: -1, comment: "Wrong import" },
    ]);
    expect(bad).toHaveAttribute("aria-pressed", "true");
    expect(bad).toHaveFocus();
  });

  it("needs no comment, and can be cancelled", async () => {
    const { user, calls } = await start(["First answer."], {
      "/v1/feedback": () => json({ status: "recorded" }),
    });
    const good = screen.getByRole("button", { name: "Good answer" });
    await user.click(good);
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("textbox", { name: "Comment, optional" })).toBeNull();
    expect(good).toHaveFocus();
    await user.click(good);
    await user.click(screen.getByRole("button", { name: "Send rating" }));
    await screen.findByText("Rating sent");
    expect(bodies(calls, "/v1/feedback")).toEqual([{ request_id: "req-1", rating: 1 }]);
  });

  it("ends when the server no longer knows the answer", async () => {
    const { user, calls } = await start(["First answer."], {
      "/v1/feedback": () => json({ detail: "Unknown request id" }, { status: 404 }),
    });
    await user.click(screen.getByRole("button", { name: "Good answer" }));
    await user.click(screen.getByRole("button", { name: "Send rating" }));
    expect(await screen.findByText("This answer can no longer be rated")).toBeInTheDocument();
    expect(screen.queryByRole("group", { name: "Rate this answer" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Send rating" })).toBeNull();
    expect(bodies(calls, "/v1/feedback")).toHaveLength(1);
  });

  it("keeps the comment when it could not be sent", async () => {
    const { user } = await start(["First answer."], {
      "/v1/feedback": () => json({ detail: "Queue full" }, { status: 503 }),
    });
    await user.click(screen.getByRole("button", { name: "Good answer" }));
    await user.type(screen.getByRole("textbox", { name: "Comment, optional" }), "Clear{Enter}");
    expect(await screen.findByText("Not sent: Queue full")).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Comment, optional" })).toHaveValue("Clear");
  });
});
