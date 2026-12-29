import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { ApiCheck } from "../src/api/types";
import { App } from "../src/App";
import { CheckNotice } from "../src/components/CheckNotice";
import { saveActiveChat, saveChat } from "../src/state/chatStorage";
import { STORAGE_KEY } from "../src/state/settings";
import {
  HEALTH,
  MISSING_IMPORT,
  WRONG_ARGUMENT,
  answered,
  chatOf,
  checkOf,
  doneEvent,
  install,
  json,
  openStream,
  streamed,
  tokenEvent,
} from "./helpers";

const notice = () => screen.getByRole("region", { name: "Check of the code" });
const noNotice = () => expect(screen.queryByRole("region", { name: "Check of the code" })).toBeNull();
const show = (apiCheck: ApiCheck | null) =>
  render(<CheckNotice answer={answered("q", "a", { apiCheck })} />);

describe("the check of an answer's code", () => {
  it("shows nothing at all without a finding", () => {
    expect(show(checkOf()).container).toBeEmptyDOMElement();
    expect(show(null).container).toBeEmptyDOMElement();
  });

  it("warns of a wrong name and names what exists", () => {
    show(checkOf({ ...WRONG_ARGUMENT, similar: ["max_body_size", "body_size"] }));
    expect(notice()).toHaveClass("notice--warn");
    expect(notice()).not.toHaveAttribute("role", "alert");
    expect(within(notice()).getByText("Correct this code before you use it")).toBeInTheDocument();
    const [problem] = within(notice()).getAllByRole("listitem");
    expect(problem).toHaveTextContent(
      "FastAPI() has no argument 'max_request_size'Similar names that exist: max_body_size, body_size",
    );
    expect(within(notice()).getByText("max_body_size").tagName).toBe("CODE");
    expect(within(notice()).queryByRole("button")).toBeNull();
    expect(notice()).toHaveTextContent(
      "Compared with FastAPI 0.169.2. The check finds names that do not exist; it does not tell whether the answer solves the question.",
    );
  });

  it("speaks of one similar name, or of none", () => {
    show(checkOf(WRONG_ARGUMENT, { ...WRONG_ARGUMENT, similar: [] }));
    const [one, none] = within(notice()).getAllByRole("listitem");
    expect(one).toHaveTextContent("Similar name that exists: max_body_size");
    expect(none).toHaveTextContent(/^FastAPI\(\) has no argument 'max_request_size'$/);
  });

  it("gives a missing import as a hint, with the line to copy", async () => {
    const user = userEvent.setup();
    show(checkOf(MISSING_IMPORT));
    expect(notice()).not.toHaveClass("notice--warn");
    expect(within(notice()).getByText("Add the missing import before you use this code")).toBeInTheDocument();
    expect(within(notice()).getByText(MISSING_IMPORT.fix ?? "").tagName).toBe("CODE");
    await user.click(within(notice()).getByRole("button", { name: `Copy ${MISSING_IMPORT.fix}` }));
    expect(await navigator.clipboard.readText()).toBe("from fastapi.responses import RedirectResponse");
  });

  it("shows the message of a kind it does not know", () => {
    show(checkOf({ kind: "later", message: "Item.dict() was removed", similar: [], fix: null }));
    expect(notice()).toHaveClass("notice--warn");
    expect(within(notice()).getByText("Item.dict() was removed")).toBeInTheDocument();
  });

  it("lists five problems and the rest on request", async () => {
    const user = userEvent.setup();
    const problems = Array.from({ length: 7 }, (_, i) => ({ ...WRONG_ARGUMENT, message: `Problem ${i + 1}` }));
    const { unmount } = show(checkOf(...problems.slice(0, 5)));
    expect(within(notice()).getAllByRole("listitem")).toHaveLength(5);
    expect(within(notice()).queryByRole("button")).toBeNull();
    unmount();

    show(checkOf(...problems));
    expect(within(notice()).getAllByRole("listitem")).toHaveLength(5);
    const more = within(notice()).getByRole("button", { name: "Show 2 more" });
    expect(more).toHaveAttribute("aria-expanded", "false");
    more.focus();
    await user.keyboard("{Enter}");
    expect(within(notice()).getAllByRole("listitem")).toHaveLength(7);
    expect(more).toHaveFocus();
    expect(more).toHaveAttribute("aria-expanded", "true");
    await user.click(within(notice()).getByRole("button", { name: "Show fewer" }));
    expect(within(notice()).getAllByRole("listitem")).toHaveLength(5);
  });
});

describe("in a chat", () => {
  const field = () => screen.getByLabelText("Your FastAPI question");
  const checked = (requestId: string, apiCheck: ApiCheck | null) =>
    doneEvent(requestId, "stop", 12, { api_check: apiCheck });

  /** Ask one question; the checks are those of its answers in turn. */
  async function start(...checks: (ApiCheck | null)[]) {
    let n = 0;
    install({
      "/health": () => json({ ...HEALTH, access: "public" }),
      "/generate": () => {
        const done = checked(`req-${n + 1}`, checks[n] ?? null);
        n += 1;
        return streamed(`Answer ${n}.`, `req-${n}`, done);
      },
    });
    const user = userEvent.setup();
    const view = render(<App />);
    await user.type(field(), "What is Depends?{Enter}");
    await screen.findByRole("group", { name: "Rate this answer" });
    return { user, view };
  }

  beforeEach(() => {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ version: 3 }));
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("appears once the answer is complete, between its text and its sources", async () => {
    let stream: ReturnType<typeof openStream> | undefined;
    install({
      "/health": () => json({ ...HEALTH, access: "public" }),
      "/generate": (_, init) => {
        stream = openStream(init);
        return stream.response;
      },
    });
    const user = userEvent.setup();
    render(<App />);
    await user.type(field(), "What is Depends?{Enter}");
    await waitFor(() => expect(stream).toBeDefined());
    stream?.write(tokenEvent("The answer."));
    await screen.findByText("The answer.");
    noNotice();
    stream?.write(checked("r", checkOf(WRONG_ARGUMENT)));
    stream?.end();
    await screen.findByRole("group", { name: "Rate this answer" });
    const answer = screen.getByRole("article", { name: "Answer" });
    expect(answer).toHaveTextContent(/The answer\..*Correct this code before you use it.*Response Status Code/);
  });

  it("is announced with the end of the answer, politely", async () => {
    await start(checkOf(WRONG_ARGUMENT));
    const said = screen.getByText("Answer complete, with 1 source. Correct this code before you use it.");
    expect(said).toHaveAttribute("aria-live", "polite");
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("is not mentioned at the end of an answer without findings", async () => {
    await start(checkOf());
    expect(screen.getByText("Answer complete, with 1 source.")).toHaveAttribute("aria-live", "polite");
    noNotice();
  });

  it("leaves no trace of a check without findings, in the details either", async () => {
    install({ "/health": () => json({ ...HEALTH, access: "public" }) });
    const user = userEvent.setup();
    /** What the page says about a saved answer, whose times are always the same. */
    const page = async (apiCheck: ApiCheck | null) => {
      const chat = chatOf("c", [answered("q", "The answer.", { apiCheck })]);
      saveChat(chat, [chat], window.localStorage);
      saveActiveChat("c", window.sessionStorage);
      const { unmount } = render(<App />);
      await user.click(screen.getByRole("button", { name: "Details" }));
      const details = within(screen.getByRole("complementary", { name: "Answer details" }));
      const text = [
        screen.getByRole("article", { name: "Answer" }),
        ...details.getAllByRole("heading"),
        ...details.getAllByRole("term"),
        ...details.getAllByRole("definition"),
      ].map((element) => element.textContent);
      unmount();
      return text;
    };
    expect(await page(checkOf())).toEqual(await page(null));
  });

  it("belongs to one version of the answer, and is there after a reload", async () => {
    const { user, view } = await start(checkOf(WRONG_ARGUMENT), checkOf());
    expect(notice()).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Regenerate" }));
    await screen.findByText("Answer 2.");
    await screen.findByRole("group", { name: "Rate this answer" });
    noNotice();
    await user.click(screen.getByRole("button", { name: "Previous version" }));
    expect(notice()).toHaveTextContent("max_request_size");

    await waitFor(() => expect(JSON.stringify({ ...window.localStorage })).toContain("max_request_size"));
    view.unmount();
    render(<App />);
    expect(await screen.findByText("Answer 1.")).toBeInTheDocument();
    expect(notice()).toHaveTextContent("max_request_size");
    await user.click(screen.getByRole("button", { name: "Next version" }));
    noNotice();
  });

  it("does not offer to write the answer again", async () => {
    await start(checkOf(WRONG_ARGUMENT));
    expect(within(notice()).queryByRole("button")).toBeNull();
  });
});
