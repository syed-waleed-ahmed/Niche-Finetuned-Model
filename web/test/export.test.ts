import { describe, expect, it, vi } from "vitest";

import { canExport, chatToMarkdown, downloadChat, exportFileName } from "../src/state/export";
import { MISSING_IMPORT, WRONG_ARGUMENT, answered, chatOf, checkOf } from "./helpers";

const NOW = new Date(2026, 10, 14, 9, 5);

describe("chat export", () => {
  it("names the file after the local date and the chat", () => {
    const named = (title: string) => exportFileName(chatOf("c", [answered("q", "a")], { title }), NOW);
    expect(named("How do I return a 201?")).toBe("fastapi-assistant-2026-11-14-how-do-i-return-a-201.md");
    expect(named("日本語")).toBe("fastapi-assistant-2026-11-14.md");
  });

  it("writes each question, its answer as it is, and its sources", () => {
    const answer = "Set the status code:\n\n```python\n@app.post(\"/items\", status_code=201)\ndef create(): ...\n```";
    const md = chatToMarkdown(
      chatOf("c", [
        answered("How do I return 201?", answer, {
          modelVersion: "v1",
          sources: [{ url: "https://fastapi.tiangolo.com/x/", heading: "Status", score: 0.8, number: 2 }],
        }),
      ]),
      NOW,
    );
    expect(md.startsWith("# How do I return 201?\n")).toBe(true);
    expect(md).toContain("exported 2026-11-14 09:05.");
    expect(md).toContain(
      `**You:** How do I return 201?\n\n${answer}\n\nSources:\n\n2. [Status](https://fastapi.tiangolo.com/x/)\n\n_Model: v1_`,
    );
  });

  it("writes what the check of the code found, between the answer and its sources", () => {
    const init = { kind: "unknown_attribute", message: "APIRouter has no attribute '__call_all__'.", similar: [], fix: null };
    const md = chatToMarkdown(
      chatOf("c", [
        answered("q", "The answer.", {
          apiCheck: checkOf(
            { ...WRONG_ARGUMENT, similar: ["max_body_size", "body_size"] },
            MISSING_IMPORT,
            init,
          ),
          sources: [{ url: "https://fastapi.tiangolo.com/x/", heading: "Status", score: 0.8 }],
        }),
      ]),
      NOW,
    );
    expect(md).toContain(
      [
        "The answer.",
        "",
        "**Correct this code before you use it**",
        "",
        "- FastAPI() has no argument 'max_request_size'. Similar names that exist: `max_body_size`, `body_size`",
        "- RedirectResponse is used but not imported: `from fastapi.responses import RedirectResponse`",
        "- APIRouter has no attribute '\\_\\_call_all\\_\\_'",
        "",
        "_Compared with FastAPI 0.169.2. The check finds names that do not exist; it does not tell whether the answer solves the question._",
        "",
        "Sources:",
      ].join("\n"),
    );
  });

  it("does not mention a check without findings", () => {
    const written = (apiCheck: ReturnType<typeof checkOf> | null) =>
      chatToMarkdown(chatOf("c", [answered("q", "a", { apiCheck })]), NOW);
    expect(written(checkOf())).toBe(written(null));
  });

  it("writes the version that is shown", () => {
    const chat = chatOf("c", [answered("q", "first")]);
    chat.exchanges[0]?.versions.push(answered("q", "second"));
    expect(chatToMarkdown(chat, NOW)).toContain("first");
    expect(chatToMarkdown(chat, NOW)).not.toContain("second");
  });

  it("leaves out an answer that is still being written, and marks stopped and failed ones", () => {
    const md = chatToMarkdown(
      chatOf("c", [
        answered("stopped one", "partial", { status: "stopped" }),
        answered("failed one", "", {
          status: "error",
          error: { message: "Rate limit exceeded", type: "rate_limit_error", status: 429 },
        }),
        answered("unfinished", "half", { status: "streaming" }),
      ]),
      NOW,
    );
    expect(md).toContain("partial\n_Stopped before the answer was complete._");
    expect(md).toContain("**You:** failed one\n\n_Error: Rate limit exceeded_");
    expect(md).not.toContain("unfinished");
  });

  it("has nothing to export until an answer has ended", () => {
    expect(canExport(null)).toBe(false);
    expect(canExport(chatOf("c", [answered("q", "", { status: "pending" })]))).toBe(false);
    expect(canExport(chatOf("c", [answered("q", "a")]))).toBe(true);
  });

  it("downloads through a temporary link and releases the URL", () => {
    vi.useFakeTimers();
    const create = vi.fn(() => "blob:test");
    const revoke = vi.fn();
    vi.stubGlobal("URL", { ...URL, createObjectURL: create, revokeObjectURL: revoke });
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    try {
      downloadChat(chatOf("c", [answered("q", "a")]), NOW);
      expect(create).toHaveBeenCalledOnce();
      const link = click.mock.contexts[0] as HTMLAnchorElement;
      expect(link.download).toBe("fastapi-assistant-2026-11-14-q.md");
      expect(document.querySelector("a[download]")).toBeNull();
      vi.runAllTimers();
      expect(revoke).toHaveBeenCalledWith("blob:test");
    } finally {
      click.mockRestore();
      vi.unstubAllGlobals();
      vi.useRealTimers();
    }
  });
});
