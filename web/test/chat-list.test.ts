import { describe, expect, it } from "vitest";

import { groupChats, searchChats } from "../src/state/chatList";
import { answered, chatOf } from "./helpers";

const NOW = new Date(2026, 10, 14, 9, 0);
const at = (day: number, hour: number) => new Date(2026, 10, day, hour).getTime();
const chat = (id: string, updatedAt: number) => chatOf(id, [answered(id, "text")], { updatedAt });

describe("groupChats", () => {
  it("groups by calendar day, not by hours passed", () => {
    const groups = groupChats(
      [chat("week", at(8, 12)), chat("late", at(13, 23)), chat("early", at(14, 1)), chat("old", at(2, 9)), chat("now", at(14, 8))],
      NOW,
    );
    expect(groups.map((g) => [g.label, g.chats.map((c) => c.id)])).toEqual([
      ["Today", ["now", "early"]],
      ["Yesterday", ["late"]],
      ["Previous 7 days", ["week"]],
      ["Older", ["old"]],
    ]);
  });

  it("leaves out empty groups", () => {
    expect(groupChats([], NOW)).toEqual([]);
    expect(groupChats([chat("a", at(1, 1))], NOW).map((g) => g.label)).toEqual(["Older"]);
  });
});

describe("searchChats", () => {
  const chats = [
    chatOf("status", [answered("How do I return a 201?", "Set `status_code=201` on the\ndecorator.")], { updatedAt: 1 }),
    chatOf("cors", [answered("CORS error", "Add CORSMiddleware."), answered("And cookies?", "allow_credentials")], {
      updatedAt: 2,
    }),
  ];

  it("finds titles without an excerpt", () => {
    expect(searchChats(chats, "cors")).toEqual([{ chat: chats[1], excerpt: null }]);
  });

  it("finds later questions and answers, and shows where", () => {
    expect(searchChats(chats, "THE decorator")[0]).toMatchObject({
      chat: { id: "status" },
      excerpt: { before: "…et `status_code=201` on ", match: "the", after: " decorator." },
    });
    expect(searchChats(chats, "cookies")[0]?.excerpt?.match).toBe("cookies");
  });

  it("needs every word", () => {
    expect(searchChats(chats, "cors decorator")).toEqual([]);
    expect(searchChats(chats, "error credentials").map((h) => h.chat.id)).toEqual(["cors"]);
    expect(searchChats(chats, "  ")).toEqual([]);
  });
});
