/** The chat list: grouped by day, or filtered by a search. */

import type { Chat } from "./chat";

export interface ChatGroup {
  label: "Today" | "Yesterday" | "Previous 7 days" | "Older";
  chats: Chat[];
}

/** Newest first, in groups by the reader's own calendar days; empty groups are left out. */
export function groupChats(chats: readonly Chat[], now: Date): ChatGroup[] {
  const dayStart = (daysAgo: number) =>
    new Date(now.getFullYear(), now.getMonth(), now.getDate() - daysAgo).getTime();
  const groups: (ChatGroup & { from: number })[] = [
    { label: "Today", from: dayStart(0), chats: [] },
    { label: "Yesterday", from: dayStart(1), chats: [] },
    { label: "Previous 7 days", from: dayStart(7), chats: [] },
    { label: "Older", from: -Infinity, chats: [] },
  ];
  for (const chat of byNewest(chats)) {
    groups.find((g) => chat.updatedAt >= g.from)?.chats.push(chat);
  }
  return groups.filter((g) => g.chats.length).map(({ label, chats: found }) => ({ label, chats: found }));
}

export function byNewest(chats: readonly Chat[]): Chat[] {
  return [...chats].sort((a, b) => b.updatedAt - a.updatedAt);
}

export interface SearchHit {
  chat: Chat;
  /** Where the text was found, when the title alone does not show it. */
  excerpt: Excerpt | null;
}

export interface Excerpt {
  before: string;
  match: string;
  after: string;
}

const BEFORE = 24;
const AFTER = 60;

function excerptOf(text: string, term: string): Excerpt | null {
  const flat = text.replace(/\s+/g, " ");
  const at = flat.toLowerCase().indexOf(term);
  if (at === -1) return null;
  const start = Math.max(0, at - BEFORE);
  return {
    before: `${start > 0 ? "…" : ""}${flat.slice(start, at)}`,
    match: flat.slice(at, at + term.length),
    after: flat.slice(at + term.length, at + term.length + AFTER),
  };
}

/** The chats that contain every word of the query, in the title, questions or answers. */
export function searchChats(chats: readonly Chat[], query: string): SearchHit[] {
  const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (!terms.length) return [];
  const hits: SearchHit[] = [];
  for (const chat of byNewest(chats)) {
    const texts = chat.exchanges.flatMap((x) => x.versions.flatMap((v) => [v.question, v.content]));
    const title = chat.title.toLowerCase();
    const missing = terms.filter((term) => !title.includes(term));
    const found = missing.map((term) => {
      for (const text of texts) {
        const excerpt = excerptOf(text, term);
        if (excerpt) return excerpt;
      }
      return null;
    });
    if (found.some((excerpt) => excerpt === null)) continue;
    hits.push({ chat, excerpt: found[0] ?? null });
  }
  return hits;
}
