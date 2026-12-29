/**
 * Export a chat as a Markdown file. Pure functions, plus one that triggers the browser
 * download, so the formatting is easy to test.
 */

import type { ApiProblem } from "../api/types";
import { describeCheck, similarLabel } from "./apiCheck";
import { isRunning, shownAnswer, type Answer, type Chat } from "./chat";

function pad(n: number): string {
  return String(n).padStart(2, "0");
}

function dateOf(now: Date): string {
  return `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
}

/** `fastapi-assistant-YYYY-MM-DD-title.md`, in the reader's local date. */
export function exportFileName(chat: Chat, now: Date): string {
  const slug = chat.title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .slice(0, 40)
    .replace(/^-|-$/g, "");
  return `fastapi-assistant-${dateOf(now)}${slug ? `-${slug}` : ""}.md`;
}

/**
 * Keep Markdown from reading plain text as marks, as in `__init__` or `*args`. Names with
 * single underscores inside mean nothing to Markdown and stay readable.
 */
function escaped(text: string): string {
  return text
    .replace(/\s+/g, " ")
    .replace(/[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+|[\\`*_<[\]]/g, (m) => (m.length > 1 ? m : `\\${m}`));
}

function problemLine({ message, similar, fix }: ApiProblem): string {
  const text = `- ${escaped(message.trim().replace(/\.$/, ""))}`;
  if (fix) return `${text}: \`${fix}\``;
  if (!similar.length) return text;
  return `${text}. ${similarLabel(similar)} ${similar.map((name) => `\`${name}\``).join(", ")}`;
}

/** What the check found, all of it: a file has no button for the rest. */
function checkLines(answer: Answer): string[] {
  const report = describeCheck(answer);
  if (!report) return [];
  return ["", `**${report.title}**`, "", ...report.problems.map(problemLine), "", `_${report.scope}_`];
}

/**
 * Each question and the version of its answer that is shown, oldest first. Answers are
 * already Markdown and are kept as they are; one that is still being written is left out.
 */
export function chatToMarkdown(chat: Chat, now: Date): string {
  const parts = [
    `# ${chat.title}`,
    "",
    `FastAPI Assistant, exported ${dateOf(now)} ${pad(now.getHours())}:${pad(now.getMinutes())}. Answers come from a small model; check them before use.`,
  ];
  for (const answer of chat.exchanges.map(shownAnswer)) {
    if (isRunning(answer)) continue;
    parts.push("", "---", "", `**You:** ${answer.question.trim()}`, "");
    if (answer.content.trim()) parts.push(answer.content.trim());
    if (answer.status === "error") {
      parts.push(`_Error: ${answer.error?.message ?? "the request failed"}_`);
    } else if (answer.status === "stopped") {
      parts.push("_Stopped before the answer was complete._");
    }
    parts.push(...checkLines(answer));
    if (answer.sources.length) {
      parts.push("", "Sources:", "");
      answer.sources.forEach((s, i) => {
        parts.push(`${s.number ?? i + 1}. [${s.heading || s.url}](${s.url})`);
      });
    }
    if (answer.modelVersion) parts.push("", `_Model: ${answer.modelVersion}_`);
  }
  return parts.join("\n") + "\n";
}

/** True when there is at least one finished answer to export. */
export function canExport(chat: Chat | null): boolean {
  return chat?.exchanges.some((x) => !isRunning(shownAnswer(x))) ?? false;
}

/** Save the chat through a temporary `<a download>` link. */
export function downloadChat(chat: Chat, now: Date = new Date()): void {
  const blob = new Blob([chatToMarkdown(chat, now)], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = exportFileName(chat, now);
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}
