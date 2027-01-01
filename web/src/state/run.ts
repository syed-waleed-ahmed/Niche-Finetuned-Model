/** The numbers of one answer, as rows for the details panel. */

import { endpointPath } from "../api/requests";
import { isRunning, type Answer } from "./chat";

export interface RunRow {
  label: string;
  value: string;
  /** Says what the value means, where that is not obvious. */
  note?: string;
  mono?: boolean;
  copy?: boolean;
}

export function formatDuration(ms: number): string {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}

const FINISH_NOTES: Record<string, string> = {
  stop: "The model ended the answer",
  length: "Cut off by the token limit",
  timeout: "Cut off by the server's time limit",
  cancelled: "Stopped by you",
  interrupted: "The page was closed",
};

const RETRIEVAL_NAMES: Record<string, string> = { null: "Server default", true: "On", false: "Off" };

const CACHE_NOTES: Record<string, string> = {
  HIT: "Replayed from the edge cache, not generated again",
  MISS: "Not in the edge cache, so generated",
  BYPASS: "Not cacheable, so generated",
};

/** Whether the text was replayed: then its speed says nothing about the model. */
export function isReplay(answer: Answer): boolean {
  return answer.meta?.cache === "HIT";
}

/** Whether the edge let another model answer, because the service could not be reached. */
export function isFromBackup(answer: Answer): boolean {
  return answer.meta?.servedBy === "backup" && answer.status === "done";
}

export function tokensPerSecond(answer: Answer): number | null {
  const tokens = answer.usage?.completion_tokens ?? 0;
  if (!answer.settings?.stream || isReplay(answer) || !tokens) return null;
  if (answer.finishedAt === null || answer.firstTokenAt === null) return null;
  const seconds = (answer.finishedAt - answer.firstTokenAt) / 1000;
  return seconds > 0 ? tokens / seconds : null;
}

export function runRows(answer: Answer): RunRow[] {
  const rows: RunRow[] = [];
  const add = (label: string, value: string | null, extra: Omit<RunRow, "label" | "value"> = {}) => {
    if (value !== null) rows.push({ label, value, ...extra });
  };
  const note = (text: string | undefined) => (text ? { note: text } : {});
  const { settings, usage, meta } = answer;

  add("Model", answer.modelVersion, { mono: true });
  if (settings) {
    add("Endpoint", `POST ${endpointPath(settings.mode)}`, { mono: true });
    add(
      "Temperature",
      String(settings.temperature),
      note(
        answer.resampled
          ? "Raised from 0, so that the answer differs"
          : settings.temperature === 0
            ? "Always the most likely token"
            : undefined,
      ),
    );
    add("Token limit", String(settings.maxNewTokens));
    if (settings.mode === "generate") add("Retrieval", RETRIEVAL_NAMES[String(settings.useRetrieval)] ?? null);
  }
  if (usage) {
    add("Tokens", `${usage.prompt_tokens} in, ${usage.completion_tokens} out`);
  }
  if (settings?.stream && answer.firstTokenAt !== null) {
    add("First token", formatDuration(answer.firstTokenAt - answer.startedAt));
  }
  if (answer.finishedAt !== null) {
    add("Total time", formatDuration(answer.finishedAt - answer.startedAt));
  }
  const speed = tokensPerSecond(answer);
  add("Speed", speed === null ? null : `${speed.toFixed(1)} tokens/s`);
  if (answer.finishReason) {
    add("Finish reason", answer.finishReason, { mono: true, ...note(FINISH_NOTES[answer.finishReason]) });
  }
  if (answer.attempts > 1) {
    add("Attempts", String(answer.attempts), note("The server was busy or starting; times are of the last one"));
  }
  if (meta?.cache) add("Edge cache", meta.cache, { mono: true, ...note(CACHE_NOTES[meta.cache]) });
  add("Served by", meta?.servedBy ?? null, { mono: true });
  if (!isRunning(answer)) add("Request id", answer.requestId, { mono: true, copy: true });
  return rows;
}
