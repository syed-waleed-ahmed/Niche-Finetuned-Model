/**
 * Reads the `api_check` of an answer. It only comments on an answer, so one that is not
 * as described in `types.ts` counts as absent and never as an error.
 */

import type { ApiCheck, ApiProblem } from "./types";

const MAX_SIMILAR = 3;

function parseProblem(value: unknown): ApiProblem | null {
  if (typeof value !== "object" || value === null) return null;
  // A server may leave out what a problem does not have.
  const { kind, message, similar = [], fix = null } = value as Record<string, unknown>;
  if (typeof kind !== "string" || typeof message !== "string" || !message.trim()) return null;
  if (!Array.isArray(similar) || !similar.every((name) => typeof name === "string")) return null;
  if (fix !== null && typeof fix !== "string") return null;
  return { kind, message, similar: similar.slice(0, MAX_SIMILAR), fix: fix || null };
}

/** Null when nothing was checked, and for anything that is not a check. */
export function parseApiCheck(value: unknown): ApiCheck | null {
  if (typeof value !== "object" || value === null) return null;
  const { fastapi_version: version, problems } = value as Record<string, unknown>;
  if (typeof version !== "string" || !version || !Array.isArray(problems)) return null;
  const parsed = problems.map(parseProblem);
  return parsed.every((problem) => problem !== null)
    ? { fastapi_version: version, problems: parsed }
    : null;
}
