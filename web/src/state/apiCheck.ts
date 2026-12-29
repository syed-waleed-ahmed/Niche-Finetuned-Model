/**
 * What to tell the reader about the check of an answer's code. Pure functions: the page,
 * the announcement and the export say the same.
 */

import type { ApiProblem } from "../api/types";
import type { Answer } from "./chat";

export interface CheckReport {
  /** "hint": only imports are missing, and adding them is all there is to do. */
  tone: "hint" | "warn";
  title: string;
  problems: ApiProblem[];
  /** What was compared, and what the check cannot tell. */
  scope: string;
}

/**
 * Null when there is nothing to correct. An answer that was checked without a finding
 * gets no mention either: most of those are not fully right, so it would promise too much.
 */
export function describeCheck(answer: Answer): CheckReport | null {
  const check = answer.apiCheck;
  if (answer.status !== "done" || !check?.problems.length) return null;
  const { problems } = check;
  const onlyImports = problems.every((problem) => problem.kind === "missing_import");
  return {
    tone: onlyImports ? "hint" : "warn",
    title: onlyImports
      ? `Add the missing import${problems.length === 1 ? "" : "s"} before you use this code`
      : "Correct this code before you use it",
    problems,
    scope: `Compared with FastAPI ${check.fastapi_version}. The check finds names that do not exist; it does not tell whether the answer solves the question.`,
  };
}

export function similarLabel(names: string[]): string {
  return names.length === 1 ? "Similar name that exists:" : "Similar names that exist:";
}
