import { useState } from "react";

import type { ApiProblem } from "../api/types";
import { describeCheck, similarLabel } from "../state/apiCheck";
import type { Answer } from "../state/chat";
import { CopyButton } from "./CopyButton";

/** How many problems are listed before the reader asks for the rest. */
const SHOWN_PROBLEMS = 5;

/** Under an answer whose code cannot be used as it is: what is wrong, and what exists. */
export function CheckNotice({ answer }: { answer: Answer }) {
  const [all, setAll] = useState(false);
  const report = describeCheck(answer);
  if (!report) return null;
  const { problems } = report;
  const rest = problems.length - SHOWN_PROBLEMS;
  return (
    <section
      className={`notice ${report.tone === "warn" ? "notice--warn" : ""}`}
      aria-label="Check of the code"
    >
      <p className="notice__title">{report.title}</p>
      <ul className="problems">
        {(all ? problems : problems.slice(0, SHOWN_PROBLEMS)).map((problem, i) => (
          <li key={i} className="problem">
            {problem.message}
            <Correction problem={problem} />
          </li>
        ))}
      </ul>
      {rest > 0 ? (
        <button
          type="button"
          className="btn btn--sm btn--quiet problems__more"
          aria-expanded={all}
          onClick={() => setAll((v) => !v)}
        >
          {all ? "Show fewer" : `Show ${rest} more`}
        </button>
      ) : null}
      <p className="notice__scope">{report.scope}</p>
    </section>
  );
}

function Correction({ problem: { fix, similar } }: { problem: ApiProblem }) {
  if (fix) {
    return (
      <div className="problem__fix">
        <code>{fix}</code>
        <CopyButton text={fix} ariaLabel={`Copy ${fix}`} iconOnly />
      </div>
    );
  }
  if (!similar.length) return null;
  return (
    <p>
      {similarLabel(similar)}
      {similar.map((name, i) => (
        <span key={i}>
          {i > 0 ? ", " : " "}
          <code>{name}</code>
        </span>
      ))}
    </p>
  );
}
