import { DEFAULT_ANSWER_SETTINGS } from "../api/requests";
import type { Answer } from "../state/chat";
import { describeOutcome, nextTokenLimit, type FailureContext, type NextStep } from "../state/outcome";

interface Props {
  answer: Answer;
  last: boolean;
  context: FailureContext;
  onStep: (step: NextStep, answer: Answer) => void;
}

function stepLabel(step: NextStep, answer: Answer): string {
  switch (step) {
    case "retry":
      return answer.status === "error" ? "Try again" : "Ask again";
    case "key":
      return "Enter API key";
    case "edit":
      return "Edit question";
    case "connection":
      return "Check the base URL";
    case "raise-limit":
      return `Raise the limit to ${nextTokenLimit(answer.settings?.maxNewTokens ?? DEFAULT_ANSWER_SETTINGS.maxNewTokens)} and ask again`;
  }
}

/** Shown under an answer that failed, was stopped or was cut off, with what to do next. */
export function AnswerNotice({ answer, last, context, onStep }: Props) {
  const outcome = describeOutcome(answer, context);
  if (!outcome) return null;
  const failed = answer.status === "error";
  return (
    <div className={`notice notice--${outcome.tone}`} role={failed ? "alert" : undefined}>
      {outcome.title ? <p className="notice__title">{outcome.title}</p> : null}
      <p className="notice__text">{outcome.text}</p>
      {last ? (
        <div className="notice__steps">
          {outcome.steps.map((step, i) => (
            <button
              key={step}
              type="button"
              className={`btn btn--sm ${i > 0 ? "btn--quiet" : ""}`}
              onClick={() => onStep(step, answer)}
            >
              {stepLabel(step, answer)}
            </button>
          ))}
          {failed && answer.error ? (
            <code className="notice__code">
              {answer.error.status ? `${answer.error.status} ` : ""}
              {answer.error.type}
            </code>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
