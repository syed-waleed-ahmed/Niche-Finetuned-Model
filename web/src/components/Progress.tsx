import type { RetryState } from "../hooks/useChats";
import { useNow } from "../hooks/useNow";
import type { Answer } from "../state/chat";
import { RetryBanner } from "./RetryBanner";

/** When a wait is long enough to say how long, and to say why it may be long. */
const SHOW_SECONDS_AFTER = 3;
const EXPLAIN_AFTER = 8;

interface Props {
  answer: Answer;
  retry: RetryState | null;
  /** From `/health`; null while it has not answered. */
  modelLoaded: boolean | null;
}

/** What is happening while an answer is on its way. */
export function Progress({ answer, retry, modelLoaded }: Props) {
  const now = useNow(250);
  if (retry) return <RetryBanner retry={retry} now={now} />;
  const seconds = Math.max(0, Math.floor((now - answer.startedAt) / 1000));
  const elapsed = seconds >= SHOW_SECONDS_AFTER ? `, ${seconds} s` : "";
  if (answer.content) return <span className="progress">Writing{elapsed}</span>;
  const starting = modelLoaded === false;
  return (
    <span className="progress">
      <span className="caret" aria-hidden="true" />
      <span>
        {starting ? "The model is starting" : "Waiting for the model"}
        {elapsed}
        {starting ? (
          <span className="progress__why">This takes tens of seconds after the server has been idle.</span>
        ) : seconds >= EXPLAIN_AFTER && answer.status === "pending" ? (
          <span className="progress__why">
            If the server was idle, it has to start the model first, which takes tens of seconds.
          </span>
        ) : null}
      </span>
    </span>
  );
}
