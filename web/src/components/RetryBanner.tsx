import type { RetryState } from "../hooks/useChats";

function reasonFor({ status, errorType }: RetryState): string {
  if (errorType === "model_not_ready") return "The model is starting, which takes tens of seconds.";
  if (errorType === "store_unavailable") return "The server cannot reach its database.";
  if (status === 429) return "The server is busy or your rate limit is used up.";
  return "The server is busy.";
}

/** A 429 or 503 with its Retry-After: when the question is sent again. */
export function RetryBanner({ retry, now }: { retry: RetryState; now: number }) {
  const seconds = Math.max(0, Math.ceil((retry.untilMs - now) / 1000));
  return (
    <span className="progress" role="status">
      <span>
        {reasonFor(retry)}{" "}
        {/* Read out once: the reason. The countdown is for the eye. */}
        <span aria-hidden="true">
          Trying again in <span className="progress__count">{seconds} s</span>
        </span>
        <span className="progress__why">
          Attempt {retry.attempt} of {retry.maxAttempts}
        </span>
      </span>
    </span>
  );
}
