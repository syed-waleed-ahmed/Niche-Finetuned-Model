import { useEffect, useId, useRef, useState } from "react";

import type { RateResult } from "../hooks/useChats";
import type { Answer } from "../state/chat";
import { ThumbDownIcon, ThumbUpIcon } from "./Icons";

interface Props {
  answer: Answer;
  onRate: (answerId: string, rating: 1 | -1, comment: string) => Promise<RateResult>;
}

const RATING_CLOSED = "This answer can no longer be rated";

/**
 * Rate an answer. The rating is sent together with its comment, not before it: the
 * server keeps every rating it receives, so sending twice would count twice.
 */
export function Feedback({ answer, onRate }: Props) {
  const [choice, setChoice] = useState<1 | -1 | null>(null);
  const [comment, setComment] = useState("");
  const [sending, setSending] = useState(false);
  const [status, setStatus] = useState("");
  const field = useRef<HTMLInputElement>(null);
  const good = useRef<HTMLButtonElement>(null);
  const bad = useRef<HTMLButtonElement>(null);
  const formId = useId();

  useEffect(() => {
    if (choice) field.current?.focus();
  }, [choice]);

  if (answer.ratingClosed) {
    return (
      <span className="feedback__status" role="status">
        {RATING_CLOSED}
      </span>
    );
  }

  const close = () => {
    (choice === 1 ? good : bad).current?.focus();
    setChoice(null);
  };

  const send = async () => {
    if (!choice || sending) return;
    setSending(true);
    setStatus("");
    const result = await onRate(answer.id, choice, comment);
    setSending(false);
    if (result.ok) {
      close();
      setComment("");
      setStatus("Rating sent");
    } else if (!result.closed) {
      setStatus(`Not sent: ${result.message}`);
    }
  };

  const thumb = (rating: 1 | -1) => (
    <button
      ref={rating === 1 ? good : bad}
      type="button"
      className={`btn btn--sm btn--icon btn--quiet ${(choice ?? answer.rating) === rating ? "btn--active" : ""}`}
      aria-label={rating === 1 ? "Good answer" : "Bad answer"}
      title={rating === 1 ? "Good answer" : "Bad answer"}
      aria-pressed={answer.rating === rating}
      aria-expanded={choice === rating}
      aria-controls={choice ? formId : undefined}
      onClick={() => (choice === rating ? close() : setChoice(rating))}
    >
      {rating === 1 ? <ThumbUpIcon size={14} /> : <ThumbDownIcon size={14} />}
    </button>
  );

  return (
    <>
      <div className="feedback" role="group" aria-label="Rate this answer">
        {thumb(1)}
        {thumb(-1)}
      </div>
      <span className="feedback__status" role="status">
        {status}
      </span>
      {choice ? (
        <form
          id={formId}
          className="feedback__form"
          onSubmit={(e) => {
            e.preventDefault();
            void send();
          }}
          onKeyDown={(e) => {
            if (e.key !== "Escape") return;
            e.preventDefault();
            e.stopPropagation();
            close();
          }}
        >
          <input
            ref={field}
            className="input"
            aria-label="Comment, optional"
            placeholder={choice === 1 ? "What was good? (optional)" : "What was wrong? (optional)"}
            value={comment}
            maxLength={2000}
            onChange={(e) => setComment(e.target.value)}
          />
          <button type="submit" className="btn btn--sm btn--primary" disabled={sending}>
            {sending ? "Sending" : "Send rating"}
          </button>
          <button type="button" className="btn btn--sm btn--quiet" onClick={close}>
            Cancel
          </button>
        </form>
      ) : null}
    </>
  );
}
