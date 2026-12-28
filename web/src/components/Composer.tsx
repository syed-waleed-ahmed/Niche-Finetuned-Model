import { useEffect, type KeyboardEvent, type RefObject } from "react";

import { endpointPath } from "../api/requests";
import { FASTAPI_DOCS_URL } from "../links";
import { LIMITS, type Settings } from "../state/settings";
import { ExternalLink } from "./ExternalLink";
import { SlidersIcon, StopIcon } from "./Icons";

interface Props {
  field: RefObject<HTMLTextAreaElement | null>;
  draft: string;
  onDraft: (value: string) => void;
  onSend: (question: string) => void;
  onStop: () => void;
  busy: boolean;
  settings: Settings;
  onSettings: () => void;
}

const MAX_HEIGHT = 240;
/** The count is noise until the limit comes near. */
const COUNT_FROM = LIMITS.questionChars * 0.8;

export function Composer({
  field,
  draft,
  onDraft,
  onSend,
  onStop,
  busy,
  settings,
  onSettings,
}: Props) {
  const over = draft.length > LIMITS.questionChars;
  const canSend = !busy && draft.trim() !== "" && !over;

  useEffect(() => {
    const el = field.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(MAX_HEIGHT, el.scrollHeight)}px`;
  }, [draft, field]);

  const submit = () => {
    if (canSend) onSend(draft);
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  };

  return (
    <form
      className="composer"
      onSubmit={(e) => {
        e.preventDefault();
        submit();
      }}
    >
      <div className="composer__box">
        <label htmlFor="question" className="visually-hidden">
          Your FastAPI question
        </label>
        <textarea
          id="question"
          ref={field}
          rows={1}
          placeholder="Ask a FastAPI question"
          value={draft}
          onChange={(e) => onDraft(e.target.value)}
          onKeyDown={onKeyDown}
          aria-describedby="composer-keys"
          autoFocus
        />
        <span id="composer-keys" className="visually-hidden">
          Enter sends, Shift and Enter start a new line.
        </span>
        <div className="composer__row">
          <button
            type="button"
            className="btn btn--sm btn--quiet composer__settings"
            onClick={onSettings}
            title="Change how questions are answered"
          >
            <SlidersIcon size={14} />
            <span className="composer__summary">
              <span className="visually-hidden">Answer settings: </span>
              <span className="composer__endpoint">{endpointPath(settings.mode)}, </span>
              temperature {settings.temperature}, {settings.maxNewTokens} tokens
            </span>
          </button>
          {draft.length >= COUNT_FROM ? (
            <span className={`composer__count ${over ? "over" : ""}`}>
              {draft.length} / {LIMITS.questionChars}
            </span>
          ) : null}
          {busy ? (
            <button type="button" className="btn composer__send" onClick={onStop} title="Stop (Esc)">
              <StopIcon size={14} />
              Stop
            </button>
          ) : (
            <button
              type="submit"
              className="btn btn--primary composer__send"
              disabled={!canSend}
              title="Send (Enter). Shift+Enter starts a new line."
            >
              Send
            </button>
          )}
        </div>
      </div>
      <p className="composer__note">
        A small model writes these answers and makes mistakes. Check them against the{" "}
        <ExternalLink href={FASTAPI_DOCS_URL}>FastAPI documentation</ExternalLink>.
      </p>
    </form>
  );
}
