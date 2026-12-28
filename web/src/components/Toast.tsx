import { useEffect, useRef, useState, type FocusEvent } from "react";

import { CloseIcon } from "./Icons";

export interface ToastMessage {
  id: number;
  text: string;
  action?: { label: string; run: () => void };
}

const VISIBLE_MS = 8000;

/** A short message with an optional action. It stays while the pointer or focus is on it. */
export function Toast({ message, onClose }: { message: ToastMessage; onClose: () => void }) {
  const [held, setHeld] = useState(false);
  const before = useRef<EventTarget | null>(null);

  useEffect(() => {
    if (held) return;
    const timer = setTimeout(onClose, VISIBLE_MS);
    return () => clearTimeout(timer);
  }, [held, onClose, message.id]);

  const onFocus = (e: FocusEvent<HTMLDivElement>) => {
    setHeld(true);
    if (!e.currentTarget.contains(e.relatedTarget)) before.current = e.relatedTarget;
  };

  // The buttons go away with the message, so the focus returns to where it came from.
  const close = () => {
    if (before.current instanceof HTMLElement) before.current.focus();
    onClose();
  };

  return (
    <div
      className="toast"
      role="status"
      onMouseEnter={() => setHeld(true)}
      onMouseLeave={() => setHeld(false)}
      onFocus={onFocus}
      onBlur={() => setHeld(false)}
    >
      <span className="toast__text">{message.text}</span>
      {message.action ? (
        <button
          type="button"
          className="btn btn--sm"
          onClick={() => {
            message.action?.run();
            close();
          }}
        >
          {message.action.label}
        </button>
      ) : null}
      <button type="button" className="btn btn--sm btn--icon btn--quiet" aria-label="Dismiss" onClick={close}>
        <CloseIcon size={14} />
      </button>
    </div>
  );
}
