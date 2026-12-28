import { useEffect, useRef, useState, type KeyboardEvent } from "react";

import { useRefocus } from "../hooks/useRefocus";
import { LIMITS } from "../state/settings";
import { PencilIcon } from "./Icons";

/** Longer questions are set as text and folded, so that they do not bury the answer. */
const LONG_CHARS = 180;
const FOLD_CHARS = 600;
const FOLD_LINES = 10;

interface Props {
  text: string;
  editing: boolean;
  /** Null when this question cannot be changed (only the last one can, between answers). */
  onEdit: (() => void) | null;
  onCancel: () => void;
  onSend: (question: string) => void;
}

export function Question({ text, editing, onEdit, onCancel, onSend }: Props) {
  const [open, setOpen] = useState(false);
  const editButton = useRef<HTMLButtonElement>(null);
  useRefocus(editing, editButton);

  if (editing) return <QuestionEditor text={text} onCancel={onCancel} onSend={onSend} />;

  const long = text.length > LONG_CHARS || text.includes("\n");
  const foldable = text.length > FOLD_CHARS || text.split("\n").length > FOLD_LINES;
  return (
    <div className="question">
      <h2
        className={`question__text ${long ? "question__text--long" : ""} ${foldable && !open ? "question__text--folded" : ""}`}
      >
        {text}
      </h2>
      {onEdit ? (
        <button
          ref={editButton}
          type="button"
          className="btn btn--icon btn--quiet question__edit"
          onClick={onEdit}
          aria-label="Edit question"
          title="Edit question"
        >
          <PencilIcon />
        </button>
      ) : null}
      {foldable ? (
        <button
          type="button"
          className="link question__more"
          aria-expanded={open}
          onClick={() => setOpen((v) => !v)}
        >
          {open ? "Show less" : "Show the whole question"}
        </button>
      ) : null}
    </div>
  );
}

function QuestionEditor({
  text,
  onCancel,
  onSend,
}: {
  text: string;
  onCancel: () => void;
  onSend: (question: string) => void;
}) {
  const [value, setValue] = useState(text);
  const field = useRef<HTMLTextAreaElement>(null);
  const over = value.length > LIMITS.questionChars;
  const canSend = value.trim() !== "" && !over;

  useEffect(() => {
    const el = field.current;
    if (!el) return;
    el.focus();
    el.setSelectionRange(el.value.length, el.value.length);
  }, []);

  useEffect(() => {
    const el = field.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight + 2}px`;
  }, [value]);

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      onCancel();
    } else if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      if (canSend) onSend(value);
    }
  };

  return (
    <form
      className="question-editor"
      onSubmit={(e) => {
        e.preventDefault();
        if (canSend) onSend(value);
      }}
    >
      <textarea
        ref={field}
        className="input question-editor__field"
        aria-label="Edit question"
        rows={1}
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={onKeyDown}
      />
      <div className="question-editor__row">
        <button type="submit" className="btn btn--sm btn--primary" disabled={!canSend}>
          Ask again
        </button>
        <button type="button" className="btn btn--sm btn--quiet" onClick={onCancel}>
          Cancel
        </button>
        <span className={over ? "over" : "faint"}>
          {over
            ? `${value.length} of at most ${LIMITS.questionChars} characters`
            : "The earlier version is kept."}
        </span>
      </div>
    </form>
  );
}
