import { memo, useRef, useState } from "react";

import { useRefocus } from "../hooks/useRefocus";
import { MAX_TITLE } from "../state/chat";
import type { Excerpt } from "../state/chatList";
import { DownloadIcon, PencilIcon, TrashIcon } from "./Icons";
import { Menu } from "./Menu";

export interface ChatRowActions {
  onOpen: (id: string) => void;
  onRename: (id: string, title: string) => void;
  onDownload: (id: string) => void;
  onDelete: (id: string) => void;
}

interface Props {
  id: string;
  title: string;
  current: boolean;
  running: boolean;
  /** The text that a search found, when it is not in the title. */
  excerpt: Excerpt | null;
  /** Must keep its identity: rows are not drawn again for every token of an answer. */
  actions: ChatRowActions;
}

export const ChatRow = memo(function ChatRow({ id, title, current, running, excerpt, actions }: Props) {
  const [renaming, setRenaming] = useState(false);
  const openButton = useRef<HTMLButtonElement>(null);
  useRefocus(renaming, openButton);
  return (
    <li className={`chat-row ${current ? "chat-row--current" : ""}`}>
      {renaming ? (
        <RenameField
          title={title}
          onDone={(value) => {
            setRenaming(false);
            if (value) actions.onRename(id, value);
          }}
        />
      ) : (
        <>
          <button
            ref={openButton}
            type="button"
            className="chat-row__open"
            aria-current={current ? "page" : undefined}
            onClick={() => actions.onOpen(id)}
            title={title}
          >
            <span className="chat-row__title">{title}</span>
            {running ? (
              <span className="chat-row__running">
                <span className="caret" aria-hidden="true" />
                <span className="visually-hidden">, answering</span>
              </span>
            ) : null}
            {excerpt ? (
              <span className="chat-row__excerpt">
                {excerpt.before}
                <mark>{excerpt.match}</mark>
                {excerpt.after}
              </span>
            ) : null}
          </button>
          <Menu
            label={`Actions for ${title}`}
            className="chat-row__menu"
            items={[
              { label: "Rename", icon: <PencilIcon />, onSelect: () => setRenaming(true) },
              {
                label: "Download as Markdown",
                icon: <DownloadIcon />,
                onSelect: () => actions.onDownload(id),
              },
              {
                label: "Delete",
                icon: <TrashIcon />,
                onSelect: () => {
                  focusNeighbour(openButton.current);
                  actions.onDelete(id);
                },
                danger: true,
              },
            ]}
          />
        </>
      )}
    </li>
  );
});

/** Before a row goes away: hand the focus to the next one, or else to the one before it. */
function focusNeighbour(row: HTMLElement | null) {
  const rows = [...document.querySelectorAll<HTMLElement>(".chat-row__open")];
  const at = rows.findIndex((r) => r === row);
  (rows[at + 1] ?? rows[at - 1])?.focus();
}

/** Enter or leaving the field saves the name, Escape keeps the old one. */
export function RenameField({
  title,
  onDone,
}: {
  title: string;
  onDone: (title: string | null) => void;
}) {
  const [value, setValue] = useState(title);
  return (
    <input
      className="input rename"
      aria-label="Chat name"
      value={value}
      maxLength={MAX_TITLE}
      autoFocus
      onFocus={(e) => e.target.select()}
      onChange={(e) => setValue(e.target.value)}
      onBlur={() => onDone(value.trim() || null)}
      onKeyDown={(e) => {
        if (e.key === "Enter" && !e.nativeEvent.isComposing) {
          onDone(value.trim() || null);
        } else if (e.key === "Escape") {
          e.preventDefault();
          e.stopPropagation();
          onDone(null);
        }
      }}
    />
  );
}
