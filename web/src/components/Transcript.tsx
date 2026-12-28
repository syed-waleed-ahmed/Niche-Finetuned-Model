import type { ReactNode } from "react";

import { useFollow } from "../hooks/useFollow";
import type { Chat } from "../state/chat";
import { ArrowDownIcon } from "./Icons";

interface Props {
  /** Null for a new chat, which shows `empty` from its top. */
  chat: Chat | null;
  empty: ReactNode;
  children: ReactNode;
}

/** The scrolling part of a chat. Mount it once per chat (use the chat id as its key). */
export function Transcript({ chat, empty, children }: Props) {
  const last = chat?.exchanges.at(-1);
  // Changes with every question sent and every version asked for, not with the text.
  const { scroller, atEnd, onScroll, jumpToEnd } = useFollow(
    `${chat?.exchanges.length ?? 0}/${last?.versions.length ?? 0}/${last?.versions.at(-1)?.id ?? ""}`,
  );

  if (!chat) {
    return (
      <div className="transcript">
        <div className="transcript__scroller">{empty}</div>
      </div>
    );
  }
  // No aria-live here: announcing every streamed token is noise. App owns a polite live
  // region that reports when an answer starts and finishes instead.
  return (
    <div className="transcript">
      <div className="transcript__scroller" ref={scroller} onScroll={onScroll} tabIndex={-1}>
        <div className="transcript__inner">{children}</div>
      </div>
      {atEnd ? null : (
        <button type="button" className="btn btn--sm transcript__jump" onClick={jumpToEnd}>
          <ArrowDownIcon size={14} />
          Jump to latest
        </button>
      )}
    </div>
  );
}
