import { useEffect, useRef, useState } from "react";

import { describeCheck } from "../state/apiCheck";
import { isRunning, type Answer } from "../state/chat";

/** What the polite live region says about an answer: its transitions, not its tokens. */
function announcementFor(answer: Answer): string {
  switch (answer.status) {
    case "pending":
      return "Waiting for the model.";
    case "streaming":
      return "Writing the answer.";
    case "done": {
      const n = answer.sources.length;
      const complete = n ? `Answer complete, with ${n} source${n === 1 ? "" : "s"}.` : "Answer complete.";
      const check = describeCheck(answer);
      return check ? `${complete} ${check.title}.` : complete;
    }
    case "stopped":
      return "Answer stopped.";
    case "error":
      return ""; // Already a role="alert" inside the answer.
  }
}

/**
 * The text for the live region. An answer that had ended before it came on screen (an
 * earlier chat, another version) is not news, so it is not announced.
 */
export function useAnnouncement(answer: Answer | null): string {
  const [text, setText] = useState("");
  const before = useRef<{ id?: string | undefined; status?: string | undefined }>({});
  const latest = useRef(answer);
  latest.current = answer;
  const id = answer?.id;
  const status = answer?.status;

  useEffect(() => {
    const same = before.current.id === id;
    if (same && before.current.status === status) return;
    before.current = { id, status };
    const current = latest.current;
    setText(current && (same || isRunning(current)) ? announcementFor(current) : "");
  }, [id, status]);
  return text;
}
