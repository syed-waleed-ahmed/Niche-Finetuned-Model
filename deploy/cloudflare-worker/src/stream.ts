/**
 * Streamed (SSE) answers: handing them to the client chunk by chunk while a copy is
 * kept for the shared cache.
 *
 * Only an answer that is known to be complete may be cached. The origin says so with
 * the comment line `: complete`, sent just before the last event of an answer that
 * finished normally. Model text cannot forge it: every delta is JSON on a single
 * `data:` line, and only a whole line counts. An origin that does not send the marker
 * gets nothing cached.
 */

const COMPLETE_MARKER = ": complete";

/** The event each endpoint ends with: `event: done` on `/generate`, `[DONE]` on `/v1`. */
function isLastEvent(pathname: string, name: string, data: string): boolean {
  return pathname === "/generate" ? name === "done" && data !== "" : data === "[DONE]";
}

/** `event: error` on `/generate`, a top-level `error` member on `/v1`. */
function isErrorEvent(name: string, data: string): boolean {
  if (name === "error") return true;
  // Quotes inside a JSON string are escaped, so this rarely needs the parser.
  if (!data.includes('"error"')) return false;
  try {
    return "error" in JSON.parse(data);
  } catch {
    return true;
  }
}

/** True when `text` is a whole SSE answer of this endpoint, without an error event. */
export function isCompleteAnswer(text: string, pathname: string): boolean {
  let name = "";
  let data = "";
  let marked = false;
  /** The last thing read was the endpoint's last event. */
  let ended = false;

  const lines = text.split("\n");
  if (lines.pop() !== "") return false; // breaks off inside a line
  for (const line of lines) {
    if (line === COMPLETE_MARKER) marked = true;
    if (line.startsWith(":")) continue;
    if (line !== "") {
      ended = false;
      if (line.startsWith("event:")) name = line.slice(6).trim();
      // The origin writes the data of an event on one line.
      if (line.startsWith("data:")) data = line.slice(5).trim();
      continue;
    }
    // A blank line ends an event; after a comment there is none to end.
    if (!name && !data) continue;
    if (isErrorEvent(name, data)) return false;
    ended = isLastEvent(pathname, name, data);
    name = data = "";
  }
  return marked && ended;
}

/**
 * How long the copy may still wait for its end once the client has left. Clients often
 * close the connection at the last event, just before the origin does.
 */
const CLIENT_LEFT_WAIT_MS = 250;

/** The text of `copy`, or null when it is over the cap. */
async function readCopy(
  copy: ReadableStream<Uint8Array>,
  maxBytes: number,
  waitMs: number | null = null,
): Promise<string | null> {
  const reader = copy.getReader();
  const cancel = (): Promise<void> => reader.cancel().catch(() => undefined);
  const timer = waitMs === null ? null : setTimeout(cancel, waitMs);
  const decoder = new TextDecoder();
  let text = "";
  let bytes = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return text + decoder.decode();
      bytes += value.byteLength;
      if (bytes > maxBytes) {
        await cancel();
        return null;
      }
      text += decoder.decode(value, { stream: true });
    }
  } finally {
    clearTimeout(timer);
  }
}

/** Passes `source` on unbuffered. `ended` settles at its end, also when the client left. */
export function followStream(source: ReadableStream<Uint8Array>): {
  body: ReadableStream<Uint8Array>;
  ended: Promise<unknown>;
} {
  const { readable, writable } = new IdentityTransformStream();
  return { body: readable, ended: source.pipeTo(writable).catch(() => undefined) };
}

/**
 * Passes `source` on to the client unbuffered (`body`) and keeps a copy. `answer` settles
 * after the end of the stream: with the text if the answer is complete and within the
 * cap, otherwise with null. It never rejects.
 *
 * The runtime moves the bytes, and this code runs only at the end: code that ran for
 * every chunk took 76 to 176 ms of CPU time per answer in production, where the free plan
 * allows 10. That is also why the copy is not read while the answer is being generated;
 * reading it with `text()` would even hold the client's chunks back until the end.
 *
 * Without the pipe nobody would notice a client that goes away, because `tee()` cancels
 * `source` only when both branches are cancelled. The pipe then fails, the copy is
 * cancelled too, and the origin stops generating.
 */
export function recordStream(
  source: ReadableStream<Uint8Array>,
  pathname: string,
  maxBytes: number,
): { body: ReadableStream<Uint8Array>; answer: Promise<string | null> } {
  const [live, copy] = source.tee();
  const { readable, writable } = new IdentityTransformStream();
  const answer = live
    // Cancelling one branch settles only when the other is cancelled too, so the pipe
    // must not wait for that.
    .pipeTo(writable, { preventCancel: true })
    .then(
      () => readCopy(copy, maxBytes),
      (reason: unknown) => {
        live.cancel(reason).catch(() => undefined);
        return readCopy(copy, maxBytes, CLIENT_LEFT_WAIT_MS);
      },
    )
    .then((text) => (text !== null && isCompleteAnswer(text, pathname) ? text : null))
    .catch(() => null); // the origin broke off
  return { body: readable, answer };
}
