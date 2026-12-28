/**
 * Streamed (SSE) answers: handing them to the client chunk by chunk while a copy is
 * recorded for the shared cache.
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

/** Follows one SSE stream and gives back its text once the answer is complete. */
export class StreamRecorder {
  private readonly decoder = new TextDecoder();
  private readonly text: string[] = [];
  private recording = true;
  private bytes = 0;
  /** The start of a line whose end has not arrived yet. */
  private partialLine = "";
  /** The fields of the event being read. */
  private name = "";
  private data = "";
  private marked = false;
  /** The last thing read was the endpoint's last event. */
  private ended = false;

  constructor(
    private readonly pathname: string,
    private readonly maxBytes: number,
  ) {}

  /**
   * Records a chunk. Returns the whole text when this chunk completes the answer, and
   * null otherwise. Recording stops there, on an error event and over the size cap.
   */
  push(chunk: Uint8Array): string | null {
    if (!this.recording) return null;
    this.bytes += chunk.byteLength;
    if (this.bytes > this.maxBytes) return this.stop();

    const text = this.decoder.decode(chunk, { stream: true });
    this.text.push(text);
    const lines = (this.partialLine + text).split("\n");
    this.partialLine = lines.pop() ?? "";
    for (const line of lines) {
      if (!this.readLine(line)) return this.stop();
    }
    if (!this.marked || !this.ended || this.partialLine) return null;
    const answer = this.text.join("");
    this.stop();
    return answer;
  }

  private stop(): null {
    this.recording = false;
    this.text.length = 0;
    return null;
  }

  /** Returns false when the line ends an error event. */
  private readLine(line: string): boolean {
    if (line === COMPLETE_MARKER) this.marked = true;
    if (line.startsWith(":")) return true;
    if (line !== "") {
      this.ended = false;
      if (line.startsWith("event:")) this.name = line.slice(6).trim();
      // The origin writes the data of an event on one line.
      if (line.startsWith("data:")) this.data = line.slice(5).trim();
      return true;
    }
    // A blank line ends an event; after a comment there is none to end.
    const { name, data } = this;
    this.name = this.data = "";
    if (!name && !data) return true;
    this.ended = isLastEvent(this.pathname, name, data);
    return !isErrorEvent(name, data);
  }
}

/**
 * Passes `source` on unbuffered and shows `onChunk` every chunk on the way. One chunk is
 * read each time the client asks for one, and a client that goes away cancels `source`,
 * so the origin stops generating (`tee()` would do neither: it reads ahead for the
 * slower branch and cancels only when both are cancelled).
 */
export function tapStream(
  source: ReadableStream<Uint8Array>,
  onChunk: (chunk: Uint8Array) => void,
): ReadableStream<Uint8Array> {
  const reader = source.getReader();
  return new ReadableStream<Uint8Array>(
    {
      async pull(controller) {
        const { done, value } = await reader.read();
        if (done) {
          controller.close();
          return;
        }
        onChunk(value);
        controller.enqueue(value);
      },
      cancel: (reason) => reader.cancel(reason),
    },
    { highWaterMark: 0 },
  );
}
