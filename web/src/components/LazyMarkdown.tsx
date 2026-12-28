import { Suspense, lazy, useState, type ComponentType, type ReactNode } from "react";

// The Markdown renderer (react-markdown + highlight.js) is the largest part of the
// bundle and is only needed once an answer arrives, so it is a file of its own. The page
// fetches it after its first render (main.tsx), because an answer from the edge cache
// arrives sooner than the file would. Until it is there the raw text is shown.
type Renderer = ComponentType<{ text: string }>;
let loaded: Renderer | null = null;

export async function loadMarkdown(): Promise<{ default: Renderer }> {
  const { Markdown } = await import("./Markdown");
  loaded = Markdown;
  return { default: Markdown };
}

const OnDemand = lazy(loadMarkdown);

/**
 * Uses the renderer directly once it is there. React shows the fallback of a lazy
 * component for some 300 ms even when its file has already arrived.
 */
function Markdown({ text, fallback }: { text: string; fallback: ReactNode }) {
  const [Renderer] = useState<Renderer>(() => loaded ?? OnDemand);
  return (
    <Suspense fallback={fallback}>
      <Renderer text={text} />
    </Suspense>
  );
}

export function LazyMarkdown({ text }: { text: string }) {
  return <Markdown text={text} fallback={<div className="md md--plain">{text}</div>} />;
}

/** Highlighted code with the same bar as the code in an answer. */
export function LazyCode({ code, language }: { code: string; language: string }) {
  // A fence longer than any run of tildes in the code cannot be closed by it.
  const longest = Math.max(2, ...[...code.matchAll(/~+/g)].map((m) => m[0].length));
  const fence = "~".repeat(longest + 1);
  return (
    <Markdown
      text={`${fence}${language}\n${code}\n${fence}`}
      fallback={<pre className="md md--plain">{code}</pre>}
    />
  );
}
