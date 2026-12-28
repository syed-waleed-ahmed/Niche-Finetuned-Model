import { Suspense, lazy } from "react";

// The Markdown renderer (react-markdown + highlight.js) is the largest part of the
// bundle and is only needed once an answer arrives, so it loads on demand. Until then
// the raw text is shown, which keeps streaming visible from the first token.
const Markdown = lazy(() => import("./Markdown").then((m) => ({ default: m.Markdown })));

export function LazyMarkdown({ text }: { text: string }) {
  return (
    <Suspense fallback={<div className="md md--plain">{text}</div>}>
      <Markdown text={text} />
    </Suspense>
  );
}

/** Highlighted code with the same bar as the code in an answer. */
export function LazyCode({ code, language }: { code: string; language: string }) {
  // A fence longer than any run of tildes in the code cannot be closed by it.
  const longest = Math.max(2, ...[...code.matchAll(/~+/g)].map((m) => m[0].length));
  const fence = "~".repeat(longest + 1);
  return (
    <Suspense fallback={<pre className="md md--plain">{code}</pre>}>
      <Markdown text={`${fence}${language}\n${code}\n${fence}`} />
    </Suspense>
  );
}
