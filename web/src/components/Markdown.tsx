import bash from "highlight.js/lib/languages/bash";
import dockerfile from "highlight.js/lib/languages/dockerfile";
import http from "highlight.js/lib/languages/http";
import ini from "highlight.js/lib/languages/ini";
import javascript from "highlight.js/lib/languages/javascript";
import json from "highlight.js/lib/languages/json";
import plaintext from "highlight.js/lib/languages/plaintext";
import python from "highlight.js/lib/languages/python";
import shell from "highlight.js/lib/languages/shell";
import sql from "highlight.js/lib/languages/sql";
import typescript from "highlight.js/lib/languages/typescript";
import yaml from "highlight.js/lib/languages/yaml";
import { isValidElement, memo, useEffect, useRef, useState, type ReactNode } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import remarkGfm from "remark-gfm";

import { CopyButton } from "./CopyButton";
import { WrapIcon } from "./Icons";

// Only the languages a FastAPI assistant produces; the full highlight.js bundle is
// large and the model never emits most of it.
const languages = {
  python,
  py: python,
  bash,
  sh: bash,
  shell,
  console: shell,
  json,
  yaml,
  yml: yaml,
  javascript,
  js: javascript,
  typescript,
  ts: typescript,
  http,
  ini,
  toml: ini,
  dockerfile,
  sql,
  plaintext,
  text: plaintext,
};

const remarkPlugins = [remarkGfm];
const rehypePlugins = [[rehypeHighlight, { languages, detect: false, ignoreMissing: true }] as const];

/** Collect the text of a React subtree (used to copy a highlighted code block). */
function textOf(node: ReactNode): string {
  if (node === null || node === undefined || typeof node === "boolean") return "";
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(textOf).join("");
  if (isValidElement<{ children?: ReactNode }>(node)) return textOf(node.props.children);
  return "";
}

function languageOf(children: ReactNode): string | null {
  if (!isValidElement<{ className?: string }>(children)) return null;
  const match = /language-([\w-]+)/.exec(children.props.className ?? "");
  return match?.[1] ?? null;
}

const LANGUAGE_NAMES: Record<string, string> = {
  py: "Python",
  python: "Python",
  bash: "Shell",
  sh: "Shell",
  shell: "Shell",
  console: "Shell",
  json: "JSON",
  yaml: "YAML",
  yml: "YAML",
  js: "JavaScript",
  javascript: "JavaScript",
  ts: "TypeScript",
  typescript: "TypeScript",
  http: "HTTP",
  html: "HTML",
  ini: "INI",
  toml: "TOML",
  dockerfile: "Dockerfile",
  sql: "SQL",
  text: "Text",
  plaintext: "Text",
};

/** What a code block is called: the model writes the same language in several ways. */
function languageName(language: string | null): string {
  return language ? (LANGUAGE_NAMES[language.toLowerCase()] ?? language) : "Code";
}

interface PathOperation {
  method: string;
  path: string;
}

// A FastAPI path operation decorator on its own line: `@app.post("/items/", ...)`,
// `@router.get(path="/{id}")`. The first argument is the path.
const PATH_OPERATION =
  /^[ \t]*@[A-Za-z_][\w.]*\.(get|post|put|patch|delete|head|options|trace|websocket)\(\s*(?:path\s*=\s*)?(["'])([^"'\n]*)\2/gm;

/** The path operations a code block declares, in order and without repeats. */
export function pathOperations(code: string): PathOperation[] {
  const seen = new Set<string>();
  const operations: PathOperation[] = [];
  for (const match of code.matchAll(PATH_OPERATION)) {
    const verb = match[1] ?? "";
    const method = verb === "websocket" ? "WS" : verb.toUpperCase();
    const path = match[3] ?? "";
    const key = `${method} ${path}`;
    if (seen.has(key)) continue;
    seen.add(key);
    operations.push({ method, path });
  }
  return operations;
}

/** How many operations the code block bar lists before it summarises the rest. */
const SHOWN_OPERATIONS = 3;

function Operations({ operations }: { operations: PathOperation[] }) {
  if (!operations.length) return null;
  const rest = operations.length - SHOWN_OPERATIONS;
  return (
    <ul className="codeblock__routes" aria-label="Path operations in this code">
      {operations.slice(0, SHOWN_OPERATIONS).map(({ method, path }) => (
        <li key={`${method} ${path}`} className="route">
          <span className="route__method">{method}</span> <span className="route__path">{path}</span>
        </li>
      ))}
      {rest > 0 ? <li className="route route--more">{rest} more</li> : null}
    </ul>
  );
}

function CodeBlock({ children }: { children: ReactNode }) {
  const code = textOf(children).replace(/\n$/, "");
  const [wrap, setWrap] = useState(false);
  const [tooWide, setTooWide] = useState(false);
  const pre = useRef<HTMLPreElement>(null);

  // The wrap switch is offered only where it changes something.
  useEffect(() => {
    const el = pre.current;
    if (!el || wrap) return;
    const measure = () => setTooWide(el.scrollWidth > el.clientWidth);
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, [code, wrap]);

  return (
    <div className="codeblock">
      <div className="codeblock__bar">
        <span className="codeblock__lang">{languageName(languageOf(children))}</span>
        <Operations operations={pathOperations(code)} />
        <div className="codeblock__actions">
          {tooWide || wrap ? (
            <button
              type="button"
              className={`btn btn--sm btn--quiet ${wrap ? "btn--active" : ""}`}
              aria-pressed={wrap}
              onClick={() => setWrap((v) => !v)}
            >
              <WrapIcon size={14} />
              Wrap
            </button>
          ) : null}
          <CopyButton text={code} ariaLabel="Copy code" />
        </div>
      </div>
      {/* Focusable, so that the keyboard can scroll long lines. */}
      <pre ref={pre} className={wrap ? "wrap" : ""} tabIndex={tooWide && !wrap ? 0 : undefined}>
        {children}
      </pre>
    </div>
  );
}

/** Headings inside an answer rank below the question, which is an h2. */
const components: Components = {
  h1: ({ children }) => <h3>{children}</h3>,
  h2: ({ children }) => <h3>{children}</h3>,
  h3: ({ children }) => <h4>{children}</h4>,
  h4: ({ children }) => <h5>{children}</h5>,
  h5: ({ children }) => <h5>{children}</h5>,
  h6: ({ children }) => <h5>{children}</h5>,
  pre: ({ children }) => <CodeBlock>{children}</CodeBlock>,
  a({ children, href }) {
    return (
      <a href={href} target="_blank" rel="noreferrer noopener">
        {children}
        <span className="visually-hidden"> (opens in a new tab)</span>
      </a>
    );
  },
};

export const Markdown = memo(function Markdown({ text }: { text: string }) {
  return (
    <div className="md">
      <ReactMarkdown
        remarkPlugins={remarkPlugins}
        rehypePlugins={rehypePlugins as never}
        components={components}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
});
