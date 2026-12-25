import {
  curlSnippet,
  javascriptSnippet,
  pythonOpenAISnippet,
  pythonRequestsSnippet,
  type SnippetInput,
} from "../api/snippets";
import type { AccessMode } from "../api/types";
import type { Settings } from "../state/settings";
import { CopyButton } from "./CopyButton";

interface Props {
  settings: Settings;
  draft: string;
  baseUrl: string;
  access: AccessMode | null;
}

export function SnippetsPanel({ settings, draft, baseUrl, access }: Props) {
  const input: SnippetInput = {
    baseUrl,
    question: draft,
    mode: settings.mode,
    stream: settings.stream,
    temperature: settings.temperature,
    topP: settings.topP,
    maxNewTokens: settings.maxNewTokens,
    useRetrieval: settings.useRetrieval,
  };
  const snippets = [
    { title: "curl", text: curlSnippet(input) },
    { title: "Python (requests)", text: pythonRequestsSnippet(input) },
    { title: "Python (OpenAI SDK)", text: pythonOpenAISnippet(input) },
    { title: "JavaScript (fetch)", text: javascriptSnippet(input) },
  ];
  return (
    <>
      <p className="muted">
        The same request as the composer, for your terminal or code. Set{" "}
        <span className="mono">API_KEY</span> in your environment; the key in this browser is never
        included.
        {access === "public" ? " This server also answers without the header." : ""}
      </p>
      {snippets.map((s) => (
        <section key={s.title} className="snippet">
          <div className="snippet__bar">
            <h3 className="snippet__title">{s.title}</h3>
            <CopyButton text={s.text} className="snippet__copy" />
          </div>
          <pre>
            <code>{s.text}</code>
          </pre>
        </section>
      ))}
    </>
  );
}
