import { useState } from "react";

import {
  curlSnippet,
  javascriptSnippet,
  pythonOpenAISnippet,
  pythonRequestsSnippet,
  type SnippetInput,
} from "../api/snippets";
import type { AccessMode } from "../api/types";
import { isRunning, type Answer } from "../state/chat";
import { runRows } from "../state/run";
import { CopyButton } from "./CopyButton";
import { CloseIcon } from "./Icons";
import { LazyCode } from "./LazyMarkdown";
import { SourceList } from "./Sources";
import { TabPanel, Tabs } from "./Tabs";

interface Props {
  /** Null in a new chat: the panel then has only the code for the draft. */
  answer: Answer | null;
  /** Say which question this is about; pointless in a chat that has only one. */
  named: boolean;
  snippet: SnippetInput;
  access: AccessMode | null;
  onClose: () => void;
}

const CLIENTS = [
  { id: "curl", label: "curl", language: "bash", build: curlSnippet },
  { id: "python", label: "Python", language: "python", build: pythonRequestsSnippet },
  { id: "openai", label: "OpenAI SDK", language: "python", build: pythonOpenAISnippet },
  { id: "javascript", label: "JavaScript", language: "javascript", build: javascriptSnippet },
] as const;

type Client = (typeof CLIENTS)[number]["id"];

/** Where an answer came from and how it was made, opened on demand. */
export function Inspector({ answer, named, snippet, access, onClose }: Props) {
  return (
    <div className="inspector">
      <div className="inspector__head">
        <h2 className="inspector__title">Answer details</h2>
        <button type="button" className="btn btn--icon btn--quiet" onClick={onClose} aria-label="Close details">
          <CloseIcon size={18} />
        </button>
      </div>
      <div className="inspector__body">
        {answer ? (
          <>
            {named ? <p className="inspector__question">{answer.question}</p> : null}
            <section className="block">
              <h3 className="block__title">Sources</h3>
              {answer.sources.length ? (
                <SourceList sources={answer.sources} />
              ) : (
                <p className="muted">{noSourcesText(answer)}</p>
              )}
            </section>
            <section className="block">
              <h3 className="block__title">Run</h3>
              <RunDetails answer={answer} />
            </section>
          </>
        ) : (
          <p className="muted">
            Once a question is answered, its sources and the numbers of its run are shown here.
          </p>
        )}
        <RequestCode snippet={snippet} access={access} />
      </div>
    </div>
  );
}

function noSourcesText(answer: Answer): string {
  if (isRunning(answer)) return "Listed when the answer is complete.";
  if (answer.settings?.mode === "chat") return "The /v1 API does not report its sources.";
  if (answer.status !== "done") return "They are sent with the end of an answer, which this one did not reach.";
  return "This answer was given without passages from the documentation.";
}

function RunDetails({ answer }: { answer: Answer }) {
  return (
    <dl className="kv">
      {runRows(answer).map((row) => (
        <div key={row.label} className="kv__row">
          <dt>{row.label}</dt>
          <dd>
            <span className={row.mono ? "mono" : undefined}>{row.value}</span>
            {row.copy ? (
              <CopyButton text={row.value} ariaLabel={`Copy ${row.label.toLowerCase()}`} iconOnly />
            ) : null}
            {row.note ? <span className="kv__note">{row.note}</span> : null}
          </dd>
        </div>
      ))}
    </dl>
  );
}

function RequestCode({ snippet, access }: { snippet: SnippetInput; access: AccessMode | null }) {
  const [client, setClient] = useState<Client>("curl");
  const chosen = CLIENTS.find((c) => c.id === client) ?? CLIENTS[0];
  return (
    <section className="block">
      <h3 className="block__title">Same request as code</h3>
      <Tabs label="Client" name="client" tabs={CLIENTS} selected={client} onSelect={setClient} />
      <TabPanel name="client" id={client} className="request-code">
        <LazyCode code={chosen.build(snippet)} language={chosen.language} />
      </TabPanel>
      <p className="muted">
        {client === "openai" && snippet.mode === "generate" ? "The SDK uses the /v1 API. " : ""}
        Set <span className="mono">API_KEY</span> in your environment; the key in this browser is never included.
        {access === "public" ? " This server also answers without one." : ""}
      </p>
    </section>
  );
}
