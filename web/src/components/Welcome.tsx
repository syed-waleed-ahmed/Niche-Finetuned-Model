import type { HealthState } from "../hooks/useHealth";
import { DOCS_URL, GITHUB_URL } from "../links";
import type { AccessMode } from "../api/types";
import { KeyRequiredCard, PublicNotice } from "./AccessNotice";
import { ExternalLink } from "./ExternalLink";

/** Example questions, each with the title of the FastAPI documentation page that covers it. */
export const EXAMPLES = [
  { question: "How do I return a 201 status code from a POST endpoint?", topic: "Response Status Code" },
  { question: "What does Depends do and when should I use it?", topic: "Dependencies" },
  { question: "How do I validate a request body with a Pydantic model?", topic: "Request Body" },
  { question: "How do I add a background task to a route?", topic: "Background Tasks" },
  { question: "How do I serve static files?", topic: "Static Files" },
  { question: "How do I write a test for an async endpoint with TestClient?", topic: "Async Tests" },
] as const;

interface Props {
  health: HealthState;
  access: AccessMode | null;
  needsKey: boolean;
  apiDocsUrl: string;
  onPick: (question: string) => void;
  onAddKey: () => void;
}

/** First-run screen: what this is, whether it is ready, how to get access, what to ask. */
export function Welcome({ health, access, needsKey, apiDocsUrl, onPick, onAddKey }: Props) {
  return (
    <section className="welcome" aria-labelledby="welcome-title">
      <h2 className="welcome__title" id="welcome-title">
        Ask anything about FastAPI
      </h2>
      <p className="welcome__lead">
        A small language model specialised in FastAPI. It streams its answers and, with
        documentation retrieval on, cites the passages they are grounded on.
      </p>
      <div className="welcome__state">
        <ServiceStatus state={health} />
        {access === "public" ? <PublicNotice /> : null}
      </div>
      {needsKey ? <KeyRequiredCard onAddKey={onAddKey} /> : null}

      <div className="welcome__examples">
        <h3 className="welcome__subtitle" id="examples-title">
          Try an example
        </h3>
        <ul className="examples" aria-labelledby="examples-title">
          {EXAMPLES.map(({ question, topic }, i) => (
            <li key={question}>
              <button
                type="button"
                className="example"
                onClick={() => onPick(question)}
                aria-describedby={`example-topic-${i}`}
              >
                <span className="example__question">{question}</span>
                {/* Out of the button's name (the question), read as its description. */}
                <span className="example__topic" id={`example-topic-${i}`} aria-hidden="true">
                  {topic}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </div>

      <div className="welcome__foot">
        <nav className="welcome__links" aria-label="Learn more">
          <ExternalLink href={DOCS_URL}>Docs</ExternalLink>
          <ExternalLink href={GITHUB_URL}>GitHub</ExternalLink>
          <ExternalLink href={apiDocsUrl}>API docs</ExternalLink>
        </nav>
        <p className="welcome__caveat">
          Small models make mistakes. Check answers against the FastAPI documentation.
        </p>
      </div>
    </section>
  );
}

type Tone = "neutral" | "ok" | "warn" | "danger";

export function describeHealth(state: HealthState): { tone: Tone; parts: string[] } {
  const h = state.health;
  if (!h) {
    return state.error
      ? { tone: "danger", parts: ["Service unreachable", "answers cannot be sent until it responds"] }
      : { tone: "neutral", parts: ["Checking the service"] };
  }
  const parts: string[] = [];
  if (h.model_version) parts.push(`Model ${h.model_version}`);
  parts.push(h.uses_adapter ? "Fine-tuned" : "Base model");
  if (!h.model_loaded) return { tone: "warn", parts: [...parts, "Loading"] };
  if (state.error) return { tone: "warn", parts: [...parts, "Ready", "last check failed"] };
  return { tone: "ok", parts: [...parts, "Ready"] };
}

/** One-line service summary from `/health`. */
export function ServiceStatus({ state }: { state: HealthState }) {
  const { tone, parts } = describeHealth(state);
  return (
    <p className={`service service--${tone}`}>
      <span className="service__dot" aria-hidden="true" />
      <span className="visually-hidden">Service status: </span>
      {parts.map((part, i) => (
        <span key={part} className="service__part">
          {i > 0 ? <span className="visually-hidden">, </span> : null}
          {part}
        </span>
      ))}
    </p>
  );
}
