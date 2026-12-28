import type { AccessMode } from "../api/types";
import { EXAMPLES } from "../examples";
import type { HealthState } from "../hooks/useHealth";
import { ServiceState } from "./ServiceState";

const PUBLIC_ACCESS_TEXT = "Public demo: no key needed, a few questions per minute";

interface Props {
  health: HealthState;
  access: AccessMode | null;
  needsKey: boolean;
  onAsk: (question: string) => void;
  onAddKey: () => void;
}

function accessText(access: AccessMode | null, needsKey: boolean): string {
  if (access === "public") return PUBLIC_ACCESS_TEXT;
  if (needsKey) return "This server needs an API key";
  return access === "key" ? "With your API key" : "Known once the service responds";
}

/** A new chat: whether the model is ready, how it can be used, and what to ask. */
export function EmptyState({ health, access, needsKey, onAsk, onAddKey }: Props) {
  return (
    <section className="empty" aria-labelledby="empty-title">
      <h2 className="empty__title" id="empty-title">
        Ask about FastAPI
      </h2>
      <dl className="empty__facts">
        <dt>Model</dt>
        <dd>
          <ServiceState state={health} />
        </dd>
        <dt>Access</dt>
        <dd>
          {accessText(access, needsKey)}
          {needsKey ? (
            <button type="button" className="btn btn--sm" onClick={onAddKey}>
              Enter API key
            </button>
          ) : null}
        </dd>
      </dl>
      <h3 className="empty__subtitle" id="examples-title">
        Examples
      </h3>
      <ul className="examples" aria-labelledby="examples-title">
        {EXAMPLES.map(({ question, topic }, i) => (
          <li key={question}>
            <button
              type="button"
              className="example"
              onClick={() => onAsk(question)}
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
    </section>
  );
}
