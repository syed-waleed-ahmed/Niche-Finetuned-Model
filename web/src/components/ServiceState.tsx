import type { HealthState } from "../hooks/useHealth";

type Tone = "neutral" | "ok" | "warn" | "danger";

interface ServiceSummary {
  tone: Tone;
  /** One word or two, for the top bar when the version does not say enough. */
  state: string;
  version: string | null;
  /** The whole sentence. */
  text: string;
}

/** What `/health` says, in words. */
function describeHealth({ health, error }: HealthState): ServiceSummary {
  if (!health) {
    return error
      ? {
          tone: "danger",
          state: "Unreachable",
          version: null,
          text: "The service does not respond, so questions cannot be answered now",
        }
      : { tone: "neutral", state: "Checking", version: null, text: "Checking the service" };
  }
  const version = health.model_version || null;
  if (health.status === "backup") {
    return {
      tone: "warn",
      state: "Backup model",
      version,
      text: `The fine-tuned model cannot be reached, so ${version ?? "a backup model"} answers`,
    };
  }
  const weights = health.uses_adapter ? "fine-tuned" : "base model, not fine-tuned";
  const text = (state: string) => [version, weights, state].filter(Boolean).join(", ");
  if (!health.model_loaded) {
    return health.load_state === "failed"
      ? { tone: "danger", state: "Failed to load", version, text: text("failed to load") }
      : { tone: "warn", state: "Starting", version, text: text("starting") };
  }
  return error
    ? { tone: "warn", state: "Last check failed", version, text: text("ready, but the last check failed") }
    : { tone: "ok", state: "Ready", version, text: text("ready") };
}

/** The state of the model with a coloured dot; the colour never says it alone. */
export function ServiceState({ state, short = false }: { state: HealthState; short?: boolean }) {
  const summary = describeHealth(state);
  return (
    <span className={`service service--${summary.tone}`}>
      <span className="service__dot" aria-hidden="true" />
      {short ? (
        <>
          <span className="visually-hidden">Model: </span>
          {summary.tone === "ok" ? null : <span>{summary.state}</span>}
          {summary.version ? (
            <span className={`service__version ${summary.tone === "ok" ? "" : "visually-hidden"}`}>
              {summary.version}
            </span>
          ) : null}
          {summary.tone === "ok" ? <span className="visually-hidden">, ready</span> : null}
        </>
      ) : (
        <span>{summary.text}</span>
      )}
    </span>
  );
}
