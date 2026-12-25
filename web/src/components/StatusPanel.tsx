import type { ResponseMeta } from "../api/client";
import type { AccessMode } from "../api/types";
import type { HealthHook } from "../hooks/useHealth";

interface Props {
  health: HealthHook;
  access: AccessMode | null;
  baseUrl: string;
  lastMeta: ResponseMeta | null;
  turnCount: number;
  onClear: () => void;
  /** Null while there is no finished answer to export. */
  onDownload: (() => void) | null;
}

function accessLabel(access: AccessMode | null): string {
  if (access === "public") return "public (no key needed)";
  if (access === "key") return "API key required";
  return "-";
}

export function StatusPanel({
  health,
  access,
  baseUrl,
  lastMeta,
  turnCount,
  onClear,
  onDownload,
}: Props) {
  const h = health.health;
  return (
    <>
      <section className="section">
        <h3 className="section__title">Service</h3>
        <dl className="kv">
          <dt>Endpoint</dt>
          <dd className="mono">{baseUrl}</dd>
          <dt>Status</dt>
          <dd>{health.error ?? h?.status ?? "checking"}</dd>
          {h ? (
            <>
              <dt>Access</dt>
              <dd>{accessLabel(access)}</dd>
              <dt>Backend</dt>
              <dd>{h.backend || "-"}</dd>
              <dt>Model version</dt>
              <dd className="mono">{h.model_version || "-"}</dd>
              <dt>Fine-tuned weights</dt>
              <dd>{h.uses_adapter ? "yes" : "no (base model)"}</dd>
              <dt>Load state</dt>
              <dd>{h.load_state || (h.model_loaded ? "loaded" : "-")}</dd>
            </>
          ) : null}
          <dt>Last check</dt>
          <dd>{health.checkedAt ? new Date(health.checkedAt).toLocaleTimeString() : "-"}</dd>
        </dl>
        <div>
          <button type="button" className="btn btn--sm" onClick={health.refresh} disabled={health.checking}>
            {health.checking ? "Checking" : "Check now"}
          </button>
        </div>
      </section>

      <section className="section">
        <h3 className="section__title">Last response</h3>
        {lastMeta ? <MetaTable meta={lastMeta} /> : <p className="muted">No request sent yet.</p>}
      </section>

      <section className="section">
        <h3 className="section__title">Conversation</h3>
        <p className="muted">
          {turnCount === 0
            ? "Empty."
            : `${turnCount} turns. Nothing is stored on the server unless transcripts are enabled.`}
        </p>
        <div className="section__actions">
          <button
            type="button"
            className="btn btn--sm"
            onClick={onDownload ?? undefined}
            disabled={!onDownload}
            title="Save the questions and answers as a Markdown file"
          >
            Download as Markdown
          </button>
          <button
            type="button"
            className="btn btn--sm btn--danger"
            onClick={onClear}
            disabled={turnCount === 0}
          >
            Clear conversation
          </button>
        </div>
      </section>
    </>
  );
}

function rateLimitText({ limit, remaining, reset }: ResponseMeta["rateLimit"]): string {
  if (limit === null) return "-";
  const left = `${remaining ?? "?"} of ${limit} left this minute`;
  return reset === null
    ? left
    : `${left}, resets at ${new Date(reset * 1000).toLocaleTimeString()}`;
}

function MetaTable({ meta }: { meta: ResponseMeta }) {
  return (
    <dl className="kv">
      <dt>HTTP status</dt>
      <dd>{meta.status}</dd>
      <dt className="mono">X-Request-ID</dt>
      <dd className="mono">{meta.requestId ?? "-"}</dd>
      <dt className="mono">X-Cache</dt>
      <dd>{meta.cache ?? "- (no edge)"}</dd>
      <dt className="mono">X-Served-By</dt>
      <dd>{meta.servedBy ?? "-"}</dd>
      <dt className="mono">X-Process-Time-Ms</dt>
      <dd>{meta.processTimeMs ?? "-"}</dd>
      <dt>Rate limit</dt>
      <dd>{rateLimitText(meta.rateLimit)}</dd>
      {meta.retryAfterS !== null ? (
        <>
          <dt className="mono">Retry-After</dt>
          <dd>{meta.retryAfterS}s</dd>
        </>
      ) : null}
    </dl>
  );
}
