import { useState, type ReactNode } from "react";

import type { ResponseMeta } from "../api/client";
import { DEFAULT_ANSWER_SETTINGS } from "../api/requests";
import type { AccessMode } from "../api/types";
import type { HealthHook } from "../hooks/useHealth";
import { MAX_CHATS } from "../state/chatStorage";
import { LIMITS, maskKey, normalizeBaseUrl, type Settings } from "../state/settings";
import { THEMES, THEME_LABELS, type ThemePreference } from "../state/theme";

export const API_KEY_FIELD = "api-key";
export const BASE_URL_FIELD = "base-url";

interface FormProps {
  settings: Settings;
  onSettings: (patch: Partial<Settings>) => void;
}

function keyHelp(access: AccessMode | null, apiKey: string): string {
  const stored = `kept in this browser${apiKey ? ` (${maskKey(apiKey)})` : ""}`;
  if (access === "public") {
    return `This server answers without a key, with a limit per IP address. A key is sent as X-API-Key and ${stored}.`;
  }
  return `Sent as X-API-Key to the API only, and ${stored}.`;
}

export function AccessSettings({ settings, onSettings, access }: FormProps & { access: AccessMode | null }) {
  const [showKey, setShowKey] = useState(false);
  return (
    <>
      <div className="field">
        <label htmlFor={API_KEY_FIELD}>
          API key
          {access ? (
            <span className="field__tag"> {access === "key" ? "Required" : "Optional"}</span>
          ) : null}
        </label>
        <div className="field__row">
          <input
            id={API_KEY_FIELD}
            className="input mono"
            type={showKey ? "text" : "password"}
            autoComplete="off"
            spellCheck={false}
            placeholder="fa_..."
            value={settings.apiKey}
            onChange={(e) => onSettings({ apiKey: e.target.value.trim() })}
            aria-describedby="api-key-help"
          />
          <button type="button" className="btn" onClick={() => setShowKey((v) => !v)} aria-pressed={showKey}>
            {showKey ? "Hide" : "Show"}
          </button>
        </div>
        <p className="field__help" id="api-key-help">
          {keyHelp(access, settings.apiKey)}
        </p>
      </div>
      <div className="field">
        <label htmlFor={BASE_URL_FIELD}>API base URL</label>
        <input
          id={BASE_URL_FIELD}
          className="input"
          type="url"
          placeholder="Same host as this page"
          value={settings.baseUrl}
          onChange={(e) => onSettings({ baseUrl: e.target.value })}
          onBlur={(e) => onSettings({ baseUrl: normalizeBaseUrl(e.target.value) })}
          aria-describedby="base-url-help"
        />
        <p className="field__help" id="base-url-help">
          Leave it empty to use the API behind this page. Another host must allow requests from here (CORS).
        </p>
      </div>
    </>
  );
}

export function AnswerSettingsForm({ settings, onSettings }: FormProps) {
  return (
    <>
      <Choice
        legend="Endpoint"
        name="mode"
        value={settings.mode}
        options={[
          { value: "generate", label: "Single questions" },
          { value: "chat", label: "Conversation" },
        ]}
        onChange={(mode) => onSettings({ mode })}
        help={
          settings.mode === "generate"
            ? "POST /generate. Each question is answered on its own."
            : "POST /v1/chat/completions, compatible with OpenAI clients. Earlier answers in the chat are sent along. It does not report sources."
        }
      />
      <div className="field">
        <label htmlFor="retrieval">Documentation retrieval</label>
        <select
          id="retrieval"
          className="input"
          value={settings.useRetrieval === null ? "server" : settings.useRetrieval ? "on" : "off"}
          disabled={settings.mode === "chat"}
          onChange={(e) =>
            onSettings({ useRetrieval: e.target.value === "server" ? null : e.target.value === "on" })
          }
          aria-describedby="retrieval-help"
        >
          <option value="server">Server default</option>
          <option value="on">On</option>
          <option value="off">Off</option>
        </select>
        <p className="field__help" id="retrieval-help">
          {settings.mode === "chat"
            ? "The /v1 API always uses the server default."
            : "Gives the model matching passages from the FastAPI documentation, which are then listed as sources."}
        </p>
      </div>
      <label className="toggle">
        <span className="toggle__text">
          <span className="toggle__label">Stream the answer</span>
          <span className="field__help">
            Show the text while it is written. Off: it arrives at once, when it is complete.
          </span>
        </span>
        <input
          type="checkbox"
          className="switch"
          checked={settings.stream}
          onChange={(e) => onSettings({ stream: e.target.checked })}
        />
      </label>
      <NumberField
        id="temperature"
        label="Temperature"
        value={settings.temperature}
        limits={LIMITS.temperature}
        onChange={(temperature) => onSettings({ temperature })}
        help="At 0 the model always picks the most likely token, and the edge cache can repeat the answer at once. Higher values vary the wording."
      />
      <NumberField
        id="top-p"
        label="Top-p"
        value={settings.topP}
        limits={LIMITS.topP}
        onChange={(topP) => onSettings({ topP })}
        help="Limits the choice to the most likely tokens. It has no effect at temperature 0."
      />
      <NumberField
        id="max-tokens"
        label="Token limit"
        value={settings.maxNewTokens}
        limits={LIMITS.maxNewTokens}
        onChange={(maxNewTokens) => onSettings({ maxNewTokens: Math.round(maxNewTokens) })}
        help="An answer that reaches it is cut off. The server may allow less."
      />
      <div>
        <button type="button" className="btn btn--sm" onClick={() => onSettings(DEFAULT_ANSWER_SETTINGS)}>
          Reset to the defaults
        </button>
      </div>
    </>
  );
}

export function AppearanceSettings({
  theme,
  onTheme,
}: {
  theme: ThemePreference;
  onTheme: (theme: ThemePreference) => void;
}) {
  return (
    <Choice
      legend="Theme"
      name="theme"
      value={theme}
      options={THEMES.map((t) => ({ value: t, label: THEME_LABELS[t] }))}
      onChange={onTheme}
      help="System follows the setting of this device."
    />
  );
}

export function ChatSettings({
  count,
  saving,
  dropped,
  onDeleteAll,
}: {
  count: number;
  saving: boolean;
  dropped: number;
  onDeleteAll: () => void;
}) {
  return (
    <>
      <div className="field">
        <h3 className="field__label">Where chats are kept</h3>
        <p className="field__text">
          {saving
            ? `Only in this browser, never in an account. The latest ${MAX_CHATS} chats are kept, fewer if they are long; then the oldest are deleted.`
            : "This browser refuses to store chats: its storage is full or blocked for this site. They are lost when the page closes."}
        </p>
        {dropped ? (
          <p className="field__text">
            {dropped === 1 ? "One old chat was" : `${dropped} old chats were`} deleted to make room since the
            page opened.
          </p>
        ) : null}
        <p className="field__help">
          The server receives each question to answer it. It can keep the answer in a cache, for a day by default,
          to give it again at once; without streaming, the question is kept with it. It keeps texts longer only
          if its operator has turned transcripts on.
        </p>
      </div>
      <div className="field">
        <h3 className="field__label">Delete</h3>
        <p className="field__text">
          {count === 0 ? "There are no chats." : `${count} ${count === 1 ? "chat" : "chats"} in this browser.`}
        </p>
        <div>
          <button type="button" className="btn btn--sm btn--danger" onClick={onDeleteAll} disabled={count === 0}>
            Delete all chats
          </button>
        </div>
      </div>
    </>
  );
}

function rateLimitText({ limit, remaining, reset }: ResponseMeta["rateLimit"]): string | null {
  if (limit === null) return null;
  const left = `${remaining ?? "?"} of ${limit} left this minute`;
  return reset === null ? left : `${left}, resets at ${new Date(reset * 1000).toLocaleTimeString()}`;
}

export function ServiceDetails({
  health,
  access,
  apiUrl,
  lastMeta,
}: {
  health: HealthHook;
  access: AccessMode | null;
  apiUrl: string;
  lastMeta: ResponseMeta | null;
}) {
  const h = health.health;
  const rows: [string, ReactNode][] = [["API", <span className="mono">{apiUrl}</span>]];
  if (health.error) rows.push(["Last error", health.error]);
  if (h) {
    rows.push(
      ["Model", <span className="mono">{h.model_version || "not reported"}</span>],
      ["Weights", h.uses_adapter ? "Fine-tuned" : "Base model, not fine-tuned"],
      ["Load state", h.load_state || (h.model_loaded ? "loaded" : "not loaded")],
      ["Engine", h.backend || "not reported"],
      ["Access", access === "public" ? "Public, no key needed" : "API key required"],
    );
  }
  const rateLimit = lastMeta && rateLimitText(lastMeta.rateLimit);
  rows.push(["Rate limit", rateLimit ?? "Reported with the next answer, if the server has one"]);
  rows.push(["Last check", health.checkedAt ? new Date(health.checkedAt).toLocaleTimeString() : "Running"]);
  return (
    <>
      <dl className="kv">
        {rows.map(([label, value]) => (
          <div key={label} className="kv__row">
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      <div>
        <button type="button" className="btn btn--sm" onClick={health.refresh} disabled={health.checking}>
          {health.checking ? "Checking" : "Check now"}
        </button>
      </div>
    </>
  );
}

function Choice<Value extends string>({
  legend,
  name,
  value,
  options,
  onChange,
  help,
}: {
  legend: string;
  name: string;
  value: Value;
  options: { value: Value; label: string }[];
  onChange: (value: Value) => void;
  help: string;
}) {
  return (
    <fieldset className="field" aria-describedby={`${name}-help`}>
      <legend>{legend}</legend>
      <div className="segmented">
        {options.map((option) => (
          <label key={option.value} className="segmented__option">
            <input
              type="radio"
              name={name}
              value={option.value}
              checked={value === option.value}
              onChange={() => onChange(option.value)}
            />
            <span>{option.label}</span>
          </label>
        ))}
      </div>
      <p className="field__help" id={`${name}-help`}>
        {help}
      </p>
    </fieldset>
  );
}

/** A slider for a quick change and a number field for an exact one. */
function NumberField({
  id,
  label,
  value,
  limits,
  onChange,
  help,
}: {
  id: string;
  label: string;
  value: number;
  limits: { min: number; max: number; step: number };
  onChange: (value: number) => void;
  help: string;
}) {
  // What is being typed may be empty or out of range until the field is left.
  const [text, setText] = useState<string | null>(null);
  const accept = (raw: string) => {
    const n = Number(raw);
    if (raw.trim() !== "" && Number.isFinite(n)) onChange(Math.min(limits.max, Math.max(limits.min, n)));
  };
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <div className="field__row">
        <input
          className="range"
          type="range"
          aria-label={`${label} slider`}
          {...limits}
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
        />
        <input
          id={id}
          className="input number"
          type="number"
          inputMode="decimal"
          {...limits}
          value={text ?? value}
          onChange={(e) => {
            setText(e.target.value);
            const n = Number(e.target.value);
            if (e.target.value !== "" && n >= limits.min && n <= limits.max) onChange(n);
          }}
          onBlur={(e) => {
            accept(e.target.value);
            setText(null);
          }}
          aria-describedby={`${id}-help`}
        />
      </div>
      <p className="field__help" id={`${id}-help`}>
        {help}
      </p>
    </div>
  );
}
