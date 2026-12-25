import { useState } from "react";

import type { AccessMode } from "../api/types";
import {
  DEFAULT_SETTINGS,
  LIMITS,
  maskKey,
  normalizeBaseUrl,
  type Settings,
} from "../state/settings";
import { THEMES, THEME_LABELS, type ThemePreference } from "../state/theme";

interface Props {
  settings: Settings;
  onSettings: (patch: Partial<Settings>) => void;
  access: AccessMode | null;
  authError: string | null;
  onDismissAuthError: () => void;
  theme: ThemePreference;
  onTheme: (theme: ThemePreference) => void;
}

function keyHelp(access: AccessMode | null, apiKey: string): string {
  const stored = `kept in this browser only${apiKey ? ` (${maskKey(apiKey)})` : ""}`;
  if (access === "public") {
    return `Optional on this server: it answers without a key, rate-limited per IP. A key is sent as X-API-Key and ${stored}.`;
  }
  if (access === "key") return `Required by this server. Sent as X-API-Key and ${stored}.`;
  return `Sent as X-API-Key and ${stored}.`;
}

export function SettingsPanel({
  settings,
  onSettings,
  authError,
  onDismissAuthError,
  access,
  theme,
  onTheme,
}: Props) {
  const [showKey, setShowKey] = useState(false);
  return (
    <>
      {authError ? (
        <div className="banner banner--danger" role="alert">
          <span className="banner__text">API key required: {authError}</span>
          <button type="button" className="btn btn--sm btn--quiet" onClick={onDismissAuthError}>
            Dismiss
          </button>
        </div>
      ) : null}

      <section className="section">
        <h3 className="section__title">Access</h3>
        <div className="field">
          <label htmlFor="api-key">
            API key{" "}
            {access === "key" ? <span className="field__tag">Required</span> : null}
            {access === "public" ? <span className="field__tag field__tag--muted">Optional</span> : null}
          </label>
          <div className="field__row">
            <input
              id="api-key"
              className="input"
              type={showKey ? "text" : "password"}
              autoComplete="off"
              spellCheck={false}
              placeholder="fa_..."
              value={settings.apiKey}
              onChange={(e) => onSettings({ apiKey: e.target.value.trim() })}
              aria-describedby="api-key-help"
            />
            <button
              type="button"
              className="btn btn--sm"
              onClick={() => setShowKey((v) => !v)}
              aria-pressed={showKey}
            >
              {showKey ? "Hide" : "Show"}
            </button>
          </div>
          <div className="field__help" id="api-key-help">
            {keyHelp(access, settings.apiKey)}
          </div>
        </div>
        <div className="field">
          <label htmlFor="base-url">API base URL</label>
          <input
            id="base-url"
            className="input"
            type="url"
            placeholder="Same origin"
            value={settings.baseUrl}
            onChange={(e) => onSettings({ baseUrl: e.target.value })}
            onBlur={(e) => onSettings({ baseUrl: normalizeBaseUrl(e.target.value) })}
            aria-describedby="base-url-help"
          />
          <div className="field__help" id="base-url-help">
            Leave empty to call the API this page is served from. Another host must allow CORS.
          </div>
        </div>
      </section>

      <section className="section">
        <h3 className="section__title">Endpoint</h3>
        <div className="field">
          <span className="field__label" id="mode-label">
            Mode
          </span>
          <div className="segmented" role="group" aria-labelledby="mode-label">
            <button
              type="button"
              aria-pressed={settings.mode === "generate"}
              onClick={() => onSettings({ mode: "generate" })}
            >
              Ask (/generate)
            </button>
            <button
              type="button"
              aria-pressed={settings.mode === "chat"}
              onClick={() => onSettings({ mode: "chat" })}
            >
              Conversation (/v1)
            </button>
          </div>
          <div className="field__help">
            {settings.mode === "generate"
              ? "One question per request through the native API, with cited sources and token usage."
              : "Multi-turn through the OpenAI-compatible API: previous answers are sent as history. No sources in this mode."}
          </div>
        </div>
        <label className="toggle">
          <span className="toggle__text">
            <span className="toggle__label">Stream tokens</span>
            <span className="field__help">Off: one JSON response, eligible for the edge cache.</span>
          </span>
          <input
            type="checkbox"
            className="switch"
            checked={settings.stream}
            onChange={(e) => onSettings({ stream: e.target.checked })}
          />
        </label>
        <div className="field">
          <label htmlFor="retrieval">Documentation retrieval</label>
          <select
            id="retrieval"
            className="input"
            value={settings.useRetrieval === null ? "server" : settings.useRetrieval ? "on" : "off"}
            onChange={(e) =>
              onSettings({
                useRetrieval: e.target.value === "server" ? null : e.target.value === "on",
              })
            }
          >
            <option value="server">Server default</option>
            <option value="on">On (ground in the FastAPI docs)</option>
            <option value="off">Off (model only)</option>
          </select>
        </div>
      </section>

      <section className="section">
        <h3 className="section__title">Generation</h3>
        <RangeField
          id="temperature"
          label="Temperature"
          value={settings.temperature}
          limits={LIMITS.temperature}
          onChange={(temperature) => onSettings({ temperature })}
          help="0 is greedy decoding, the setting used by the evaluation harness."
        />
        <RangeField
          id="top-p"
          label="Top-p"
          value={settings.topP}
          limits={LIMITS.topP}
          onChange={(topP) => onSettings({ topP })}
        />
        <RangeField
          id="max-tokens"
          label="Max new tokens"
          value={settings.maxNewTokens}
          limits={LIMITS.maxNewTokens}
          onChange={(maxNewTokens) => onSettings({ maxNewTokens })}
        />
        <div>
          <button
            type="button"
            className="btn btn--sm"
            onClick={() => onSettings({ ...DEFAULT_SETTINGS, apiKey: settings.apiKey, baseUrl: settings.baseUrl })}
          >
            Reset generation settings
          </button>
        </div>
      </section>

      <section className="section">
        <h3 className="section__title">Appearance</h3>
        <fieldset className="field field--plain">
          <legend className="field__label">Theme</legend>
          <div className="segmented segmented--radio">
            {THEMES.map((t) => (
              <label key={t} className="segmented__option">
                <input
                  type="radio"
                  name="theme"
                  value={t}
                  checked={theme === t}
                  onChange={() => onTheme(t)}
                />
                <span>{THEME_LABELS[t]}</span>
              </label>
            ))}
          </div>
          <div className="field__help">System follows your device setting.</div>
        </fieldset>
      </section>
    </>
  );
}

function RangeField({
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
  help?: string;
}) {
  return (
    <div className="field">
      <div className="field__head">
        <label htmlFor={id}>{label}</label>
        {/* Not <output>: its implicit status role would announce every drag step. */}
        <span className="field__value" aria-hidden="true">
          {value}
        </span>
      </div>
      <input
        id={id}
        className="range"
        type="range"
        min={limits.min}
        max={limits.max}
        step={limits.step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        {...(help ? { "aria-describedby": `${id}-help` } : {})}
      />
      {help ? (
        <div className="field__help" id={`${id}-help`}>
          {help}
        </div>
      ) : null}
    </div>
  );
}
