/**
 * User settings persisted in localStorage. Bounds mirror the server's schema
 * limits (`schemas.py`), so the UI never sends a value the API would reject.
 */

import { DEFAULT_ANSWER_SETTINGS, type AnswerSettings } from "../api/requests";
import { safeStorage } from "./storage";

export interface Settings extends AnswerSettings {
  apiKey: string;
  /** "" means same origin. Anything else must be an absolute http(s) URL. */
  baseUrl: string;
}

export const STORAGE_KEY = "fastapi-assistant.settings.v1";
/** Written with the settings, so that a change of defaults is applied only once. */
const VERSION = 3;
/** Defaults of before, saved for everyone who opened the page: until version 2 and 3. */
const OLD_DEFAULT_TEMPERATURE = 0.2;
const OLD_DEFAULT_MAX_NEW_TOKENS = 256;

export const LIMITS = {
  temperature: { min: 0, max: 2, step: 0.1 },
  topP: { min: 0.05, max: 1, step: 0.05 },
  maxNewTokens: { min: 1, max: 1024, step: 1 },
  questionChars: 4000,
} as const;

export const DEFAULT_SETTINGS: Settings = {
  apiKey: "",
  baseUrl: "",
  ...DEFAULT_ANSWER_SETTINGS,
};

/** Only the settings that belong to a request; the key and the address stay out. */
export function answerSettings(settings: Settings): AnswerSettings {
  const { mode, stream, temperature, topP, maxNewTokens, useRetrieval } = settings;
  return { mode, stream, temperature, topP, maxNewTokens, useRetrieval };
}

function clamp(value: unknown, min: number, max: number, fallback: number): number {
  const n = typeof value === "number" ? value : Number(value);
  if (value === "" || value === null || value === undefined || !Number.isFinite(n)) {
    return fallback;
  }
  return Math.min(max, Math.max(min, n));
}

/** Without trailing slashes, or "" when it is not an absolute http(s) URL. */
export function normalizeBaseUrl(value: unknown): string {
  if (typeof value !== "string") return "";
  const trimmed = value.trim().replace(/\/+$/, "");
  return /^https?:\/\//i.test(trimmed) ? trimmed : "";
}

/** Coerce any stored object into a valid Settings value. */
export function sanitizeSettings(raw: unknown): Settings {
  const r = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const d = DEFAULT_SETTINGS;
  return {
    apiKey: typeof r["apiKey"] === "string" ? r["apiKey"] : d.apiKey,
    baseUrl: normalizeBaseUrl(r["baseUrl"]),
    mode: r["mode"] === "chat" ? "chat" : "generate",
    stream: typeof r["stream"] === "boolean" ? r["stream"] : d.stream,
    temperature: clamp(r["temperature"], LIMITS.temperature.min, LIMITS.temperature.max, d.temperature),
    topP: clamp(r["topP"], LIMITS.topP.min, LIMITS.topP.max, d.topP),
    maxNewTokens: Math.round(
      clamp(r["maxNewTokens"], LIMITS.maxNewTokens.min, LIMITS.maxNewTokens.max, d.maxNewTokens),
    ),
    useRetrieval: typeof r["useRetrieval"] === "boolean" ? r["useRetrieval"] : null,
  };
}

export function loadSettings(storage: Storage | null = safeStorage()): Settings {
  if (!storage) return { ...DEFAULT_SETTINGS };
  try {
    const raw = storage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_SETTINGS };
    const saved: unknown = JSON.parse(raw);
    const settings = sanitizeSettings(saved);
    const version = (saved as { version?: unknown } | null)?.version;
    // An untouched old default follows the new one; any other value was chosen.
    if (version === undefined && settings.temperature === OLD_DEFAULT_TEMPERATURE) {
      settings.temperature = DEFAULT_SETTINGS.temperature;
    }
    if (version !== VERSION && settings.maxNewTokens === OLD_DEFAULT_MAX_NEW_TOKENS) {
      settings.maxNewTokens = DEFAULT_SETTINGS.maxNewTokens;
    }
    return settings;
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

export function saveSettings(settings: Settings, storage: Storage | null = safeStorage()): void {
  if (!storage) return;
  try {
    storage.setItem(STORAGE_KEY, JSON.stringify({ version: VERSION, ...settings }));
  } catch {
    // Private mode or quota exceeded: settings simply do not persist.
  }
}

/** Mask a key for display: keep a short prefix and the last four characters. */
export function maskKey(key: string): string {
  if (!key) return "";
  if (key.length <= 8) return "*".repeat(key.length);
  return `${key.slice(0, 3)}${"*".repeat(Math.min(12, key.length - 7))}${key.slice(-4)}`;
}
