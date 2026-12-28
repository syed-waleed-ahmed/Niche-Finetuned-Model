import { describe, expect, it } from "vitest";

import { DEFAULT_ANSWER_SETTINGS } from "../src/api/requests";
import {
  DEFAULT_SETTINGS,
  STORAGE_KEY,
  answerSettings,
  loadSettings,
  maskKey,
  sanitizeSettings,
  saveSettings,
} from "../src/state/settings";

describe("settings", () => {
  it("returns defaults for missing or corrupt storage", () => {
    expect(loadSettings()).toEqual(DEFAULT_SETTINGS);
    window.localStorage.setItem(STORAGE_KEY, "{not json");
    expect(loadSettings()).toEqual(DEFAULT_SETTINGS);
  });

  it("round-trips through localStorage", () => {
    saveSettings({ ...DEFAULT_SETTINGS, apiKey: "fa_abc", mode: "chat", temperature: 0.7 });
    expect(loadSettings()).toMatchObject({ apiKey: "fa_abc", mode: "chat", temperature: 0.7 });
  });

  it("follows the new default temperature once, unless another one was chosen", () => {
    const saved = (value: object) => {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(value));
      return loadSettings().temperature;
    };
    expect(saved({ temperature: 0.2 })).toBe(0);
    expect(saved({ temperature: 0.5 })).toBe(0.5);
    saveSettings({ ...DEFAULT_SETTINGS, temperature: 0.2 });
    expect(loadSettings().temperature).toBe(0.2);
  });

  it("follow the new default length, but only once", () => {
    const saved = (settings: object) => {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
      return loadSettings().maxNewTokens;
    };
    expect(saved({ version: 2, maxNewTokens: 256 })).toBe(384);
    expect(saved({ maxNewTokens: 256 })).toBe(384);
    expect(saved({ version: 2, maxNewTokens: 128 })).toBe(128);
    saveSettings({ ...DEFAULT_SETTINGS, maxNewTokens: 256 });
    expect(loadSettings().maxNewTokens).toBe(256);
  });

  it("keeps the key and the address out of what belongs to a request", () => {
    const sent = answerSettings({ ...DEFAULT_SETTINGS, apiKey: "fa_abc", baseUrl: "https://edge.example" });
    expect(sent).toEqual(DEFAULT_ANSWER_SETTINGS);
  });

  it("clamps numbers to the API limits and drops invalid values", () => {
    const s = sanitizeSettings({
      temperature: 9,
      topP: -1,
      maxNewTokens: "4096",
      mode: "bogus",
      stream: "yes",
      useRetrieval: "true",
      baseUrl: "https://edge.example///",
    });
    expect(s.temperature).toBe(2);
    expect(s.topP).toBe(0.05);
    expect(s.maxNewTokens).toBe(1024);
    expect(s.mode).toBe("generate");
    expect(s.stream).toBe(true);
    expect(s.useRetrieval).toBeNull();
    expect(s.baseUrl).toBe("https://edge.example");
  });

  it("rejects a base URL that is not absolute http(s)", () => {
    expect(sanitizeSettings({ baseUrl: "javascript:alert(1)" }).baseUrl).toBe("");
    expect(sanitizeSettings({ baseUrl: "edge.example" }).baseUrl).toBe("");
    expect(sanitizeSettings({ baseUrl: " http://localhost:8000/ " }).baseUrl).toBe("http://localhost:8000");
  });

  it("masks keys without revealing the middle", () => {
    expect(maskKey("")).toBe("");
    expect(maskKey("short")).toBe("*****");
    const masked = maskKey("fa_AbCdEfGhIjKlMnOp");
    expect(masked.startsWith("fa_")).toBe(true);
    expect(masked.endsWith("MnOp")).toBe(true);
    expect(masked).not.toContain("AbCdEfGh");
  });
});
