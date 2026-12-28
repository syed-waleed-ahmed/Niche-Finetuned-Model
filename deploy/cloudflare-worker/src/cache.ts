/**
 * Shared answer cache.
 *
 * Key:   c:{MODEL_VERSION}:{sha256(path + canonical JSON of body)}
 * Value: the origin's 200 JSON body, stored verbatim (no re-serialisation, so a
 *        hit costs no JSON work on the Worker).
 *
 * The cache is shared across users, so a hit may only be served to a key that
 * the origin has recently accepted: `kv:{identity}` is written with a short TTL
 * whenever the origin returns 2xx for that key.
 */

import { sha256Hex } from "./identity";
import type { RedisCommand } from "./upstash";

export type CacheStatus = "HIT" | "MISS" | "BYPASS";

/** JSON with object keys sorted recursively, so key order never changes the cache key. */
export function canonicalJson(value: unknown): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value) ?? "null";
  }
  if (Array.isArray(value)) {
    return `[${value.map(canonicalJson).join(",")}]`;
  }
  const obj = value as Record<string, unknown>;
  const parts: string[] = [];
  for (const key of Object.keys(obj).sort()) {
    if (obj[key] === undefined) continue;
    parts.push(`${JSON.stringify(key)}:${canonicalJson(obj[key])}`);
  }
  return `{${parts.join(",")}}`;
}

/** True when the request asks for SSE. Anything other than absent/null/false is treated as streaming. */
export function wantsStream(body: Record<string, unknown>): boolean {
  const s = body["stream"];
  return !(s === undefined || s === null || s === false);
}

/**
 * True when the answer is sampled, so that a repeat is meant to differ. Only an absent
 * temperature (the server default) or a plain 0 is not: the origin also accepts a
 * number as a string, and `true` as 1.
 */
function wantsSampling(body: Record<string, unknown>): boolean {
  const t = body["temperature"];
  return !(t === undefined || t === null || t === 0);
}

/**
 * True for a browser request from a page on another origin. A hit carries no CORS
 * headers (only the origin knows them), so that browser would refuse it. The edge's own
 * pages send `Origin` on a POST too, with the edge's origin in it.
 */
export function isCrossOrigin(headers: Headers, edgeOrigin: string): boolean {
  const origin = headers.get("origin");
  return origin !== null && origin !== edgeOrigin;
}

const decoder = new TextDecoder();

/**
 * Returns the parsed JSON object when this request body may be served from or
 * stored in the cache, or null when the request must bypass the cache.
 */
export function parseCacheableBody(
  body: ArrayBuffer | null,
  maxBytes: number,
): Record<string, unknown> | null {
  if (!body || body.byteLength === 0 || body.byteLength > maxBytes) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(decoder.decode(body));
  } catch {
    return null;
  }
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) return null;
  const obj = parsed as Record<string, unknown>;
  return wantsStream(obj) || wantsSampling(obj) ? null : obj;
}

/** `stream` absent, null and false ask for the same answer, so they share one key. */
export async function cacheKey(
  modelVersion: string,
  pathname: string,
  body: Record<string, unknown>,
): Promise<string> {
  const { stream, ...rest } = body;
  const canonical = canonicalJson(stream ? body : rest);
  return `c:${modelVersion}:${await sha256Hex(pathname + canonical)}`;
}

export function keyMarker(identityId: string): string {
  return `kv:${identityId}`;
}

export function cacheWriteCommand(key: string, body: string, ttlSeconds: number): RedisCommand {
  return ["SET", key, body, "EX", String(ttlSeconds)];
}

export function markerWriteCommand(identityId: string, ttlSeconds: number): RedisCommand {
  return ["SET", keyMarker(identityId), "1", "EX", String(ttlSeconds)];
}

export function isJsonContentType(contentType: string | null): boolean {
  if (!contentType) return false;
  const mime = contentType.split(";")[0]?.trim().toLowerCase() ?? "";
  return mime === "application/json" || mime.endsWith("+json");
}
