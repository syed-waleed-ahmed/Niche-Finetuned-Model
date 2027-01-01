/**
 * Edge layer in front of the FastAPI inference service.
 *
 * Per request, in order:
 *   1. route check (/metrics and unknown paths -> 404 at the edge, /mcp is POST only)
 *   2. API key presence check on protected paths (401 without Redis/origin)
 *   3. body size cap (413), so oversized bodies never reach Redis or the origin
 *   4. ONE Upstash pipeline: rate-limit counter (+ cache entry + key marker);
 *      an in-memory per-isolate counter when Upstash is absent or failing
 *   5. 429 when over the limit, cached answer when allowed
 *   6. forward with failover and a circuit breaker; cache writes in waitUntil
 *   7. no origin can be reached, or they worked enough for this month: another model
 *      answers, where one is configured
 *
 * A cron trigger runs the uptime check (src/uptime.ts).
 */

import { askBackup, readQuestion, renderAnswer, renderHealth } from "./backup";
import { monthKey, workCommands } from "./budget";
import {
  cacheKey,
  cacheWriteCommand,
  isCrossOrigin,
  isJsonContentType,
  isSseContentType,
  keyMarker,
  markerWriteCommand,
  parseCacheableBody,
  wantsStream,
  type CacheStatus,
} from "./cache";
import { readBodyCapped } from "./body";
import { DEFAULTS, loadConfig, type Config, type Env } from "./config";
import { jsonError, sanitizeRequestId, sanitizeResponseHeaders, SECURITY_HEADERS } from "./http";
import { clientIp, extractApiKey, ipIdentity, keyIdentity, type Identity } from "./identity";
import {
  buildForwardHeaders,
  CircuitBreaker,
  forwardWithFailover,
  RETRYABLE_STATUSES,
  rewriteLocation,
  type ForwardResult,
} from "./proxy";
import {
  evaluateRateLimit,
  LocalRateLimiter,
  rateLimitCommands,
  rateLimitHeaders,
} from "./ratelimit";
import { classifyPath, HEALTH_PATH, isCacheableEndpoint, MCP_PATH } from "./routes";
import { followStream, recordStream } from "./stream";
import { checkIn, checkInUrl, findFailures } from "./uptime";
import {
  createUpstashClient,
  type FetchLike,
  type RedisClient,
  type RedisCommand,
  type RedisReply,
} from "./upstash";

export type { Env } from "./config";

export interface WaitUntilContext {
  waitUntil(promise: Promise<unknown>): void;
}

export interface Deps {
  /** Used for origin requests and (unless `redis` is given) for Upstash. */
  fetch: FetchLike;
  /** Overrides the Redis client. `null` disables Redis; undefined builds it from config. */
  redis?: RedisClient | null;
  now: () => number;
  log: (entry: Record<string, unknown>) => void;
  randomId: () => string;
  /** Per-isolate fallback rate limiter (created per handler when not given). */
  localLimiter?: LocalRateLimiter;
  /** Per-isolate origin circuit breaker (created per handler when not given). */
  breaker?: CircuitBreaker;
}

/** What a cached stream is served with, as the origin serves a live one. */
const SSE_HIT_HEADERS = { "content-type": "text/event-stream", "cache-control": "no-cache" };

/** Hex characters of the key identity (a truncated SHA-256) written to the request log. */
const LOG_KEY_ID_LENGTH = 12;

/** State that lives as long as the isolate: one instance per handler. */
interface IsolateState {
  limiter: LocalRateLimiter;
  breaker: CircuitBreaker;
  /** For /mcp, whose list of origins is another one. */
  toolsBreaker: CircuitBreaker;
}

interface RequestLog {
  event: "request";
  method: string;
  path: string;
  status: number;
  cache: CacheStatus | null;
  rl_identity: Identity["type"] | null;
  /** The first characters of the presented key's SHA-256; never the key, never an IP. */
  rl_key_id?: string;
  rl_scope?: "redis" | "local";
  upstream_normalized?: boolean;
  /** The client disconnected before an origin answered; the origin request was aborted. */
  client_gone?: boolean;
  origin_index: number | null;
  skipped_origins?: number[];
  attempts: number;
  duration_ms: number;
  request_id: string;
  redis_error?: string;
  upstream_failures?: string[];
  /** The origins were not asked, because their time for this month is used up. */
  over_monthly_limit?: true;
  /** No origin answered, and the backup model was asked. */
  backup?: "answered" | "failed";
  backup_error?: string;
  error?: string;
}

/** What one Redis pipeline says about a request. */
interface Lookup {
  /** Redis answered, so the cache can be used for this request. */
  ok: boolean;
  /** Requests of this identity in the current minute; null when Redis did not count them. */
  count: number | null;
  cached: string | null;
  /** The origin recently accepted this key. */
  keyVerified: boolean;
  /** How long the origins worked this month; 0 when it was not asked for. */
  workedMs: number;
}

const NO_LOOKUP: Lookup = { ok: false, count: null, cached: null, keyVerified: false, workedMs: 0 };

const defaultDeps: Deps = {
  fetch: (input, init) => fetch(input, init),
  now: () => Date.now(),
  log: (entry) => console.log(JSON.stringify(entry)),
  randomId: () => crypto.randomUUID(),
};

const decoder = new TextDecoder();

/** Retry hint for platform-generated 429/5xx that carry none (a new instance warming). */
const PLATFORM_RETRY_AFTER_SECONDS = 10;

function newBreaker(): CircuitBreaker {
  return new CircuitBreaker(DEFAULTS.BREAKER_FAILURES, DEFAULTS.BREAKER_COOLDOWN_MS);
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function redisFor(config: Config, deps: Deps): RedisClient | null {
  if (deps.redis !== undefined) return deps.redis;
  if (!config.upstash) return null;
  return createUpstashClient({ ...config.upstash, timeoutMs: config.redisTimeoutMs }, deps.fetch);
}

function toCount(reply: RedisReply | undefined): number | null {
  const value = reply?.result;
  if (typeof value === "number") return value;
  if (typeof value === "string" && /^\d+$/.test(value)) return Number(value);
  return null;
}

/** Count the request and read the cache entry, the key marker and the work, in one pipeline. */
async function lookUp(
  redis: RedisClient,
  identity: Identity,
  bucket: string,
  now: number,
  cacheEntry: string | null,
  checkMarker: boolean,
  workKey: string | null,
  log: RequestLog,
): Promise<Lookup> {
  const commands: RedisCommand[] = rateLimitCommands(bucket, now);
  const cacheIdx = cacheEntry ? commands.push(["GET", cacheEntry]) - 1 : -1;
  const markerIdx = checkMarker ? commands.push(["GET", keyMarker(identity.id)]) - 1 : -1;
  const workIdx = workKey ? commands.push(["GET", workKey]) - 1 : -1;
  let replies: RedisReply[];
  try {
    replies = await redis.pipeline(commands);
  } catch (err) {
    log.redis_error = errorMessage(err);
    return NO_LOOKUP;
  }
  const commandErrors = replies.filter((r) => r?.error).map((r) => r.error);
  if (commandErrors.length) log.redis_error = commandErrors.join("; ");
  // An entry that was not asked for (index -1) has no reply.
  const cached = replies[cacheIdx]?.result;
  const marker = replies[markerIdx]?.result;
  return {
    ok: true,
    count: toCount(replies[0]),
    cached: typeof cached === "string" ? cached : null,
    keyVerified: marker !== null && marker !== undefined,
    workedMs: toCount(replies[workIdx]) ?? 0,
  };
}

/** The result when no origin was asked. */
function notAsked(origins: readonly string[]): ForwardResult {
  return {
    response: null,
    originIndex: null,
    originBase: null,
    attempts: 0,
    failures: [],
    timedOut: false,
    skipped: origins.map((_, i) => i),
    clientGone: false,
  };
}

/**
 * True for an error of the platform that says nothing runs behind the address: the app's
 * own errors are JSON. A 429 is its word for a service that is only busy.
 */
function isOutage(upstream: Response): boolean {
  return (
    upstream.status >= 400 &&
    upstream.status !== 429 &&
    !isJsonContentType(upstream.headers.get("content-type"))
  );
}

/** What the backup says to this request, or null when it cannot answer it either. */
async function answerFromBackup(
  backup: NonNullable<Config["backup"]>,
  path: string,
  body: ArrayBuffer | null,
  headers: Record<string, string>,
  now: number,
  log: RequestLog,
): Promise<Response | null> {
  let text: string;
  let contentType = "application/json";
  if (path === HEALTH_PATH) {
    text = renderHealth(backup.model);
  } else {
    const question = readQuestion(path, body);
    if (!question) return null;
    try {
      const answer = await askBackup(backup.ai, backup.model, question);
      text = renderAnswer(path, question, answer, {
        model: backup.model,
        requestId: log.request_id,
        now,
      });
    } catch (err) {
      log.backup = "failed";
      log.backup_error = errorMessage(err);
      return null;
    }
    if (question.stream) contentType = "text/event-stream";
  }
  log.backup = "answered";
  return new Response(text, {
    headers: {
      "content-type": contentType,
      "cache-control": "no-store",
      "x-served-by": "backup",
      ...SECURITY_HEADERS,
      ...headers,
    },
  });
}

/** The answer when no origin gave one. */
function noUpstream(
  result: ForwardResult,
  hasOrigins: boolean,
  headers: Record<string, string>,
): Response {
  if (result.clientGone) {
    // Nobody reads this response; the status is for the request log (499 is the
    // conventional "client closed request").
    return jsonError(499, "Client closed the request", "client_closed_request", headers);
  }
  if (result.timedOut) {
    return jsonError(504, "The origin did not respond in time", "upstream_timeout", headers);
  }
  const message = hasOrigins ? "No origin available" : "No origin configured";
  return jsonError(502, message, "upstream_unavailable", headers);
}

/**
 * The platform in front of the origin (e.g. Cloud Run's front end while it scales out)
 * can answer 429/5xx itself, as plain text without Retry-After. Clients get the same
 * JSON error shape and a retry hint whichever layer refused the request.
 */
async function platformRefusal(
  upstream: Response,
  headers: Record<string, string>,
): Promise<Response> {
  await upstream.body?.cancel();
  const retryAfter = upstream.headers.get("retry-after") ?? String(PLATFORM_RETRY_AFTER_SECONDS);
  const overloaded = upstream.status === 429;
  const reason = overloaded
    ? "The service is at capacity."
    : "The origin is temporarily unavailable.";
  return jsonError(
    upstream.status,
    `${reason} Retry after ${retryAfter} s.`,
    overloaded ? "overloaded" : "upstream_unavailable",
    { ...headers, "retry-after": retryAfter },
  );
}

/**
 * True for an answer of the requested kind that the shared cache may hold. Whether a
 * stream is complete, and how large it is, is known only at its end (`recordStream`).
 */
function isStorable(
  upstream: Response,
  isKind: (contentType: string | null) => boolean,
  maxBytes: number,
): boolean {
  return (
    upstream.status === 200 &&
    isKind(upstream.headers.get("content-type")) &&
    // Set by the origin on an answer that was cut off.
    !/\bno-store\b/i.test(upstream.headers.get("cache-control") ?? "") &&
    Number(upstream.headers.get("content-length") ?? "0") <= maxBytes
  );
}

export function createHandler(overrides: Partial<Deps> = {}) {
  const deps: Deps = { ...defaultDeps, ...overrides };
  const state: IsolateState = {
    limiter: deps.localLimiter ?? new LocalRateLimiter(),
    breaker: deps.breaker ?? newBreaker(),
    toolsBreaker: newBreaker(),
  };
  return async (request: Request, env: Env, ctx: WaitUntilContext): Promise<Response> => {
    const started = deps.now();
    const url = new URL(request.url);
    const log: RequestLog = {
      event: "request",
      method: request.method,
      path: url.pathname,
      status: 0,
      cache: null,
      rl_identity: null,
      origin_index: null,
      attempts: 0,
      duration_ms: 0,
      request_id: sanitizeRequestId(request.headers.get("x-request-id")) ?? deps.randomId(),
    };
    const finish = (response: Response): Response => {
      log.status = response.status;
      log.duration_ms = deps.now() - started;
      deps.log({ ...log });
      return response;
    };

    try {
      return finish(await handle(request, url, env, ctx, deps, state, log));
    } catch (err) {
      log.error = errorMessage(err);
      return finish(
        jsonError(500, "Internal edge error", "edge_error", { "x-request-id": log.request_id }),
      );
    }
  };
}

async function handle(
  request: Request,
  url: URL,
  env: Env,
  ctx: WaitUntilContext,
  deps: Deps,
  state: IsolateState,
  log: RequestLog,
): Promise<Response> {
  const config = loadConfig(env);
  const path = url.pathname;
  const method = request.method.toUpperCase();
  const idHeader = { "x-request-id": log.request_id };

  // 1. Routing: internal and unknown paths never reach Redis or the origin.
  const route = classifyPath(path);
  if (route === "blocked" || route === "unknown") {
    return jsonError(404, "Not Found", "not_found", idHeader);
  }
  const isMcp = path === MCP_PATH;
  if (isMcp && method !== "POST" && method !== "OPTIONS") {
    // Older clients try GET for a stream of events. There is none, and that need not
    // wake the origin.
    return jsonError(405, "Method Not Allowed", "method_not_allowed", { ...idHeader, allow: "POST" });
  }

  // 2. Identity. CORS preflights carry no credentials, so they are treated as public.
  const isProtected = route === "protected" && method !== "OPTIONS";
  const apiKey = isProtected ? extractApiKey(request.headers) : null;
  if (isProtected && config.requireApiKey && !apiKey) {
    return jsonError(401, "Missing API key. Send X-API-Key or Authorization: Bearer <key>.", "authentication_error", {
      ...idHeader,
      "www-authenticate": "Bearer",
    });
  }
  const identity = apiKey ? await keyIdentity(apiKey) : ipIdentity(request.headers);
  // Agents call the tools often, and no call generates text. So they have a limit of their
  // own, and take nothing from what the same caller may ask the model.
  const bucket = isMcp ? `mcp:${identity.id}` : identity.id;
  const perMinute =
    identity.type === "key" ? config.rateLimitPerMinute : config.rateLimitPerMinuteAnon;
  const limit = isMcp ? config.rateLimitPerMinuteMcp : perMinute;
  log.rl_identity = identity.type;
  // Enough to tell callers apart and to find the key to revoke; an IP identity is
  // left out, so the logs hold no personal data.
  if (identity.type === "key") log.rl_key_id = identity.id.slice(0, LOG_KEY_ID_LENGTH);

  // 3. Buffer the body once (capped) so it can be hashed and replayed across origins.
  const read = await readBodyCapped(request, config.maxRequestBytes);
  if (!read.ok) {
    return jsonError(
      413,
      `Request body is larger than ${config.maxRequestBytes} bytes`,
      "request_too_large",
      idHeader,
    );
  }
  const body = read.body;

  // 4. One Redis pipeline: rate limit counter, and for cacheable requests the
  //    cache entry and the verified-key marker.
  const redis = redisFor(config, deps);
  let cKey: string | null = null;
  let streaming = false;
  if (
    redis &&
    isProtected &&
    isCacheableEndpoint(method, path) &&
    !isCrossOrigin(request.headers, url.origin)
  ) {
    const parsed = parseCacheableBody(body, config.maxCacheableRequestBytes);
    if (parsed) {
      cKey = await cacheKey(config.modelVersion, path, parsed);
      streaming = wantsStream(parsed);
    }
  }
  const checkMarker = cKey !== null && config.requireApiKey && identity.type === "key";

  const now = deps.now();
  const isCounted =
    config.originSecondsPerMonth > 0 && isProtected && (isMcp || isCacheableEndpoint(method, path));
  const workKey = isCounted ? monthKey(now) : null;
  const found = redis
    ? await lookUp(redis, identity, bucket, now, cKey, checkMarker, workKey, log)
    : NO_LOOKUP;
  // Without a count from Redis (absent, failing, or an unusable INCR reply) this isolate
  // counts, so that no request goes through unlimited.
  log.rl_scope = found.count === null ? "local" : "redis";
  const count = found.count ?? state.limiter.hit(bucket, now);
  const rateLimit = evaluateRateLimit(count, limit, now);
  const rlHeaders = rateLimitHeaders(rateLimit);

  // 5a. Over the limit.
  if (rateLimit.exceeded) {
    return jsonError(
      429,
      `Rate limit exceeded: ${rateLimit.limit} requests per minute. Retry after ${rateLimit.retryAfterSeconds} s.`,
      "rate_limited",
      { ...idHeader, ...rlHeaders, "retry-after": String(rateLimit.retryAfterSeconds) },
    );
  }

  // 5b. Shared cache: a hit is only served to a key the origin recently accepted.
  const cacheActive = cKey !== null && found.ok;
  const cacheStatus: CacheStatus = cacheActive ? "MISS" : "BYPASS";
  log.cache = cacheStatus;
  if (cacheActive && found.cached !== null && (found.keyVerified || !config.requireApiKey)) {
    log.cache = "HIT";
    return new Response(found.cached, {
      status: 200,
      headers: {
        ...(streaming ? SSE_HIT_HEADERS : { "content-type": "application/json" }),
        "x-cache": "HIT",
        "x-served-by": "edge-cache",
        ...SECURITY_HEADERS,
        ...idHeader,
        ...rlHeaders,
      },
    });
  }

  // 6. Forward with failover. The tools have a service of their own, because the one with the
  // model lets every request wait while it writes an answer. It has the tools too, in case
  // the other one fails.
  const tools = isMcp ? config.toolsOrigins : [];
  const origins = [...tools, ...config.origins];
  // Only an origin can tell whether a key is valid, and only it knows its CORS headers. So
  // the backup answers the callers of a public demo who send no key.
  const backup =
    !config.requireApiKey &&
    !apiKey &&
    !isCrossOrigin(request.headers, url.origin) &&
    (isCacheableEndpoint(method, path) || (method === "GET" && path === HEALTH_PATH))
      ? config.backup
      : null;
  // With a backup, nobody needs to wait for the timeout of an origin that is known to be away.
  const allAway = origins.every((_, i) => state.breaker.isOpen(i, now));
  const overLimit = isCounted && found.workedMs >= config.originSecondsPerMonth * 1000;
  if (overLimit) log.over_monthly_limit = true;
  const askedAt = deps.now();
  const result =
    overLimit || (backup && allAway)
      ? notAsked(origins)
      : await forwardWithFailover(
          {
            method: request.method,
            pathAndQuery: path + url.search,
            headers: buildForwardHeaders(request.headers, {
              originSecret: config.originSecret,
              requestId: log.request_id,
              clientIp: clientIp(request.headers),
            }),
            body,
          },
          {
            origins,
            timeoutMs: config.originTimeoutMs,
            fetch: deps.fetch,
            breaker: tools.length > 0 ? state.toolsBreaker : state.breaker,
            now: deps.now,
            clientSignal: request.signal,
          },
        );
  log.attempts = result.attempts;
  log.origin_index = result.originIndex;
  if (result.failures.length) log.upstream_failures = result.failures;
  if (result.skipped.length) log.skipped_origins = result.skipped;

  const upstream = result.response;
  const write = async (commands: RedisCommand[]): Promise<void> => {
    try {
      await redis?.pipeline(commands);
    } catch (err) {
      deps.log({
        event: "cache_write_error",
        request_id: log.request_id,
        error: errorMessage(err),
      });
    }
  };
  /** Adds the time since the origins were asked to that of the month, once `ended` settles. */
  const countWork = (ended: Promise<unknown>): void => {
    if (!workKey || !found.ok || result.attempts === 0) return;
    ctx.waitUntil(ended.then(() => write(workCommands(workKey, deps.now() - askedAt))));
  };
  const isStream = isSseContentType(upstream?.headers.get("content-type") ?? null);
  // The headers of a stream come first. Any other answer is complete when they arrive.
  if (!isStream) countWork(Promise.resolve());

  if (backup && !result.clientGone && (!upstream || isOutage(upstream))) {
    const headers = { ...idHeader, ...rlHeaders, "x-cache": "BYPASS" };
    const answer = await answerFromBackup(backup, path, body, headers, now, log);
    if (answer) {
      await upstream?.body?.cancel();
      return answer;
    }
  }
  if (overLimit) {
    return jsonError(
      503,
      "The computing time of this month is used up. It starts again with the next month.",
      "monthly_limit",
      { ...idHeader, ...rlHeaders, "x-cache": cacheStatus },
    );
  }
  if (!upstream) {
    if (result.clientGone) log.client_gone = true;
    return noUpstream(result, origins.length > 0, {
      ...idHeader,
      ...rlHeaders,
      "x-cache": cacheStatus,
    });
  }
  const index = result.originIndex ?? 0;
  const servedBy = index < tools.length ? `tools-${index}` : `origin-${index - tools.length}`;
  if (
    RETRYABLE_STATUSES.has(upstream.status) &&
    !isJsonContentType(upstream.headers.get("content-type"))
  ) {
    log.upstream_normalized = true;
    return platformRefusal(upstream, {
      ...idHeader,
      ...rlHeaders,
      "x-cache": cacheStatus,
      "x-served-by": servedBy,
    });
  }

  // Cache write-back (MISS only): answer on a complete 200, key marker on any 2xx.
  let responseBody: ReadableStream | ArrayBuffer | null = upstream.body;
  let streamEnded: Promise<unknown> | null = null;
  if (cacheActive && redis && cKey) {
    const entry = cKey;
    const answerWrite = (text: string): RedisCommand =>
      cacheWriteCommand(entry, text, config.cacheTtlSeconds);
    const writes: RedisCommand[] = [];
    if (upstream.ok && checkMarker && !found.keyVerified) {
      writes.push(markerWriteCommand(identity.id, config.keyVerifiedTtlSeconds));
    }
    const isKind = streaming ? isSseContentType : isJsonContentType;
    const maxBytes = streaming ? config.maxCachedStreamBytes : config.maxCachedBodyBytes;
    if (found.cached === null && upstream.body && isStorable(upstream, isKind, maxBytes)) {
      if (streaming) {
        const { body: live, answer } = recordStream(upstream.body, path, maxBytes);
        responseBody = live;
        streamEnded = answer;
        ctx.waitUntil(
          answer.then((text) => (text === null ? undefined : write([answerWrite(text)]))),
        );
      } else {
        const buffered = await upstream.arrayBuffer();
        responseBody = buffered;
        if (buffered.byteLength <= maxBytes) writes.push(answerWrite(decoder.decode(buffered)));
      }
    }
    if (writes.length) ctx.waitUntil(write(writes));
  }
  if (isStream && workKey && upstream.body) {
    if (!streamEnded) {
      const { body: followed, ended } = followStream(upstream.body);
      responseBody = followed;
      streamEnded = ended;
    }
    countWork(streamEnded);
  }

  const headers = new Headers(upstream.headers);
  sanitizeResponseHeaders(headers);
  if (result.originBase) rewriteLocation(headers, result.originBase, url.origin);
  if (!headers.has("x-request-id")) headers.set("x-request-id", log.request_id);
  headers.set("x-cache", cacheStatus);
  headers.set("x-served-by", servedBy);
  for (const [name, value] of Object.entries(rlHeaders)) headers.set(name, value);
  return new Response(responseBody, {
    status: upstream.status,
    statusText: upstream.statusText,
    headers,
  });
}

/** The handler of the cron trigger. */
export function createScheduled(overrides: Partial<Deps> = {}) {
  const deps: Deps = { ...defaultDeps, ...overrides };
  return async ({ cron }: { cron: string }, env: Env): Promise<void> => {
    const config = loadConfig(env);
    const started = deps.now();
    const requestId = deps.randomId();
    const failures = await findFailures(config, redisFor(config, deps), deps.fetch, requestId);
    const ok = failures.length === 0;
    const log: Record<string, unknown> = {
      event: "uptime",
      ok,
      ...(ok ? {} : { failures }),
      duration_ms: deps.now() - started,
      request_id: requestId,
    };
    const url = checkInUrl(config.sentryDsn);
    if (url) {
      try {
        await checkIn(url, ok, cron, deps.fetch);
      } catch (err) {
        // Sentry misses the check then, and says so.
        log.report_error = errorMessage(err);
      }
    }
    deps.log(log);
  };
}

export default {
  fetch: createHandler(),
  scheduled: createScheduled(),
} satisfies ExportedHandler<Env>;
