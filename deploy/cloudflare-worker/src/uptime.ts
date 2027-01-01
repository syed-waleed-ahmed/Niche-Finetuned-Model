/**
 * The uptime check: a cron trigger (wrangler.toml) asks every service behind the edge for a
 * sign of life, and Sentry is told how it went.
 *
 * Sentry writes an email when two checks in a row fail, and also when they stop coming, which
 * is how a Worker that no longer runs is noticed. No text is generated: an answer every few
 * minutes would take half of ORIGIN_SECONDS_PER_MONTH. uptime.yml asks for one a few times a
 * day.
 */

import type { Config } from "./config";
import { buildForwardHeaders } from "./proxy";
import { MCP_PATH } from "./routes";
import type { FetchLike, RedisClient } from "./upstash";

/** Sentry creates the monitor under this name with the first check. */
const MONITOR = "edge-uptime";
const CHECK_IN_TIMEOUT_MS = 10_000;

const PING = JSON.stringify({ jsonrpc: "2.0", id: 1, method: "ping" });

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

/** Asks everything at once and returns what did not answer, in words for the log. */
export async function findFailures(
  config: Config,
  redis: RedisClient | null,
  fetch: FetchLike,
  requestId: string,
): Promise<string[]> {
  const headers = buildForwardHeaders(
    new Headers({ "content-type": "application/json", accept: "application/json, text/event-stream" }),
    { originSecret: config.originSecret, requestId, clientIp: "uptime-check" },
  );
  const ask = async (name: string, url: string, body: string | null = null) => {
    try {
      const res = await fetch(url, {
        method: body === null ? "GET" : "POST",
        headers,
        body,
        redirect: "manual",
        // A service that is writing an answer lets everything else wait for it, so a slow
        // reply is no failure.
        signal: AbortSignal.timeout(config.originTimeoutMs),
      });
      await res.body?.cancel();
      // A 401 comes from the service itself, after it accepted the secret of the edge. The
      // check has no key to send.
      return res.ok || res.status === 401 ? null : `${name}: HTTP ${res.status}`;
    } catch (err) {
      return `${name}: ${errorMessage(err)}`;
    }
  };
  const askRedis = async () => {
    try {
      const [reply] = (await redis?.pipeline([["PING"]])) ?? [];
      return reply?.error ? `redis: ${reply.error}` : null;
    } catch (err) {
      return `redis: ${errorMessage(err)}`;
    }
  };
  const results = await Promise.all([
    // /ready says that the model is loaded, but anybody may call it. /v1/models needs the secret.
    ...config.origins.flatMap((origin, i) =>
      ["/ready", "/v1/models"].map((path) => ask(`origin-${i} ${path}`, origin + path)),
    ),
    ...config.toolsOrigins.map((origin, i) => ask(`tools-${i} ${MCP_PATH}`, origin + MCP_PATH, PING)),
    askRedis(),
  ]);
  return results.filter((failure) => failure !== null);
}

/** Where Sentry takes the result, or null when `dsn` is not one (`https://<key>@<host>/<project>`). */
export function checkInUrl(dsn: string): string | null {
  if (!URL.canParse(dsn)) return null;
  const { protocol, username, host, pathname } = new URL(dsn);
  if (protocol !== "https:" || !username || pathname.length < 2) return null;
  return `https://${host}/api${pathname}/cron/${MONITOR}/${username}/`;
}

export async function checkIn(url: string, ok: boolean, cron: string, fetch: FetchLike): Promise<void> {
  const res = await fetch(url, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      status: ok ? "ok" : "error",
      environment: "edge",
      monitor_config: {
        schedule: { type: "crontab", value: cron },
        timezone: "UTC",
        // In minutes: longer than a check can take (ORIGIN_TIMEOUT_MS), shorter than the interval.
        checkin_margin: 4,
        // One failure is often a deploy or a hiccup of the network.
        failure_issue_threshold: 2,
        recovery_threshold: 1,
      },
    }),
    signal: AbortSignal.timeout(CHECK_IN_TIMEOUT_MS),
  });
  await res.body?.cancel();
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
}
