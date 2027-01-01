/**
 * How long the services behind the edge worked this month, counted in Redis.
 *
 * Cloud Run bills an instance for the time in which it works on requests, and gives an
 * amount of that time away every month. Once the count reaches ORIGIN_SECONDS_PER_MONTH, no
 * more questions and tool calls are sent there.
 *
 * The count is the time from sending a request to the end of its answer. Requests that wait
 * for each other on one instance are billed once and counted each, so it is rather too high.
 * It leaves out what no question causes: starts without a caller, probes and scrapes. The
 * limit has to leave room for those.
 */

import type { RedisCommand } from "./upstash";

/** Google's billing month begins at midnight Pacific Time, UTC-8 as its budgets state it. */
const BILLING_OFFSET_MS = 8 * 3_600_000;
const KEY_EXPIRY_SECONDS = 40 * 86_400;
/** Cloud Run rounds the time of an instance up to this. */
const MIN_BILLED_MS = 100;

export function monthKey(nowMs: number): string {
  return `work:${new Date(nowMs - BILLING_OFFSET_MS).toISOString().slice(0, 7)}`;
}

export function workCommands(key: string, elapsedMs: number): RedisCommand[] {
  return [
    ["INCRBY", key, Math.max(MIN_BILLED_MS, Math.ceil(elapsedMs))],
    ["EXPIRE", key, String(KEY_EXPIRY_SECONDS)],
  ];
}
