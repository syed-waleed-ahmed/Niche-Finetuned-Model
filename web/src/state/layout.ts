/** Whether the chat list is shown beside the chat on wide screens. */

import { safeStorage } from "./storage";

export const RAIL_STORAGE_KEY = "fastapi-assistant.rail.v1";

export function loadRailOpen(storage: Storage | null = safeStorage()): boolean {
  try {
    return storage?.getItem(RAIL_STORAGE_KEY) !== "closed";
  } catch {
    return true;
  }
}

export function saveRailOpen(open: boolean, storage: Storage | null = safeStorage()): void {
  try {
    storage?.setItem(RAIL_STORAGE_KEY, open ? "open" : "closed");
  } catch {
    // Blocked storage: the choice lasts for this page only.
  }
}
