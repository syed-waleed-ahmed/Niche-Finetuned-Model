import { useEffect, useRef } from "react";

export interface ShortcutHandlers {
  search: () => void;
  newChat: () => void;
  help: () => void;
  /** Escape outside dialogs and menus, which close themselves. */
  escape: () => void;
}

export const IS_MAC =
  typeof navigator !== "undefined" && /mac|iphone|ipad/i.test(navigator.platform || navigator.userAgent);

/** Shown in the interface next to what they do. */
export const SHORTCUT_KEYS = {
  search: IS_MAC ? ["Cmd", "K"] : ["Ctrl", "K"],
  // Ctrl+N and Ctrl+Shift+N belong to the browser and cannot be taken over.
  newChat: IS_MAC ? ["Option", "N"] : ["Alt", "N"],
  help: ["?"],
  escape: ["Esc"],
} as const;

function isTyping(target: EventTarget | null): boolean {
  return (
    target instanceof HTMLElement &&
    (target.isContentEditable ||
      target instanceof HTMLTextAreaElement ||
      target instanceof HTMLSelectElement ||
      (target instanceof HTMLInputElement && !["checkbox", "radio", "range"].includes(target.type)))
  );
}

/** Keyboard shortcuts of the whole page. None of them types or replaces a character. */
export function useShortcuts(handlers: ShortcutHandlers): void {
  const latest = useRef(handlers);
  latest.current = handlers;

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.isComposing || document.querySelector("dialog[open]")) return;
      const plain = !e.ctrlKey && !e.metaKey && !e.altKey;
      const key = e.key.toLowerCase();
      if (e.key === "Escape" && plain) {
        latest.current.escape();
      } else if (key === "k" && (IS_MAC ? e.metaKey : e.ctrlKey) && !e.altKey && !e.shiftKey) {
        e.preventDefault();
        latest.current.search();
      } else if (e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey && (key === "n" || (IS_MAC && e.code === "KeyN"))) {
        // On a Mac, Option+N in a text field is how a tilde is typed.
        if (IS_MAC && isTyping(e.target)) return;
        e.preventDefault();
        latest.current.newChat();
      } else if (e.key === "?" && plain && !isTyping(e.target)) {
        e.preventDefault();
        latest.current.help();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);
}
