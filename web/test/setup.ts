import "@testing-library/jest-dom/vitest";
import { cleanup, configure } from "@testing-library/react";
import { afterEach, beforeEach } from "vitest";

import { setViewport } from "./helpers";

// Waiting longer costs nothing when all is well, and a busy computer needs it.
configure({ asyncUtilTimeout: 5000 });

// jsdom knows the dialog element but not what makes it modal: opening moves the focus
// inside, Escape asks to cancel, and closing gives the focus back.
const openers = new WeakMap<HTMLDialogElement, Element | null>();
HTMLDialogElement.prototype.showModal = function () {
  openers.set(this, document.activeElement);
  this.setAttribute("open", "");
  this.querySelector<HTMLElement>("button, input, select, textarea, a[href]")?.focus();
};
HTMLDialogElement.prototype.close = function () {
  if (!this.hasAttribute("open")) return;
  this.removeAttribute("open");
  const opener = openers.get(this);
  if (opener instanceof HTMLElement && opener.isConnected) opener.focus();
};
window.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  // As in a browser, the page's own handlers see the key first.
  queueMicrotask(() => {
    const top = [...document.querySelectorAll("dialog[open]")].at(-1);
    if (!e.defaultPrevented) top?.dispatchEvent(new Event("cancel", { cancelable: true }));
  });
});

beforeEach(() => setViewport("wide"));

afterEach(() => {
  cleanup();
  window.localStorage.clear();
  window.sessionStorage.clear();
  // The theme lives on <html>, outside the rendered tree.
  document.documentElement.removeAttribute("data-theme");
});
