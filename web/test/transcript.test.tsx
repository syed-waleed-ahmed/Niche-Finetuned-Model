import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { Transcript } from "../src/components/Transcript";
import type { Chat } from "../src/state/chat";
import { answered, chatOf } from "./helpers";

// jsdom does no layout: give every element a scrollable height and a writable scrollTop,
// and let the test say when the content has grown.
const CLIENT_HEIGHT = 300;
const tops = new WeakMap<Element, number>();
let scrollHeight = 900;
let resized: () => void = () => undefined;

beforeEach(() => {
  scrollHeight = 900;
  Object.defineProperty(HTMLElement.prototype, "scrollHeight", { configurable: true, get: () => scrollHeight });
  Object.defineProperty(HTMLElement.prototype, "clientHeight", { configurable: true, get: () => CLIENT_HEIGHT });
  Object.defineProperty(HTMLElement.prototype, "scrollTop", {
    configurable: true,
    get(this: Element) {
      return tops.get(this) ?? 0;
    },
    set(this: Element, value: number) {
      tops.set(this, Math.max(0, Math.min(value, scrollHeight - CLIENT_HEIGHT)));
    },
  });
  vi.stubGlobal(
    "ResizeObserver",
    class {
      constructor(callback: () => void) {
        resized = callback;
      }
      observe() {}
      disconnect() {}
    },
  );
});

afterEach(() => {
  vi.unstubAllGlobals();
  for (const prop of ["scrollHeight", "clientHeight", "scrollTop"]) {
    Reflect.deleteProperty(HTMLElement.prototype, prop);
  }
});

const view = (chat: Chat | null) => (
  <Transcript chat={chat} empty={<p>Empty</p>}>
    <p>content</p>
  </Transcript>
);
const chat = (questions: number) =>
  chatOf("c", Array.from({ length: questions }, (_, i) => answered(`q${i}`, "a")));

function scroller(container: HTMLElement): HTMLElement {
  const el = container.querySelector<HTMLElement>(".transcript__scroller");
  if (!el) throw new Error("no scroller");
  return el;
}

function grow(by: number) {
  scrollHeight += by;
  act(() => resized());
}

function scrollTo(el: HTMLElement, top: number) {
  el.scrollTop = top;
  fireEvent.scroll(el);
}

describe("Transcript scrolling", () => {
  it("shows a new chat from its top", () => {
    const { container } = render(view(null));
    expect(scroller(container).scrollTop).toBe(0);
    expect(screen.getByText("Empty")).toBeInTheDocument();
  });

  it("opens a chat at its end and follows the text as it grows", () => {
    const { container } = render(view(chat(1)));
    const el = scroller(container);
    expect(el.scrollTop).toBe(600);
    grow(200);
    expect(el.scrollTop).toBe(800);
    // The event for our own scrolling arrives after more text has come.
    scrollHeight += 100;
    fireEvent.scroll(el);
    act(() => resized());
    expect(el.scrollTop).toBe(900);
    expect(screen.queryByRole("button", { name: "Jump to latest" })).toBeNull();
  });

  it("leaves the reader where they scrolled to, and offers the way back", () => {
    const { container } = render(view(chat(1)));
    const el = scroller(container);
    scrollTo(el, 100);
    grow(200);
    expect(el.scrollTop).toBe(100);

    fireEvent.click(screen.getByRole("button", { name: "Jump to latest" }));
    expect(el.scrollTop).toBe(800);
    expect(screen.queryByRole("button", { name: "Jump to latest" })).toBeNull();
    grow(50);
    expect(el.scrollTop).toBe(850);
  });

  it("follows again once the reader is back at the end", () => {
    const { container } = render(view(chat(1)));
    const el = scroller(container);
    scrollTo(el, 100);
    scrollTo(el, 590);
    grow(200);
    expect(el.scrollTop).toBe(800);
  });

  it("goes to the end when a question is sent", () => {
    const { container, rerender } = render(view(chat(1)));
    const el = scroller(container);
    scrollTo(el, 100);
    rerender(view(chat(2)));
    expect(el.scrollTop).toBe(600);
  });
});
