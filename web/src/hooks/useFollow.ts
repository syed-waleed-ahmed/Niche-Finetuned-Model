import { useCallback, useEffect, useRef, useState, type RefObject } from "react";

/** How far from the end still counts as "at the end", in pixels. */
const SLACK = 48;

interface Follow {
  /** The scrolling element; its first child holds the content. */
  scroller: RefObject<HTMLDivElement | null>;
  atEnd: boolean;
  onScroll: () => void;
  jumpToEnd: () => void;
}

/**
 * Keep a growing transcript scrolled to its end for as long as the reader is there.
 * Scrolling up stops it. A new value of `resetKey` (a question was sent) starts it again.
 */
export function useFollow(resetKey: string): Follow {
  const scroller = useRef<HTMLDivElement>(null);
  const following = useRef(true);
  const lastTop = useRef(0);
  const [atEnd, setAtEnd] = useState(true);

  const jumpToEnd = useCallback(() => {
    following.current = true;
    setAtEnd(true);
    const el = scroller.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
    lastTop.current = el.scrollTop;
  }, []);

  useEffect(() => jumpToEnd(), [jumpToEnd, resetKey]);

  // The content also grows without a state change here (the Markdown renderer loads on
  // demand, the composer resizes the viewport), so watch the size and not the text.
  useEffect(() => {
    const el = scroller.current;
    const content = el?.firstElementChild;
    if (!el || !content || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => {
      if (following.current) jumpToEnd();
      else setAtEnd(distanceFromEnd(el) < SLACK);
    });
    observer.observe(content);
    observer.observe(el);
    return () => observer.disconnect();
  }, [jumpToEnd]);

  const onScroll = useCallback(() => {
    const el = scroller.current;
    if (!el) return;
    // Only a move upwards is the reader's: the event for our own scrolling arrives late,
    // when more text may already have moved the end further away.
    const movedUp = el.scrollTop < lastTop.current;
    lastTop.current = el.scrollTop;
    if (distanceFromEnd(el) < SLACK) following.current = true;
    else if (movedUp) following.current = false;
    setAtEnd(following.current);
  }, []);

  return { scroller, atEnd, onScroll, jumpToEnd };
}

function distanceFromEnd(el: HTMLElement): number {
  return el.scrollHeight - el.scrollTop - el.clientHeight;
}
