import {
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type ReactNode,
  type RefObject,
} from "react";

import { MoreIcon } from "./Icons";

interface MenuItem {
  label: string;
  icon: ReactNode;
  onSelect: () => void;
  danger?: boolean;
  disabled?: boolean;
}

interface Props {
  label: string;
  items: MenuItem[];
  className?: string;
  /** For a caller that has to move the focus to the button. */
  buttonRef?: RefObject<HTMLButtonElement | null>;
}

const GAP = 4;

/** A button with a menu of actions (WAI-ARIA menu button pattern). */
export function Menu({ label, items, className = "", buttonRef }: Props) {
  const [open, setOpen] = useState(false);
  const ownRef = useRef<HTMLButtonElement>(null);
  const button = buttonRef ?? ownRef;
  const list = useRef<HTMLDivElement>(null);
  const listId = useId();

  // Fixed to the viewport, so that a scrolling list does not cut it off.
  useLayoutEffect(() => {
    const el = list.current;
    const anchor = button.current?.getBoundingClientRect();
    if (!open || !el || !anchor) return;
    const below = anchor.bottom + GAP;
    const fits = below + el.offsetHeight <= window.innerHeight - GAP;
    el.style.top = `${fits ? below : Math.max(GAP, anchor.top - GAP - el.offsetHeight)}px`;
    el.style.left = `${Math.max(GAP, Math.min(anchor.right - el.offsetWidth, window.innerWidth - GAP - el.offsetWidth))}px`;
    el.querySelector<HTMLElement>("[role=menuitem]:not(:disabled)")?.focus();
  }, [open, button]);

  useEffect(() => {
    if (!open) return;
    const close = (e: Event) => {
      const inside = e.target instanceof Node && (list.current?.contains(e.target) || button.current?.contains(e.target));
      if (!inside) setOpen(false);
    };
    document.addEventListener("pointerdown", close);
    window.addEventListener("resize", close);
    document.addEventListener("scroll", close, true);
    return () => {
      document.removeEventListener("pointerdown", close);
      window.removeEventListener("resize", close);
      document.removeEventListener("scroll", close, true);
    };
  }, [open, button]);

  const close = () => {
    setOpen(false);
    button.current?.focus();
  };

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key === "Tab") {
      setOpen(false);
      return;
    }
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      close();
      return;
    }
    const entries = [...(list.current?.querySelectorAll<HTMLElement>("[role=menuitem]:not(:disabled)") ?? [])];
    const at = entries.indexOf(document.activeElement as HTMLElement);
    const next =
      e.key === "ArrowDown"
        ? (at + 1) % entries.length
        : e.key === "ArrowUp"
          ? (at - 1 + entries.length) % entries.length
          : e.key === "Home"
            ? 0
            : e.key === "End"
              ? entries.length - 1
              : -1;
    if (next === -1) return;
    e.preventDefault();
    entries[next]?.focus();
  };

  return (
    <div className={`menu ${className}`} data-open={open || undefined}>
      <button
        ref={button}
        type="button"
        className="btn btn--icon btn--quiet menu__button"
        aria-label={label}
        title="More actions"
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={open ? listId : undefined}
        onClick={() => setOpen((v) => !v)}
      >
        <MoreIcon size={16} />
      </button>
      {open ? (
        <div ref={list} id={listId} role="menu" aria-label={label} className="menu__list" onKeyDown={onKeyDown}>
          {items.map((item) => (
            <button
              key={item.label}
              type="button"
              role="menuitem"
              tabIndex={-1}
              className={`menu__item ${item.danger ? "menu__item--danger" : ""}`}
              disabled={item.disabled}
              onClick={() => {
                // Focus first: an action that opens a dialog must find where to return to.
                close();
                item.onSelect();
              }}
            >
              {item.icon}
              {item.label}
            </button>
          ))}
        </div>
      ) : null}
    </div>
  );
}
