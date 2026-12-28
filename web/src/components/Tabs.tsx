import type { KeyboardEvent, ReactNode } from "react";

interface Props<Id extends string> {
  label: string;
  /** Distinguishes the element ids of several tab sets on one page. */
  name: string;
  tabs: readonly { id: Id; label: string }[];
  selected: Id;
  onSelect: (id: Id) => void;
  className?: string;
}

export const tabId = (name: string, id: string) => `${name}-tab-${id}`;
const panelId = (name: string, id: string) => `${name}-panel-${id}`;

/** A row or column of tabs; the arrow keys move and select (WAI-ARIA tabs pattern). */
export function Tabs<Id extends string>({ label, name, tabs, selected, onSelect, className = "" }: Props<Id>) {
  const onKeyDown = (e: KeyboardEvent) => {
    const at = tabs.findIndex((t) => t.id === selected);
    const next =
      e.key === "ArrowRight" || e.key === "ArrowDown"
        ? (at + 1) % tabs.length
        : e.key === "ArrowLeft" || e.key === "ArrowUp"
          ? (at - 1 + tabs.length) % tabs.length
          : e.key === "Home"
            ? 0
            : e.key === "End"
              ? tabs.length - 1
              : -1;
    const tab = tabs[next];
    if (!tab) return;
    e.preventDefault();
    onSelect(tab.id);
    document.getElementById(tabId(name, tab.id))?.focus();
  };

  return (
    <div className={`tabs ${className}`} role="tablist" aria-label={label} onKeyDown={onKeyDown}>
      {tabs.map((t) => (
        <button
          key={t.id}
          type="button"
          role="tab"
          id={tabId(name, t.id)}
          aria-selected={t.id === selected}
          aria-controls={panelId(name, t.id)}
          tabIndex={t.id === selected ? 0 : -1}
          className="tab"
          onClick={() => onSelect(t.id)}
        >
          {t.label}
        </button>
      ))}
    </div>
  );
}

export function TabPanel({
  name,
  id,
  className = "",
  children,
}: {
  name: string;
  id: string;
  className?: string;
  children: ReactNode;
}) {
  return (
    <div role="tabpanel" id={panelId(name, id)} aria-labelledby={tabId(name, id)} tabIndex={0} className={className}>
      {children}
    </div>
  );
}
