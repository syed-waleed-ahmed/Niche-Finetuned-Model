import { useId, type KeyboardEvent, type ReactNode, type Ref } from "react";

import { DOCS_URL, GITHUB_URL } from "../links";
import { ExternalLink } from "./ExternalLink";
import { CloseIcon } from "./Icons";

export type Tab = "settings" | "status" | "code";

export const SIDE_PANEL_ID = "side-panel";

interface Props {
  tab: Tab;
  onTab: (tab: Tab) => void;
  apiDocsUrl: string;
  /** "drawer" below the narrow breakpoint: off-canvas, modal while open. */
  variant: "inline" | "drawer";
  open: boolean;
  onClose: () => void;
  closeRef: Ref<HTMLButtonElement>;
  /** The content of the selected tab. */
  children: ReactNode;
}

const TABS: { id: Tab; label: string }[] = [
  { id: "settings", label: "Settings" },
  { id: "status", label: "Status" },
  { id: "code", label: "Code" },
];

/** The frame around the tabs: a side panel, or a drawer on narrow screens. */
export function SidePanel({
  tab,
  onTab,
  apiDocsUrl,
  variant,
  open,
  onClose,
  closeRef,
  children,
}: Props) {
  const titleId = useId();
  const drawer = variant === "drawer";
  const hiddenDrawer = drawer && !open;

  // Arrow keys move between tabs (WAI-ARIA tabs pattern, automatic activation).
  const onTabKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const index = TABS.findIndex((t) => t.id === tab);
    const last = TABS.length - 1;
    const target =
      e.key === "ArrowRight"
        ? (index + 1) % TABS.length
        : e.key === "ArrowLeft"
          ? (index - 1 + TABS.length) % TABS.length
          : e.key === "Home"
            ? 0
            : e.key === "End"
              ? last
              : -1;
    const next = TABS[target];
    if (!next) return;
    e.preventDefault();
    onTab(next.id);
    document.getElementById(`tab-${next.id}`)?.focus();
  };

  return (
    <div
      id={SIDE_PANEL_ID}
      className={`side ${drawer ? "side--drawer" : ""} ${drawer && open ? "side--open" : ""}`}
      role={drawer ? (open ? "dialog" : undefined) : "complementary"}
      aria-modal={drawer && open ? true : undefined}
      aria-labelledby={hiddenDrawer ? undefined : titleId}
      aria-hidden={hiddenDrawer ? true : undefined}
      inert={hiddenDrawer}
    >
      {/* Inline, the title is for assistive technology only: the tabs say the rest. */}
      {drawer ? null : (
        <h2 className="visually-hidden" id={titleId}>
          Settings and tools
        </h2>
      )}
      {drawer ? (
        <div className="side__header">
          <h2 className="side__title" id={titleId}>
            Settings and tools
          </h2>
          <button
            ref={closeRef}
            type="button"
            className="btn btn--icon btn--ghost"
            onClick={onClose}
            aria-label="Close panel"
          >
            <CloseIcon size={18} />
          </button>
        </div>
      ) : null}
      <div className="tabs" role="tablist" aria-label="Panel sections" onKeyDown={onTabKeyDown}>
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            id={`tab-${t.id}`}
            aria-selected={tab === t.id}
            aria-controls={`panel-${t.id}`}
            tabIndex={tab === t.id ? 0 : -1}
            className="tab"
            onClick={() => onTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </div>
      <div className="panel" role="tabpanel" id={`panel-${tab}`} aria-labelledby={`tab-${tab}`}>
        {children}
      </div>
      {drawer ? (
        <nav className="side__links" aria-label="Project links">
          <ExternalLink href={DOCS_URL}>Docs</ExternalLink>
          <ExternalLink href={GITHUB_URL}>GitHub</ExternalLink>
          <ExternalLink href={apiDocsUrl}>API docs</ExternalLink>
        </nav>
      ) : null}
    </div>
  );
}
