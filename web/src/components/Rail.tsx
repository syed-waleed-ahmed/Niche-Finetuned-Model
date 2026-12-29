import { useMemo, useState, type KeyboardEvent, type Ref } from "react";

import { SHORTCUT_KEYS } from "../hooks/useShortcuts";
import { DOCS_URL, GITHUB_URL } from "../links";
import { runningAnswer, type Chat } from "../state/chat";
import { groupChats, searchChats } from "../state/chatList";
import { THEME_LABELS, nextTheme, type ThemePreference } from "../state/theme";
import { ChatRow, type ChatRowActions } from "./ChatRow";
import { ExternalLink } from "./ExternalLink";
import {
  CloseIcon,
  KeyboardIcon,
  Logo,
  MonitorIcon,
  MoonIcon,
  PlusIcon,
  RailIcon,
  SearchIcon,
  SlidersIcon,
  SunIcon,
} from "./Icons";
import { Keys } from "./Keys";

interface Props {
  chats: Chat[];
  activeId: string | null;
  /** False when this browser does not store chats. */
  saving: boolean;
  actions: ChatRowActions;
  onNewChat: () => void;
  onSettings: () => void;
  onShortcuts: () => void;
  onClose: () => void;
  closeLabel: string;
  apiDocsUrl: string;
  theme: ThemePreference;
  onTheme: (theme: ThemePreference) => void;
  searchRef?: Ref<HTMLInputElement>;
}

const THEME_ICONS = { system: MonitorIcon, light: SunIcon, dark: MoonIcon } as const;

/** Move the focus between the rows of the list; false when there is no further row. */
function focusRow(list: HTMLElement | null, from: Element | null, step: 1 | -1): boolean {
  const rows = [...(list?.querySelectorAll<HTMLElement>(".chat-row__open") ?? [])];
  const at = from ? rows.findIndex((row) => row === from) : -1;
  const next = rows[at + step];
  next?.focus();
  return Boolean(next);
}

/** The chat list with its search, and the page's own actions. */
export function Rail({
  chats,
  activeId,
  saving,
  actions,
  onNewChat,
  onSettings,
  onShortcuts,
  onClose,
  closeLabel,
  apiDocsUrl,
  theme,
  onTheme,
  searchRef,
}: Props) {
  const [query, setQuery] = useState("");
  const [list, setList] = useState<HTMLElement | null>(null);
  const searching = query.trim() !== "";
  const hits = useMemo(() => searchChats(chats, query), [chats, query]);
  // Grouping by "today" is worth redoing only when the list changes, not every minute.
  const groups = useMemo(() => groupChats(chats, new Date()), [chats]);
  const ThemeIcon = THEME_ICONS[theme];

  const onSearchKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Escape" && query) {
      e.preventDefault();
      e.stopPropagation();
      setQuery("");
    } else if (e.key === "ArrowDown") {
      if (focusRow(list, null, 1)) e.preventDefault();
    } else if (e.key === "Enter" && hits[0]) {
      e.preventDefault();
      actions.onOpen(hits[0].chat.id);
    }
  };

  const onListKey = (e: KeyboardEvent<HTMLElement>) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    if (!(e.target instanceof Element) || !e.target.matches(".chat-row__open")) return;
    if (focusRow(list, e.target, e.key === "ArrowDown" ? 1 : -1)) e.preventDefault();
  };

  const row = (chat: Chat, excerpt: Parameters<typeof ChatRow>[0]["excerpt"] = null) => (
    <ChatRow
      key={chat.id}
      id={chat.id}
      title={chat.title}
      current={chat.id === activeId}
      running={runningAnswer(chat) !== null}
      excerpt={excerpt}
      actions={actions}
    />
  );

  return (
    <div className="rail">
      <div className="rail__brand">
        <Logo />
        <span className="rail__name">FastAPI Assistant</span>
        <button
          type="button"
          className="btn btn--icon btn--quiet rail__close"
          onClick={onClose}
          aria-label={closeLabel}
          title={closeLabel}
        >
          {closeLabel === "Close" ? <CloseIcon size={18} /> : <RailIcon size={18} />}
        </button>
      </div>

      <div className="rail__top">
        <button type="button" className="btn rail__new" onClick={onNewChat}>
          <PlusIcon />
          New chat
          <Keys keys={SHORTCUT_KEYS.newChat} />
        </button>
        <div className="search">
          <SearchIcon />
          <input
            ref={searchRef}
            type="search"
            className="input search__input"
            placeholder="Search chats"
            aria-label="Search chats"
            autoComplete="off"
            spellCheck={false}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={onSearchKey}
          />
          {query ? (
            <button
              type="button"
              className="btn btn--icon btn--quiet search__clear"
              aria-label="Clear search"
              onClick={() => setQuery("")}
            >
              <CloseIcon size={14} />
            </button>
          ) : (
            <Keys keys={SHORTCUT_KEYS.search} />
          )}
        </div>
      </div>

      <nav className="rail__list" aria-label="Chats" ref={setList} onKeyDown={onListKey}>
        {searching ? (
          <section>
            <h2 className="rail__group" role="status">
              {hits.length === 0 ? "No chats found" : `${hits.length} found`}
            </h2>
            <ul>{hits.map(({ chat, excerpt }) => row(chat, excerpt))}</ul>
          </section>
        ) : groups.length ? (
          groups.map((group) => (
            <section key={group.label} aria-label={group.label}>
              <h2 className="rail__group">{group.label}</h2>
              <ul>{group.chats.map((chat) => row(chat))}</ul>
            </section>
          ))
        ) : (
          <p className="rail__empty">Your chats will be listed here.</p>
        )}
      </nav>

      <div className="rail__foot">
        <p className={`rail__note ${saving ? "" : "rail__note--warn"}`}>
          {saving
            ? "Your chats are saved in this browser, not in an account."
            : "This browser does not store chats. They are lost when the page closes."}
        </p>
        <nav className="rail__links" aria-label="Project links">
          <ExternalLink href={DOCS_URL}>Docs</ExternalLink>
          <ExternalLink href={GITHUB_URL}>GitHub</ExternalLink>
          <ExternalLink href={apiDocsUrl}>API reference</ExternalLink>
        </nav>
        <div className="rail__actions">
          <button type="button" className="btn btn--quiet rail__settings" onClick={onSettings}>
            <SlidersIcon />
            Settings
          </button>
          <button
            type="button"
            className="btn btn--icon btn--quiet"
            onClick={() => onTheme(nextTheme(theme))}
            aria-label={`Theme: ${THEME_LABELS[theme]}`}
            title={`Theme: ${THEME_LABELS[theme]}. Switch to ${THEME_LABELS[nextTheme(theme)]}.`}
          >
            <ThemeIcon />
          </button>
          <button
            type="button"
            className="btn btn--icon btn--quiet rail__shortcuts"
            onClick={onShortcuts}
            aria-label="Keyboard shortcuts"
            title="Keyboard shortcuts (?)"
          >
            <KeyboardIcon size={18} />
          </button>
        </div>
      </div>
    </div>
  );
}
