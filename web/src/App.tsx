import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { AnswerView } from "./components/AnswerView";
import type { ChatRowActions } from "./components/ChatRow";
import { Composer } from "./components/Composer";
import { ConfirmDialog } from "./components/ConfirmDialog";
import { Dialog } from "./components/Dialog";
import { EmptyState } from "./components/EmptyState";
import { Inspector } from "./components/Inspector";
import { Question } from "./components/Question";
import { Rail } from "./components/Rail";
import { SettingsDialog, type SettingsTab } from "./components/SettingsDialog";
import { API_KEY_FIELD, BASE_URL_FIELD } from "./components/SettingsSections";
import { ShortcutsDialog } from "./components/ShortcutsDialog";
import { Toast, type ToastMessage } from "./components/Toast";
import { TopBar } from "./components/TopBar";
import { Transcript } from "./components/Transcript";
import type { SnippetInput } from "./api/snippets";
import { useAnnouncement } from "./hooks/useAnnouncement";
import { useChats } from "./hooks/useChats";
import { useHealth } from "./hooks/useHealth";
import { COMPACT_QUERY, NARROW_QUERY, useMediaQuery } from "./hooks/useMediaQuery";
import { useOnline } from "./hooks/useOnline";
import { useSettings } from "./hooks/useSettings";
import { useShortcuts } from "./hooks/useShortcuts";
import { useTheme } from "./hooks/useTheme";
import { accessMode } from "./state/access";
import {
  historyFrom,
  lastExchange,
  runningAnswer,
  shownAnswer,
  type Answer,
} from "./state/chat";
import { downloadChat } from "./state/export";
import { loadRailOpen, saveRailOpen } from "./state/layout";
import { nextTokenLimit, type FailureContext, type NextStep } from "./state/outcome";
import { answerSettings } from "./state/settings";

type OpenDialog =
  | { kind: "settings"; tab: SettingsTab; focusId?: string | undefined }
  | { kind: "shortcuts" }
  | { kind: "delete-all" }
  | null;

/** Focus a text field, except where that would open an on-screen keyboard unasked. */
function focusField(el: HTMLElement | null) {
  if (window.matchMedia?.("(hover: none) and (pointer: coarse)").matches) return;
  el?.focus();
}

export function App() {
  const [settings, updateSettings] = useSettings();
  const [theme, setTheme] = useTheme();
  const online = useOnline();
  const narrow = useMediaQuery(NARROW_QUERY);
  const compact = useMediaQuery(COMPACT_QUERY);
  const clientConfig = useMemo(
    () => ({ baseUrl: settings.baseUrl, apiKey: settings.apiKey }),
    [settings.baseUrl, settings.apiKey],
  );
  const health = useHealth(clientConfig);
  const chats = useChats(settings);
  const { active } = chats;

  const [draft, setDraft] = useState("");
  const [editing, setEditing] = useState(false);
  const [dialog, setDialog] = useState<OpenDialog>(null);
  const [toast, setToast] = useState<ToastMessage | null>(null);
  const [railOpen, setRailOpen] = useState(() => loadRailOpen());
  const [railDrawer, setRailDrawer] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  /** Null follows the latest answer. */
  const [inspectedId, setInspectedId] = useState<string | null>(null);
  const [searchRequested, setSearchRequested] = useState(false);
  const composer = useRef<HTMLTextAreaElement>(null);
  const search = useRef<HTMLInputElement>(null);

  const access = accessMode(health.health);
  // Ask for a key before the first request instead of letting it fail with a 401.
  const needsKey = access === "key" && !settings.apiKey;
  const apiUrl = settings.baseUrl || window.location.origin;
  const apiDocsUrl = `${apiUrl}/docs`;
  const failureContext: FailureContext = {
    online,
    hasKey: settings.apiKey !== "",
    baseUrl: settings.baseUrl,
  };

  const running = runningAnswer(active);
  const last = lastExchange(active);
  const railVisible = narrow ? railDrawer : railOpen;
  const announcement = useAnnouncement(last ? shownAnswer(last) : null);

  const openSettings = (tab: SettingsTab, focusId?: string) =>
    setDialog({ kind: "settings", tab, focusId });
  const closeDialog = useCallback(() => setDialog(null), []);
  const closeToast = useCallback(() => setToast(null), []);

  const setRail = (open: boolean) => {
    if (narrow) setRailDrawer(open);
    else {
      setRailOpen(open);
      saveRailOpen(open);
    }
  };

  // Another chat starts without the leftovers of the one before it.
  const activeId = active?.id ?? null;
  useEffect(() => {
    setEditing(false);
    setInspectedId(null);
    // The control that was used may be gone with the chat it belonged to.
    if (document.activeElement === document.body) focusField(composer.current);
  }, [activeId]);
  // A drawer belongs to its screen size.
  useEffect(() => setRailDrawer(false), [narrow]);

  // The search field may appear only after the list is opened.
  useEffect(() => {
    if (!searchRequested || !railVisible) return;
    search.current?.focus();
    search.current?.select();
    setSearchRequested(false);
  }, [searchRequested, railVisible]);

  const { open, rename, remove, restore } = chats;
  const newChat = useCallback(() => {
    open(null);
    setRailDrawer(false);
    focusField(composer.current);
  }, [open]);

  const chatsRef = useRef(chats.chats);
  chatsRef.current = chats.chats;
  const rowActions = useMemo<ChatRowActions>(
    () => ({
      onOpen: (id) => {
        open(id);
        setRailDrawer(false);
      },
      onRename: rename,
      onDownload: (id) => {
        const chat = chatsRef.current.find((c) => c.id === id);
        if (chat) downloadChat(chat);
      },
      onDelete: (id) => {
        const wasOpen = id === activeIdRef.current;
        const chat = remove(id);
        if (!chat) return;
        setToast({
          id: Date.now(),
          text: "Chat deleted",
          action: {
            label: "Undo",
            run: () => {
              restore(chat);
              if (wasOpen) open(chat.id);
            },
          },
        });
      },
    }),
    [open, rename, remove, restore],
  );
  const activeIdRef = useRef(activeId);
  activeIdRef.current = activeId;

  const send = (question: string) => {
    if (needsKey) {
      // Keep the question and point at the missing key; nothing is sent.
      setDraft(question);
      openSettings("access", API_KEY_FIELD);
      return;
    }
    setDraft("");
    setEditing(false);
    setInspectedId(null);
    chats.ask(question);
    focusField(composer.current);
  };

  const onStep = (step: NextStep, answer: Answer) => {
    switch (step) {
      case "retry":
        return chats.retry();
      case "key":
        return openSettings("access", API_KEY_FIELD);
      case "connection":
        return openSettings("access", BASE_URL_FIELD);
      case "edit":
        return setEditing(true);
      case "raise-limit": {
        const maxNewTokens = nextTokenLimit(answer.settings?.maxNewTokens ?? settings.maxNewTokens);
        updateSettings({ maxNewTokens });
        return chats.retry({ maxNewTokens });
      }
    }
  };

  useShortcuts({
    search: () => {
      setRail(true);
      setSearchRequested(true);
    },
    newChat,
    help: () => setDialog({ kind: "shortcuts" }),
    escape: () => {
      if (running) chats.stop();
      else if (toast) setToast(null);
      else if (inspectorOpen) setInspectorOpen(false);
    },
  });

  // The details panel shows the answer it was opened on, or else the latest one.
  const shown = active?.exchanges.map(shownAnswer) ?? [];
  const inspectedAt = shown.findIndex((a) => a.id === inspectedId);
  const inspectedIndex = inspectedAt === -1 ? shown.length - 1 : inspectedAt;
  const inspected = shown[inspectedIndex] ?? null;
  const snippet: SnippetInput = {
    ...(inspected?.settings ?? answerSettings(settings)),
    baseUrl: apiUrl,
    question: inspected?.question ?? draft,
    ...(inspected ? { history: historyFrom(active?.exchanges.slice(0, inspectedIndex) ?? []) } : {}),
  };

  const rail = (
    <Rail
      chats={chats.chats}
      activeId={activeId}
      saving={chats.saving}
      actions={rowActions}
      onNewChat={newChat}
      onSettings={() => openSettings("answers")}
      onShortcuts={() => setDialog({ kind: "shortcuts" })}
      onClose={() => setRail(false)}
      closeLabel={narrow ? "Close" : "Hide chats"}
      apiDocsUrl={apiDocsUrl}
      theme={theme}
      onTheme={setTheme}
      searchRef={search}
    />
  );
  // Everything outside an open modal drawer is out of reach, so "Undo" goes inside it.
  const railInDrawer = narrow && railDrawer;
  const toastView = toast ? <Toast message={toast} onClose={closeToast} /> : null;
  const inspector = (
    <Inspector
      answer={inspected}
      named={shown.length > 1}
      snippet={snippet}
      access={access}
      onClose={() => setInspectorOpen(false)}
    />
  );

  return (
    <div className="app">
      {!narrow && railOpen ? <aside className="app__rail">{rail}</aside> : null}
      <div className="app__main">
        <TopBar
          key={activeId ?? "new"}
          chat={active}
          actions={rowActions}
          health={health}
          onService={() => openSettings("service")}
          onShowRail={railVisible && !narrow ? null : () => setRail(true)}
          onNewChat={newChat}
          inspectorOpen={inspectorOpen}
          onInspector={() => setInspectorOpen((v) => !v)}
        />
        <main className="chat" aria-label="Chat">
          <Transcript
            key={activeId ?? "new"}
            chat={active}
            empty={
              <EmptyState
                health={health}
                access={access}
                needsKey={needsKey}
                onAsk={send}
                onAddKey={() => openSettings("access", API_KEY_FIELD)}
              />
            }
          >
            {active?.exchanges.map((exchange) => {
              const answer = shownAnswer(exchange);
              const isLast = exchange === last;
              const isEdited = isLast && editing && !running;
              return (
                <section key={exchange.id} className="exchange">
                  <Question
                    key={answer.question}
                    text={answer.question}
                    editing={isEdited}
                    onEdit={isLast && !running ? () => setEditing(true) : null}
                    onCancel={() => setEditing(false)}
                    onSend={(question) => {
                      setEditing(false);
                      chats.editLast(question);
                    }}
                  />
                  <AnswerView
                    exchange={exchange}
                    answer={answer}
                    // While its question is edited, the form is the way to ask again.
                    last={isLast && !isEdited}
                    retry={chats.retries[active.id] ?? null}
                    modelLoaded={health.health?.model_loaded ?? null}
                    context={failureContext}
                    onStep={onStep}
                    onRegenerate={chats.regenerate}
                    onShow={chats.show}
                    onRate={chats.rate}
                    inspected={inspectorOpen && answer === inspected}
                    onInspect={(id) => {
                      const same = inspectorOpen && id === inspected?.id;
                      setInspectedId(id);
                      setInspectorOpen(!same);
                    }}
                  />
                </section>
              );
            })}
          </Transcript>
          <div className="dock">
            {online ? null : (
              <p className="dock__note" role="status">
                You are offline. Saved chats can be read; new answers need a connection.
              </p>
            )}
            {needsKey && active ? (
              <div className="dock__note">
                This server needs an API key to answer.
                <button
                  type="button"
                  className="btn btn--sm"
                  onClick={() => openSettings("access", API_KEY_FIELD)}
                >
                  Enter API key
                </button>
              </div>
            ) : null}
            <Composer
              field={composer}
              draft={draft}
              onDraft={setDraft}
              onSend={send}
              onStop={chats.stop}
              busy={running !== null}
              settings={settings}
              onSettings={() => openSettings("answers")}
            />
          </div>
        </main>
      </div>
      {inspectorOpen && !compact ? (
        <aside className="app__inspector" aria-label="Answer details">
          {inspector}
        </aside>
      ) : null}

      {railInDrawer ? (
        <Dialog title="Chats" placement="left" bare onClose={() => setRailDrawer(false)}>
          {rail}
          {toastView}
        </Dialog>
      ) : null}
      {inspectorOpen && compact ? (
        <Dialog title="Answer details" placement="right" bare onClose={() => setInspectorOpen(false)}>
          {inspector}
        </Dialog>
      ) : null}
      {dialog?.kind === "settings" ? (
        <SettingsDialog
          tab={dialog.tab}
          onTab={(tab) => setDialog({ kind: "settings", tab })}
          focusId={dialog.focusId}
          onClose={closeDialog}
          settings={settings}
          onSettings={updateSettings}
          theme={theme}
          onTheme={setTheme}
          access={access}
          health={health}
          apiUrl={apiUrl}
          lastMeta={chats.lastMeta}
          chatCount={chats.chats.length}
          saving={chats.saving}
          dropped={chats.dropped}
          onDeleteAll={() => setDialog({ kind: "delete-all" })}
        />
      ) : null}
      {dialog?.kind === "shortcuts" ? <ShortcutsDialog onClose={closeDialog} /> : null}
      {dialog?.kind === "delete-all" ? (
        <ConfirmDialog
          title="Delete all chats?"
          text={`${chats.chats.length === 1 ? "The only chat is" : `All ${chats.chats.length} chats are`} deleted from this browser. This cannot be undone.`}
          confirmLabel="Delete all"
          onConfirm={() => {
            chats.removeAll();
            setToast(null);
          }}
          onClose={closeDialog}
        />
      ) : null}
      {railInDrawer ? null : toastView}
      <div className="visually-hidden" aria-live="polite" aria-atomic="true">
        {announcement}
      </div>
    </div>
  );
}
