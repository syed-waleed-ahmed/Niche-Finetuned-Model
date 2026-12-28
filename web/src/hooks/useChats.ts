import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";

import {
  ApiError,
  askChat,
  askNative,
  sendFeedback,
  type AnswerEvent,
  type ResponseMeta,
} from "../api/client";
import { chatRequest, generateRequest, type AnswerSettings } from "../api/requests";
import type { ChatMessage } from "../api/types";
import {
  chatsReducer,
  endUnfinished,
  historyFrom,
  lastExchange,
  newAnswer,
  newId,
  runningAnswer,
  shownAnswer,
  type Answer,
  type Chat,
  type ChatsState,
} from "../state/chat";
import {
  CHAT_KEY_PREFIX,
  forgetOldConversation,
  loadActiveChat,
  loadChats,
  parseChat,
  readOldConversation,
  removeChat,
  saveActiveChat,
  saveChat,
} from "../state/chatStorage";
import { answerSettings, type Settings } from "../state/settings";
import { safeSessionStorage, safeStorage } from "../state/storage";

export const MAX_ATTEMPTS = 3;
/** A model that is still loading asks to come back after 30 s; give it a few minutes. */
export const MAX_START_ATTEMPTS = 6;
/** Used by "Regenerate" when the temperature is 0, which would repeat the same text. */
export const REGENERATE_TEMPERATURE = 0.7;
const DEFAULT_RETRY_S = 5;
const MAX_RETRY_S = 60;
/** Client-side cap on the messages sent as history; the server trims further. */
const MAX_HISTORY_MESSAGES = 12;

export interface RetryState {
  untilMs: number;
  attempt: number;
  maxAttempts: number;
  status: number;
  errorType: string;
}

export type RateResult = { ok: true } | { ok: false; closed: boolean; message: string };

export interface Chats {
  chats: Chat[];
  active: Chat | null;
  /** Waiting times of requests that will be repeated, by chat. */
  retries: Record<string, RetryState>;
  /** Headers of the latest answer request, for the service details. */
  lastMeta: ResponseMeta | null;
  /** False when the browser refuses to store chats (blocked or full storage). */
  saving: boolean;
  /** How many old chats were deleted to make room, since the page opened. */
  dropped: number;
  ask: (question: string) => void;
  /** Ask the last question again as it is, for example after an error. */
  retry: (override?: Partial<AnswerSettings>) => void;
  /** Another version of the last answer. */
  regenerate: () => void;
  /** Ask the last question again with other words. */
  editLast: (question: string) => void;
  stop: () => void;
  show: (exchangeId: string, index: number) => void;
  rate: (answerId: string, rating: 1 | -1, comment: string) => Promise<RateResult>;
  open: (chatId: string | null) => void;
  rename: (chatId: string, title: string) => void;
  remove: (chatId: string) => Chat | null;
  restore: (chat: Chat) => void;
  removeAll: () => void;
}

function wait(ms: number, signal: AbortSignal): Promise<boolean> {
  return new Promise((resolve) => {
    if (signal.aborted) return resolve(false);
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve(true);
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      resolve(false);
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

function initialState(): ChatsState {
  const chats = loadChats(safeStorage());
  const old = readOldConversation(safeSessionStorage());
  if (old) return { chats: [old, ...chats], activeId: old.id };
  const saved = loadActiveChat(safeSessionStorage());
  return { chats, activeId: chats.some((c) => c.id === saved) ? saved : null };
}

/** All chats, the requests that write into them, and their storage. */
export function useChats(settings: Settings): Chats {
  const [state, dispatch] = useReducer(chatsReducer, null, initialState);
  const [retries, setRetries] = useState<Record<string, RetryState>>({});
  const [lastMeta, setLastMeta] = useState<ResponseMeta | null>(null);
  const [saving, setSaving] = useState(() => safeStorage() !== null);
  const [dropped, setDropped] = useState(0);
  /** One request per chat at most; other chats stay usable while one is answered. */
  const runs = useRef(new Map<string, AbortController>());
  const stateRef = useRef(state);
  stateRef.current = state;
  const settingsRef = useRef(settings);
  settingsRef.current = settings;

  useEffect(() => {
    const running = runs.current;
    return () => running.forEach((controller) => controller.abort());
  }, []);

  const active = useMemo(
    () => state.chats.find((c) => c.id === state.activeId) ?? null,
    [state.chats, state.activeId],
  );
  useEffect(() => saveActiveChat(state.activeId, safeSessionStorage()), [state.activeId]);

  // -- storage: each chat is written when it changes, but not for every token --------
  const saved = useRef<Map<string, Chat> | null>(null);
  saved.current ??= new Map(
    readOldConversation(safeSessionStorage()) ? [] : state.chats.map((c) => [c.id, c]),
  );

  const persist = useCallback((unfinishedToo: boolean) => {
    const known = saved.current;
    if (!known) return;
    const { chats } = stateRef.current;
    for (const id of [...known.keys()]) {
      if (!chats.some((c) => c.id === id)) {
        removeChat(id, safeStorage());
        known.delete(id);
      }
    }
    for (const chat of chats) {
      if (known.get(chat.id) === chat) continue;
      if (!unfinishedToo && known.has(chat.id) && runningAnswer(chat)) continue;
      const result = saveChat(chat, chats, safeStorage());
      known.set(chat.id, chat);
      setSaving(result.saved);
      if (result.saved) forgetOldConversation(safeSessionStorage());
      if (result.dropped.length) {
        result.dropped.forEach((id) => known.delete(id));
        setDropped((n) => n + result.dropped.length);
        dispatch({ type: "remove", chatIds: result.dropped });
      }
    }
  }, []);

  useEffect(() => persist(false), [state.chats, persist]);

  // A page that closes mid-answer keeps what has been written so far.
  useEffect(() => {
    const onHide = () => persist(true);
    window.addEventListener("pagehide", onHide);
    return () => window.removeEventListener("pagehide", onHide);
  }, [persist]);

  // Chats changed in another tab of this browser.
  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (!e.key?.startsWith(CHAT_KEY_PREFIX)) return;
      const id = e.key.slice(CHAT_KEY_PREFIX.length);
      if (runs.current.has(id)) return;
      const chat = parseChat(e.newValue);
      if (chat) {
        saved.current?.set(id, chat);
        dispatch({ type: "put", chat });
      } else if (e.newValue === null) {
        saved.current?.delete(id);
        dispatch({ type: "remove", chatIds: [id] });
      }
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);

  // -- requests ------------------------------------------------------------------------
  const run = useCallback(async (chatId: string, answer: Answer, history: ChatMessage[]) => {
    const sent = answer.settings;
    if (!sent) return;
    const { baseUrl, apiKey } = settingsRef.current;
    const config = { baseUrl, apiKey };
    const target = { chatId, answerId: answer.id };
    const controller = new AbortController();
    runs.current.set(chatId, controller);
    const setRetry = (retry: RetryState | null) =>
      setRetries(({ [chatId]: _, ...others }) => (retry ? { ...others, [chatId]: retry } : others));

    const request = (): AsyncGenerator<AnswerEvent> =>
      sent.mode === "generate"
        ? askNative(config, generateRequest(answer.question, sent), controller.signal)
        : askChat(
            config,
            chatRequest([...history, { role: "user", content: answer.question }], sent),
            controller.signal,
          );

    try {
      for (let attempt = 1; ; attempt++) {
        try {
          for await (const event of request()) {
            if (event.kind === "meta") {
              setLastMeta(event.meta);
              dispatch({ type: "meta", ...target, meta: event.meta });
            } else if (event.kind === "delta") {
              dispatch({ type: "delta", ...target, text: event.text, at: Date.now() });
            } else {
              dispatch({ ...event, type: "done", ...target, at: Date.now() });
            }
          }
          return;
        } catch (err) {
          if (controller.signal.aborted) {
            dispatch({ type: "stopped", ...target, at: Date.now() });
            return;
          }
          const failure = {
            message: err instanceof Error ? err.message : String(err),
            type: err instanceof ApiError ? err.errorType : "network_error",
            status: err instanceof ApiError ? err.status : 0,
          };
          const maxAttempts =
            failure.type === "model_not_ready" ? MAX_START_ATTEMPTS : MAX_ATTEMPTS;
          if (!(err instanceof ApiError && err.isRetryable) || attempt >= maxAttempts) {
            dispatch({ type: "failed", ...target, at: Date.now(), error: failure });
            return;
          }
          const seconds = Math.min(MAX_RETRY_S, Math.max(1, err.retryAfterS ?? DEFAULT_RETRY_S));
          setRetry({
            untilMs: Date.now() + seconds * 1000,
            attempt: attempt + 1,
            maxAttempts,
            status: err.status,
            errorType: err.errorType,
          });
          const proceed = await wait(seconds * 1000, controller.signal);
          setRetry(null);
          if (!proceed) {
            dispatch({ type: "stopped", ...target, at: Date.now() });
            return;
          }
          dispatch({ type: "attempt", ...target, at: Date.now() });
        }
      }
    } finally {
      // A chat that was deleted and asked again already has another run.
      if (runs.current.get(chatId) === controller) runs.current.delete(chatId);
      setRetry(null);
    }
  }, []);

  const ask = useCallback(
    (question: string) => {
      const text = question.trim();
      const { chats, activeId } = stateRef.current;
      const chat = chats.find((c) => c.id === activeId) ?? null;
      if (!text || (chat && runs.current.has(chat.id))) return;
      const at = Date.now();
      const chatId = chat?.id ?? newId();
      const answer = newAnswer(text, answerSettings(settingsRef.current), at);
      const history = historyFrom(chat?.exchanges ?? []).slice(-MAX_HISTORY_MESSAGES);
      dispatch({ type: "ask", chatId, exchangeId: newId(), answer, at });
      void run(chatId, answer, history);
    },
    [run],
  );

  /** Add a version to the last exchange of the chat on screen. */
  const askAgain = useCallback(
    (change: { question?: string; settings?: Partial<AnswerSettings>; resample?: boolean }) => {
      const { chats, activeId } = stateRef.current;
      const chat = chats.find((c) => c.id === activeId);
      const exchange = lastExchange(chat);
      if (!chat || !exchange || runs.current.has(chat.id)) return;
      const question = change.question?.trim() || shownAnswer(exchange).question;
      const current = { ...answerSettings(settingsRef.current), ...change.settings };
      const resampled = Boolean(change.resample) && current.temperature === 0;
      if (resampled) current.temperature = REGENERATE_TEMPERATURE;
      const at = Date.now();
      const answer = newAnswer(question, current, at, resampled);
      const history = historyFrom(chat.exchanges.slice(0, -1)).slice(-MAX_HISTORY_MESSAGES);
      dispatch({ type: "version", chatId: chat.id, exchangeId: exchange.id, answer, at });
      void run(chat.id, answer, history);
    },
    [run],
  );

  const retry = useCallback(
    (override?: Partial<AnswerSettings>) => askAgain(override ? { settings: override } : {}),
    [askAgain],
  );
  const regenerate = useCallback(() => askAgain({ resample: true }), [askAgain]);
  const editLast = useCallback((question: string) => askAgain({ question }), [askAgain]);

  const stop = useCallback(() => {
    const { activeId } = stateRef.current;
    if (activeId) runs.current.get(activeId)?.abort();
  }, []);

  const show = useCallback((exchangeId: string, index: number) => {
    const { activeId } = stateRef.current;
    if (activeId) dispatch({ type: "show", chatId: activeId, exchangeId, index });
  }, []);

  const rate = useCallback(
    async (answerId: string, rating: 1 | -1, comment: string): Promise<RateResult> => {
      const chat = stateRef.current.chats.find((c) =>
        c.exchanges.some((x) => x.versions.some((v) => v.id === answerId)),
      );
      const requestId = chat?.exchanges
        .flatMap((x) => x.versions)
        .find((v) => v.id === answerId)?.requestId;
      if (!chat || !requestId) return { ok: false, closed: true, message: "no request id" };
      const { baseUrl, apiKey } = settingsRef.current;
      const text = comment.trim();
      try {
        await sendFeedback(
          { baseUrl, apiKey },
          { request_id: requestId, rating, ...(text ? { comment: text } : {}) },
        );
        dispatch({ type: "rated", chatId: chat.id, answerId, rating });
        return { ok: true };
      } catch (err) {
        const closed = err instanceof ApiError && err.status === 404;
        if (closed) dispatch({ type: "rated", chatId: chat.id, answerId, rating: "closed" });
        return { ok: false, closed, message: err instanceof Error ? err.message : String(err) };
      }
    },
    [],
  );

  const open = useCallback((chatId: string | null) => dispatch({ type: "open", chatId }), []);
  const rename = useCallback(
    (chatId: string, title: string) => dispatch({ type: "rename", chatId, title }),
    [],
  );
  const remove = useCallback((chatId: string) => {
    const chat = stateRef.current.chats.find((c) => c.id === chatId) ?? null;
    runs.current.get(chatId)?.abort();
    dispatch({ type: "remove", chatIds: [chatId] });
    return chat && endUnfinished(chat);
  }, []);
  const restore = useCallback((chat: Chat) => dispatch({ type: "put", chat }), []);
  const removeAll = useCallback(() => {
    runs.current.forEach((controller) => controller.abort());
    dispatch({ type: "remove", chatIds: stateRef.current.chats.map((c) => c.id) });
  }, []);

  return {
    chats: state.chats,
    active,
    retries,
    lastMeta,
    saving,
    dropped,
    ask,
    retry,
    regenerate,
    editLast,
    stop,
    show,
    rate,
    open,
    rename,
    remove,
    restore,
    removeAll,
  };
}
