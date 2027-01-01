/**
 * What to tell the reader about an answer that did not end normally, and what they can
 * do about it. Pure functions: the components only draw the result.
 */

import { LIMITS } from "./settings";
import type { Answer, Failure } from "./chat";

export type NextStep = "retry" | "key" | "edit" | "connection" | "raise-limit";

export interface Outcome {
  tone: "danger" | "warn" | "neutral";
  /** Empty when the text says it all. */
  title: string;
  text: string;
  steps: NextStep[];
}

export interface FailureContext {
  online: boolean;
  hasKey: boolean;
  /** The address from the settings; "" means the host of this page. */
  baseUrl: string;
}

const FAILURES: Record<string, Omit<Outcome, "tone">> = {
  model_not_ready: {
    title: "The model is still starting",
    text: "Loading the model takes tens of seconds after the server has been idle. Try again in a moment.",
    steps: ["retry"],
  },
  store_unavailable: {
    title: "The server cannot reach its database",
    text: "It cannot check keys or accept questions until the database is back. Try again in a moment.",
    steps: ["retry"],
  },
  monthly_limit: {
    title: "The demo has used up its computing time for this month",
    text: "It runs inside a free allowance, which starts again with the next month. Answers that are in the cache still work, such as those to the example questions.",
    steps: [],
  },
  incomplete_stream: {
    title: "The connection closed before the answer was complete",
    text: "The text above is only a part of the answer.",
    steps: ["retry"],
  },
  upstream_timeout: {
    title: "The model server did not answer in time",
    text: "It may be starting or overloaded. Try again in a moment.",
    steps: ["retry"],
  },
  upstream_unavailable: {
    title: "The model server cannot be reached",
    text: "The site is up, but the server behind it did not respond. Try again in a moment.",
    steps: ["retry"],
  },
};

export function describeFailure(error: Failure, context: FailureContext): Outcome {
  const tone = "danger";
  if (error.status === 401) {
    return context.hasKey
      ? {
          tone,
          title: "The API key was not accepted",
          text: "Check the key for a typing error, or enter another one.",
          steps: ["key", "retry"],
        }
      : {
          tone,
          title: "This server needs an API key",
          text: "Enter a key, then try again.",
          steps: ["key", "retry"],
        };
  }
  if (error.type === "network_error") {
    if (!context.online) {
      return {
        tone,
        title: "You are offline",
        text: "Try again when this device is connected.",
        steps: ["retry"],
      };
    }
    return context.baseUrl
      ? {
          tone,
          title: "The API could not be reached",
          text: `Nothing answered at ${context.baseUrl}, or that host does not allow requests from this page (CORS).`,
          steps: ["retry", "connection"],
        }
      : {
          tone,
          title: "The API could not be reached",
          text: "Check your connection, then try again.",
          steps: ["retry"],
        };
  }
  const known = FAILURES[error.type];
  if (known) return { tone, ...known };
  if (error.status === 429) {
    return {
      tone,
      title: "Too many requests",
      text: `The server is still busy or your rate limit is used up (${error.message}). Wait a minute, then try again.`,
      steps: ["retry"],
    };
  }
  if (error.status === 503) {
    return {
      tone,
      title: "The server is busy",
      text: "Other questions are ahead of yours in the queue. Try again in a moment.",
      steps: ["retry"],
    };
  }
  if (error.status === 404) {
    return {
      tone,
      title: "There is no assistant API at this address",
      text: context.baseUrl
        ? `${context.baseUrl} answered, but not with this API. Check the base URL.`
        : "This host answered, but not with the assistant API.",
      steps: context.baseUrl ? ["connection"] : ["retry"],
    };
  }
  if (error.status >= 400 && error.status < 500) {
    return {
      tone,
      title: "The server rejected this question",
      text: `${error.message}.`.replace(/\.\.$/, "."),
      steps: ["edit"],
    };
  }
  return {
    tone,
    title: "The answer could not be generated",
    text: `The server reported: ${error.message}.`.replace(/\.\.$/, "."),
    steps: ["retry"],
  };
}

/** The live service lowers larger limits to this one, so offer it before anything higher. */
const SERVICE_TOKEN_LIMIT = 384;

/** The limit to offer after an answer was cut off by a lower one. */
export function nextTokenLimit(current: number): number {
  return current < SERVICE_TOKEN_LIMIT
    ? SERVICE_TOKEN_LIMIT
    : Math.min(LIMITS.maxNewTokens.max, current * 2);
}

/** Whether the server stopped before the limit that was asked for, so raising it is no use. */
function clampedByServer(answer: Answer): boolean {
  const asked = answer.settings?.maxNewTokens;
  return asked !== undefined && answer.usage !== null && answer.usage.completion_tokens < asked - 1;
}

/** Null for an answer that ended normally or is still being written. */
export function describeOutcome(answer: Answer, context: FailureContext): Outcome | null {
  if (answer.status === "error") {
    return answer.error ? describeFailure(answer.error, context) : null;
  }
  if (answer.status === "stopped") {
    return {
      tone: "neutral",
      title: "",
      text:
        answer.finishReason === "interrupted"
          ? "The page was closed before this answer was complete."
          : answer.content
            ? "You stopped this answer before it was complete."
            : "You stopped this question before an answer began.",
      steps: ["retry"],
    };
  }
  if (answer.status !== "done") return null;
  if (answer.finishReason === "timeout") {
    return {
      tone: "warn",
      title: "Cut off by the server's time limit",
      text: "The end of this answer is missing. When the server is less busy it gets further.",
      steps: ["retry"],
    };
  }
  if (answer.finishReason === "length") {
    const asked = answer.settings?.maxNewTokens ?? null;
    if (clampedByServer(answer)) {
      return {
        tone: "warn",
        title: `Cut off after ${answer.usage?.completion_tokens} tokens`,
        text: "That is all the server allowed for this question, so the end is missing. A shorter question or a smaller part of it leaves more room.",
        steps: ["edit"],
      };
    }
    if (asked !== null && asked >= LIMITS.maxNewTokens.max) {
      return {
        tone: "warn",
        title: `Cut off at the limit of ${asked} tokens`,
        text: "This is the longest answer the API gives. Ask about a smaller part of it.",
        steps: ["edit"],
      };
    }
    return {
      tone: "warn",
      title: asked === null ? "Cut off by the length limit" : `Cut off at the limit of ${asked} tokens`,
      text: "The end of this answer is missing. With a higher limit the question is asked again from the start.",
      steps: ["raise-limit"],
    };
  }
  return null;
}
