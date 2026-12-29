/**
 * Request and response shapes of the service, mirroring
 * `src/fastapi_assistant/schemas.py`. Field names are identical to the wire
 * format so responses can be used without mapping.
 */

export interface GenerateRequest {
  question: string;
  max_new_tokens?: number;
  temperature?: number;
  top_p?: number;
  stream?: boolean;
  use_retrieval?: boolean;
}

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface Source {
  /** The passage's number in the prompt, as in `[1]`. Older servers leave it out. */
  number?: number;
  url: string;
  heading: string;
  score: number;
}

/**
 * What is wrong with a name or a call. A newer server may send other kinds, so code that
 * reads one needs an answer for those too.
 */
export type ApiProblemKind =
  | "unknown_name"
  | "unknown_argument"
  | "unknown_attribute"
  | "wrong_call"
  | "missing_import"
  | "invalid_code"
  | (string & {});

export interface ApiProblem {
  kind: ApiProblemKind;
  /** Plain English, as in `FastAPI() has no argument 'max_request_size'`. */
  message: string;
  /** Up to three names that do exist, best first. */
  similar: string[];
  /** An import line that is certainly right. */
  fix: string | null;
}

/** The code of an answer compared with the installed libraries; see `parseApiCheck`. */
export interface ApiCheck {
  fastapi_version: string;
  /** Empty when nothing was found, which does not prove the code right. */
  problems: ApiProblem[];
}

export interface GenerateResponse {
  question: string;
  answer: string;
  model: string;
  model_version: string;
  uses_adapter: boolean;
  finish_reason: string;
  usage: Usage;
  sources: Source[];
  request_id: string;
  /** Null for an answer without Python code. Older servers leave it out. */
  api_check?: ApiCheck | null;
}

/** Final SSE event of a streamed `/generate` call (`event: done`). */
export interface GenerateDoneEvent {
  finish_reason: string;
  usage: Usage;
  sources: Source[];
  request_id: string;
  model_version: string;
  api_check?: ApiCheck | null;
}

/**
 * Who may ask questions: `"public"` (no API key; the edge rate-limits per IP) or
 * `"key"` (an API key is required).
 */
export type AccessMode = "public" | "key";

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  uses_adapter: boolean;
  backend: string;
  model_version: string;
  load_state: string;
  /** Absent on older servers, which always required a key. */
  access?: AccessMode;
}

export interface FeedbackRequest {
  request_id: string;
  rating: 1 | -1;
  comment?: string;
}

export type ChatRole = "system" | "user" | "assistant";

export interface ChatMessage {
  role: ChatRole;
  content: string;
}

export interface ChatCompletionRequest {
  model?: string;
  messages: ChatMessage[];
  max_tokens?: number;
  temperature?: number;
  top_p?: number;
  stream?: boolean;
  /** Asks for a last chunk with the token counts. Older servers ignore it. */
  stream_options?: { include_usage: boolean };
}

export interface ChatCompletionResponse {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  choices: {
    index: number;
    message: { role: "assistant"; content: string };
    finish_reason: string;
  }[];
  usage: Usage;
  api_check?: ApiCheck | null;
}

export interface ChatCompletionChunk {
  id: string;
  object: "chat.completion.chunk";
  created: number;
  model: string;
  /** Empty in the chunk that carries `usage`. */
  choices: {
    index: number;
    delta: { role?: string; content?: string };
    finish_reason: string | null;
  }[];
  usage?: Usage | null;
  /** In the chunk whose choice has a `finish_reason`. */
  api_check?: ApiCheck | null;
}
