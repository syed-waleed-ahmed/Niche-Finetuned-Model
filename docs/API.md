---
description: "The HTTP API: endpoints, request fields, streaming, the answer check, tools for coding agents, errors and rate limits."
---

# API reference

The service has a native API (`/generate`), an API that is compatible with OpenAI's Chat
Completions (`/v1`), and two tools for coding agents over the Model Context Protocol
(`/mcp`). This page describes what a client sends and gets. A running service also shows its
own reference at `/docs`, generated from the code.

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/generate` | Answer one question |
| `POST` | `/v1/chat/completions` | Answer a conversation, in OpenAI's format |
| `GET` | `/v1/models` | List the one model, in OpenAI's format |
| `POST` | `/v1/feedback` | Rate an answer |
| `POST` | `/mcp` | Tools for coding agents, with `MCP_ENABLED=true` |
| `GET` | `/health`, `/ready` | Liveness and readiness |
| `GET` | `/metrics` | Prometheus metrics, not available through the edge |
| `GET` | `/docs`, `/redoc`, `/openapi.json` | Interactive reference and schema |

The examples use a server on your own machine, `http://localhost:8000`. The public demo has
the same API at `https://fastapi-assistant-edge.fastapi-assistant-edge.workers.dev`.
Runnable clients in Python, JavaScript and curl are in
[examples/](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/tree/main/examples).

## Authentication

Send the key in one of two headers:

```text
X-API-Key: <key>
Authorization: Bearer <key>
```

Whether a key is needed depends on the deployment, and `/health` says so in `access`:

- `"key"`: every call needs a key. Without one the answer is 401.
- `"public"`: calls without a key are served. This is the case for the public demo
  (`PUBLIC_DEMO=true`) and for a server that has neither `API_KEY` nor `DATABASE_URL`.

Where keys are in use, a wrong key is refused, also on a public demo.

## Generate an answer

```bash
curl -s http://localhost:8000/generate \
  -H 'X-API-Key: <key>' -H 'Content-Type: application/json' \
  -d '{"question": "How do I return a 201 from a POST endpoint?", "use_retrieval": true}'
```

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `question` | string, 1 to 4,000 characters | required | The question |
| `max_new_tokens` | integer, 1 to 1,024 | `MODEL_MAX_NEW_TOKENS` (384) | Longest answer. The server lowers it to `MAX_NEW_TOKENS_LIMIT` and to the room left in the context window |
| `temperature` | number, 0 to 2 | `MODEL_TEMPERATURE` (0) | 0 is greedy decoding, the setting that every release is evaluated with |
| `top_p` | number, above 0 to 1 | `MODEL_TOP_P` (0.9) | Nucleus sampling, used when `temperature` is above 0 |
| `stream` | boolean | `false` | Send the answer as Server-Sent Events |
| `use_retrieval` | boolean | `RAG_ENABLED` (`false`) | Put matching passages of the FastAPI documentation into the prompt |

The answer, shortened:

```json
{
  "question": "How do I return a 201 from a POST endpoint?",
  "answer": "Set status_code on the decorator ...",
  "model": "syed-waleed-ahmed/fastapi-assistant-gguf",
  "model_version": "v2026.11.14-72d6b37",
  "uses_adapter": true,
  "finish_reason": "stop",
  "usage": {"prompt_tokens": 560, "completion_tokens": 141, "total_tokens": 701},
  "sources": [
    {
      "number": 1,
      "url": "https://fastapi.tiangolo.com/tutorial/response-status-code/",
      "heading": "Response Status Code",
      "score": 0.81
    }
  ],
  "api_check": {"fastapi_version": "0.169.1", "problems": []},
  "request_id": "5f0c2a9e1b7d4c3a"
}
```

- `finish_reason` is `stop`, `length` (token limit) or `timeout` (time limit of the server).
- `sources` lists the documentation passages in the prompt: `number`, `url`, `heading` and
  `score`. It is empty without retrieval.
- `api_check` is described under [Answer check](#answer-check).
- `request_id` identifies the answer in the logs and in [feedback](#feedback).

### Streaming

With `"stream": true` the answer is an event stream:

| Event | Data |
| --- | --- |
| `token` | `{"delta": "..."}`, the next piece of text |
| `done` | `finish_reason`, `usage`, `sources`, `api_check`, `request_id` and `model_version` |
| `error` | `{"message": "..."}`, when the generation fails after the stream has begun |

A request that is refused, for example because the queue is full, gets its status code and
no stream. Closing the connection stops the generation.

## Chat completions

The OpenAI SDKs work with another base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="<key>")
for chunk in client.chat.completions.create(
    model="fastapi-assistant",
    messages=[{"role": "user", "content": "What does Depends do?"}],
    stream=True,
):
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="")
```

| Field | Support |
| --- | --- |
| `messages` | 1 to 100 messages with text. The last one must be from the user |
| `model` | Ignored. The service has one model |
| `max_tokens`, `max_completion_tokens` | 1 to 1,024, lowered like `max_new_tokens` |
| `temperature`, `top_p` | As in `/generate` |
| `stop` | One sequence or up to 4, each at most 100 characters |
| `seed` | An integer from 0 |
| `stream`, `stream_options.include_usage` | Supported |
| `n` | Only 1 |
| `response_format` | Only `{"type": "text"}`, anything else is a 400 |
| `tools`, `functions` | Not supported, 400 |
| Images and other parts that are not text | Not supported, 400 |

How a conversation is handled:

- The service uses its own system prompt. `system` and `developer` messages are ignored.
- The newest `MAX_CHAT_TURNS` messages (6) are used, up to `MAX_INPUT_CHARS` characters
  (6,000) together. Older ones are left out, also when the conversation does not fit the
  context window. A last message that is too long by itself is a 400.
- Documentation is added only if the server has `RAG_ENABLED=true`.
- `finish_reason` is `stop` or `length`. OpenAI's format has no word for a time limit, so a
  timeout is reported as `length`.

With the same `seed`, or at temperature 0, a repeated request usually gets the same answer,
but not always: llama.cpp reuses the beginning of the previous prompt, which changes its
numbers slightly.

## Answer check

The Python code of every answer is compared with the libraries that the service has
installed: FastAPI, Starlette, Pydantic, pydantic-settings, HTTPX and Uvicorn. The code is
parsed and never run. Both APIs return the result as `api_check`, which is an addition to
OpenAI's format.

```json
{
  "fastapi_version": "0.169.1",
  "problems": [
    {
      "kind": "unknown_argument",
      "message": "FastAPI() has no argument 'max_request_size'",
      "similar": ["max_body_size"],
      "fix": null
    }
  ]
}
```

| Field | Meaning |
| --- | --- |
| `kind` | `unknown_name`, `unknown_argument`, `unknown_attribute`, `wrong_call`, `missing_import` or `invalid_code`. More may be added |
| `message` | What is wrong, in one sentence |
| `similar` | Up to 3 names that do exist, the most alike first |
| `fix` | The right import line, where only one can be meant |

`api_check` is `null` when the answer has no Python code or when the check is turned off
(`ANSWER_CHECK=false`). A stream carries it in its last event: `done` in `/generate`, and
the chunk with the `finish_reason` in `/v1`, where it is left out instead of `null`.

**An empty list does not mean that the answer is right.** The check reports only what is
certainly wrong. Of 57 answers in which neither this check nor running the code found
anything, 9 were fully right ([Evaluation](EVALUATION.md)).

## Questions outside FastAPI

A question that clearly has nothing to do with FastAPI gets a fixed reply without the model.
Its `usage` is 0. A question is declined only if all of this is true:

- it does not mention FastAPI or what belongs to it, such as Starlette, Pydantic or OpenAPI;
- it is one paragraph of English;
- its similarity to every passage of the documentation is below `OFF_TOPIC_BELOW` (0.59);
- in a chat, the same is true of the other questions in the conversation.

In doubt a question is answered, so many questions about other subjects pass: of 150
questions written to set the limit, the service declines 34 of 40 about everyday matters, 12
of 60 about other programming, and 16 of 50 that only sound like FastAPI. It declines none
of the 290 questions about FastAPI in the evaluation data. The rule needs the documentation
index, which the container image includes.

## Feedback

```bash
curl -s http://localhost:8000/v1/feedback \
  -H 'X-API-Key: <key>' -H 'Content-Type: application/json' \
  -d '{"request_id": "5f0c2a9e1b7d4c3a", "rating": 1, "comment": "Works"}'
```

| Field | Meaning |
| --- | --- |
| `request_id` | The `request_id` of an answer, or the `id` of a chat completion |
| `rating` | `1` for a good answer, `-1` for a bad one |
| `comment` | Optional, at most 2,000 characters |

The answer is `{"status": "recorded"}`. With a database, a `request_id` that no answer has
is a
404. Without one, the rating is only written to the log.

## Tools for coding agents

`POST /mcp` is a server of the [Model Context Protocol](https://modelcontextprotocol.io/)
with two tools. Neither uses the model.

| Tool | Arguments | Result |
| --- | --- | --- |
| `search_fastapi_docs` | `query` (at most 500 characters), `limit` (1 to 5, default 3) | Passages of the documentation of the installed FastAPI version, with their examples and the address of the page. Searched by meaning and by words |
| `check_fastapi_code` | `code` (at most 20,000 characters) | The same check as [above](#answer-check) for code that the agent wrote, at most 20 problems |

Most agents take the address in their MCP configuration:

```json
{
  "mcpServers": {
    "fastapi-assistant": {
      "url": "https://fastapi-assistant-edge.fastapi-assistant-edge.workers.dev/mcp"
    }
  }
}
```

The public demo needs no key. Other deployments take it in the header `X-API-Key`. The first
call after a pause can take longer, because the service for the tools may have to start.

To offer the tools on your own server, set `MCP_ENABLED=true`. The search also needs a
documentation index (`fastapi-assistant rag build`). With `ENGINE_BACKEND=none` the server
has only the tools and needs no model. Supported protocol versions are 2026-07-28,
2025-11-25 and 2025-06-18.

## Errors

Under `/v1` the service answers in OpenAI's shape, `{"error": {"message", "type", "code"}}`,
and elsewhere in FastAPI's shape, `{"detail": ...}`. Errors of the edge are marked "edge"
below. They have the shape `{"error": {"message", "type"}}` on every path.

| Status | Meaning | What to do |
| --- | --- | --- |
| 400 | Invalid request under `/v1`, or `context_length_exceeded`: the prompt does not fit the context window | Correct or shorten the request |
| 401 | The key is missing (edge) or wrong | Send a valid key |
| 403 | The origin was called directly and not through the edge, or a web page on another site called `/mcp` | Call the edge |
| 404 | Unknown path, or a rating for an unknown answer | |
| 405 | Wrong method, such as `GET /mcp` | |
| 413 | The body is larger than `MAX_REQUEST_BYTES` (64 KiB) | Send less |
| 422 | Invalid request outside `/v1`, with the list of errors | Correct the request |
| 429 | The queue of the service is full, or the rate limit is reached (edge) | Wait for `Retry-After` |
| 500 | The generation failed | Try again |
| 502 | No origin could be reached (edge) | Try again later |
| 503 | The model is loading, the wait in the queue was too long, or the database is away. With the type `monthly_limit`: the computing time of the month is used up (edge) | Wait for `Retry-After`, if there is one |
| 504 | The origin did not answer in time (edge) | Try again, or ask for a shorter answer |

Every response has an `X-Request-ID`. Quote it when you report a problem: it connects the
logs of the edge and the service.

## Rate limits

The edge limits requests per minute. The defaults are:

| Caller | Limit |
| --- | --- |
| With a key | 20 per key |
| Without a key | 10 per IP address |
| `/mcp`, with or without a key | 60, counted apart from the rest |

These headers say where a caller stands:

| Header | Meaning |
| --- | --- |
| `X-RateLimit-Limit` | Requests allowed per minute |
| `X-RateLimit-Remaining` | Requests left in this minute |
| `X-RateLimit-Reset` | Unix time at which the minute ends |
| `X-Cache` | `HIT` for an answer from the shared cache, `MISS` for a new one that the cache may keep, `BYPASS` when the cache was not used |
| `X-Served-By` | `origin-0`, `tools-0`, `edge-cache` or `backup` |

The cache keeps the answers to identical requests at temperature 0 for a day at most. A
cached answer has the `request_id` of the request it was generated for.

While the origin of a public deployment cannot be reached, another model can answer callers
without a key. Such an answer has `X-Served-By: backup`, names that model in `model_version`
or `model`, has no `api_check`, and arrives in one piece even if a stream was requested.

A server without the edge has no rate limit. It protects itself with its queue: see
`MAX_CONCURRENCY`, `MAX_QUEUE` and `QUEUE_TIMEOUT_S` in [Configuration](CONFIGURATION.md).

## Health and metrics

| Path | Answer |
| --- | --- |
| `/health` | 200 as long as the process runs. Says whether the model is loaded, which version it is, and whether a key is needed. `"status": "backup"` means that the backup model answers at the moment |
| `/ready` | 200 when the service can answer, 503 until the model is loaded. It starts the loading if nothing else has |
| `/metrics` | Prometheus metrics. Needs `Authorization: Bearer <METRICS_TOKEN>` if the token is set. The edge answers 404 |

The [runbook](operations/RUNBOOK.md#metrics) lists the metrics and the alerts on them.
