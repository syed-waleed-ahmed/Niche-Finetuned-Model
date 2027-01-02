---
description: "Every environment variable of the service, its default and its meaning."
---

# Configuration

The service reads its settings from environment variables, and from a `.env` file in the
working directory if there is one. They are checked when the service starts: an invalid
value stops it with a message that names the variable. This page lists every setting of the
Python service. The edge Worker has its own, described in [its
README](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/tree/main/deploy/cloudflare-worker#configuration).

Start from one of these:

```bash
cp .env.example .env                                      # a template with every setting
fastapi-assistant export env model-release.json > .env    # the settings of the released model
```

The container image sets some defaults of its own: `ENGINE_BACKEND=llamacpp`,
`HTTP_SERVER=hypercorn`, `API_PORT=8080`, `LOG_JSON=true`, and an untuned Qwen2.5-Coder-1.5B
as the model for the case that none is configured. The values of the live deployment are in
[`deploy/cloudrun/`](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/tree/main/deploy/cloudrun).

## Model and backend

| Variable | Default | Meaning |
| --- | --- | --- |
| `ENGINE_BACKEND` | `transformers` | `llamacpp`: a GGUF file on the CPU, used in production. `transformers`: torch with the LoRA adapter, for development and GPUs. `remote`: a server with an OpenAI-compatible API, such as vLLM. `none`: no model, only the [tools for coding agents](API.md#tools-for-coding-agents) |
| `BASE_MODEL_NAME` | `Qwen/Qwen2.5-Coder-1.5B-Instruct` | Base model for training and for the `transformers` backend |
| `MODEL_VERSION` | `dev` | Name of the release in responses, metrics and usage records |
| `FINETUNED_WEIGHTS` | `true` | Whether the GGUF or remote model is a fine-tune. Only reported, as `uses_adapter` |

### llama.cpp

| Variable | Default | Meaning |
| --- | --- | --- |
| `GGUF_PATH` | unset | A local GGUF file |
| `GGUF_REPO_ID` | unset | Hugging Face repository of the GGUF |
| `GGUF_FILENAME` | `*Q4_K_M.gguf` | File in that repository |
| `GGUF_REVISION` | unset | Tag or commit of the repository. Set it in production |
| `GGUF_SHA256` | unset | Expected checksum. The model is not loaded if it differs |
| `GGUF_MIRROR_URL` | unset | HTTPS address of a copy that is tried before the Hub. Needs `GGUF_SHA256` |
| `LLAMACPP_N_CTX` | `2048` | Context window in tokens |
| `LLAMACPP_N_THREADS` | all CPUs | Threads for the generation |
| `LLAMACPP_CHAT_FORMAT` | unset | Chat template for a GGUF that has none of its own, such as `chatml` |

### transformers

| Variable | Default | Meaning |
| --- | --- | --- |
| `USE_ADAPTER` | `true` | Apply the LoRA adapter if there is one |
| `ADAPTER_REPO_ID` | unset | Hugging Face repository of the adapter. Without it, `OUTPUT_DIR` is used |
| `ADAPTER_REVISION` | unset | Tag or commit of that repository |

### Remote server

| Variable | Default | Meaning |
| --- | --- | --- |
| `REMOTE_BASE_URL` | unset | Address of the server, without `/v1` |
| `REMOTE_MODEL` | unset | Model name to send |
| `REMOTE_API_KEY` | unset | Key for that server |
| `REMOTE_TIMEOUT_S` | `120` | Time limit of a call in seconds |

## HTTP service

| Variable | Default | Meaning |
| --- | --- | --- |
| `HTTP_SERVER` | `uvicorn` | `uvicorn` speaks HTTP/1.1, `hypercorn` also HTTP/2 without TLS, which Cloud Run needs to report a client that has left |
| `API_HOST` | `0.0.0.0` | Address to listen on |
| `API_PORT` | `8000` | Port. `PORT` works too, for platforms that set it |
| `CORS_ALLOW_ORIGINS` | `["*"]` | Web origins that may call the API from a browser, as a JSON list. Credentials are never allowed |
| `WARMUP_ON_STARTUP` | `true` | Load the model at the start and not with the first request |
| `MAX_REQUEST_BYTES` | `65536` | Largest request body, 413 above it. `0` turns the limit off |
| `MAX_INPUT_CHARS` | `6000` | Most characters of a conversation |
| `MAX_CHAT_TURNS` | `6` | Most messages of a conversation that the model gets |

## Access

| Variable | Default | Meaning |
| --- | --- | --- |
| `API_KEY` | unset | One static key |
| `DATABASE_URL` | unset | Postgres, for keys per user, usage records and ratings. Needs `fastapi-assistant db migrate` |
| `PUBLIC_DEMO` | `false` | Serve requests without a key. A key that is sent is still checked |
| `ORIGIN_SHARED_SECRET` | unset | Refuse requests that do not come through the edge, except the probes. Same value as on the edge |
| `METRICS_TOKEN` | unset | Token for `GET /metrics` |
| `KEY_CACHE_TTL_S` | `60` | How long an accepted key is remembered before the database is asked again, in seconds |
| `KEY_CACHE_STALE_S` | `300` | How much longer it works while the database is away. `0` turns this off |
| `DB_POOL_MAX_SIZE` | `4` | Most database connections |
| `STORE_TRANSCRIPTS` | `false` | Store the text of questions and answers with the usage records |

Without `API_KEY` and `DATABASE_URL` the API is open to everybody who can reach it.

## Load

| Variable | Default | Meaning |
| --- | --- | --- |
| `MAX_CONCURRENCY` | `1` | Generations at the same time |
| `MAX_QUEUE` | `8` | Requests that may wait. Further ones get a 429 |
| `QUEUE_TIMEOUT_S` | `30` | Longest wait in seconds. A request that would have to wait longer is refused at once |
| `GENERATION_TIMEOUT_S` | `120` | Longest generation in seconds. The answer ends there with `finish_reason: "timeout"` |

## Generation

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_MAX_NEW_TOKENS` | `384` | Length of an answer if the request does not say |
| `MAX_NEW_TOKENS_LIMIT` | `1024` | Most tokens that a request can ask for. Set it to what the hardware writes within `GENERATION_TIMEOUT_S` |
| `MODEL_TEMPERATURE` | `0` | Greedy decoding, as in the evaluation |
| `MODEL_TOP_P` | `0.9` | Nucleus sampling, used at a temperature above 0 |
| `MODEL_REPETITION_PENALTY` | `1.05` | Penalty for repeated tokens |

## Documentation search and checks

These settings need the documentation index, which `fastapi-assistant rag build` makes and
the container image includes. `ANSWER_CHECK` works without it.

| Variable | Default | Meaning |
| --- | --- | --- |
| `RAG_ENABLED` | `false` | Put documentation into every prompt. A request to `/generate` can choose with `use_retrieval` |
| `RAG_BACKEND` | `local` | `local`: an index file. `pgvector`: the database |
| `RAG_INDEX_DIR` | `outputs/rag_index` | Folder of the index file |
| `RAG_INDEX_VERSION` | `default` | Name of the index in the database |
| `RAG_TOP_K` | `3` | Passages per question |
| `RAG_MIN_SCORE` | `0.625` | A question whose best passage is less similar gets no documentation |
| `RAG_MAX_CONTEXT_CHARS` | `1500` | Most characters of documentation in a prompt |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Model for the search by meaning |
| `EMBEDDING_CACHE_DIR` | unset | Where that model is stored |
| `OFF_TOPIC_BELOW` | `0.59` | A question that is less similar to every passage is [declined](API.md#questions-outside-fastapi). `0` answers everything |
| `ANSWER_CHECK` | `true` | Compare the code of every answer with the installed libraries ([`api_check`](API.md#answer-check)) |
| `MCP_ENABLED` | `false` | Serve the [tools for coding agents](API.md#tools-for-coding-agents) at `/mcp` |

`RAG_MIN_SCORE` and `OFF_TOPIC_BELOW` were measured with the default `EMBEDDING_MODEL`.
Another model needs other values.

## Logs, metrics and error reports

| Variable | Default | Meaning |
| --- | --- | --- |
| `LOG_LEVEL` | `INFO` | Level of the log |
| `LOG_JSON` | `false` | One JSON object per line |
| `ENABLE_METRICS` | `true` | Serve `/metrics` |
| `SENTRY_DSN` | unset | Send errors to Sentry, without questions, keys or addresses of clients |
| `SENTRY_ENVIRONMENT` | `production` | Name of the environment in Sentry |
| `SENTRY_TRACES_SAMPLE_RATE` | `0` | Share of requests that are traced |

## Training

These apply to `fastapi-assistant train`. The [model
pipeline](architecture/MODEL_PIPELINE.md) describes how a release is trained.

| Variable | Default | Meaning |
| --- | --- | --- |
| `BATCH_SIZE` | `2` | Rows per step |
| `GRADIENT_ACCUMULATION_STEPS` | `4` | Steps per update |
| `NUM_EPOCHS` | `3` | Passes over the data |
| `LEARNING_RATE` | `0.0002` | Learning rate |
| `MAX_SEQ_LENGTH` | `1024` | Longer rows are cut |
| `LORA_R`, `LORA_ALPHA`, `LORA_DROPOUT` | `16`, `32`, `0.05` | Size, scale and dropout of the adapter |
| `LORA_TARGET_MODULES` | all projections | Layers that get an adapter, as a JSON list |
| `VALIDATION_FRACTION` | `0.1` | Share of the training rows that is held back to choose the checkpoint |
| `SEED` | `42` | Random seed |

## Paths and Hugging Face

| Variable | Default | Meaning |
| --- | --- | --- |
| `DATA_DIR` | `data` | Folder of the datasets |
| `OUTPUT_DIR` | `outputs/fastapi_assistant_lora` | Folder of the trained adapter |
| `HF_TOKEN` | unset | Hugging Face token, for private repositories and for publishing |
| `HF_HOME` | set by the library | Folder of downloaded models |
