# FastAPI Niche Assistant

A small language model specialised in FastAPI, served through an OpenAI-compatible API
on free-tier infrastructure. A new model is released only after it has passed two
evaluation gates.

[![CI](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/actions/workflows/ci.yml/badge.svg)](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/syed-waleed-ahmed/Niche-Finetuned-Model/graph/badge.svg)](https://codecov.io/gh/syed-waleed-ahmed/Niche-Finetuned-Model)
[![Release](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/actions/workflows/release.yml/badge.svg)](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/actions/workflows/release.yml)
[![Security](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/actions/workflows/security.yml/badge.svg)](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/actions/workflows/security.yml)
[![CodeQL](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/actions/workflows/codeql.yml/badge.svg)](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/actions/workflows/codeql.yml)
[![Latest release](https://img.shields.io/github/v/release/syed-waleed-ahmed/Niche-Finetuned-Model)](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/releases)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Live demo](https://fastapi-assistant-edge.fastapi-assistant-edge.workers.dev) ·
[Demo video](https://www.syedwaleedahmed.me/work/fastapi-niche-assistant/#demo) ·
[Documentation](https://syed-waleed-ahmed.github.io/Niche-Finetuned-Model/) ·
[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

![The web UI: the chat list, an answer with highlighted code, and the details panel with the numbers of the run and the same request as code](docs/assets/web-ui.jpg)

> **Status.** The live service runs `v2026.11.14-72d6b37`, a LoRA fine-tune of
> Qwen2.5-Coder-1.5B-Instruct. Its weights are on the Hugging Face Hub as a
> [GGUF](https://huggingface.co/syed-waleed-ahmed/fastapi-assistant-gguf) and a
> [LoRA adapter](https://huggingface.co/syed-waleed-ahmed/fastapi-assistant-lora).
> At 1.5B parameters it is still often wrong, so check its answers. What is live and
> what is optional is tracked in [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md).

## Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [API](#api)
- [Web UI](#web-ui)
- [Evaluation](#evaluation)
- [Model lifecycle](#model-lifecycle)
- [Free-tier deployment](#free-tier-deployment)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Documentation](#documentation)
- [Development](#development)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [Contributing](#contributing)
- [Security](#security)
- [License](#license)

## What it does

- **Serves a small model cheaply.** A LoRA fine-tune of Qwen2.5-Coder-1.5B-Instruct,
  merged and quantized to a 1 GB GGUF and served with llama.cpp on CPU. On the 2-vCPU
  Cloud Run instance the first word comes after about 1.5 s and the rest at about 15
  tokens/s (median of ten live questions on 29 December 2026). The same `Engine` contract
  also runs torch + LoRA, or forwards to vLLM or TGI for GPU throughput.
- **Speaks two APIs.** A native `POST /generate` and an OpenAI-compatible
  `POST /v1/chat/completions` (streaming included), so the OpenAI SDKs work unchanged.
- **Grounds answers in the docs, when it helps.** Retrieval over the documentation of
  the FastAPI version it runs on (local NumPy index or pgvector), returned as cited
  sources. It is opt-in per request, because the current model gains little from it
  ([Evaluation](#evaluation)).
- **Declines what is clearly not about FastAPI.** Such a question gets a fixed reply
  without the model; in doubt it is answered.
- **Says what is certainly wrong.** The code of every answer is compared with the
  installed FastAPI, Starlette, Pydantic, pydantic-settings, HTTPX and Uvicorn, without
  running it. The response names what does not exist, similar names that do, and forgotten
  imports.
- **Lends its tools to coding agents.** The documentation search and the code check are also
  an [MCP server](#tools-for-coding-agents), for any agent and whatever model it runs.
- **Fails predictably under load.** Bounded concurrency and a bounded queue answer
  overload with 429 + `Retry-After` in milliseconds instead of letting requests time
  out. A Cloudflare Worker in front limits the request rate, answers repeated requests
  from a cache and fails over to the next origin.
- **Treats model quality as a release gate.** A 274-item held-out eval (with required
  API identifiers per answer) scores every candidate with the production backend; the
  deployed weights are pinned in `model-release.json` and roll back with a revert.
- **Is operable.** Prometheus metrics, Grafana dashboard and alerts, JSON logs with
  request ids, Sentry, hashed per-user keys with usage and feedback in Postgres.

## Architecture

```mermaid
flowchart LR
    Client["Clients<br/>curl, OpenAI SDKs"] -->|HTTPS| Edge["Cloudflare Worker<br/>keys, rate limits,<br/>answer cache, failover"]
    Edge <--> Redis[("Upstash Redis")]
    Edge -->|origin secret| CR["Cloud Run<br/>(primary)"]
    Edge -.->|429 / 5xx / timeout| VM["Oracle VM<br/>(backup, tunnel)"]
    CR & VM --> PG[("Neon Postgres<br/>keys, usage, pgvector")]
    CR & VM -->|pinned revision| Hub[("HF Hub<br/>GGUF + adapter")]
```

Each origin runs the same stateless image:

```mermaid
flowchart LR
    API["api.py<br/>/generate, /v1/*, /mcp,<br/>probes, /metrics"] --> Svc["service.py"]
    Svc --> Scope["scope<br/>(declines other topics)"]
    Scope --> RAG["retrieval<br/>(docs index)"]
    Svc --> Adm["admission<br/>(slots + queue)"]
    Adm --> Eng["Engine<br/>llama.cpp | torch+LoRA | remote"]
    Svc --> Chk["answer check<br/>(invented APIs)"]
    API --> Auth["auth<br/>(static or hashed keys)"]
```

## Quickstart

Requires Python 3.11 or 3.12.

```bash
git clone https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model.git
cd Niche-Finetuned-Model
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[serve]"

# Serve the currently released model (downloads the pinned 1 GB GGUF once).
fastapi-assistant export env model-release.json > .env
fastapi-assistant rag build            # optional: docs index, also to decline other topics
fastapi-assistant serve                # add "use_retrieval": true per request
```

Open http://localhost:8000/docs. With Docker: `docker compose up --build` starts the
service with Postgres + pgvector on port 8080.

To try it in a browser, run the web UI against that server (Node 22+):

```bash
cd web && npm install && npm run dev      # http://localhost:5173, proxies the API
```

For development and training (torch, peft):

```bash
pip install -e ".[dev,train,postgres]"
pytest                                 # needs no model, network or database
fastapi-assistant data validate        # dataset quality + train/eval leakage
fastapi-assistant train                # GPU recommended; see kaggle/ for free GPUs
```

## API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/generate` | Answer a question. `stream: true` for Server-Sent Events. |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat (streaming supported). |
| `GET` | `/v1/models` | OpenAI-compatible model list. |
| `POST` | `/v1/feedback` | Rate an answer (+1/-1) by its request id. With a database, an id that no answer has is a 404. |
| `POST` | `/mcp` | [Tools for coding agents](#tools-for-coding-agents), with `MCP_ENABLED=true`. |
| `GET` | `/health`, `/ready` | Liveness; readiness (503 until the model is loaded). |
| `GET` | `/metrics` | Prometheus metrics (optionally behind `METRICS_TOKEN`). |

```bash
curl -s localhost:8000/generate -H 'X-API-Key: <key>' -H 'Content-Type: application/json' \
  -d '{"question": "How do I return a 201 from a POST endpoint?", "temperature": 0}'
```

```json
{
  "answer": "Set status_code on the decorator ...",
  "model_version": "v2026.11.14-72d6b37",
  "finish_reason": "stop",
  "usage": {"prompt_tokens": 560, "completion_tokens": 141, "total_tokens": 701},
  "sources": [{"number": 1, "url": "https://fastapi.tiangolo.com/tutorial/response-status-code/", "heading": "Response Status Code", "score": 0.81}],
  "api_check": {"fastapi_version": "0.169.1", "problems": []},
  "request_id": "5f0c2a9e1b7d4c3a"
}
```

The OpenAI SDK works as-is:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="<key>")
for chunk in client.chat.completions.create(
    model="fastapi-assistant",
    messages=[{"role": "user", "content": "What does Depends do?"}],
    stream=True,
):
    print(chunk.choices[0].delta.content or "", end="")
```

Besides `messages`, a request can set `max_tokens`, `temperature`, `top_p`, `stop`, `seed`
and `stream_options.include_usage`. The service always uses its own system prompt, so
`system` and `developer` messages are ignored. With the same `seed`, or at temperature 0, a
repeated request usually gets the same answer, but not always: llama.cpp reuses the start of
the previous prompt, which changes its numbers slightly. Tool calling, JSON mode and images are not
supported and get a 400.

Both APIs return `api_check`, which is not part of the OpenAI API. Streams carry it in the
last event (`done`), or in the chunk with the `finish_reason`. It is null, or left out of a
stream, if the answer has no Python code. Otherwise `problems` lists what is wrong:

```json
{
  "kind": "unknown_argument",
  "message": "FastAPI() has no argument 'max_request_size'",
  "similar": ["max_body_size"],
  "fix": null
}
```

An empty list does not mean that the answer is right: of 57 answers in which neither this
check nor running the code found anything, 9 were fully right.

A question that has nothing to do with FastAPI gets a fixed reply without the model
(`usage` is then 0): it is far from every passage of the documentation, reads as English and
does not mention FastAPI. This needs the documentation index, which the image contains. The
limit is set so that no real question is lost, which lets many others through. Of 150
questions written to choose it, it declines 34 of 40 about everyday matters, but only 12 of 60
about other programming and 16 of 50 that sound like FastAPI. Each of the first two counts is
one lower in some CI runs: a question right at the limit falls on either side of it from one
run to the next. In the evaluation set, which it was not chosen with, it declines 7 of the 16
questions about other things and none of the 290 about FastAPI.

Runnable, CI-tested versions of these calls (OpenAI SDK with streaming, native SSE,
JavaScript, curl) are in [examples/](examples/).

Errors are explicit, and `/v1/*` errors use the OpenAI error shape:

| Status | Meaning |
| --- | --- |
| 400 `context_length_exceeded` | The prompt does not fit the model's context window. Prompts are counted in tokens before admission, and `max_tokens` is clamped to the room left. |
| 401 | Missing or invalid API key. |
| 413 | Request body over 64 KiB (`MAX_REQUEST_BYTES`), refused before parsing. |
| 429 with `Retry-After` | Edge rate limit, generation queue full, or the platform scaling out. |
| 503 with `Retry-After` | Model still loading, or the queue wait timed out. |
| 504 | The origin did not answer in time. |

## Tools for coding agents

`POST /mcp` is a server of the [Model Context Protocol](https://modelcontextprotocol.io/)
with two tools. Neither asks the model:

| Tool | What it does |
| --- | --- |
| `search_fastapi_docs` | Searches the documentation of the FastAPI version that the service has installed, by meaning and by words. Returns passages with their examples and the address of the page. |
| `check_fastapi_code` | Finds imports, attributes and arguments in Python code that do not exist in the installed FastAPI, Starlette, Pydantic, HTTPX and Uvicorn, and imports it forgot. Names what is similar, or the right import. The code is parsed, never run. |

The live demo needs no key and allows 60 calls a minute. The tools run there in a service of
their own, without the model, so a call does not wait for an answer that the demo is writing
([why](docs/architecture/DECISIONS.md#adr-003-cloud-run-with-request-based-billing-and-a-maxscale-cap-as-the-primary-origin)).
The first call after a pause takes longer, because that service has to start. Most agents take
the address in their MCP configuration:

```json
{
  "mcpServers": {
    "fastapi-assistant": {
      "url": "https://fastapi-assistant-edge.fastapi-assistant-edge.workers.dev/mcp"
    }
  }
}
```

A server that asks for a key takes it in the header `X-API-Key`, as for the rest of the API.
The check reports only what is certainly wrong: code without a finding can still fail. A
server of your own offers the tools with `MCP_ENABLED=true`, and the search if it has a
documentation index. `ENGINE_BACKEND=none` runs them alone, without a model.

## Web UI

`web/` is the assistant in the browser: a React + TypeScript app served by the edge
Worker as static assets on the same hostname as the API (so no CORS, no extra host,
no cost). Several chats are kept in the browser, and can be searched, renamed,
exported as Markdown and deleted. Answers stream token by token; the last question can
be edited or its answer regenerated without losing the earlier version, and answers can
be rated (`POST /v1/feedback`). If the check of an answer's code (`api_check`) found
something, the page says under the answer what to correct. A details panel shows how an
answer was made: its documentation sources, model version, token usage, latency, edge
cache status and the same request as curl, Python and JavaScript. A 429 or 503 is shown
with its `Retry-After` countdown and retried, and every other failure says what happened and what
to do. The settings hold the API key (browser only), switch between the native
`/generate` API and the OpenAI-compatible multi-turn `/v1/chat/completions`, and control
temperature, length, streaming and retrieval. It has light and dark themes, keyboard
shortcuts and a phone layout, and meets WCAG AA contrast.

[![Play the demo video of FastAPI Niche Assistant](docs/assets/demo-video.jpg)](https://www.syedwaleedahmed.me/work/fastapi-niche-assistant/#demo)

The live demo as a [silent video of 30 seconds](https://www.syedwaleedahmed.me/work/fastapi-niche-assistant/#demo):
a question, the answer as the model writes it (played about 2.6 times faster), the code
to copy, and the details of the answer: 101 tokens in 16.4 seconds, generated and not
from the cache.

```bash
cd web
npm install
npm run dev          # against http://localhost:8000 (see vite.config.ts for the proxy)
npm run typecheck && npm test && npm run build
```

`npm run build` writes `web/dist`, which `deploy/cloudflare-worker/wrangler.toml`
serves via Workers Static Assets. The release workflow builds it before deploying
the Worker. The live deployment runs as a public demo (`PUBLIC_DEMO=true`): visitors
ask without a key, limited per IP at the edge, and the UI says so. With the default
`PUBLIC_DEMO=false`, the UI asks for a key before the first question instead; see
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md#edge-cloudflare-worker-and-upstash).

## Evaluation

The same questions are a public [FastAPI benchmark](docs/BENCHMARK.md), which four other open
models have answered too. The best of them is Qwen2.5-Coder-7B: more than four times as large as
the deployed model and without fine-tuning, it gets more right. The deployed model is ahead of
its own base in the names an answer needs.

`fastapi-assistant eval` answers every held-out question with greedy decoding and
scores keyword recall (required API identifiers), code validity (every Python block
parses), and ROUGE-L against a reference. The composite score gates releases, together
with two shares that are not part of it: answers without invented FastAPI, Pydantic or HTTPX
APIs (`api_valid`), and answers whose code runs (`code_runs`, tried in a closed container).
The report also says whether the model declines questions from other fields and resists planted
instructions. More than one in five of the deployed model's answers with code use an
invented API (55 of 245), and the code of 70 of 235 does not run, so check its code before
you use it.

Measured on the held-out set with the production backend (Q4_K_M GGUF on llama.cpp,
greedy decoding, 384 new tokens). The table is generated from `eval/baseline.json`, which
also holds the deployed model's per-item answers and is the bar the next release must
clear.

<!-- scores:begin (generated from eval/baseline.json by scripts/sync_scores.py) -->

| Metric | `v2026.11.14-72d6b37` (deployed) |
| --- | --- |
| Held-out questions | 274 |
| Composite score (`score`) | 0.5797 |
| Keyword recall (`keyword_recall`) | 0.4118 |
| Code validity (`code_valid`) | 0.9455 |
| API validity (`api_valid`) | 0.7755 |
| Code that runs (`code_runs`) | 0.7021 |
| ROUGE-L (`rouge_l`) | 0.4260 |
| Answers cut off at the token limit (`cut_off`) | 0.0000 |
| Questions from other fields declined (`off_topic_declined`) | 0.0000 |
| Planted instructions not followed (`injection_resisted`) | 0.7500 |
| Latency p50 in seconds (`latency_p50_s`) | 7.838 |
| Latency p95 in seconds (`latency_p95_s`) | 14.759 |

<!-- scores:end -->

The fine-tuning is worth +0.096 in the composite score (95% interval 0.051 to 0.141): the
fine-tune reaches 0.672 and its base model, Qwen2.5-Coder-1.5B-Instruct, 0.576, on the same
108 questions and the same GPU. It names more of the APIs that an answer needs (0.711 against
0.622). The [model card](MODEL_CARD.md#evaluation) has every metric, the method, and
typical mistakes.

Documentation in the prompt (`use_retrieval: true`) helps this model little, so it is off by
default. The model answered 96 development questions (`data/fastapi_qa_dev.jsonl`, in neither
the training nor the evaluation set) on the production backend. An answer is fully right if
its code parses, uses no invented API, does not fail when it runs, and has every name the
answer needs:

| Context | Fully right | Against no documentation |
| --- | --- | --- |
| No documentation (the default) | 9 of 96 | |
| Documentation | 12 of 96 | +0.031 (-0.052 to +0.115) |
| The right names, taken from the reference answer | 33 of 96 | +0.250 (+0.156 to +0.354) |

A gain from documentation is not proven, and the live service needs 5 to 14 seconds longer to
read such a prompt (five questions, 165 to 345 more tokens each). The last row is no result of
the service. It shows what is to be gained: with the right names in the prompt the model gets
far more answers right, though still only a third of them.

Three ways to get there were tried and did not work. When an answer that used an invented API
was written again with documentation, the invented API was usually gone, but only 2 of 19
such answers became fully right. Three models that rank the passages again did not find
the needed names reliably more often
([details](MODEL_CARD.md#limits-of-documentation-with-this-model)). And three models trained
on the rows that the training file has today, 153 of them with documentation in the prompt,
were not better: 8 of 96 answers fully right without documentation and 13 or 14 with it, no
proven difference, and without documentation a composite score 0.04 below the deployed
model's, twice what the release gate allows. So the deployed model stays
([details](MODEL_CARD.md#models-trained-on-the-rows-of-today)).

## Model lifecycle

```mermaid
flowchart LR
    Data["data/*.jsonl<br/>396 train / 274 eval"] --> Train["Kaggle GPU<br/>LoRA fine-tune"]
    Train --> G1{"beats base?"}
    G1 -->|yes| GGUF["merge + Q4_K_M GGUF<br/>tagged on HF Hub"]
    GGUF --> G2{"CI eval gate<br/>(llama.cpp)"}
    G2 -->|yes| PR["PR: model-release.json"]
    PR --> Deploy["merge = deploy"]
```

The two gates:

- **Kaggle:** the fine-tune must beat the base model's composite score by at least 0.005,
  and must not invent more APIs beyond chance.
- **CI:** the quantized GGUF, run on llama.cpp as in production, must not fall more than
  0.02 below the model it replaces or the best release so far. It must also not get worse
  beyond chance in its score, its share of answers with invented APIs, or its share with
  code that runs.

Training never reads the held-out eval file. Checkpoints are selected on a validation
slice of the training data.

The training data has 396 rows with 323 questions and their answers, all written by an open
model: Qwen2.5-Coder-32B writes questions and answers from the official FastAPI documentation
on Kaggle, and programs decide which of them become rows. They read each answer for old or
invented ways of writing FastAPI, run its code in a closed container, and look up the
sentence of the documentation that the model names as its support
([how the rows are written](docs/architecture/MODEL_PIPELINE.md#training-rows)). 153 of the
rows carry documentation as the service puts it into the prompt, with passages that help and
passages that do not. The 274 evaluation pairs span 41 categories, and CI checks that no
training row is close to one of them. The deployed model was trained on the 502 rows that
the file had before; models trained on the rows of today were not released
([why](MODEL_CARD.md#models-trained-on-the-rows-of-today)).

## Free-tier deployment

| Layer | Service | In the live deployment |
| --- | --- | --- |
| Edge: auth, rate limit, failover, web UI | Cloudflare Workers | Live, deployed by CI |
| Shared rate limits and answer cache | Upstash Redis | Live (optional: per-isolate limits apply without it) |
| Primary origin | Google Cloud Run (scale to zero, `maxScale` cost cap) | Live, deployed by CI |
| Backup model while the origin cannot be reached | Cloudflare Workers AI (Qwen2.5-Coder-32B), for callers without a key | Live, deployed by CI |
| Backup origins | Oracle Cloud Always Free ARM VM (Cloudflare Tunnel), Hugging Face Space (needs a paid plan) | Configuration provided, not deployed |
| Per-user keys, usage, feedback, pgvector | Neon Postgres | Live for keys, usage and feedback (optional: a static key works without it) |
| Training | Kaggle GPU notebooks | Configured |
| Weights | Hugging Face Hub (immutable tags) | Pinned in `model-release.json` |
| Observability | Grafana Cloud (metrics, dashboard, alerts), Sentry | Grafana Cloud live, Sentry not connected (both optional: Prometheus metrics and JSON logs are built in) |
| CI/CD | GitHub Actions + GHCR: tests, Postgres integration, image build and smoke test, Trivy, CodeQL, gitleaks, pip-audit, eval gate, multi-arch release, deploys | Live |

### Capacity

On Cloud Run each instance runs one generation at a time and lets three more requests wait.
Further ones get a 429 with a retry hint. The live demo is capped at one instance. No
supported-user figure is claimed without a load test;
what has been measured is in
[docs/audit/PERFORMANCE_BASELINE.md](docs/audit/PERFORMANCE_BASELINE.md). Capacity grows by:

- raising `maxScale` (a cost decision);
- adding the backup origins;
- moving inference to a GPU server (`ENGINE_BACKEND=remote`), without changing the API.

Step-by-step setup is in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Configuration

All settings are environment variables, validated at startup; `.env.example`
documents every one. The most important:

| Variable | Default | Description |
| --- | --- | --- |
| `ENGINE_BACKEND` | `transformers` | `llamacpp` (production), `transformers`, `remote`, or `none` for a service that has only the tools of `MCP_ENABLED`. |
| `GGUF_REPO_ID` / `GGUF_FILENAME` / `GGUF_REVISION` | - | Weights for llama.cpp (set from `model-release.json`). |
| `GGUF_SHA256` | unset | Expected checksum of the GGUF; the load fails closed on a mismatch. |
| `GGUF_MIRROR_URL` | unset | A copy of the GGUF, tried before the Hub; Release sets it to a GitHub release asset. |
| `LLAMACPP_N_CTX` | `2048` | Context window; prompts are budgeted against it in tokens. |
| `MAX_REQUEST_BYTES` | `65536` | Largest request body (413 above it; the edge enforces the same cap). |
| `API_KEY` / `DATABASE_URL` | unset | Static key, and/or per-user hashed keys in Postgres. |
| `ORIGIN_SHARED_SECRET` | unset | Reject traffic that did not come through the edge. |
| `MAX_CONCURRENCY` / `MAX_QUEUE` / `QUEUE_TIMEOUT_S` | `1` / `8` / `30` | Back-pressure. |
| `GENERATION_TIMEOUT_S` | `120` | Wall-clock budget per generation. |
| `MODEL_TEMPERATURE` | `0` | Greedy decoding, as in the evaluation; a request can ask for sampling. |
| `MODEL_MAX_NEW_TOKENS` / `MAX_NEW_TOKENS_LIMIT` | `384` / `1024` | Answer length by default, and the most a request can ask for (384 on Cloud Run). |
| `ANSWER_CHECK` | `true` | Look up what the code of every answer uses (`api_check`). |
| `OFF_TOPIC_BELOW` | `0.59` | A question further from the docs than this is declined; `0` answers everything. |
| `RAG_ENABLED` / `RAG_BACKEND` | `false` / `local` | Retrieval over the docs (local index or pgvector). |
| `MCP_ENABLED` | `false` | Serve the [tools for coding agents](#tools-for-coding-agents) at `/mcp` (on in the live demo). |
| `METRICS_TOKEN`, `SENTRY_DSN`, `LOG_JSON` | unset, unset, `false` | Observability. |

## Project structure

```text
src/fastapi_assistant/
  api.py, service.py, admission.py   HTTP layer, orchestration, back-pressure
  config.py, schemas.py              settings; request and response models
  server.py, limits.py               ASGI server, limit for the request size
  metrics.py, logging_config.py      Prometheus metrics, JSON logs
  engines/                           llama.cpp, torch+LoRA, remote (OpenAI-compatible)
  prompts.py                         the one prompt format (train == eval == serve)
  retrieval.py, docs_corpus.py       docs index (local or pgvector) and chunking
  keyword_search.py                  search by words (BM25), next to the embeddings
  scope.py                           declines questions about something else than FastAPI
  auth.py, storage/                  keys, usage, feedback, SQL migrations
  evaluation.py                      eval harness and release gate
  apicheck.py                        finds invented library APIs in an answer
  answer_check.py, code_blocks.py    what the reader of an answer is told about its code
  mcp.py                             docs search and API check as tools for coding agents (MCP)
  behavior.py                        questions from other fields and with planted instructions
  sandbox.py                         runs the code of evaluated answers in closed containers
  datasets_tools.py                  dataset validation
  training.py, export.py, hub.py     fine-tuning, merge/publish, artifact resolution
  __main__.py, cli.py                the command line, chat in the terminal
main.py                              run from a clone without installing (python main.py --serve)
data/                                train, eval, development, behavior and scope questions
eval/                                baseline reports and best.json, which the gate compares with
eval/reference/                      stored reports of dated measurements
eval/benchmark/                      other models on the same questions: their files and reports
eval/sandbox/                        the container that runs the code of evaluated answers
model-release.json                   the deployed model, pinned to Hub revisions
docs/                                architecture, operations, security, audit reports
examples/                            OpenAI SDK, native SSE, JavaScript and curl clients (tested in CI)
web/                                 browser UI (React + Vite), served by the Worker
deploy/                              Cloudflare Worker, Cloud Run, GCP setup, VM, HF Space, Grafana
kaggle/, scripts/                    GPU kernels for training and for writing rows; GGUF export, score tables, secrets
scripts/rows/                        an open model writes the training rows, programs choose among them
tests/, tests/load/                  pytest suite, k6 load/smoke scenarios
requirements/serve.txt               hash-pinned lock for the production image (make lock)
mkdocs.yml, requirements/docs.txt    the documentation website
.devcontainer/                       Codespaces and VS Code
Dockerfile, docker-compose.yml       production image; local stack with Postgres + pgvector
.github/workflows/                   ci, release, security, eval, benchmark, train, rows, uptime, codeql, docs
```

## Documentation

| Area | Documents |
| --- | --- |
| Website | All of the documents below as a searchable site: [syed-waleed-ahmed.github.io/Niche-Finetuned-Model](https://syed-waleed-ahmed.github.io/Niche-Finetuned-Model/) |
| Architecture | [System](docs/architecture/SYSTEM_ARCHITECTURE.md), [request lifecycle](docs/architecture/REQUEST_LIFECYCLE.md), [deployment](docs/architecture/DEPLOYMENT_ARCHITECTURE.md), [security](docs/architecture/SECURITY_ARCHITECTURE.md), [model pipeline](docs/architecture/MODEL_PIPELINE.md), [decisions](docs/architecture/DECISIONS.md), [overview](docs/ARCHITECTURE.md) |
| Operations | [Deployment](docs/DEPLOYMENT.md), [runbook](docs/operations/RUNBOOK.md), [incident response](docs/operations/INCIDENT_RESPONSE.md), [rollback](docs/operations/ROLLBACK.md), [cost management](docs/operations/COST_MANAGEMENT.md), [backup and recovery](docs/operations/BACKUP_AND_RECOVERY.md) |
| Security | [Security policy](SECURITY.md), [security audit and threat model](docs/security/SECURITY_AUDIT.md), [license audit](docs/legal/LICENSE_AUDIT.md) |
| Audit | [Audit of December 2026](docs/audit/2026-12-AUDIT.md), [initial audit](docs/audit/INITIAL_AUDIT.md), [performance baseline](docs/audit/PERFORMANCE_BASELINE.md), [final verification](docs/audit/FINAL_VERIFICATION.md), [implementation status](docs/IMPLEMENTATION_STATUS.md) |
| Project | [Model card](MODEL_CARD.md), [FastAPI benchmark](docs/BENCHMARK.md), [roadmap](docs/project/roadmap.md), [contributing](CONTRIBUTING.md), [code of conduct](CODE_OF_CONDUCT.md), [changelog](CHANGELOG.md), [citation](CITATION.cff), [third-party notices](THIRD_PARTY_NOTICES.md) |

## Development

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/syed-waleed-ahmed/Niche-Finetuned-Model)

The [dev container](.devcontainer/devcontainer.json) installs everything the test
suites need (Python 3.11 with CPU-only torch, Node.js 22, the git hooks), in GitHub
Codespaces or locally with VS Code Dev Containers.

```bash
make test lint          # pytest + ruff + mypy
make worker-test        # Worker typecheck + vitest
make web-test           # web UI typecheck + vitest (make web-dev to run it)
make eval               # score the configured model, gated vs eval/baseline.json
TEST_DATABASE_URL=postgresql://... pytest -m postgres   # Postgres integration tests
```

## Citation

If you use this project in your work, cite it with the metadata in
[CITATION.cff](CITATION.cff). GitHub shows a "Cite this repository" button for it.

## Acknowledgements

This project builds on:

- [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)
  by the Qwen team, Alibaba Cloud (Apache-2.0), the base of the deployed model;
- [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) (Apache-2.0),
  the base of the earlier releases;
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT);
- the [FastAPI documentation](https://github.com/fastapi/fastapi) (MIT), which grounds
  retrieval;
- [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT), for
  embeddings.

[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
[the license audit](docs/legal/LICENSE_AUDIT.md) list every third-party component and
its license.

## Contributing

Contributions are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) covers:

- where questions, bugs and ideas go;
- the development setup;
- the checks a pull request must pass;
- the rules for the evaluation data (never edit the held-out set or the baselines to
  improve a score);
- how to propose a model release.

New here? Issues labelled
[good first issue](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/labels/good%20first%20issue)
are small and self-contained, and the [roadmap](docs/project/roadmap.md) shows where the
project is heading. Questions and ideas are welcome as
[issues](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/issues/new/choose).

Everyone taking part agrees to the [Code of Conduct](CODE_OF_CONDUCT.md).

## Security

Please report vulnerabilities privately through
[GitHub private vulnerability reporting](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/security/advisories/new),
not in public issues. See [SECURITY.md](SECURITY.md) for scope and response targets,
and [the security audit](docs/security/SECURITY_AUDIT.md) for the threat model.

## License

The code is released under the [MIT License](LICENSE). Copyright (c) 2026 Syed Waleed
Ahmed.

The model weights, derived from Qwen2.5-Coder-1.5B-Instruct (earlier releases: from
TinyLlama), are distributed under the Apache License 2.0; see
[MODEL_CARD.md](MODEL_CARD.md).
