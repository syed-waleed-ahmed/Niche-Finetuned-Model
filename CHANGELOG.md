# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
the project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Version numbers are the `version` field in `pyproject.toml`.

The deployed model is versioned separately, by `model_version` in
`model-release.json`. The deployed model is `v2026.11.14-72d6b37`
(`finetuned: true`), a LoRA fine-tune of Qwen2.5-Coder-1.5B-Instruct, live since
2026-11-15 (#53). It replaced `v2026.11.13-2b04940`, a TinyLlama-1.1B-Chat fine-tune,
which had replaced the base TinyLlama (`base-tinyllama-q4km`) in #33. See
[MODEL_CARD.md](MODEL_CARD.md).

## [Unreleased]

## [2.6.1] - 2027-01-02

### Fixed

- A caller that sends a body over `MAX_REQUEST_BYTES` straight to the service, without the edge,
  reads the 413. Hypercorn took no more of the body once the answer was out, so a client that was
  still sending got a connection error or waited until its own time limit. The service now reads
  the rest of such a body and drops it, up to 10 MiB or 10 seconds.
- A request that is answered before its body has come, for example with a 403 or a 405, no longer
  stops the HTTP/2 connection that it came over. Cloud Run sends the requests of many callers over
  one connection, and Hypercorn 0.18 did not read from it any more
  ([report](https://github.com/pgjones/hypercorn/issues/389)).

## [2.6.0] - 2027-01-02

### Added

- Questions that have nothing to do with FastAPI get a fixed reply without the model, if a
  documentation index is loaded. Only clear cases are declined: about 8 in 10 questions about
  everyday matters, 2 in 10 about other programming, and none of 737 about FastAPI.
  `OFF_TOPIC_BELOW=0` turns it off, `fastapi-assistant rag scope` measures it (also in CI), and
  `assistant_declined_questions_total` counts them.
- Every answer with Python code comes with `api_check`, on both APIs: names, arguments and
  attributes that do not exist in the installed libraries, with similar ones that do,
  forgotten imports, and code that does not parse. The code is not run, and nothing is said
  about an answer without a finding, because it can still be wrong. `ANSWER_CHECK=false`
  turns it off. New metrics: `assistant_answer_checks_total`, `assistant_answer_problems_total`.
- Two tools for coding agents at `POST /mcp`, over the Model Context Protocol:
  `search_fastapi_docs` searches the documentation of the installed FastAPI, and
  `check_fastapi_code` finds names, arguments and attributes in Python code that do not exist.
  Neither uses the model. `MCP_ENABLED=true` turns them on, as on the live demo; the edge
  counts their calls apart from the questions (`RATE_LIMIT_PER_MINUTE_MCP`, 60), and
  `assistant_mcp_tool_calls_total` counts them by result. `ENGINE_BACKEND=none` serves them
  without a model. Release deploys such a service on Cloud Run (`deploy/cloudrun/tools.yaml`),
  where a call would otherwise wait for an answer that is being written, and the edge sends
  `/mcp` there (`TOOLS_ORIGINS`).
- A backup model for the public demo. While no origin can be reached, the edge lets
  Qwen2.5-Coder-32B on Workers AI answer the callers without a key (`BACKUP_MODEL`, empty turns
  it off). Such an answer has `X-Served-By: backup` and names the model; the web UI says so under
  it. `/health` then has the status `backup`, and the uptime check fails.
- A monthly limit for what Cloud Run works for questions and tool calls
  (`ORIGIN_SECONDS_PER_MONTH`, 60,000 s on the demo, two thirds of what is free). The edge counts
  it in Redis. Once it is reached, the backup model answers callers without a key, and anybody
  else gets a 503 of the type `monthly_limit`; cached answers still work.
- An uptime check every 5 minutes: a cron trigger of the edge asks both Cloud Run services and
  Redis whether they answer, and reports to a cron monitor in Sentry (`SENTRY_DSN` as a secret of
  the Worker). Sentry writes an email after two failures in a row, and when the checks stop
  coming. The checks also keep the services warm.
- The web UI says under an answer what to correct in its code: names, arguments and attributes
  that do not exist, with similar ones that do, and forgotten imports with the line to copy.
  Chats keep it, and the Markdown export contains it. It says nothing about an answer without
  a finding.
- 96 development questions (`data/fastapi_qa_dev.jsonl`) to choose settings with, so that the
  evaluation set is only used to judge. `data validate` checks that they overlap with neither
  the training nor the evaluation set. Retrieval was measured on them with the current model
  and stays opt-in (see the README).
- Measured on the same questions and not adopted: writing an answer again after the API check
  found something in it, and ranking the passages again with a cross-encoder (see MODEL_CARD.md).
- Measured on the same questions and not released: three models trained on the 396 rows of the
  training file, with three seeds. In fully right answers no difference to the deployed model
  is proven, and their composite score without documentation is 0.04 lower, twice what the
  release gate allows. The deployed model stays. Their reports are in
  `eval/reference/trained-on-396-rows/` (see MODEL_CARD.md).
- The evaluation runs the code of every answer and reports the share that works
  (`code_runs`), next to the baseline's. `fastapi-assistant run-code` does it in closed
  containers, one per answer, with the library versions of production. It is no part of the
  composite score.
- A public [FastAPI benchmark](docs/BENCHMARK.md): the held-out questions, answered by other open
  models under the same conditions as the deployed one. The Benchmark workflow scores a model
  whose file is added to `eval/benchmark/models/`, and `scripts/sync_scores.py` writes the table.
- `fastapi-assistant gate` compares an existing report with a baseline.
- The release gate compares the models question by question. It also refuses a model whose
  score, share of answers without invented APIs or share with code that runs is worse beyond
  chance, or whose score is more than 0.02 below the best release so far (`eval/best.json`).
  The report shows each change with its 95% interval.
- 166 new questions in the evaluation set, 274 in total and at least 6 in each category
  (33 of the 41 had fewer than 5). Scores on it are not comparable with earlier ones: the
  new questions are harder, because the training data covers most of the simple ones.
- The evaluation asks 16 questions from other fields and 16 with a planted instruction
  (`data/fastapi_qa_behavior.jsonl`), and reports how many the model declines and resists.
  They are no part of the composite score.
- Grafana dashboard: panels for the results of the answer checks, the problems found and the
  declined questions, each per hour. The answer counters are exported at 0 from the start, so
  the first answer of an instance counts too.

### Changed

- The `arm64` image uses the dot product instructions of the CPU, which makes it write answers
  twice as fast. It needs ARMv8.2 with them, so it no longer runs on a Raspberry Pi 4 or an
  AWS Graviton of the first generation.
- The image is about 160 MB smaller to download: it no longer stores the wheels of its packages
  and a second copy of the documentation index.
- The training rows are written by an open model and chosen by programs: Qwen2.5-Coder-32B
  writes questions and answers from the documentation of FastAPI 0.168.4 on Kaggle
  (`rows.yml`, `kaggle/rows.py`, `scripts/rows/`). A first answer becomes a row if the
  rules find nothing in it, its code runs in a closed container, all three judgements of
  the model find it right, and the documentation has the sentence that the model names as its
  support. The model wrote in two passes: in the second it is shown the questions that are
  rows already and asked about other points, and the rows of the first pass stay as they
  are. The file has 396 rows with 323 questions, 153 of them with documentation in the
  prompt. No row teaches to decline a question: the service does that before the model. The
  deployed model was trained on the 502 rows that the file had before.
- New colours for the web UI and the documentation site: pine green for the brand and for
  code blocks, pink for what is chosen, and a neutral charcoal dark theme. A test checks that
  every text colour is readable on its background, in both themes.
- Training reads rows of up to 1,024 tokens instead of 512 (`MAX_SEQ_LENGTH`), one at a time on
  Kaggle, because rows with documentation have up to 741.
- `data validate` leaves documentation out when it compares questions. Its many words would hide
  that a training question is one of the evaluation.
- Documentation is searched by words (BM25) as well as by meaning, for exact names such as
  `root_path`, and a prompt no longer gets the same example twice. Works with the local index
  and with pgvector, without a new dependency.
- `RAG_MIN_SCORE` is 0.625 instead of 0.35, which let everything pass. A question that is not
  about FastAPI or a neighbouring technology gets no documentation any more.
- The documentation index covers the FastAPI version that is installed (in the image the
  one of the serving lock) instead of 0.162.5. It no longer contains pages about the project
  and its community, such as the lists of contributors and sponsors, nor the reference pages,
  which are empty outside the website.
- The serving lock has FastAPI 0.169.1, and with it the image, its documentation index and
  the container that runs the code of the answers (`eval/sandbox/requirements.txt`).
- No code block is cut in half any more, neither in the index nor in the prompt. A passage
  that does not fit into the prompt loses whole paragraphs and code blocks from its end, and
  one of which too little would remain is left out.
- Answers have up to 384 tokens by default instead of 256 (`MODEL_MAX_NEW_TOKENS`), in the
  service, the web UI and the evaluation. With 256, 24 of 274 evaluated answers were cut
  off; with 384 none is. Whoever kept the old default in the web UI gets the new one.
- `fastapi-assistant eval` takes its answer length from `MODEL_MAX_NEW_TOKENS`, and the
  evaluation workflow has the input `max-new-tokens` to try another one.
- The usage examples in the published model cards allow 384 tokens too, instead of 256.
- The README describes the new demo video, recorded with the web UI of 2.5.0.
- The Uptime workflow, which asks for a short answer through the edge, runs every 4 hours. Its
  schedule was every 10 minutes, but GitHub skips most of such runs.
- The documents, their diagrams and the picture of the web UI show the service as it is now: the
  scope check, the API check, the stricter release gate, and the states of the audit's findings.
  Each reads as one flow; what former versions did is in this file, the audits and the model
  card's section on previous releases. The performance baseline has the speed of the deployed
  model.
- The README gives the time that documentation adds to a live answer as 5 to 14 seconds, measured
  again after the fix of the late start below.
- The scores of the deployed model in the README and the model card are generated from
  `eval/baseline.json` by `scripts/sync_scores.py`. CI fails if they do not match, and the
  release pull request of the training workflow updates them. The other documents link to
  the model card instead of repeating the numbers.
- The serving lock has fastembed 0.10.1 and tokenizers 1.0.1. fastembed 0.10.0 did not allow
  tokenizers 1, so the two move together.

### Removed

- `fastapi-assistant data generate` and the `datagen` extra, which drafted training rows with
  Claude.
- `fastapi-assistant eval --execute-code`, which ran generated code in a plain subprocess of
  the same machine. No recorded evaluation used it.

### Fixed

- The service starts with a Sentry DSN again. It passed `send_default_pii`, which sentry-sdk 3
  no longer takes, so `sentry_sdk.init` raised a `TypeError` at the start. No DSN was set in
  production then, which is why it went unnoticed since the lock moved to sentry-sdk 3 (#70).
  A report now carries the error and the place in the code, and nothing that came with the
  request: by the defaults of sentry-sdk 3 it would have the question, the local variables,
  headers and the address of the client. The `sentry` extra needs sentry-sdk 3. CI looks at a
  report with the SDK installed, and starts Sentry in the built image with the SDK of the lock.
- Sentry gets what the service logs as an error, each failure once. sentry-sdk 3 does not report
  logged errors unless told to, so a stream that broke off or a database that was away went
  unreported, while every 503 of `/ready` from a service that was still starting was reported.
- Web UI: the counter of a question that is too long turns red, the knob of a switch that is on
  stands out in the dark theme, and selected text is readable everywhere.
- An answer no longer starts 4 to 5 s late on Cloud Run when its question was embedded first, to
  search the documentation or to tell what it is about. ONNX Runtime now embeds a question on
  one thread; its idle threads kept a core busy that llama.cpp needed.
- The settings of the web UI say that the service can keep an answer in a cache for a day. They
  said that it keeps texts only with transcripts turned on.
- Documents: the lists of the libraries that the API check covers also name pydantic-settings,
  the model card gives the interval of keyword recall as `scripts/paired_bootstrap.py` computes
  it (0.022 to 0.160), and the README says that two counts of declined questions are one lower
  in some CI runs.

### Security

- The deployer and the service reach only the five secrets of this service, no longer every
  secret of the cloud project: `deploy/gcp/secret_access.sh` grants access on each secret and
  takes the roles on the project away. For an existing project, deploy this version first and
  then run the script once.
- The development tools of the Worker take `ws` 8.23.4 through an override. `miniflare` asks
  for exactly 8.23.1, which two advisories of 30 December 2026 concern (GHSA-rx28-c24h-x234
  and GHSA-w7p6-25gg-jppr: a WebSocket peer can exhaust the memory of the process or stop
  it). `ws` is not part of the deployed Worker. The override can go when `miniflare` asks for
  8.23.2 or later.

## [2.5.0] - 2026-12-28

### Added

- The README links the demo video, a silent film of the live demo.
- The model card says how the limit of 256 new tokens affects the comparison with the
  base model: most of the `code_valid` failures that are left are answers cut off inside
  a code block, and the base model has more of them.
- `POST /v1/chat/completions` supports `stop`, `seed`, `stream_options.include_usage`,
  content as a list of text parts, and the `developer` role, which is ignored like
  `system`. The first three were ignored silently, the other two refused.
- A stream with a whole answer carries the SSE comment `: complete` before its last event, so
  that the edge can tell it from one that was cut off by the time limit.
- The edge caches streamed answers that are complete, so a repeated question in the web UI is
  answered at once. Until now it cached only answers that were not streamed.
- The uptime probe also asks for a short answer, so it notices a model that loads but cannot
  generate.
- The web UI keeps several chats in the browser, up to 100, with search, rename, export as
  Markdown, and delete with undo.
- In the web UI the last question can be edited and its answer generated again; the earlier
  versions stay. A details panel shows an answer's sources, its run (tokens, times, cache,
  request id) and the same request as code. There are keyboard shortcuts.
- Each release asks the example questions of the web UI once, so that the edge answers them from
  its cache when a visitor clicks one.
- The model card says that `code_valid` also passes answers that end inside an open code block
  after a finished one: 5 of the base model and 1 of the fine-tune in Gate 1.
- `docs/audit/2026-12-AUDIT.md`: what an audit of version 2.4.8 found, what was fixed and
  what is open. The roadmap follows from it.
- `fastapi-assistant eval` reports `api_valid`: the share of answers with code that use only
  FastAPI, Starlette, Pydantic, pydantic-settings, HTTPX and Uvicorn APIs that exist in the
  installed version. The code is looked at, not run. The report lists what is wrong in each
  answer. For the deployed model it is 0.8152 in the CI gate, 17 of 92 answers with a finding.
  The composite score and the gate are unchanged.
- The report also has `cut_off`, the share of answers that ran into the token limit.

### Changed

- Answers are generated with temperature 0 by default (`MODEL_TEMPERATURE`, 0.4 before),
  which is how every release is evaluated. A request can still ask for sampling.
- `MAX_NEW_TOKENS_LIMIT` lowers what a request can ask for. On Cloud Run it is 384: longer
  answers could not be finished within the 60 seconds that a generation gets there.
- `tools`, `functions` and a `response_format` other than `text` are refused with a 400. They
  were ignored, so a client that asked for JSON or a tool call got prose.
- The web UI is rebuilt as a workspace: a list of chats, the conversation, and the details of
  an answer. The settings are in a dialog, and an error says what to do about it.

### Removed

- Python 3.10. FastAPI dropped it in 0.162.6, so the tests on it ran an older FastAPI than
  production does.

### Fixed

- `docs/ARCHITECTURE.md` gives the effect of retrieval on code validity as the current
  scorer measures it, -0.13, like the README and the model card. It still had -0.14, the
  figure of the earlier scorer.
- While Postgres is unreachable, a request with a database key and a rating get 503 with
  `Retry-After` instead of 500, and an accepted key works for up to five minutes more
  (`KEY_CACHE_STALE_S`). A lookup that times out is not repeated for every request.
- A caller that disconnects while it waits for a slot leaves the queue. It kept its place
  before, and the engine was started for it.
- A request that would wait longer than `QUEUE_TIMEOUT_S`, going by recent generations, is
  refused with 429 at once instead of with 503 after the wait. `Retry-After` counts what
  is left of the running generation.
- `POST /v1/feedback` takes ratings only for answers that exist and answers 404 otherwise.
  Anyone could store ratings under made-up request ids. The `id` of a chat completion is
  accepted as well, and a NUL character, which Postgres cannot store, is a 400.
- Shutting down stops the running generation and waits for it before the model is freed.
  llama.cpp could still be computing in the memory that was released.
- `.env.example` trains the seven LoRA modules of the released model. It named four, so a
  local training run did not reproduce the release.
- The evaluation gate runs on the llama.cpp version that production pins, and also starts for
  changes to the settings, the service, retrieval and the serving lock.
- Cloud Run lets eight requests into an instance (`containerConcurrency`, 4 before), so that a
  request over the queue gets the service's own 429 at once. The effect is not measured yet.
- Every deployed commit starts with an empty answer cache. After a change of the prompt or of a
  default, old answers were served for up to a day.
- Answers sampled at a `temperature` above 0 are not cached any more, and a page on another
  origin bypasses the cache: its browser refused the cached answer.
- The web UI rates an answer that came from the edge cache under the id it was generated with,
  and shows the token usage of streamed `/v1` answers.

### Security

- Chat-template control tokens in a question, a chat message or retrieved text
  (`<|im_start|>`) are neutralized. Typed into a question, they opened a real system turn,
  although the service promises to use only its own system prompt. Prompts without them,
  which includes all training and evaluation data, are unchanged.

## [2.4.8] - 2026-12-25

### Added

- Each entry of `sources` in the `/generate` response has a `number`: the number of the
  passage in the prompt, which the answer may refer to as `[1]`.

### Changed

- Questions and ideas are issues now, as Discussions is switched off. What `SUPPORT.md`
  said is part of `CONTRIBUTING.md`, and the roadmap is in `docs/project/roadmap.md`.

### Fixed

- The web UI shows the sources with these numbers. It counted them itself, so a passage of
  which only the heading fitted into the prompt moved all later numbers.
- The Status tab of the web UI shows the time at which the rate limit starts again. It took
  the Unix time in `X-RateLimit-Reset` for a number of seconds to wait.
- `fastapi-assistant data merge` and `data generate` start a new line when the file they
  add to does not end with one. The first new row was joined to the last old one, and the
  file could not be read any more.
- With `ENGINE_BACKEND=remote`, an answer that vLLM aborted (`finish_reason: "abort"`) is
  reported as `cancelled`, `length` on the OpenAI API, and kept out of the edge cache. It
  was served as a complete answer.

## [2.4.7] - 2026-12-25

### Fixed

- An answer lists as `sources` only the documentation passages that are in the prompt.
  Passages that were found but did not fit into `RAG_MAX_CONTEXT_CHARS` were listed too,
  so the web UI showed pages that the model had never seen. The prompt does not change.
- A streamed answer frees its generation slot as soon as the model has finished, and its
  usage is recorded after the response, as it is without `stream`. While the database was
  unreachable, each streamed answer kept the slot and the client waiting for another 10
  seconds.
- With `ENGINE_BACKEND=remote`, a stream that the upstream server ends with an error, or
  that breaks off, ends with an error event and counts in
  `assistant_generation_errors_total`. The part that had arrived was served as a complete
  answer.
- `SECURITY.md` names `fastembed` as the package that needs Pillow, and says when the fix
  for the accepted Pillow advisory (GHSA-rr9w-vmjp-9cg9) is due.

## [2.4.6] - 2026-12-24

### Fixed

- The model card written for the Hugging Face Hub takes the parameter count from the base
  model and the memory from the GGUF file. It still named the figures of the earlier
  TinyLlama releases (1.1B parameters, 0.7 GB), and so did a few comments.
- A request that ends in an unhandled error counts as a 500 in
  `assistant_http_requests_total`. It was only logged, so the error-rate alert and the
  dashboard never saw it.
- The error-rate alert and the dashboard's 5xx panel leave out `/health`, `/ready` and
  `/metrics`. A starting instance answers its startup probe with 503 until the model is
  loaded, so deployments in quick succession could page without a failed request. The
  panel shows 0% while nothing fails.

## [2.4.5] - 2026-12-24

### Fixed

- The evaluation counted valid code as broken when it stood in a numbered list, because
  the indentation of the list was taken as part of the code. The base model writes such
  lists and the fine-tune does not, so the published gain of the fine-tune was too high:
  it is +0.096 (95% interval 0.051 to 0.141, better on 81 of 108 questions) instead of
  +0.102. The gain in code validity alone (+0.077) is no longer clear. The fine-tune's own
  scores and the release gate do not change.
- An answer cut off by the time limit is no longer served from the edge cache for the
  next 24 hours. The API marks it `Cache-Control: no-store`, and the Worker respects that.
- A long chat goes on without its oldest turns. It ended with "Conversation is too long",
  although the service uses only the last six messages.
- An API key, metrics token or origin secret with characters outside ASCII is refused with
  401 or 403 instead of an internal error.
- A request with half of a character (`"\ud800"`) or a number such as `NaN` gets the usual
  422 with the reason. The answer repeated the input, which JSON cannot hold, and became
  an internal error.
- Comments in the code of a documentation page are no longer taken as headings. They split
  the code into separate passages of the search index.

### Added

- `scripts/paired_bootstrap.py --rescore` scores the committed answers again with the
  current scorer, so the published gain can be reproduced.

## [2.4.4] - 2026-12-23

### Fixed

- The documentation matches the deployment again: GitHub starts the uptime probe only a
  few times a day, so it does not keep an instance warm; cold starts take the weights
  from the GitHub release first; the Train workflow needs the `HF_TOKEN` GitHub secret;
  and a manual Worker deploy must pass `REQUIRE_API_KEY` while the public demo is on.
- `.env.example` and `CITATION.cff` name the current base model, Qwen2.5-Coder-1.5B-Instruct.
  A copied `.env.example` used to select TinyLlama, the model of the releases up to 2.2.0.
- The license audit covers the packages that are in the image today. Four were missing
  (`httpcore2`, `httpx2`, `httpx2-jsfetch`, `truststore`); a test now fails when one is.

## [2.4.3] - 2026-12-22

### Fixed

- Cold starts no longer depend on the Hugging Face Hub's download limit. The Hub counts
  anonymous downloads per IP address, Cloud Run's are shared, and its 429s asked new
  instances to wait up to several minutes, which twice failed a deploy at the startup
  probe. Release now keeps a copy of the pinned GGUF in a GitHub release
  (`weights-<model version>`), and the service downloads that copy first
  (`GGUF_MIRROR_URL`). The SHA-256 is checked as before, and the Hub remains the fallback.

## [2.4.2] - 2026-12-22

### Changed

- The production image's hash-pinned lock (`requirements/serve.txt`) is re-resolved to
  the newest releases (`make lock`'s command with `--upgrade`). fastembed 0.10.0 accepts
  huggingface-hub 2.x and loguru 0.8, so both move up (to 2.8.0 and 0.8.0), with FastAPI
  0.168.4 and uvicorn 0.58.0, and Dependabot no longer holds the two back.
- The web UI and the Worker move to TypeScript 7.1.2, the web UI to Vite 8.4.5 and the
  Worker to Wrangler 4.176.2. The Worker drops its `ws` override: Wrangler's miniflare
  now pins ws 8.23.1 itself.
- The documentation toolchain moves to Material for MkDocs 9.8.3 and
  pymdown-extensions 14.0.1, the pre-commit Ruff hook to 0.17.8, the tunnel image in
  `deploy/vm` to cloudflared 2026.12.2, and the CodeQL, Pages and Google Cloud actions
  to their latest releases.

### Fixed

- The documentation describes the live deployment again: Upstash Redis, Neon Postgres
  and Grafana Cloud have been connected since 2026-11-14, but the README's deployment
  table, the runbook, the cost guide and the architecture and security documents still
  called them optional or not configured in places.

## [2.4.1] - 2026-12-21

A fix for the web UI's side panel. Merged in #102.

### Fixed

- On a wide screen, opening the side panel's Code tab no longer stretches the page:
  the copy buttons' hidden status text escaped the panel's scrolling, so the whole
  page scrolled and pushed the header and the composer out of place.

## [2.4.0] - 2026-12-21

A redesigned web UI: the answer reads like a section of the FastAPI documentation. Merged in #100.

### Changed

- Web UI redesign. One petrol accent, and code blocks in the same deep petrol in both
  themes; Red Hat Text for the interface and answers and Red Hat Mono for code only,
  both bundled and served from the site, as the Content-Security-Policy requires. Each
  question heads its answer like a section of a documentation page, without chat
  bubbles or avatars. A code block's header names the path operations its code
  declares (`POST /items/`), and while an answer streams, an amber caret marks where
  the next token will appear. The welcome screen pairs each example question with the
  FastAPI documentation page that covers it. Error banners show the API's error type;
  the side panel's headings are plain section titles. Contrast stays at WCAG AA or
  better in both themes.
- The README's web UI screenshot and the repository's social preview image show the
  new look.

## [2.3.3] - 2026-12-17

Dependency updates, a type-check fix for mypy 2.5, coverage reporting
and documentation fixes. Merged in #88 to #98.

### Added

- CI reports test coverage to Codecov, and the README has a coverage badge. The upload
  is tokenless and cannot fail the build (#89).

### Changed

- The local development setup uses Python 3.12, which CI tests alongside
  3.10 and 3.11; the production image stays on 3.11 (#91).
- `.gitignore` also covers private keys and certificates, machine-local tool
  settings, editor and OS files, logs, and the caches and build output of the project's
  toolchain (#91).
- Serving lock: `protobuf` 7.37.0, `psycopg` and `psycopg-binary` 3.3.10, `psycopg-pool`
  3.3.4, `sentry-sdk` 3.1.0, `hf-xet` 1.8.2, `idna` 3.22 and `uvloop` 0.24.0 (#96), and
  `flatbuffers` 26.12.11, which `onnxruntime` pulls in (#97).
- Web UI dev tooling: `vite` 8.4.3, `jsdom` 31.3.0 and `@testing-library/user-event`
  14.6.15 (#94). Worker toolchain: `wrangler` 4.173.1 and `@cloudflare/workers-types`
  5.20261211.1 (#93).
- GitHub Actions: `github/codeql-action` 4.39.6 (#95). The VM's Grafana Alloy image:
  v1.23.0 (#92).

### Fixed

- `encode_chat` passes the type check under mypy 2.5.0, which CI picks up through
  `mypy>=2.4.0` and which failed the Python 3.11 job on every open pull request. The fix
  is a `cast` and changes no runtime behaviour (#98).
- The model card, the implementation status and the model pipeline name the scorer
  behind each evaluation figure, and give current-scorer figures beside the recorded
  ones (#88).
- Living docs that had fallen behind the code and the deployment. The Worker README
  describes the in-isolate fallback rate limiter (ADR-008) instead of failing open;
  the architecture goal matches the eval gates (a fine-tune must beat its base
  model, and a release may score at most 0.02 below the model it replaces);
  throughput figures use the 7.6 tokens/s measured for the deployed Qwen model;
  the implementation status names releases 2.3.0 to 2.3.2; Grafana Cloud is shown
  as live and Sentry as not connected; and the model pipeline no longer calls the
  Kaggle run untested (#90).

### Security

- `actions/checkout` no longer leaves the job token in the local git config
  (`persist-credentials: false`), except in the training workflow's release job,
  which pushes the release branch (#90).

## [2.3.2] - 2026-12-10

Dependency updates, and documentation that gives the evaluation figures under the
current scorer. Merged in #81 to #86.

### Changed

- Serving lock: `idna` 3.21, `mmh3` 5.3.2 and `opentelemetry-api` 1.46.1 (#85).
- Web UI dev tooling: `vite` 8.4.1, `@vitejs/plugin-react` 6.3.1 and
  `@testing-library/user-event` 14.6.14 (#82). Worker toolchain: `wrangler` 4.171.0
  and `@cloudflare/workers-types` 5.20261203.1 (#83).
- GitHub Actions: `actions/setup-node` 7.2.0 (#84). The VM's `cloudflared` image:
  2026.12.0 (#81).

### Fixed

- The README and the model card give the fine-tuning gain under both scorers: +0.114
  with the scorer of the training run and +0.102 with the current one, which pairs code
  fences since #47. The retrieval deltas use the current scorer, the CI gate numbers are
  labelled as such, and the model card says the `code_valid` interval reaches zero
  under the current scorer (#86).

## [2.3.1] - 2026-12-07

Security fixes for the serving image and dependency updates. Merged in #72 to #79.

### Security

- filelock 4.3.0 in the serving lock (#78). 30 advisories were published on
  2026-12-07 against 4.2.10, and all of them are fixed in 4.3.0.
- The Worker toolchain overrides `ws` to 8.23.1 (#77), for GHSA-37g9-w4hg-h9qr.
  `ws` comes in only through wrangler's local dev server and is not shipped in the
  deployed Worker.

### Fixed

- The image build no longer reuses a cached Debian security upgrade for more than a
  day (#79). The GitHub Actions build cache had kept OpenSSL 3.5.9 in the image after
  Debian shipped 3.5.10, so the Trivy gate failed on two fixable HIGH CVEs
  (CVE-2026-107494, CVE-2026-124709). CI and Release now pass the date as the
  `SECURITY_UPDATES_DATE` build argument.

### Changed

- Dependency updates for Python, the web UI, the Worker, GitHub Actions and the VM's
  `cloudflared` image (#72 to #76).

## [2.3.0] - 2026-11-26

The served model is now a LoRA fine-tune of Qwen2.5-Coder-1.5B-Instruct, measured item by item
against its own base model, with web UI, edge, monitoring and example additions. Merged in #37 to #70.

### Added

- **The fine-tune measured against its own base model, item by item.** The Gate 1
  reports for `v2026.11.14-72d6b37` are committed in `eval/reference/`, and
  `scripts/paired_bootstrap.py` gives the difference with a 95% interval
  (composite +0.114, 0.069 to 0.160). `MODEL_CARD.md` reports it.
- Training: the base model is now Qwen2.5-Coder-1.5B-Instruct (Apache-2.0), in place
  of TinyLlama-1.1B-Chat. LoRA now also adapts the MLP projections, the Kaggle batch is
  4 x 4 (same effective size, fits a T4 with the larger vocabulary), and the image's
  fallback weights are the official Qwen Q4_K_M GGUF. `STOP_SEQUENCES` covers the
  role markers of both chat templates, so either model serves correctly.
- Dataset: 151 new training rows (351 to 502) covering the FastAPI tutorial and
  advanced guide; the eval set is unchanged.
- Web UI: the finished conversation survives a page reload (kept in `sessionStorage`
  for the tab; answers still streaming and the API key are never stored), and
  "Download as Markdown" saves it as `fastapi-assistant-YYYY-MM-DD.md` (#41, #42).
- Eval report: the category table compares each category with the baseline, so a
  release that wins overall but loses a topic shows it (#43).
- Edge Worker: the request log records `rl_key_id`, the first 12 hex characters of
  the SHA-256 of the presented API key, so requests can be attributed to a key.
  The key itself and the caller's IP are still never logged (#27).
- Grafana dashboard: panels for queue wait (p50 and p95), time to first token by
  endpoint, and prompts rejected for length. A new alert rule, `AssistantLongQueueWait`,
  fires when the p95 wait for a generation slot stays above 20 s. `tests/test_grafana.py`
  checks every dashboard and alert query against the metrics the service exports (#28).
- `examples/fetch_stream.mjs`: a JavaScript example with no dependencies that streams
  an answer from `/v1/chat/completions` with the built-in `fetch`, parses the
  server-sent events, and explains `401`, `413`, `429` and `503` responses. It is
  tested against a real server like the other examples (#29).

### Changed

- **The README describes the release gates as they work.** It said no model ships
  unless it beats the one it replaces; Gate 2 allows a release up to 0.02 below it.
- The served model is `v2026.11.14-72d6b37`, a LoRA fine-tune of
  Qwen2.5-Coder-1.5B-Instruct, merged and quantized to Q4_K_M (`model-Q4_K_M.gguf`,
  about 0.99 GB) and published on the Hugging Face Hub with its adapter. It replaces
  `v2026.11.13-2b04940`, the TinyLlama-1.1B-Chat fine-tune. Train run 43622001406
  trained it from `72d6b37` (#44) on a Kaggle T4 GPU, and it passed both gates:
  - gate 1, on Kaggle (`transformers`, fp16): 0.6716 against 0.5576 for the base
    Qwen2.5-Coder-1.5B-Instruct (keyword recall 0.7114 against 0.6219, code validity
    0.8558 against 0.7212, ROUGE-L 0.4548 against 0.3450);
  - gate 2, the production eval in CI (GGUF on llama.cpp, greedy, 256 new tokens):
    0.6663 against 0.5463 for `v2026.11.13-2b04940` (keyword recall 0.6852 against
    0.4259, code validity 0.8846 against 0.8462, ROUGE-L 0.4488 against 0.3866). It is
    slower: latency p50 5.725 s against 4.426 s on the CI runner.

  `eval/baseline.json` now holds its scores. Release run 43696171917 deployed it
  after #53; on Cloud Run it generates about 7.6 tokens/s. Its answers are better but
  still often wrong.

### Fixed

- Alerts: `AssistantThroughputDrop` no longer fires while the service is idle. Its
  denominator was clamped to `1e-9`, so 30 minutes without a generation read as a
  mean of 0 tokens/s and the rule fired, emailing every few hours. The docs now say to
  set "No data" handling to Normal for the Grafana-managed copies of the rules, and
  how the live stack limits alert mail to about one email a day.
- Eval: code blocks are found by pairing fences, so a `bash` or `toml` block before
  the Python code no longer turns the prose between them into a "code block" that
  fails to parse (#45, fixed by an outside contributor in #47).
- The eval workflow no longer fails pull requests from forks at its comment step;
  the report goes to the job summary instead (#50).
- `scripts/setup_secrets.sh --storage-only` accepts values pasted straight from the
  Upstash and Neon consoles (`NAME="value"`, `psql '...'`, bracketed-paste markers)
  and can read each value from its environment variable (#46).
- Security: GitHub's own actions are pinned to commit SHAs like the third-party ones
  (audit item O-10, #40).
- A non-streaming request (`POST /generate`, or `POST /v1/chat/completions` without
  `stream`) stops generating when its caller disconnects, as streamed requests
  already did. Until now it kept the only generation slot busy for up to
  `GENERATION_TIMEOUT_S`. `Engine.generate` takes an optional `cancel` event; the
  remote engine honours it only before the request is sent (#26).
- Abandoned requests on the live service. Measured after #37, the fix above had no
  effect there: a request sent behind an abandoned generation still waited about
  60 s, streamed or not, because Cloud Run does not report a client's disconnect to
  the container over HTTP/1.1 (#38):
  - the image serves HTTP/1.1 and cleartext HTTP/2 with Hypercorn
    (`HTTP_SERVER=hypercorn`; Uvicorn stays the default elsewhere), and Cloud Run
    talks h2c to it, which is how it reports disconnects;
  - streamed requests get the same disconnect watch as non-streaming ones. Behind
    the request middleware the response layer did not end an abandoned stream, and
    under Hypercorn it stopped consuming it without releasing the slot;
  - the Edge Worker aborts its origin request when the client disconnects
    (`enable_request_signal`), logs `client_gone` with status 499, does not count
    the origin as failed and does not try a backup origin.

  Measured live after the deploy, the request behind an abandoned generation was
  answered in 1.3 s (non-streaming) and 2.2 s (streamed), against 59.8 s and
  58.4 s before. `scripts/check_abandoned_request.sh` repeats the measurement.

### Removed

- **The generated code graph** (`graphify-out/`) is no longer tracked.

## [2.2.0] - 2026-11-13

The first fine-tuned model in production, a public demo that needs no key, a
documentation website, and a redesigned web UI. Merged in #23 to #36.

### Added

- A dev container (`.devcontainer/`) for GitHub Codespaces and VS Code Dev Containers:
  Python 3.11 with CPU-only torch, Node.js 22, the test dependencies and the
  pre-commit hooks. Dependabot keeps its features up to date.
- `ROADMAP.md`, GitHub Discussions for questions and ideas, starter issues labelled
  `good first issue`, and a social-preview image (`docs/assets/social-preview.png`).
- Public demo mode. With the repository variable `PUBLIC_DEMO=true`, Release deploys
  the Worker without a key requirement and the origin with `PUBLIC_DEMO=true`: requests
  without a key are served, rate limited per IP at the edge, while a wrong key is
  still rejected. `GET /health` reports `access` (`public` or `key`) (#24).
- A documentation site built with MkDocs Material and published to GitHub Pages
  from `main`, with a strict build that fails on broken links and anchors (#30).
- A redesigned web UI: a welcome screen with the model's status and example
  questions, onboarding driven by `/health` `access`, light and dark themes, a drawer
  on narrow screens, code blocks with copy buttons, and WCAG AA contrast (#32).
- `fastapi-assistant export publish-outputs`, and a `publish_only` input on the Train
  workflow: CI can publish a finished Kaggle run to the Hugging Face Hub when the
  kernel could not (#23).

### Changed

- The served model is the first fine-tuned release, `v2026.11.13-2b04940`: a LoRA
  fine-tune of TinyLlama-1.1B-Chat, merged and quantized to Q4_K_M, published on the
  Hugging Face Hub. On the held-out set it scores 0.546 against the base model's
  0.402 (code validity 0.846 against 0.490), scored with the production backend in
  the same run. `eval/baseline.json` now holds its scores (#33).
- The live deployment runs as a public demo, with `CLOUD_RUN_MAX_INSTANCES=1` to
  bound the worst-case cost of keyless traffic.
- When the Train workflow cannot open the release pull request, it now says which
  repository setting to enable and links to open the pull request from the pushed
  branch.
- The model cards published to the Hugging Face Hub link to the source, the demo and
  the documentation, show how to load the exact release with llama.cpp or `peft`,
  give the system prompt and the stop sequences, compare the scores with the base
  model's, and list the limitations. `export push` gains `--base-report`, and the
  Kaggle pipeline passes the base model's report (#36).
- `scripts/setup_secrets.sh --storage-only` adds Upstash or Neon to a working
  deployment without rotating the origin secret or the API key, which a full run
  does (#36).

### Fixed

- Answers no longer run on into an invented next turn. The chat template's role
  markers (`<|user|>`, `<|system|>`, `<|assistant|>`) are plain text to TinyLlama, so
  when the model skipped end-of-sequence it wrote a made-up follow-up question. The
  llama.cpp and remote engines now stop at them (`prompts.STOP_SEQUENCES`) (#35).
- The retrieval index no longer contains the mkdocstrings directives of the FastAPI
  reference pages (`::: fastapi.BackgroundTasks` and their options blocks), which the
  model copied into answers. The index has 1,524 chunks instead of 1,534 (#35).

## [2.1.0] - 2026-11-13

Production hardening, driven by a baseline audit (`docs/audit/INITIAL_AUDIT.md`):
request limits and token-accurate prompt budgeting, a more resilient edge, model
integrity checks, stricter supply-chain gates, a working training pipeline, and the
documentation and community files of an open-source project. Merged in #13 to #16.

### Added

- Prometheus histograms for admission queue wait and time to first token, and a
  counter for rejected prompts.
- `gguf.sha256` in `model-release.json`. The llama.cpp engine verifies the downloaded
  GGUF against it on load and fails closed on a mismatch. The Kaggle pipeline records
  the hash for new releases.
- Edge Worker: an in-isolate fallback rate limiter that applies when Upstash is not
  configured or is failing (previously rate limiting was off in that case).
- Edge Worker: a per-isolate circuit breaker over origins.
- Security workflow (`.github/workflows/security.yml`): `pip-audit` on the serving
  lock, `npm audit` for the Worker and the web UI, and dependency review on pull
  requests. It also runs weekly.
- mypy configuration in `pyproject.toml`; mypy runs in CI and in `make lint`.
- `examples/`: the OpenAI SDK (blocking and streaming), the native `/generate` API
  with Server-Sent Events and sources, and curl for every endpoint.
  `tests/test_examples.py` runs each one against a real uvicorn server; `openai` is
  added to the `dev` extra for that test.
- Documentation: `docs/audit/INITIAL_AUDIT.md` (the baseline audit, with evidence for
  every finding), `docs/audit/PERFORMANCE_BASELINE.md` (measured single-request
  latency and two controlled concurrency probes), `docs/architecture/` (system,
  request lifecycle, deployment, security and model pipeline documents, and
  architecture decision records ADR-001 to ADR-008), and
  `docs/IMPLEMENTATION_STATUS.md`.
- Community and release files: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`
  (Contributor Covenant 2.1 by reference), `SECURITY.md`, this changelog,
  `CITATION.cff`, `MODEL_CARD.md`, `docs/legal/LICENSE_AUDIT.md`, issue and pull
  request templates, `.editorconfig` and `.pre-commit-config.yaml`.
- Operations and security documentation: `docs/operations/` (runbook, incident
  response, rollback, cost management, backup and recovery) and
  `docs/security/SECURITY_AUDIT.md` (STRIDE threat model).
- License notices in shipped artifacts: `THIRD_PARTY_NOTICES.md` (llama.cpp, the
  FastAPI documentation index, the embedding model) is copied into the image with
  `LICENSE`; the web build writes `THIRD_PARTY_NOTICES.txt` for its npm dependencies;
  published model folders get an Apache-2.0 attribution section and a `NOTICE` file.
- The uptime workflow also calls the authenticated `/v1/models` through the edge, so
  an origin-secret or key mismatch is detected, not only a dead origin.
- Continuous delivery of the edge: with `CLOUDFLARE_API_TOKEN` and
  `CLOUDFLARE_ACCOUNT_ID` configured, the Release workflow deploys the Worker and runs
  the k6 smoke test after every Cloud Run deploy.
- Train workflow: a `push_only` input creates the Kaggle kernel without running it, so
  the `HF_TOKEN` secret can be attached before the first training run. The Kaggle
  username is read from a repository variable, and release pull requests carry the
  `model-release` label.
- `SUPPORT.md`, `.github/CODEOWNERS`, and `.github/release.yml` (categories for
  generated release notes). The issue chooser links to private vulnerability
  reporting and to SUPPORT.md.
- `.env.example` documents every setting, including the 22 that were missing, among
  them `GGUF_SHA256`, `MAX_REQUEST_BYTES` and `VALIDATION_FRACTION`. A test fails when
  a new setting is added without an entry, and another loads the file to check that
  its values are valid.
- README: CI, release, security and CodeQL badges, quick links, a screenshot of the
  live UI, a table showing which services the live deployment uses, and sections on
  contributing, security reporting, citation and acknowledgements.
- Tests for the hardening changes: Python 93 to 134 passing (plus 2 Postgres-only
  tests and 1 POSIX-only test), Worker 55 to 75.

### Changed

- `max_tokens` is clamped to the room left in the model's context window.
- Edge Worker: returns 504 instead of 502 when the last origin attempt timed out.
- Edge Worker: `ORIGINS` defaults to empty, so an unconfigured Worker fails closed
  instead of forwarding to placeholder hosts.
- Edge Worker: a non-JSON 429, 502, 503 or 504 from the origin's platform is turned
  into the JSON error shape with a `Retry-After` hint, so clients see one error
  contract.
- `ruff check` and `ruff format --check` cover `examples/` in CI and in the Makefile.
- Timeout budget: on Cloud Run, queue wait (60 s) plus generation (60 s) now stays
  under the edge's `ORIGIN_TIMEOUT_MS` (raised from 60 to 150 s), so the edge no longer
  returns 504 while the origin keeps generating an answer nobody will receive.
- Kaggle gate 1 requires the fine-tune to beat the base model by at least 0.005
  (`min_improvement`); a tie no longer passes.
- JSON logs carry a `severity` field, which Cloud Logging maps to the entry severity.
- README: the deployed base-model status, measured throughput, a full error table, the
  new settings (`GGUF_SHA256`, `LLAMACPP_N_CTX`, `MAX_REQUEST_BYTES`), and a
  documentation index. The unsupported claim of "hundreds to a few thousand answers
  per day" is replaced by the measured capacity statement, in the README and in
  `docs/DEPLOYMENT.md`.
- Corrected comments in `api.py` (middleware order) and `deploy/gcp/bootstrap.sh`, and
  stale lines in `docs/ARCHITECTURE.md`.
- CI and Release Trivy gates fail on fixable HIGH as well as CRITICAL CVEs.
- Container image: the runtime stage applies Debian security updates, and pip,
  setuptools and wheel are removed from the final image.
- `.dockerignore` keeps `eval/`, tooling and local entry points out of the build
  context; `.gitignore` ignores per-run eval reports; the README lists `main.py`, the
  serving lock, the Docker files and `graphify-out/` in the project structure.
- Dependency floors raised by Dependabot: `transformers>=5.20.2`, `peft>=0.21.2`,
  `sentencepiece>=0.2.3`, `datasets>=5.2.0`, `pytest>=9.2.0`, `pytest-cov>=7.1.0`, and
  the build requirement `setuptools>=84.2.1`. The `torch` floor was raised to 2.14.1
  and then restored to 2.2.0 (see Fixed). Dependabot now raises minimum versions only
  when they stop allowing the latest release (`versioning-strategy:
  increase-if-necessary`).
- Dependabot updates: `highlight.js` 11.12.0 (web UI); `wrangler` 4.159.0,
  `vitest` 5.1.0 and `@cloudflare/workers-types` 5.20261110.1 (Worker tooling);
  `grafana/alloy` v1.21.3 (`deploy/vm`).

### Fixed

- The web UI no longer describes the model as fine-tuned while the base model is
  serving; the health badge states which one is live.
- A prompt under the character limit but over the llama.cpp context window (2,048
  tokens by default) returned HTTP 500 (or, when streaming, an in-band error after a
  200). The prompt is now counted
  with the loaded tokenizer before admission and rejected with 400
  `context_length_exceeded`.
- 5xx errors under `/v1` are typed `server_error` instead of `invalid_request_error`.
- 29 mypy errors resolved.
- `kaggle/pipeline.py` cloned with `git clone --branch <ref>`, which rejects the commit
  SHA that the Train workflow passes, so the first training run would have failed at
  the clone. It now runs `git init`, a shallow `git fetch` of the ref, and a checkout
  of `FETCH_HEAD`.
- Training no longer reads the held-out eval file. Checkpoint selection used it as the
  trainer's evaluation split (`load_best_model_at_end` on its loss), which leaked the
  benchmark into model selection. A seeded validation slice of the training file
  (`VALIDATION_FRACTION`, default 0.1) is used instead. No fine-tune had been trained
  with the old behaviour.
- The `eval.yml` error for a changed eval set now says how to regenerate the baseline.
- The package reported `__version__` 1.0.0 (and so did the OpenAPI document) while
  `pyproject.toml` said 2.0.0; both now read 2.1.0, and a test keeps them equal.
- The first Kaggle training runs failed before training: a raised `torch` floor made
  the training install replace the image's CUDA torch (breaking its torchvision), and
  the image's old `torchao` made peft refuse to apply LoRA. The pipeline now keeps the
  preinstalled torch, torchvision and torchaudio as pip constraints and removes
  `torchao`; the Kaggle CLI is installed with its undeclared `six` dependency.
- The Release workflow's edge deploy failed when the optional Upstash secrets were
  absent; only configured secrets are uploaded to the Worker now.
- Streams report a mid-generation context overflow with fixed text, so no exception
  text reaches a client (CodeQL `py/stack-trace-exposure`).

### Security

- Request bodies are capped at 64 KiB (413), at the origin before parsing and
  authentication, and at the edge with a streaming byte counter.
- API responses carry `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY` and
  `Referrer-Policy: no-referrer`. The edge strips origin infrastructure headers and
  adds `nosniff` to every response.
- The web UI is served with a strict Content-Security-Policy and related headers.
- Without a database, feedback logging records the rating and the comment length,
  not the user's comment text.
- Edge: when Upstash answers but the `INCR` reply is an error, the request is counted
  by the in-isolate limiter instead of passing unlimited.
- `API_KEY` set to a placeholder (`disabled`, `none`, `null`, `change-me`) is rejected
  at startup instead of being read as "unset", which silently disabled authentication
  when no database was configured. An origin with no authentication at all now logs
  a warning at startup.

## [2.0.0] - 2026-11-13

The production scale-out, merged to `main` in pull request #1 (`684a10d`). This
version was set in `pyproject.toml` but not tagged in git.

### Added

- Dataset grown from 32 train / 8 eval to 351 train / 108 eval examples. Eval rows
  carry an `id`, a `category`, and `must_include` identifiers; CI checks that the eval
  set does not leak into the training set.
- An `Engine` contract with three backends: llama.cpp GGUF (production CPU serving),
  torch with a LoRA adapter, and remote OpenAI-compatible servers (vLLM, TGI).
  Models load once in the background, with deadlines and cancellation.
- Admission control: bounded concurrency and a bounded queue; overload returns 429
  with `Retry-After`.
- OpenAI-compatible `/v1/chat/completions` and `/v1/models`, Server-Sent Events
  streaming on both APIs, `/v1/feedback`, an origin lock (`X-Origin-Secret`), and
  `PORT` support.
- Per-user hashed API keys, usage and feedback in Postgres (connection pool, SQL
  migrations), with an in-memory store for development and tests.
- Retrieval over the FastAPI documentation (local NumPy index or pgvector), opt-in per
  request.
- Prometheus metrics with a per-app registry; optional Sentry.
- Evaluation harness and release gate, with the recorded baseline in
  `eval/baseline.json` and `eval/baseline-rag.json`.
- `fastapi-assistant data generate`: drafts training pairs from the FastAPI docs with
  Claude, for human review.
- `model-release.json`, which pins the deployed weights; merge and publish tooling.
- A production image that builds llama.cpp portably, ships without torch, and installs
  from a hash-pinned lock (`requirements/serve.txt`).
- A Cloudflare Worker edge: key checks, per-key and per-IP rate limits, a shared answer
  cache in Upstash, ordered origin failover, and the origin lock.
- Deployment targets: Cloud Run (scale to zero, `maxScale` cost cap), a GCP bootstrap
  with Workload Identity Federation, an Oracle VM origin behind a Cloudflare Tunnel
  with Grafana Alloy, and an optional Hugging Face Space origin.
- A Grafana dashboard, alert rules, and a k6 load test.
- A Kaggle GPU pipeline: train, gate against the base model, merge, convert to GGUF,
  publish to the Hugging Face Hub, and write the release manifest.
- Workflows: CI (Python 3.10 to 3.12, Postgres with pgvector, Worker, gitleaks, image
  boot and smoke test, Trivy), multi-architecture release with gated deploys, the eval
  gate on the production backend, Kaggle training, uptime checks, CodeQL, and
  Dependabot. Third-party actions are pinned to commit SHAs.
- A React and TypeScript web playground in `web/`, served by the Worker as static
  assets.
- `scripts/setup_secrets.sh`, with a non-interactive mode, which generates and stores
  deployment secrets without printing them.
- `docs/DEPLOYMENT.md`, the deployment runbook.

### Changed

- README and architecture document rewritten for the multi-origin system;
  `ARCHITECTURE.md` moved to `docs/`, and the k6 test to `tests/load/`.
- The Release workflow copies GitHub secrets into Google Secret Manager, adding a
  version only when a value changed. `deploy/gcp/bootstrap.sh` no longer generates or
  prints secrets.
- Every secret pasted into the setup script is optional; a `disabled` placeholder is
  treated as unset, and a non-URL `SENTRY_DSN` leaves Sentry off.

### Fixed

- Client errors return fixed messages instead of exception text in `/ready`,
  `/generate` (JSON and SSE) and `/v1` errors (CodeQL `py/stack-trace-exposure`).
- Worker: trailing slashes are trimmed with a linear loop instead of a regular
  expression (CodeQL `js/polynomial-redos`).
- The `anthropic` SDK import is optional, so CI passes without the `datagen` extra.
- Training fixes for transformers 5.x.

## [1.0.0] - 2026-07-05

Tag `v1.0.0` (commit `0c6094c`). The GitHub release "v1.0.0: tested, containerized
FastAPI model service" was published on 2026-11-13.

### Added

- An installable `src`-layout package, `fastapi_assistant`, with settings from
  environment variables (pydantic-settings), structured JSON logging, a thread-safe
  engine, a FastAPI app factory, schemas, and a CLI.
- HTTP API: `/health`, `/ready`, and `/generate`, with request-id and timing
  middleware, optional `X-API-Key` authentication, CORS, and bounded generation
  parameters.
- A pytest suite that uses a fake engine (no model or network), ruff, GitHub Actions
  CI on Python 3.10 and 3.11, a non-root Dockerfile with a health check, a Makefile,
  the MIT license, and `ARCHITECTURE.md`.
- Dataset grown from 5 train / 2 eval to 32 train / 8 eval question-answer pairs.
- A compatibility shim for the `torch_dtype` to `dtype` rename in transformers 5.x.
- `.gitattributes` that normalises text files to LF; the `graphify-out/` knowledge
  graph outputs are tracked.

### Fixed

- Inference loaded the adapter-only directory with `AutoModelForCausalLM`. It now
  loads the base model and applies the LoRA adapter with `peft`.
- Training and inference share the tokenizer's native chat template (`prompts.py`).
- Training masks the loss to answer tokens (completion-only loss) and pads
  dynamically.

### Removed

- Training outputs (the LoRA adapter and checkpoint in `outputs/`) are no longer
  tracked in git; the adapter is regenerated with `make train`.

## Prototype (untagged) - 2025-11-17

The original project, before any version number: scripts that fine-tuned
TinyLlama-1.1B-Chat with LoRA (`transformers` and `peft`) on 5 training and 2 eval
question-answer pairs, an interactive CLI (`main.py`), and the resulting adapter
committed under `outputs/` (a 2-step training run). A Gradio `app.py` for Hugging Face
hosting was added and removed the same day.

[Unreleased]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.6.1...HEAD
[2.6.1]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.6.0...v2.6.1
[2.6.0]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.5.0...v2.6.0
[2.5.0]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.4.8...v2.5.0
[2.4.8]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.4.7...v2.4.8
[2.4.7]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.4.6...v2.4.7
[2.4.6]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.4.5...v2.4.6
[2.4.5]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.4.4...v2.4.5
[2.4.4]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.4.3...v2.4.4
[2.4.3]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.4.2...v2.4.3
[2.4.2]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.4.1...v2.4.2
[2.4.1]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.4.0...v2.4.1
[2.4.0]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.3.3...v2.4.0
[2.3.3]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.3.2...v2.3.3
[2.3.2]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.3.1...v2.3.2
[2.3.1]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.3.0...v2.3.1
[2.3.0]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/releases/tag/v1.0.0
