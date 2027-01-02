# Changelog

What each release changes for those who use, run or develop the FastAPI Niche Assistant. The
format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The version is the field `version` in `pyproject.toml`. The model has a version of its own,
`model_version` in `model-release.json`. Its releases are described in the [model
card](MODEL_CARD.md#previous-releases).

## [Unreleased]

## [2.7.0] - 2027-01-02

### Added

- The evaluation report has `no_code`, the share of the answers without any Python block
  where the reference has one, and names these answers. `code_valid` counts them together
  with code that does not parse. No score and no rule of the release gate changes (#209).

### Changed

- All documents are written anew. The [API reference](docs/API.md), the
  [configuration](docs/CONFIGURATION.md) and the [evaluation](docs/EVALUATION.md) have pages
  of their own, and the documentation site has a new menu (#206, #207, #208).

## [2.6.1] - 2027-01-02

### Fixed

- A caller that sends a body over `MAX_REQUEST_BYTES` straight to the service, without the
  edge, can read the 413. The service reads and drops the rest of such a body, up to 10 MiB
  or 10 seconds (#203).
- A request that is answered before its body has arrived, for example with a 403 or a 405,
  no longer blocks the HTTP/2 connection for the requests after it. The cause is a [bug in
  Hypercorn 0.18](https://github.com/pgjones/hypercorn/issues/389) (#204).

## [2.6.0] - 2027-01-02

Upgrade notes:

- On an existing Google Cloud project, deploy this version first, then run
  `deploy/gcp/secret_access.sh` once (see Security).
- Rebuild a documentation index of your own with `fastapi-assistant rag build`.
- The `arm64` image needs a CPU with ARMv8.2 and its dot product instructions.
- The `sentry` extra needs sentry-sdk 3.

### Added

- **API check.** Every answer with Python code comes with `api_check`, on both APIs: names,
  arguments and attributes that do not exist in the installed libraries, similar ones that
  do, forgotten imports, and code that does not parse. The code is not run.
  `ANSWER_CHECK=false` turns it off; `assistant_answer_checks_total` and
  `assistant_answer_problems_total` count the results (#163). The web UI shows the findings
  under the answer (#165).
- **Questions outside FastAPI** get a fixed reply without the model, if a documentation
  index is loaded. Only clear cases are declined. `OFF_TOPIC_BELOW=0` turns it off,
  `fastapi-assistant rag scope` measures it, and `assistant_declined_questions_total` counts
  them (#166).
- **Tools for coding agents** at `POST /mcp`, over the Model Context Protocol:
  `search_fastapi_docs` and `check_fastapi_code`. `MCP_ENABLED=true` turns them on. The edge
  counts their calls apart from the questions (`RATE_LIMIT_PER_MINUTE_MCP`, 60), and
  `assistant_mcp_tool_calls_total` counts them by result (#193).
- `ENGINE_BACKEND=none` runs the service without a model, for the tools only. Release
  deploys such a service on Cloud Run (`deploy/cloudrun/tools.yaml`), and the edge sends
  `/mcp` there first (`TOOLS_ORIGINS`), so that a call does not wait for an answer that is
  being written (#196).
- **Backup model.** While no origin can be reached, the edge lets Qwen2.5-Coder-32B on
  Workers AI answer callers without a key (`BACKUP_MODEL`, empty turns it off). Such an
  answer has `X-Served-By: backup` and names the model, and `/health` has the status
  `backup` (#197).
- **Monthly limit** for the time that the origins work for questions and tool calls
  (`ORIGIN_SECONDS_PER_MONTH`, 60,000 s, `0` turns it off). Once it is reached, the backup
  model answers callers without a key and others get a 503 of the type `monthly_limit`. It
  needs Upstash (#198).
- **Uptime check** every 5 minutes from a cron trigger of the edge. With the Worker secret
  `SENTRY_DSN` it reports to a cron monitor in Sentry, which sends an email after two
  failures in a row (#201).
- Evaluation: 166 new questions, 274 in total. Scores on them are not comparable with
  earlier ones, because the new questions are harder. 32 more questions, from other fields
  or with a planted instruction (`data/fastapi_qa_behavior.jsonl`), are reported outside the
  composite score (#156).
- Evaluation: the code of every answer is run in a closed container and the share that works
  is reported as `code_runs`. `fastapi-assistant run-code` does it, and
  `fastapi-assistant gate` compares an existing report with a baseline (#155).
- Release gate: models are compared question by question. A model is also refused if its
  score, `api_valid` or `code_runs` is worse beyond chance, or if its score is more than
  0.02 below the best release so far (`eval/best.json`) (#157).
- 96 development questions (`data/fastapi_qa_dev.jsonl`) for choosing settings, apart from
  the evaluation set (#161).
- [Evaluation reports](docs/EVALUATION.md) of what was measured and not adopted: correcting
  an answer after the API check, reranking passages (#164), and three models trained on the
  current rows (#189). Retrieval stays opt-in, and the deployed model stays
  `v2026.11.14-72d6b37`.
- A public [FastAPI benchmark](docs/BENCHMARK.md) of other open models. The Benchmark
  workflow scores a model whose file is added to `eval/benchmark/models/` (#192).
- Grafana dashboard: panels for answer checks, problems found and declined questions (#173).

### Changed

- Answers have up to 384 tokens by default instead of 256 (`MODEL_MAX_NEW_TOKENS`), in the
  service, the web UI and the evaluation. A browser that still has the old default saved
  gets the new one (#158).
- Documentation is searched by words (BM25) as well as by meaning, with the local index and
  with pgvector. `RAG_MIN_SCORE` is 0.625 instead of 0.35, so a question that is not about
  FastAPI or a neighbouring technology gets no documentation (#160).
- The documentation index covers the installed FastAPI version and leaves out pages about
  the project and empty reference pages. Code blocks are no longer cut, neither in the index
  nor in the prompt (#159).
- The image has FastAPI 0.169.1 (#187), fastembed 0.10.1 and tokenizers 1.0.1 (#190).
- The `arm64` image writes answers about twice as fast. It no longer runs on a Raspberry Pi
  4 or a first-generation AWS Graviton. The images are about 160 MB smaller to download
  (#194).
- Training rows are written by Qwen2.5-Coder-32B from the FastAPI 0.168.4 documentation and
  chosen by programs (`rows.yml`, `kaggle/rows.py`, `scripts/rows/`). The file has 396 rows
  with 323 questions, 153 rows with documentation in the prompt (#178, #181). The deployed
  model was trained on the 502 rows before them.
- Training reads rows of up to 1,024 tokens instead of 512 (`MAX_SEQ_LENGTH`).
  `data validate` compares questions without their documentation (#174).
- `fastapi-assistant eval` takes its answer length from `MODEL_MAX_NEW_TOKENS`, and the
  evaluation workflow has the input `max-new-tokens` (#158).
- The Uptime workflow, which asks for a short answer through the edge, runs every 4 hours
  instead of every 10 minutes (#201).
- The scores in the documents are generated from `eval/baseline.json` by
  `scripts/sync_scores.py`, and CI fails if they differ (#154).
- New colours for the web UI and the documentation site (#175).

### Removed

- `fastapi-assistant data generate` and the `datagen` extra, which drafted training rows
  with Claude (#178).
- `fastapi-assistant eval --execute-code`, which ran generated code outside a container
  (#155).

### Fixed

- The service starts with `SENTRY_DSN` set, which failed since sentry-sdk 3 (#70). A report
  has the error and the place in the code, and nothing of the question, the headers or the
  client (#180).
- Sentry gets each failure that the service logs as an error once, and no longer the 503 of
  `/ready` from a service that is starting (#200).
- An answer no longer starts 4 to 5 seconds late on Cloud Run when its question is embedded
  first, for the documentation search or the scope check (#167).
- Web UI: the counter of a question that is too long turns red, switches and selected text
  are readable in the dark theme (#175), and the settings say that the service can keep an
  answer in a cache for a day (#171).

### Security

- The deployer and the service reach only the five secrets of this service, no longer every
  secret of the cloud project. `deploy/gcp/secret_access.sh` grants access on each secret
  and takes the roles on the project away (#191).
- The development tools of the Worker take `ws` 8.23.4 through an override, for
  GHSA-rx28-c24h-x234 and GHSA-w7p6-25gg-jppr. `ws` is not part of the deployed Worker
  (#179).

## [2.5.0] - 2026-12-28

### Added

- `POST /v1/chat/completions` supports `stop`, `seed`, `stream_options.include_usage`,
  content as a list of text parts, and the `developer` role, which is ignored like `system`
  (#140).
- The edge caches complete streamed answers too, so a repeated question in the web UI is
  answered at once (#144, #151). An origin marks such a stream with the SSE comment
  `: complete` before the last event (#141).
- The web UI keeps up to 100 chats in the browser, with search, rename, Markdown export, and
  delete with undo. The last question can be edited and its answer generated again. A
  details panel shows sources, tokens and times, and the request as code (#146).
- Each release asks the example questions of the web UI, so that the cache has their answers
  (#147).
- The uptime probe also asks for a short answer, so it notices a model that loads but cannot
  generate (#145).
- `fastapi-assistant eval` reports `api_valid`, the share of answers with code that use only
  library APIs that exist, and `cut_off`, the share that ran into the token limit. The
  composite score and the gate do not change (#149).
- An [audit of version 2.4.8](docs/audit/2026-12-AUDIT.md) and a roadmap that follows from
  it (#148), and a demo video in the README (#132).

### Changed

- The default temperature is 0 instead of 0.4 (`MODEL_TEMPERATURE`), which is how every
  release is evaluated. A request can still ask for sampling (#139).
- `MAX_NEW_TOKENS_LIMIT` lowers what a request can ask for. On Cloud Run it is 384 (#139).
- `tools`, `functions` and a `response_format` other than `text` are refused with a 400
  instead of being ignored (#140).
- The web UI is a workspace with a chat list, the conversation and the details of an answer
  (#146).
- Cloud Run lets 8 requests into an instance instead of 4 (`containerConcurrency`), so that
  a request over the queue gets the 429 of the service at once (#143).
- Every deployed commit starts with an empty answer cache. Answers with a `temperature`
  above 0 and requests from a page on another origin bypass the cache (#144).

### Removed

- Support for Python 3.10, which FastAPI dropped in 0.162.6 (#150).

### Fixed

- While Postgres is unreachable, a request with a database key and a rating get 503 with
  `Retry-After` instead of 500, and a key that was accepted before works for up to five
  minutes more (`KEY_CACHE_STALE_S`) (#134).
- A caller that disconnects while it waits leaves the queue. A request that would wait
  longer than `QUEUE_TIMEOUT_S` is refused with 429 at once, with a `Retry-After` that fits
  the running generation (#135).
- The Grafana alert for a full queue leaves out callers that disconnected. Import
  `deploy/grafana/alerts.yaml` again to get it (#142).
- `POST /v1/feedback` answers 404 for an answer that does not exist, accepts the `id` of a
  chat completion, and refuses a NUL character with 400 (#136).
- Shutting down waits for the running generation to stop before the model is freed (#137).
- `.env.example` names the seven LoRA modules of the released model instead of four. The
  evaluation gate uses the llama.cpp version of production and starts for more of the
  changes that affect answers (#143).
- The web UI rates a cached answer under its own id, and shows the token usage of streamed
  `/v1` answers (#146).

### Security

- Control tokens of a chat template, such as `<|im_start|>`, in a question, a message or
  retrieved text are neutralized. Typed into a question, they could open a real system turn
  (#138).

## [2.4.8] - 2026-12-25

### Added

- Each entry of `sources` in the `/generate` response has a `number`, the one that the
  answer may refer to as `[1]`. The web UI shows it (#129).

### Changed

- Questions and ideas are GitHub issues, because Discussions is switched off. `SUPPORT.md`
  is part of `CONTRIBUTING.md`, and the roadmap is in `docs/project/roadmap.md` (#129).

### Fixed

- The Status tab of the web UI shows when the rate limit starts again, from
  `X-RateLimit-Reset` (#129).
- `fastapi-assistant data merge` and `data generate` no longer damage a file whose last line
  has no line end (#129).
- With `ENGINE_BACKEND=remote`, an answer that vLLM aborted is reported as `cancelled`
  (`length` on the OpenAI API) and is not cached (#129).

## [2.4.7] - 2026-12-25

### Fixed

- `sources` lists only the passages that are in the prompt, not those that did not fit into
  `RAG_MAX_CONTEXT_CHARS` (#125).
- A streamed answer frees its generation slot as soon as the model has finished, also while
  the database is unreachable (#125).
- With `ENGINE_BACKEND=remote`, a stream that fails or breaks off ends with an error event
  and counts in `assistant_generation_errors_total`, instead of passing as a complete answer
  (#125).
- `SECURITY.md` names `fastembed` as the package that needs Pillow, and when the fix for
  GHSA-rr9w-vmjp-9cg9 is due (#126).

## [2.4.6] - 2026-12-24

### Fixed

- A request that ends in an unhandled error counts as a 500 in
  `assistant_http_requests_total` (#119).
- The error-rate alert and the 5xx panel leave out `/health`, `/ready` and `/metrics`, so a
  starting instance no longer raises an alert (#119). The panel shows 0% while nothing fails
  (#120). Load both from `deploy/grafana/` again to get the change.
- The model card that is written for the Hugging Face Hub gives the parameter count and
  memory of the current model (#118).

## [2.4.5] - 2026-12-24

### Added

- `scripts/paired_bootstrap.py --rescore` scores the committed answers again with the
  current scorer (#115).

### Fixed

- The evaluation no longer counts valid code in a numbered list as broken. The published
  gain of the fine-tune over its base model is +0.096 (95% interval 0.051 to 0.141) instead
  of +0.102, and a gain in code validity alone is not proven. The scores of the fine-tune
  and the release gate do not change (#115).
- An answer that was cut off by the time limit is marked `Cache-Control: no-store`, and the
  edge does not cache it (#115).
- A long chat goes on without its oldest turns instead of ending with "Conversation is too
  long" (#115).
- An API key, metrics token or origin secret with characters outside ASCII is refused with
  401 or 403 instead of a 500 (#115).
- A request with half of a surrogate pair (`"\ud800"`) or a number such as `NaN` gets a 422
  with the reason instead of a 500 (#116).
- Comments in the code of a documentation page are no longer taken as headings of the search
  index (#115).

## [2.4.4] - 2026-12-23

### Fixed

- `.env.example` and `CITATION.cff` name the current base model,
  Qwen2.5-Coder-1.5B-Instruct. If you copied `.env.example` before, check `BASE_MODEL_NAME`
  in your `.env` (#113).
- The license audit covers four packages of the image that were missing, and a test keeps it
  complete (#113).
- The guides match the live deployment: the uptime probe does not keep an instance warm, the
  Train workflow needs the secret `HF_TOKEN`, and a Worker deployed by hand needs
  `REQUIRE_API_KEY` while the public demo is on (#112).

## [2.4.3] - 2026-12-22

### Fixed

- A cold start no longer depends on the download limit of the Hugging Face Hub. Release
  keeps a copy of the pinned GGUF in the GitHub release `weights-<model version>`, and the
  service downloads that copy first (`GGUF_MIRROR_URL`). `GGUF_SHA256` is checked as before,
  and the Hub is the fallback (#111).

## [2.4.2] - 2026-12-22

### Changed

- The serving lock is resolved again to the newest releases, among them FastAPI 0.168.4,
  uvicorn 0.58.0, fastembed 0.10.0, huggingface-hub 2.8.0 and loguru 0.8.0 (#108).
- The web UI and the Worker are built with TypeScript 7.1.2, Vite 8.4.5 and Wrangler
  4.176.2, and the documentation with Material for MkDocs 9.8.3. The Worker drops its `ws`
  override (#108).
- `deploy/vm` uses cloudflared 2026.12.2 (#108).

### Fixed

- The documentation says that Upstash Redis, Neon Postgres and Grafana Cloud are connected
  in the live deployment (#109).

## [2.4.1] - 2026-12-21

### Fixed

- Opening the Code tab of the web UI on a wide screen no longer stretches the page (#102).

## [2.4.0] - 2026-12-21

### Changed

- The web UI is redesigned to read like a page of the FastAPI documentation: each question
  heads its answer, a code block names the path operations it declares, and the fonts Red
  Hat Text and Red Hat Mono come from the site itself. Error banners show the error type of
  the API (#100).

## [2.3.3] - 2026-12-17

### Added

- CI reports test coverage to Codecov (#89).

### Changed

- The development setup uses Python 3.12, which CI tests beside 3.10 and 3.11. The image
  stays on 3.11 (#91).
- `.gitignore` also covers private keys, certificates and local tool settings (#91).
- Dependency updates of the serving lock, among them sentry-sdk 3.1.0, psycopg 3.3.10 and
  protobuf 7.37.0 (#96, #97), of the Worker (#93), the web UI (#94) and the GitHub Actions
  (#95). `deploy/vm` uses Grafana Alloy v1.23.0 (#92).

### Fixed

- The type check passes with mypy 2.5.0 (#98).
- The documents name the scorer behind each evaluation figure (#88), and describe the
  fallback rate limiter, the release gates and the live services as they are (#90).

### Security

- `actions/checkout` no longer leaves the job token in the local git config, except in the
  job of the training workflow that pushes the release branch (#90).

## [2.3.2] - 2026-12-10

### Changed

- Dependency updates of the serving lock (#85), the web UI (#82), the Worker (#83), the
  GitHub Actions (#84) and cloudflared in `deploy/vm` (#81).

### Fixed

- The README and the model card give the gain of the fine-tune under both scorers: +0.114
  with that of the training run, +0.102 with the current one (#86).

## [2.3.1] - 2026-12-07

### Changed

- Dependency updates for Python, the web UI, the Worker, the GitHub Actions and cloudflared
  in `deploy/vm` (#72 to #76).

### Fixed

- The image build applies Debian security updates at least once a day instead of reusing a
  cached layer, which had kept an OpenSSL with CVE-2026-107494 and CVE-2026-124709. CI and
  Release pass the date as the build argument `SECURITY_UPDATES_DATE` (#79).

### Security

- The serving lock has filelock 4.3.0, which fixes 30 advisories against 4.2.10 (#78).
- The development tools of the Worker take `ws` 8.23.1, for GHSA-37g9-w4hg-h9qr. `ws` is not
  part of the deployed Worker (#77).

## [2.3.0] - 2026-11-26

Upgrade note: the deployed model needs 4 GiB of memory on Cloud Run instead of 2 GiB. The
Release workflow sets it from `deploy/cloudrun/service.yaml` (#54).

### Added

- Web UI: the conversation survives a reload of the page, and can be downloaded as Markdown
  (#41, #42).
- Edge Worker: the request log has `rl_key_id`, the first 12 hex characters of the SHA-256
  of the API key, so that requests can be attributed to a key (#27).
- Grafana: panels for queue wait, time to first token and prompts rejected for their length,
  and the alert `AssistantLongQueueWait` for a 95th percentile above 20 s (#28).
- `examples/fetch_stream.mjs`, a JavaScript client without packages that streams an answer
  (#29).
- 151 training rows about the FastAPI tutorial and advanced guide, 502 in total (#44).
- The evaluation report compares each category with the baseline (#43).
- `scripts/paired_bootstrap.py` and the reports in `eval/reference/` compare the fine-tune
  with its own base model: composite +0.114, 95% interval 0.069 to 0.160 (#67).

### Changed

- **The deployed model is `v2026.11.14-72d6b37`**, a LoRA fine-tune of
  Qwen2.5-Coder-1.5B-Instruct as a Q4_K_M GGUF of about 0.99 GB. It replaces
  `v2026.11.13-2b04940`. In the production evaluation it scores 0.6663 against 0.5463, and
  it is slower: 5.725 s against 4.426 s at the median on the CI runner. On Cloud Run it
  writes about 7.6 tokens/s (#53).
- The base model for training is Qwen2.5-Coder-1.5B-Instruct (Apache-2.0) instead of
  TinyLlama-1.1B-Chat. LoRA also adapts the MLP projections, and the fallback weights of the
  image are the official Qwen GGUF. `STOP_SEQUENCES` covers the chat templates of both
  models (#44).
- The image is served by Hypercorn with HTTP/1.1 and cleartext HTTP/2
  (`HTTP_SERVER=hypercorn`). Uvicorn stays the default elsewhere (#38).

### Removed

- The generated code graph (`graphify-out/`) is no longer tracked (#67).

### Fixed

- A generation stops when its caller disconnects, with and without `stream`, also on Cloud
  Run. The edge aborts its request to the origin and logs `client_gone` with the status 499.
  `scripts/check_abandoned_request.sh` measures it (#26, #37, #38).
- The alert `AssistantThroughputDrop` no longer fires while the service is idle. For rules
  that Grafana manages, set the handling of "No data" to Normal (#56).
- Evaluation: code blocks are found by pairing fences, so a `bash` or `toml` block before
  the Python code no longer counts as broken code (#45, #47).
- The evaluation workflow no longer fails for pull requests from forks. The report is in the
  job summary (#50).
- `scripts/setup_secrets.sh --storage-only` accepts values as the Upstash and Neon consoles
  give them, and can read them from environment variables (#46).

### Security

- GitHub's own actions are pinned to commit SHAs, like those of third parties (#40).

## [2.2.0] - 2026-11-13

### Added

- **Public demo.** With the repository variable `PUBLIC_DEMO=true`, Release deploys the edge
  and the origin so that requests without a key are served, limited per IP address. A wrong
  key is still refused. `GET /health` reports `access` (`public` or `key`) (#24).
- A documentation site on GitHub Pages, built with MkDocs Material from `main` (#30).
- A dev container for GitHub Codespaces and VS Code, `ROADMAP.md` and GitHub Discussions
  (#25).
- `fastapi-assistant export publish-outputs` and the input `publish_only` of the Train
  workflow publish a finished Kaggle run from CI (#23).
- `scripts/setup_secrets.sh --storage-only` adds Upstash or Neon to a working deployment
  without rotating its keys (#36).

### Changed

- **The deployed model is `v2026.11.13-2b04940`**, the first fine-tuned release: a LoRA
  fine-tune of TinyLlama-1.1B-Chat as a Q4_K_M GGUF. It scores 0.546 against 0.402 of the
  base model (#33).
- The live deployment is a public demo with `CLOUD_RUN_MAX_INSTANCES=1`, which limits what
  traffic without a key can cost.
- The web UI has a welcome screen with example questions, light and dark themes, a drawer on
  narrow screens and buttons to copy code (#32).
- When the Train workflow cannot open the release pull request, it names the repository
  setting to turn on.
- The model cards on the Hugging Face Hub say how to load the release, compare it with the
  base model and list its limits. `export push` has the option `--base-report` (#36).

### Fixed

- Answers no longer continue with an invented question. Generation stops at the role markers
  of the chat template (`prompts.STOP_SEQUENCES`) (#35).
- The documentation index no longer contains the directives of the FastAPI reference pages
  (#35).

## [2.1.0] - 2026-11-13

Merged in #13 to #16. The reasons for most changes are in the [initial
audit](docs/audit/INITIAL_AUDIT.md).

### Added

- `gguf.sha256` in `model-release.json` and the setting `GGUF_SHA256`. The service checks
  the downloaded GGUF and does not load one with another hash.
- Prometheus histograms for queue wait and time to first token, and a counter for rejected
  prompts.
- Edge Worker: a rate limiter in the memory of each isolate for when Upstash is missing or
  fails, and a circuit breaker over the origins.
- With `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` set, Release deploys the edge
  Worker and runs the k6 smoke test through it.
- Train workflow: the input `push_only` creates the Kaggle kernel without running it, so
  that the secret `HF_TOKEN` can be attached first. The Kaggle username is a repository
  variable.
- A Security workflow with `pip-audit`, `npm audit` and dependency review, and mypy in CI.
- The uptime workflow also calls `/v1/models` with a key, so it notices a wrong key or
  origin secret.
- `examples/` with clients for the OpenAI SDK, the native API and curl.
- `.env.example` documents every setting, and a test keeps it complete.
- Documentation of architecture, operations, security and measured performance, the
  community files and this changelog. License notices ship in the image, the web build and
  the published models.

### Changed

- `max_tokens` is lowered to the room left in the context window of the model.
- On Cloud Run a request waits at most 60 s and generates at most 60 s. `ORIGIN_TIMEOUT_MS`
  of the edge is 150 s instead of 60 s, so the edge no longer gives up first.
- Edge Worker: `ORIGINS` is empty by default, so a Worker without it fails instead of
  forwarding to placeholder hosts. A timeout of the last origin is a 504 instead of a 502,
  and an error page of the platform is turned into the JSON error format with `Retry-After`.
- The gate on Kaggle requires a fine-tune to beat its base model by at least 0.005
  (`min_improvement`).
- JSON logs have the field `severity` for Cloud Logging.
- The image applies Debian security updates and contains no pip, setuptools or wheel. The
  Trivy gates fail on fixable HIGH and CRITICAL CVEs.
- New minimum versions: `transformers` 5.20.2, `peft` 0.21.2, `sentencepiece` 0.2.3,
  `datasets` 5.2.0, `pytest` 9.2.0, `pytest-cov` 7.1.0 and `setuptools` 84.2.1.

### Fixed

- A prompt that is longer than the context window (`LLAMACPP_N_CTX`, 2,048 tokens) gets a
  400 `context_length_exceeded` instead of a 500 or an error inside the stream.
- 5xx errors under `/v1` have the type `server_error`.
- Training no longer uses the evaluation set to choose a checkpoint. A part of the training
  file is held back instead (`VALIDATION_FRACTION`, 0.1). No fine-tune had been trained
  before.
- Training on Kaggle works: the pipeline fetches a commit by its SHA, keeps the preinstalled
  torch and removes `torchao`.
- Release deploys the edge also without the Upstash secrets.
- The package and the OpenAPI document report the version of `pyproject.toml`.
- The web UI says whether the base model or a fine-tuned one is live.

### Security

- Request bodies are limited to 64 KiB (413), at the edge and at the origin
  (`MAX_REQUEST_BYTES`).
- Security headers on API responses, and a strict Content-Security-Policy for the web UI.
  The edge removes headers that describe the infrastructure of the origin.
- `API_KEY` set to a placeholder (`disabled`, `none`, `null`, `change-me`) stops the service
  at startup, because it was read as no key. A service without any authentication logs a
  warning.
- Without a database, the log of a rating has the length of the comment and not its text.
- Edge Worker: a request is counted in the isolate when Redis returns an error for the
  counter.
- An overflow of the context window inside a stream is reported with fixed text.

## [2.0.0] - 2026-11-13

Merged in #1.

### Added

- Three engines: llama.cpp with a GGUF for serving on a CPU, torch with a LoRA adapter, and
  remote servers with an OpenAI-compatible API (vLLM, TGI). The model loads once, in the
  background.
- `/v1/chat/completions` and `/v1/models` in OpenAI's format, `/v1/feedback`, and streaming
  with Server-Sent Events on both APIs.
- A limit on parallel generations and a bounded queue. Overload is a 429 with `Retry-After`.
- Hashed API keys per user, usage and feedback in Postgres, and the origin secret
  (`X-Origin-Secret`).
- Retrieval over the FastAPI documentation, with a local index or pgvector, for requests
  that ask for it.
- Prometheus metrics, optional Sentry, a Grafana dashboard with alert rules, and a k6 load
  test.
- A Cloudflare Worker as the edge: key check, rate limits, a shared answer cache in Upstash,
  and failover between origins. It also serves a web UI in React (`web/`).
- Deployment to Cloud Run with Workload Identity Federation, to an Oracle VM behind a
  Cloudflare Tunnel, and to a Hugging Face Space. `docs/DEPLOYMENT.md` describes it.
- An evaluation with a release gate (`eval/baseline.json`), `model-release.json` with the
  pinned weights, and a training pipeline on Kaggle that publishes to the Hugging Face Hub.
- 351 training and 108 evaluation rows, with a check that they do not overlap, and
  `fastapi-assistant data generate`, which drafts rows with Claude for human review.
- An image without torch, installed from a lock with hashes (`requirements/serve.txt`). The
  service takes its port from `PORT` if that is set.
- Workflows for CI, multi-architecture releases, the evaluation gate, training, uptime and
  CodeQL.
- `scripts/setup_secrets.sh`, which creates and stores the secrets of a deployment without
  printing them.

### Changed

- The Release workflow copies GitHub secrets into Google Secret Manager and adds a version
  only when a value changed. `deploy/gcp/bootstrap.sh` no longer generates or prints
  secrets.
- Every secret in the setup script is optional. The placeholder `disabled` counts as unset,
  and a `SENTRY_DSN` that is not a URL leaves Sentry off.
- `ARCHITECTURE.md` is in `docs/`, and the k6 test in `tests/load/`.

### Fixed

- Errors of `/ready`, `/generate` and `/v1` have fixed messages instead of the text of an
  exception.
- Training works with transformers 5.

## [1.0.0] - 2026-07-05

The GitHub release of this version was published on 2026-11-13.

### Added

- The Python package `fastapi_assistant` with a command line, settings from environment
  variables and JSON logging.
- An HTTP API with `/health`, `/ready` and `/generate`, optional authentication with
  `X-API-Key`, CORS, and limits on the generation parameters.
- Tests that need no model and no network, CI on Python 3.10 and 3.11, a Dockerfile without
  root, a Makefile and the MIT license.
- 32 training and 8 evaluation rows.

### Removed

- The LoRA adapter in `outputs/` is no longer tracked. `make train` creates it.

### Fixed

- Inference loads the base model and applies the LoRA adapter with `peft`, instead of
  loading the folder of the adapter as a model.
- Training and inference use the chat template of the tokenizer, and training counts only
  the tokens of the answer in its loss.

## Prototype (untagged) - 2025-11-17

Scripts that fine-tuned TinyLlama-1.1B-Chat with LoRA on 5 training and 2 evaluation rows,
an interactive command line (`main.py`), and the resulting adapter in `outputs/`.

[Unreleased]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.7.0...HEAD
[2.7.0]: https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/compare/v2.6.1...v2.7.0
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
