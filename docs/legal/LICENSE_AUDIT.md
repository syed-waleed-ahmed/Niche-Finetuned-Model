# Third-party license audit

Date: 2026-11-13, at commit `caad7bb`. The inference runtime, the Python dependencies and
the npm dependencies were last checked on 2026-12-23, against the lockfiles on `main`. The
[other images](#container-base-image-and-infrastructure-images) are listed with their
current tags, but were not audited.

This audit lists every third-party component that the project distributes or uses,
the license each one declares, and how that was checked. It is an engineering
inventory, not legal advice. Anything that could not be checked from a primary source
is marked **UNVERIFIED** rather than guessed.

## What the project distributes

| Artifact | Contents relevant to licensing |
| --- | --- |
| This git repository (public on GitHub) | Source code, the dataset (`data/*.jsonl`), eval baselines (model-generated text), docs. |
| Container image (`ghcr.io`, built by `Dockerfile`) | Python 3.11 on Debian (`python:3.11-slim`), the serving dependencies from `requirements/serve.txt` (including a compiled llama.cpp), the project wheel, and by default (`BAKE_RAG_INDEX=true`) the FastAPI documentation index and the embedding model under `/models`. Model weights are **not** included unless the image is built with `BAKE_MODEL=true` (default `false`). |
| Web UI bundle (`web/dist`, served by the Cloudflare Worker) | The React application and its production npm dependencies, bundled by Vite. |
| Cloudflare Worker | Only this project's TypeScript source; it has no runtime npm dependencies. |
| Model artifacts on the Hugging Face Hub | A LoRA adapter and a merged Q4_K_M GGUF, labelled Apache-2.0 by `src/fastapi_assistant/export.py`. Release also keeps a copy of the deployed GGUF, with its NOTICE and the licence text, in a GitHub release. |

Not distributed, and so not listed below: the image that runs the code of evaluated answers
(`eval/sandbox`). CI builds it, uses it and throws it away.

## Verification methods

| Method | Used for |
| --- | --- |
| Hugging Face API, unauthenticated: `HfApi().model_info(repo, revision=...).card_data` and `dataset_info(...)` | Model and dataset licenses (card metadata `license` and `license:*` tags). The GGUF repository was checked at the pinned revision. |
| `fastembed.TextEmbedding.list_supported_models()` (fastembed 0.9.1) | Which Hub repository the embedding model is actually downloaded from. |
| Installed package metadata, `importlib.metadata` in the project's `.venv` (Python 3.11, Windows) | Python packages: `License-Expression`, `License`, license classifiers, and license files in `*.dist-info`. |
| PyPI: the JSON API for the exact version (`license_expression`, `license`, classifiers), and `License-File` in the `METADATA` of one of its wheels | On 2026-12-23, the packages of the inference runtime and of the image whose version had changed since 2026-11-13. Nothing was installed for it. |
| `web/package-lock.json` and `deploy/cloudflare-worker/package-lock.json` (`license` field of every locked package), cross-checked against `node_modules/<pkg>/package.json` | npm packages. |
| GitHub REST API `GET /repos/{owner}/{repo}/license`, and the `LICENSE` file at a specific tag | Upstream repositories (llama.cpp, FastAPI, pre-commit hooks). |

## Models

| Component | Role in this project | Distributed by this project? | License | How verified |
| --- | --- | --- | --- | --- |
| [TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | Base model of releases up to 2.2.0 (the `v2026.11.13-2b04940` fine-tune) | No. Downloaded from the Hub at training time. Its fine-tuned derivative is. | Apache-2.0 | HF API: `card_data.license = apache-2.0`, tag `license:apache-2.0`, not gated (commit `fe8a4ea1`). The repository has no `LICENSE` file; the license is declared in the card metadata only. |
| [TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF), file `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` | Deployed weights of the first base release, and the image's fallback up to 2.2.0 | No by default: downloaded at runtime at revision `52e7645b`. Yes if an image is built with `BAKE_MODEL=true`. | Apache-2.0 | HF API at revision `52e7645ba7c309695bec7ac98f4f005b139cf465`: `card_data.license = apache-2.0`, `base_model = TinyLlama/TinyLlama-1.1B-Chat-v1.0`, not gated. The Hub's LFS SHA-256 for the file equalled the `sha256` in the `model-release.json` of that release. No `LICENSE` file in the repository. |
| [Qwen/Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) | Base model for fine-tuning from 2.3.0 (`base_model_name` in `config.py`, `kaggle/pipeline.py`) | No. Downloaded from the Hub at training time. The fine-tuned derivative is. | Apache-2.0 | HF API at commit `2e1fd397`: `card_data.license = apache-2.0`, tag `license:apache-2.0`, `base_model = Qwen/Qwen2.5-Coder-1.5B`, not gated. The repository has a `LICENSE` file (Apache License 2.0 text). |
| [Qwen/Qwen2.5-Coder-32B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-Coder-32B-Instruct-AWQ) | Writes the training rows, on Kaggle (`MODEL` in `scripts/rows/write.py`) | No. Downloaded from the Hub on Kaggle, at revision `1ed0a614`. What it writes is: the rows of `data/fastapi_qa_train.jsonl`. | Apache-2.0 | HF API on 2026-12-30, at revision `1ed0a614`: `card_data.license = apache-2.0`, tag `license:apache-2.0`, quantized from `Qwen/Qwen2.5-Coder-32B-Instruct`, which declares the same; not gated. No condition for the use of what a model writes was found in the Apache-2.0 license. |
| [Qwen/Qwen2.5-Coder-32B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-32B-Instruct) | Answers the public demo while no origin can be reached (`BACKUP_MODEL` in `deploy/cloudflare-worker/wrangler.toml`) | No. Cloudflare Workers AI hosts it. | Apache-2.0 | HF API on 2027-01-01: `card_data.license = apache-2.0`, not gated. |
| [Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF), file `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | Fallback weights of the image when no fine-tuned release is configured (`Dockerfile`, `deploy/vm/.env.example`) | No by default: downloaded at runtime at revision `f86cb2c1`. Yes if an image is built with `BAKE_MODEL=true`. | Apache-2.0 | HF API at revision `f86cb2c1fa58255f8052cc32aeede1b7482d4361`: `card_data.license = apache-2.0`, `base_model = Qwen/Qwen2.5-Coder-1.5B-Instruct`, not gated, `LICENSE` file present. The Hub's LFS SHA-256 for the file equals `GGUF_SHA256` in the `Dockerfile`. |
| [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | Embedding model for retrieval (`EMBEDDING_MODEL` in `config.py`) | Yes, inside the image when the RAG index is baked (default). | MIT | HF API: `card_data.license = mit`. |
| [Qdrant/bge-small-en-v1.5-onnx-Q](https://huggingface.co/Qdrant/bge-small-en-v1.5-onnx-Q) | The quantized ONNX export of the model above that fastembed actually downloads | Yes, as above. | MIT | fastembed 0.9.1 registry maps `BAAI/bge-small-en-v1.5` to this repository with `license: mit`; HF API: `card_data.license = mit`. fastembed downloads only the model and tokenizer files, and the repository has no `LICENSE` file, so no license text reaches the image. |
| [Qwen2.5-Coder 0.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF) and [7B](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF) Instruct GGUF, [ibm-granite/granite-4.1-3b-GGUF](https://huggingface.co/ibm-granite/granite-4.1-3b-GGUF), and the 1.5B file named above | Answer the questions of the [benchmark](../BENCHMARK.md) in CI (`eval/benchmark/models/`) | No. Downloaded from the Hub in the Benchmark workflow, at the revisions in `eval/benchmark/models/`. Their answers are, in `eval/benchmark/reports/`. | Apache-2.0 | HF API on 2026-12-31, at those revisions: `card_data.license = apache-2.0`. |

Notes on the TinyLlama models (releases up to 2.2.0):

- The TinyLlama card states that it "adopted exactly the same architecture and
  tokenizer as Llama 2". This audit relies on the TinyLlama project's Apache-2.0
  declaration and did not assess the tokenizer's provenance separately.
- Upstream training data listed on the TinyLlama card, checked for information only:

  | Dataset | License (HF API) |
  | --- | --- |
  | `cerebras/SlimPajama-627B` | **UNVERIFIED**: the anonymous API request returned 401. |
  | `bigcode/starcoderdata` | `other`; gated (`auto`), with terms of use. |
  | `HuggingFaceH4/ultrachat_200k` | MIT |
  | `HuggingFaceH4/ultrafeedback_binarized` | MIT |

- The card of TheBloke's GGUF repository lists `OpenAssistant/oasst_top1_2023-08-25`
  (Apache-2.0) instead of the two HuggingFaceH4 datasets. This is a metadata difference
  between the two cards; it does not change the license of either model.

## Documentation used for retrieval and for the training rows

| Component | Role | Distributed? | License | How verified |
| --- | --- | --- | --- | --- |
| FastAPI documentation (`docs/en/docs` and `docs_src`), downloaded from `codeload.github.com/fastapi/fastapi` (`src/fastapi_assistant/docs_corpus.py`) | Retrieval corpus, and the text that the training rows are written from (`scripts/rows/`), both at the tag of the FastAPI version in `requirements/serve.txt` | Yes. With `BAKE_RAG_INDEX=true` (default) the image contains the chunked documentation text (`/models/rag_index/chunks.jsonl`), and retrieved excerpts are placed in prompts. | MIT, "Copyright (c) 2018 Sebastián Ramírez" | `LICENSE` file at tags `0.162.5`, `0.168.4` and `0.169.1`; GitHub API `fastapi/fastapi`: MIT; installed `fastapi` 0.162.5 metadata and PyPI for 0.168.4: `License-Expression: MIT`. The repository license covers the docs directory; no separate docs license was found. |

## Inference runtime

| Component | Version | License | How verified |
| --- | --- | --- | --- |
| llama-cpp-python | 0.3.38 | MIT | PyPI metadata `License: MIT`; on the installed 0.3.36, `LICENSE.md` ("Copyright (c) 2023 Andrei Betlen"); GitHub API `abetlen/llama-cpp-python`: MIT. |
| llama.cpp and ggml (compiled into the llama-cpp-python wheel) | as vendored by 0.3.38 | MIT | GitHub API `ggml-org/llama.cpp`: MIT. The installed package (0.3.36, checked on the local installation) ships only llama-cpp-python's own `LICENSE.md`; llama.cpp's license text is **not** included, so it is not expected in the image either. |
| onnxruntime | 1.32.0 | MIT | PyPI metadata; the installed 1.31.1 shipped `LICENSE` and `ThirdPartyNotices.txt`. |
| fastembed | 0.10.1 | Apache-2.0 | PyPI metadata; ships `LICENSE` and `NOTICE` ("This product includes software developed by Qdrant"). |

## Python dependencies in the container image (`requirements/serve.txt`)

Verified from installed metadata in the project's `.venv` or, for the versions that were
newer on 2026-12-23, from PyPI's metadata. "Files" means a license file is in the
package's `dist-info`, so it is carried into the image.

The version is the one whose license was checked. Dependabot moves the pins in
`requirements/serve.txt` more often than this table is read again, so a pin can be
newer. A package that is missing here fails `tests/test_project_files.py`.

| Package | Version checked | License | Notes |
| --- | --- | --- | --- |
| annotated-doc | 0.0.7 | MIT | files |
| annotated-types | 0.9.0 | MIT | files |
| anyio | 4.16.0 | MIT | files |
| certifi | 2026.11.20 | MPL-2.0 | files; file-level copyleft (see the [obligations](#obligations-and-open-items)) |
| charset-normalizer | 3.5.3 | MIT | files |
| click | 8.5.1 | BSD-3-Clause | files |
| colorama | 0.4.6 | BSD (classifier) | files; Windows only, not in the Linux image |
| diskcache | 5.6.4 | Apache-2.0 | files; see SECURITY.md for advisory PYSEC-2026-2447 |
| fastapi | 0.169.1 | MIT | files |
| fastembed | 0.10.1 | Apache-2.0 | files, including `NOTICE` |
| filelock | 4.7.0 | MIT | files |
| flatbuffers | 26.12.11 | Apache-2.0 | files |
| fsspec | 2026.9.0 | BSD-3-Clause | files |
| h11 | 0.16.0 | MIT | files |
| h2 | 4.4.1 | MIT | files |
| hf-xet | 1.8.2 | Apache-2.0 | files |
| hpack | 4.2.0 | MIT | files |
| httpcore | 1.0.9 | BSD-3-Clause | files |
| httpcore2 | 2.18.2 | BSD-3-Clause | files |
| httptools | 0.9.0 | MIT | files, including vendored http-parser (MIT) and llhttp licenses |
| httpx | 0.29.0 | BSD-3-Clause | files |
| httpx2 | 2.18.2 | BSD-3-Clause | files |
| httpx2-jsfetch | 1.0 | BSD-3-Clause | files; for WebAssembly only, not in the Linux image |
| huggingface-hub | 2.8.0 | Apache-2.0 | files |
| hypercorn | 0.18.0 | MIT | files |
| hyperframe | 6.2.1 | MIT | files |
| idna | 3.22 | BSD-3-Clause | files |
| jinja2 | 3.1.6 | BSD (classifier) | files |
| llama-cpp-python | 0.3.38 | MIT | files; see [Inference runtime](#inference-runtime) |
| loguru | 0.8.0 | MIT (classifier) | files |
| markupsafe | 3.0.4 | BSD-3-Clause | files |
| mmh3 | 5.3.2 | MIT | files |
| numpy | 2.4.6 / 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | files; checked on 2.4.6 (the Python 3.11 pin used by the image) |
| onnxruntime | 1.32.0 | MIT | files and third-party notices; checked on 1.31.1, because the metadata does not name them |
| opentelemetry-api | 1.46.2 | Apache-2.0 | files |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | files |
| pillow | 13.0.0 | MIT-CMU | files |
| priority | 2.0.0 | MIT | files |
| prometheus-client | 0.27.0 | Apache-2.0 AND BSD-2-Clause | files, including `NOTICE` |
| protobuf | 7.37.1 | BSD-3-Clause | files; checked on 7.37.0, because the metadata does not name them |
| psycopg | 3.3.11 | LGPL-3.0-only | files; see the [obligations](#obligations-and-open-items) |
| psycopg-binary | 3.3.11 | LGPL-3.0-only | files; bundles native libraries (see the [obligations](#obligations-and-open-items)) |
| psycopg-pool | 3.3.4 | LGPL-3.0-only | files |
| py-rust-stemmers | 0.1.8 | MIT | no license field in metadata; `LICENSE` file reads "MIT License, Copyright (c) 2024 qdrant" |
| pydantic | 2.14.4 | MIT | files |
| pydantic-core | 2.50.5 | MIT | files |
| pydantic-settings | 2.16.4 | MIT | files |
| python-dotenv | 1.2.5 | BSD-3-Clause | files |
| pyyaml | 6.0.5 | MIT | files |
| requests | 2.34.2 | Apache-2.0 | files, including `NOTICE` |
| sentry-sdk | 3.1.0 | MIT | files |
| starlette | 1.11.2 | BSD-3-Clause | files |
| tokenizers | 1.0.1 | Apache-2.0 | metadata of the wheel: `License-Expression: Apache-2.0` and `License-File: LICENSE` |
| tqdm | 4.70.2 | MPL-2.0 AND MIT | files |
| truststore | 0.10.5 | MIT | files |
| typing-extensions | 4.16.0 | PSF-2.0 | files |
| typing-inspection | 0.4.5 | MIT | files |
| tzdata | 2026.6 | Apache-2.0 | files; Windows only, not in the Linux image |
| urllib3 | 2.8.1 | MIT | files |
| uvicorn | 0.58.0 | BSD-3-Clause | files |
| uvloop | 0.24.0 | MIT, Apache-2.0 (classifiers) | files (`LICENSE-MIT` and `LICENSE-APACHE`); Linux and macOS only, so checked on PyPI's metadata |
| watchfiles | 1.3.0 | MIT | files |
| websockets | 17.4 | BSD-3-Clause | files |
| win32-setctime | 1.2.1 | MIT | files; Windows only, not in the Linux image |
| wsproto | 1.3.2 | MIT | files |

## Python dependencies used but not distributed

These are installed for training, for development, or on Kaggle to have the training rows
written, not in the production image.

| Package | Version checked | License | Extra |
| --- | --- | --- | --- |
| torch | 2.15.0+cu132 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib | `torch`, `train` |
| transformers | 5.27.1 | Apache-2.0 | `torch`, `train` |
| peft | 0.22.0 | Apache-2.0 | `torch`, `train` |
| accelerate | 1.16.0 | Apache-2.0 | `torch`, `train` |
| sentencepiece | 0.2.3 | Apache-2.0 | `torch`, `train` |
| datasets | 5.2.0 | Apache-2.0 | `train` |
| vllm | 0.32.0 | Apache-2.0 | none: installed by `kaggle/rows.py` on Kaggle, where it runs the model that writes the training rows |
| openai | 3.68.0 | Apache-2.0 | `dev` (runs `examples/openai_sdk.py` in the tests) |
| mcp | 2.4.1 | MIT | `dev` (the official client, run by `tests/test_mcp.py`) |
| ruff | 0.17.7 | MIT | `dev` |
| pyflakes | 4.1.0 | MIT | `dev` (the rules for written training rows, `scripts/rows/rules.py`) |

Pre-commit hooks (`.pre-commit-config.yaml`), checked with the GitHub API:
`astral-sh/ruff-pre-commit` Apache-2.0, `pre-commit/pre-commit-hooks` MIT,
`gitleaks/gitleaks` MIT, and `pre-commit/pre-commit` MIT. Other development tools
(pytest, pytest-cov, mypy) were not audited; they are not distributed.

## npm dependencies

### Web UI (`web/`): bundled into `web/dist` and served to browsers

Direct production dependencies:

| Package | Locked version | License |
| --- | --- | --- |
| react | 19.3.1 | MIT |
| react-dom | 19.3.1 | MIT |
| react-markdown | 10.1.0 | MIT |
| rehype-highlight | 7.0.2 | MIT |
| remark-gfm | 4.0.1 | MIT |
| highlight.js | 11.13.0 | BSD-3-Clause |
| @fontsource-variable/red-hat-text | 5.3.1 | OFL-1.1 |
| @fontsource-variable/red-hat-mono | 5.3.1 | OFL-1.1 |

The full production tree in `web/package-lock.json` has 112 packages: 107 MIT, 2
BSD-3-Clause (`highlight.js` 11.13.0, and 11.11.2 nested under `lowlight`), 2 OFL-1.1
(the two Red Hat font packages) and 1 ISC
(`@ungap/structured-clone` 1.4.0). No package lacks a license field.

Development dependencies (Vite, Vitest, TypeScript, jsdom, Testing Library) are not
bundled into `web/dist`. Direct ones checked: vite MIT, vitest MIT, typescript
Apache-2.0, jsdom MIT, `@vitejs/plugin-react` MIT, `@testing-library/react` MIT.

### Edge Worker (`deploy/cloudflare-worker/`)

No production dependencies: every import in `src/` is a relative import of the
project's own modules, and the lockfile has no non-development packages. Development
tooling from the lockfile: wrangler 4.176.2 (MIT OR Apache-2.0),
`@cloudflare/workers-types` 5.20261217.1 (MIT OR Apache-2.0), vitest 5.1.2 (MIT),
typescript 7.1.2 (Apache-2.0).

## Container base image and infrastructure images

| Component | Distributed? | License | Status |
| --- | --- | --- | --- |
| `python:3.11-slim` base image (CPython and Debian packages, plus `libgomp1` installed by the `Dockerfile`) | Yes, as the base layers of the published image | CPython: PSF-2.0. Debian packages: various. | **UNVERIFIED**: the Debian package licenses were not inventoried. |
| `pgvector/pgvector:pg16` (`docker-compose.yml`), `cloudflare/cloudflared:2026.12.2` and `grafana/alloy:v1.23.0` (`deploy/vm/docker-compose.yml`) | No. Users pull them from their registries. | Not audited | Not redistributed by this project. |

## Obligations and open items

### Apache-2.0 (Qwen and TinyLlama weights, GGUF quantizations, fastembed, requests, and others)

- Redistribution must include a copy of the Apache-2.0 license, keep copyright,
  patent, trademark and attribution notices, carry any `NOTICE` file, and mark
  modified files as changed.
- **Deployed weights:** not in the default image. Release publishes a copy in the GitHub
  release `weights-<model version>`, with the `NOTICE` and the Apache-2.0 text. The deployed
  release, `v2026.11.14-72d6b37`, and the image's fallback
  both derive from Qwen2.5-Coder-1.5B-Instruct. An image built with `BAKE_MODEL=true`
  must add the Apache-2.0 text and the attribution to the Qwen team, Alibaba Cloud (the
  Qwen repositories have a `LICENSE` file to copy, and the fine-tune's NOTICE carries
  the attribution). For an image of one of the earlier TinyLlama releases, the
  attribution is to TinyLlama and TheBloke, whose Hub repositories have no `LICENSE`
  file to copy.
- **Fine-tuned weights: resolved.** The merged GGUF and the adapter are derivatives of
  their base model: Qwen2.5-Coder-1.5B-Instruct for the deployed release, TinyLlama
  for `v2026.11.13-2b04940`. `export.write_model_card` adds a license and
  attribution section (Apache-2.0, the base model, and a statement of the
  modification) and writes a `NOTICE` file into the published folder; covered by
  `tests/test_export.py`.
- **Python packages:** their `LICENSE` and `NOTICE` files are carried in `dist-info`
  inside the image.

### MIT, BSD and ISC (notice-preserving licenses)

- **Web UI bundle: resolved.** `web/scripts/notices.mjs` runs before every
  `npm run build` and writes `THIRD_PARTY_NOTICES.txt` (the license file of each of the
  112 production packages) into `web/dist`, served next to the app.
- **FastAPI documentation, embedding model and llama.cpp in the image: resolved.**
  `THIRD_PARTY_NOTICES.md` at the repository root carries the upstream license texts
  (llama.cpp and FastAPI fetched verbatim from their repositories; the standard MIT
  text for `bge-small-en-v1.5`, whose repositories have no license file), and the
  Dockerfile copies it with `LICENSE` to `/usr/share/doc/fastapi-assistant/`.
- **Project code:** MIT, "Copyright (c) 2026 Syed Waleed Ahmed". The `Dockerfile`
  copies `LICENSE` into the build stage, where setuptools includes it in the project
  wheel by default.

### OFL-1.1 (Red Hat Text and Red Hat Mono, in the web UI bundle)

- **Resolved.** Vite copies the fonts' woff2 files from
  `@fontsource-variable/red-hat-text` and `@fontsource-variable/red-hat-mono` into
  `web/dist/assets`. The OFL allows bundling them with software as long as the
  copyright notice and the license travel with them and the fonts are not sold on
  their own. Each package's `LICENSE` (the copyright line of The Red Hat Project
  Authors and the full OFL text) is one of the files `web/scripts/notices.mjs` writes
  into `THIRD_PARTY_NOTICES.txt`. The copyright lines declare no Reserved Font Name.

### LGPL-3.0 (psycopg, psycopg-binary, psycopg-pool)

The packages are distributed unmodified, as separately installed Python packages that
a user can replace, and their license texts are in `dist-info`. That is consistent
with the LGPL's conditions for unmodified use. `psycopg-binary` also bundles native
libraries (`libpq` and its dependencies); their individual licenses were **not**
verified.

### MPL-2.0 (certifi, tqdm)

File-level copyleft. Distributed unmodified with their license files; the source is
available from PyPI. No action is needed unless these files are modified.

### Dataset (`data/*.jsonl`)

- The dataset is already public in this repository under the repository's MIT
  license.
- **Training rows.** `data/fastapi_qa_train.jsonl` was written by Qwen2.5-Coder-32B-Instruct
  (Apache-2.0, see [Models](#models)) from the FastAPI documentation at version 0.168.4 (MIT),
  and programs chose the rows (`scripts/rows/`, see
  [Training rows](../architecture/MODEL_PIPELINE.md#training-rows)). No condition for the use
  of what the model writes was found in its license.
- **Documentation content in the rows.** The answers follow the examples of the
  documentation, and the rows with documentation in `input` contain excerpts of it. MIT
  permits this use with attribution: `THIRD_PARTY_NOTICES.md` carries the notice of the FastAPI
  documentation and names the file. A separate publication of the dataset must carry it too.
- **The rows before them.** The deployed model was trained on the 502 rows that the file had
  at commit `72d6b37`, which are no longer in it. They were written for this project with AI
  assistance: the commit that added most of them (`3092ad9`) is co-authored with Claude, and
  the project described the data then as "hand-written and Claude-drafted pairs from the
  pinned docs". Rows 352 to 502 were written by Claude agents from the FastAPI 0.162.5
  tutorial and advanced-guide topics, without access to the eval set. The data files did not
  record which rows were drafted.
- The first 108 evaluation questions came with those rows. 166 evaluation and 32 behavior
  questions (#156), 96 development questions (#161) and 300 scope questions (#166) were added
  on 28 and 29 December 2026, written for this project with AI assistance. None is a
  training row.
- **Open: model-provider terms.** Whether the terms that governed the use of Claude allow its
  output to be used as training data for another model concerns the 502 earlier rows, and so
  the deployed weights. It also matters if the evaluation, development, behavior and scope
  questions are published as a dataset of their own, because others could train on them. The
  owner should settle this before such data or fine-tuned weights are published as standalone
  artifacts. The training rows of today do not depend on it.
- The eval baselines contain model-generated text: `eval/baseline.json` from the
  Apache-2.0 Qwen2.5-Coder-1.5B-Instruct fine-tune, `eval/baseline-rag.json` from the
  Apache-2.0 TinyLlama model. No restriction on outputs was found in the Apache-2.0
  license.

## Publication clearance

| Artifact | Status |
| --- | --- |
| Source code (MIT) | Cleared. |
| Container image | Cleared for the notices in the [obligations](#obligations-and-open-items) (shipped in `/usr/share/doc/fastapi-assistant/`). The Debian layer inventory and `psycopg-binary` native libraries remain UNVERIFIED. |
| Web UI bundle | Cleared: `THIRD_PARTY_NOTICES.txt` ships with `web/dist`. |
| Deployed GGUF | Cleared: the copy in the GitHub release has the `NOTICE` and the Apache-2.0 text. An image built with `BAKE_MODEL=true` must add both itself. |
| Fine-tuned adapter and GGUF (published on the Hugging Face Hub) | Permitted under Apache-2.0 with the obligations above (license text, attribution, statement of changes). Also depends on the open item about model-provider terms under [Dataset](#dataset-datajsonl), because the deployed model was trained on the earlier rows. |
| Training rows as a standalone release (for example on the Hugging Face Hub) | Permitted with the notice of the FastAPI documentation (MIT). |
| The other data files, and the earlier training rows, as a standalone release | **Not cleared.** Open: model-provider terms. |
