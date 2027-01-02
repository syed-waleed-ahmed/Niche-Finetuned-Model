---
description: "License audit: every third-party component that the project distributes or uses, its license, how it was checked, and the open items."
---

# Third-party license audit

This page lists every third-party component that the project distributes or uses, the
license that it declares, and how that was checked. It is for reviewers and for anyone who
wants to redistribute the code, the image, the weights or the data. It is an engineering
inventory, not legal advice.

| Part | Last checked |
| --- | --- |
| Whole inventory | 2026-11-13, at commit `caad7bb` |
| Inference runtime, Python and npm packages | 2026-12-23, against the lock files on `main`; single packages later, with the update of their pin |
| Models | In November 2026, or at the date in their row |

What could not be checked from a primary source is marked **UNVERIFIED**.

## What the project distributes

| Artifact | Third-party content |
| --- | --- |
| Git repository (public on GitHub) | The dataset (`data/*.jsonl`) and evaluation reports with text that models wrote |
| Container image (`ghcr.io`, built by `Dockerfile`) | Python 3.11 on Debian (`python:3.11-slim`), the packages of `requirements/serve.txt` with a compiled llama.cpp, and by default (`BAKE_RAG_INDEX=true`) the index of the FastAPI documentation and the embedding model under `/models`. Model weights only if it is built with `BAKE_MODEL=true` (default `false`). |
| Web UI (`web/dist`, served by the edge Worker) | The production npm packages, bundled by Vite |
| Edge Worker | None: it has no npm packages at run time |
| Model files on the Hugging Face Hub, and a copy of the deployed GGUF in a GitHub release | A LoRA adapter and a merged Q4_K_M GGUF, labelled Apache-2.0 by `src/fastapi_assistant/export.py`. The GitHub release holds the `NOTICE` and the license text too. |

The image that runs the code of evaluated answers (`eval/sandbox`) is not distributed. CI
builds it, uses it and discards it.

## How the licenses were checked

| Source | Used for |
| --- | --- |
| Hugging Face API without an account: `model_info(repo, revision=...).card_data` and `dataset_info(...)` | Models and datasets: the `license` of the card and the `license:*` tags |
| `fastembed.TextEmbedding.list_supported_models()` (fastembed 0.9.1) | The Hub repository that the embedding model is downloaded from |
| Metadata of the installed packages, read with `importlib.metadata` (Python 3.11, Windows) | Python packages: `License-Expression`, `License`, classifiers, and license files in `*.dist-info` |
| PyPI: the JSON API for the exact version, and `License-File` in the `METADATA` of one wheel | On 2026-12-23: packages of the runtime and the image with a newer version than on 2026-11-13. Nothing was installed for it. |
| `license` field of every package in `web/package-lock.json` and `deploy/cloudflare-worker/package-lock.json`, compared with the installed `package.json` | npm packages |
| GitHub API `GET /repos/{owner}/{repo}/license`, and the `LICENSE` file at a tag | llama.cpp, FastAPI, pre-commit hooks |

## Models

| Component | Role | Distributed by this project? | License | How verified |
| --- | --- | --- | --- | --- |
| [Qwen/Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) | Base model of the fine-tune from 2.3.0 on (`base_model_name` in `config.py`, `kaggle/pipeline.py`) | No, training downloads it. The fine-tune derived from it is distributed. | Apache-2.0 | Hugging Face API at commit `2e1fd397`: `license: apache-2.0`, base model `Qwen/Qwen2.5-Coder-1.5B`, not gated. The repository has a `LICENSE` file with the Apache License 2.0. |
| [Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF), file `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | Weights of the image when no fine-tuned release is configured (`Dockerfile`, `deploy/vm/.env.example`) | Only in an image built with `BAKE_MODEL=true`. Otherwise it is downloaded at the start, at revision `f86cb2c1`. | Apache-2.0 | Hugging Face API at revision `f86cb2c1fa58255f8052cc32aeede1b7482d4361`: `license: apache-2.0`, not gated, `LICENSE` file present. The SHA-256 on the Hub equals `GGUF_SHA256` in the `Dockerfile`. |
| [Qwen/Qwen2.5-Coder-32B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-Coder-32B-Instruct-AWQ) | Writes the training rows on Kaggle (`MODEL` in `scripts/rows/write.py`) | No. What it writes is: the rows of `data/fastapi_qa_train.jsonl`. | Apache-2.0 | Hugging Face API on 2026-12-30 at revision `1ed0a614`: `license: apache-2.0`, quantized from `Qwen/Qwen2.5-Coder-32B-Instruct`, which declares the same, not gated. No condition for the use of what a model writes was found in the Apache-2.0 license. |
| [Qwen/Qwen2.5-Coder-32B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-32B-Instruct) | Backup model of the public demo (`BACKUP_MODEL` in `deploy/cloudflare-worker/wrangler.toml`) | No. Cloudflare Workers AI hosts it. | Apache-2.0 | Hugging Face API on 2027-01-01: `license: apache-2.0`, not gated. |
| [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | Embedding model of the documentation search (`EMBEDDING_MODEL`) | Yes, in the image when the index is built in (default) | MIT | Hugging Face API: `license: mit` |
| [Qdrant/bge-small-en-v1.5-onnx-Q](https://huggingface.co/Qdrant/bge-small-en-v1.5-onnx-Q) | The quantized ONNX export of it that fastembed downloads | Yes, as above | MIT | The registry of fastembed 0.9.1 names this repository with `license: mit`, and so does the Hugging Face API. The repository has no `LICENSE` file, so fastembed brings no license text into the image. |
| [Qwen2.5-Coder 0.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF) and [7B](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF) Instruct GGUF, [ibm-granite/granite-4.1-3b-GGUF](https://huggingface.co/ibm-granite/granite-4.1-3b-GGUF), and the 1.5B file above | Answer the questions of the [benchmark](../BENCHMARK.md) in CI | No. Their answers are, in `eval/benchmark/reports/`. | Apache-2.0 | Hugging Face API on 2026-12-31, at the revisions in `eval/benchmark/models/`: `license: apache-2.0` |
| [TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | Base model of the releases up to 2.2.0 (fine-tune `v2026.11.13-2b04940`) | No, training downloaded it. The fine-tune derived from it is distributed. | Apache-2.0 | Hugging Face API at commit `fe8a4ea1`: `license: apache-2.0`, not gated. The license is declared in the card only, there is no `LICENSE` file. |
| [TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF), file `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` | Weights of the first release, and of the image up to 2.2.0 | Only in an image built with `BAKE_MODEL=true`. Otherwise it was downloaded at the start, at revision `52e7645b`. | Apache-2.0 | Hugging Face API at revision `52e7645ba7c309695bec7ac98f4f005b139cf465`: `license: apache-2.0`, base model `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, not gated, no `LICENSE` file. The SHA-256 on the Hub equalled the one in the `model-release.json` of that release. |

### Notes on TinyLlama

- Its card says that it "adopted exactly the same architecture and tokenizer as Llama 2".
  This audit relies on the Apache-2.0 declaration of the TinyLlama project and did not look
  into the origin of the tokenizer.
- The card of TheBloke's repository lists `OpenAssistant/oasst_top1_2023-08-25` (Apache-2.0)
  instead of the two HuggingFaceH4 datasets below. The license of either model does not
  change with that.
- The training data that the TinyLlama card lists, for information:

| Dataset | License (Hugging Face API) |
| --- | --- |
| `cerebras/SlimPajama-627B` | **UNVERIFIED**: the request without an account returned 401. |
| `bigcode/starcoderdata` | `other`; gated (`auto`), with terms of use |
| `HuggingFaceH4/ultrachat_200k` | MIT |
| `HuggingFaceH4/ultrafeedback_binarized` | MIT |

## FastAPI documentation

| | |
| --- | --- |
| Content | `docs/en/docs` and `docs_src` of `fastapi/fastapi`, downloaded by `src/fastapi_assistant/docs_corpus.py` at the tag of the FastAPI version in `requirements/serve.txt` |
| Role | Text of the documentation search, and the source that the training rows are written from (`scripts/rows/`) |
| Distributed | Yes. The image contains the text in passages (`/models/rag_index/chunks.jsonl`) with `BAKE_RAG_INDEX=true` (default), and prompts contain excerpts. |
| License | MIT, "Copyright (c) 2018 Sebastián Ramírez" |
| How verified | `LICENSE` at the tags `0.162.5`, `0.168.4` and `0.169.1`; GitHub API: MIT; metadata of `fastapi` 0.162.5 (installed) and 0.168.4 (PyPI): `License-Expression: MIT`. The license of the repository covers the documentation. No separate one was found. |

## Inference runtime

| Component | Version | License | How verified |
| --- | --- | --- | --- |
| llama-cpp-python | 0.3.38 | MIT | PyPI: `License: MIT`. The installed 0.3.36 has `LICENSE.md` ("Copyright (c) 2023 Andrei Betlen"). GitHub API: MIT. |
| llama.cpp and ggml, compiled into its wheel | As included in 0.3.38 | MIT | GitHub API `ggml-org/llama.cpp`: MIT. The installed package (0.3.36) has only the `LICENSE.md` of llama-cpp-python and **not** the license text of llama.cpp, so the image is not expected to have it from there either. |
| onnxruntime | 1.32.0 | MIT | PyPI. The installed 1.31.1 had `LICENSE` and `ThirdPartyNotices.txt`. |
| fastembed | 0.10.1 | Apache-2.0 | PyPI. It has `LICENSE` and `NOTICE` ("This product includes software developed by Qdrant"). |

## Python dependencies in the container image (`requirements/serve.txt`)

"Files" means that a license file is in the `dist-info` of the package, so the image carries
it.

The version is the one whose license was checked. Dependabot moves the pins more often than
this table is read again, so a pin can be newer. `tests/test_project_files.py` fails when a
package of the lock has no row here.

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

## Python packages that are not distributed

They are used for training, for development, or on Kaggle to write the training rows.

| Package | Version checked | License | Extra |
| --- | --- | --- | --- |
| torch | 2.15.0+cu132 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib | `torch`, `train` |
| transformers | 5.27.1 | Apache-2.0 | `torch`, `train` |
| peft | 0.22.0 | Apache-2.0 | `torch`, `train` |
| accelerate | 1.16.0 | Apache-2.0 | `torch`, `train` |
| sentencepiece | 0.2.3 | Apache-2.0 | `torch`, `train` |
| datasets | 5.2.0 | Apache-2.0 | `train` |
| vllm | 0.32.0 | Apache-2.0 | none: `kaggle/rows.py` installs it on Kaggle, where it runs the model that writes the training rows |
| openai | 3.68.0 | Apache-2.0 | `dev` (`examples/openai_sdk.py` in the tests) |
| mcp | 2.4.1 | MIT | `dev` (`tests/test_mcp.py`) |
| ruff | 0.17.7 | MIT | `dev` |
| pyflakes | 4.1.0 | MIT | `dev` (`scripts/rows/rules.py`) |

Pre-commit and its hooks, checked with the GitHub API: `pre-commit/pre-commit` MIT,
`pre-commit/pre-commit-hooks` MIT, `astral-sh/ruff-pre-commit` Apache-2.0,
`gitleaks/gitleaks` MIT. The development tools pytest, pytest-cov and mypy were not audited.

## npm packages

### Web UI

Direct production dependencies of `web/`, bundled into `web/dist`:

| Package | Version checked | License |
| --- | --- | --- |
| react | 19.3.1 | MIT |
| react-dom | 19.3.1 | MIT |
| react-markdown | 10.1.0 | MIT |
| rehype-highlight | 7.0.2 | MIT |
| remark-gfm | 4.0.1 | MIT |
| highlight.js | 11.13.0 | BSD-3-Clause |
| @fontsource-variable/red-hat-text | 5.3.1 | OFL-1.1 |
| @fontsource-variable/red-hat-mono | 5.3.1 | OFL-1.1 |

The lock pins version 6.0.0 of both font packages, and its `license` field says OFL-1.1 as
well. Their license files were read at 5.3.1.

The whole production tree has 112 packages, each with a license field:

| License | Packages |
| --- | --- |
| MIT | 107 |
| BSD-3-Clause | 2: `highlight.js` 11.13.0, and 11.11.2 under `lowlight` |
| OFL-1.1 | 2: the Red Hat font packages |
| ISC | 1: `@ungap/structured-clone` 1.4.0 |

Development dependencies are not bundled. Checked: vite, vitest, jsdom,
`@vitejs/plugin-react` and `@testing-library/react` are MIT, typescript is Apache-2.0.

### Edge Worker

`deploy/cloudflare-worker/` has no production dependencies: `src/` imports only its own
modules. Development tools in the lock file, at the version checked: wrangler 4.176.2 (MIT
OR Apache-2.0), `@cloudflare/workers-types` 5.20261217.1 (MIT OR Apache-2.0), vitest 5.1.2
(MIT), typescript 7.1.2 (Apache-2.0).

## Base image and other images

| Image | Distributed? | License | Status |
| --- | --- | --- | --- |
| `python:3.11-slim`, with `libgomp1` from Debian | Yes, as the base layers of the published image | CPython: PSF-2.0. Debian packages: various. | **UNVERIFIED**: the licenses of the Debian packages were not inventoried. |
| `pgvector/pgvector:pg16` (`docker-compose.yml`) | No, users pull it | Not audited | Not redistributed |
| `cloudflare/cloudflared:2026.12.2`, `grafana/alloy:v1.23.0` (`deploy/vm/docker-compose.yml`) | No, users pull them | Not audited | Not redistributed |

## Obligations and open items

| License | Components | Status |
| --- | --- | --- |
| [Apache-2.0](#apache-20) | Qwen and TinyLlama weights and their GGUF files, fastembed, requests and others | Resolved for the published weights. An image with `BAKE_MODEL=true` must add the notices. |
| [MIT, BSD and ISC](#mit-bsd-and-isc) | llama.cpp, FastAPI documentation, embedding model, most packages | Resolved |
| [OFL-1.1](#ofl-11) | Red Hat Text and Red Hat Mono in the web UI | Resolved |
| [LGPL-3.0](#lgpl-30) | psycopg, psycopg-binary, psycopg-pool | Consistent with unmodified use. The native libraries in `psycopg-binary` are **not verified**. |
| [MPL-2.0](#mpl-20) | certifi, tqdm | No action needed |
| [Dataset](#dataset) | `data/*.jsonl` | **Open**: terms of model providers |

### Apache-2.0

Redistribution needs a copy of the license, the copyright, patent, trademark and attribution
notices, every `NOTICE` file, and a statement that changed files were changed.

- **Published weights.** The adapter and the merged GGUF are derivatives of their base
  model: Qwen2.5-Coder-1.5B-Instruct for the deployed release `v2026.11.14-72d6b37`,
  TinyLlama for `v2026.11.13-2b04940`. `export.write_model_card` writes the license, the
  base model and the statement of the modification into the card, and a `NOTICE` file into
  the published folder (`tests/test_export.py`).
- **Copy in the GitHub release** `weights-<model version>`. Release adds the `NOTICE` and
  the Apache-2.0 text.
- **Images with weights inside** (`BAKE_MODEL=true`). Whoever publishes one must add the
  Apache-2.0 text and the attribution to the Qwen team, Alibaba Cloud. The Qwen repositories
  have a `LICENSE` file to copy, and the `NOTICE` of the fine-tune has the attribution. With
  a TinyLlama release, the attribution is to TinyLlama and TheBloke, whose repositories have
  no `LICENSE` file.
- **Python packages.** Their `LICENSE` and `NOTICE` files are in `dist-info` in the image.

### MIT, BSD and ISC

These licenses ask that their notice stays with the software.

- **Web UI.** `web/scripts/notices.mjs` runs before every `npm run build` and writes
  `THIRD_PARTY_NOTICES.txt` with the license file of each of the 112 production packages. It
  is served next to the web UI.
- **llama.cpp, FastAPI documentation and embedding model in the image.**
  [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md) carries the license texts:
  llama.cpp and FastAPI verbatim from their repositories, and the standard MIT text for
  `bge-small-en-v1.5`, whose repositories have no license file. The `Dockerfile` copies it
  with `LICENSE` to `/usr/share/doc/fastapi-assistant/`.
- **This project.** MIT, "Copyright (c) 2026 Syed Waleed Ahmed". `LICENSE` is in the build
  stage of the `Dockerfile`, where setuptools includes it in the wheel by default.

### OFL-1.1

Vite copies the woff2 files of both Red Hat font packages into `web/dist/assets`. The OFL
allows fonts to be bundled with software if the copyright notice and the license come with
them and the fonts are not sold on their own. The `LICENSE` of each package, with the
copyright line of The Red Hat Project Authors and the full OFL text, is part of
`THIRD_PARTY_NOTICES.txt`. The copyright lines declare no Reserved Font Name.

### LGPL-3.0

The image has the packages unmodified, as separately installed Python packages that a user
can replace, with their license texts in `dist-info`. That is consistent with the conditions
of the LGPL for unmodified use. `psycopg-binary` also contains native libraries (`libpq` and
its dependencies). Their licenses were **not** verified.

### MPL-2.0

The copyleft applies to single files. The packages are distributed unmodified with their
license files, and the source is available from PyPI. Nothing is to be done unless these
files are modified.

### Dataset

The dataset is public in this repository under its MIT license.

| Data | Written by |
| --- | --- |
| `data/fastapi_qa_train.jsonl` | Qwen2.5-Coder-32B-Instruct (Apache-2.0, see [Models](#models)), from the FastAPI documentation at version 0.168.4 (MIT). Programs chose the rows (`scripts/rows/`, see [Training rows](../architecture/MODEL_PIPELINE.md#training-rows)). |
| The 502 rows that the deployed model was trained on, in that file at commit `72d6b37` and not in it today | Written for this project with AI assistance. The commit that added most of them (`3092ad9`) is co-authored with Claude, and the project described the data then as "hand-written and Claude-drafted pairs from the pinned docs". Claude agents wrote rows 352 to 502 from the topics of the tutorial and the advanced guide of FastAPI 0.162.5, without access to the evaluation set. The files did not record which rows were drafted. |
| The first 108 evaluation questions | Came with those rows |
| 166 evaluation and 32 behavior questions (#156), 96 development questions (#161), 300 scope questions (#166) | Written for this project with AI assistance, on 28 and 29 December 2026. None is a training row. |
| Answers in `eval/` | Models under Apache-2.0: Qwen2.5-Coder-1.5B-Instruct and fine-tunes of it (`baseline.json`, `reference/`), TinyLlama (`baseline-rag.json`), and the models of the benchmark. No restriction on outputs was found in the license. |

- **FastAPI documentation in the training rows.** The answers follow its examples, and rows
  with documentation in `input` contain excerpts. MIT permits this with attribution.
  `THIRD_PARTY_NOTICES.md` carries the notice and names the file, and a separate publication
  of the dataset must carry it too.
- **Open: terms of model providers.** It is not settled whether the terms that governed the
  use of Claude allow its output to be used as training data for another model. This
  concerns the 502 earlier rows, and so the deployed weights. It also matters if the
  evaluation, development, behavior and scope questions are published as a dataset of their
  own, because others could train on them. The owner should settle it before such data or
  fine-tuned weights are published as standalone artifacts. The training rows of today do
  not depend on it.

## Publication clearance

| Artifact | Status |
| --- | --- |
| Source code (MIT) | Cleared |
| Container image | Cleared for the notices, which are in `/usr/share/doc/fastapi-assistant/`. The Debian layers and the native libraries in `psycopg-binary` remain **UNVERIFIED**. |
| Web UI | Cleared: `THIRD_PARTY_NOTICES.txt` comes with `web/dist`. |
| Copy of the deployed GGUF in the GitHub release | Cleared: it has the `NOTICE` and the Apache-2.0 text. |
| Image with `BAKE_MODEL=true` | Whoever publishes it must add both. |
| Adapter and GGUF on the Hugging Face Hub | Permitted under Apache-2.0 with the license text, the attribution and the statement of changes. Depends also on the [open item](#dataset) about the terms of model providers, because the deployed model was trained on the earlier rows. |
| Training rows as a standalone release | Permitted with the notice of the FastAPI documentation (MIT) |
| The other data files, and the earlier training rows, as a standalone release | **Not cleared.** Open: terms of model providers |
