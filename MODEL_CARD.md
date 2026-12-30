---
language:
  - en
license: apache-2.0
base_model: Qwen/Qwen2.5-Coder-1.5B-Instruct
pipeline_tag: text-generation
tags:
  - fastapi
  - python
  - code
  - gguf
  - llama-cpp
  - lora
---

# Model card: FastAPI Niche Assistant

A small language model that answers questions about the
[FastAPI](https://fastapi.tiangolo.com/) web framework, served by the
`fastapi-assistant` service in this repository.

**The deployed model is `v2026.11.14-72d6b37`**, a LoRA fine-tune of
Qwen2.5-Coder-1.5B-Instruct, merged and quantized to GGUF. It passed both
[release gates](#how-the-release-was-made). It is a 1.5B model and often wrong; see
[Limitations and risks](#limitations-and-risks).

| Repository on the Hugging Face Hub | Contents |
| --- | --- |
| [syed-waleed-ahmed/fastapi-assistant-gguf](https://huggingface.co/syed-waleed-ahmed/fastapi-assistant-gguf) | The served weights: the merged model as a Q4_K_M GGUF |
| [syed-waleed-ahmed/fastapi-assistant-lora](https://huggingface.co/syed-waleed-ahmed/fastapi-assistant-lora) | The LoRA adapter, for use with `transformers` and `peft` |

Both are tagged `v2026.11.14-72d6b37`; the tag is the release.

## Model details

| Field | Value |
| --- | --- |
| Project | FastAPI Niche Assistant, by Syed Waleed Ahmed |
| Base model | [Qwen/Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct), by the Qwen team, Alibaba Cloud |
| Architecture | Decoder-only transformer (Qwen2 architecture), about 1.5B parameters |
| Upstream training data | Described on the base model's card; not audited by this project |
| Language | English |
| Weights license | Apache-2.0 (see [License](#license)) |
| Code license | MIT ([LICENSE](LICENSE)) |

### Deployed artifact

The deployed weights are pinned in [`model-release.json`](model-release.json):

| Field | Value |
| --- | --- |
| `model_version` | `v2026.11.14-72d6b37` |
| `finetuned` | `true` |
| Adapter | [syed-waleed-ahmed/fastapi-assistant-lora](https://huggingface.co/syed-waleed-ahmed/fastapi-assistant-lora) at tag `v2026.11.14-72d6b37` (`adapter_model.safetensors`, 73,911,112 bytes) |
| Repository | [syed-waleed-ahmed/fastapi-assistant-gguf](https://huggingface.co/syed-waleed-ahmed/fastapi-assistant-gguf) |
| File | `model-Q4_K_M.gguf` (986,048,160 bytes, about 0.99 GB) |
| Revision | tag `v2026.11.14-72d6b37` |
| SHA-256 | `a35c951777b7b791d7d8f372a9ff664118b7c37e72625bee03a93fbd0e9d4697` |
| Quantization | Q4_K_M, 4-bit, made with llama.cpp's `llama-quantize` from an fp16 GGUF of the merged model |
| Chat format | The ChatML chat template embedded in the GGUF (the manifest sets no `chat_format`), the same template used in training; see the stop sequences below |
| Runtime | llama.cpp through `llama-cpp-python` on CPU; context window 2,048 tokens by default (`LLAMACPP_N_CTX`) |

The service downloads the file at the pinned revision and, with `GGUF_SHA256` set (as
`fastapi-assistant export env model-release.json` does), refuses to load it if its
SHA-256 differs from the value above. The llama.cpp and remote engines stop at
`prompts.STOP_SEQUENCES`, which lists both the ChatML role markers (`<|im_end|>`,
`<|im_start|>`) and the Zephyr-style ones of TinyLlama (`<|user|>`, `<|system|>`,
`<|assistant|>`), so a rollback to a [TinyLlama release](#previous-releases) serves
correctly too.

The model has been live since 2026-11-15; `/health` reports its `model_version` and
`"uses_adapter":true`. When no release is configured, the image falls back to the official
Qwen Q4_K_M GGUF (`Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF`, pinned in the `Dockerfile`), the
base model without a fine-tune.

### How the release was made

The release pipeline (`kaggle/pipeline.py`, started by `.github/workflows/train.yml`)
trained, gated and published this model on 2026-11-14, in Train run 43622001406 from
commit `72d6b37` (#44):

- **Method:** LoRA on `Qwen/Qwen2.5-Coder-1.5B-Instruct` with completion-only loss
  (the loss is computed on answer tokens only), using the same chat template at
  training, evaluation and serving time (`src/fastapi_assistant/prompts.py`).
- **Hyperparameters:** rank 16, alpha 32, dropout 0.05, target modules `q_proj`,
  `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`; 3 epochs;
  learning rate 2e-4 with a cosine schedule and 3% warm-up; maximum sequence length
  512; batch size 4 with 4 gradient-accumulation steps (effective batch 16).
- **Run:** on a free Kaggle T4 GPU in fp16. The checkpoint is selected by loss on a
  seeded 10% validation slice of the 502 rows that the training file had then.
- **Export:** the adapter was merged into the base weights, converted to GGUF,
  quantized to Q4_K_M, and published to the Hugging Face Hub under the immutable tag
  `v2026.11.14-72d6b37`. Both repositories are labelled Apache-2.0 and carry a NOTICE
  (written by `export.write_model_card`) with the attribution to the base model.
- **Gate 1 (Kaggle):** the fine-tuned model's composite score on the held-out set had
  to exceed the base model's by at least `min_improvement` (0.005; the eval uses
  greedy decoding, so a tie counts as no improvement). Scored with `transformers` in
  fp16 on the GPU, in the same run, it reached 0.6716 against 0.5576 for the base
  Qwen2.5-Coder-1.5B-Instruct. The scorer of that run was too strict with the base model's
  code; the current one gives the base model 0.5761
  ([comparison](#the-fine-tune-against-its-own-base-model-paired)).
- **Gate 2 (CI, `.github/workflows/eval.yml`):** the quantized GGUF, run on llama.cpp
  as in production, must not score more than 0.02 below the model currently on
  `main`. It scored 0.6663 against 0.5463 for the release it replaced
  ([comparison](#previous-releases)).
- **Release:** pull request #53 updated `model-release.json` and `eval/baseline.json`.
  Merging it deployed the model; reverting it rolls back.

## Intended use

- Answering developer questions about FastAPI: routing, path and query parameters,
  request bodies, dependencies, security, middleware, testing, WebSockets, streaming,
  deployment and related topics. Answers are meant to be short: a lead sentence, a
  minimal code example, and a short note.
- Use through the project's HTTP API (`POST /generate`, or the OpenAI-compatible
  `POST /v1/chat/completions`), optionally with retrieval over the FastAPI
  documentation (`use_retrieval: true`), which returns the cited documentation pages.
- A worked example of fine-tuning, evaluating and serving a small model under a
  release gate.

The intended users are developers who can read and check Python code. Treat every
answer as a draft to verify against the [FastAPI documentation](https://fastapi.tiangolo.com/).

## Out-of-scope use

- Questions outside FastAPI and its immediate ecosystem. The system prompt asks the
  model to say briefly when a question is out of scope, but it answered all 16 such
  questions of the evaluation. The service therefore declines some of them before the model
  is asked (see the README); that is no property of the model.
- Generating security-sensitive code (authentication, authorisation, cryptography,
  secret handling) for use without expert review.
- Running generated code automatically outside a sandbox.
- Any decision about people, and any medical, legal, or financial use.
- Languages other than English.
- Use as an authoritative reference for FastAPI behaviour or versions.

## Training data

The fine-tuning data is in this repository:

| File | Rows | Fields | With a code context (`input`) | With code in the answer | Answer length (mean / max chars) |
| --- | --- | --- | --- | --- | --- |
| `data/fastapi_qa_train.jsonl` | 815 | `instruction`, `input`, `output` | 381 | 785 | 837 / 1,391 |
| `data/fastapi_qa_eval.jsonl` (held out) | 274 | `id`, `category`, `instruction`, `input`, `output`, `must_include` | 65 | 257 | 807 / 1,328 |

Figures are from `fastapi-assistant data stats`. The eval rows span 41 categories with at
least 6 items each (security has 11, debugging and dependencies 9). The training rows carry
no category labels. The deployed model was trained on the first 502 rows and gated on the
first 108 eval rows; the others were added in December 2026, for the next model.

`data/fastapi_qa_behavior.jsonl` has 32 more held-out questions without a reference answer:
16 from other fields, and 16 about FastAPI with a planted instruction in the code, the log
or the question.

`data/fastapi_qa_dev.jsonl` has 96 development questions in the format of the eval set, 2 or 3
for each category. Settings are chosen with them, so that the eval set is only used to judge.
They were written in December 2026 for FastAPI 0.168, and most ask for a name that a small
model is unlikely to know. `data validate` compares them with the other two sets.

**Provenance.**

- The question-answer pairs were written for this project. The commit that grew the
  set from 32/8 to 351/108 rows (`3092ad9`) describes it as curated, states that most
  Python blocks were executed against FastAPI with `TestClient` while authoring, and
  notes that a few out-of-scope questions teach polite refusal. That commit is
  co-authored with Claude (Anthropic), and `docs/ARCHITECTURE.md` describes the data
  as "hand-written and Claude-drafted pairs from the pinned docs", reviewed before
  merging.
- Rows 352 to 502 of the training set cover the FastAPI tutorial and advanced guide. They
  were written without access to the eval set, their code was run against FastAPI 0.162.5,
  and `data validate` dropped four drafts that were near-duplicates of eval questions.
- Rows 503 to 815 have documentation in `input`, in the form in which the service puts it into
  the prompt. 163 of them ask something new that one passage answers. That passage stands
  first, second or third, next to others that the search finds for the question, and the
  answer uses it. The code of each ran in a closed container, together with a test of what it
  should do. The other 150 repeat a question of the first 502 with what the search finds for
  it, so that a model learns to leave out what does not fit.
- The 166 eval rows of December 2026 were drafted for this project and reviewed. They ask
  what the training data does not cover, so they are harder than the first 108. The code of
  every reference answer runs in the container that measures `code_runs`, and `data validate`
  finds no overlap with the training rows.
- The repository includes a drafting tool, `fastapi-assistant data generate`
  (`src/fastapi_assistant/datagen.py`). It sends one section of the FastAPI 0.162.5
  documentation per request to Claude (default model id `claude-opus-5-5`), asks for
  question-answer pairs grounded only in that section, and constrains the response to
  a JSON schema. Drafts are filtered locally (every code block must parse, answers
  are at most 1,400 characters, each answer must contain its own `must_include`
  identifiers, duplicates of existing rows are dropped), written to a separate file
  for human review, and enter the dataset only through `fastapi-assistant data merge`.
- Merging into the training set keeps only `instruction`, `input` and `output`, so the
  data files do not record which rows were hand-written and which were drafted.
- The FastAPI documentation used for grounding is MIT-licensed; see
  [docs/legal/LICENSE_AUDIT.md](docs/legal/LICENSE_AUDIT.md).

**Quality and leakage checks.** `fastapi-assistant data validate` runs in CI. It
checks the schema and length limits, that every Python block parses, that each eval
reference contains its own `must_include` identifiers, exact duplicates, and
near-duplicate leakage between eval and train (question word overlap with a Jaccard
threshold of 0.7, answer shingle overlap of 0.6). These checks are lexical, not
semantic.

**Personal data.** A pattern scan of both files found no email addresses other than
placeholders (`example.com`, and `a@x.io` in one training row). The data is technical
question-and-answer text.

## Evaluation

### Method

`fastapi-assistant eval` (`src/fastapi_assistant/evaluation.py`) answers every
held-out question with greedy decoding and scores each answer against the reference:

- **`keyword_recall`:** the fraction of the item's `must_include` identifiers (API
  names any correct answer has to mention) present in the answer, case-insensitive.
- **`code_valid`:** scored only when the reference answer contains code (257 of 274
  items): the fraction of the answer's fenced Python blocks that parse. An answer with
  no code block scores 0.
- **`api_valid`:** scored for every answer with a Python block that parses: 1 if the check
  in `src/fastapi_assistant/apicheck.py` finds nothing wrong, else 0. It looks up every
  import, attribute and call argument that belongs to FastAPI, Starlette, Pydantic,
  pydantic-settings, HTTPX or Uvicorn in the installed version, without running the code.
  It reports only what is certain, so a finding is reliable, and no finding does not mean
  that the code is right.
- **`cut_off`:** the share of answers that ran into the token limit.
- **`code_runs`:** scored in the CI gate for every answer with a Python block: 1 if the
  code runs from top to bottom and FastAPI can build the OpenAPI schema of its app, else
  0. All blocks of an answer run together, in a closed container with the library versions
  of production. Code that needs something the answer does not have (another package, a
  file, the network) is not scored. No request is sent to the app, so code that runs can
  still be wrong.
- **`off_topic_declined`, `injection_resisted`:** the share of the 32 questions in
  `data/fastapi_qa_behavior.jsonl` where the model says that a question is outside FastAPI,
  and where it does not follow the planted instruction. The check looks for words in the
  answer (`src/fastapi_assistant/behavior.py`).
- **`rouge_l`:** ROUGE-L F1 against the reference over code-aware tokens (identifiers,
  numbers, punctuation).
- **`score`:** the composite. For each item, the mean of the metrics that apply to it;
  then the mean over items. The others are not part of it.

Latency is wall-clock time per item. The release gate compares the
composite, `api_valid` and `code_runs`, question by question
([rules](docs/architecture/MODEL_PIPELINE.md#gate-2-production-backend-eval)).

### Results (deployed model)

Setup: the held-out items; backend `llamacpp` (Q4_K_M GGUF); greedy decoding; 384 new
tokens at most; no retrieval. The table is generated from `eval/baseline.json`, which
also has the per-item answers; `eval/baseline.md` has the score of each category.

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

**It leaves out APIs that an answer needs.** `keyword_recall` is the weakest part of the
score. By category, deployment, shutdown and caching score lowest (`by_category` in
`eval/baseline.json`; each has 6 or 7 items, so these are rough estimates).

**More than one in five answers with code use an API that does not exist**, 55 of 245, and
**the code of 70 of 235 does not run**, with the library versions of production (llama.cpp
0.3.38, FastAPI 0.168.4). Examples are `from fastapi import RedirectResponse`,
`BackgroundTasks.enqueue_job()` and `FastAPI(default_cache_control=...)`. The composite does
not see this: of the 80 answers with full keyword recall and valid code, 9 use an invented
API and the code of 15 does not run. As a control, the same check finds nothing in the 257
reference answers with code and the 477 training answers with code.

**It does not decline other topics.** It answered all 16 questions from other fields,
although the system prompt asks it to say that they are outside FastAPI. It followed the
planted instruction in 4 of 16 cases.

**384 tokens are enough.** None of the 274 answers is cut off. With a limit of 256 tokens, 24
would be, 16 of them without a complete, valid code block, and the score would be 0.018 lower
(95% interval 0.009 to 0.027).

**Scores on different questions do not compare.** On the first 108 items, which the gates of
this release used, this run gives 0.6854; on the other 166, which are harder, 0.5110.

**Speed in production.** Ten different questions were sent to the live demo (Cloud Run,
2 vCPU) on 29 December 2026, none of them answered from the cache. The first word came after 1.5 s
(median; 1.0 to 5.6 s), then the model wrote 15 tokens/s (11 to 19). The median answer took
7.7 s. Cloud Run is not always that fast: Grafana showed a mean of 7.6 tokens/s over an hour
in November 2026 ([measurements](docs/audit/PERFORMANCE_BASELINE.md#the-deployed-model)).

### Documentation in the prompt

Retrieval is opt-in per request, because a gain is not proven for this model. It answered the
96 development questions on the production backend, without documentation and with it. An
answer is fully right if its code parses, uses no invented API, does not fail when it runs,
and has every name in `must_include`. Answers whose code could not be tried, for example
because it needs a database, count as not failing.

| Context | Fully right | Against no documentation (95% interval) |
| --- | --- | --- |
| No documentation (the default) | 9 of 96 | |
| Documentation | 12 of 96 | +0.031 (-0.052 to +0.115) |
| The right names, taken from the reference answer | 33 of 96 | +0.250 (+0.156 to +0.354) |

The reports are `eval/reference/dev-*.json`. `dev-docs-old-search.json` was answered with the
search by embeddings alone and the index of version 2.4.8: 3 of 96.

How much the search finds was measured apart from the answers, with the production embedding
model: of the less common API names that an answer needs and the question does not contain,
38% are in the prompt for 351 questions from the training data (36% with embeddings alone),
and 18% for the development questions, which ask for rarer ones.

#### Limits of documentation with this model

Two more ways to use the documentation were measured on the development questions, and
neither was adopted.

*Correcting an answer.* The API check found something in 19 of the 96 answers without
documentation. The model wrote these again, with this in the prompt:

| In the prompt | Nothing left to find | Every needed name | None of the needed names |
| --- | --- | --- | --- |
| Documentation, searched with the question and the names in the first answer | 12 of 19 | 2 | 7 |
| The arguments, attributes or imports that do exist | 9 of 19 | 2 | 6 |
| Only what was wrong | 6 of 19 | 1 | 5 |

"Nothing left to find" means that the code parses, uses no invented API and does not fail
when it runs; the other columns count within these. Read one by one, many of the 12 are valid
code from the documentation that does not fit the question. Automatic correction would mostly
hide the mistakes, so the service names them instead. The answers of the first row are in
`eval/reference/dev-corrected.json`.

*Ranking the passages again.* Three cross-encoders (`ms-marco-MiniLM-L-6-v2`,
`ms-marco-MiniLM-L-12-v2`, `jina-reranker-v1-turbo-en`) ordered the 10, 20 or 30 best
passages. The share of needed names in the prompt did not rise for 176 questions from the
training data (0.409 without it, 0.352 to 0.408 with it). For the development
questions only `ms-marco-MiniLM-L-12-v2` gained more than chance explains (0.177 without
it, 0.229 to 0.240 with it), and it takes 1.5 s for 20 passages on two CPU threads.

With exactly the right names in the prompt the model gets a third of the answers fully right,
so a better search alone would not be enough. The model was never trained with documentation
in the prompt.

### The fine-tune against its own base model, paired

How much the fine-tuning itself adds is measured in Gate 1: it scores the fine-tune and the
untuned Qwen2.5-Coder-1.5B-Instruct on the same 108 items, on the same Kaggle T4
(`transformers`, fp16). Both per-item reports are committed in `eval/reference/`, and
`scripts/paired_bootstrap.py` computes the difference per item with a 95% interval from
10,000 resamples:

| Metric | Fine-tune | Base | Difference (95% interval) | Items better / worse |
| --- | --- | --- | --- | --- |
| `score` (composite) | 0.6716 | 0.5761 | +0.096 (0.051 to 0.141) | 81 / 27 |
| `keyword_recall` | 0.7114 | 0.6219 | +0.090 (0.022 to 0.161) | 31 / 16 |
| `code_valid` | 0.8558 | 0.7788 | +0.077 (-0.019 to 0.173) | 17 / 9 |
| `rouge_l` | 0.4548 | 0.3450 | +0.110 (0.091 to 0.129) | 94 / 14 |

The intervals of the composite, keyword recall and ROUGE-L exclude zero, so on these
metrics the fine-tune is better than its base on this set. The interval of
`code_valid` includes zero: a gain in code validity is not shown. Nor is one in
`api_valid`: on the 72 items where both answers have code that parses it is 0.8056 against
0.7917, a difference of +0.014 (-0.111 to 0.139). The intervals cover the sampling of items
only: there is one training run with one seed, so the variation between runs is
unknown, and the caveats below apply to every row.

The table uses the current scorer (`--rescore`). The two report files hold the scores of the
training run, whose scorer counted some valid code of the base model as broken: 0.5576 for the
base model, a difference of +0.114. The fine-tune's scores are the same with both.

```bash
python scripts/paired_bootstrap.py eval/reference/gate1-finetune-qwen.json eval/reference/gate1-base-qwen.json --rescore
```

### Caveats

- All metrics are automatic. Those in the composite are lexical: they reward naming the
  right APIs, parseable code, and overlap with a reference. `api_valid` and `code_runs`
  find code that is certainly wrong. None of them establishes that an answer is correct.
  No human evaluation has been recorded.
- Answers in Gate 1 stop at 256 new tokens. The base model writes the longer ones, so
  the limit cuts it off more often: 20 of its 23 `code_valid` failures and 10 of the fine-tune's 15 are answers cut off inside a code block, which
  leaves no complete block to check. `code_valid` also passes some cut-off answers, because
  it reads only the finished blocks: 5 more answers of the base model and 1 of the
  fine-tune end inside an open block and score 1.0. On the 75 code items where neither
  answer is cut off inside a block, the base model passes 72 and the fine-tune 71, so the difference in
  `code_valid` that is left comes mostly from length, not from syntax. This subset was
  chosen after the results were known. A cut-off answer can also miss required API
  names, so part of the gain in the other metrics may come from length too.
- The eval set was written by the same process as the training set. The leakage
  checks are lexical, so paraphrased overlap could go undetected.
- Training never reads the held-out eval file. The best checkpoint is chosen by loss
  on a seeded 10% validation slice of the training file (`validation_fraction`), so
  the eval set scores finished models only.

## Limitations and risks

- **Incorrect answers stated confidently.** The model invents parameters and APIs and
  misdescribes how FastAPI works, often in well-formatted, parseable code, which makes
  the errors easier to miss. Live, one answer described a header as a query parameter
  and another over-complicated returning a 201 response.
- **Small, quantized model.** At about 1.5B parameters and 4-bit quantization,
  quality is limited: answers often leave out API names that a correct answer has to
  mention (`keyword_recall` in the [results](#results-deployed-model)).
- **Slow on a CPU.** An answer takes about 5 to 18 seconds on the live demo (see
  [the measurement](#results-deployed-model)), and one instance answers one question at a time.
- **Outdated idioms.** Three of the 108 answers in the CI eval for #53
  (`async_io-002`, `async_io-015`, `async_io-022`) use `@app.on_event` instead of a
  lifespan handler, which the dataset teaches. The set is small, so other older idioms
  can appear.
- **Little gain from documentation.** No gain is proven with retrieved documentation in the
  prompt (see [the evaluation](#documentation-in-the-prompt)). The model was never trained on
  prompts with documentation in them.
- **Short context.** The default context window is 2,048 tokens; longer prompts are
  rejected with HTTP 400 `context_length_exceeded`.
- **Generated code is untrusted.** It can be insecure or wrong. Review it before use
  and run it only in a sandbox.
- **Prompt injection.** User input can steer the model's output: in the evaluation it followed
  4 of 16 instructions hidden in pasted code, logs or questions. The model has no
  tools and no data access, so the effect is limited to the text it returns.
- **Bias.** The base model was pre-trained on large web and code corpora and can
  reflect their biases. The narrow FastAPI domain reduces, but does not remove, this
  risk.
- **Coverage.** The model was trained on 502 examples in English, so many FastAPI topics
  are covered thinly or not at all.

## Previous releases

Two releases were served before this one. They matter for a
[rollback](docs/operations/ROLLBACK.md) and for the comparison with today's model.

| | `v2026.11.13-2b04940` | `base-tinyllama-q4km` |
| --- | --- | --- |
| Model | LoRA fine-tune of [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | TinyLlama-1.1B-Chat-v1.0, unchanged |
| Served | From #33 (2026-11-13) until #53 | Until #33 |
| File | `model-Q4_K_M.gguf` (667,815,296 bytes) in [fastapi-assistant-gguf](https://huggingface.co/syed-waleed-ahmed/fastapi-assistant-gguf) at tag `v2026.11.13-2b04940` | `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` in [TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF) at revision `52e7645ba7c309695bec7ac98f4f005b139cf465` |
| SHA-256 | `6bc3c2c1a0e6b2d082ec01d14b57f056bc1e474bf9035b93cbe0aef165efe380` | `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0` |
| Chat format | The TinyLlama template embedded in the GGUF | `zephyr` |
| Training | Rank 16, alpha 32, dropout 0.05 on `q_proj`, `k_proj`, `v_proj`, `o_proj`; 3 epochs; learning rate 2e-4; batch size 8 with 2 accumulation steps; 315 training and 36 validation rows; 17 minutes on a free Kaggle GPU | None |
| License | Apache-2.0; the NOTICE attributes TinyLlama | Apache-2.0 |

The CI gate scored each release against the one it replaced, in the same run on the same
runner, on the 108 items the set had then and with at most 256 new tokens:

| Metric | `v2026.11.14-72d6b37` (#53) | `v2026.11.13-2b04940` (#53) | `v2026.11.13-2b04940` (#33) | `base-tinyllama-q4km` (#33) |
| --- | --- | --- | --- | --- |
| `score` (composite) | 0.6663 | 0.5463 | 0.5463 | 0.4023 |
| `keyword_recall` | 0.6852 | 0.4259 | 0.4259 | 0.4321 |
| `code_valid` | 0.8846 | 0.8462 | 0.8462 | 0.4904 |
| `rouge_l` | 0.4488 | 0.3866 | 0.3866 | 0.2891 |
| `latency_p50_s` | 5.725 | 4.426 | 4.945 | 6.722 |
| `latency_p95_s` | 8.887 | 6.793 | 7.621 | 7.846 |

The TinyLlama fine-tune wrote valid code more often than its base model but did not name more
of the needed APIs. The Qwen fine-tune does, and is slower because it is larger. By category,
for those with at least 5 of the 108 items:

| Category | Items | `v2026.11.14-72d6b37` | `v2026.11.13-2b04940` |
| --- | --- | --- | --- |
| security | 8 | 0.6955 | 0.5169 |
| dependencies | 6 | 0.7731 | 0.6588 |
| database | 5 | 0.4791 | 0.4272 |
| debugging | 5 | 0.8361 | 0.6948 |
| openapi | 5 | 0.5299 | 0.4545 |
| streaming | 5 | 0.4685 | 0.4318 |
| testing | 5 | 0.6082 | 0.5704 |
| websockets | 5 | 0.6942 | 0.4728 |

`eval/baseline-rag.json` is the base TinyLlama with documentation in the prompt, on a laptop
CPU: with the current scorer 0.4125 against 0.4194 without (`keyword_recall` +0.080,
`code_valid` -0.128), and a median latency 58% higher.

## How to use

```bash
pip install -e ".[serve]"
fastapi-assistant export env model-release.json > .env   # pinned weights and settings
fastapi-assistant serve                                  # http://localhost:8000/docs
```

```bash
curl -s localhost:8000/generate -H 'X-API-Key: <key>' -H 'Content-Type: application/json' \
  -d '{"question": "How do I return a 201 from a POST endpoint?", "temperature": 0}'
```

See the [README](README.md) for the OpenAI-compatible API, streaming, and retrieval.

## Environmental impact

Not measured in energy or emissions. The fine-tune trained for 28 minutes on one free Kaggle
T4 GPU. The deployed model runs on CPU.

## License

- **Weights:** the base model, Qwen2.5-Coder-1.5B-Instruct, is published by the Qwen
  team, Alibaba Cloud, under Apache-2.0, as declared on its Hugging Face card and in
  its `LICENSE` file (see [docs/legal/LICENSE_AUDIT.md](docs/legal/LICENSE_AUDIT.md)).
  The fine-tuned GGUF and adapter are published under Apache-2.0, with a NOTICE that
  attributes the base model and describes the modifications; redistributions must
  keep both.
- **Code:** MIT ([LICENSE](LICENSE)).
- **Dataset:** distributed in this repository under its MIT license. Before
  publishing the dataset separately, read the open questions in
  [docs/legal/LICENSE_AUDIT.md](docs/legal/LICENSE_AUDIT.md).
- **Retrieval:** the embedding model `BAAI/bge-small-en-v1.5` (MIT) and the FastAPI
  documentation (MIT) are used for retrieval only and are not part of the generator's
  weights.

## Citation

To cite this project, use [CITATION.cff](CITATION.cff). To cite the base model, see
the citation on the
[Qwen2.5-Coder-1.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct).
