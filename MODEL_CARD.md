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
[FastAPI](https://fastapi.tiangolo.com/) web framework. It is a LoRA fine-tune of
Qwen2.5-Coder-1.5B-Instruct, merged and quantized to GGUF, and it runs on a CPU.

The deployed release is **`v2026.11.14-72d6b37`**. It is a 1.5B model and often wrong: read
[Limitations and risks](#limitations-and-risks) before you rely on an answer.

| Weights on the Hugging Face Hub | Contents |
| --- | --- |
| [fastapi-assistant-gguf](https://huggingface.co/syed-waleed-ahmed/fastapi-assistant-gguf) | The served file: the merged model, quantized to Q4_K_M |
| [fastapi-assistant-lora](https://huggingface.co/syed-waleed-ahmed/fastapi-assistant-lora) | The LoRA adapter, for `transformers` and `peft` |

The tag of both repositories is the name of the release.

## Model details

| Field | Value |
| --- | --- |
| Developer | Syed Waleed Ahmed |
| Base model | [Qwen/Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct), by the Qwen team, Alibaba Cloud |
| Architecture | Decoder-only transformer (Qwen2), about 1.5B parameters |
| Language | English |
| License of the weights | Apache-2.0 |
| File | `model-Q4_K_M.gguf`, 986,048,160 bytes |
| SHA-256 | `a35c951777b7b791d7d8f372a9ff664118b7c37e72625bee03a93fbd0e9d4697` |
| Quantization | Q4_K_M, 4-bit, made with `llama-quantize` from an fp16 GGUF of the merged model |
| Chat format | ChatML, from the template inside the GGUF. Training used the same template |
| Context window | 2,048 tokens in the service (`LLAMACPP_N_CTX`) |
| Runtime | llama.cpp through `llama-cpp-python` |

[`model-release.json`](model-release.json) pins the repository, the tag and the checksum.
The service refuses a file with another checksum.

### Training

| Setting | Value |
| --- | --- |
| Method | LoRA, with the loss computed on the tokens of the answer only |
| LoRA | Rank 16, alpha 32, dropout 0.05, on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` and `down_proj` |
| Schedule | 3 epochs, learning rate 2e-4 with cosine decay and 3% warm-up |
| Batch | 4, with 4 steps of gradient accumulation |
| Sequence length | At most 512 tokens |
| Data | The 502 rows of the training file at commit `72d6b37`, 10% of them for validation |
| Checkpoint | The one with the lowest loss on the validation rows |
| Hardware | One free Kaggle T4, fp16, 28 minutes |

The model passed two release gates. In the first, on the GPU, its composite score was 0.6716
against 0.5576 for the base model (0.5761 with the scorer of today). In the second, on the
production backend, the quantized file reached 0.6663 against 0.5463 for the release that it
replaced. The [model pipeline](docs/architecture/MODEL_PIPELINE.md) describes the gates and
how a release is made.

## Intended use

The model answers questions of developers about FastAPI: routing, parameters, request
bodies, dependencies, security, middleware, testing, WebSockets, streaming and deployment.
An answer is a short lead, one small code example and a short note. Its readers should be
able to check Python code.

It is not meant for:

- questions outside FastAPI and the libraries around it. The model itself does not decline
  them, so the service [declines some](docs/API.md#questions-outside-fastapi) before the
  model is asked;
- code for authentication, cryptography or secrets that no expert reviews;
- running its code automatically outside a sandbox;
- decisions about people, and medical, legal or financial questions;
- languages other than English;
- use as the reference for how a version of FastAPI behaves.

### How to use it

```bash
pip install -e ".[serve]"
fastapi-assistant export env model-release.json > .env   # the pinned weights and settings
fastapi-assistant serve                                  # http://localhost:8000/docs
```

The [README](README.md#quickstart) has the full setup and the [API reference](docs/API.md)
every request.

## Training data

The data is in this repository. The figures are from `fastapi-assistant data stats`.

| File | Rows | With `input` | With code in the answer | Answer length, mean and longest |
| --- | --- | --- | --- | --- |
| `data/fastapi_qa_train.jsonl` | 396 | 163 | 361 | 616 and 1,322 characters |
| `data/fastapi_qa_eval.jsonl`, held out | 274 | 65 | 257 | 807 and 1,328 characters |

Two more files judge the model and are never trained on: 96 development questions
(`data/fastapi_qa_dev.jsonl`) and 32 questions about its behaviour
(`data/fastapi_qa_behavior.jsonl`).

### Rows of the deployed model

The deployed model was trained on the 502 rows that the file had at commit `72d6b37`. They
are in the history of the repository.

- They were written for this project, by hand and as drafts by Claude (Anthropic) that were
  reviewed before merging. The files did not record which rows were written by hand and
  which were drafted.
- The commit that added rows 33 to 351 (`3092ad9`) states that most of their Python code was
  run against FastAPI with `TestClient`, and that a few rows teach the model to decline
  politely.
- Rows 352 to 502 cover the tutorial and the advanced guide of FastAPI. They were written
  without access to the evaluation set, and their code was run against FastAPI 0.162.5.

The [license audit](docs/legal/LICENSE_AUDIT.md) has the open question about the terms of
model providers.

### Rows of the current file

The 396 rows of the current file were written by Qwen2.5-Coder-32B-Instruct, an open model
under Apache-2.0, from the documentation of FastAPI 0.168.4. No released model was trained
on them: three models that were did [not score
better](docs/EVALUATION.md#models-trained-on-the-current-rows).

- **Origin.** The model read one part of the documentation at a time, wrote questions that
  the part answers, answered them, and judged each answer in three ways. It wrote 2,991
  answers from 389 parts of 100 pages in two passes, and programs chose 323 of them
  ([how](docs/architecture/MODEL_PIPELINE.md#training-rows)).
- **Documentation in the prompt.** 153 rows have passages of the documentation in `input`,
  in the form in which the service puts them into the prompt. 80 questions exist only in
  this form. 73 exist twice, with and without passages. The other 10 rows with `input` have
  the code that the question is about.
- **Quality.** Claude (Anthropic) read samples and labelled the rows. It wrote and changed
  none. Of 66 rows of the current file that had not been read before, 55 were good, 10 weak
  and 1 wrong. Of the 92 rows of the second pass, which were all read, 5 are weak. A weak
  row is right in the main thing, but one of its sentences or its question says what the
  documentation does not say.
- **No refusals.** No row teaches the model to decline a question.

### Evaluation questions

The first 108 evaluation questions were written in the same way as the 502 rows. The other
166 were drafted for this project in December 2026 and reviewed. They ask what those rows do
not cover, so they are harder. The code of every reference answer runs in the container that
measures `code_runs`.

### Checks

`fastapi-assistant data validate` runs in CI. It checks the format and the length of the
rows, that every Python block parses, and that no training row is a duplicate of a held-out
question or close to one. The comparison is by words, so it can miss a paraphrase. A scan
for patterns found no personal data and no secrets, only placeholders and the example tokens
of the documentation.

## Evaluation

274 held-out questions, answered by the quantized file on llama.cpp with greedy decoding, at
most 384 new tokens and no documentation in the prompt:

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

- **Against its base model** the fine-tune gains 0.096 in the composite score (95% interval
  0.051 to 0.141), on the 108 questions of its release.
- **55 of 245 answers with code use an API that does not exist**, and the code of 70 of 235
  does not run.
- **Documentation in the prompt** is no proven gain: 12 of 96 development questions are
  answered fully right with it and 9 without.
- **Speed.** On the live demo (two vCPUs, December 2026) the median answer took 7.7 seconds
  and the model wrote 15 tokens per second.

[Evaluation](docs/EVALUATION.md) defines the metrics and has the experiments and their
caveats. The [benchmark](docs/BENCHMARK.md) compares other open models on the same
questions.

## Limitations and risks

- **Wrong answers that look right.** The model invents parameters and APIs and misdescribes
  how FastAPI works, often in well-formed code. The service checks the code of each answer
  and [names APIs that do not exist](docs/API.md#answer-check), but it cannot tell whether
  an answer is correct.
- **Incomplete answers.** They often leave out an API that a correct answer needs
  (`keyword_recall`).
- **Older idioms.** 9 of the 274 answers use `@app.on_event`, where FastAPI recommends a
  lifespan handler.
- **Thin coverage.** 502 examples cover many FastAPI topics barely or not at all.
- **Short context.** Longer prompts than 2,048 tokens are refused with the error
  `context_length_exceeded`.
- **Speed.** One instance answers one question at a time, and an answer takes about 5 to 18
  seconds.
- **Prompt injection.** Text in a question can steer the answer: the model followed 4 of 16
  planted instructions. It has no tools and no access to data, so the effect is limited to
  its text.
- **Untrusted code.** Generated code can be insecure. Review it, and run it only in a
  sandbox.
- **Bias.** The base model was trained on large web and code corpora that this project has
  not audited, and can reflect their biases.

Energy use and emissions were not measured.

## Previous releases

Two releases were served before this one. A
[rollback](docs/operations/ROLLBACK.md#model-rollback) can bring them back.

| | `v2026.11.13-2b04940` | `base-tinyllama-q4km` |
| --- | --- | --- |
| Model | LoRA fine-tune of [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | TinyLlama-1.1B-Chat-v1.0, unchanged |
| Served | From #33 (2026-11-13) until #53 | Until #33 |
| File | `model-Q4_K_M.gguf` (667,815,296 bytes) in [fastapi-assistant-gguf](https://huggingface.co/syed-waleed-ahmed/fastapi-assistant-gguf) at tag `v2026.11.13-2b04940` | `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` in [TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF) at revision `52e7645ba7c309695bec7ac98f4f005b139cf465` |
| SHA-256 | `6bc3c2c1a0e6b2d082ec01d14b57f056bc1e474bf9035b93cbe0aef165efe380` | `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0` |
| Chat format | The TinyLlama template inside the GGUF | `zephyr` |
| Training | Rank 16, alpha 32, dropout 0.05 on `q_proj`, `k_proj`, `v_proj`, `o_proj`; 3 epochs; learning rate 2e-4; 315 rows | None |
| License | Apache-2.0 | Apache-2.0 |

The stop sequences of the service cover both chat formats, so these files work without a
change of the code.

Each release was scored against the one that it replaced, on 108 questions with at most 256
new tokens. Scores of other question sets do not compare with these:

| Metric | `v2026.11.14-72d6b37` | `v2026.11.13-2b04940` | `base-tinyllama-q4km` |
| --- | --- | --- | --- |
| `score` | 0.6663 | 0.5463 | 0.4023 |
| `keyword_recall` | 0.6852 | 0.4259 | 0.4321 |
| `code_valid` | 0.8846 | 0.8462 | 0.4904 |
| `rouge_l` | 0.4488 | 0.3866 | 0.2891 |

## License

- **Weights:** Apache-2.0, like the base model. The repositories on the Hub carry a NOTICE
  with the attribution and the changes. Keep both when you redistribute them.
- **Code:** MIT ([LICENSE](LICENSE)).
- **Data:** part of this repository and its MIT license. Read the open questions in the
  [license audit](docs/legal/LICENSE_AUDIT.md) before you publish it separately.

To cite the project, use [CITATION.cff](CITATION.cff). To cite the base model, see [its
model card](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct).
