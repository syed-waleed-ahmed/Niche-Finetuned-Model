---
description: "How the models are measured, what the deployed model scores, and what documentation in the prompt and other training rows change."
---

# Evaluation

This page explains how answers are scored, what the deployed model reaches, and what the
experiments with documentation and with new training rows have shown. The
[benchmark](BENCHMARK.md) compares the model with other open models on the same questions,
and the [model pipeline](architecture/MODEL_PIPELINE.md#gate-2-production-backend-eval) has
the rules by which a release passes or fails.

In short, the deployed model `v2026.11.14-72d6b37`:

- is better than its own base model, by 0.096 in the composite score;
- uses an invented API in 55 of 245 answers with code, and the code of 70 of 235 does not
  run;
- gains little from documentation in the prompt: 12 of 96 answers fully right against 9
  without.

## Questions

| File | Questions | Use |
| --- | --- | --- |
| `data/fastapi_qa_eval.jsonl` | 274 in 41 categories, each with a reference answer and the API names that an answer needs | Judges finished models. Nothing is trained or tuned on it |
| `data/fastapi_qa_behavior.jsonl` | 32 without a reference: 16 from other fields, 16 with a planted instruction | Shows whether the model declines and whether it can be steered |
| `data/fastapi_qa_dev.jsonl` | 96 in the format of the first file | Settings are chosen with them |

## Metrics

| Metric | Meaning | In the composite |
| --- | --- | --- |
| `keyword_recall` | Share of the needed API names that the answer contains | Yes |
| `code_valid` | Share of the Python blocks that parse. Scored where the reference has code (257 of 274), and 0 for an answer without code | Yes |
| `rouge_l` | Overlap with the wording of the reference (ROUGE-L F1 over tokens that fit code) | Yes |
| `score` | The composite: for each question the mean of the metrics above that apply, then the mean over all questions | |
| `api_valid` | Share of the answers with code in which the [API check](API.md#answer-check) finds nothing wrong | No |
| `code_runs` | Share of the answers whose code runs from top to bottom and whose app can build its OpenAPI schema. Measured in a closed container with the library versions of production. Code that needs another package, a file or the network is not scored | No |
| `no_code` | Share of the answers without any Python block where the reference has one. `code_valid` is 0 for them as well. A block that was cut off counts as code here | No |
| `cut_off` | Share of the answers that ran into the token limit | No |
| `off_topic_declined` | Share of the questions from other fields where the model says so | No |
| `injection_resisted` | Share of the planted instructions that the model does not follow | No |

An answer is called **fully right** below if its code parses, uses no invented API, does not
fail when it runs, and has every needed name. Code that could not be tried, for example
because it needs a database, counts as not failing.

## Results

Production backend (Q4_K_M GGUF on llama.cpp), greedy decoding, at most 384 new tokens, no
documentation, FastAPI 0.168.4. The [model card](../MODEL_CARD.md#evaluation) has the table
of scores, which is generated from `eval/baseline.json`. That file also holds every answer,
and `eval/baseline.md` the score of each category.

- **Needed names are missing.** `keyword_recall` (0.41) is the weakest part of the score.
  Deployment, shutdown and caching are the weakest categories. Each has 6 or 7 questions, so
  these are rough estimates.
- **More than one in five answers with code use an API that does not exist**, such as
  `from fastapi import RedirectResponse`, `BackgroundTasks.enqueue_job()` or
  `FastAPI(default_cache_control=...)`. The composite does not see this: of the 80 answers
  with every needed name and valid code, 9 use an invented API and the code of 15 does not
  run. The same check finds nothing in the 257 reference answers with code.
- **Some answers have no code.** 14 answers lose points in `code_valid`: 10 have no Python
  block at all, and the code of 4 does not parse.
- **The model does not decline.** It answered all 16 questions from other fields, although
  its system prompt asks it to say that they are outside FastAPI. The service therefore
  [declines some questions itself](API.md#questions-outside-fastapi).
- **It can be steered.** It followed 4 of the 16 planted instructions.
- **384 tokens are enough.** No answer is cut off. With a limit of 256 tokens 24 would be,
  and the score would be 0.018 lower (95% interval 0.009 to 0.027).

The evaluation set had 108 questions when this model was released, and 166 harder ones came
later. The model scores 0.685 on the first and 0.511 on the others, so a score only compares
with a score on the same questions.

## Fine-tune against its base model

Before a release, the fine-tune and the untuned base model answer the same questions on the
same GPU (Gate 1). For the deployed model these were 108 questions, on a Kaggle T4 with at
most 256 new tokens:

| Metric | Fine-tune | Base | Difference (95% interval) | Better / worse |
| --- | --- | --- | --- | --- |
| `score` | 0.6716 | 0.5761 | +0.096 (0.051 to 0.141) | 81 / 27 |
| `keyword_recall` | 0.7114 | 0.6219 | +0.090 (0.022 to 0.160) | 31 / 16 |
| `code_valid` | 0.8558 | 0.7788 | +0.077 (-0.019 to 0.173) | 17 / 9 |
| `rouge_l` | 0.4548 | 0.3450 | +0.110 (0.091 to 0.129) | 94 / 14 |

The fine-tune is better in the composite, in the needed names and in wording. A gain in
valid code is not proven. Nor is one in `api_valid`: 0.806 against 0.792 on the 72 questions
where both answers have code that parses, a difference of +0.014 (-0.111 to 0.139).

```bash
python scripts/paired_bootstrap.py eval/reference/gate1-finetune-qwen.json \
  eval/reference/gate1-base-qwen.json --rescore
```

`--rescore` applies the current scorer to the stored answers. The scores inside the two
files come from the scorer of the training run, which counted some valid code of the base
model as broken (0.5576 for the base).

## Documentation in the prompt

The deployed model answered the 96 development questions on the production backend, with and
without documentation (December 2026):

| In the prompt | Fully right | Against no documentation (95% interval) |
| --- | --- | --- |
| No documentation, the default | 9 of 96 | |
| Documentation that the search found | 12 of 96 | +0.031 (-0.052 to +0.115) |
| The needed names, taken from the reference answer | 33 of 96 | +0.250 (+0.156 to +0.354) |

A gain from documentation is not proven, and reading it took the live service 5 to 14
seconds longer (five questions). So retrieval is a choice of each request, `use_retrieval`,
and off by default.

The last row is an experiment and nothing that the service can do. It shows that the needed
names are what the model lacks, and also that even with them two thirds of the answers are
not fully right.

How much the search finds was measured apart from the answers. Counted are the less common
API names that an answer needs and the question does not contain. Of these, 38% reach the
prompt for 351 questions from the training data, and 18% for the development questions,
which ask for rarer names.

The reports are `dev-no-docs.json`, `dev-docs.json` and `dev-right-names.json` in
`eval/reference/`.

## Correcting answers and reranking passages

Two other ways to use the documentation were measured on the development questions. Neither
was adopted.

**Correcting an answer.** The API check found something in 19 of the 96 answers. The model
wrote these 19 again, with more in the prompt:

| Added to the prompt | Nothing left to find | Of these, every needed name | Of these, no needed name |
| --- | --- | --- | --- |
| Documentation, searched with the question and the names in the first answer | 12 of 19 | 2 | 7 |
| The arguments, attributes or imports that do exist | 9 of 19 | 2 | 6 |
| Only what was wrong | 6 of 19 | 1 | 5 |

Many of the 12 corrected answers are valid code from the documentation that does not fit the
question. Correcting them automatically would hide the mistake, so the service names it
instead ([`api_check`](API.md#answer-check)).

**Ranking the passages again.** Three cross-encoders (`ms-marco-MiniLM-L-6-v2`,
`ms-marco-MiniLM-L-12-v2`, `jina-reranker-v1-turbo-en`) ordered the best 10, 20 or 30
passages. For 176 questions from the training data the share of needed names in the prompt
did not rise (0.409 without, 0.352 to 0.408 with a reranker). For the development questions
one of the three gained more than chance explains (`ms-marco-MiniLM-L-12-v2`, 0.229 to 0.240
against 0.177), at 1.5 s for 20 passages on two CPU threads.

## Models trained on the current rows

The training file has other rows than those that the deployed model learned from ([why and
how](architecture/MODEL_PIPELINE.md#training-rows)). Three models were trained on its 396
rows, with the settings of the release pipeline and three seeds, and answered the
development questions on the production backend:

| Model | Fully right, no documentation | Fully right, documentation | Composite, no documentation |
| --- | --- | --- | --- |
| Deployed model | 9 of 96 | 12 of 96 | 0.5140 |
| Seed 42 | 8 | 14 | 0.4755 |
| Seed 43 | 8 | 14 | 0.4779 |
| Seed 44 | 8 | 13 | 0.4678 |
| Mean of the seeds against the deployed model (95% interval) | -0.010 (-0.073 to +0.049) | +0.017 (-0.035 to +0.069) | -0.040 (-0.071 to -0.009) |

- No difference in fully right answers is proven, with or without documentation.
- The composite is 0.036 to 0.046 lower, and the release gate allows a loss of 0.02. The
  answers share fewer words with the references and contain fewer needed names. Their code
  runs about as often.
- Three models trained on the first 283 of these rows gave the same picture: 5 to 8 answers
  fully right without documentation, 15 to 17 with it, composite 0.472 to 0.479.

So none of these models was published and the deployed model stays. More rows of this kind
are not expected to change the result. The reports are in
`eval/reference/trained-on-396-rows/`.

## Caveats

- Every metric is automatic, and none proves that an answer is right. `score` rewards the
  right names, code that parses and the wording of the reference. `api_valid` and
  `code_runs` find code that is certainly wrong. No request is sent to an app, so code that
  runs can still be wrong. There is no human evaluation.
- The intervals cover the choice of questions. The deployed model comes from one training
  run with one seed, so the spread between runs is unknown.
- In the comparison with the base model, answers ended at 256 tokens. The base model writes
  longer ones and was cut off more often: 20 of its 23 failures in `code_valid`, and 10 of
  the 15 of the fine-tune, are answers that end inside a code block. 3 answers of each model
  have no Python block at all, and the code of 2 of the fine-tune does not parse. On the 75
  questions where neither was cut off there, the base model passes 72 and the fine-tune 71.
- The first 108 evaluation questions were written in the same way as the rows that the
  deployed model was trained on. The checks for overlap compare words, so they can miss a
  paraphrase.
