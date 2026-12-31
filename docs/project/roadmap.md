---
description: "Where the project is heading: what is being worked on now, next and later."
---

# Roadmap

This is where the project is heading. It is a plan, not a promise: priorities change
with what contributors pick up and what the evaluation shows. What is already released
is in the [changelog](../../CHANGELOG.md).

To propose something new, open a
[feature request](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/issues/new/choose).

The order follows from the [audit of December 2026](../audit/2026-12-AUDIT.md): about one
in five answers with code uses an API that does not exist. The evaluation measures that,
the release gate judges it, and every answer says what the API check found in its code.
Next is what helps the model to be right.

## Now

| Item | Why |
| --- | --- |
| A model that uses documentation | The current model gains little from the documentation search: of 96 development questions (December 2026), 12 are answered fully right with documentation, 9 without, and 33 with exactly the right names in the prompt. Correcting answers afterwards does not help either ([measurements](../../MODEL_CARD.md#limits-of-documentation-with-this-model)). So the next step is the model. Its training data is written: an open model wrote the rows from the documentation of FastAPI 0.168.4, and some carry the passages that the search finds, whether they help or not ([how](../architecture/MODEL_PIPELINE.md#training-rows)). A model trained on them comes next, and it is released only if it passes the release gate. Declining other topics stays with the service, which does it before the model is asked. The base stays Qwen2.5-Coder-1.5B: on the same questions Qwen3.5-2B, also untrained, was not better, wrote 30% slower, and ran into the token limit in 9 of 10 answers. Retrieval becomes the default only if the answers get better. |

## Next

| Item | Why |
| --- | --- |
| Narrower deployer permissions | Grant the CI deployer access to individual secrets instead of the whole project (audit item O-4). |

## Later

| Item | Why |
| --- | --- |
| Faster generation | The image uses AVX2 at most. llama.cpp can carry several CPU variants and choose at the start; to be measured on Cloud Run first. |
| Documentation search and the API check as MCP tools | Other assistants could use them, whatever model they run. |
| The evaluation as a public FastAPI benchmark | There is none that is widely used, as far as we know. |
| Backup origin | A Hugging Face Space or a small VM behind the edge circuit breaker (configurations exist in `deploy/`). |
