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
the release gate judges it, and every answer says what the API check found in its code. A
model that is right more often was the next step, and what was tried did not give one (the
last row under Later), so the deployed model stays and the other items come first.

## Now

| Item | Why |
| --- | --- |
| Narrower deployer permissions | Grant the CI deployer access to individual secrets instead of the whole project (audit item O-4). |

## Next

| Item | Why |
| --- | --- |
| Faster generation | The image uses AVX2 at most. llama.cpp can carry several CPU variants and choose at the start; to be measured on Cloud Run first. |
| Documentation search and the API check as MCP tools | Other assistants could use them, whatever model they run. |

## Later

| Item | Why |
| --- | --- |
| The evaluation as a public FastAPI benchmark | There is none that is widely used, as far as we know. |
| Backup origin | A Hugging Face Space or a small VM behind the edge circuit breaker (configurations exist in `deploy/`). |
| A model that is right more often | With exactly the right names in the prompt the deployed model answers 33 of 96 development questions fully right, against 9 without documentation and 12 with it (December 2026), so the names are what it lacks. Three ways to give them to it did not work: correcting an answer afterwards, ranking the passages again ([measurements](../../MODEL_CARD.md#limits-of-documentation-with-this-model)), and training on rows that an open model wrote from the documentation of FastAPI 0.168.4 ([how](../architecture/MODEL_PIPELINE.md#training-rows)). Models trained on those rows are not better in fully right answers and score 0.04 lower in the composite that the release gate judges, with 283 rows as with 396 ([measurements](../../MODEL_CARD.md#models-trained-on-the-rows-of-today)), so a next attempt needs another idea than more rows of this kind. The base stays Qwen2.5-Coder-1.5B: on the same questions Qwen3.5-2B, also untrained, was not better, wrote 30% slower, and ran into the token limit in 9 of 10 answers. Retrieval becomes the default only if the answers get better. |
