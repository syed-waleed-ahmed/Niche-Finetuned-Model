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
in five answers with code uses an API that does not exist. The
evaluation measures that now and the release gate judges it. Next is what helps the model to
be right.

## Now

| Item | Why |
| --- | --- |
| Checked answers | Compare the code of every answer with the installed libraries and tell the reader what does not exist, with similar names that do. Decline questions from other fields, which the model does not do by itself: it answered all 16 in the evaluation. |

## Next

| Item | Why |
| --- | --- |
| A model that uses documentation | The search was rebuilt in December 2026, but the current model gains little from it: 12 of 96 answers are fully right with documentation, 9 without, and 33 with exactly the right names in the prompt. Correcting answers afterwards did not help either ([measurements](../../MODEL_CARD.md#limits-of-documentation-with-this-model)). So the next step is the model: the current base and a newer one of similar size (Qwen3.5-2B) on the same evaluation, and training data with real documentation, misleading passages and refusals. Retrieval becomes the default only if the answers get better. |
| Narrower deployer permissions | Grant the CI deployer access to individual secrets instead of the whole project (audit item O-4). |

## Later

| Item | Why |
| --- | --- |
| Faster generation | The image uses AVX2 at most. llama.cpp can carry several CPU variants and choose at the start; to be measured on Cloud Run first. |
| Documentation search and the API check as MCP tools | Other assistants could use them, whatever model they run. |
| The evaluation as a public FastAPI benchmark | There is none that is widely used, as far as we know. |
| Backup origin | A Hugging Face Space or a small VM behind the edge circuit breaker (configurations exist in `deploy/`). |
