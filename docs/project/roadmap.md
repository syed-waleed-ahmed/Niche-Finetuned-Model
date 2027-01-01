---
description: "Where the project is heading: what comes next and later."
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
last row under Later), so the deployed model stays.

## Next

| Item | Why |
| --- | --- |
| An uptime check that runs every few minutes | GitHub skips most scheduled runs, so the check runs only a few times a day. A cron trigger of the edge Worker would run on time. |

## Later

| Item | Why |
| --- | --- |
| The tools for coding agents without a wait | On Cloud Run a call waits while an answer is written ([why](../architecture/DECISIONS.md#adr-003-cloud-run-with-request-based-billing-and-a-maxscale-cap-as-the-primary-origin)). A small service of their own, without the model, would answer at once. |
| Backup origin | A Hugging Face Space or a small VM behind the edge circuit breaker (configurations exist in `deploy/`). |
| A model that is right more often | With exactly the right names in the prompt the deployed model answers 33 of 96 development questions fully right, against 9 without documentation and 12 with it (December 2026), so the names are what it lacks. Three ways to give them to it did not work: correcting an answer afterwards, ranking the passages again ([measurements](../../MODEL_CARD.md#limits-of-documentation-with-this-model)), and training on rows that an open model wrote from the documentation of FastAPI 0.168.4 ([how](../architecture/MODEL_PIPELINE.md#training-rows)). Models trained on those rows are not better in fully right answers and score 0.04 lower in the composite that the release gate judges, with 283 rows as with 396 ([measurements](../../MODEL_CARD.md#models-trained-on-the-rows-of-today)), so a next attempt needs another idea than more rows of this kind. The base stays Qwen2.5-Coder-1.5B: on the same questions Qwen3.5-2B, also untrained, was not better, wrote 30% slower, and ran into the token limit in 9 of 10 answers. Retrieval becomes the default only if the answers get better. |
