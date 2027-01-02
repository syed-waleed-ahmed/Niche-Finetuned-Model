---
description: "Where the project is heading, and what was tried without success."
---

# Roadmap

Where the project is heading. It is a plan and no promise: the order changes with what
contributors pick up and what the evaluation shows. The [changelog](../../CHANGELOG.md) has
what is released. To propose something, open a [feature
request](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/issues/new/choose).

## The open problem

The model is wrong too often. More than one in five answers with code use an API that does
not exist. The evaluation measures this, the release gate judges it, and every answer names
what the check found. What is missing is a model that is right more often.

It lacks the names of APIs. With exactly the right names in the prompt it answers 33 of 96
development questions fully right, against 9 without documentation and 12 with it. Three
ways to give it these names did not work:

| Tried | Result |
| --- | --- |
| Correct an answer after the check | The corrected code often does not fit the question ([measurement](../EVALUATION.md#correcting-answers-and-reranking-passages)) |
| Rank the passages of the documentation again | Not more needed names in the prompt, or too slow ([measurement](../EVALUATION.md#correcting-answers-and-reranking-passages)) |
| Train on rows that an open model wrote from the documentation | No more answers fully right, and a lower composite score ([measurement](../EVALUATION.md#models-trained-on-the-current-rows)) |

Another base of the same size did not help either. On the same questions Qwen3.5-2B, also
without training, was not better, wrote 30% slower, and ran into the token limit in 9 of 10
answers.

A next attempt needs a new idea. More rows of the same kind are not expected to change the
result. If you have one, an
[issue](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/issues/new/choose) is the
best place to start.

## Later

| Item | Why |
| --- | --- |
| Python 3.13 in the container image | Hypercorn 0.19 needs it. That version reads a connection on after an early answer, so the correction in `server.py` can go |
| Backup origin with the fine-tuned model | A small VM behind the edge (configuration in `deploy/vm/`). Until then another model answers while Cloud Run is away ([ADR-011](../architecture/DECISIONS.md#adr-011-let-another-model-answer-while-the-origin-is-away)) |
| Documentation search on by default | When answers get better with it. For the deployed model [no gain is proven](../EVALUATION.md#documentation-in-the-prompt) |
