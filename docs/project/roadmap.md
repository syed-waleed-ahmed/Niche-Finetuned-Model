---
description: "Where the project is heading: what is being worked on now, next and later."
---

# Roadmap

This is where the project is heading. It is a plan, not a promise: priorities change
with what contributors pick up and what the evaluation shows. What is already released
is in the [changelog](../../CHANGELOG.md).

To propose something new, open a
[feature request](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/issues/new/choose).

## Now

| Item | Why |
| --- | --- |
| Larger, more varied training set | Keyword recall did not move with the first fine-tune (0.426 against the base model's 0.432). With 151 more training rows (351 to 502) and the Qwen base model it rose to 0.685 (#44, #53), but about a third of the required API names are still missing, and live answers still get FastAPI wrong. More questions per topic, especially on the weakest categories (logging, deployment, rate limiting, streaming), should help. |
| Measure retrieval with the fine-tuned model | Retrieval was measured on the base model only, where it was a trade-off. The fine-tune trained on context examples, so `fastapi-assistant eval --rag` on it decides whether retrieval should become the default. |

## Next

| Item | Why |
| --- | --- |
| Narrower deployer permissions | Grant the CI deployer access to individual secrets instead of the whole project (audit item O-4). |
| A generation check in the uptime probe | The probe covers `/health` and `/v1/models`; a tiny generation would also catch a broken model. |

## Later

| Item | Why |
| --- | --- |
| Retrieval on by default | Answers grounded in the FastAPI documentation are more accurate; the index needs to fit the image size and cold-start budget. |
| Backup origin | A Hugging Face Space or a small VM behind the edge circuit breaker (configurations exist in `deploy/`). |
| Evaluation with an LLM judge | ROUGE-L and keyword recall miss answers that are right but worded differently. |
