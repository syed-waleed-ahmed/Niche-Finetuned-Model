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
in five answers with code uses a FastAPI API that does not exist, and the evaluation does
not see it. So the evaluation comes first, then what helps the model to be right.

## Now

| Item | Why |
| --- | --- |
| An evaluation that sees wrong code | Check every import, attribute and keyword argument of an answer against the pinned FastAPI version (`api_valid`), and run the code in a closed container to fill in `code_runs`. Report unfinished answers next to `code_valid`. |
| A larger evaluation set | 108 items can only show differences of about 0.058, and the release gate judges 0.02. About 300 items, at least 5 in each category, with off-topic questions and injection attempts, and a gate that compares the models question by question. |
| The answer length | 14 of 108 answers are cut off at 256 tokens. Whether a higher limit or shorter training answers help is for the evaluation to decide. |

## Next

| Item | Why |
| --- | --- |
| Better retrieval | Keyword search next to embeddings, short entries for the API reference, no pages that are not documentation, no code blocks cut in half, and the documentation of the FastAPI version in use. In a first measurement this brought 55% instead of 32% of the needed API names into the prompt. It becomes the default only if the answers get better. |
| Checked answers | Run the API check on every answer and show the result: checked against a named FastAPI version, or what is wrong. |
| A model comparison | The current base model and a newer one of similar size (Qwen3.5-2B), each with and without retrieval, on the same evaluation. Training data with real documentation, misleading passages and refusals. |
| Narrower deployer permissions | Grant the CI deployer access to individual secrets instead of the whole project (audit item O-4). |

## Later

| Item | Why |
| --- | --- |
| Faster generation | The image uses AVX2 at most. llama.cpp can carry several CPU variants and choose at the start; to be measured on Cloud Run first. |
| Documentation search and the API check as MCP tools | Other assistants could use them, whatever model they run. |
| The evaluation as a public FastAPI benchmark | There is none that is widely used, as far as we know. |
| Backup origin | A Hugging Face Space or a small VM behind the edge circuit breaker (configurations exist in `deploy/`). |
| Scores from one source | The documents repeat them by hand and have drifted before. Generate them from `eval/baseline.json`. |
