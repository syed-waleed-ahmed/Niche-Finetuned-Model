---
description: "Five open models on 274 held-out questions about FastAPI, with the meaning of each column and the steps to add another model."
---

# FastAPI benchmark

274 questions about FastAPI, each with a reference answer and the API names that a correct
answer needs. They decide whether a new model of this project may be released. Any other
model can answer them too, and this page compares five.

<!-- benchmark:begin (generated from eval/benchmark/reports by scripts/sync_scores.py) -->

| Model | Right names | Valid API use | Code runs | Code parses | ROUGE-L | Composite | Cut off |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) | 0.538 | 0.893 | 0.787 | 0.931 | 0.384 | 0.606 | 0.120 |
| [granite-4.1-3b](https://huggingface.co/ibm-granite/granite-4.1-3b) | 0.424 | 0.762 | 0.605 | 0.828 | 0.312 | 0.510 | 0.507 |
| **This project**, `v2026.11.14-72d6b37` | 0.412 | 0.775 | 0.702 | 0.946 | 0.426 | 0.580 | 0.000 |
| [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) | 0.355 | 0.792 | 0.642 | 0.929 | 0.342 | 0.527 | 0.153 |
| [Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) | 0.242 | 0.700 | 0.582 | 0.837 | 0.290 | 0.442 | 0.164 |

<!-- benchmark:end -->

Compared with the model of this project, question by question (in brackets the 95% interval
of the difference):

- **Qwen2.5-Coder-7B is better**, without fine-tuning. It has more of the right names
  (+0.126, 0.069 to 0.182), invents fewer APIs (+0.114, 0.048 to 0.179), and more of its
  code runs (+0.079, 0.005 to 0.153). It is more than four times as large, and its median
  answer took 34 s on GitHub's runners against 8 s.
- **Qwen2.5-Coder-1.5B**, the base of the fine-tune, has fewer of the right names (-0.057,
  -0.108 to -0.005), and 15% of its answers ran into the token limit against none. In valid
  API use and in code that runs no difference is proven.
- **Granite 4.1 3B** is twice as large. No difference is proven in right names (+0.012,
  -0.044 to 0.069) or in valid API use (+0.005, -0.078 to 0.093). Half of its answers ran
  into the token limit, so its columns "Code runs" and "Code parses" say more about the
  limit than about its code.
- **Qwen2.5-Coder-0.5B** has far fewer of the right names (-0.170, -0.218 to -0.122).

The intervals for valid API use and for code that runs cover only the questions that both
models answered with code. They can differ from the differences between the columns.

## Columns

Every model gets the same system prompt and no documentation, and answers with greedy
decoding, as a Q4_K_M file on llama.cpp, with at most 384 tokens.
[Evaluation](EVALUATION.md#metrics) has the exact definitions.

| Column | Meaning |
| --- | --- |
| Right names | Share of the needed names in the answer, such as `Depends` or `status_code` (`keyword_recall`) |
| Valid API use | Share of the answers with code in which the API check finds nothing wrong (`api_valid`) |
| Code runs | Share of the answers whose code runs in a closed container (`code_runs`) |
| Code parses | Share of the code blocks that are valid Python (`code_valid`). An answer without code counts as 0 where the reference has code |
| ROUGE-L | Overlap with the wording of the reference (`rouge_l`) |
| Composite | Mean of right names, code parses and ROUGE-L. The release gate uses it |
| Cut off | Share of the answers that ran into the token limit |

Keep these limits in mind:

- ROUGE-L, and with it the composite, favours answers as short as the references. The model
  of this project was trained on that style. The other columns do not depend on it.
- The questions are public, so a model may have seen them in training.
- There is one run per model, with greedy decoding. It says nothing about the spread of
  sampled answers.
- A needed name can already stand in the question, and an answer that repeats the question
  then contains it.

## Add a model

1. Add `eval/benchmark/models/<name>.json` with the Hugging Face repository, file, revision
   and SHA-256 of a GGUF file, like the ones that are there. Its license has to allow this
   use, and it should fit into 16 GB of memory. Open a pull request.
2. The Benchmark workflow answers the questions with every model that has no report yet, and
   runs the code of the answers.
3. Commit the report from the artifact `benchmark-reports`, unchanged, to
   `eval/benchmark/reports/`. Then run `python scripts/sync_scores.py`, which writes the
   table above.

## Try a model on your own machine

Any server with an OpenAI-compatible API works, for example Ollama, vLLM or llama.cpp:

```bash
pip install -e .
export ENGINE_BACKEND=remote REMOTE_BASE_URL=http://localhost:11434
export REMOTE_MODEL=qwen2.5-coder:7b MODEL_VERSION=qwen2.5-coder-7b
fastapi-assistant eval --report report.json

docker build -t fastapi-assistant-sandbox eval/sandbox   # runs the code of the answers
fastapi-assistant run-code report.json

python scripts/paired_bootstrap.py report.json eval/baseline.json   # with 95% intervals
```

The questions are in `data/fastapi_qa_eval.jsonl`. Please do not train on them. The [rules
of this project](project/contributing.md#evaluation-integrity) forbid it too.
