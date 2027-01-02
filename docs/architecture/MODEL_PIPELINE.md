---
description: "How training rows are written and chosen, how a model is trained and passes two gates, and how its release is published, deployed and taken back."
---

# Model pipeline

This page explains how documentation becomes training rows, how a model is trained on them,
and which gates it must pass before it is deployed. It is for engineers who train a model or
change the data, the gates or the release process.

## Current state

The deployed model is `v2026.11.14-72d6b37`, a LoRA fine-tune of
Qwen2.5-Coder-1.5B-Instruct. This pipeline made it: Train run 43622001406 trained it from
commit `72d6b37` on a Kaggle T4, and release pull request #53 put it into
`model-release.json`. It replaced `v2026.11.13-2b04940`, a fine-tune of TinyLlama 1.1B.

- Its scores, and how it compares with its base model, are in
  [Evaluation](../EVALUATION.md#results).
- It was trained on other rows and with other settings than the repository has today. The
  [model card](../../MODEL_CARD.md#training-data) describes both.
- Three models trained on the rows of today were not better and were not released
  ([measurements](../EVALUATION.md#models-trained-on-the-current-rows)).

## Pipeline

```mermaid
flowchart LR
    Docs["FastAPI documentation<br/>of the pinned version"] --> Rows["Rows<br/>a model writes them,<br/>programs choose"]
    Rows --> Data[("data/*.jsonl")]
    Data --> Validate["data validate"]
    Validate --> Train["LoRA fine-tune<br/>on a Kaggle GPU"]
    Train --> G1{"Gate 1<br/>better than<br/>the base model?"}
    G1 -->|no| Stop1["Nothing is published"]
    G1 -->|yes| Export["Merge, GGUF,<br/>Q4_K_M, SHA-256"]
    Export --> Hub[("Hugging Face Hub<br/>version tag")]
    Hub --> G2{"Gate 2<br/>not worse than<br/>the deployed model?"}
    G2 -->|no| Stop2["No release<br/>pull request"]
    G2 -->|yes| PR["Release<br/>pull request"]
    PR --> Merge["Merge to main"]
    Merge --> Deploy["release.yml<br/>deploys it"]
```

| Stage | Runs on | Started by | Code |
| --- | --- | --- | --- |
| Rows | Kaggle and GitHub Actions | `rows.yml`, by hand | `kaggle/rows.py`, `scripts/rows/` |
| Validation | CI, and Kaggle before training | Every pull request | `datasets_tools.py` |
| Training and Gate 1 | Kaggle | `train.yml`, by hand | `kaggle/pipeline.py`, `training.py`, `evaluation.py` |
| Merge, export, publishing | Kaggle, or GitHub Actions for the upload | `train.yml` | `export.py`, `scripts/export_gguf.sh` |
| Gate 2 | GitHub Actions | `train.yml`, or a pull request | `eval.yml`, `evaluation.py` |
| Release pull request | GitHub Actions | `train.yml` | `scripts/sync_scores.py` |
| Rollout | GitHub Actions | Merge to `main` | `release.yml` |

## Data

| File | Rows | Use |
| --- | --- | --- |
| `data/fastapi_qa_train.jsonl` | 396 | Training. `instruction`, `input` (code or documentation, can be empty), `output` |
| `data/fastapi_qa_eval.jsonl` | 274 | Both gates. Also has `id`, `category` and `must_include`, the API names that a right answer needs |
| `data/fastapi_qa_dev.jsonl` | 96 | Choosing settings. Same fields as the evaluation rows |
| `data/fastapi_qa_behavior.jsonl` | 32 | Questions from other fields and planted instructions. `must_not_include` has the words that show that the model followed one |
| `data/scope_questions.jsonl` | 300 | 150 questions about FastAPI and 150 about other things, with which `OFF_TOPIC_BELOW` was chosen |

`fastapi-assistant data validate` runs in CI and before every training. It fails on:

- a missing or empty field, or an answer above 2,000 characters;
- a Python block that does not parse;
- an evaluation or development row with a repeated `id`, or with a needed name that its own
  reference answer does not have;
- an exact duplicate within a file;
- a question or an answer that is nearly the same in two files that must stay apart.
  Training, evaluation and development rows are compared with each other, and the behavior
  questions with the training rows.

Questions count as nearly the same from a Jaccard similarity of 0.7 over their content
words, answers from 0.6 over sequences of five words. Documentation in `input` is left out,
because its many words would hide that two questions are equal. Similar questions inside the
training file are only a warning.

`fastapi-assistant data merge` adds the rows of other files to a data file and skips exact
duplicates.

## Training rows

The training rows are written by Qwen2.5-Coder-32B-Instruct, whose Apache-2.0 license sets
no condition for the use of its output. The workflow "Write training rows" (`rows.yml`) runs
the model on two Kaggle kernels with two T4 GPUs each, and programs choose which answers
become rows. It trains, publishes and commits nothing. Its result is the artifact `train`,
which replaces the training file in a pull request.

### How rows are written

On Kaggle, `kaggle/rows.py` runs `scripts/rows/write.py`:

1. **Parts.** The documentation of the FastAPI version in `requirements/serve.txt` is cut
   into parts of up to 2,000 characters from passages that follow each other. A part must
   show Python, a command or a file. Pages about the project, its history and its hosting
   are left out, and so are parts that mostly repeat earlier ones.
2. **Questions.** The model reads a part and writes four questions that it answers, or two
   if the part has no Python. For every third part with Python, one question comes with
   faulty code of a developer. Questions close to a held-out question or to an earlier one
   are dropped.
3. **Answers.** The model answers each question with the part in front of it, or says that
   it cannot.
4. **Rules.** `scripts/rows/rules.py` reads the answer without running it (next section).
5. **Judgement.** The model judges each answer three times, each time asked in another way.
   It copies the sentence of the part that supports the answer and names a mistake if it
   sees one.

No code of an answer runs on Kaggle. The model runs with vLLM in an environment of its own,
because vLLM needs an older FastAPI than the one that the rows are about.

### What the rules look for

- FastAPI that is gone or invented, and code that does not do what the answer says.
- Code that nothing uses, unless the part's own example leaves it unused too.
- The code of the question again, with its parameters only declared in another way.
- Guesses, and mentions of "the documentation" as the source.
- A sentence with four or more words that neither the part, the question nor the code has.
  It usually gives a reason or a benefit that the documentation does not give.
- A test of an app without a path operation, and a dependency that catches an exception
  around its `yield` and does not raise it again.

`tests/test_rows_rules.py` has an example for each rule.

### How rows are chosen

GitHub Actions first runs the code of every answer in the closed container that also
measures `code_runs` (`eval/sandbox`). Then `scripts/rows/choose.py` takes an answer as a
row if all of this is true:

- it is the first answer to its question, and the rules find nothing in it. They are applied
  again here, so that a rule that is newer than the answers counts too;
- its code ran;
- all three judgements find it right;
- the sentence that supports it is in the documentation;
- question, answer and code are not close to those of a held-out row or of a row taken
  before;
- no other row rests on the same sentence, and its page has fewer than 24 rows.

The demand for all three judgements comes from 80 rows that were read one by one. Of 14 with
one judgement against them, 6 were good and 3 wrong. Of 66 with none, 55 were good and 1 was
wrong ([more on these readings](../../MODEL_CARD.md#training-data)).

`scripts/rows/train_file.py` turns the chosen answers into lines of the training file. About
a quarter of the questions are there only with documentation in `input`, as the service
would put it into the prompt: the passage that supports the answer among others that the
search finds. Nearly another quarter are there a second time with the plain result of the
search, whether it helps or not. A question that came with code keeps it in `input`.

### Later passes

A run that names earlier runs (`earlier_runs`) adds rows to theirs. Its kernels see which
questions a part has already and are asked for other points, and parts without a row come
first. The rows that exist stay as they are. The workflow fails if one of them changed or is
not chosen again. They are not made again from the answers, because the search does not
return the same passages on every machine.

A pull request that changes these scripts runs two passes with a stand-in for the model
(`scripts/rows/dry/`).

### Where the present file comes from

Two passes over the 389 parts of 100 pages wrote 2,991 answers:

| Pass | Time on the kernels | Answers | Rows |
| --- | --- | --- | --- |
| 30 December 2026 | 2 h 20 min | 1,510 | 231 |
| 31 December 2026 | 1 h 55 min | 1,481 | 92 |

The 323 rows are 396 lines of the file. The other 2,668 answers were left out, each counted
under the first reason that applied:

| Reason | Answers |
| --- | --- |
| The rules found something | 842 |
| Two or three judgements were against it | 647 |
| One judgement was against it | 446 |
| Too much like a row taken before | 308 |
| The sentence it names is not in the documentation | 280 |
| A second answer, written after the model saw what the rules had found. Only the first pass wrote such answers, and a third of those that were read were right | 80 |
| The code did not run or could not be tried | 59 |
| It shows the code of a held-out answer | 6 |

## Training on Kaggle

`train.yml` pushes `kaggle/pipeline.py` as the private GPU kernel
`<KAGGLE_USERNAME>/fastapi-assistant-train`, waits up to 300 minutes for it, and downloads
its output. Its inputs:

| Input | Effect |
| --- | --- |
| `base_model`, `num_epochs`, `learning_rate` | Settings of the run |
| `push_only` | Creates or updates the kernel without running it |
| `publish_only` | Skips training and publishes the output of the latest finished run |

The settings of a run without inputs:

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen2.5-Coder-1.5B-Instruct` |
| LoRA | Rank 16, alpha 32, dropout 0.05, on the attention and MLP projections |
| Optimisation | 3 epochs, learning rate 2e-4, batches of 1 with 16 accumulated, fp16 |
| Sequence length | 1,024 tokens. The longest row has 741 |
| Loss | Only on the answer. The tokens of the prompt are masked |
| Prompt | `prompts.build_messages` and `encode_chat`, the same as in the service |
| Best checkpoint | By the loss on a tenth of the training file that is held back (`VALIDATION_FRACTION`) |
| Version | `v<YYYY.MM.DD>-<short commit>` |

Training never reads the evaluation file. The workflow needs the Kaggle and Hugging Face
values from the [deployment guide](../DEPLOYMENT.md#accounts-and-where-each-value-goes).

## Gate 1: better than the base model

On the same GPU, the base model (`eval --no-adapter`) and the fine-tune answer the 274
evaluation questions with greedy decoding. The fine-tune is refused if:

- its composite score is not at least 0.005 above that of the base model
  (`min_improvement`), or
- its `api_valid` is worse by more than chance explains.

The kernel then stops before anything is merged or published.

## Merge, export and publishing

1. `export merge` loads the base model in fp16, applies the adapter and writes a full model.
2. `scripts/export_gguf.sh` converts it with a pinned version of llama.cpp to an f16 GGUF
   and quantizes that to `Q4_K_M`, about 1 GB. The chat template is inside the file, so the
   service uses the prompt format of the training without a setting.
3. The pipeline writes the SHA-256 of `model-Q4_K_M.gguf` into the release manifest.
4. `export push` uploads adapter and GGUF to `<HF_NAMESPACE>/fastapi-assistant-lora` and
   `<HF_NAMESPACE>/fastapi-assistant-gguf`, each with a generated model card and the version
   as its tag. It fails if the tag exists, so a published version never changes.

The kernel does step 4 itself if `HF_TOKEN` is attached to it on Kaggle. Otherwise
`train.yml` does it with the GitHub secret.

A candidate is published before Gate 2. If it fails there, it stays on the Hub, but
`model-release.json` never names it, so it is never deployed.

## Gate 2: production backend eval

`eval.yml` scores what the service would run: the GGUF on llama.cpp with the library
versions of `requirements/serve.txt`, greedy decoding and at most 384 new tokens. It has
three jobs:

1. `score` lets the model answer the questions.
2. `run-code` runs the code of each answer in a new container without network, privileges or
   a writable file system. The reference answers run first. If fewer than 95% of them work,
   the container is broken and the job stops.
3. `gate` applies the rules and writes the report into the pull request. It is the only job
   that may write there.

What the candidate is compared with depends on the change:

| Change | Reference |
| --- | --- |
| Another model: a run of `train.yml`, or a pull request that changes `model-release.json` | The model on `main`, scored again in the same run |
| Anything else that can change answers, such as prompts, engines, settings or pinned libraries (`paths` in `eval.yml`) | `eval/baseline.json` on `main` |
| The evaluation questions, with the same model | The new `eval/baseline.json`, which the pull request must contain |

The gate refuses a candidate if one of these is true:

| Rule | Why |
| --- | --- |
| The composite score is more than `MAX_REGRESSION` (0.02) below the reference | The limit for a loss, whether chance explains it or not |
| `score`, `api_valid` or `code_runs` is worse, with the whole 95% interval of the difference below zero | A loss that chance does not explain, however small. The composite sees neither invented APIs nor code that fails |
| The composite score is more than `MAX_REGRESSION` below the best release so far (`eval/best.json`), or that record is for another number of questions | Several small losses would each pass and add up. With other questions, renew the record with `fastapi-assistant gate --update-best` |

Both models answer the same questions, so the interval is calculated from the difference on
each question (`compare` in `evaluation.py`, 10,000 bootstrap samples). It shows much
smaller differences than two averages do. `scripts/paired_bootstrap.py` prints the same for
any two reports. [Evaluation](../EVALUATION.md#metrics) explains the metrics.

The model is asked directly, without retrieval. A change of the search or of `service.py`
starts the gate, but its effect on served answers is not measured. For that, run
`fastapi-assistant eval --rag`.

## Release manifest

`model-release.json` alone decides which weights are deployed. Release turns it into
environment variables with `fastapi-assistant export env model-release.json`:

| Field | Becomes |
| --- | --- |
| `model_version` | `MODEL_VERSION` in answers and metrics, the label of the Cloud Run revision, and the first part of the cache namespace at the edge |
| `base_model` | `BASE_MODEL_NAME` |
| `finetuned` | `FINETUNED_WEIGHTS`, which `/health` shows as `uses_adapter` |
| `gguf.repo_id`, `gguf.filename`, `gguf.revision` | `GGUF_REPO_ID`, `GGUF_FILENAME`, `GGUF_REVISION` |
| `gguf.sha256` | `GGUF_SHA256`, which is checked before the model is loaded |
| `adapter` | `ADAPTER_REPO_ID` and `ADAPTER_REVISION`, for the transformers backend |
| `chat_format` | `LLAMACPP_CHAT_FORMAT`. Optional, and only for a GGUF without a chat template |
| `eval` | Nothing. A record of Gate 1 |

## Rollout

After Gate 2, `train.yml` opens the release pull request from `release/<version>`. It
changes `model-release.json`, `eval/baseline.json`, `eval/baseline.md` and `eval/best.json`,
and the score tables that `scripts/sync_scores.py` generates from the baseline. CI fails if
a table does not match.

Merging it deploys the model:

1. Release copies the GGUF to the GitHub release `weights-<version>` and deploys a new Cloud
   Run revision with the values of the manifest.
2. The new instance downloads the file from there, or from the Hub if that fails, checks the
   SHA-256 and loads it. It gets traffic once `/ready` answers 200. With a wrong hash the
   model is not loaded and the revision never becomes ready.
3. The edge Worker gets a new cache namespace, so answers of the previous model are not
   served.

The [runbook](../operations/RUNBOOK.md#deploy-a-new-model-release) has the commands.

## Rollback

Revert the release pull request. Release then deploys the previous manifest. Its weights are
still on the Hub under their tag, so nothing is trained or exported again.

The revert also brings back the baseline of that release. If the evaluation set has changed
since, that baseline does not fit the questions any more: follow [Model
rollback](../operations/ROLLBACK.md#model-rollback), which also names the release to return
to.

## Known gaps

- **Answers are often wrong.** The deployed model names the right APIs more often than its
  base model, but [many answers](../EVALUATION.md#results) use an invented API or have code
  that fails.
- **Documentation in the prompt has no proven gain** with this model
  ([measurement](../EVALUATION.md#documentation-in-the-prompt)).
- **The present rows have not made a better model**, so the deployed one is not from this
  file.
- **Gate 2 does not see retrieval**, and no gate has a human read the answers.

What could come next is in the [roadmap](../project/roadmap.md).
