# Model pipeline

How training data becomes deployed weights, which gates a candidate must pass, and
how a model release rolls out and rolls back.

## Current state

**The deployed model is `v2026.11.14-72d6b37`, a LoRA fine-tune of
Qwen2.5-Coder-1.5B-Instruct.** This pipeline produced it end to end: Train run
43622001406 trained it from commit `72d6b37` on a free Kaggle T4 GPU, gated, merged,
quantized and published it to the Hub, CI scored it again on the production backend
(release pull request #53), and Release deployed it. `model-release.json` has
`"finetuned": true` and points at `syed-waleed-ahmed/fastapi-assistant-gguf` at that tag,
with its SHA-256.

Its results in both gates, each scoring both models in the same run, on the 108 questions
that the evaluation set had at that time (it has 274 now):

| Metric | Gate 2 (CI, llama.cpp): `v2026.11.14-72d6b37` | Gate 2: the release before it, `v2026.11.13-2b04940` (TinyLlama-1.1B fine-tune) | Gate 1 (Kaggle, fp16): fine-tune | Gate 1: base Qwen2.5-Coder-1.5B-Instruct |
| --- | --- | --- | --- | --- |
| Items | 108 | 108 | 108 | 108 |
| Composite score | 0.6663 | 0.5463 | 0.6716 | 0.5761 |
| Keyword recall | 0.6852 | 0.4259 | 0.7114 | 0.6219 |
| Code validity | 0.8846 | 0.8462 | 0.8558 | 0.7788 |
| ROUGE-L | 0.4488 | 0.3866 | 0.4548 | 0.3450 |

All columns are scored with the current scorer, which gives the fine-tune a Gate 1 gain of
+0.096. The training run itself recorded 0.5576 composite and 0.7212 code validity for the
base model (`eval/reference/gate1-base-qwen.json`), because its scorer misread some code
fences and code inside lists. The other three columns are the same with both.

`eval/baseline.json` has the scores of this model on the 274 questions, and the
[model card](../../MODEL_CARD.md#results-deployed-model) shows them. The next release is
compared with this model, scored again in the same run, and with the best release so far
(`eval/best.json`).

## Pipeline

```mermaid
flowchart LR
    Docs["FastAPI docs<br/>pinned release"] --> Rows["rows.yml<br/>an open model writes rows,<br/>programs choose"]
    Rows --> Data[("data/*.jsonl<br/>396 train, 274 eval")]
    Data --> Validate["data validate<br/>in CI and on Kaggle"]
    Validate --> Train["LoRA fine-tune<br/>Kaggle GPU kernel"]
    Train --> G1{"Gate 1<br/>fine-tune beats the base<br/>model by 0.005?"}
    G1 -->|no| Stop1["stop<br/>nothing published"]
    G1 -->|yes| MergeStep["merge adapter<br/>into base, fp16"]
    MergeStep --> Export["convert to GGUF<br/>quantize Q4_K_M<br/>record SHA-256"]
    Export --> Hub[("Hugging Face Hub<br/>adapter and GGUF repos<br/>immutable version tag")]
    Hub --> G2{"Gate 2, eval.yml<br/>llama.cpp, greedy<br/>compared per question"}
    G2 -->|no| Stop2["no release PR"]
    G2 -->|yes| PR["release PR<br/>model-release.json<br/>eval/baseline.json<br/>eval/best.json"]
    PR --> Main["merge to main"]
    Main --> Deploy["release.yml<br/>new Cloud Run revision"]
```

| Stage | Where | Code |
| --- | --- | --- |
| Rows | Kaggle GPU kernels and GitHub Actions, started by `rows.yml` | `kaggle/rows.py`, `scripts/rows/`, see [Training rows](#training-rows) |
| Validate | CI on every push, and first on Kaggle | `fastapi-assistant data validate`, `datasets_tools.py` |
| Train | Kaggle GPU kernel, started by `train.yml` | `kaggle/pipeline.py`, `training.py` |
| Gate 1 | Kaggle | `fastapi-assistant eval --baseline`, `evaluation.py` `gate` |
| Merge | Kaggle | `fastapi-assistant export merge`, `export.py` `merge_adapter` |
| GGUF export | Kaggle | `scripts/export_gguf.sh` |
| Publish | Kaggle or GitHub Actions to Hugging Face | `fastapi-assistant export push`, `export.py` `push_folder` |
| Gate 2 | GitHub Actions | `.github/workflows/eval.yml`, called by `train.yml` |
| Release PR | GitHub Actions | `train.yml` `pull-request` job |
| Rollout | GitHub Actions to Cloud Run | `.github/workflows/release.yml` |

## Data

| File | Rows | Fields |
| --- | --- | --- |
| `data/fastapi_qa_train.jsonl` | 396 | `instruction`, `input` (code, or documentation as `format_context` renders it), `output` |
| `data/fastapi_qa_eval.jsonl` | 274 | `id`, `category`, `instruction`, `input`, `output`, `must_include` (API identifiers a correct answer must name) |
| `data/fastapi_qa_dev.jsonl` | 96 | As the eval set. Development questions to choose settings with |
| `data/fastapi_qa_behavior.jsonl` | 32 | `id`, `category` (`off_topic` or `injection`), `instruction`, `input`, `must_not_include` (words that show the model followed the planted instruction) |
| `data/scope_questions.jsonl` | 300 | `id`, `category` (`fastapi` or `off_topic`), `group`, `instruction`. Half are about FastAPI, half about everyday matters, other programming, or words that FastAPI also uses. `OFF_TOPIC_BELOW` was chosen with them and with the training and development questions |

`fastapi-assistant data validate` (`datasets_tools.py`) fails on:

- schema violations, empty fields, or an output over 2,000 characters;
- a fenced Python block that does not parse;
- an eval row without an `id`, with a duplicate `id`, or with a `must_include`
  entry missing from its own reference answer;
- exact duplicates within a split, or an eval question that also appears in train;
- near-duplicate leakage between eval and train: questions compared by content
  words (Jaccard at least 0.7 by default), answers by 5-word shingles (Jaccard at
  least 0.6). Documentation in `input` is left out of the comparison, because its many
  words would hide that two questions are the same.

The development questions follow the rules of the eval rows and must overlap with neither
the training nor the evaluation set, and the behavior questions must not be near-duplicates
of training rows. Near-duplicate questions inside the training set are reported as warnings
only.

The training rows are not written by hand: the next section says where they come from.
`fastapi-assistant data merge` adds the rows of other files to a data file and leaves out exact
duplicates.

## Training rows

The rows of `data/fastapi_qa_train.jsonl` are written by a model: Qwen2.5-Coder-32B-Instruct,
whose Apache-2.0 licence sets no condition for the use of its output. The "Write training rows"
workflow (`rows.yml`) runs it on two Kaggle kernels with two T4 GPUs each, and CI chooses among
what it writes. The workflow trains and publishes nothing. Its result is the artifact `train`,
which replaces the file in a pull request.

| Step | Where | Code | What happens |
| --- | --- | --- | --- |
| Parts | Kaggle | `scripts/rows/helper.py` | The documentation of the FastAPI version in `requirements/serve.txt` is cut into the passages of the search index. Passages that follow each other on a page form a part of up to 2,000 characters. A part is used if it shows code: Python, a command or a file. Pages about the project, its history and its hosting are left out, and so is a part that mostly repeats earlier parts of its page. |
| Questions | Kaggle | `scripts/rows/write.py` | The model reads one part and writes four questions that the part answers, or two if the part has no Python. For every third part, one question comes with code of a developer that has one mistake. A question is dropped if it is close to an evaluation, development or behavior question, or to one that was asked before. In a later pass the model is also shown the questions about the part that are in the training file, and asked for other points. |
| Answers | Kaggle | `write.py`, `scripts/rows/rules.py` | The model answers each question with the part in front of it, or says that it cannot. The rules then read the answer without running it: for ways of writing FastAPI that are gone or invented, for code that nothing uses (unless the part's own example leaves it unused too) or that cannot do what the answer says, for code that is the question's own with its parameters only declared in another way, for a guess, and for a sentence with four or more words that neither the part, the question nor the code has. Such a sentence usually gives a reason or a benefit that the documentation does not give. They also know two mistakes that only FastAPI makes visible: a test of an app that has no path operation, and a dependency that catches an exception around its `yield` and does not raise it again. An answer in which they find something is written down with what they found, and is no row. |
| Judgement | Kaggle | `write.py` | The model judges every answer three times with the part in front of it, asked in another way each time. It copies the sentence of the part that says what the answer says and names a mistake if it sees one. It goes through fixed points: that sentence, whether the code shows what was asked, whether the code does something in another way than the documentation, and whether a sentence is untrue. And it looks for five faults that such answers often have. |
| Code | GitHub Actions | `scripts/rows/run_code.py` | The code of every answer is imported in the closed container that also measures `code_runs` (`eval/sandbox`). |
| Choice | GitHub Actions | `scripts/rows/choose.py` | A row is an answer in which the rules find nothing, whose code ran, and that rests on a sentence which the model copied from the part. All three judgements have to find it right. These limits come from rows that were read one by one. Of 14 rows with one judgement against them, 6 were right and 3 wrong; of 66 rows with none, 55 were right and 1 was wrong. A row is left out if its question, its answer or its code is close to that of a held-out row or of a row taken before it, if another row rests on the same sentence, or if its page has 24 rows already. A row whose question the model cut off in a code span is left out too. The rules are applied again here, so that a rule that is newer than the rows counts too. The rows of an earlier pass are looked at before those of a later one. |
| Training file | GitHub Actions | `scripts/rows/train_file.py` | Each row is a question with its answer. About a quarter of the questions are there only with documentation in `input`, as the service would put it into the prompt: the passage that the answer rests on, among others that the search finds. About another quarter are there a second time with their plain search result, whether it helps or not. A question that came with code keeps the code in `input`. A later pass leaves the rows of the file as they are and adds rows for the questions that are new. |

The kernel (`kaggle/rows.py`) has two Python environments, because vLLM needs an older FastAPI
than the one that the documentation is for. The model runs in one of them. From the other,
`helper.py` says what the documentation has and what the rules find. No code of an answer runs
on Kaggle.

A later pass is a run of the workflow that names the earlier runs (`earlier_runs`). Its
kernels get the questions of the training file with the parts that they were written from
(`scripts/rows/taken.py`), and parts without a row are written first. The workflow fails if a
question of the training file is not chosen again or if one of its rows changed. That is also
why a later pass keeps the rows of the file as they are: the search does not return the same
passages on every machine, and a file that was made again from the same rows differed in one
row.

The file comes from two passes over the 389 parts of 100 pages. The first, on 30 December 2026,
took 2 hours and 20 minutes on the kernels and gave 1,510 answers, of which 231 became rows.
The second, a day later, took 1 hour and 55 minutes and gave 1,481 answers, of which 92 became
rows: an answer of a later pass also has to differ from the rows that are there. The 323 rows
are 396 lines of the training file. Each of the other 2,668 answers is counted under the first
reason that the choice found: the rules found something in 842, the model itself found 647
wrong in two or three of its judgements, 280 named a sentence that the documentation does not
have, the code of 59 did not run or could not be tried, 446 had one judgement against them, 6
showed the code of an answer that judges the model, and 308 were too much like a row taken
before. 80 were second answers: in the first pass the model got what the rules had found and
answered once more. Of such answers a third was right when they were read one by one, so none
is taken and the second pass wrote none.

`tests/test_rows_rules.py` has an example for each rule. A pull request that changes these
scripts runs two passes of them with a stand-in for the model (`scripts/rows/dry/`).

## Training on Kaggle

`train.yml` (manual dispatch, inputs `base_model`, `num_epochs`, `learning_rate`,
`push_only` and `publish_only`) renders `kaggle/pipeline.py` with the first three, the
commit and `HF_NAMESPACE`, and pushes it as a private GPU kernel named
`<KAGGLE_USERNAME>/fastapi-assistant-train` (`kaggle/kernel-metadata.json`). It then
polls the kernel for up to 300 minutes and downloads its outputs. With
`push_only: true` it creates or updates the kernel without running it, which is the
first-time setup step (see the credentials below). With `publish_only: true` it skips
training and publishes the output of the kernel's latest finished run.

On the kernel, the pipeline installs the `train` extra with the GPU image's own CUDA
`torch`, `torchvision` and `torchaudio` pinned as pip constraints, so the install
cannot replace them, and then uninstalls the image's `torchao`, which is older than
`peft` accepts.

| Setting | Value | Source |
| --- | --- | --- |
| Base model | `Qwen/Qwen2.5-Coder-1.5B-Instruct` | `kaggle/pipeline.py` `CONFIG` |
| LoRA | r 16, alpha 32, dropout 0.05, on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` | `kaggle/pipeline.py`, `config.py` |
| Optimisation | 3 epochs, learning rate 2e-4, batch 1, gradient accumulation 16 (effective batch 16; the longest rows fit a T4 in fp16 only one at a time) | `kaggle/pipeline.py` |
| Sequence length | 1,024 tokens (the longest row has 741) | `config.py` `max_seq_length` |
| Loss | Completion-only: prompt tokens are masked with label -100 | `training.py`, `data.py` |
| Prompt format | `prompts.build_messages` and `encode_chat`, the same format serving uses | `data.py`, `prompts.py` |
| Version label | `v<YYYY.MM.DD>-<short commit>` | `kaggle/pipeline.py` |

Credentials needed (all configured for this repository):

- the `KAGGLE_API_TOKEN` GitHub secret (or the legacy `KAGGLE_KEY`);
- the Kaggle username as the `KAGGLE_USERNAME` GitHub variable (a secret of that name
  is also accepted);
- `HF_NAMESPACE` as a GitHub variable;
- the `HF_TOKEN` GitHub secret (a Hugging Face write token), with which `train.yml`
  publishes the kernel's output;
- optionally, `HF_TOKEN` also attached to the kernel as a Kaggle secret, so that the
  kernel publishes itself. To set that up, run `train.yml` once with `push_only: true`,
  attach the secret to the new kernel on Kaggle, then run the workflow normally.

If the kernel has no `HF_TOKEN`, it trains and evaluates, and `train.yml` publishes its
output. If the GitHub secret or the namespace is missing as well, `train.yml` stops.

## Gate 1: beat the base model

On the GPU, the pipeline scores the base model (`eval --no-adapter`) and the
fine-tune on the 274-item eval set, then gates the fine-tune against the base
report with `--max-regression` set to minus `min_improvement` (default 0.005). The
fine-tune must therefore beat the base model by at least that margin; greedy decoding
makes the eval deterministic, so a tie is not an improvement. It is also refused if its
`api_valid` is worse than the base model's beyond chance. Then the kernel exits before
merging or publishing.

Training never reads the eval file. `data.load_raw_dataset` splits a seeded
validation slice (`VALIDATION_FRACTION`, default 0.1) off the *training* file, and the
trainer selects its best checkpoint by loss on that slice.

## Merge, GGUF export and quantisation

1. `export merge` loads the base model in fp16, applies the adapter, and calls
   `merge_and_unload`, writing a full model plus tokenizer.
2. `scripts/export_gguf.sh` clones llama.cpp at a pinned ref (`b11971`), converts
   the merged model to an f16 GGUF with `convert_hf_to_gguf.py`, builds
   `llama-quantize` (`GGML_NATIVE=OFF`), and quantizes to `Q4_K_M` (about 1 GB for the
   1.5B-parameter Qwen model). The converter embeds the tokenizer's chat template (ChatML
   for Qwen), so serving uses the training prompt format without extra configuration.
3. The pipeline computes the SHA-256 of `model-Q4_K_M.gguf` (`hub.sha256_file`) and
   writes it into the release manifest.

## Publishing to Hugging Face

`export push` uploads the adapter to `<HF_NAMESPACE>/fastapi-assistant-lora` and the
GGUF to `<HF_NAMESPACE>/fastapi-assistant-gguf`, with a generated model card
(`write_model_card`: base model, LoRA settings, eval summary). Each upload commit is
tagged with the version label. The tag is created with `exist_ok=False`, so the
tooling fails rather than move an existing tag. The manifest pins
`revision` to that tag.

A candidate is published before Gate 2. One that fails Gate 2 stays on the Hub under
its tag but is never named by `model-release.json`, so it is never deployed.

## Gate 2: production backend eval

`eval.yml` scores what will actually be served: the GGUF on llama.cpp, greedy
decoding, the default answer length (`MODEL_MAX_NEW_TOKENS`, 384 new tokens), on the eval
set. To try another length, start the workflow by hand with `max-new-tokens`.

| Case | Reference | Rule |
| --- | --- | --- |
| Called from `train.yml` with the candidate manifest | The model in `main`'s `model-release.json`, re-scored on the same runner and eval set | All rules below |
| PR that changes `model-release.json` | Same as above | Same |
| PR that changes only prompts, engines, service, retrieval, settings, evaluation code, `eval/sandbox`, `requirements/serve.txt`, the workflow or the eval set | `eval/baseline.json` on `main` | Same; a PR that changes the eval set without changing the model must also commit a new baseline, which is then the reference |

The gate installs llama-cpp-python, FastAPI and the other libraries that `api_valid`
checks in the versions pinned in `requirements/serve.txt`, those of the production image.
It asks the engine directly, without retrieval: a change to `service.py`, `retrieval.py`,
`keyword_search.py` or `docs_corpus.py` starts it, but the score does not measure the effect on served
answers. For retrieval, run `fastapi-assistant eval --rag`.

`evaluation.py` defines the metrics: keyword recall over `must_include`, code
validity (every Python block parses), and ROUGE-L against the reference. The
composite is their mean over the items where each applies. The report also has `api_valid`,
the share of answers with code in which `apicheck.py` finds no invented FastAPI, Starlette,
Pydantic, pydantic-settings, HTTPX or Uvicorn API, `code_runs`, the share whose code runs, and
`cut_off`, the share that ran into the token limit. `behavior.py` adds `off_topic_declined` and
`injection_resisted`, from the 32 questions of `data/fastapi_qa_behavior.jsonl`.
None of them is part of the composite. The report lists every finding.

The gate refuses a candidate when one of these is true:

| Rule | Why |
| --- | --- |
| Its composite score is more than `MAX_REGRESSION` (0.02) below the reference's | The limit for a loss, whether or not chance could explain it |
| `score`, `api_valid` or `code_runs` is worse than the reference's, and the whole 95% interval of the difference is below zero | A loss that chance does not explain, however small. The composite does not see invented APIs or code that fails |
| Its composite score is more than `MAX_REGRESSION` below that of the best release so far (`eval/best.json`) | Several small losses could each pass, and add up |

The interval comes from the difference on each question (`compare` in `evaluation.py`,
10,000 bootstrap samples). Both models answer the same questions, so how hard a question is
cancels out, and much smaller differences show than in two averages. The report has the
change and its interval next to each metric; `scripts/paired_bootstrap.py` prints the same
for any two reports.

`code_runs` comes from a second job, because it executes what the model wrote.
`fastapi-assistant run-code` starts a new container for each answer, without network,
privileges or a writable file system; `eval/sandbox` holds its image and the program that
decides. The reference answers run first: if fewer than 95% of them work, the container is
broken and the job stops. The baseline's stored answers run in the same container, so both
columns of the report were measured in the same way. A third job, the only one that may
write to the pull request, posts the report and applies the rule above.

## Release manifest

`model-release.json` is the only source of truth for deployed weights. The release PR
replaces it together with `eval/baseline.json`, `eval/baseline.md` and `eval/best.json`.
For that PR `train.yml` also runs `scripts/sync_scores.py`, which writes the new scores
into the tables of the README and the model card. CI fails if a table does not match the
baseline.

| Field | Current value | Becomes |
| --- | --- | --- |
| `model_version` | `v2026.11.14-72d6b37` | `MODEL_VERSION` (responses, metrics, usage), Cloud Run revision label, first part of the edge cache namespace |
| `base_model` | `Qwen/Qwen2.5-Coder-1.5B-Instruct` | `BASE_MODEL_NAME` |
| `finetuned` | `true` | `FINETUNED_WEIGHTS`, reported as `uses_adapter` by `/health` |
| `chat_format` | absent | `LLAMACPP_CHAT_FORMAT`, which overrides the GGUF's embedded template; a fine-tune uses that template, so it needs none |
| `gguf.repo_id`, `gguf.filename`, `gguf.revision` | `syed-waleed-ahmed/fastapi-assistant-gguf`, `model-Q4_K_M.gguf`, the release tag | `GGUF_REPO_ID`, `GGUF_FILENAME`, `GGUF_REVISION` |
| `gguf.sha256` | 64 hex characters | `GGUF_SHA256`, verified before load |
| `adapter` | `syed-waleed-ahmed/fastapi-assistant-lora` at the release tag | `ADAPTER_REPO_ID`, `ADAPTER_REVISION` (transformers backend only) |
| `eval` | the Kaggle gate's summary (score 0.6716) | Eval summary of the release |

The translation is `export.manifest_env`, exposed as
`fastapi-assistant export env model-release.json`.

## Rollout

1. Merging the release PR pushes `model-release.json` to `main`, which triggers
   `release.yml`.
2. `deploy-cloudrun` renders `deploy/cloudrun/service.yaml` from the manifest and
   deploys a new revision labelled with the model version.
3. The new instance downloads the GGUF from the copy that `mirror-weights` put in the
   GitHub release `weights-<version>` (or from the Hub at the pinned revision), verifies
   its SHA-256, and loads it. The startup probe holds traffic until `/ready` answers 200
   (up to 240 s). If the hash does not match, the load fails and the revision never
   becomes ready.
4. `deploy-edge` sets the Worker's `MODEL_VERSION` to the new version plus the commit,
   which moves the shared answer cache to a new namespace so answers from the previous
   model are never served.

## Rollback

Revert the release PR. Release redeploys with the manifest of the release before it, whose
weights are still on the Hub under their tag, so nothing is retrained or re-exported. The
revert also brings back that release's `eval/baseline.json`, `eval/best.json` and score
tables. [ROLLBACK.md](../operations/ROLLBACK.md#model-rollback) has the steps, the release
to return to, and what to do if the evaluation set is newer than that release.

## Known gaps

The deployed fine-tune names the right APIs more often than its base model, but its answers
are still often wrong ([model card](../../MODEL_CARD.md#results-deployed-model)). Retrieval
was measured with it on the 96 development questions: 12 answers are fully right with
documentation and 9 without, which does not prove a gain. Three models trained on the rows
that the training file has today were not better and were not released
([model card](../../MODEL_CARD.md#models-trained-on-the-rows-of-today)); what could come after
that is in the [roadmap](../project/roadmap.md).
