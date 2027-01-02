# Contributing

Thank you for helping to improve the FastAPI Niche Assistant. This guide covers the
development setup, the checks that a change has to pass, the rules that protect the
evaluation, and how a new model is proposed.

Everyone who takes part follows the [Code of Conduct](CODE_OF_CONDUCT.md). Report
vulnerabilities privately, as [SECURITY.md](SECURITY.md) describes, and never in an issue.

## Questions, bugs and ideas

[Open an
issue](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/issues/new/choose) for a
bug, an idea or a question. Before you do, please look in the
[documentation](https://syed-waleed-ahmed.github.io/Niche-Finetuned-Model/) and the
[existing
issues](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/issues?q=is%3Aissue),
closed ones included.

- For a failed request, add its `X-Request-ID`. Every response has one, and the logs are
  searched with it.
- For a wrong answer, add the question and the answer. The model is small and wrong answers
  are expected, so they are useful as examples and are not treated as bugs of the service.
- Never paste API keys, tokens or other secrets.

The project is maintained in spare time, so an answer can take a while.

## Before you start

- Look at the [roadmap](docs/project/roadmap.md) and at issues with the label [good first
  issue](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/labels/good%20first%20issue).
- For anything larger than a small fix, open an issue first, so that the approach is agreed
  before you write code.
- Read the [architecture overview](docs/ARCHITECTURE.md). The
  [README](README.md#project-structure) shows where things are.
- Keep each pull request to one logical change.

## Development setup

### In a container

Open the repository in [GitHub
Codespaces](https://codespaces.new/syed-waleed-ahmed/Niche-Finetuned-Model), or locally with
the Dev Containers extension of VS Code. Python 3.11, Node.js 22, all test dependencies and
the Git hooks are installed for you. Continue with [Checks](#checks).

### On your machine

You need Git, Python 3.11 or 3.12, and Node.js 22 or later for the edge Worker and the web
UI. Docker is optional.

```bash
git clone https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model.git
cd Niche-Finetuned-Model
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip

# Without a GPU: this build of torch is much smaller than the default one.
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -e ".[dev,train,postgres]"
```

The tests need no model, no network and no database. To run the service with a real model,
install the `serve` extra and follow the [quickstart](README.md#quickstart).

| Extra | For |
| --- | --- |
| `dev` | Tests, linting and type checks |
| `train` | Fine-tuning. Includes `torch` |
| `torch` | The transformers backend, merging and export |
| `serve` | Everything that the production image runs: `llamacpp`, `postgres`, `rag` and `sentry` |
| `llamacpp` | The production backend. Compiles llama.cpp if there is no wheel for your system |
| `postgres` | Keys per user, usage records, pgvector |
| `rag` | The documentation search |
| `sentry` | Error reports |

### Git hooks

The repository has a [pre-commit](https://pre-commit.com) configuration with ruff, gitleaks
and checks for whitespace and file formats:

```bash
pip install pre-commit
pre-commit install            # run the hooks on every commit
pre-commit run --all-files    # run them once on all files
```

## Checks

CI runs these checks on every pull request. Run those that your change can affect:

```bash
# Python
pytest
ruff check src tests examples eval/sandbox
ruff format --check src tests examples eval/sandbox
mypy
fastapi-assistant data validate          # format, code, duplicates and overlap of the data
python scripts/sync_scores.py --check    # the score tables match eval/baseline.json

# Edge Worker
cd deploy/cloudflare-worker && npm ci && npm run typecheck && npm test && cd ../..

# Web UI
cd web && npm ci && npm run typecheck && npm test && npm run build && cd ..

# Documentation site
pip install -r requirements/docs.txt && mkdocs build --strict
```

`make test`, `make lint`, `make worker-test` and `make web-test` are shortcuts for the same
commands.

The integration tests for Postgres are skipped without a database. To run them, set
`TEST_DATABASE_URL` and start `pytest -m postgres`. CI uses the image
`pgvector/pgvector:pg16`.

CI also builds the container image for two architectures, asks it a real question, and scans
it for vulnerabilities. [SECURITY.md](SECURITY.md#automated-checks) lists the security
checks. Changes to the model, the prompts, the engines or the evaluation also start the
[evaluation gate](docs/architecture/MODEL_PIPELINE.md#gate-2-production-backend-eval), which
takes about 40 minutes.

## Evaluation integrity

A model is released only if it does well on the held-out questions. That means something
only while nobody optimises against them, so these rules are not negotiable:

1. **Never edit `data/fastapi_qa_eval.jsonl` to improve a score.** Do not rewrite, remove or
   relabel a question, a reference answer or its `must_include` names because a model gets
   them wrong. A real mistake in a question is corrected in a pull request of its own that
   shows the evidence and records a new baseline.
2. **Never edit the baselines by hand.** `eval/baseline*.json`, `eval/baseline*.md` and
   `eval/best.json` are written only by `fastapi-assistant eval`, `run-code` and `gate`.
3. **Never train or tune on the held-out questions.** Keep them, and paraphrases of them,
   out of the training data. Do not choose prompts, settings or data by their score. Use the
   development questions for that:
   `fastapi-assistant eval --data data/fastapi_qa_dev.jsonl`. `data validate` finds near
   copies and not paraphrases, so this rule depends on you.
4. **Report results as they are.** Paste the report of the tool. Do not round in your
   favour, drop categories or quote a part of the questions.

### Recording a new baseline

A pull request that changes the held-out questions has to bring a new baseline:

1. Start the workflow "Model eval gate" by hand on your branch. Its last job fails, because
   it still compares with the old questions.
2. Take `eval-report.json` from the artifact `eval-report` and commit it unchanged as
   `eval/baseline.json`.
3. Write the files that follow from it, and commit them too:

    ```bash
    fastapi-assistant gate eval/baseline.json --markdown eval/baseline.md
    rm eval/best.json     # scores on other questions do not compare
    fastapi-assistant gate eval/baseline.json --best eval/best.json --update-best
    python scripts/sync_scores.py
    ```

## Changing the training data

The rows in `data/fastapi_qa_train.jsonl` are written by an open model from the FastAPI
documentation and chosen by programs
([how](docs/architecture/MODEL_PIPELINE.md#training-rows)). To change what the rows look
like, change `scripts/rows/` and run the workflow "Write training rows". A wrong row is
removed in a pull request. If a rule could have found it, add the rule to
`scripts/rows/rules.py` and an example to `tests/test_rows_rules.py`.

You can also add rows of your own:

1. Write them by hand. A row has `instruction`, `input` (code that the question is about, or
   empty) and `output`.
2. Follow the style of the answers: one or two sentences, one small example that runs, at
   most two more sentences, and no more than 1,400 characters. Use current FastAPI: Pydantic
   v2, `Annotated` parameters, `lifespan`.
3. Merge them: `fastapi-assistant data merge rows.jsonl --split train`.
4. Run `fastapi-assistant data validate` and `fastapi-assistant data stats`.
5. Say in the pull request that you wrote them and what you checked.

Add only content that you have the right to contribute. Text that an AI service wrote is
welcome only if the terms of that service allow training a model with it.

## Dependencies

- **Python:** the ranges are in `pyproject.toml`. The image installs from
  `requirements/serve.txt`, a lock with hashes. If you change what the `serve` extra
  installs, run `make lock` (needs [uv](https://docs.astral.sh/uv/)) and commit both locks
  that it writes.
- **npm:** `web/` and `deploy/cloudflare-worker/` have their own `package-lock.json`.
  Install with `npm ci`.
- **Updates:** Dependabot opens pull requests every week. Prefer them to updates by hand.
- **New dependencies** need a reason in the pull request, a license that fits MIT
  distribution, and an entry in the [license audit](docs/legal/LICENSE_AUDIT.md).

## Proposing a model

[`model-release.json`](model-release.json) names the deployed model. A release changes this
file, and merging it deploys the model. Every model has to pass both [release
gates](docs/architecture/MODEL_PIPELINE.md), use the prompt format of `prompts.py` and come
with an updated [model card](MODEL_CARD.md).

Maintainers start the workflow "Train on Kaggle". It trains, scores, publishes and opens the
pull request ([steps](docs/operations/RUNBOOK.md#deploy-a-new-model-release)).

Without access to the secrets of this repository:

1. Open an issue that describes the change (data, settings or base model) and what you
   expect from it.
2. Run `kaggle/pipeline.py` in your own Kaggle account. In its `CONFIG`, set `repo` and
   `ref` to your fork and branch and `hf_namespace` to your Hugging Face account, and attach
   your `HF_TOKEN` as a Kaggle secret.
3. Check that the published weights are public, carry the license and the attribution of the
   base model, and are pinned in `model-release.json` by tag and SHA-256.
4. Open a pull request that changes only `model-release.json`, with both reports of the run
   in its description. The evaluation gate then scores your model and the deployed one on
   the same questions.
5. Leave `eval/baseline.json` alone. The maintainer replaces it with the report of the gate
   when the model is accepted.

## Commits and pull requests

- Branch from `main`, with a name such as `feat/...`, `fix/...` or `docs/...`.
- Start the subject of a commit and the title of a pull request with a type: `feat:`,
  `fix:`, `docs:`, `refactor:`, `test:`, `ci:` or `chore:`. Use the imperative, about 72
  characters and no final period:
  `fix: count user requests, not startup probes, in the error rate`. Explain what and why in
  the body.
- Fill in the pull request template and link the issue (`Fixes #123`).
- Update the documentation that the change affects, and add a line under `Unreleased` in the
  [changelog](CHANGELOG.md).
- Never commit secrets, `.env` files, model weights or `outputs/`. A secret that was pushed
  has to be replaced, even if the commit is removed.
- All checks have to pass before the review. Pull requests are merged as one commit.

## License

By contributing, you agree that your contribution is licensed under the [MIT
License](LICENSE) of this project.
