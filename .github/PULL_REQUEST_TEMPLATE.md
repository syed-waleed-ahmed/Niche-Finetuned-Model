## What and why

<!-- What does this change, and which problem does it solve? Link the issue: "Fixes #123". -->

## How it was tested

<!-- The commands you ran and what you checked by hand. For a change of the model or the
prompts, paste the report of `fastapi-assistant eval` unedited. -->

## Checklist

CONTRIBUTING.md has the commands for each check.

- [ ] The checks for the parts that changed pass: Python, edge Worker, web UI.
- [ ] `fastapi-assistant data validate` passes, if a file in `data/` changed.
- [ ] The documentation describes the new behaviour: README, `docs/`, `.env.example`, MODEL_CARD.md.
- [ ] CHANGELOG.md has a line under `Unreleased`.
- [ ] No held-out question and no file `eval/baseline*` or `eval/best.json` was edited by hand or to improve a score, and none was used for training or tuning ("Evaluation integrity" in CONTRIBUTING.md).
- [ ] New dependencies are recorded in `docs/legal/LICENSE_AUDIT.md`.
- [ ] No secrets, `.env` files, model weights or `outputs/` are committed.
