---
description: "A small language model specialised in FastAPI, served as an OpenAI-compatible API on free-tier infrastructure, with a model-release pipeline gated on evaluation."
hide:
  - navigation
  - toc
---

# FastAPI Niche Assistant

The FastAPI Niche Assistant is a small language model specialised in the FastAPI web
framework, served as an OpenAI-compatible API with streaming, retrieval over the official
documentation, per-user API keys, and an edge layer for rate limiting, caching and
origin failover. It runs on free-tier infrastructure, and its release pipeline ships a
new model only if the fine-tune beats its own base model and the release scores no more
than 0.02 below the current one on a held-out evaluation.

[Try the live demo](https://fastapi-assistant-edge.fastapi-assistant-edge.workers.dev){ .md-button .md-button--primary }
[Source on GitHub](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model){ .md-button }

!!! note "Status"

    The live service runs `v2026.11.14-72d6b37`, a LoRA fine-tune of
    Qwen2.5-Coder-1.5B-Instruct quantized to GGUF. It scores 0.666 on the held-out set
    against 0.546 for the previous release, a TinyLlama-1.1B fine-tune. It is a small
    model and often wrong, so check its answers.
    The [model card](project/model-card.md) has the evaluation and the
    [implementation status](IMPLEMENTATION_STATUS.md) page has what is live.

## Start here

<div class="grid cards" markdown>

-   __Quickstart__

    ---

    Install the package, fetch the released model and serve the API on your own
    machine in a few commands.

    [Quickstart on GitHub](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model#quickstart)

-   __Architecture__

    ---

    How a request travels from the edge Worker to the model, what runs where, and the
    decisions behind the design.

    [Architecture overview](ARCHITECTURE.md)

-   __Operations runbook__

    ---

    Health checks, logs, metrics and the routine tasks: rotating secrets, deploying
    code and model releases.

    [Runbook](operations/RUNBOOK.md)

-   __Security__

    ---

    How to report a vulnerability privately, which versions receive fixes, and the
    risks that are accepted.

    [Security policy](project/security.md)

-   __Model card__

    ---

    The served model, its training data, evaluation results, intended use and known
    limitations.

    [Model card](project/model-card.md)

-   __Contributing__

    ---

    Development setup, the checks every pull request must pass, and the rules that
    protect the evaluation.

    [Contributing guide](project/contributing.md)

</div>

## The web UI

<figure class="screenshot" markdown="span">
  ![The web UI: the chat list, an answer with highlighted code and its documentation sources, and the details panel with the numbers of the run](assets/web-ui.jpg){ loading=lazy }
  <figcaption>Ask a FastAPI question and get a streamed answer; with documentation
  retrieval on, it lists the passages it was grounded on. The details beside the chat show
  how the answer was made.</figcaption>
</figure>
