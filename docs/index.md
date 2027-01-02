---
description: "A small language model that answers questions about FastAPI, with an API, a web UI, tools for coding agents and releases behind evaluation gates."
hide:
  - navigation
  - toc
---

# FastAPI Niche Assistant

A small language model that answers questions about the FastAPI web framework. It is a
fine-tune of Qwen2.5-Coder-1.5B that runs on two CPU cores, behind an API that the OpenAI
SDKs can use. The service compares the code of every answer with the installed libraries and
says which APIs do not exist. A new model is released only if it passes two evaluation
gates.

[Try the live demo](https://fastapi-assistant-edge.fastapi-assistant-edge.workers.dev){ .md-button .md-button--primary }
[Source on GitHub](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model){ .md-button }

!!! warning "Check the answers"

    This is a 1.5B model and it is often wrong. The [model
    card](project/model-card.md#evaluation) has its scores and
    [limits](project/model-card.md#limitations-and-risks).

<figure class="screenshot" markdown="span">
  ![The web UI: the chat list, an answer with highlighted code, and the details panel with the numbers of the run and the same request as code](assets/web-ui.jpg){ loading=lazy }
  <figcaption>The web UI streams the answer and names APIs that do not exist. The details beside
  the chat show how the answer was made and the same request as code.</figcaption>
</figure>

## Where to start

<div class="grid cards" markdown>

-   __Run it__

    ---

    Install the package, fetch the released model and serve the API on your own machine.

    [Quickstart on
    GitHub](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model#quickstart)

-   __Use the API__

    ---

    Endpoints, streaming, the OpenAI SDKs, tools for coding agents, errors and limits.

    [API reference](API.md)

-   __Judge the model__

    ---

    How answers are scored, what the model reaches, and how other open models do.

    [Evaluation](EVALUATION.md)

-   __Understand the design__

    ---

    The parts of the system, the way of a request, and the decisions behind them.

    [Architecture overview](ARCHITECTURE.md)

-   __Deploy and operate it__

    ---

    A copy of your own on free tiers, and the routine tasks of running it.

    [Deployment guide](DEPLOYMENT.md)

-   __Contribute__

    ---

    The development setup, the checks, and the rules that protect the evaluation.

    [Contributing guide](project/contributing.md)

</div>
