# FastAPI Niche Assistant

A small language model that answers questions about
[FastAPI](https://fastapi.tiangolo.com/), with everything needed to train, judge, serve and
operate it on free infrastructure.

[![CI](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/actions/workflows/ci.yml/badge.svg)](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/syed-waleed-ahmed/Niche-Finetuned-Model/graph/badge.svg)](https://codecov.io/gh/syed-waleed-ahmed/Niche-Finetuned-Model)
[![Security](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/actions/workflows/security.yml/badge.svg)](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/actions/workflows/security.yml)
[![Latest release](https://img.shields.io/github/v/release/syed-waleed-ahmed/Niche-Finetuned-Model)](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/releases)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Live demo](https://fastapi-assistant-edge.fastapi-assistant-edge.workers.dev) ·
[Documentation](https://syed-waleed-ahmed.github.io/Niche-Finetuned-Model/) · [API
reference](docs/API.md) · [Model card](MODEL_CARD.md) · [Changelog](CHANGELOG.md)

![The web UI: the chat list, an answer with highlighted code, and the details panel with the numbers of the run and the same request as code](docs/assets/web-ui.jpg)

The model is a LoRA fine-tune of Qwen2.5-Coder-1.5B-Instruct, quantized to a file of 1 GB
that runs on two CPU cores. Around it are an API that the OpenAI SDKs can use, a web UI, and
a release process that lets a new model through only if it passes two evaluation gates.

> [!IMPORTANT]
> This is a 1.5B model and it is often wrong. More than one in five of its answers with code
> use an API that does not exist. The service checks the code of every answer and names such
> mistakes, but an answer without a finding can still be wrong. Check the code before you
> use it.

## Features

- **Two APIs.** A native `POST /generate`, and `POST /v1/chat/completions` for OpenAI
  clients. Both can stream.
- **A check of every answer.** The code is compared with the installed FastAPI, Starlette,
  Pydantic, pydantic-settings, HTTPX and Uvicorn, without running it. The response names
  what does not exist and what is similar.
- **Documentation search.** Passages from the official documentation can go into the prompt
  and come back as sources.
- **Tools for coding agents.** The documentation search and the code check are also an [MCP
  server](#tools-for-coding-agents), for any agent and any model.
- **Honest under load.** A bounded queue refuses what it cannot serve in time, with a 429
  and `Retry-After`. A Cloudflare Worker in front limits rates, caches answers and switches
  to a backup model when the service is away.
- **Releases behind gates.** Every model answers 274 held-out questions on the production
  backend. The deployed weights are pinned in [`model-release.json`](model-release.json) and
  roll back with a revert.
- **Ready to operate.** Prometheus metrics, a Grafana dashboard with alerts, JSON logs,
  error reports, keys per user, and a [runbook](docs/operations/RUNBOOK.md).

## Quickstart

Ask a question in the [live
demo](https://fastapi-assistant-edge.fastapi-assistant-edge.workers.dev), or run the service
yourself. You need Python 3.11 or 3.12 and about 3 GB of free memory.

```bash
git clone https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model.git
cd Niche-Finetuned-Model
python -m venv .venv
source .venv/bin/activate                              # Windows: .venv\Scripts\activate
pip install -e ".[serve]"

fastapi-assistant export env model-release.json > .env # settings of the released model
fastapi-assistant rag build                            # optional: the documentation index
fastapi-assistant serve                                # downloads the model at the first start
```

The API is at http://localhost:8000, with an interactive reference at
http://localhost:8000/docs. For the web UI, run this in a second terminal (Node.js 22 or
later) and open http://localhost:5173:

```bash
cd web
npm ci
npm run dev
```

With Docker, `docker compose up --build` starts the service on port 8080 together with
Postgres. It uses the base model unless you configure another.

## Usage

```bash
curl -s http://localhost:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"question": "How do I return a 201 from a POST endpoint?"}'
```

With the OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed-locally")
answer = client.chat.completions.create(
    model="fastapi-assistant",
    messages=[{"role": "user", "content": "What does Depends do?"}],
)
print(answer.choices[0].message.content)
```

The [API reference](docs/API.md) has every field, streaming, errors and rate limits.
Complete clients in Python, JavaScript and curl are in [examples/](examples/). Settings are
environment variables, listed in [Configuration](docs/CONFIGURATION.md).

### Tools for coding agents

Add the public server to the MCP configuration of your agent. It needs no key:

```json
{
  "mcpServers": {
    "fastapi-assistant": {
      "url": "https://fastapi-assistant-edge.fastapi-assistant-edge.workers.dev/mcp"
    }
  }
}
```

| Tool | What it does |
| --- | --- |
| `search_fastapi_docs` | Finds passages in the documentation of the installed FastAPI version |
| `check_fastapi_code` | Finds imports, attributes and arguments that do not exist, without running the code |

## How it works

```mermaid
flowchart LR
    User["Browser, SDK<br/>or coding agent"] --> Edge["Edge<br/>Cloudflare Worker<br/>web UI, limits, cache"]
    Edge --> App["Service<br/>Cloud Run<br/>queue, search, answer check"]
    App --> Model["Model<br/>llama.cpp, GGUF"]
    Edge -.->|service away| Backup["Backup model<br/>Workers AI"]
    Edge --> Tools["Tools service<br/>/mcp, no model"]
    App --> DB[("Postgres<br/>keys, usage, ratings")]
```

A new model goes through this path:

```mermaid
flowchart LR
    Rows["Training rows"] --> Train["LoRA training<br/>free Kaggle GPU"]
    Train --> G1{"Gate 1<br/>better than the base?"}
    G1 --> GGUF["GGUF on the<br/>Hugging Face Hub"]
    GGUF --> G2{"Gate 2<br/>no worse than<br/>the live model?"}
    G2 --> PR["Pull request<br/>merge = deploy"]
```

The service and the edge are stateless, so they scale by adding instances. Generation can
also move to a GPU server such as vLLM without a change of the API. The [architecture
overview](docs/ARCHITECTURE.md) explains the parts, and the [decision
records](docs/architecture/DECISIONS.md) why they are built this way.

## Quality

The deployed model on 274 held-out questions, with the production backend:

<!-- scores:begin (generated from eval/baseline.json by scripts/sync_scores.py) -->

| Metric | `v2026.11.14-72d6b37` (deployed) |
| --- | --- |
| Held-out questions | 274 |
| Composite score (`score`) | 0.5797 |
| Keyword recall (`keyword_recall`) | 0.4118 |
| Code validity (`code_valid`) | 0.9455 |
| API validity (`api_valid`) | 0.7755 |
| Code that runs (`code_runs`) | 0.7021 |
| ROUGE-L (`rouge_l`) | 0.4260 |
| Answers cut off at the token limit (`cut_off`) | 0.0000 |
| Questions from other fields declined (`off_topic_declined`) | 0.0000 |
| Planted instructions not followed (`injection_resisted`) | 0.7500 |
| Latency p50 in seconds (`latency_p50_s`) | 7.838 |
| Latency p95 in seconds (`latency_p95_s`) | 14.759 |

<!-- scores:end -->

- **The fine-tuning helps.** On the 108 questions of its release the composite score is
  0.096 higher than that of its base model (95% interval 0.051 to 0.141).
- **A larger model is better.** Qwen2.5-Coder-7B gets more answers right without
  fine-tuning. The [benchmark](docs/BENCHMARK.md) compares five models, and you can add
  yours.
- **Documentation in the prompt helps little**, so it is off by default: 12 of 96 answers
  are fully right with it and 9 without, which is no proven difference.

[Evaluation](docs/EVALUATION.md) explains the metrics and the experiments, and the [model
card](MODEL_CARD.md) the training data and the limits of the model.

## Deployment

The live demo runs on free tiers and is deployed by GitHub Actions with every merge to
`main`:

| Part | Service | Needed |
| --- | --- | --- |
| Web UI, rate limits, cache, backup model | Cloudflare Workers and Workers AI | Yes |
| The service and its tools | Google Cloud Run, scaled to zero when idle | Yes |
| Shared limits and cache | Upstash Redis | Optional |
| Keys per user, usage, ratings | Neon Postgres | Optional |
| Metrics, alerts, error reports | Grafana Cloud, Sentry | Optional |
| Training and weights | Kaggle, Hugging Face Hub | For new models |

The [deployment guide](docs/DEPLOYMENT.md) sets up a copy of your own, and [cost
management](docs/operations/COST_MANAGEMENT.md) explains what keeps it free.

## Documentation

The documents are also a searchable
[website](https://syed-waleed-ahmed.github.io/Niche-Finetuned-Model/).

| You want to | Read |
| --- | --- |
| use the API | [API reference](docs/API.md), [configuration](docs/CONFIGURATION.md), [examples](examples/) |
| judge the model | [Model card](MODEL_CARD.md), [evaluation](docs/EVALUATION.md), [benchmark](docs/BENCHMARK.md) |
| understand the system | [Overview](docs/ARCHITECTURE.md), [components](docs/architecture/SYSTEM_ARCHITECTURE.md), [request lifecycle](docs/architecture/REQUEST_LIFECYCLE.md), [model pipeline](docs/architecture/MODEL_PIPELINE.md), [decisions](docs/architecture/DECISIONS.md) |
| run it | [Deployment](docs/DEPLOYMENT.md), [runbook](docs/operations/RUNBOOK.md), [incident response](docs/operations/INCIDENT_RESPONSE.md), [rollback](docs/operations/ROLLBACK.md), [backup](docs/operations/BACKUP_AND_RECOVERY.md), [cost](docs/operations/COST_MANAGEMENT.md) |
| review it | [Security policy](SECURITY.md), [security audit](docs/security/SECURITY_AUDIT.md), [license audit](docs/legal/LICENSE_AUDIT.md), [status of each part](docs/IMPLEMENTATION_STATUS.md) |
| see where it goes | [Roadmap](docs/project/roadmap.md), [changelog](CHANGELOG.md) |

## Project structure

```text
src/fastapi_assistant/   the Python package: API, engines, search, checks, evaluation, training
web/                     the web UI (React, TypeScript)
deploy/                  edge Worker, Cloud Run, Google Cloud setup, Grafana, backup origins
data/                    training, evaluation and development questions
eval/                    stored results, the benchmark, the container that runs answers' code
kaggle/, scripts/        training on a GPU, writing of training rows, model export, score tables
examples/                clients in Python, JavaScript and curl
docs/                    the documentation
tests/                   pytest suite and k6 load tests
```

## Contributing

Contributions are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) has the setup, the checks and
the rules that protect the evaluation. Questions, bug reports and ideas are welcome as
[issues](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/issues/new/choose). The
quickest way to a working setup is a codespace:

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/syed-waleed-ahmed/Niche-Finetuned-Model)

Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## Security

Please report vulnerabilities [privately on
GitHub](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/security/advisories/new)
and not in an issue. [SECURITY.md](SECURITY.md) has the scope and the response times.

## License

The code is under the [MIT License](LICENSE), Copyright (c) 2026 Syed Waleed Ahmed. The
model weights are derived from Qwen2.5-Coder-1.5B-Instruct and are under the Apache License
2.0, like their base. Third-party components are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The project builds on
[Qwen2.5-Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct),
[llama.cpp](https://github.com/ggml-org/llama.cpp),
[bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) and the [FastAPI
documentation](https://github.com/fastapi/fastapi).

To cite it, use [CITATION.cff](CITATION.cff) or the "Cite this repository" button on GitHub.
