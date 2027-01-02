# Examples

Small clients for the two APIs of the service, in Python, JavaScript and curl. Use them to
try a server, or as a start for your own client.

| File | What it shows | Needs |
| --- | --- | --- |
| [openai_sdk.py](openai_sdk.py) | The official OpenAI SDK against `/v1`: the model list, an answer in one piece, and a streamed one | `pip install "openai>=1.40"` |
| [native_stream.py](native_stream.py) | `/generate` with documentation in the prompt: the answer with its sources, then the same question as a stream of `token`, `done` and `error` events | `pip install httpx` |
| [fetch_stream.mjs](fetch_stream.mjs) | A streamed `/v1/chat/completions` answer with the built-in `fetch`, and a plain message for 401, 413, 429 and 503 | Node.js 22, no packages |
| [curl.sh](curl.sh) | Health, both APIs with and without streaming, the model list, and the 401 of a call without a key | bash, curl |

## Settings

Every example reads two environment variables, so that no key is written into code:

| Variable | Default | Meaning |
| --- | --- | --- |
| `ASSISTANT_URL` | `http://localhost:8000` | Address of the server |
| `ASSISTANT_API_KEY` | none | API key. Only `fetch_stream.mjs` runs without it, the others stop with a message |

## Run them

Against a server on your own machine, started with `API_KEY=dev fastapi-assistant serve`:

```bash
export ASSISTANT_API_KEY=dev
python examples/openai_sdk.py "How do I declare a path parameter?"
python examples/native_stream.py "What does Depends() do?"
node examples/fetch_stream.mjs "How do I return a 201 from a POST endpoint?"
bash examples/curl.sh
```

Without a question, the Python and JavaScript examples ask one of their own.
`native_stream.py` prints sources only if the server has a documentation index, which
`fastapi-assistant rag build` creates.

Against the public demo, which needs no key:

```bash
unset ASSISTANT_API_KEY
export ASSISTANT_URL=https://fastapi-assistant-edge.fastapi-assistant-edge.workers.dev
node examples/fetch_stream.mjs
```

A made-up key does not work there either: the demo refuses a wrong key.

Status codes, `Retry-After` and rate limits are in the [API
reference](../docs/API.md#errors). The model is small, so check its answers against the
FastAPI documentation before you use them.

## Tests

`tests/test_examples.py` runs each example in CI against a local server with a stand-in for
the model, so a change of the API that breaks an example fails the build. With the
development setup of [CONTRIBUTING.md](../CONTRIBUTING.md), run it yourself:

```bash
pytest tests/test_examples.py
```

The test of `curl.sh` is skipped on Windows, and those of `fetch_stream.mjs` without Node.js
18 or later.
