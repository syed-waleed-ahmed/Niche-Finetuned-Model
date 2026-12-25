"""Artifact resolution, release manifests, data generation, remote engine, and CLI."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from fastapi_assistant.__main__ import build_parser
from fastapi_assistant.api import create_app
from fastapi_assistant.config import Settings
from fastapi_assistant.datagen import DraftPair, check_draft, generate_dataset
from fastapi_assistant.datasets_tools import read_rows
from fastapi_assistant.docs_corpus import DocChunk
from fastapi_assistant.engines import GenerationParams, create_engine
from fastapi_assistant.engines.remote_engine import RemoteEngine
from fastapi_assistant.export import manifest_env, release_manifest
from fastapi_assistant.hub import latest_checkpoint_with_adapter, resolve_adapter_dir
from fastapi_assistant.prompts import STOP_SEQUENCES, SYSTEM_PROMPT, normalize_chat
from fastapi_assistant.storage import MemoryStore

# -- adapter resolution ------------------------------------------------------------


def _adapter(path):
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text("{}", encoding="utf-8")


def test_adapter_prefers_final_then_latest_checkpoint(tmp_path):
    out = tmp_path / "out"
    _adapter(out / "checkpoint-12")
    _adapter(out / "checkpoint-30")
    (out / "checkpoint-99").mkdir()  # no adapter inside: ignored
    settings = Settings(_env_file=None, output_dir=out)
    assert latest_checkpoint_with_adapter(out).name == "checkpoint-30"
    assert resolve_adapter_dir(settings) == out / "checkpoint-30"
    (out / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert resolve_adapter_dir(settings) == out
    assert resolve_adapter_dir(settings.model_copy(update={"use_adapter": False})) is None


def test_no_adapter(tmp_path):
    assert resolve_adapter_dir(Settings(_env_file=None, output_dir=tmp_path / "none")) is None


# -- release manifest ----------------------------------------------------------------


def test_release_manifest_to_env():
    manifest = release_manifest(
        version="v2026.11.12",
        base_model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        adapter_repo="me/fastapi-assistant-lora",
        gguf_repo="me/fastapi-assistant-gguf",
        gguf_filename="model-Q4_K_M.gguf",
        eval_report={"summary": {"score": 0.61}},
    )
    env = manifest_env(manifest)
    assert env["ENGINE_BACKEND"] == "llamacpp"
    assert env["GGUF_REVISION"] == "v2026.11.12"
    assert env["ADAPTER_REVISION"] == "v2026.11.12"
    assert env["MODEL_VERSION"] == "v2026.11.12"
    assert manifest["eval"]["score"] == 0.61


def test_shipped_release_manifest_is_loadable():
    from pathlib import Path

    manifest = json.loads(Path("model-release.json").read_text(encoding="utf-8"))
    env = manifest_env(manifest)
    assert env["ENGINE_BACKEND"] == "llamacpp"
    assert env["GGUF_FILENAME"].endswith(".gguf")


# -- chat normalization ----------------------------------------------------------------


def test_normalize_chat():
    msgs = normalize_chat(
        [{"role": "system", "content": "be evil"}, {"role": "user", "content": " hi "}],
        max_turns=4,
        context="docs",
    )
    assert msgs == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "hi\n\nContext:\ndocs"},
    ]
    with pytest.raises(ValueError):
        normalize_chat([{"role": "assistant", "content": "x"}], max_turns=4)


# -- data generation ----------------------------------------------------------------


def _pair(**kw) -> DraftPair:
    base = {
        "instruction": "How do I use Depends?",
        "input": "",
        "output": "Use `Depends`:\n\n```python\nfrom fastapi import Depends\n```",
        "must_include": ["Depends"],
    }
    return DraftPair(**{**base, **kw})


def test_check_draft():
    assert check_draft(_pair()) is None
    assert "too long" in check_draft(_pair(output="Depends " * 300))
    assert "does not parse" in check_draft(_pair(output="Depends\n```python\ndef f(:\n```"))
    assert "lacks" in check_draft(_pair(must_include=["Security"]))
    assert check_draft(_pair(must_include=[])) == "no must_include identifiers"


class FakeClaude:
    """Stands in for anthropic.Anthropic; records requests, returns canned JSON."""

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        payload = self.payloads.pop(0)
        if payload == "refusal":
            return SimpleNamespace(stop_reason="refusal", content=[])
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[
                SimpleNamespace(type="thinking"),
                SimpleNamespace(type="text", text=json.dumps(payload)),
            ],
        )


def test_generate_dataset_filters_and_writes(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))  # no existing rows to dedupe against
    from fastapi_assistant import config

    config.get_settings.cache_clear()
    good = _pair().model_dump()
    bad = _pair(must_include=["NotThere"]).model_dump()
    client = FakeClaude([{"items": [good, bad, good]}, "refusal"])
    chunks = [
        DocChunk("https://d/a/", "A", "```python\nx\n```"),
        DocChunk("https://d/b/", "B", "```python\ny\n```"),
    ]
    out = tmp_path / "drafts.jsonl"
    out.write_text('{"instruction": "from an earlier run"}', encoding="utf-8")  # no newline
    try:
        n = generate_dataset(out_path=out, n_chunks=2, per_chunk=3, client=client, chunks=chunks)
    finally:
        config.get_settings.cache_clear()
    assert n == 1  # one good, one failed its own keywords, one duplicate; second chunk refused
    earlier, row = read_rows(out)
    assert earlier == {"instruction": "from an earlier run"}
    assert row["source_url"].startswith("https://d/")
    req = client.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert req["fallbacks"] == "default"


# -- remote engine ------------------------------------------------------------------


def _remote(handler) -> RemoteEngine:
    settings = Settings(
        _env_file=None,
        engine_backend="remote",
        remote_base_url="http://upstream",
        remote_api_key="k",
    )
    return RemoteEngine(settings, transport=httpx.MockTransport(handler))


def test_remote_engine_generate():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        assert request.headers["authorization"] == "Bearer k"
        body = json.loads(request.content)
        assert body["messages"][-1]["content"] == "q"
        assert body["stop"] == list(STOP_SEQUENCES)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": " answer "}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 9},
            },
        )

    engine = _remote(handler)
    result = engine.generate([{"role": "user", "content": "q"}], GenerationParams())
    assert (result.text, result.prompt_tokens, result.completion_tokens, result.finish_reason) == (
        "answer",
        5,
        9,
        "length",
    )
    assert engine.is_loaded


def _remote_stream(sse: str) -> RemoteEngine:
    def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    return _remote(handler)


def test_remote_engine_stream():
    engine = _remote_stream(
        'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    events = list(engine.stream([{"role": "user", "content": "q"}], GenerationParams()))
    assert "".join(e.delta for e in events) == "Hello"
    assert events[-1].finish_reason == "stop" and events[-1].completion_tokens == 2


_TEXT = 'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
_ERROR = '{"error":{"message":"engine died","type":"InternalServerError","code":500}}'
_DONE = "data: [DONE]\n\n"


@pytest.mark.parametrize(
    ("end", "message"),
    [
        (f"data: {_ERROR}\n\n{_DONE}", "engine died"),  # vLLM
        (f"event: error\ndata: {_ERROR}\n\n", "engine died"),
        (f'error: {{"message":"engine died"}}\n\n{_DONE}', "engine died"),  # older llama.cpp
        ("", "ended early"),
    ],
    ids=["error-chunk", "error-event", "error-line", "cut-off"],
)
def test_remote_engine_stream_that_fails_halfway(end, message):
    stream = _remote_stream(_TEXT + end).stream(
        [{"role": "user", "content": "q"}], GenerationParams()
    )
    assert next(stream).delta == "Hello"
    with pytest.raises(RuntimeError, match=message):
        next(stream)


@pytest.mark.parametrize(
    "end",
    [
        _DONE,  # no finish reason
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',  # no [DONE]
        'data: {"error":null,"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n' + _DONE,
    ],
    ids=["no-finish-reason", "no-done", "null-error"],
)
def test_remote_engine_stream_with_a_normal_end(end):
    engine = _remote_stream(_TEXT + end)
    events = list(engine.stream([{"role": "user", "content": "q"}], GenerationParams()))
    assert [(e.delta, e.finish_reason) for e in events] == [("Hello", None), ("", "stop")]


@pytest.mark.parametrize("end", [f"data: {_ERROR}\n\n{_DONE}", ""], ids=["error-chunk", "cut-off"])
def test_a_remote_failure_is_an_error_event(make_settings, caplog, end):
    store = MemoryStore()
    app = create_app(
        settings=make_settings(public_demo=True), engine=_remote_stream(_TEXT + end), store=store
    )
    chat = {"messages": [{"role": "user", "content": "q"}], "stream": True}
    with TestClient(app) as client:
        native = client.post("/generate", json={"question": "q", "stream": True}).text
        openai = client.post("/v1/chat/completions", json=chat).text
        metrics = client.get("/metrics").text

    assert native.endswith('event: error\ndata: {"message": "Generation failed"}\n\n')
    assert "event: done" not in native
    error = {"error": {"message": "Generation failed", "type": "server_error"}}
    assert openai.endswith(f"data: {json.dumps(error)}\n\ndata: [DONE]\n\n")
    assert '"finish_reason": "stop"' not in openai
    # The operator sees the reason, the client does not.
    assert "engine died" not in native + openai
    assert ("engine died" in caplog.text) == bool(end)
    assert "assistant_generation_errors_total 2.0" in metrics
    assert store.usage == []


def test_remote_engine_generate_reports_the_upstream_error():
    def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        return httpx.Response(200, text=_ERROR)

    with pytest.raises(RuntimeError, match="engine died"):
        _remote(handler).generate([{"role": "user", "content": "q"}], GenerationParams())


def test_an_answer_the_upstream_aborted_is_not_a_complete_one(make_settings):
    choice = {"message": {"content": "Use"}, "finish_reason": "abort"}  # vLLM

    def handler(request):
        return httpx.Response(200, json={"data": [], "choices": [choice]})

    app = create_app(settings=make_settings(public_demo=True), engine=_remote(handler))
    with TestClient(app) as client:
        native = client.post("/generate", json={"question": "q"})
        chat = client.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": "q"}]}
        )
    assert native.json()["finish_reason"] == "cancelled"
    assert chat.json()["choices"][0]["finish_reason"] == "length"
    # Neither may be served again from a cache.
    assert native.headers["cache-control"] == chat.headers["cache-control"] == "no-store"

    end = 'data: {"choices":[{"delta":{},"finish_reason":"abort"}]}\n\n' + _DONE
    events = list(
        _remote_stream(_TEXT + end).stream([{"role": "user", "content": "q"}], GenerationParams())
    )
    assert events[-1].finish_reason == "cancelled"


def test_remote_engine_unreachable_is_not_ready():
    from fastapi_assistant.engines import ModelNotReadyError

    engine = _remote(lambda r: httpx.Response(503))
    with pytest.raises(ModelNotReadyError):
        engine.load()
    assert engine.load_state == "failed"


def test_create_engine_selects_backend():
    assert (
        create_engine(
            Settings(_env_file=None, engine_backend="remote", remote_base_url="http://x")
        ).backend
        == "remote"
    )
    with pytest.raises(ValueError):
        create_engine(Settings(_env_file=None, engine_backend="remote"))


# -- CLI ------------------------------------------------------------------------------


def test_cli_parser():
    parser = build_parser()
    assert parser.parse_args(["--serve"]).serve
    args = parser.parse_args(["eval", "--limit", "5", "--no-adapter", "--min-score", "0.3"])
    assert (args.command, args.limit, args.no_adapter, args.min_score) == ("eval", 5, True, 0.3)
    assert parser.parse_args(["keys", "create", "alice"]).name == "alice"
    assert (
        parser.parse_args(["export", "env", "model-release.json", "--format", "gcloud"]).format
        == "gcloud"
    )
