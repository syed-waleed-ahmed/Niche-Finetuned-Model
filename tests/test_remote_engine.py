"""The remote engine, against a mocked OpenAI-compatible server."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from fastapi_assistant.api import create_app
from fastapi_assistant.config import Settings
from fastapi_assistant.engines import GenerationParams, ModelNotReadyError, create_engine
from fastapi_assistant.engines.remote_engine import RemoteEngine
from fastapi_assistant.prompts import STOP_SEQUENCES
from fastapi_assistant.storage import MemoryStore

_TEXT = 'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
_ERROR = '{"error":{"message":"engine died","type":"InternalServerError","code":500}}'
_DONE = "data: [DONE]\n\n"


def _remote(handler) -> RemoteEngine:
    settings = Settings(
        _env_file=None,
        engine_backend="remote",
        remote_base_url="http://upstream",
        remote_api_key="k",
    )
    return RemoteEngine(settings, transport=httpx.MockTransport(handler))


def _remote_stream(sse: str) -> RemoteEngine:
    def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    return _remote(handler)


def test_the_callers_stop_sequences_and_seed_are_forwarded():
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "a"}, "finish_reason": "stop"}]}
        )

    engine = _remote(handler)
    question = [{"role": "user", "content": "q"}]
    engine.generate(question, GenerationParams(stop=("END",), seed=0))
    engine.generate(question, GenerationParams())
    assert bodies[0]["stop"] == [*STOP_SEQUENCES, "END"]
    assert bodies[0]["seed"] == 0
    assert "seed" not in bodies[1]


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
