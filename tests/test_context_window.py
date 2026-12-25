"""The prompt budget: what does not fit is refused before it reaches the model."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from fastapi.testclient import TestClient

from fastapi_assistant.api import create_app
from fastapi_assistant.engines.base import (
    MIN_COMPLETION_TOKENS,
    GenerationParams,
    Message,
    PromptTooLongError,
)
from tests.conftest import FakeEngine


class WindowedEngine(FakeEngine):
    """FakeEngine with a context window; one token per whitespace-separated word."""

    def __init__(self, window: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.window = window

    def context_window(self) -> int:
        return self.window

    def count_prompt_tokens(self, messages: Sequence[Message]) -> int:
        return sum(len(m["content"].split()) for m in messages)


def _client(make_settings, engine, **overrides) -> TestClient:
    return TestClient(create_app(settings=make_settings(**overrides), engine=engine))


def test_fit_clamps_answer_budget_to_remaining_context():
    engine = WindowedEngine(window=100)
    params = engine.fit([{"role": "user", "content": "word " * 60}], GenerationParams(256))
    assert params.max_new_tokens == 40


def test_fit_rejects_prompt_without_room_for_an_answer():
    engine = WindowedEngine(window=100)
    words = 100 - MIN_COMPLETION_TOKENS + 1
    with pytest.raises(PromptTooLongError) as info:
        engine.fit([{"role": "user", "content": "w " * words}], GenerationParams(16))
    assert info.value.prompt_tokens == words
    assert info.value.context_window == 100


def test_fit_is_a_no_op_when_the_window_is_unknown():
    params = GenerationParams(256)
    assert FakeEngine().fit([{"role": "user", "content": "x " * 10_000}], params) is params


def test_generate_prompt_too_long_is_400_not_500(make_settings):
    engine = WindowedEngine(window=64)
    with _client(make_settings, engine) as c:
        r = c.post("/generate", json={"question": "tok " * 200})
    assert r.status_code == 400
    assert "context window" in r.json()["detail"]
    assert engine.calls == []  # never reached the model


def test_chat_prompt_too_long_uses_openai_error_shape(make_settings):
    with _client(make_settings, WindowedEngine(window=64)) as c:
        r = c.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "tok " * 200}]},
        )
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert err["code"] == "context_length_exceeded"


def test_streaming_prompt_too_long_fails_before_the_stream_starts(make_settings):
    with _client(make_settings, WindowedEngine(window=64)) as c:
        r = c.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "tok " * 200}], "stream": True},
        )
        native = c.post("/generate", json={"question": "tok " * 200, "stream": True})
    assert r.status_code == 400
    assert r.headers["content-type"].startswith("application/json")
    assert native.status_code == 400


def test_clamped_budget_reaches_the_engine(make_settings):
    engine = WindowedEngine(window=120)
    with _client(make_settings, engine) as c:
        r = c.post("/generate", json={"question": "tok " * 50, "max_new_tokens": 500})
    assert r.status_code == 200
    # build_messages adds a system prompt; whatever remains is the budget.
    assert engine.calls[0]["params"].max_new_tokens < 120 - 50


def test_prompt_rejections_are_counted(make_settings):
    with _client(make_settings, WindowedEngine(window=64)) as c:
        c.post("/generate", json={"question": "tok " * 200})
        body = c.get("/metrics").text
    assert "assistant_prompt_too_long_total 1.0" in body
