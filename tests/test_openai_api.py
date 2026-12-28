"""Tests for the OpenAI-compatible /v1 API."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from fastapi_assistant.api import create_app
from fastapi_assistant.engines.base import StreamEvent
from fastapi_assistant.prompts import SYSTEM_PROMPT
from fastapi_assistant.storage import MemoryStore, UsageEvent
from tests.conftest import FakeEngine


def test_list_models(client):
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    assert resp.json()["data"][0]["id"] == "fastapi-assistant"


def test_chat_completion(client, fake_engine):
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "anything",
            "messages": [
                {"role": "system", "content": "You are a pirate."},
                {"role": "user", "content": "What is Depends?"},
            ],
            "max_tokens": 20,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {
        "role": "assistant",
        "content": "echo: What is Depends?",
    }
    assert body["choices"][0]["finish_reason"] == "stop"
    assert (
        body["usage"]["total_tokens"]
        == body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
    )
    # The client system prompt is replaced by the trained one.
    messages = fake_engine.calls[0]["messages"]
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert len([m for m in messages if m["role"] == "system"]) == 1
    assert fake_engine.calls[0]["params"].max_new_tokens == 20


def test_chat_completion_stream(client):
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello there"}], "stream": True},
    ) as resp:
        assert resp.status_code == 200
        lines = [line for line in resp.iter_lines() if line.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(line[6:]) for line in lines[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert content == "echo: hello there"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)


def test_chat_must_end_with_user(client):
    resp = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
        },
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "invalid_request_error"


def test_chat_validation_errors_use_openai_shape(client):
    resp = client.post("/v1/chat/completions", json={"messages": []})
    assert resp.status_code == 400
    assert "error" in resp.json()


def test_chat_trims_history(make_settings):
    engine = FakeEngine()
    app = create_app(settings=make_settings(max_chat_turns=3), engine=engine)
    history = []
    for i in range(5):
        history += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    history.append({"role": "user", "content": "final"})
    with TestClient(app) as client:
        assert client.post("/v1/chat/completions", json={"messages": history}).status_code == 200
    sent = engine.calls[0]["messages"]
    assert sent[1]["role"] == "user"  # never starts with an assistant turn
    assert sent[-1]["content"] == "final"
    assert len(sent) <= 4


def test_openai_auth_error_shape(make_settings, fake_engine):
    app = create_app(settings=make_settings(api_key="k"), engine=fake_engine)
    with TestClient(app) as client:
        resp = client.get("/v1/models")
    assert resp.status_code == 401
    assert resp.json()["error"]["type"] == "authentication_error"
    assert resp.headers["www-authenticate"] == "Bearer"


def test_feedback_recorded(make_settings, fake_engine):
    store = MemoryStore()
    key, _ = store.create_key("alice")
    app = create_app(settings=make_settings(), engine=fake_engine, store=store)
    with TestClient(app, headers={"Authorization": f"Bearer {key}"}) as client:
        native = client.post("/generate", json={"question": "hi"}).json()["request_id"]
        chat = client.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}
        ).json()["id"]
        for request_id in (native, chat):
            resp = client.post(
                "/v1/feedback",
                json={"request_id": request_id, "rating": -1, "comment": "wrong import"},
            )
            assert resp.status_code == 200
    # A completion id is stored as the request id that the usage record has.
    assert [f.request_id for f in store.feedback] == [e.request_id for e in store.usage]
    assert {(f.rating, f.key_id) for f in store.feedback} == {(-1, 1)}


def test_feedback_for_an_answer_that_does_not_exist_is_refused(make_settings, fake_engine):
    store = MemoryStore()
    app = create_app(settings=make_settings(public_demo=True), engine=fake_engine, store=store)
    with TestClient(app) as client:
        resp = client.post("/v1/feedback", json={"request_id": "made-up", "rating": -1})
    assert resp.status_code == 404
    assert resp.json()["error"]["type"] == "not_found"
    assert store.feedback == []


def test_feedback_for_an_answer_of_another_instance(make_settings, fake_engine):
    """Only the database knows it."""
    store = MemoryStore()
    answer = {"endpoint": "/generate", "status_code": 200, "latency_ms": 1.0, "model_version": "v"}
    store.record_usage(UsageEvent(request_id="elsewhere", **answer))
    app = create_app(settings=make_settings(public_demo=True), engine=fake_engine, store=store)
    with TestClient(app) as client:
        resp = client.post("/v1/feedback", json={"request_id": "elsewhere", "rating": 1})
    assert resp.status_code == 200 and len(store.feedback) == 1


def test_a_rating_can_arrive_before_the_usage_record(make_settings, fake_engine):
    class LosesUsage(MemoryStore):
        def record_usage(self, event):
            raise ConnectionError("the write failed")

    store = LosesUsage()
    app = create_app(settings=make_settings(public_demo=True), engine=fake_engine, store=store)
    with TestClient(app) as client:
        request_id = client.post("/generate", json={"question": "hi"}).json()["request_id"]
        resp = client.post("/v1/feedback", json={"request_id": request_id, "rating": 1})
    assert resp.status_code == 200 and len(store.feedback) == 1


def test_feedback_refuses_what_postgres_cannot_store(client):
    for field in ({"comment": "a\x00b"}, {"request_id": "a\x00b"}):
        payload = {"request_id": "r", "rating": 1, **field}
        assert client.post("/v1/feedback", json=payload).status_code == 400


def test_feedback_rejects_bad_rating(client):
    assert client.post("/v1/feedback", json={"request_id": "r", "rating": 5}).status_code == 400


def _history(answer: str, pairs: int) -> list[dict]:
    turns: list[dict] = []
    for i in range(pairs):
        turns += [
            {"role": "user", "content": f"q{i}"},
            {"role": "assistant", "content": f"a{i} {answer}"},
        ]
    return [*turns, {"role": "user", "content": "final"}]


def _ask(settings, engine: FakeEngine, messages: list[dict]):
    with TestClient(create_app(settings=settings, engine=engine)) as client:
        return client.post("/v1/chat/completions", json={"messages": messages})


def test_a_long_chat_goes_on_without_its_oldest_turns(make_settings):
    engine = FakeEngine()
    # What is left out does not count: only the last 6 messages reach the model.
    resp = _ask(make_settings(), engine, _history("x" * 1000, 12))
    assert resp.status_code == 200
    assert [m["content"][:5] for m in engine.calls[0]["messages"][1:]] == [
        "q10",
        "a10 x",
        "q11",
        "a11 x",
        "final",
    ]


def test_oldest_turns_are_dropped_until_the_chat_fits(make_settings):
    engine = FakeEngine()
    resp = _ask(make_settings(), engine, _history("x" * 4000, 3))
    assert resp.status_code == 200
    assert [m["content"][:5] for m in engine.calls[0]["messages"][1:]] == ["q2", "a2 xx", "final"]


def test_a_message_that_is_too_long_alone_is_refused(make_settings):
    messages = [{"role": "user", "content": "x" * 6001}]
    resp = _ask(make_settings(), FakeEngine(), messages)
    assert resp.status_code == 400
    assert "too long" in resp.json()["error"]["message"]


def test_oldest_turns_are_dropped_until_the_tokens_fit(make_settings):
    class SmallWindow(FakeEngine):
        def context_window(self) -> int:
            return 100

        def count_prompt_tokens(self, messages) -> int:
            return 40 * (len(messages) - 1)

    engine = SmallWindow()
    resp = _ask(make_settings(), engine, _history("short", 3))
    assert resp.status_code == 200
    assert [m["content"] for m in engine.calls[0]["messages"][1:]] == ["final"]


def test_an_answer_cut_off_by_the_time_limit_is_not_for_caches(make_settings):
    class TimesOut(FakeEngine):
        def stream(self, messages, params, cancel=None):
            yield StreamEvent(delta="Half an")
            yield StreamEvent(finish_reason="timeout", prompt_tokens=7, completion_tokens=2)

    for engine, expected in ((TimesOut(), "no-store"), (FakeEngine(), None)):
        with TestClient(create_app(settings=make_settings(), engine=engine)) as client:
            native = client.post("/generate", json={"question": "hi"})
            chat = client.post(
                "/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}
            )
        assert native.status_code == chat.status_code == 200
        assert native.headers.get("cache-control") == expected
        assert chat.headers.get("cache-control") == expected


def test_server_errors_are_typed_server_error(make_settings):
    app = create_app(settings=make_settings(), engine=FakeEngine(fail_generate=True))
    with TestClient(app) as c:
        r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 500
    assert r.json()["error"]["type"] == "server_error"


# -- what OpenAI clients send --------------------------------------------------------
def _chat(client, **fields):
    payload = {"messages": [{"role": "user", "content": "hello there"}], **fields}
    return client.post("/v1/chat/completions", json=payload)


def _chunks(resp) -> list[dict]:
    lines = [line[6:] for line in resp.text.splitlines() if line.startswith("data: ")]
    assert lines.pop() == "[DONE]"
    return [json.loads(line) for line in lines]


def test_a_stream_reports_its_usage_on_request(client):
    chunks = _chunks(_chat(client, stream=True, stream_options={"include_usage": True}))
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"] == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
    assert all(c["usage"] is None for c in chunks[:-1])
    # Only on request: older clients read choices[0] of every chunk.
    plain = _chunks(_chat(client, stream=True))
    assert all(c["choices"] and "usage" not in c for c in plain)


def test_stop_and_seed_reach_the_engine(client, fake_engine):
    assert _chat(client, stop="\n\n", seed=7).status_code == 200
    assert _chat(client, stop=["a", "b"]).status_code == 200
    assert _chat(client, stop=None, seed=None).status_code == 200
    params = [call["params"] for call in fake_engine.calls]
    assert [(p.stop, p.seed) for p in params] == [(("\n\n",), 7), (("a", "b"), None), ((), None)]


def test_content_can_be_a_list_of_text_parts(client, fake_engine):
    parts = [{"type": "text", "text": "What is"}, {"type": "text", "text": "Depends?"}]
    assert _chat(client, messages=[{"role": "user", "content": parts}]).status_code == 200
    assert fake_engine.calls[0]["messages"][-1]["content"] == "What is\nDepends?"


def test_a_developer_message_is_ignored_like_a_system_message(client, fake_engine):
    messages = [
        {"role": "developer", "content": "You are a pirate."},
        {"role": "user", "content": "hi"},
    ]
    assert _chat(client, messages=messages).status_code == 200
    assert fake_engine.calls[0]["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "hi"},
    ]


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"tools": [{"type": "function"}]}, "tool calling is not supported"),
        ({"functions": [{"name": "f"}]}, "tool calling is not supported"),
        ({"response_format": {"type": "json_object"}}, "only the type 'text' is supported"),
        (
            {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
            "only text parts are supported",
        ),
        ({"stop": ["a", "b", "c", "d", "e"]}, "at most 4"),
        ({"stop": ""}, "at least 1"),
        ({"stop": 5}, "valid list"),
        ({"seed": -1}, "greater than or equal to 0"),
    ],
)
def test_what_cannot_be_honoured_is_refused(client, fake_engine, fields, message):
    resp = _chat(client, **fields)
    assert resp.status_code == 400
    assert message in resp.json()["error"]["message"]
    assert fake_engine.calls == []


def test_empty_tools_and_the_text_format_are_fine(client):
    resp = _chat(client, tools=[], functions=None, response_format={"type": "text"})
    assert resp.status_code == 200


def test_the_schema_offers_the_forms_that_are_accepted(client):
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    content = schemas["ChatMessage"]["properties"]["content"]
    stop = schemas["ChatCompletionRequest"]["properties"]["stop"]
    assert [form["type"] for form in content["anyOf"]] == ["string", "array"]
    assert [form["type"] for form in stop["anyOf"]] == ["string", "array", "null"]


# -- the marker for the edge cache ---------------------------------------------------
STREAMS = [
    ("/generate", {"question": "hello"}, "event: done\ndata: "),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}, "data: [DONE]"),
    (
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "stream_options": {"include_usage": True},
        },
        "data: [DONE]",
    ),
]


@pytest.mark.parametrize(("path", "payload", "last_event"), STREAMS)
@pytest.mark.parametrize(
    ("finish_reason", "marked"),
    [("stop", True), ("length", True), ("timeout", False), ("cancelled", False)],
)
def test_only_a_finished_stream_is_marked_complete(
    client, fake_engine, monkeypatch, path, payload, last_event, finish_reason, marked
):
    def stream(messages, params, cancel=None):
        yield StreamEvent(delta="an answer about : complete")
        yield StreamEvent(finish_reason=finish_reason, prompt_tokens=1, completion_tokens=2)

    monkeypatch.setattr(fake_engine, "stream", stream)
    events = client.post(path, json={**payload, "stream": True}).text.split("\n\n")
    assert events.pop() == ""
    assert events[-1].startswith(last_event)
    assert (events[-2] == ": complete") is marked
    assert events.count(": complete") == int(marked)


@pytest.mark.parametrize(("path", "payload", "_last_event"), STREAMS)
def test_a_failed_stream_is_not_marked_complete(make_settings, path, payload, _last_event):
    app = create_app(make_settings(), engine=FakeEngine(fail_generate=True))
    with TestClient(app) as client:
        resp = client.post(path, json={**payload, "stream": True})
    assert "Generation failed" in resp.text
    assert ": complete" not in resp.text
