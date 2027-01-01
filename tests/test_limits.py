"""The limit on the size of a request body."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from starlette.exceptions import HTTPException
from starlette.responses import PlainTextResponse

from fastapi_assistant import limits
from fastapi_assistant.api import create_app
from fastapi_assistant.limits import BodySizeLimitMiddleware
from tests.conftest import FakeEngine


def _client(make_settings, **overrides) -> TestClient:
    return TestClient(create_app(settings=make_settings(**overrides), engine=FakeEngine()))


def test_declared_oversized_body_is_413(make_settings):
    with _client(make_settings, max_request_bytes=1024) as c:
        r = c.post(
            "/generate",
            content=json.dumps({"question": "hi", "pad": "a" * 5000}),
            headers={"content-type": "application/json"},
        )
    assert r.status_code == 413
    assert "larger than 1024 bytes" in r.json()["detail"]


def test_chunked_oversized_body_is_413(make_settings):
    def body():
        yield b'{"question": "hi", "pad": "'
        for _ in range(10):
            yield b"a" * 512
        yield b'"}'

    with _client(make_settings, max_request_bytes=1024) as c:
        r = c.post(
            "/v1/chat/completions", content=body(), headers={"content-type": "application/json"}
        )
    assert r.status_code == 413
    assert r.json()["error"]["type"] == "invalid_request_error"


def test_body_limit_runs_before_authentication(make_settings):
    with _client(make_settings, max_request_bytes=1024, api_key="secret-key") as c:
        r = c.post(
            "/generate",
            content=json.dumps({"question": "hi", "pad": "a" * 5000}),
            headers={"content-type": "application/json"},
        )
    assert r.status_code == 413


def test_bodies_under_the_limit_are_accepted(make_settings):
    with _client(make_settings, max_request_bytes=1024) as c:
        r = c.post("/generate", json={"question": "hi"})
    assert r.status_code == 200


def test_body_limit_can_be_disabled(make_settings):
    with _client(make_settings, max_request_bytes=0) as c:
        r = c.post("/generate", json={"question": "hi", "pad": "a" * 200_000})
    assert r.status_code == 200


# What happens to the rest of a body after the refusal. tests/test_http2.py sends a large one
# to a real server.

CHUNK = {"type": "http.request", "body": b"a" * 100, "more_body": True}
LAST_CHUNK = {**CHUNK, "more_body": False}


async def _reads_the_body(scope, receive, send) -> None:
    try:
        await receive()
    except HTTPException as exc:
        await PlainTextResponse(exc.detail, exc.status_code)(scope, receive, send)


def _refuse(receive, headers=()) -> list[str]:
    """Let a limit of 50 bytes refuse a body; gives what was read and sent, in order."""
    events: list[str] = []

    async def logged_receive():
        message = await receive()
        events.append("read")
        return message

    async def send(message) -> None:
        if message["type"] == "http.response.start":
            events.append(str(message["status"]))
        elif message.get("body"):
            events.append("answer")
        if message["type"] == "http.response.body" and not message.get("more_body"):
            events.append("end")

    scope = {"type": "http", "method": "POST", "headers": list(headers)}
    app = BodySizeLimitMiddleware(_reads_the_body, max_bytes=50)
    asyncio.run(asyncio.wait_for(app(scope, logged_receive, send), timeout=5))
    return events


def _messages(*messages):
    left = iter(messages)

    async def receive():
        return next(left)

    return receive


def test_the_rest_of_a_refused_body_is_read_after_the_answer():
    declared = [(b"content-length", b"300")]
    events = _refuse(_messages(CHUNK, CHUNK, LAST_CHUNK), declared)
    assert events == ["413", "answer", "read", "read", "read", "end"]


def test_nothing_is_read_after_a_body_that_has_ended():
    # Another read would wait for the client to disconnect.
    assert _refuse(_messages(LAST_CHUNK)) == ["read", "413", "answer", "end"]


def test_reading_stops_when_the_client_has_gone():
    events = _refuse(_messages(CHUNK, CHUNK, {"type": "http.disconnect"}))
    assert events == ["read", "413", "answer", "read", "read", "end"]


def test_only_so_much_of_a_refused_body_is_read(monkeypatch):
    monkeypatch.setattr(limits, "DISCARD_MAX_BYTES", 250)
    events = _refuse(_messages(*[CHUNK] * 10))
    assert events == ["read", "413", "answer", "read", "read", "read", "end"]


@pytest.mark.parametrize("sent", [0, 2])
def test_a_slow_client_is_not_waited_for_any_longer(monkeypatch, sent):
    monkeypatch.setattr(limits, "DISCARD_TIMEOUT_S", 0.05)
    messages = iter([CHUNK] * sent)

    async def receive():
        message = next(messages, None)
        if message is None:
            await asyncio.Event().wait()
        return message

    events = _refuse(receive, [(b"content-length", b"1000")])
    assert events == ["413", "answer", *["read"] * sent, "end"]
