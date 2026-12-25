"""The limit on the size of a request body."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from fastapi_assistant.api import create_app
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
