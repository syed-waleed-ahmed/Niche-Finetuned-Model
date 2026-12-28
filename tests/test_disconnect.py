"""A request whose caller disconnects must stop generating; a whole answer counts once.

The scenario needs a real disconnect, so most of these tests run uvicorn on a free port
and talk to it over a raw socket that is closed while the generation is running.
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time

import httpx
import pytest

from fastapi_assistant.admission import CallerGoneError
from fastapi_assistant.api import create_app
from fastapi_assistant.config import Settings
from fastapi_assistant.engines.base import GenerationParams, StreamEvent
from fastapi_assistant.engines.remote_engine import RemoteEngine
from fastapi_assistant.service import _cancel_on_disconnect
from fastapi_assistant.storage import MemoryStore
from tests.conftest import (
    TOKEN_INTERVAL_S,
    FakeEngine,
    SlowEngine,
    uvicorn_server,
    wait_for_free_slot,
)


@pytest.fixture
def slow_server(make_settings):
    """A real server with one generation slot and no queue: a leaked slot means 429."""
    engine = SlowEngine()
    settings = make_settings(public_demo=True, max_concurrency=1, max_queue=0)
    app = create_app(settings=settings, engine=engine, store=MemoryStore())
    with uvicorn_server(app) as port:
        yield f"http://127.0.0.1:{port}", port, engine, app


def _post(port: int, path: str, payload: dict) -> socket.socket:
    """Send a request on a connection of its own, which the caller can drop at any time."""
    body = json.dumps(payload).encode()
    head = (
        f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
    ).encode()
    sock = socket.create_connection(("127.0.0.1", port), timeout=5)
    sock.sendall(head + body)
    return sock


def _read_until(sock: socket.socket, text: bytes) -> None:
    received = b""
    while text not in received:
        received += sock.recv(4096)


@pytest.mark.parametrize(
    ("path", "payload", "follow_up"),
    [
        (
            "/generate",
            {"question": "q", "max_new_tokens": 1000},
            {"question": "q", "max_new_tokens": 3},
        ),
        (
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "q"}], "max_tokens": 1000},
            {"messages": [{"role": "user", "content": "q"}], "max_tokens": 3},
        ),
    ],
)
def test_disconnect_cancels_a_non_streaming_generation(slow_server, path, payload, follow_up):
    url, port, engine, app = slow_server
    # 1000 tokens at 20 ms would hold the only slot for 20 seconds.
    with _post(port, path, payload):
        assert engine.started.wait(5), "the generation never started"
        time.sleep(5 * TOKEN_INTERVAL_S)  # let it produce a few tokens first

    assert engine.finished.wait(5), "the generation kept running after the caller left"
    assert engine.finish == "cancelled"
    assert 0 < engine.emitted < 200

    # With max_queue=0 a slot that is still taken would answer 429.
    wait_for_free_slot(app)
    resp = httpx.post(f"{url}{path}", json=follow_up, timeout=10)
    assert resp.status_code == 200

    metrics = httpx.get(f"{url}/metrics", timeout=5).text
    assert 'assistant_generation_finish_total{reason="cancelled"} 1.0' in metrics


@pytest.mark.parametrize("stream", [False, True])
def test_a_caller_that_leaves_the_queue_gives_its_place_back(make_settings, stream):
    """The engine never starts for it, and a caller that is still there gets the place."""
    engine = SlowEngine()
    settings = make_settings(public_demo=True, max_concurrency=1, max_queue=1)
    app = create_app(settings=settings, engine=engine, store=MemoryStore())
    admission = app.state.service.admission
    starts = []
    run = engine.stream

    def counted(messages, params, cancel=None):
        starts.append(messages[-1]["content"])
        return run(messages, params, cancel)

    engine.stream = counted

    def wait_for_waiting(count: int) -> None:
        deadline = time.monotonic() + 5
        while admission.waiting != count and time.monotonic() < deadline:
            time.sleep(0.02)
        assert admission.waiting == count

    with uvicorn_server(app) as port:
        with _post(port, "/generate", {"question": "running", "max_new_tokens": 1000}):
            assert engine.started.wait(5)
            for _ in range(3):  # one place in the queue, and each of them leaves it
                payload = {"question": "left", "max_new_tokens": 1000, "stream": stream}
                with _post(port, "/generate", payload):
                    wait_for_waiting(1)
                wait_for_waiting(0)
            waiting = _post(port, "/generate", {"question": "waits", "max_new_tokens": 2})
            wait_for_waiting(1)
        with waiting:
            _read_until(waiting, b'"finish_reason":"length"')
        assert starts == ["running", "waits"]
        wait_for_free_slot(app)
        metrics = httpx.get(f"http://127.0.0.1:{port}/metrics", timeout=5).text
    assert 'assistant_admission_rejections_total{reason="caller_gone"} 3.0' in metrics


def test_a_slot_that_comes_too_late_is_given_back(make_settings):
    """The caller leaves at the very moment its turn comes."""
    service = create_app(settings=make_settings(), engine=FakeEngine()).state.service

    async def scenario() -> None:
        running = await service.admit()

        async def leaves_with_the_slot() -> None:
            running.release()

        with pytest.raises(CallerGoneError):
            await service.admit(leaves_with_the_slot)
        await asyncio.sleep(0.01)
        assert (service.admission.inflight, service.admission.waiting) == (0, 0)
        (await service.admit()).release()

    asyncio.run(scenario())


def test_a_connected_caller_is_not_cancelled(slow_server):
    url, _, engine, _ = slow_server
    # The watch runs for the whole generation and must not fire while the caller waits.
    resp = httpx.post(f"{url}/generate", json={"question": "q", "max_new_tokens": 40}, timeout=20)
    assert resp.status_code == 200
    assert resp.json()["finish_reason"] == "length"
    assert engine.finish == "length" and engine.emitted == 40


def test_a_failing_disconnect_watch_does_not_cancel():
    async def scenario() -> bool:
        async def broken() -> None:
            raise RuntimeError("receive channel closed")

        cancel = threading.Event()
        await _cancel_on_disconnect(broken, cancel)
        return cancel.is_set()

    assert asyncio.run(scenario()) is False


def test_remote_engine_skips_a_request_that_is_already_cancelled():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(200, json={"data": []})

    settings = Settings(_env_file=None, engine_backend="remote", remote_base_url="http://upstream")
    engine = RemoteEngine(settings, transport=httpx.MockTransport(handler))
    cancel = threading.Event()
    cancel.set()
    result = engine.generate([{"role": "user", "content": "q"}], GenerationParams(), cancel)
    assert result.finish_reason == "cancelled" and result.text == ""
    assert "/v1/chat/completions" not in calls


def test_disconnect_cancels_a_streamed_generation(slow_server):
    _, port, engine, app = slow_server
    payload = {"question": "q", "max_new_tokens": 1000, "stream": True}
    with _post(port, "/generate", payload) as sock:
        _read_until(sock, b"event: token")

    assert engine.finished.wait(5), "the stream kept generating after the caller left"
    assert engine.finish == "cancelled"
    assert 0 < engine.emitted < 200
    wait_for_free_slot(app)
    # An answer that nobody waited for is not a usage event.
    _wait_for_usage(app.state.store, 0)


# -- the end of a streamed answer ----------------------------------------------------
GENERATE = ("/generate", {"question": "q", "max_new_tokens": 3, "stream": True})
CHAT = (
    "/v1/chat/completions",
    {"messages": [{"role": "user", "content": "q"}], "max_tokens": 3, "stream": True},
)


def _wait_for_usage(store: MemoryStore, count: int) -> None:
    deadline = time.monotonic() + 5
    while len(store.usage) < count and time.monotonic() < deadline:
        time.sleep(0.02)
    time.sleep(0.2)  # a second record of the same request would follow by now
    assert len(store.usage) == count


@pytest.mark.parametrize(("path", "payload"), [GENERATE, CHAT])
def test_a_blocked_usage_write_delays_neither_the_client_nor_the_next_one(
    slow_server, monkeypatch, path, payload
):
    url, _, _, app = slow_server
    store = app.state.store
    write, database_is_back = store.record_usage, threading.Event()

    def blocked_write(event):
        database_is_back.wait(20)
        write(event)

    monkeypatch.setattr(store, "record_usage", blocked_write)
    try:
        # One connection for all three: it must not wait for the write either. With
        # max_queue=0 a slot that is still taken would answer 429.
        with httpx.Client(base_url=url, timeout=3) as client:
            answers = [client.post(path, json=payload) for _ in range(2)]
            answers.append(client.post(path, json={**payload, "stream": False}))
        assert [a.status_code for a in answers] == [200, 200, 200]
        end = "event: done" if path == "/generate" else "data: [DONE]"
        assert all(end in a.text for a in answers[:2])
        assert store.usage == []
    finally:
        database_is_back.set()
    _wait_for_usage(store, 3)


@pytest.mark.parametrize(
    ("request_", "last_seen"),
    [
        (GENERATE, b"event: done"),
        (CHAT, b'"finish_reason": "length"'),
        (CHAT, b"data: [DONE]"),
    ],
)
def test_a_client_that_leaves_at_the_end_is_counted_once(slow_server, request_, last_seen):
    _, port, _, app = slow_server
    path, payload = request_
    with _post(port, path, payload) as sock:
        _read_until(sock, last_seen)

    _wait_for_usage(app.state.store, 1)
    event = app.state.store.usage[0]
    assert (event.endpoint, event.finish_reason) == (path, "length")
    assert (event.prompt_tokens, event.completion_tokens) == (5, 3)


def _run_app(app, path: str, payload: dict, send, left: asyncio.Event):
    """Call the app like a server, with a client that is connected until ``left`` is set."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    body = json.dumps(payload).encode()
    requests = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        if requests:
            return requests.pop()
        await left.wait()
        return {"type": "http.disconnect"}

    return app(scope, receive, send)


@pytest.mark.parametrize(("path", "payload"), [GENERATE, CHAT])
def test_a_client_that_stops_reading_at_the_last_token(make_settings, path, payload):
    """It holds no slot once the model has finished, and is counted once when it leaves."""
    store = MemoryStore()
    app = create_app(settings=make_settings(public_demo=True), engine=FakeEngine(), store=store)
    admission = app.state.service.admission

    async def scenario() -> tuple[int, int]:
        reading_stopped, left = asyncio.Event(), asyncio.Event()

        async def send(message):
            if b" q" in message.get("body", b""):  # the last word of "echo: q"
                reading_stopped.set()
                await left.wait()

        request = asyncio.create_task(_run_app(app, path, payload, send, left))
        await asyncio.wait_for(reading_stopped.wait(), 5)
        for _ in range(100):
            if not admission.inflight:
                break
            await asyncio.sleep(0.02)
        held = admission.inflight
        left.set()
        await asyncio.wait_for(request, 5)
        return held, len(store.usage)

    assert asyncio.run(scenario()) == (0, 1)


@pytest.mark.parametrize(("path", "payload"), [GENERATE, CHAT])
def test_a_client_that_leaves_in_the_middle_is_not_counted(make_settings, path, payload):
    """Also when the engine notices it at once and still reports how the answer ended."""

    class AttentiveEngine(FakeEngine):
        def stream(self, messages, params, cancel=None):
            yield StreamEvent(delta="tok")
            assert cancel.wait(5)
            yield StreamEvent(finish_reason="cancelled", prompt_tokens=5, completion_tokens=1)

    store = MemoryStore()
    app = create_app(
        settings=make_settings(public_demo=True), engine=AttentiveEngine(), store=store
    )

    async def scenario() -> None:
        left = asyncio.Event()

        async def send(message):
            if b"tok" in message.get("body", b""):
                left.set()

        await asyncio.wait_for(_run_app(app, path, payload, send, left), 5)

    asyncio.run(scenario())
    assert store.usage == []
    assert app.state.service.admission.inflight == 0
