"""Shared pytest fixtures.

The tests never load a real model or use the network: a fake engine stands in for the
real backends, and the tests that need a server run it on this computer.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from fastapi_assistant.api import create_app
from fastapi_assistant.config import Settings
from fastapi_assistant.engines.base import (
    BaseEngine,
    Deadline,
    FinishReason,
    GenerationParams,
    Message,
    StreamEvent,
)


class FakeEngine(BaseEngine):
    """A stand-in engine that echoes the last user message instead of running a model."""

    backend = "fake"

    def __init__(
        self,
        *,
        loaded: bool = True,
        uses_adapter: bool = True,
        fail_load: bool = False,
        delay_s: float = 0.0,
        fail_generate: bool = False,
    ) -> None:
        super().__init__("fake/model")
        self._uses_adapter = uses_adapter
        self._fail_load = fail_load
        self._delay_s = delay_s
        self._fail_generate = fail_generate
        self.calls: list[dict] = []
        if loaded:
            self._state = "ready"

    def _load_impl(self) -> None:
        if self._fail_load:
            raise RuntimeError("boom")

    def stream(
        self,
        messages: Sequence[Message],
        params: GenerationParams,
        cancel: threading.Event | None = None,
    ) -> Iterator[StreamEvent]:
        self.load()
        self.calls.append({"messages": list(messages), "params": params})
        if self._fail_generate:
            raise RuntimeError("generation exploded")
        if self._delay_s:
            time.sleep(self._delay_s)
        answer = f"echo: {messages[-1]['content']}"
        words = answer.split(" ")
        for i, word in enumerate(words):
            yield StreamEvent(delta=word if i == 0 else f" {word}")
        yield StreamEvent(finish_reason="stop", prompt_tokens=7, completion_tokens=len(words))


TOKEN_INTERVAL_S = 0.02


class SlowEngine(FakeEngine):
    """Emits one token every 20 ms, up to ``max_new_tokens``, and can be stopped.

    A generation ends in one of two ways when its caller goes away: the ``cancel`` event
    is set (non-streaming requests), or the generator is closed (streamed requests).
    Both are recorded as ``finish == "cancelled"``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.finished = threading.Event()
        self.finish: FinishReason | None = None
        self.emitted = 0

    def stream(
        self,
        messages: Sequence[Message],
        params: GenerationParams,
        cancel: threading.Event | None = None,
    ) -> Iterator[StreamEvent]:
        deadline = Deadline(params.timeout_s, cancel)
        self.emitted = 0
        self.finish = None
        self.finished.clear()
        self.started.set()
        finish: FinishReason = "length"
        try:
            for _ in range(params.max_new_tokens):
                if deadline.expired():
                    finish = deadline.reason or "cancelled"
                    break
                time.sleep(TOKEN_INTERVAL_S)
                self.emitted += 1
                yield StreamEvent(delta="tok ")
        except GeneratorExit:  # the consumer closed the stream before it ended
            finish = "cancelled"
            raise
        finally:
            self.finish = finish
            self.finished.set()
        yield StreamEvent(finish_reason=finish, prompt_tokens=5, completion_tokens=self.emitted)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_until_healthy(url: str) -> None:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.1)
    pytest.fail(f"the server at {url} did not start")


@contextmanager
def uvicorn_server(app) -> Iterator[int]:
    """Serve ``app`` with uvicorn in a thread; gives the port."""
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        wait_until_healthy(f"http://127.0.0.1:{port}")
        yield port
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def wait_for_free_slot(app) -> None:
    """Wait until no generation holds a slot of the admission control."""
    admission = app.state.service.admission
    deadline = time.monotonic() + 5
    while admission.inflight and time.monotonic() < deadline:
        time.sleep(0.02)
    assert admission.inflight == 0


@pytest.fixture
def make_settings():
    """Factory for isolated Settings that never read a real .env file."""

    def _make(**overrides) -> Settings:
        base = {
            "warmup_on_startup": False,
            "api_key": None,
            "database_url": None,
            # Never pick up a locally built index (outputs/rag_index) in tests.
            "rag_index_dir": Path(__file__).parent / "_no_rag_index",
        }
        base.update(overrides)
        return Settings(_env_file=None, **base)

    return _make


@pytest.fixture
def fake_engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def client(make_settings, fake_engine) -> TestClient:
    app = create_app(settings=make_settings(), engine=fake_engine)
    with TestClient(app) as test_client:
        yield test_client
