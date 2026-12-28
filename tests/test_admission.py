"""Admission control: bounded concurrency, bounded queue, and 429 back-pressure."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from fastapi_assistant.admission import (
    AdmissionController,
    QueueFullError,
    QueueTimeoutError,
    WaitTooLongError,
)
from fastapi_assistant.api import create_app
from tests.conftest import FakeEngine


def test_slots_limit_concurrency():
    async def scenario():
        ctl = AdmissionController(max_concurrency=1, max_queue=1, queue_timeout_s=5)
        first = await ctl.acquire()
        waiter = asyncio.create_task(ctl.acquire())
        await asyncio.sleep(0.01)
        assert ctl.inflight == 1 and ctl.waiting == 1
        # Queue is full now: the next request is rejected immediately.
        with pytest.raises(QueueFullError) as info:
            await ctl.acquire()
        assert info.value.retry_after_s >= 1
        first.release()
        first.release()  # idempotent
        second = await waiter
        assert ctl.inflight == 1 and ctl.waiting == 0
        second.release()
        assert ctl.inflight == 0

    asyncio.run(scenario())


def test_queue_timeout():
    async def scenario():
        ctl = AdmissionController(max_concurrency=1, max_queue=5, queue_timeout_s=0.05)
        slot = await ctl.acquire()
        with pytest.raises(QueueTimeoutError):
            await ctl.acquire()
        assert ctl.waiting == 0
        slot.release()

    asyncio.run(scenario())


def _controller_after_a_generation_of(seconds: float, monkeypatch, **limits):
    """A controller that has measured one generation, and the clock it goes by."""
    clock = [1000.0]
    # Only this module's clock. The event loop reads time.monotonic too, and on Linux a
    # frozen one never ends a sleep.
    frozen = SimpleNamespace(monotonic=lambda: clock[0])
    monkeypatch.setattr("fastapi_assistant.admission.time", frozen)
    ctl = AdmissionController(**{"max_concurrency": 1, "max_queue": 8, **limits})

    async def one():
        slot = await ctl.acquire()
        clock[0] += seconds
        slot.release()

    return ctl, clock, one


def test_a_wait_that_would_time_out_is_refused_at_once(monkeypatch):
    ctl, clock, one = _controller_after_a_generation_of(40, monkeypatch, queue_timeout_s=30)

    async def scenario():
        await one()
        running = await ctl.acquire()
        # A slot frees up in about 40 s, and the queue gives up after 30.
        with pytest.raises(WaitTooLongError) as info:
            await ctl.acquire()
        assert info.value.retry_after_s == 40
        clock[0] += 15  # 25 s to go: worth waiting
        waiter = asyncio.create_task(ctl.acquire())
        await asyncio.sleep(0.01)
        assert ctl.waiting == 1
        # One more would wait for the running one and for the one in the queue.
        with pytest.raises(WaitTooLongError) as info:
            await ctl.acquire()
        assert info.value.retry_after_s == 65
        running.release()
        (await waiter).release()

    asyncio.run(scenario())


def test_nothing_is_refused_on_a_guess(monkeypatch):
    """Before a generation has been measured, only a full queue refuses."""
    ctl, _, _ = _controller_after_a_generation_of(0, monkeypatch, queue_timeout_s=1)

    async def scenario():
        running = await ctl.acquire()
        waiter = asyncio.create_task(ctl.acquire())
        await asyncio.sleep(0.01)
        assert ctl.waiting == 1
        running.release()
        (await waiter).release()

    asyncio.run(scenario())


def test_an_idle_controller_admits_whatever_the_last_generation_took(monkeypatch):
    ctl, _, one = _controller_after_a_generation_of(500, monkeypatch, queue_timeout_s=1)
    asyncio.run(one())

    async def scenario():
        (await ctl.acquire()).release()

    asyncio.run(scenario())


def test_http_429_when_queue_full(make_settings):
    """With one slot and no queue, a concurrent second request gets 429 + Retry-After."""
    engine = FakeEngine(delay_s=0.3)
    app = create_app(settings=make_settings(max_concurrency=1, max_queue=0), engine=engine)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            first = asyncio.create_task(client.post("/generate", json={"question": "slow"}))
            await asyncio.sleep(0.05)
            second = await client.post("/generate", json={"question": "fast"})
            return await first, second

    first, second = asyncio.run(scenario())
    assert first.status_code == 200
    assert second.status_code == 429
    assert int(second.headers["retry-after"]) >= 1


def test_stream_releases_slot(make_settings):
    app = create_app(settings=make_settings(max_concurrency=1, max_queue=0), engine=FakeEngine())
    with TestClient(app) as client:
        for _ in range(3):  # would 429 on the 2nd call if the slot leaked
            resp = client.post("/generate", json={"question": "x", "stream": True})
            assert resp.status_code == 200
        assert app.state.service.admission.inflight == 0
