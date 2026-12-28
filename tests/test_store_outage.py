"""What callers see while the database is unreachable."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from fastapi_assistant import auth as auth_module
from fastapi_assistant.api import create_app
from fastapi_assistant.auth import Authenticator, AuthError
from fastapi_assistant.storage import MemoryStore, StoreUnavailableError
from tests.conftest import FakeEngine


class FlakyStore(MemoryStore):
    """A store whose database can be switched off."""

    def __init__(self) -> None:
        super().__init__()
        self.down = False
        self.lookups = 0

    def _query(self) -> None:
        if self.down:
            raise ConnectionError("the database is unreachable")

    def lookup_key(self, key_hash):
        self.lookups += 1
        self._query()
        return super().lookup_key(key_hash)

    def record_feedback(self, feedback):
        self._query()
        super().record_feedback(feedback)


class Clock:
    """Stands in for ``time`` in the auth module."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(auth_module, "time", clock)
    return clock


def test_a_key_that_cannot_be_checked_is_503_not_500_or_401(make_settings):
    store = FlakyStore()
    key, _ = store.create_key("erin")
    store.down = True
    app = create_app(settings=make_settings(), engine=FakeEngine(), store=store)
    with TestClient(app) as client:
        native = client.post("/generate", json={"question": "hi"}, headers={"X-API-Key": key})
        chat = client.get("/v1/models", headers={"X-API-Key": key})
    assert native.status_code == chat.status_code == 503
    assert int(native.headers["retry-after"]) >= 1
    assert "unreachable" not in native.text + chat.text  # the cause stays in the log
    assert chat.json()["error"]["type"] == "store_unavailable"


def test_the_static_key_and_the_public_demo_do_not_need_the_database(make_settings):
    store = FlakyStore()
    store.down = True
    settings = make_settings(api_key="owner", public_demo=True)
    with TestClient(create_app(settings=settings, engine=FakeEngine(), store=store)) as client:
        for headers in ({"X-API-Key": "owner"}, {}):
            resp = client.post("/generate", json={"question": "hi"}, headers=headers)
            assert resp.status_code == 200


def test_an_accepted_key_works_for_a_while_without_the_database(clock):
    store = FlakyStore()
    key, _ = store.create_key("finn")
    auth = Authenticator(None, store, cache_ttl_s=60, cache_stale_s=300)
    assert auth.authenticate(key).name == "finn"
    store.down = True
    clock.now += 60 + 299
    assert auth.authenticate(key).name == "finn"
    clock.now += 2
    with pytest.raises(StoreUnavailableError):
        auth.authenticate(key)


def test_a_key_seen_as_revoked_is_not_revived_by_an_outage(clock):
    store = FlakyStore()
    key, record = store.create_key("gwen")
    auth = Authenticator(None, store, cache_ttl_s=60, cache_stale_s=300)
    auth.authenticate(key)
    store.revoke_key(record.prefix)
    clock.now += 61
    with pytest.raises(AuthError):
        auth.authenticate(key)
    store.down = True
    clock.now += 11  # past the cache time of a refused key
    with pytest.raises(StoreUnavailableError):
        auth.authenticate(key)


def test_a_timeout_is_not_repeated_for_every_request(clock):
    class SlowlyFailing(FlakyStore):
        def _query(self) -> None:
            if self.down:
                clock.now += 10
            super()._query()

    store = SlowlyFailing()
    key, _ = store.create_key("hugo")
    store.down = True
    auth = Authenticator(None, store)
    for _ in range(3):
        with pytest.raises(StoreUnavailableError):
            auth.authenticate(key)
    assert store.lookups == 1
    store.down = False
    clock.now += auth_module.STORE_PAUSE_S
    assert auth.authenticate(key).name == "hugo"


def test_a_dropped_connection_does_not_pause_the_lookups(clock):
    store = FlakyStore()
    key, _ = store.create_key("iris")
    store.down = True
    auth = Authenticator(None, store)
    with pytest.raises(StoreUnavailableError):
        auth.authenticate(key)
    store.down = False
    assert auth.authenticate(key).name == "iris"


def test_a_rating_that_is_not_stored_is_503(make_settings):
    store = FlakyStore()
    app = create_app(settings=make_settings(public_demo=True), engine=FakeEngine(), store=store)
    with TestClient(app) as client:
        request_id = client.post("/generate", json={"question": "hi"}).json()["request_id"]
        rating = {"request_id": request_id, "rating": 1}
        store.down = True
        failed = client.post("/v1/feedback", json=rating)
        store.down = False
        stored = client.post("/v1/feedback", json=rating)
    assert failed.status_code == 503 and int(failed.headers["retry-after"]) >= 1
    assert failed.json()["error"]["type"] == "store_unavailable"
    assert stored.status_code == 200 and len(store.feedback) == 1
