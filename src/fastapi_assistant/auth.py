"""Request authentication.

Two key sources, usable together:

* ``API_KEY`` — one static shared key (simple deployments, tests).
* ``DATABASE_URL`` — per-user keys in Postgres, stored as SHA-256 hashes.

Clients send the key as ``X-API-Key`` or ``Authorization: Bearer <key>`` (the form
OpenAI SDKs use). Database lookups are cached briefly in-process so a hot key does
not cost a query per request; revocation therefore takes effect within
``KEY_CACHE_TTL_S`` seconds.

While the database is unreachable, a key it accepted before goes on working for up to
``KEY_CACHE_STALE_S`` seconds more. Any other key cannot be checked, which is a
:class:`~fastapi_assistant.storage.StoreUnavailableError` (503) and never a 401.
"""

from __future__ import annotations

import hmac
import logging
import math
import threading
import time

from .storage import (
    ANONYMOUS,
    STATIC_KEY_PRINCIPAL,
    Principal,
    Store,
    StoreUnavailableError,
    hash_api_key,
)

log = logging.getLogger(__name__)

# A lookup that fails after this long was a timeout, not a dropped connection. The
# database is then left alone for a moment, so that every other request does not wait
# for the same timeout.
SLOW_FAILURE_S = 1.0
STORE_PAUSE_S = 5.0


class AuthError(Exception):
    """Missing or invalid credentials (HTTP 401)."""


def extract_api_key(x_api_key: str | None, authorization: str | None) -> str | None:
    if x_api_key:
        return x_api_key.strip()
    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer" and token.strip():
            return token.strip()
    return None


def secrets_match(supplied: str, expected: str) -> bool:
    """Compare two secrets in constant time.

    ``hmac.compare_digest`` refuses text outside ASCII, which any client can send.
    """
    return hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))


class _TTLCache:
    """Tiny thread-safe TTL cache for key lookups (positive and negative)."""

    def __init__(self, ttl_s: float, max_entries: int = 10_000) -> None:
        self._ttl = ttl_s
        self._max = max_entries
        self._data: dict[str, tuple[float, Principal | None]] = {}
        self._lock = threading.Lock()

    def get(self, key: str, stale_s: float = 0.0) -> tuple[bool, Principal | None]:
        """The entry for ``key``, also when it expired at most ``stale_s`` seconds ago."""
        with self._lock:
            hit = self._data.get(key)
            if hit is None or hit[0] + stale_s < time.monotonic():
                return False, None
            return True, hit[1]

    def put(self, key: str, value: Principal | None, ttl_s: float | None = None) -> None:
        with self._lock:
            if len(self._data) >= self._max:
                self._data.clear()  # crude but bounded; keys are cheap to re-check
            self._data[key] = (
                time.monotonic() + (ttl_s if ttl_s is not None else self._ttl),
                value,
            )


class Authenticator:
    def __init__(
        self,
        static_key: str | None,
        store: Store | None,
        cache_ttl_s: float = 60.0,
        allow_anonymous: bool = False,
        cache_stale_s: float = 0.0,
    ) -> None:
        self._static_key = static_key
        self._store = store
        # Public demo: a request without a key is accepted as anonymous (the edge
        # rate-limits it per client IP). A key that IS sent must still be valid.
        self._allow_anonymous = allow_anonymous
        self._cache = _TTLCache(cache_ttl_s)
        self._negative_ttl = min(cache_ttl_s, 10.0)
        self._stale_s = cache_stale_s
        self._store_paused_until = 0.0

    @property
    def enabled(self) -> bool:
        return bool(self._static_key or self._store)

    def authenticate(self, key: str | None) -> Principal:
        """Return the caller. Blocking (may hit the DB).

        Raises:
            AuthError: the key is missing or wrong.
            StoreUnavailableError: the key could not be checked.
        """
        if not self.enabled:
            return ANONYMOUS
        if not key:
            if self._allow_anonymous:
                return ANONYMOUS
            raise AuthError("Missing API key")
        if self._static_key and secrets_match(key, self._static_key):
            return STATIC_KEY_PRINCIPAL
        if self._store is not None:
            principal = self._lookup(self._store, hash_api_key(key))
            if principal is not None:
                return principal
        raise AuthError("Invalid API key")

    def _lookup(self, store: Store, key_hash: str) -> Principal | None:
        """Whose key this is: from the cache, else from the database."""
        found, principal = self._cache.get(key_hash)
        if found:
            return principal
        started = time.monotonic()
        if started >= self._store_paused_until:
            try:
                principal = store.lookup_key(key_hash)
            except Exception:
                log.exception("API key lookup failed")
                if time.monotonic() - started >= SLOW_FAILURE_S:
                    self._store_paused_until = time.monotonic() + STORE_PAUSE_S
            else:
                self._cache.put(
                    key_hash, principal, None if principal is not None else self._negative_ttl
                )
                return principal
        _, principal = self._cache.get(key_hash, self._stale_s)
        if principal is None:
            raise StoreUnavailableError(
                "API keys cannot be checked right now", math.ceil(STORE_PAUSE_S)
            )
        return principal
