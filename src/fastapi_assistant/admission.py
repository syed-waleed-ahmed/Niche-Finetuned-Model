"""Admission control: bounded concurrency plus a bounded wait queue.

A replica can only run ``max_concurrency`` generations at once (one, for a CPU
model). Without a bound, extra requests pile up behind the engine lock until the
client or load balancer times out, which hides overload and wastes work. Instead:

* up to ``max_concurrency`` requests run;
* up to ``max_queue`` more wait, each for at most ``queue_timeout_s``;
* anything beyond that is rejected immediately with 429 and a ``Retry-After``
  estimate, so the edge can fail over to another replica or the client can back off.
  So is a request that would not get a slot within ``queue_timeout_s``, going by how
  long recent generations took: it would only wait to be refused.
"""

from __future__ import annotations

import asyncio
import math
import time


class AdmissionRejected(Exception):
    """Base class for requests the controller refused to run."""

    def __init__(self, message: str, retry_after_s: int) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class QueueFullError(AdmissionRejected):
    """The wait queue is full; retry later or elsewhere (HTTP 429)."""


class WaitTooLongError(QueueFullError):
    """The queue has room, but its wait would exceed the timeout (HTTP 429)."""


class QueueTimeoutError(AdmissionRejected):
    """The request waited too long for a free slot (HTTP 503)."""


class CallerGoneError(AdmissionRejected):
    """The caller disconnected while it was waiting for a slot; nobody reads the answer."""


class Slot:
    """A held execution slot. ``release`` is idempotent."""

    def __init__(self, controller: AdmissionController) -> None:
        self._controller = controller
        self.started = time.monotonic()
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._controller._release(self)


class AdmissionController:
    def __init__(self, max_concurrency: int, max_queue: int, queue_timeout_s: float) -> None:
        self.max_concurrency = max_concurrency
        self.max_queue = max_queue
        self.queue_timeout_s = queue_timeout_s
        self._sem = asyncio.Semaphore(max_concurrency)
        self._waiting = 0
        self._running: set[Slot] = set()
        # Exponentially weighted mean service time. Until a generation has finished it is
        # a guess, good enough for a Retry-After hint but not for refusing a request.
        self._avg_service_s = 10.0
        self._measured = False

    @property
    def waiting(self) -> int:
        return self._waiting

    @property
    def inflight(self) -> int:
        return len(self._running)

    @property
    def busy(self) -> bool:
        """Whether a new request would have to wait."""
        return self._sem.locked()

    def expected_wait_s(self) -> float:
        """Rough seconds until a new request could start."""
        if not self.busy:
            return 0.0
        now, mean = time.monotonic(), self._avg_service_s
        # A generation that is already past the mean is expected to end soon, not now.
        remaining = sum(max(0.1 * mean, mean - (now - s.started)) for s in self._running)
        return (remaining + self._waiting * mean) / self.max_concurrency

    def retry_after(self) -> int:
        return max(1, math.ceil(self.expected_wait_s()))

    async def acquire(self) -> Slot:
        if self.busy:
            if self._waiting >= self.max_queue:
                raise QueueFullError("Server is at capacity", self.retry_after())
            if self._measured and self.expected_wait_s() > self.queue_timeout_s:
                raise WaitTooLongError("Server is at capacity", self.retry_after())
        self._waiting += 1
        try:
            await asyncio.wait_for(self._sem.acquire(), timeout=self.queue_timeout_s)
        except asyncio.TimeoutError as exc:
            raise QueueTimeoutError("Timed out waiting for capacity", self.retry_after()) from exc
        finally:
            self._waiting -= 1
        slot = Slot(self)
        self._running.add(slot)
        return slot

    def _release(self, slot: Slot) -> None:
        self._running.discard(slot)
        service_s = time.monotonic() - slot.started
        # The first measurement replaces the guess.
        weight = 0.2 if self._measured else 1.0
        self._avg_service_s += weight * (service_s - self._avg_service_s)
        self._measured = True
        self._sem.release()
