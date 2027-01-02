"""Run the HTTP service with the configured ASGI server.

Two servers are supported (``HTTP_SERVER``):

* ``uvicorn`` (the default): HTTP/1.1 only. Fine for local use and for hosts that
  pass a client's disconnect on as a closed connection.
* ``hypercorn``: HTTP/1.1 and cleartext HTTP/2 (h2c) on the same port. Cloud Run needs
  it. Over HTTP/1.1, Cloud Run does not tell the container that a client has gone
  away, so an abandoned generation would run to its end and keep the generation slot
  busy. Over HTTP/2 (``ports: [{name: h2c}]`` in the service spec) the front end
  resets the request's stream, the app receives ``http.disconnect``, and the
  generation is cancelled. Probes and tools that speak HTTP/1.1 keep working.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, cast

from .config import Settings

if TYPE_CHECKING:
    from hypercorn.config import Config

# How long in-flight requests get to finish after SIGTERM. Cloud Run sends SIGTERM and
# kills the container 10 seconds later, so a longer value only matters elsewhere.
GRACEFUL_SHUTDOWN_S = 30
# How long an idle connection is kept. The proxy in front (Cloud Run's front end, or a
# load balancer) reuses connections, so it should be the side that closes an idle one:
# a server that closes first can do so just as the proxy sends the next request.
KEEP_ALIVE_S = 620


def hypercorn_config(settings: Settings) -> Config:
    """The Hypercorn configuration used in production (and by the HTTP/2 tests)."""
    from hypercorn.config import Config

    config = Config()
    config.bind = [f"{settings.api_host}:{settings.api_port}"]
    config.graceful_timeout = GRACEFUL_SHUTDOWN_S
    config.keep_alive_timeout = KEEP_ALIVE_S
    # The app writes its own structured access log (see logging_config). Server errors
    # go through the root logger, so they share its format (JSON in the image).
    config.accesslog = None
    config.errorlog = logging.getLogger("hypercorn.error")
    config.include_server_header = False
    return config


async def serve_hypercorn(
    app: Any,
    config: Config,
    shutdown_trigger: Callable[..., Awaitable[None]] | None = None,
) -> None:
    """Serve ``app`` until ``shutdown_trigger`` returns (or SIGINT/SIGTERM without one)."""
    from hypercorn.asyncio import serve

    if importlib.metadata.version("hypercorn").startswith("0.18."):
        _let_early_answers_keep_the_connection()
    await serve(app, config, shutdown_trigger=shutdown_trigger)


def _let_early_answers_keep_the_connection() -> None:
    """Keep an HTTP/2 connection alive when a request is answered before its body has come.

    A 403 or a 405 does not wait for the body. Hypercorn 0.18 then stops reading from the
    connection: a piece of the body that comes after the answer raises a ``KeyError``, and
    one that waits for room in the queue of the app waits for ever. Cloud Run sends the
    requests of many callers over one connection, so all of them would hang
    (https://github.com/pgjones/hypercorn/issues/389). Version 0.19 reads on, but needs
    Python 3.13. This can go once the image has both.
    """
    import hypercorn.protocol
    from h2.events import DataReceived, Event
    from hypercorn.protocol.h2 import H2Protocol

    class PatientH2Protocol(H2Protocol):
        async def _handle_events(self, events: list[Event]) -> None:
            for event in events:
                if isinstance(event, DataReceived) and event.stream_id not in self.streams:
                    # Dropped, but counted, or the client could send nothing more.
                    self.connection.acknowledge_received_data(
                        event.flow_controlled_length, event.stream_id
                    )
                else:
                    await super()._handle_events([event])
            await self._flush()

        async def _close_stream(self, stream_id: int) -> None:
            put = getattr(self.streams.get(stream_id), "app_put", None)
            if put is not None:  # the ``put`` of a queue that nobody reads any more
                queue = cast("asyncio.Queue[Any]", put.__self__)
                while not queue.empty():
                    queue.get_nowait()
            await super()._close_stream(stream_id)

    hypercorn.protocol.H2Protocol = PatientH2Protocol  # type: ignore[misc]


def run(settings: Settings) -> None:
    """Start the configured server and block until it stops."""
    if settings.http_server == "hypercorn":
        from .api import create_app

        asyncio.run(serve_hypercorn(create_app(), hypercorn_config(settings)))
        return

    import uvicorn

    uvicorn.run(
        "fastapi_assistant.api:create_app",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        log_config=None,
        proxy_headers=True,
        forwarded_allow_ips="*",
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_S,
    )
