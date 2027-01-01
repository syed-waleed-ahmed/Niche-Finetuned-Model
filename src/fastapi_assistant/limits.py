"""Request body size limit (HTTP 413), enforced before the body is parsed.

FastAPI reads and parses a JSON body before it resolves dependencies such as
authentication, so without a cap any caller could make the process buffer and parse
an arbitrarily large body. This middleware wraps ``receive``: it rejects a declared
``Content-Length`` over the limit on the first read, and counts bytes as they arrive
for chunked uploads that declare no length.

The rejection is raised as an ``HTTPException`` from inside the endpoint's read, so
the app's own exception handlers format it (``{"detail": ...}`` or the OpenAI error
envelope under ``/v1``) and the CORS middleware still decorates the response.

Most clients send the whole body before they read the answer. If nobody took the rest of
it, they would get a connection error instead of the 413, or wait until their own time
limit (Hypercorn). So the answer goes out at once, but it is ended only after the rest of
the body has been read and thrown away, within the limits below.
"""

from __future__ import annotations

import asyncio

from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# How much of a refused body is still read, and for how long. Beyond that the connection
# is closed, so that nobody can keep the server busy with a body that it does not want.
DISCARD_MAX_BYTES = 10 * 1024 * 1024
DISCARD_TIMEOUT_S = 10.0


class BodySizeLimitMiddleware:
    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self.max_bytes <= 0:
            await self.app(scope, receive, send)
            return

        declared = _content_length(scope)
        limit = self.max_bytes
        received = 0
        refused = False
        more_to_come = True

        async def limited_receive() -> Message:
            nonlocal received, refused, more_to_come
            if declared is not None and declared > limit:
                refused = True
                raise HTTPException(status_code=413, detail=_detail(limit))
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                more_to_come = message.get("more_body", False)
                if received > limit:
                    refused = True
                    raise HTTPException(status_code=413, detail=_detail(limit))
            return message

        async def discarding_send(message: Message) -> None:
            is_last = message["type"] == "http.response.body" and not message.get("more_body")
            if refused and more_to_come and is_last:
                await send({**message, "more_body": True})
                await _discard_body(receive)
                message = {"type": "http.response.body", "body": b""}
            await send(message)

        await self.app(scope, limited_receive, discarding_send)


async def _discard_body(receive: Receive) -> None:
    """Read the rest of a request body without keeping it, within the limits above."""
    discarded = 0
    try:
        async with asyncio.timeout(DISCARD_TIMEOUT_S):
            while discarded < DISCARD_MAX_BYTES:
                message = await receive()
                if message["type"] != "http.request" or not message.get("more_body"):
                    return  # the client has sent everything, or it has gone
                discarded += len(message.get("body", b""))
    except TimeoutError:
        return


def _content_length(scope: Scope) -> int | None:
    for name, value in scope.get("headers", ()):
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None


def _detail(limit: int) -> str:
    return f"Request body is larger than {limit} bytes"
