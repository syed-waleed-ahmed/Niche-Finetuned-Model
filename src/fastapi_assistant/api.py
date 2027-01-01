"""FastAPI application factory and HTTP routes.

The app is built by :func:`create_app` so that tests can inject a fake engine and
store. ASGI servers can use the factory directly
(``uvicorn --factory fastapi_assistant.api:create_app``); ``fastapi_assistant.api:app``
is also available and is built on first access.

Routes:

* ``GET /health`` (liveness), ``GET /ready`` (readiness), ``GET /metrics`` (Prometheus)
* ``POST /generate`` — native API, JSON or Server-Sent Events
* ``GET /v1/models``, ``POST /v1/chat/completions`` — OpenAI-compatible
* ``POST /v1/feedback`` — rate an answer by request id
* ``POST /mcp`` — tools for coding agents, with ``MCP_ENABLED``

With ``ENGINE_BACKEND=none`` there is no model, and only the probes, the metrics and
``/mcp`` are served.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict
from functools import partial
from typing import Any, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import RequestResponseEndpoint

from . import __version__
from .admission import AdmissionController, AdmissionRejected, CallerGoneError, QueueFullError, Slot
from .answer_check import AnswerCheck
from .auth import Authenticator, AuthError, extract_api_key, secrets_match
from .config import Settings, get_settings
from .engines import Engine, ModelNotReadyError, create_engine
from .engines.base import (
    GenerationParams,
    GenerationResult,
    Message,
    PromptTooLongError,
    StreamEvent,
)
from .limits import BodySizeLimitMiddleware
from .mcp import mcp_routes
from .metrics import Metrics
from .prompts import build_messages, normalize_chat
from .retrieval import Passage, Retriever, create_retriever
from .schemas import (
    COMPLETION_ID_PREFIX,
    ApiCheck,
    ChatChoice,
    ChatChoiceMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    FeedbackRequest,
    FeedbackResponse,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    ModelCard,
    ModelList,
    Source,
    Usage,
)
from .scope import REPLY
from .service import AssistantService, UnknownAnswerError
from .storage import (
    Feedback,
    Principal,
    Store,
    StoreUnavailableError,
    UsageEvent,
    create_store,
)

log = logging.getLogger(__name__)

PUBLIC_MODEL_ID = "fastapi-assistant"
# Probes stay reachable without the edge secret so platforms can health-check.
_OPEN_PATHS = frozenset({"/health", "/ready", "/metrics"})
# The API returns JSON and SSE only; these stop a browser from sniffing a response
# into something executable or framing the interactive docs.
_SECURITY_HEADERS = {
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "no-referrer",
}
# Streams report an overflow found mid-generation (a rare backstop; `fit` rejects
# over-long prompts with a precise 400 before admission) with fixed text, so no
# exception text ever reaches a client.
_PROMPT_TOO_LONG_IN_STREAM = "The prompt does not fit the model's context window"

RequirePrincipal = Callable[..., Awaitable[Principal]]


def create_app(
    settings: Settings | None = None,
    engine: Engine | None = None,
    store: Store | None = None,
    retriever: Retriever | None = None,
) -> FastAPI:
    """Build and configure a FastAPI application instance."""
    settings = settings or get_settings()
    engine = engine or create_engine(settings)
    store = store if store is not None else create_store(settings)
    metrics = Metrics()
    admission = AdmissionController(
        settings.max_concurrency, settings.max_queue, settings.queue_timeout_s
    )
    authenticator = Authenticator(
        settings.api_key,
        store,
        settings.key_cache_ttl_s,
        allow_anonymous=settings.public_demo,
        cache_stale_s=settings.key_cache_stale_s,
    )
    if settings.public_demo:
        log.info("Public demo mode: requests without an API key are accepted as anonymous.")
    if not authenticator.enabled:
        log.warning(
            "Authentication is DISABLED: neither API_KEY nor DATABASE_URL is set, so every "
            "caller is accepted. Fine for local development; never for a public origin."
        )
    service = AssistantService(settings, engine, admission, metrics, store, retriever)
    _init_sentry(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if settings.warmup_on_startup:
            # Load in the background so the server accepts probes immediately;
            # /ready reports 503 until the weights are in memory.
            engine.start_background_load()
        # Load the index whenever one is available: RAG_ENABLED only sets the
        # per-request default, and clients can opt in with use_retrieval=true.
        if service.retriever is None and (settings.rag_enabled or _index_available(settings)):
            try:
                service.retriever = await run_in_threadpool(create_retriever, settings)
            except Exception:
                log.exception("Retrieval disabled: failed to initialize the index")
        yield
        log.info("Shutting down FastAPI assistant")
        # In a thread: it waits for the running generation, which this loop consumes.
        await run_in_threadpool(engine.close)
        if store is not None:
            store.close()

    app = FastAPI(
        title="FastAPI Niche Assistant",
        version=__version__,
        summary="Fine-tuned small language model specialized in FastAPI.",
        description=(
            "A LoRA fine-tuned model that answers FastAPI questions, with an "
            "OpenAI-compatible API, streaming, retrieval over the official docs, "
            "admission control, and per-user API keys."
        ),
        contact={"name": "Syed Waleed Ahmed"},
        license_info={"name": "MIT", "url": "https://opensource.org/licenses/MIT"},
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.engine = engine
    app.state.service = service
    app.state.metrics = metrics
    app.state.store = store

    _add_middleware(app, settings, metrics)
    _add_error_handlers(app, metrics)
    require_principal = _principal_dependency(authenticator, store)
    app.include_router(_ops_routes(service, authenticator))
    if settings.engine_backend != "none":
        app.include_router(_native_routes(service, require_principal))
        app.include_router(_openai_routes(service, require_principal))
    if settings.mcp_enabled:
        app.include_router(mcp_routes(service, require_principal, settings.cors_allow_origins))
    return app


def _init_sentry(settings: Settings) -> None:
    # Anything that is not a DSN URL (unset, "", or a "disabled" placeholder kept in
    # Secret Manager so the Cloud Run spec stays valid) leaves Sentry off.
    if not (settings.sentry_dsn or "").startswith(("https://", "http://")):
        return
    import sentry_sdk
    from sentry_sdk.integrations.logging import LoggingIntegration
    from sentry_sdk.integrations.starlette import StarletteIntegration

    sentry_sdk.init(
        dsn=settings.sentry_dsn,
        environment=settings.sentry_environment,
        release=f"fastapi-assistant@{__version__}+{settings.model_version}",
        traces_sample_rate=settings.sentry_traces_sample_rate,
        integrations=[
            # What the service logs as an error is reported. Without this, a stream that breaks
            # off or a database that is away would not be. Other log lines stay here.
            LoggingIntegration(level=None, breadcrumb_level=None, event_level=logging.ERROR),
            # By its default every answer with a 5xx is an error, also the 503 of /ready while
            # the model loads, several times at each start.
            StarletteIntegration(failed_request_status_codes=set()),
        ],
        # A report is the error and the place in the code. By its defaults the SDK adds what
        # came with the request and the local variables of every frame: the question, the
        # prompt, keys and the address of the client.
        data_collection={
            "user_info": False,
            "http_bodies": [],
            "http_headers": {"request": {"mode": "off"}},
            "cookies": {"mode": "off"},
            "url_query_params": {"mode": "off"},
            "stack_frame_variables": False,
            "database_query_data": False,
            "queues": False,
            "gen_ai": {"inputs": False, "outputs": False},
            "mcp": {"inputs": False, "outputs": False},
            "graphql": {"document": False, "variables": False},
        },
    )


def _index_available(settings: Settings) -> bool:
    if settings.rag_backend == "pgvector":
        return bool(settings.database_url)
    return (settings.rag_index_dir / "meta.json").is_file()


# -- middleware -----------------------------------------------------------------------
def _add_middleware(app: FastAPI, settings: Settings, metrics: Metrics) -> None:
    """Install the middleware, innermost first: CORS, the body cap, the request context."""
    if settings.cors_allow_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_allow_origins,
            # Auth is header-based (API keys), so cookies are never needed.
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
            expose_headers=[
                "X-Request-ID",
                "X-Process-Time-Ms",
                "Retry-After",
                # Set by the edge Worker and passed through with the origin's CORS headers.
                "X-Cache",
                "X-Served-By",
                "X-RateLimit-Limit",
                "X-RateLimit-Remaining",
                "X-RateLimit-Reset",
            ],
        )
    # Wraps ``receive``, so the cap applies before any handler reads or parses the
    # body (and so before authentication), but after the origin-secret check.
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)

    @app.middleware("http")
    async def request_context(request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        start = time.perf_counter()

        if settings.origin_shared_secret and request.url.path not in _OPEN_PATHS:
            supplied = request.headers.get("x-origin-secret", "")
            if not secrets_match(supplied, settings.origin_shared_secret):
                return JSONResponse(
                    {"detail": "Direct origin access is not allowed"},
                    status_code=403,
                    headers={"x-request-id": request_id, **_SECURITY_HEADERS},
                )

        def count(status: int) -> float:
            elapsed = time.perf_counter() - start
            route = getattr(request.scope.get("route"), "path", "unmatched")
            metrics.requests.labels(route=route, method=request.method, status=str(status)).inc()
            metrics.request_seconds.labels(route=route).observe(elapsed)
            return round(elapsed * 1000, 2)

        try:
            response = await call_next(request)
        except Exception:
            # Starlette answers 500 outside this middleware, so it is counted here.
            duration_ms = count(500)
            log.exception(
                "Unhandled request error",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "duration_ms": duration_ms,
                },
            )
            raise
        duration_ms = count(response.status_code)
        response.headers["x-request-id"] = request_id
        response.headers["x-process-time-ms"] = f"{duration_ms:.2f}"
        for name, value in _SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        log.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response


# -- error mapping --------------------------------------------------------------------
def _error(
    request: Request,
    status: int,
    message: str,
    err_type: str,
    headers: Mapping[str, str] | None = None,
    code: str | int | None = None,
) -> JSONResponse:
    """The OpenAI error shape on ``/v1/*``, FastAPI's ``{"detail": ...}`` elsewhere."""
    if request.url.path.startswith("/v1/"):
        body: dict[str, Any] = {
            "error": {"message": message, "type": err_type, "code": code or status}
        }
    else:
        body = {"detail": message}
    return JSONResponse(body, status_code=status, headers=headers)


def _error_type(status: int) -> str:
    if status >= 500:
        return "server_error"
    return {
        401: "authentication_error",
        403: "permission_error",
        404: "not_found",
        429: "rate_limit_error",
    }.get(status, "invalid_request_error")


def _jsonable_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    """The validation errors as JSON, without an input that JSON cannot repeat."""
    errors = jsonable_encoder(exc.errors())
    for error in errors:
        try:
            json.dumps(error.get("input"), ensure_ascii=False, allow_nan=False).encode()
        except ValueError:  # NaN, or half of a surrogate pair
            del error["input"]
    return errors


def _add_error_handlers(app: FastAPI, metrics: Metrics) -> None:
    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(
            request, exc.status_code, str(exc.detail), _error_type(exc.status_code), exc.headers
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        if request.url.path.startswith("/v1/"):
            first = exc.errors()[0] if exc.errors() else {}
            loc = ".".join(str(p) for p in first.get("loc", ()))
            message = f"{loc}: {first.get('msg', 'invalid request')}"
            return _error(request, 400, message, "invalid_request_error")
        return JSONResponse({"detail": _jsonable_errors(exc)}, status_code=422)

    @app.exception_handler(AdmissionRejected)
    async def admission_error(request: Request, exc: AdmissionRejected) -> JSONResponse:
        if isinstance(exc, CallerGoneError):
            # Nobody reads this response. The status is for the log and the metrics; 499
            # is the conventional "client closed request", as at the edge.
            return _error(request, 499, str(exc), "client_closed_request")
        status = 429 if isinstance(exc, QueueFullError) else 503
        return _error(
            request, status, str(exc), "overloaded", {"Retry-After": str(exc.retry_after_s)}
        )

    @app.exception_handler(ModelNotReadyError)
    async def not_ready_error(request: Request, exc: ModelNotReadyError) -> JSONResponse:
        return _error(request, 503, "Model not ready", "model_not_ready", {"Retry-After": "30"})

    @app.exception_handler(StoreUnavailableError)
    async def store_unavailable_error(request: Request, exc: StoreUnavailableError) -> JSONResponse:
        return _error(
            request, 503, str(exc), "store_unavailable", {"Retry-After": str(exc.retry_after_s)}
        )

    @app.exception_handler(PromptTooLongError)
    async def prompt_too_long_error(request: Request, exc: PromptTooLongError) -> JSONResponse:
        metrics.prompt_rejections.inc()
        return _error(
            request, 400, str(exc), "invalid_request_error", code="context_length_exceeded"
        )


# -- authentication -------------------------------------------------------------------
def _principal_dependency(authenticator: Authenticator, store: Store | None) -> RequirePrincipal:
    async def require_principal(
        request: Request,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        authorization: str | None = Header(default=None),
    ) -> Principal:
        key = extract_api_key(x_api_key, authorization)
        try:
            if store is None:  # static key only: no I/O, skip the threadpool hop
                principal = authenticator.authenticate(key)
            else:
                principal = await run_in_threadpool(authenticator.authenticate, key)
        except AuthError as exc:
            raise HTTPException(
                status_code=401, detail=str(exc), headers={"WWW-Authenticate": "Bearer"}
            ) from exc
        request.state.principal = principal
        return principal

    return require_principal


# -- what the two inference APIs share ------------------------------------------------
class _Disconnect:
    """Awaiting an instance returns once the client has disconnected.

    A server reports the disconnect once, and a request is watched twice: while it waits
    in the queue and while its answer is generated. So one task per request listens, and
    a watch that is cancelled in between cannot swallow the message.
    """

    def __init__(self, request: Request) -> None:
        self._request = request
        self._listener: asyncio.Task[None] | None = None

    async def _listen(self) -> None:
        # Waits on the connection's receive channel, as Starlette's streaming responses
        # do. ``request.is_disconnected()`` is not used: it polls without waiting, and
        # behind the request-context middleware that poll never sees the message.
        while (await self._request.receive())["type"] != "http.disconnect":
            pass

    async def __call__(self) -> None:
        if self._listener is None:
            self._listener = asyncio.create_task(self._listen())
        await asyncio.shield(self._listener)

    def close(self) -> None:
        """Stop listening before there is a response.

        Once the response has ended, the receive channel reports a disconnect itself, so
        the listener of a streamed answer ends without this. Closing it there would stop
        the watch that has to end an abandoned generation.
        """
        if self._listener is not None:
            self._listener.cancel()


async def _complete(
    service: AssistantService,
    request: Request,
    messages: Sequence[Message],
    params: GenerationParams,
    endpoint: str,
) -> GenerationResult:
    """Generate a whole answer. What went wrong in the engine stays in the log."""
    disconnect = _Disconnect(request)
    try:
        return await service.complete(messages, params, endpoint, client_gone=disconnect)
    except (AdmissionRejected, ModelNotReadyError, PromptTooLongError):
        raise  # these have handlers of their own
    except Exception as exc:
        log.exception("Generation failed", extra={"request_id": request.state.request_id})
        raise HTTPException(status_code=500, detail="Generation failed") from exc
    finally:
        disconnect.close()


async def _admit_stream(
    service: AssistantService, request: Request, background: BackgroundTasks
) -> tuple[Slot, _Disconnect]:
    """A slot for a streamed answer, and the disconnect watch that goes with it.

    Taken before the response starts, so that a refusal is a 429 or 503 and not an
    error event after a 200.
    """
    disconnect = _Disconnect(request)
    try:
        slot = await service.admit(disconnect)
    except BaseException:
        disconnect.close()
        raise
    background.add_task(slot.release)
    return slot, disconnect


def _sse(data: Any, event: str | None = None) -> str:
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {payload}\n\n"


# A stream has sent its headers before anyone knows how it ends, and the OpenAI format has
# no word for a timeout. This comment before the last event tells the edge that the answer
# may be cached; every SSE client skips it.
_SSE_COMPLETE = ": complete\n\n"


def _event_stream(events: AsyncIterator[str], background: BackgroundTasks) -> StreamingResponse:
    return StreamingResponse(
        events,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        background=background,
    )


def _usage(result: GenerationResult | StreamEvent) -> Usage:
    return Usage(
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_tokens=result.prompt_tokens + result.completion_tokens,
    )


def _usage_event(
    result: GenerationResult | StreamEvent,
    answer: str,
    *,
    request_id: str,
    endpoint: str,
    model_version: str,
    key_id: int | None,
    question: str,
    started: float,
) -> UsageEvent:
    """The usage record of an answer that is complete now."""
    return UsageEvent(
        request_id=request_id,
        endpoint=endpoint,
        status_code=200,
        latency_ms=(time.perf_counter() - started) * 1000,
        model_version=model_version,
        key_id=key_id,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        finish_reason=result.finish_reason,
        question=question,
        answer=answer,
    )


def _is_unfinished(reason: str | None) -> bool:
    """Whether an answer was cut off by something other than its token limit.

    How far a generation gets within its time limit depends on the load, so the next
    request may well get the whole answer. Such an answer must stay out of every cache.
    """
    return reason in ("timeout", "cancelled")


def _mark_unfinished(response: Response, reason: str) -> None:
    if _is_unfinished(reason):
        response.headers["Cache-Control"] = "no-store"


# -- probes and metrics ---------------------------------------------------------------
def _ops_routes(service: AssistantService, authenticator: Authenticator) -> APIRouter:
    settings, engine = service.settings, service.engine
    router = APIRouter(tags=["ops"])

    def _health(status: str) -> HealthResponse:
        return HealthResponse(
            status=status,
            model_loaded=engine.is_loaded,
            uses_adapter=engine.uses_adapter,
            backend=engine.backend,
            model_version=settings.model_version,
            load_state=engine.load_state,
            access="public" if settings.public_demo or not authenticator.enabled else "key",
        )

    @router.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Liveness probe: the process is up. Never loads the model."""
        return _health("ok")

    @router.get(
        "/ready", response_model=HealthResponse, responses={503: {"description": "Not ready"}}
    )
    def ready() -> HealthResponse:
        """Readiness probe: 200 once the model is loaded; starts loading if idle.

        Non-blocking, so platform probes never time out while weights download. Without a
        model, the service is ready when it has the documentation to search.
        """
        if settings.engine_backend == "none":
            if service.retriever is None:
                raise HTTPException(status_code=503, detail="The documentation index is missing")
            return _health("ready")
        if engine.is_loaded:
            return _health("ready")
        engine.start_background_load()
        # The load error itself is logged server-side, never returned to clients.
        raise HTTPException(status_code=503, detail=f"Model not ready: {engine.load_state}")

    @router.get("/metrics", include_in_schema=False)
    def metrics_endpoint(authorization: str | None = Header(default=None)) -> Response:
        if not settings.enable_metrics:
            raise HTTPException(status_code=404, detail="Not Found")
        if settings.metrics_token:
            token = extract_api_key(None, authorization) or ""
            if not secrets_match(token, settings.metrics_token):
                raise HTTPException(status_code=401, detail="Invalid metrics token")
        body, content_type = service.metrics.render()
        return Response(content=body, media_type=content_type)

    return router


# -- native API -----------------------------------------------------------------------
def _sources(passages: Mapping[int, Passage]) -> list[Source]:
    return [
        Source(number=number, url=p.url, heading=p.heading, score=round(p.score, 4))
        for number, p in passages.items()
    ]


def _api_check(check: AnswerCheck | None) -> ApiCheck | None:
    return None if check is None else ApiCheck.model_validate(asdict(check))


def _native_routes(service: AssistantService, require_principal: RequirePrincipal) -> APIRouter:
    settings, engine = service.settings, service.engine
    router = APIRouter(tags=["inference"])

    @router.post(
        "/generate",
        response_model=GenerateResponse,
        responses={
            200: {
                "content": {"text/event-stream": {}},
                "description": "JSON, or SSE if stream=true",
            },
            401: {"description": "Missing or invalid API key"},
            429: {"description": "Queue full; see Retry-After"},
            503: {"description": "Model not ready or queue timeout"},
        },
    )
    async def generate(
        payload: GenerateRequest,
        request: Request,
        response: Response,
        background: BackgroundTasks,
        principal: Principal = Depends(require_principal),
    ) -> GenerateResponse | StreamingResponse:
        """Answer a FastAPI question."""
        request_id = request.state.request_id
        usage_event = partial(
            _usage_event,
            request_id=request_id,
            endpoint="/generate",
            model_version=settings.model_version,
            key_id=principal.key_id,
            question=payload.question,
            started=time.perf_counter(),
        )
        params = service.params(payload.max_new_tokens, payload.temperature, payload.top_p)
        off_topic = await service.is_off_topic([payload.question])
        retrieved = (
            [] if off_topic else await service.retrieve(payload.question, payload.use_retrieval)
        )
        context, passages = service.context(retrieved)
        messages = build_messages(payload.question, context)
        if not off_topic:
            params = await service.fit(messages, params)

        if payload.stream:
            if off_topic:
                stream = service.decline()
            else:
                slot, disconnect = await _admit_stream(service, request, background)
                stream = service.stream(messages, params, slot, "/generate", disconnect)

            async def events() -> AsyncIterator[str]:
                parts: list[str] = []
                final: StreamEvent | None = None
                try:
                    async for event in stream:
                        if event.delta:
                            parts.append(event.delta)
                            yield _sse({"delta": event.delta}, event="token")
                        if event.is_final:
                            final = event
                    # The slot is free by now, and the usage record is written after the
                    # response, so neither a slow client nor a slow database delays the
                    # next request. A client that leaves from here on is still counted.
                    if final is not None:
                        background.add_task(
                            service.record_usage, usage_event(final, "".join(parts))
                        )
                        check = _api_check(await service.check("".join(parts), final.finish_reason))
                        if not _is_unfinished(final.finish_reason):
                            yield _SSE_COMPLETE
                        yield _sse(
                            {
                                "finish_reason": final.finish_reason,
                                "usage": _usage(final).model_dump(),
                                "sources": [s.model_dump() for s in _sources(passages)],
                                "api_check": check.model_dump() if check else None,
                                "request_id": request_id,
                                "model_version": settings.model_version,
                            },
                            event="done",
                        )
                except Exception as exc:
                    log.exception("Streaming generation failed", extra={"request_id": request_id})
                    if isinstance(exc, ModelNotReadyError):
                        message = "Model not ready"
                    elif isinstance(exc, PromptTooLongError):
                        message = _PROMPT_TOO_LONG_IN_STREAM
                    else:
                        message = "Generation failed"
                    yield _sse({"message": message}, event="error")

            return _event_stream(events(), background)

        if off_topic:
            result = GenerationResult(REPLY)
        else:
            result = await _complete(service, request, messages, params, "/generate")
        background.add_task(service.record_usage, usage_event(result, result.text))
        _mark_unfinished(response, result.finish_reason)
        return GenerateResponse(
            question=payload.question,
            answer=result.text,
            model=engine.model_id,
            model_version=settings.model_version,
            uses_adapter=engine.uses_adapter,
            finish_reason=result.finish_reason,
            usage=_usage(result),
            sources=_sources(passages),
            api_check=_api_check(await service.check(result.text, result.finish_reason)),
            request_id=request_id,
        )

    return router


# -- OpenAI-compatible API ------------------------------------------------------------
def _openai_finish(reason: str) -> Literal["stop", "length"]:
    return "length" if reason in ("length", "timeout", "cancelled") else "stop"


def _openai_routes(service: AssistantService, require_principal: RequirePrincipal) -> APIRouter:
    settings = service.settings
    router = APIRouter(prefix="/v1", tags=["openai-compatible"])

    @router.get("/models", response_model=ModelList)
    async def list_models(principal: Principal = Depends(require_principal)) -> ModelList:
        return ModelList(data=[ModelCard(id=PUBLIC_MODEL_ID)])

    @router.post(
        "/chat/completions",
        response_model=ChatCompletionResponse,
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    async def chat_completions(
        payload: ChatCompletionRequest,
        request: Request,
        response: Response,
        background: BackgroundTasks,
        principal: Principal = Depends(require_principal),
    ) -> ChatCompletionResponse | StreamingResponse:
        """OpenAI Chat Completions compatible endpoint (supports ``stream``)."""
        request_id = request.state.request_id
        started = time.perf_counter()
        raw = [m.model_dump() for m in payload.messages]
        last_user = next((m["content"] for m in reversed(raw) if m["role"] == "user"), "")
        if len(last_user) > settings.max_input_chars:
            raise HTTPException(
                status_code=400,
                detail=f"The message is too long (at most {settings.max_input_chars:,} characters)",
            )
        usage_event = partial(
            _usage_event,
            request_id=request_id,
            endpoint="/v1/chat/completions",
            model_version=settings.model_version,
            key_id=principal.key_id,
            question=last_user,
            started=started,
        )
        asked = [m["content"] for m in raw if m["role"] == "user"]
        off_topic = await service.is_off_topic(asked[-settings.max_chat_turns :])
        retrieved = await service.retrieve(last_user) if last_user and not off_topic else []
        context, _ = service.context(retrieved)
        try:
            messages = normalize_chat(
                raw,
                max_turns=settings.max_chat_turns,
                max_chars=settings.max_input_chars,
                context=context,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail="The conversation must end with a user message"
            ) from exc
        params = service.params(
            payload.max_completion_tokens or payload.max_tokens,
            payload.temperature,
            payload.top_p,
            payload.stop or (),
            payload.seed,
        )
        if not off_topic:
            messages, params = await service.fit_chat(messages, params)
        completion_id = f"{COMPLETION_ID_PREFIX}{request_id}"
        created = int(time.time())

        if payload.stream:
            if off_topic:
                stream = service.decline()
            else:
                slot, disconnect = await _admit_stream(service, request, background)
                stream = service.stream(messages, params, slot, "/v1/chat/completions", disconnect)

            with_usage = payload.stream_options is not None and payload.stream_options.include_usage

            def raw_chunk(
                choices: list[dict[str, Any]],
                usage: Usage | None = None,
                check: ApiCheck | None = None,
            ) -> str:
                body: dict[str, Any] = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": PUBLIC_MODEL_ID,
                    "choices": choices,
                }
                if with_usage:
                    body["usage"] = usage.model_dump() if usage else None
                if check is not None:
                    body["api_check"] = check.model_dump()
                return _sse(body)

            def chunk(
                delta: dict[str, str], finish: str | None = None, check: ApiCheck | None = None
            ) -> str:
                choice = {"index": 0, "delta": delta, "finish_reason": finish}
                return raw_chunk([choice], check=check)

            async def events() -> AsyncIterator[str]:
                parts: list[str] = []
                final: StreamEvent | None = None
                yield chunk({"role": "assistant"})
                try:
                    async for event in stream:
                        if event.delta:
                            parts.append(event.delta)
                            yield chunk({"content": event.delta})
                        if event.is_final:
                            final = event
                    # As in /generate: the slot is free, and the record comes last.
                    if final is not None:
                        background.add_task(
                            service.record_usage, usage_event(final, "".join(parts))
                        )
                        check = _api_check(await service.check("".join(parts), final.finish_reason))
                        yield chunk({}, _openai_finish(final.finish_reason or "stop"), check)
                        if with_usage:
                            yield raw_chunk([], _usage(final))
                        if not _is_unfinished(final.finish_reason):
                            yield _SSE_COMPLETE
                except PromptTooLongError:
                    yield _sse(
                        {
                            "error": {
                                "message": _PROMPT_TOO_LONG_IN_STREAM,
                                "type": "invalid_request_error",
                                "code": "context_length_exceeded",
                            }
                        }
                    )
                except Exception:
                    log.exception("Streaming generation failed", extra={"request_id": request_id})
                    yield _sse({"error": {"message": "Generation failed", "type": "server_error"}})
                yield _sse("[DONE]")

            return _event_stream(events(), background)

        if off_topic:
            result = GenerationResult(REPLY)
        else:
            result = await _complete(service, request, messages, params, "/v1/chat/completions")
        background.add_task(service.record_usage, usage_event(result, result.text))
        _mark_unfinished(response, result.finish_reason)
        return ChatCompletionResponse(
            id=completion_id,
            created=created,
            model=PUBLIC_MODEL_ID,
            choices=[
                ChatChoice(
                    message=ChatChoiceMessage(content=result.text),
                    finish_reason=_openai_finish(result.finish_reason),
                )
            ],
            usage=_usage(result),
            api_check=_api_check(await service.check(result.text, result.finish_reason)),
        )

    @router.post("/feedback", response_model=FeedbackResponse)
    async def feedback(
        payload: FeedbackRequest, principal: Principal = Depends(require_principal)
    ) -> FeedbackResponse:
        """Rate an answer by its request id."""
        record = Feedback(
            request_id=payload.request_id,
            rating=payload.rating,
            key_id=principal.key_id,
            comment=payload.comment,
        )
        try:
            await run_in_threadpool(service.record_feedback, record)
        except UnknownAnswerError as exc:
            raise HTTPException(status_code=404, detail="No answer has this request_id") from exc
        return FeedbackResponse()

    return router


app: FastAPI  # ``fastapi_assistant.api:app``, built on first access below


def __getattr__(name: str) -> Any:
    # ``fastapi_assistant.api:app`` for ASGI servers, built lazily so importing this
    # module (e.g. in tests) never constructs an engine from the environment.
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
