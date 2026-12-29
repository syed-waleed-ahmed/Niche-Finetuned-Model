"""Request orchestration: retrieval -> admission -> generation -> accounting.

Routes stay thin and declarative; everything that touches the model, the queue,
metrics, or persistence lives here so the native and OpenAI-compatible APIs share
one code path.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence

from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from .admission import (
    AdmissionController,
    AdmissionRejected,
    CallerGoneError,
    QueueFullError,
    QueueTimeoutError,
    Slot,
    WaitTooLongError,
)
from .answer_check import AnswerCheck, check_answer
from .config import Settings
from .engines.base import (
    Engine,
    GenerationParams,
    GenerationResult,
    Message,
    PromptTooLongError,
    StreamEvent,
)
from .metrics import Metrics
from .prompts import without_oldest_turn
from .retrieval import Passage, Retriever, format_context
from .scope import REPLY, is_off_topic
from .storage import Feedback, Store, StoreUnavailableError, UsageEvent

log = logging.getLogger(__name__)


# After a streaming caller disconnects, how long the consumer of the stream gets to end
# it by itself before the watch stops the engine and releases the slot.
DISCONNECT_GRACE_S = 1.0

# Retry-After for a rating that could not be stored.
FEEDBACK_RETRY_S = 10

# How many of its latest answers an instance knows without asking the database.
RECENT_ANSWERS = 1000


class UnknownAnswerError(LookupError):
    """A rating for a request id that no answer has (HTTP 404)."""


# Returns once the caller has disconnected.
ClientGone = Callable[[], Awaitable[None]]


async def _disconnected(client_gone: ClientGone) -> bool:
    """Wait until the caller has left. False when that cannot be watched any more.

    The generation then runs to its normal end.
    """
    try:
        await client_gone()
    except Exception:
        log.debug("Disconnect watch failed; the generation will not be cancelled", exc_info=True)
        return False
    return True


async def _cancel_on_disconnect(client_gone: ClientGone, cancel: threading.Event) -> None:
    if await _disconnected(client_gone):
        cancel.set()


def _give_back(admission: asyncio.Task[Slot]) -> None:
    """Free the slot that a request got although it does not want it any more."""
    if not admission.cancelled() and admission.exception() is None:
        admission.result().release()


def _rejection_reason(exc: AdmissionRejected) -> str:
    """The ``reason`` label of the rejection metric."""
    if isinstance(exc, WaitTooLongError):
        return "wait_too_long"
    if isinstance(exc, QueueFullError):
        return "queue_full"
    return "queue_timeout" if isinstance(exc, QueueTimeoutError) else "caller_gone"


def _close_when_idle(gen) -> None:
    """Close the engine's generator, waiting while a worker thread is still inside it.

    Closing runs the engine's own clean-up (llama.cpp releases its lock there). A
    generator cannot be closed while it is executing, which is the case for as long as
    the thread pool is producing the next token.
    """
    while True:
        try:
            gen.close()
            return
        except ValueError:  # "generator already executing"
            time.sleep(0.01)
        except Exception:  # pragma: no cover - best effort cleanup
            log.debug("Error while closing generation stream", exc_info=True)
            return


class AssistantService:
    def __init__(
        self,
        settings: Settings,
        engine: Engine,
        admission: AdmissionController,
        metrics: Metrics,
        store: Store | None = None,
        retriever: Retriever | None = None,
    ) -> None:
        self.settings = settings
        self.engine = engine
        self.admission = admission
        self.metrics = metrics
        self.store = store
        self.retriever = retriever
        # Disconnect watches of streams whose consumer may have abandoned them.
        self._watchers: set[asyncio.Task[None]] = set()
        # Usage is written after the response, so a quick rating can arrive before it.
        self._recent_answers: deque[str] = deque(maxlen=RECENT_ANSWERS)
        metrics.queue_depth.set_function(lambda: admission.waiting)
        metrics.inflight.set_function(lambda: admission.inflight)
        metrics.model_loaded.set_function(lambda: 1.0 if engine.is_loaded else 0.0)
        metrics.build_info.info(
            {
                "backend": engine.backend,
                "model": engine.model_id,
                "model_version": settings.model_version,
            }
        )

    # -- inputs ----------------------------------------------------------------
    def params(
        self,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: Sequence[str] = (),
        seed: int | None = None,
    ) -> GenerationParams:
        s = self.settings
        return GenerationParams(
            max_new_tokens=min(max_new_tokens or s.model_max_new_tokens, s.max_new_tokens_limit),
            temperature=s.model_temperature if temperature is None else temperature,
            top_p=top_p or s.model_top_p,
            repetition_penalty=s.model_repetition_penalty,
            timeout_s=s.generation_timeout_s,
            stop=tuple(stop),
            seed=seed,
        )

    async def retrieve(self, query: str, enabled: bool | None = None) -> list[Passage]:
        """Fetch supporting documentation. Failures degrade to no context."""
        use = self.settings.rag_enabled if enabled is None else enabled
        if not use or self.retriever is None:
            return []
        started = time.perf_counter()
        try:
            return await run_in_threadpool(self.retriever.retrieve, query, self.settings.rag_top_k)
        except Exception:
            log.exception("Retrieval failed; answering without context")
            return []
        finally:
            self.metrics.retrieval_seconds.observe(time.perf_counter() - started)

    def context(self, passages: list[Passage]) -> tuple[str | None, dict[int, Passage]]:
        """The prompt's context block, and the passages in it by their number there."""
        if not passages:
            return None, {}
        return format_context(passages, self.settings.rag_max_context_chars)

    # -- questions about something else ---------------------------------------------
    async def is_off_topic(self, questions: Sequence[str]) -> bool:
        """Whether to decline instead of asking the model. In doubt a question is answered."""
        below = self.settings.off_topic_below
        if self.retriever is None or not below:
            return False
        try:
            found = await run_in_threadpool(
                is_off_topic, questions, self.retriever.closeness, below
            )
        except Exception:
            log.exception("Could not tell whether the question is about FastAPI; answering it")
            return False
        if found:
            self.metrics.declined.inc()
        return found

    async def decline(self) -> AsyncIterator[StreamEvent]:
        """The fixed reply, as a stream like :meth:`stream`. It needs no slot."""
        yield StreamEvent(delta=REPLY)
        yield StreamEvent(finish_reason="stop")

    # -- context budget ---------------------------------------------------------
    async def fit(self, messages: Sequence[Message], params: GenerationParams) -> GenerationParams:
        """Reject a prompt that cannot fit the context window; clamp the answer budget.

        Runs before admission, so an oversized prompt never takes a queue slot and a
        streaming client gets a 400 instead of an error event after a 200.
        """
        return await run_in_threadpool(self.engine.fit, messages, params)

    async def fit_chat(
        self, messages: list[Message], params: GenerationParams
    ) -> tuple[list[Message], GenerationParams]:
        """:meth:`fit` for a conversation, which goes on without its oldest turns if need be."""
        while True:
            try:
                return messages, await self.fit(messages, params)
            except PromptTooLongError:
                shorter = without_oldest_turn(messages)
                if len(shorter) == len(messages):
                    raise
                messages = shorter

    # -- admission ---------------------------------------------------------------
    async def admit(self, client_gone: ClientGone | None = None) -> Slot:
        """Wait for a slot. A caller that disconnects meanwhile leaves the queue."""
        started = time.perf_counter()
        try:
            if client_gone is None or not self.admission.busy:
                slot = await self.admission.acquire()
            else:
                slot = await self._acquire_unless_gone(client_gone)
        except AdmissionRejected as exc:
            self.metrics.rejections.labels(reason=_rejection_reason(exc)).inc()
            raise
        self.metrics.queue_wait_seconds.observe(time.perf_counter() - started)
        return slot

    async def _acquire_unless_gone(self, client_gone: ClientGone) -> Slot:
        admission = asyncio.create_task(self.admission.acquire())
        gone = asyncio.create_task(_disconnected(client_gone))
        try:
            await asyncio.wait({admission, gone}, return_when=asyncio.FIRST_COMPLETED)
            if gone.done() and gone.result():
                raise CallerGoneError("The client closed the connection", 1)
            return await admission
        except BaseException:
            admission.cancel()
            admission.add_done_callback(_give_back)
            raise
        finally:
            gone.cancel()

    # -- generation --------------------------------------------------------------
    def _observe(
        self,
        result_tokens: int,
        prompt_tokens: int,
        finish: str,
        seconds: float,
        endpoint: str,
        stream: bool,
    ) -> None:
        m = self.metrics
        m.generation_seconds.labels(endpoint=endpoint, stream=str(stream).lower()).observe(seconds)
        m.prompt_tokens.inc(prompt_tokens)
        m.completion_tokens.inc(result_tokens)
        m.finish_reasons.labels(reason=finish).inc()
        if seconds > 0 and result_tokens > 0:
            m.tokens_per_second.observe(result_tokens / seconds)

    async def complete(
        self,
        messages: Sequence[Message],
        params: GenerationParams,
        endpoint: str,
        client_gone: ClientGone | None = None,
    ) -> GenerationResult:
        """Generate a whole answer while holding a slot; always releases it.

        ``client_gone`` is awaited while the request waits and while the engine runs,
        and must return only when the caller has disconnected. The request then leaves
        the queue, or the engine is told to stop, so an abandoned request does not hold
        the slot until the generation timeout, and the result has
        ``finish_reason="cancelled"``.
        """
        slot = await self.admit(client_gone)
        cancel = threading.Event()
        watcher = (
            asyncio.create_task(_cancel_on_disconnect(client_gone, cancel))
            if client_gone is not None
            else None
        )
        started = time.perf_counter()
        try:
            result = await run_in_threadpool(self.engine.generate, messages, params, cancel)
        except Exception:
            self.metrics.generation_errors.inc()
            raise
        finally:
            if watcher is not None:
                watcher.cancel()
            slot.release()
        self._observe(
            result.completion_tokens,
            result.prompt_tokens,
            result.finish_reason,
            time.perf_counter() - started,
            endpoint,
            stream=False,
        )
        return result

    async def stream(
        self,
        messages: Sequence[Message],
        params: GenerationParams,
        slot: Slot,
        endpoint: str,
        client_gone: ClientGone | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Yield stream events while holding ``slot``; always releases it.

        ``client_gone`` is awaited while the engine runs and must return only when the
        caller has disconnected. The response layer cannot be relied on to end the
        generation then. Depending on the server it either keeps consuming this
        stream (the engine must be told to stop), or it stops consuming without
        closing it (nothing would run the clean-up below, and the slot and the
        engine's lock would stay held). The watch covers both: it sets ``cancel``, and
        if this generator has still not finished after ``DISCONNECT_GRACE_S``, it
        closes the engine's generator and releases the slot itself.
        """
        cancel = threading.Event()
        gen = self.engine.stream(messages, params, cancel)
        started = time.perf_counter()
        first_token = True
        observed = False
        stopped = False

        def stop() -> None:
            """Stop the engine and free the slot. Safe to call more than once."""
            nonlocal stopped
            if stopped:
                return
            stopped = True
            cancel.set()
            threading.Thread(target=_close_when_idle, args=(gen,), daemon=True).start()
            slot.release()

        async def watch() -> None:
            assert client_gone is not None
            if not await _disconnected(client_gone):
                return
            cancel.set()
            # A consumer that is still iterating ends the stream itself within a token.
            await asyncio.sleep(DISCONNECT_GRACE_S)
            if not stopped:
                if not observed:
                    self.metrics.finish_reasons.labels(reason="cancelled").inc()
                stop()

        watcher: asyncio.Task[None] | None = None
        if client_gone is not None:
            # The task outlives this generator when the consumer abandons it, so the
            # service keeps the reference that stops it from being garbage collected.
            watcher = asyncio.create_task(watch())
            self._watchers.add(watcher)
            watcher.add_done_callback(self._watchers.discard)
        try:
            async for event in iterate_in_threadpool(gen):
                if first_token and event.delta:
                    first_token = False
                    self.metrics.time_to_first_token_seconds.labels(endpoint=endpoint).observe(
                        time.perf_counter() - started
                    )
                if event.is_final:
                    observed = True
                    self._observe(
                        event.completion_tokens,
                        event.prompt_tokens,
                        event.finish_reason or "stop",
                        time.perf_counter() - started,
                        endpoint,
                        stream=True,
                    )
                yield event
        except Exception:
            self.metrics.generation_errors.inc()
            raise
        finally:
            if watcher is not None:
                watcher.cancel()
            stop()

    # -- checking ----------------------------------------------------------------
    async def check(self, answer: str, finish: str | None) -> AnswerCheck | None:
        """What is certainly wrong in the code of a complete answer. A failure is only logged."""
        if not self.settings.answer_check or finish == "cancelled":
            return None
        try:
            found = await run_in_threadpool(check_answer, answer)
        except Exception:
            log.exception("The answer could not be checked")
            self.metrics.answer_checks.labels(result="failed").inc()
            return None
        if found is None:
            result = "no_code"
        else:
            result = "problems" if found.problems else "nothing_found"
            for problem in found.problems:
                self.metrics.answer_problems.labels(kind=problem.kind).inc()
        self.metrics.answer_checks.labels(result=result).inc()
        return found

    # -- accounting --------------------------------------------------------------
    def record_usage(self, event: UsageEvent) -> None:
        """Persist a usage event (blocking; run as a background task)."""
        self._recent_answers.append(event.request_id)
        if self.store is None:
            return
        if not self.settings.store_transcripts:
            event.question = None
            event.answer = None
        try:
            self.store.record_usage(event)
        except Exception:
            log.exception("Failed to record usage", extra={"request_id": event.request_id})

    def record_feedback(self, feedback: Feedback) -> None:
        """Persist a rating (blocking).

        Raises:
            UnknownAnswerError: no answer has this request id, so there is nothing to rate.
            StoreUnavailableError: the database did not take it. Unlike a usage event, a
                rating is what the caller asked to have stored, so it is told.
        """
        if self.store is None:
            # Without a database the rating is only logged. The comment is free text a
            # user typed, so only its length goes to the logs.
            log.info(
                "feedback rating=%s comment_chars=%d",
                feedback.rating,
                len(feedback.comment or ""),
                extra={"request_id": feedback.request_id},
            )
            return
        try:
            known = feedback.request_id in self._recent_answers or self.store.has_answer(
                feedback.request_id
            )
            if known:
                self.store.record_feedback(feedback)
        except Exception as exc:
            log.exception("Failed to record feedback", extra={"request_id": feedback.request_id})
            raise StoreUnavailableError(
                "The rating could not be stored right now", FEEDBACK_RETRY_S
            ) from exc
        if not known:
            raise UnknownAnswerError(feedback.request_id)
