"""The llama.cpp engine, with a stand-in for the library."""

from __future__ import annotations

import threading

import pytest

from fastapi_assistant.config import Settings
from fastapi_assistant.engines import llamacpp_engine
from fastapi_assistant.engines.base import GenerationParams, PromptTooLongError, StopFilter
from fastapi_assistant.engines.llamacpp_engine import LlamaCppEngine, _context_errors
from fastapi_assistant.prompts import STOP_SEQUENCES


class _FakeLlama:
    """Stands in for llama_cpp.Llama: records the call, streams two chunks."""

    n_tokens = 12

    def __init__(self):
        self.kwargs = {}

    def create_chat_completion(self, **kwargs):
        self.kwargs = kwargs
        yield {"choices": [{"delta": {"content": "Use status_code=201."}}]}
        yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}


def test_llamacpp_stops_at_the_template_role_markers(monkeypatch):
    # A fine-tuned model sometimes skips end-of-sequence and writes an invented next
    # turn; the engine must ask llama.cpp to stop at the role markers of both the
    # ChatML (Qwen) and Zephyr-style (TinyLlama) templates.
    engine = LlamaCppEngine(Settings(_env_file=None, engine_backend="llamacpp"))
    fake = _FakeLlama()
    monkeypatch.setattr(engine, "_load_impl", lambda: setattr(engine, "_llm", fake))
    events = list(engine.stream([{"role": "user", "content": "q"}], GenerationParams()))
    assert "".join(e.delta for e in events) == "Use status_code=201."
    assert fake.kwargs["stop"] == [
        "<|im_end|>",
        "<|im_start|>",
        "<|user|>",
        "<|system|>",
        "<|assistant|>",
    ]
    assert events[-1].finish_reason == "stop"


def test_the_callers_stop_sequences_and_seed_are_passed_on(monkeypatch):
    fake = _FakeLlama()
    engine = LlamaCppEngine(Settings(_env_file=None, engine_backend="llamacpp"))
    monkeypatch.setattr(engine, "_load_impl", lambda: setattr(engine, "_llm", fake))
    question = [{"role": "user", "content": "q"}]
    list(engine.stream(question, GenerationParams(stop=("END",), seed=2**40 + 5)))
    assert fake.kwargs["stop"] == [*STOP_SEQUENCES, "END"]
    assert 0 <= fake.kwargs["seed"] < 2**32 - 1
    list(engine.stream(question, GenerationParams()))
    assert fake.kwargs["seed"] is None


@pytest.mark.parametrize(
    ("chunks", "sent"),
    [
        (["one ", "END two"], "one "),
        (["one E", "N", "D two"], "one "),  # split across chunks
        (["one E", "N", "ough"], "one ENough"),  # it only looked like one
        (["one EN"], "one EN"),  # the text ends while it is held back
        (["a##b", "END"], "a"),  # the first one in the text counts
    ],
)
def test_stop_filter(chunks, sent):
    stop_filter = StopFilter(["END", "##"])
    out = ""
    for chunk in chunks:
        text, stopped = stop_filter.feed(chunk)
        out += text
        assert "EN" not in text or "ENough" in text  # nothing is sent and then taken back
        if stopped:
            break
    assert out + stop_filter.flush() == sent


def test_llamacpp_context_overflow_is_translated():
    def chunks():
        yield {"choices": [{}]}
        raise ValueError("Requested tokens (2300) exceed context window of 2048")

    gen = _context_errors(chunks(), 2048)
    next(gen)
    with pytest.raises(PromptTooLongError) as info:
        next(gen)
    assert (info.value.prompt_tokens, info.value.context_window) == (2300, 2048)


def test_llamacpp_other_value_errors_pass_through():
    def chunks():
        raise ValueError("something else")
        yield  # pragma: no cover

    with pytest.raises(ValueError, match="something else"):
        list(_context_errors(chunks(), 2048))


class _EndlessLlama:
    """Generates until it is stopped, and notices if it is freed while it does."""

    n_tokens = 0

    def __init__(self) -> None:
        self.generating = threading.Event()
        self.closed = False
        self.freed_in_use = False

    def create_chat_completion(self, **kwargs):
        try:
            while True:
                self.generating.set()
                self.freed_in_use |= self.closed
                yield {"choices": [{"delta": {"content": "x"}}]}
        finally:
            self.generating.clear()

    def close(self) -> None:
        self.freed_in_use |= self.generating.is_set()
        self.closed = True


def _engine_with(fake, monkeypatch) -> LlamaCppEngine:
    engine = LlamaCppEngine(Settings(_env_file=None, engine_backend="llamacpp"))
    monkeypatch.setattr(engine, "_load_impl", lambda: setattr(engine, "_llm", fake))
    return engine


def test_closing_waits_for_the_running_generation_to_stop(monkeypatch):
    fake = _EndlessLlama()
    engine = _engine_with(fake, monkeypatch)
    results = []
    question = [{"role": "user", "content": "q"}]
    run = threading.Thread(
        target=lambda: results.append(engine.generate(question, GenerationParams())),
        daemon=True,  # a failure must not keep the test run alive
    )
    run.start()
    assert fake.generating.wait(5)
    engine.close()
    run.join(5)
    assert not run.is_alive()
    assert results[0].finish_reason == "cancelled"
    assert fake.closed and not fake.freed_in_use


def test_closing_leaves_a_generation_that_does_not_stop_alone(monkeypatch):
    fake = _EndlessLlama()
    engine = _engine_with(fake, monkeypatch)
    monkeypatch.setattr(llamacpp_engine, "CLOSE_TIMEOUT_S", 0.05)
    stream = engine.stream([{"role": "user", "content": "q"}], GenerationParams())
    next(stream)  # holds the lock from here on, as inside a long prompt
    engine.close()
    assert not fake.closed
    stream.close()
    engine.close()
    assert fake.closed and not fake.freed_in_use
