"""The llama.cpp engine, with a stand-in for the library."""

from __future__ import annotations

import pytest

from fastapi_assistant.config import Settings
from fastapi_assistant.engines.base import GenerationParams, PromptTooLongError
from fastapi_assistant.engines.llamacpp_engine import LlamaCppEngine, _context_errors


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
