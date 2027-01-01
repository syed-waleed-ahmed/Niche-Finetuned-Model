"""Inference backends behind one :class:`Engine` contract."""

from __future__ import annotations

from ..config import Settings
from .base import (
    BaseEngine,
    Engine,
    GenerationParams,
    GenerationResult,
    Message,
    ModelNotReadyError,
    StreamEvent,
)

__all__ = [
    "BaseEngine",
    "Engine",
    "GenerationParams",
    "GenerationResult",
    "Message",
    "ModelNotReadyError",
    "StreamEvent",
    "create_engine",
]


class NoEngine(BaseEngine):
    """In a service that has no model. Nothing that would ask it has a route there."""

    backend = "none"

    def __init__(self) -> None:
        super().__init__("none")

    def start_background_load(self) -> None:
        """There is nothing to load."""


def create_engine(settings: Settings) -> Engine:
    """Build the engine selected by ``ENGINE_BACKEND``.

    Backends are imported lazily so that, for example, the llama.cpp image does
    not need torch installed.
    """
    if settings.engine_backend == "llamacpp":
        from .llamacpp_engine import LlamaCppEngine

        return LlamaCppEngine(settings)
    if settings.engine_backend == "remote":
        from .remote_engine import RemoteEngine

        return RemoteEngine(settings)
    if settings.engine_backend == "none":
        return NoEngine()
    from .transformers_engine import TransformersEngine

    return TransformersEngine(settings)
