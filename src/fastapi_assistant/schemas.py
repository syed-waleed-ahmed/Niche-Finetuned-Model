"""Pydantic request/response models for the HTTP API.

These form the public contract of the service and drive automatic validation and
OpenAPI documentation. ``/generate`` is the native API; ``/v1/*`` mirrors the
OpenAI Chat Completions API so existing SDKs and tools work unchanged.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    WithJsonSchema,
    field_validator,
)

# The id of a chat completion is this and the id of its request.
COMPLETION_ID_PREFIX = "chatcmpl-"


class _Model(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


# -- native API ---------------------------------------------------------------
class GenerateRequest(_Model):
    """Input payload for POST /generate."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="A FastAPI-related question.",
        examples=["How do I define a POST endpoint in FastAPI?"],
    )
    max_new_tokens: int | None = Field(
        default=None,
        ge=1,
        le=1024,
        description=(
            "Override the server default for maximum generated tokens. The server may allow "
            "fewer (MAX_NEW_TOKENS_LIMIT)."
        ),
    )
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description=("Sampling temperature. 0, the default, disables sampling (greedy decoding)."),
    )
    top_p: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description="Nucleus sampling probability mass.",
    )
    stream: bool = Field(
        default=False,
        description="Stream the answer as Server-Sent Events (event: token / done / error).",
    )
    use_retrieval: bool | None = Field(
        default=None,
        description="Ground the answer in retrieved documentation (defaults to RAG_ENABLED).",
    )


class Usage(_Model):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class Source(_Model):
    number: int = Field(description="The passage's number in the prompt, as in `[1]`.")
    url: str
    heading: str
    score: float


class ApiProblem(_Model):
    kind: str = Field(
        description=(
            "unknown_name, unknown_argument, unknown_attribute, wrong_call, missing_import or "
            "invalid_code. More may be added."
        )
    )
    message: str = Field(examples=["FastAPI() has no argument 'max_request_size'"])
    similar: list[str] = Field(
        default_factory=list, description="Names that do exist, the most alike first."
    )
    fix: str | None = Field(
        default=None, description="The right import, where only one can be meant."
    )


class ApiCheck(_Model):
    """What a check of the code against the installed libraries found, without running it.

    An empty list does not mean that the answer is right.
    """

    fastapi_version: str = Field(description="The version the code was compared with.")
    problems: list[ApiProblem]


class GenerateResponse(_Model):
    """Response payload for POST /generate."""

    question: str
    answer: str
    model: str = Field(description="Model identifier used for generation.")
    model_version: str = Field(description="Deployed release label.")
    uses_adapter: bool = Field(
        description="Whether fine-tuned weights (LoRA adapter or merged GGUF) are in use."
    )
    finish_reason: str = Field(description="stop, length, timeout, or cancelled.")
    usage: Usage
    sources: list[Source] = Field(
        default_factory=list, description="The documentation passages in the prompt."
    )
    api_check: ApiCheck | None = Field(
        default=None, description="Null if the answer has no Python code or was not checked."
    )
    request_id: str


class HealthResponse(_Model):
    """Response payload for /health and /ready."""

    status: str
    model_loaded: bool
    uses_adapter: bool
    backend: str = ""
    model_version: str = ""
    load_state: str = ""
    access: Literal["public", "key"] = Field(
        default="key",
        description='"public": no API key needed (rate-limited per IP); "key": a key is required.',
    )


# Postgres cannot store the NUL character in text.
_NO_NUL = r"^[^\x00]*$"


class FeedbackRequest(_Model):
    request_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        pattern=_NO_NUL,
        description=(
            "The answer to rate: `request_id` in its body, or the `id` of a chat completion. "
            "An answer from the shared cache keeps the id of the request it was generated for."
        ),
    )
    rating: Literal[-1, 1] = Field(description="1 for a good answer, -1 for a bad one.")
    comment: str | None = Field(default=None, max_length=2000, pattern=_NO_NUL)

    @field_validator("request_id")
    @classmethod
    def _from_completion_id(cls, value: str) -> str:
        return value.removeprefix(COMPLETION_ID_PREFIX)


class FeedbackResponse(_Model):
    status: Literal["recorded"] = "recorded"


# -- OpenAI-compatible API ------------------------------------------------------
StopSequence = Annotated[str, Field(min_length=1, max_length=100)]


def _as_list(value: Any) -> Any:
    return [value] if isinstance(value, str) else value


def _join_text_parts(content: Any) -> Any:
    """Clients may send the content as a list of parts; only text parts have a meaning here."""
    if not isinstance(content, list):
        return content
    texts: list[str] = []
    for part in content:
        if not (isinstance(part, dict) and part.get("type") == "text"):
            raise ValueError("only text parts are supported")
        text = part.get("text")
        if not isinstance(text, str):
            raise ValueError("a text part needs a text")
        texts.append(text)
    return "\n".join(texts)


class ChatMessage(_Model):
    role: Literal["system", "developer", "user", "assistant"] = Field(
        description="`system` and `developer` messages are ignored; the service has its own."
    )
    content: Annotated[
        str,
        BeforeValidator(_join_text_parts),
        WithJsonSchema({"anyOf": [{"type": "string"}, {"type": "array", "items": {}}]}),
    ] = Field(max_length=8000, description="Text, or a list of text parts.")


class StreamOptions(_Model):
    include_usage: bool = Field(
        default=False, description="Send the token usage in an extra chunk before `[DONE]`."
    )


class ChatCompletionRequest(_Model):
    model: str | None = Field(default=None, description="Ignored; the service serves one model.")
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=100)
    max_tokens: int | None = Field(default=None, ge=1, le=1024)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=1024)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    stream: bool = False
    stream_options: StreamOptions | None = None
    # A list inside, so that an error names the limit and not both alternatives.
    stop: Annotated[
        list[StopSequence] | None,
        BeforeValidator(_as_list),
        WithJsonSchema(
            {
                "anyOf": [
                    {"type": "string"},
                    {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                    {"type": "null"},
                ]
            }
        ),
    ] = Field(
        default=None,
        max_length=4,
        description="One sequence or up to 4 that end the answer; not part of it.",
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        lt=2**63,
        description="Makes a sampled answer repeatable, as far as the backend allows.",
    )
    n: int = Field(default=1, ge=1, le=1, description="Only n=1 is supported.")
    user: str | None = None
    tools: list[Any] | None = Field(default=None, description="Not supported.")
    functions: list[Any] | None = Field(default=None, description="Not supported.")
    response_format: dict[str, Any] | None = Field(
        default=None, description='Only {"type": "text"} is supported.'
    )

    # An answer that ignores one of these would break the client that asked for it.
    @field_validator("tools", "functions")
    @classmethod
    def _no_tools(cls, value: list[Any] | None) -> list[Any] | None:
        if value:
            raise ValueError("tool calling is not supported")
        return value

    @field_validator("response_format")
    @classmethod
    def _text_only(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value and value.get("type") != "text":
            raise ValueError("only the type 'text' is supported")
        return value


class ChatChoiceMessage(_Model):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatChoice(_Model):
    index: int = 0
    message: ChatChoiceMessage
    finish_reason: Literal["stop", "length"]


class ChatCompletionResponse(_Model):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: Usage
    api_check: ApiCheck | None = Field(
        default=None, description="As in /generate; not part of the OpenAI API."
    )


class ModelCard(_Model):
    id: str
    object: Literal["model"] = "model"
    created: int = 0
    owned_by: str = "fastapi-assistant"


class ModelList(_Model):
    object: Literal["list"] = "list"
    data: list[ModelCard]
