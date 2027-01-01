"""Two tools for coding agents over the Model Context Protocol (MCP).

``POST /mcp`` offers the documentation search and the API check: an agent can look up how
something works in FastAPI, and find names in its code that do not exist. Neither tool asks
the model.

The endpoint speaks both forms of the protocol. Since version 2026-07-28 every request says
which version it uses and stands alone; before that, a client opened a session with
``initialize``. No session is kept for those clients either, because no answer depends on
what they say there. Why this is not FastAPI's own ``app.mcp()``: docs/architecture/DECISIONS.md, ADR-010.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from . import __version__
from .answer_check import check_source
from .apicheck import library_versions
from .retrieval import Retriever
from .schemas import ApiProblem
from .service import AssistantService

log = logging.getLogger(__name__)

MODERN_VERSIONS = ("2026-07-28",)
# With ``initialize``, the newest first: a client that asks for another one gets that.
HANDSHAKE_VERSIONS = ("2025-11-25", "2025-06-18")

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
HEADER_MISMATCH = -32020
UNSUPPORTED_VERSION = -32022

_META_VERSION = "io.modelcontextprotocol/protocolVersion"
_META_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
_META_SERVER = "io.modelcontextprotocol/serverInfo"

_SERVER = {"name": "fastapi-assistant", "title": "FastAPI Assistant", "version": __version__}
# How long a client may keep the list of tools. A release can change it.
_LIST_TTL_MS = 300_000

# Both tools need the processor that is writing an answer for someone else.
MAX_RUNNING = 2
MAX_WAIT_S = 5.0
# Explaining a name that does not exist means comparing it with all that do, so code made of
# thousands of them would keep the check busy for seconds.
MAX_PROBLEMS = 20


# -- the tools ------------------------------------------------------------------------
class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class SearchArguments(_Arguments):
    query: str = Field(
        min_length=1,
        max_length=500,
        description="A question, or the names to look for, such as 'BackgroundTasks'.",
    )
    limit: int = Field(default=3, ge=1, le=5, description="How many passages to return.")


class CheckArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(
        min_length=1,
        max_length=20_000,
        description="Python source code, without Markdown around it. It is parsed, never run.",
    )


class DocsPassage(BaseModel):
    url: str
    heading: str
    text: str = Field(description="The passage in Markdown, with its examples.")
    score: float = Field(description="Similarity to the query, at most 1.")


class DocsResult(BaseModel):
    fastapi_version: str | None = Field(description="The version of the documentation.")
    results: list[DocsPassage] = Field(description="The best first.")


class CodeResult(BaseModel):
    fastapi_version: str
    libraries: dict[str, str] = Field(description="The versions the code was compared with.")
    problems: list[ApiProblem]
    truncated: bool = Field(description=f"Only the first {MAX_PROBLEMS} problems are listed.")
    note: str


_NOTHING_FOUND = (
    "No name, argument or import in the code is known to be wrong. That does not show that the "
    "code works: it was not run, and only what is certainly wrong is reported."
)
_FOUND = "Everything listed is wrong in these versions. There can be more that was not found."


@dataclass(frozen=True)
class _Tool:
    name: str
    title: str
    description: str
    arguments: type[BaseModel]
    result: type[BaseModel]
    run: Callable[[Any], BaseModel]

    def listing(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "inputSchema": self.arguments.model_json_schema(),
            "outputSchema": self.result.model_json_schema(mode="serialization"),
            "annotations": {
                "title": self.title,
                "readOnlyHint": True,
                "idempotentHint": True,
                "openWorldHint": False,
            },
        }


def _search_tool(retriever: Retriever) -> _Tool:
    version = retriever.fastapi_ref

    def run(arguments: SearchArguments) -> DocsResult:
        # An agent judges for itself whether a passage helps, so none is held back.
        passages = retriever.retrieve(arguments.query, arguments.limit, min_score=-1.0)
        return DocsResult(
            fastapi_version=version,
            results=[
                DocsPassage(url=p.url, heading=p.heading, text=p.text, score=round(p.score, 4))
                for p in passages
            ],
        )

    return _Tool(
        name="search_fastapi_docs",
        title="Search the FastAPI documentation",
        description=(
            f"Search the official FastAPI documentation{f' of version {version}' if version else ''}"
            " by meaning and by words. Returns passages with their examples and the address of "
            "the page. Use it before writing FastAPI code you are not sure about."
        ),
        arguments=SearchArguments,
        result=DocsResult,
        run=run,
    )


def _check_tool() -> _Tool:
    versions = library_versions()

    def run(arguments: CheckArguments) -> CodeResult:
        check = check_source(arguments.code, MAX_PROBLEMS + 1)
        return CodeResult(
            fastapi_version=check.fastapi_version,
            libraries=versions,
            problems=[ApiProblem(**asdict(p)) for p in check.problems[:MAX_PROBLEMS]],
            truncated=len(check.problems) > MAX_PROBLEMS,
            note=_FOUND if check.problems else _NOTHING_FOUND,
        )

    return _Tool(
        name="check_fastapi_code",
        title="Check FastAPI code",
        description=(
            f"Find what does not exist in FastAPI {versions['fastapi']}, Starlette, Pydantic, "
            "HTTPX and Uvicorn: imports, attributes and arguments in Python code, and imports "
            "it forgot. Names what is similar, or the right import. The code is parsed, never "
            "run. Use it on FastAPI code before you hand it over."
        ),
        arguments=CheckArguments,
        result=CodeResult,
        run=run,
    )


# -- the protocol ---------------------------------------------------------------------
class _ProtocolError(Exception):
    def __init__(self, code: int, message: str, status: int = 400, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.data = data


class McpEndpoint:
    """Answers one JSON-RPC message at a time. It keeps nothing about a client."""

    def __init__(self, service: AssistantService) -> None:
        self._service = service
        self._calls = service.metrics.mcp_tool_calls
        self._check = _check_tool()
        self._free = asyncio.Semaphore(MAX_RUNNING)

    def _tools(self) -> dict[str, _Tool]:
        # The index is loaded when the application starts, after this object is made.
        retriever = self._service.retriever
        tools = [self._check] if retriever is None else [_search_tool(retriever), self._check]
        return {tool.name: tool for tool in tools}

    async def answer(self, body: bytes, headers: Mapping[str, str]) -> Response:
        request_id = None
        try:
            message = _parse(body)
            request_id = message.get("id")
            method, params = message["method"], message.get("params", {})
            modern = _is_modern(params, headers)
            if request_id is None:  # a notification: there is nothing that one could change
                return Response(status_code=202)
            if modern:
                _check_envelope(method, params, headers)
                result = await self._modern(method, params)
            else:
                _check_version_header(method, headers)
                result = await self._handshake(method, params)
        except _ProtocolError as exc:
            error: dict[str, Any] = {"code": exc.code, "message": exc.message}
            if exc.data is not None:
                error["data"] = exc.data
            return _json({"jsonrpc": "2.0", "id": request_id, "error": error}, exc.status)
        return _json({"jsonrpc": "2.0", "id": request_id, "result": result})

    async def _modern(self, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        result: dict[str, Any]
        if method == "server/discover":
            result = {
                "supportedVersions": [*MODERN_VERSIONS, *HANDSHAKE_VERSIONS],
                "capabilities": {"tools": {}},
                "instructions": self._instructions(),
                "ttlMs": _LIST_TTL_MS,
                "cacheScope": "public",
            }
        elif method == "tools/list":
            result = {**self._list(), "ttlMs": _LIST_TTL_MS, "cacheScope": "public"}
        elif method == "tools/call":
            result = await self._call(params)
        else:
            raise _ProtocolError(METHOD_NOT_FOUND, "Method not found", 404)
        return {"resultType": "complete", **result, "_meta": {_META_SERVER: _SERVER}}

    async def _handshake(self, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            asked = params.get("protocolVersion")
            return {
                "protocolVersion": asked if asked in HANDSHAKE_VERSIONS else HANDSHAKE_VERSIONS[0],
                "capabilities": {"tools": {}},
                "serverInfo": _SERVER,
                "instructions": self._instructions(),
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return self._list()
        if method == "tools/call":
            return await self._call(params)
        raise _ProtocolError(METHOD_NOT_FOUND, "Method not found", 200)

    def _instructions(self) -> str:
        tools = self._tools()
        search = "Look up FastAPI with search_fastapi_docs. " if len(tools) > 1 else ""
        return f"{search}Check FastAPI code with check_fastapi_code before you hand it over."

    def _list(self) -> dict[str, Any]:
        return {"tools": [tool.listing() for tool in self._tools().values()]}

    async def _call(self, params: Mapping[str, Any]) -> dict[str, Any]:
        tools = self._tools()
        tool = tools.get(str(params.get("name")))
        if tool is None:
            raise _ProtocolError(
                INVALID_PARAMS, f"Unknown tool. There are: {', '.join(tools)}", status=200
            )
        # What the agent can put right itself is a result, so that the model gets to read it.
        try:
            arguments = tool.arguments.model_validate(params.get("arguments", {}))
        except ValidationError as exc:
            return self._refused(tool, "invalid", _invalid(exc))
        try:
            await asyncio.wait_for(self._free.acquire(), MAX_WAIT_S)
        except TimeoutError:
            return self._refused(tool, "busy", "The server is busy. Try again in a few seconds.")
        try:
            result = await run_in_threadpool(tool.run, arguments)
        except Exception:
            log.exception("An MCP tool failed", extra={"tool": tool.name})
            return self._refused(tool, "failed", "The tool failed. It is not your input's fault.")
        finally:
            self._free.release()
        self._calls.labels(tool=tool.name, result="ok").inc()
        content = result.model_dump(mode="json")
        return {
            # The same twice: older clients read only the text.
            "content": [{"type": "text", "text": json.dumps(content, ensure_ascii=False)}],
            "structuredContent": content,
            "isError": False,
        }

    def _refused(self, tool: _Tool, result: str, message: str) -> dict[str, Any]:
        self._calls.labels(tool=tool.name, result=result).inc()
        return {"content": [{"type": "text", "text": message}], "isError": True}


def _json(body: dict[str, Any], status: int = 200) -> Response:
    # Only ASCII: a client may have sent half of a surrogate pair, which has no UTF-8 form.
    return Response(json.dumps(body), status_code=status, media_type="application/json")


def _parse(body: bytes) -> dict[str, Any]:
    try:
        message = json.loads(body)
    except (ValueError, RecursionError) as exc:
        raise _ProtocolError(PARSE_ERROR, "The body is not valid JSON") from exc
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        raise _ProtocolError(INVALID_REQUEST, "The body must be one JSON-RPC 2.0 message")
    if not isinstance(message.get("method"), str):
        raise _ProtocolError(INVALID_REQUEST, "The message has no method")
    request_id = message.get("id", 0)
    if isinstance(request_id, bool) or not isinstance(request_id, (str, int)):
        raise _ProtocolError(INVALID_REQUEST, "The id must be a string or an integer")
    if not isinstance(message.get("params", {}), dict):
        raise _ProtocolError(INVALID_PARAMS, "params must be an object")
    return message


def _is_modern(params: Mapping[str, Any], headers: Mapping[str, str]) -> bool:
    meta = params.get("_meta")
    if isinstance(meta, dict) and _META_VERSION in meta:
        return True
    return headers.get("mcp-protocol-version") in MODERN_VERSIONS


def _check_envelope(method: str, params: Mapping[str, Any], headers: Mapping[str, str]) -> None:
    """What a request of the modern form has to say about itself, in the body and the headers."""
    meta = params.get("_meta")
    if not isinstance(meta, dict) or not {_META_VERSION, _META_CAPABILITIES} <= meta.keys():
        raise _ProtocolError(
            INVALID_PARAMS, f"params._meta needs {_META_VERSION} and {_META_CAPABILITIES}"
        )
    expected = {"mcp-protocol-version": meta[_META_VERSION], "mcp-method": method}
    if method == "tools/call":
        expected["mcp-name"] = params.get("name")
    for header, value in expected.items():
        if _decoded(headers.get(header)) != value:
            raise _ProtocolError(HEADER_MISMATCH, f"The header {header} does not match the body")
    if meta[_META_VERSION] not in MODERN_VERSIONS:
        raise _ProtocolError(
            UNSUPPORTED_VERSION,
            "Unsupported protocol version",
            data={
                "supported": [*MODERN_VERSIONS, *HANDSHAKE_VERSIONS],
                "requested": meta[_META_VERSION],
            },
        )


def _decoded(value: str | None) -> str | None:
    """A header's value. What a header cannot hold arrives as ``=?base64?...?=``."""
    if value is None or not (value.startswith("=?base64?") and value.endswith("?=")):
        return value
    try:
        return base64.b64decode(value[9:-2], validate=True).decode()
    except ValueError:
        return None


def _check_version_header(method: str, headers: Mapping[str, str]) -> None:
    version = headers.get("mcp-protocol-version")
    # A client of 2025-03-26 or older sends no such header.
    if method != "initialize" and version is not None and version not in HANDSHAKE_VERSIONS:
        raise _ProtocolError(
            INVALID_REQUEST,
            f"Unsupported protocol version. Supported: {', '.join(HANDSHAKE_VERSIONS)}",
        )


def _invalid(exc: ValidationError) -> str:
    problems = [
        f"{'.'.join(str(part) for part in error['loc']) or 'arguments'}: {error['msg']}"
        for error in exc.errors(include_input=False, include_url=False)
    ]
    return "Invalid arguments. " + "; ".join(problems)


# -- the route ------------------------------------------------------------------------
def mcp_routes(
    service: AssistantService, require_principal: Callable[..., Any], origins: Sequence[str]
) -> APIRouter:
    endpoint = McpEndpoint(service)
    router = APIRouter(tags=["mcp"])

    @router.post("/mcp", include_in_schema=False, dependencies=[Depends(require_principal)])
    async def mcp(request: Request) -> Response:
        """One JSON-RPC message of the Model Context Protocol."""
        # A web page may call this only from where it may call the rest of the API.
        origin = request.headers.get("origin")
        if origin is not None and "*" not in origins and origin not in origins:
            raise HTTPException(status_code=403, detail="Origin not allowed")
        # A header that was sent twice matches nothing.
        headers = {
            name: ", ".join(request.headers.getlist(name))
            for name in ("mcp-protocol-version", "mcp-method", "mcp-name")
            if name in request.headers
        }
        return await endpoint.answer(await request.body(), headers)

    return router
