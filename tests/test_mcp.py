"""POST /mcp: the tools for coding agents, in both forms of the protocol."""

import asyncio
import json
import threading

import pytest
from fastapi.testclient import TestClient

from fastapi_assistant import mcp
from fastapi_assistant.api import create_app
from fastapi_assistant.apicheck import library_versions
from fastapi_assistant.retrieval import Passage

from .conftest import uvicorn_server

VERSION = "2026-07-28"
PASSAGE = Passage("https://fastapi.tiangolo.com/tutorial/", "Path parameters", "Use `{id}`.", 0.71)


class FakeRetriever:
    fastapi_ref = "0.169.1"

    def __init__(self, *passages):
        self.passages = list(passages)
        self.asked = []

    def retrieve(self, query, k, min_score=None):
        self.asked.append((query, k, min_score))
        return self.passages[:k]

    def closeness(self, text):
        return 1.0


@pytest.fixture
def retriever():
    return FakeRetriever(PASSAGE)


@pytest.fixture
def make_app(make_settings, fake_engine, retriever):
    def make(retriever=retriever, **settings):
        settings = make_settings(mcp_enabled=True, **settings)
        return create_app(settings=settings, engine=fake_engine, retriever=retriever)

    return make


@pytest.fixture
def client(make_app):
    with TestClient(make_app()) as test_client:
        yield test_client


def modern(client, method, params=None, *, headers=None, meta=None, **message):
    """A request as a client of 2026-07-28 sends it."""
    params = dict(params or {})
    params["_meta"] = meta or {
        "io.modelcontextprotocol/protocolVersion": VERSION,
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    sent = {"MCP-Protocol-Version": VERSION, "Mcp-Method": method}
    if "name" in params:
        sent["Mcp-Name"] = params["name"]
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params, **message}
    return client.post("/mcp", json=body, headers={**sent, **(headers or {})})


def older(client, method, params=None, **headers):
    """The same as a client that opened with ``initialize`` sends it."""
    body = {"jsonrpc": "2.0", "id": "a", "method": method, "params": params or {}}
    return client.post("/mcp", json=body, headers=headers)


def call(client, name, **arguments):
    response = modern(client, "tools/call", {"name": name, "arguments": arguments})
    assert response.status_code == 200, response.text
    return response.json()["result"]


# -- the tools ------------------------------------------------------------------------
def test_search_returns_the_passages_and_the_version(client, retriever):
    result = call(client, "search_fastapi_docs", query="  path parameters ", limit=2)
    assert result["isError"] is False
    assert result["structuredContent"] == {
        "fastapi_version": "0.169.1",
        "results": [
            {
                "url": PASSAGE.url,
                "heading": PASSAGE.heading,
                "text": PASSAGE.text,
                "score": PASSAGE.score,
            }
        ],
    }
    # Clients from before structured results read the same as text.
    assert json.loads(result["content"][0]["text"]) == result["structuredContent"]
    # The threshold for the model's prompt does not apply: the agent judges for itself.
    assert retriever.asked == [("path parameters", 2, -1.0)]


def test_check_names_what_does_not_exist_and_what_is_right(client):
    code = "from fastapi import FastAPI, CORSMiddleware\napp = FastAPI(max_request_size=1)\n"
    found = call(client, "check_fastapi_code", code=code)["structuredContent"]
    assert found["fastapi_version"] == library_versions()["fastapi"]
    assert found["libraries"] == library_versions()
    fixes = {problem["message"]: problem["fix"] for problem in found["problems"]}
    assert "from fastapi.middleware.cors import CORSMiddleware" in fixes.values()
    assert any("max_request_size" in message for message in fixes)
    assert found["truncated"] is False


def test_check_without_a_finding_does_not_call_the_code_right(client):
    code = "from fastapi import FastAPI\napp = FastAPI()\n"
    found = call(client, "check_fastapi_code", code=code)["structuredContent"]
    assert found["problems"] == []
    assert "does not show that the code works" in found["note"]


def test_check_explains_a_limited_number_of_problems(client):
    code = "".join(f"from fastapi import Req{i}\n" for i in range(700))
    found = call(client, "check_fastapi_code", code=code)["structuredContent"]
    assert len(found["problems"]) == mcp.MAX_PROBLEMS
    assert found["truncated"] is True


@pytest.mark.parametrize("code", ["x = " + "-" * 19_000 + "1", "def f(:", "```python\nx = 1\n```"])
def test_check_reports_code_that_does_not_parse(client, code):
    found = call(client, "check_fastapi_code", code=code)["structuredContent"]
    assert [problem["kind"] for problem in found["problems"]] == ["invalid_code"]


@pytest.mark.parametrize(
    ("tool", "arguments", "named"),
    [
        ("search_fastapi_docs", {}, "query"),
        ("search_fastapi_docs", {"query": "  "}, "query"),
        ("search_fastapi_docs", {"query": "x" * 501}, "query"),
        ("search_fastapi_docs", {"query": "x", "limit": 6}, "limit"),
        ("search_fastapi_docs", {"query": "x", "k": 6}, "k"),
        ("check_fastapi_code", {"code": "x" * 20_001}, "code"),
    ],
)
def test_wrong_arguments_are_explained_to_the_agent(client, retriever, tool, arguments, named):
    result = call(client, tool, **arguments)
    assert result["isError"] is True
    assert f"{named}: " in result["content"][0]["text"]
    assert not retriever.asked


def test_a_failure_stays_in_the_log(make_app, caplog):
    class Broken(FakeRetriever):
        def retrieve(self, query, k, min_score=None):
            raise RuntimeError("secret path /models")

    with TestClient(make_app(Broken())) as client:
        result = call(client, "search_fastapi_docs", query="x")
    assert result["isError"] is True
    assert "secret" not in json.dumps(result)
    assert "An MCP tool failed" in caplog.text


def test_calls_over_the_limit_wait_and_then_give_up(make_app, monkeypatch):
    monkeypatch.setattr(mcp, "MAX_WAIT_S", 0.05)
    release = threading.Event()
    running = threading.Semaphore(0)

    class Slow(FakeRetriever):
        def retrieve(self, query, k, min_score=None):
            running.release()
            release.wait(10)
            return []

    def search(client):
        return threading.Thread(
            target=call, args=(client, "search_fastapi_docs"), kwargs=dict(query="x")
        )

    with TestClient(make_app(Slow())) as client:
        threads = [search(client) for _ in range(mcp.MAX_RUNNING)]
        for thread in threads:
            thread.start()
        for _ in threads:
            assert running.acquire(timeout=10)
        result = call(client, "search_fastapi_docs", query="x")
        release.set()
        for thread in threads:
            thread.join(10)
        # Afterwards there is room again.
        assert call(client, "search_fastapi_docs", query="x")["isError"] is False
    assert result["isError"] is True
    assert "busy" in result["content"][0]["text"]


def test_without_an_index_only_the_check_is_offered(make_app):
    with TestClient(make_app(None)) as client:
        tools = modern(client, "tools/list").json()["result"]["tools"]
        assert [tool["name"] for tool in tools] == ["check_fastapi_code"]
        asked = modern(client, "tools/call", {"name": "search_fastapi_docs", "arguments": {}})
    assert asked.json()["error"]["code"] == mcp.INVALID_PARAMS


def test_the_calls_are_counted_by_result(client):
    call(client, "search_fastapi_docs", query="x")
    call(client, "search_fastapi_docs")
    metrics = client.get("/metrics").text
    for result in ("ok", "invalid"):
        line = f'assistant_mcp_tool_calls_total{{result="{result}",tool="search_fastapi_docs"}} 1.0'
        assert line in metrics


# -- the route ------------------------------------------------------------------------
def test_off_by_default(make_settings, fake_engine):
    with TestClient(create_app(settings=make_settings(), engine=fake_engine)) as client:
        assert modern(client, "tools/list").status_code == 404


def test_needs_the_same_key_as_the_rest(make_app):
    with TestClient(make_app(api_key="k")) as client:
        assert modern(client, "tools/list").status_code == 401
        assert modern(client, "tools/list", headers={"X-API-Key": "k"}).status_code == 200


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_there_is_no_stream_and_no_session_to_end(client, method):
    assert client.request(method, "/mcp").status_code == 405


def test_a_page_from_elsewhere_is_refused(make_app):
    with TestClient(make_app(cors_allow_origins=["https://a.example"])) as client:
        for origin, status in (("https://a.example", 200), ("https://b.example", 403)):
            assert modern(client, "tools/list", headers={"Origin": origin}).status_code == status


# -- 2026-07-28: every request stands alone ---------------------------------------------
def test_discover_says_what_there_is(client):
    result = modern(client, "server/discover").json()["result"]
    assert result["supportedVersions"][0] == VERSION
    assert result["capabilities"] == {"tools": {}}
    assert result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "fastapi-assistant"


@pytest.mark.parametrize(
    "headers",
    [
        {"MCP-Protocol-Version": "2025-11-25"},
        {"Mcp-Method": "tools/list"},
        {"Mcp-Name": "search_fastapi_docs"},
        {"Mcp-Name": "=?base64?!?="},
    ],
)
def test_headers_that_contradict_the_body_are_refused(client, headers):
    params = {"name": "check_fastapi_code", "arguments": {"code": "x = 1"}}
    response = modern(client, "tools/call", params, headers=headers)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == mcp.HEADER_MISMATCH


def test_an_encoded_name_is_understood(client):
    params = {"name": "check_fastapi_code", "arguments": {"code": "x = 1"}}
    encoded = {"Mcp-Name": "=?base64?Y2hlY2tfZmFzdGFwaV9jb2Rl?="}
    assert modern(client, "tools/call", params, headers=encoded).json()["result"]


def test_a_version_from_the_future_gets_the_list_of_known_ones(client):
    meta = {
        "io.modelcontextprotocol/protocolVersion": "2030-01-01",
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    headers = {"MCP-Protocol-Version": "2030-01-01"}
    response = modern(client, "tools/list", meta=meta, headers=headers)
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == mcp.UNSUPPORTED_VERSION
    assert error["data"]["requested"] == "2030-01-01"
    assert VERSION in error["data"]["supported"]


def test_a_request_without_its_capabilities_is_malformed(client):
    meta = {"io.modelcontextprotocol/protocolVersion": VERSION}
    response = modern(client, "tools/list", meta=meta)
    assert (response.status_code, response.json()["error"]["code"]) == (400, mcp.INVALID_PARAMS)


def test_an_unknown_method_is_not_found(client):
    response = modern(client, "resources/list")
    assert (response.status_code, response.json()["error"]["code"]) == (404, mcp.METHOD_NOT_FOUND)


# -- before that: initialize ------------------------------------------------------------
@pytest.mark.parametrize(
    ("asked", "given"),
    [("2025-06-18", "2025-06-18"), ("2025-11-25", "2025-11-25"), ("2024-11-05", "2025-11-25")],
)
def test_initialize_agrees_on_a_version(client, asked, given):
    response = older(client, "initialize", {"protocolVersion": asked, "capabilities": {}})
    result = response.json()["result"]
    assert result["protocolVersion"] == given
    assert result["serverInfo"]["name"] == "fastapi-assistant"
    assert "mcp-session-id" not in response.headers


def test_an_older_client_lists_and_calls(client):
    known = {"MCP-Protocol-Version": "2025-11-25"}
    note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    accepted = client.post("/mcp", json=note, headers=known)
    assert (accepted.status_code, accepted.content) == (202, b"")
    assert older(client, "ping", **known).json() == {"jsonrpc": "2.0", "id": "a", "result": {}}
    listed = older(client, "tools/list", **known).json()["result"]
    assert {tool["name"] for tool in listed["tools"]} == {
        "search_fastapi_docs",
        "check_fastapi_code",
    }
    params = {"name": "check_fastapi_code", "arguments": {"code": "x = 1"}}
    assert older(client, "tools/call", params, **known).json()["result"]["isError"] is False


def test_an_older_client_is_told_about_what_is_missing(client):
    unknown = older(client, "server/discover")
    assert (unknown.status_code, unknown.json()["error"]["code"]) == (200, mcp.METHOD_NOT_FOUND)
    assert older(client, "tools/list", **{"MCP-Protocol-Version": "2020-01-01"}).status_code == 400


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"{",
        b"\xff",
        b"[" * 60_000,
        b"[]",
        b'{"jsonrpc": "1.0", "id": 1, "method": "ping"}',
        b'{"jsonrpc": "2.0", "id": 1}',
        b'{"jsonrpc": "2.0", "id": null, "method": "ping"}',
        b'{"jsonrpc": "2.0", "id": true, "method": "ping"}',
        b'{"jsonrpc": "2.0", "id": 1, "method": "ping", "params": []}',
    ],
)
def test_what_is_no_message_is_refused(client, body):
    response = client.post("/mcp", content=body)
    assert response.status_code == 400
    assert response.json()["error"]["code"] in (
        mcp.PARSE_ERROR,
        mcp.INVALID_REQUEST,
        mcp.INVALID_PARAMS,
    )


def test_half_a_surrogate_pair_is_no_server_error(client):
    raw = b'{"jsonrpc": "2.0", "id": "\\ud800", "method": "tools/call", "params": %s}'
    query = b'{"name": "search_fastapi_docs", "arguments": {"query": "\\ud800"}}'
    code = b'{"name": "check_fastapi_code", "arguments": {"code": "x = \'\\ud800\'"}}'
    for params in (query, code):
        assert client.post("/mcp", content=raw % params).status_code == 200


# -- with the official client -----------------------------------------------------------
@pytest.mark.parametrize(("mode", "version"), [("auto", VERSION), ("legacy", "2025-11-25")])
def test_the_official_client_uses_both_tools(make_app, mode, version):
    sdk = pytest.importorskip("mcp", reason="needs the MCP SDK (the dev extra)")

    async def use(url):
        async with sdk.Client(url, mode=mode) as client:
            assert client.protocol_version == version
            assert client.server_info.name == "fastapi-assistant"
            tools = {tool.name for tool in (await client.list_tools()).tools}
            assert tools == {"search_fastapi_docs", "check_fastapi_code"}
            found = await client.call_tool("search_fastapi_docs", {"query": "path parameters"})
            checked = await client.call_tool(
                "check_fastapi_code", {"code": "from fastapi import Nothing\n"}
            )
            refused = await client.call_tool("search_fastapi_docs", {"query": ""})
            return found, checked, refused

    with uvicorn_server(make_app()) as port:
        found, checked, refused = asyncio.run(use(f"http://127.0.0.1:{port}/mcp"))
    assert found.structured_content["results"][0]["url"] == PASSAGE.url
    assert checked.structured_content["problems"][0]["kind"] == "unknown_name"
    assert refused.is_error


# -- a service without a model -----------------------------------------------------------
@pytest.fixture
def tools_app(make_settings):
    def make(retriever):
        settings = make_settings(engine_backend="none", mcp_enabled=True, warmup_on_startup=True)
        return create_app(settings=settings, retriever=retriever)

    return make


def test_a_service_without_a_model_offers_only_the_tools(tools_app, retriever):
    with TestClient(tools_app(retriever)) as client:
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert (ready.json()["backend"], ready.json()["model_loaded"]) == ("none", False)
        assert call(client, "search_fastapi_docs", query="paths")["isError"] is False
        assert call(client, "check_fastapi_code", code="import fastapi")["isError"] is False
        for path in ("/generate", "/v1/chat/completions", "/v1/feedback"):
            assert client.post(path, json={"question": "hi"}).status_code == 404
        assert client.get("/v1/models").status_code == 404


def test_it_is_not_ready_without_the_documentation(tools_app):
    with TestClient(tools_app(None)) as client:
        assert client.get("/health").status_code == 200
        response = client.get("/ready")
        assert response.status_code == 503
        assert "documentation index" in response.text
