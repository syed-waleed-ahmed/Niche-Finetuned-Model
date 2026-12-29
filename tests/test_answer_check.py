"""What a reader is told about the code of an answer, and how the APIs carry it."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fastapi_assistant import service as service_module
from fastapi_assistant.answer_check import check_answer
from fastapi_assistant.api import create_app
from fastapi_assistant.apicheck import library_versions
from fastapi_assistant.engines.base import StreamEvent

from .conftest import FakeEngine

DATA = Path(__file__).resolve().parents[1] / "data"
APP = "from fastapi import FastAPI\napp = FastAPI()\n"


def answer(*blocks: str, tag: str = "python") -> str:
    return "Like this:\n\n" + "\n\nThen:\n\n".join(f"```{tag}\n{block}\n```" for block in blocks)


def problems(*blocks: str, tag: str = "python") -> list[tuple]:
    check = check_answer(answer(*blocks, tag=tag))
    assert check is not None
    return [(p.kind, p.message, p.similar, p.fix) for p in check.problems]


# -- names that exist ------------------------------------------------------------------
@pytest.mark.parametrize(
    ("code", "message", "similar"),
    [
        # From answers of the deployed model.
        (
            "from fastapi import FastAPI\nFastAPI(max_request_size=1)",
            "FastAPI() has no argument 'max_request_size'",
            ["max_body_size"],
        ),
        (
            "import httpx\nhttpx.AsyncHTTPTransport(max_retries=2)",
            "AsyncHTTPTransport() has no argument 'max_retries'",
            ["retries"],
        ),
        (
            "from fastapi import APIRouter\nAPIRouter(response_class=str)",
            "APIRouter() has no argument 'response_class'",
            ["default_response_class"],
        ),
        (
            "from pydantic import ModelConfigDict",
            "pydantic.ModelConfigDict does not exist",
            ["ConfigDict"],
        ),
        ("import httpx\nhttpx.MockSession", "httpx.MockSession does not exist", ["MockTransport"]),
        (APP + "app.include_routers()", "FastAPI has no attribute 'include_routers'", None),
        # Sharing only "max" is no help, and nothing is better than a wrong hint.
        (
            "from fastapi import FastAPI\nFastAPI(max_workers=4)",
            "FastAPI() has no argument 'max_workers'",
            [],
        ),
    ],
)
def test_similar_names_that_exist(code, message, similar):
    [(_, found, names, fix)] = problems(code)
    assert found == message
    assert fix is None
    if similar is None:
        assert names[0] == "include_router"
    else:
        assert names == similar


@pytest.mark.parametrize(
    ("code", "fix"),
    [
        (
            "from fastapi import RedirectResponse",
            "from fastapi.responses import RedirectResponse",
        ),
        (
            "from fastapi.security import SessionMiddleware",
            "from starlette.middleware.sessions import SessionMiddleware",
        ),
        ("from pydantic import BaseSettings", "from pydantic_settings import BaseSettings"),
    ],
)
def test_the_right_import_of_a_name_that_is_elsewhere(code, fix):
    [(kind, _, similar, line)] = problems(code)
    assert (kind, similar, line) == ("unknown_name", [], fix)


def test_a_deprecated_argument_is_not_suggested():
    [(_, message, similar, _)] = problems("from fastapi import FastAPI\nFastAPI(root_paths=1)")
    assert "root_paths" in message
    assert "root_path" not in similar


# -- forgotten imports -----------------------------------------------------------------
@pytest.mark.parametrize(
    ("code", "fix"),
    [
        ("router = APIRouter()", "from fastapi import APIRouter"),
        (APP + "x: Annotated[str, 1]", "from typing import Annotated"),
        (APP + "raise HTTPException(status.HTTP_404_NOT_FOUND)", None),  # two of them
        ("class Item(BaseModel):\n    name: str", "from pydantic import BaseModel"),
        (APP + "app.state.id = secrets.token_hex()", "import secrets"),
        ("JSONResponse({})", "from fastapi.responses import JSONResponse"),
        ("Field(gt=0)", "from pydantic import Field"),
        ("Response()", "from fastapi import Response"),
    ],
)
def test_a_forgotten_import(code, fix):
    found = problems(code)
    assert {kind for kind, *_ in found} == {"missing_import"}
    if fix is None:
        assert [line for *_, line in found] == [
            "from fastapi import HTTPException",
            "from fastapi import status",
        ]
    else:
        assert [line for *_, line in found] == [fix]


@pytest.mark.parametrize(
    "code",
    [
        "Path('a.txt').read_text()",  # pathlib's, or FastAPI's
        "import sqlmodel\nField(primary_key=True)",
        "import httpx\nResponse(200)",
        "json(1)",  # not the module
        "get('/')",  # httpx has it, and so may the reader
        "Order(user_id=1)",  # the reader's own
        "from app.models import *\nBaseModel",
        "def f(status, *, Depends): return status, Depends",
        "for Query in []: Query",
        "try: ...\nexcept E as Body: Body\nmatch 1:\n    case {**Form}: Form",
        APP,
    ],
)
def test_no_import_is_suggested_when_something_else_can_be_meant(code):
    assert problems(code) == []


def test_an_import_in_another_block_counts():
    assert problems("from fastapi import Depends", "Depends()") == []


def test_a_name_that_was_imported_from_the_wrong_place_is_reported_once():
    found = problems("import fastapi\nfastapi.JSONResponse\nJSONResponse({})")
    assert [message for _, message, *_ in found] == ["fastapi.JSONResponse does not exist"]


# -- code that does not parse ------------------------------------------------------------
def test_code_that_is_not_python():
    [(kind, message, similar, fix)] = problems("def f(:\n    pass")
    assert (kind, similar, fix) == ("invalid_code", [], None)
    assert message.startswith("The code is not valid Python (line 1: ")
    [(_, message, *_)] = problems(APP, "return = 1")
    assert message.startswith("Code block 2 is not valid Python (line 1: ")


def test_a_block_without_a_tag_may_be_something_else():
    assert problems("pip install fastapi", tag="") == []


def test_an_answer_that_was_cut_off_in_its_code():
    assert check_answer("Like this:\n\n```python\nfrom fastapi import FastAPI\napp = Fast") is None


def test_an_answer_without_python_is_not_checked():
    assert check_answer("Set `root_path`.\n\n```toml\n[a]\n```") is None


def test_the_version_is_the_one_compared_with():
    check = check_answer(answer(APP))
    assert check is not None
    assert (check.fastapi_version, check.problems) == (library_versions()["fastapi"], [])


@pytest.mark.parametrize("name", ["train", "eval", "dev"])
def test_no_false_alarm_on_the_reference_answers(name):
    lines = (DATA / f"fastapi_qa_{name}.jsonl").read_text(encoding="utf-8").splitlines()
    checks = [check_answer(json.loads(line)["output"]) for line in lines]
    found = {p.message for check in checks if check for p in check.problems}
    # A few are excerpts that really leave an import out.
    assert found <= {
        "HTTPException is used but not imported",
        "Response is used but not imported",
    }


# -- in the APIs -----------------------------------------------------------------------
WRONG = answer("from fastapi import FastAPI\napp = FastAPI(max_request_size=1)")
EXPECTED = {
    "fastapi_version": library_versions()["fastapi"],
    "problems": [
        {
            "kind": "unknown_argument",
            "message": "FastAPI() has no argument 'max_request_size'",
            "similar": ["max_body_size"],
            "fix": None,
        }
    ],
}
ASK = {"question": "How do I limit the body?"}
CHAT = {"messages": [{"role": "user", "content": "How do I limit the body?"}]}


class SaysEngine(FakeEngine):
    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text

    def stream(self, messages, params, cancel=None) -> Iterator[StreamEvent]:
        for line in self.text.splitlines(keepends=True):
            yield StreamEvent(delta=line)
        yield StreamEvent(finish_reason="stop", prompt_tokens=7, completion_tokens=9)


def client_that_says(make_settings, text: str, **settings) -> TestClient:
    return TestClient(create_app(make_settings(**settings), SaysEngine(text)))


def events(body: str) -> list[dict]:
    lines = [line[6:] for line in body.splitlines() if line.startswith("data: {")]
    return [json.loads(line) for line in lines]


def test_generate_carries_the_check(make_settings):
    with client_that_says(make_settings, WRONG) as client:
        assert client.post("/generate", json=ASK).json()["api_check"] == EXPECTED
        streamed = events(client.post("/generate", json={**ASK, "stream": True}).text)
        assert streamed[-1]["api_check"] == EXPECTED
        assert all("api_check" not in event for event in streamed[:-1])
        metrics = client.get("/metrics").text
    assert 'assistant_answer_checks_total{result="problems"} 2.0' in metrics
    assert 'assistant_answer_problems_total{kind="unknown_argument"} 2.0' in metrics


def test_a_chat_completion_carries_the_check(make_settings):
    with client_that_says(make_settings, WRONG) as client:
        body = client.post("/v1/chat/completions", json=CHAT).json()
        assert body["api_check"] == EXPECTED
        payload = {**CHAT, "stream": True, "stream_options": {"include_usage": True}}
        chunks = events(client.post("/v1/chat/completions", json=payload).text)
    assert [c["choices"][0]["finish_reason"] for c in chunks if "api_check" in c] == ["stop"]
    assert next(c for c in chunks if "api_check" in c)["api_check"] == EXPECTED


def test_an_answer_without_code_has_no_check(client):
    assert client.post("/generate", json=ASK).json()["api_check"] is None
    assert client.post("/v1/chat/completions", json=CHAT).json()["api_check"] is None
    chunks = events(client.post("/v1/chat/completions", json={**CHAT, "stream": True}).text)
    assert not any("api_check" in chunk for chunk in chunks)
    assert 'assistant_answer_checks_total{result="no_code"} 3.0' in client.get("/metrics").text


def test_the_check_can_be_turned_off(make_settings):
    with client_that_says(make_settings, WRONG, answer_check=False) as client:
        assert client.post("/generate", json=ASK).json()["api_check"] is None


def test_a_check_that_fails_does_not_cost_the_answer(make_settings, monkeypatch, caplog):
    def broken(text: str) -> None:
        raise RuntimeError("no")

    monkeypatch.setattr(service_module, "check_answer", broken)
    with client_that_says(make_settings, WRONG) as client:
        body = client.post("/generate", json=ASK).json()
        assert (body["answer"], body["api_check"]) == (WRONG, None)
        assert events(client.post("/generate", json={**ASK, "stream": True}).text)[-1]["request_id"]
        assert 'assistant_answer_checks_total{result="failed"} 2.0' in client.get("/metrics").text
    assert "could not be checked" in caplog.text
