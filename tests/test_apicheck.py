"""The static check of the library calls in an answer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fastapi_assistant import apicheck
from fastapi_assistant.apicheck import check_code, library_versions
from fastapi_assistant.evaluation import extract_code_blocks

DATA = Path(__file__).resolve().parents[1] / "data"
APP = "from fastapi import FastAPI\napp = FastAPI()\n"


@pytest.mark.parametrize(
    ("code", "problem"),
    [
        # Names and modules, most of them from answers of the deployed model.
        ("from fastapi import Field", "fastapi.Field does not exist"),
        (
            "from fastapi import FastAPI, RedirectResponse",
            "fastapi.RedirectResponse does not exist",
        ),
        ("import fastapi.middleware.timeout", "fastapi.middleware.timeout does not exist"),
        (
            "from fastapi.middleware.timeout import TimeoutMiddleware, Other",
            "fastapi.middleware.timeout does not exist",
        ),
        ("from fastapi.applications.x import y", "fastapi.applications.x does not exist"),
        ("from pydantic import BaseSettings", "pydantic.BaseSettings does not exist"),
        ("import httpx\nhttpx.send(1)", "httpx.send does not exist"),
        (
            "from fastapi import status\nstatus.HTTP_299_FINE",
            "starlette.status.HTTP_299_FINE does not exist",
        ),
        # Attributes of an object whose class is known.
        (APP + "@app.background.task\ndef f(): ...", "FastAPI has no attribute 'background'"),
        (
            "from fastapi import BackgroundTasks\n"
            "def f(tasks: BackgroundTasks):\n    tasks.enqueue_job('x')",
            "BackgroundTasks has no attribute 'enqueue_job'",
        ),
        (
            "from typing import Annotated\nfrom fastapi import Request, Depends\n"
            "def f(r: Annotated[Request, Depends()]): return r.json_body()",
            "Request has no attribute 'json_body'",
        ),
        (
            "from fastapi import HTTPException\ntry:\n    pass\n"
            "except HTTPException as exc:\n    print(exc.message)",
            "HTTPException has no attribute 'message'",
        ),
        (
            APP + "from fastapi.testclient import TestClient\n"
            "with TestClient(app) as client:\n    client.fetch('/')",
            "TestClient has no attribute 'fetch'",
        ),
        # Arguments.
        (
            APP + "@app.post('/', examples={})\ndef f(): ...",
            "FastAPI.post() has no argument 'examples'",
        ),
        (
            "import httpx\nhttpx.AsyncClient(app=None, base_url='http://test')",
            "AsyncClient() has no argument 'app'",
        ),
        (
            "from fastapi import HTTPException\nraise HTTPException(status=404)",
            "HTTPException() has no argument 'status'",
        ),
        (
            "from fastapi import HTTPException\nraise HTTPException(detail='x')",
            "HTTPException(): missing a required argument: 'status_code'",
        ),
        ("import fastapi\nfastapi.FastAPI(prefix='/api')", "FastAPI() has no argument 'prefix'"),
        # Field() takes any keyword and then refuses what Pydantic 2 removed.
        ("from pydantic import Field\nField(regex='x')", "Field() has no argument 'regex'"),
        # An invented method is not excused by the error handling around it.
        (
            APP + "def f():\n    try:\n        app.restart()\n    except Exception:\n        pass",
            "FastAPI has no attribute 'restart'",
        ),
    ],
)
def test_finds_what_the_library_does_not_have(code, problem):
    assert check_code([code]).problems == [problem]


@pytest.mark.parametrize(
    "code",
    [
        "from fastapi.responses import JSONResponse\nJSONResponse({}, status_code=201)",
        "import fastapi\nfastapi.middleware.cors.CORSMiddleware",
        # A fallback for another version of the library.
        "try:\n    from pydantic_settings import BaseSettings\n"
        "except ImportError:\n    from pydantic import BaseSettings",
        "try:\n    from fastapi import new_thing\nexcept Exception:\n    new_thing = None",
        APP + "try:\n    app.new_thing()\nexcept AttributeError:\n    pass",
        # Names that may stand for something else.
        APP + "app = make_app()\napp.anything()",
        APP + "def f(app):\n    app.anything()",
        APP + "for app in apps:\n    app.anything()",
        APP + "app, other = pair\napp.anything()",
        "from fastapi import FastAPI\nclass FastAPI: ...\nFastAPI(prefix='x')",
        "from fastapi import FastAPI\nclass App(FastAPI):\n    def go(self): ...\nApp().go()",
        "from .fastapi import anything",
        "from fastapi import *\nField()",
        "app.anything()",
        # Attributes that only the object has, or that the answer sets.
        APP + "app.state.pool = 1\napp.dependency_overrides[f] = g\nprint(app.title)",
        APP + "app.version_info = 1\nprint(app.version_info)",
        "from fastapi import Request\ndef f(request: Request): return request.state.user.name",
        # Models have the fields they declare.
        "from pydantic import BaseModel\nclass A(BaseModel):\n    x: int\nA(x=1).x\nA.model_fields",
        "from pydantic import BaseModel\ndef f(m: BaseModel): return m.price",
        # Arguments that cannot be told.
        "from fastapi import FastAPI\nFastAPI(...)",
        "from fastapi import FastAPI\nFastAPI(**options)",
        "from fastapi import HTTPException\nHTTPException(*args)",
        "from pydantic import Field\nField(..., pattern='x', example='y')",
        # An optional dependency that may be missing is not an invented module.
        "from fastapi.templating import Jinja2Templates",
        "x = x.y\nx = x()",
    ],
)
def test_leaves_alone_what_is_right_or_not_certain(code):
    check = check_code([code])
    assert check.problems == []
    assert check.blocks == 1


def test_blocks_are_read_together_and_each_problem_is_named_once():
    check = check_code([APP, "def broken(:", "app.restart()\napp.restart()"])
    assert check.blocks == 2
    assert check.problems == ["FastAPI has no attribute 'restart'"]
    assert check_code([]).blocks == 0


def test_a_module_that_needs_a_missing_package_is_not_invented(monkeypatch):
    def missing(name):
        raise ImportError("jinja2 must be installed")

    apicheck._module.cache_clear()
    monkeypatch.setattr(apicheck.importlib, "import_module", missing)
    try:
        assert check_code(["from fastapi.templating import Jinja2Templates"]).problems == []
    finally:
        apicheck._module.cache_clear()


def test_the_code_of_an_answer_never_runs(tmp_path, monkeypatch):
    marker = tmp_path / "ran"
    code = f"open({str(marker)!r}, 'w').close()\nfrom fastapi import FastAPI\nFastAPI(title=1 / 0)"
    assert check_code([code]).problems == []
    assert not marker.exists()

    # Importing a __main__ module would start the program.
    imported = []
    monkeypatch.setattr(apicheck.importlib, "import_module", imported.append)
    check_code(["import uvicorn.__main__", "from fastapi.__main__ import main"])
    assert "uvicorn.__main__" not in imported
    assert "fastapi.__main__" not in imported


def test_endless_nesting_is_not_an_error():
    assert check_code([APP + "app" + ".a()" * 900]).problems in (
        [],
        ["FastAPI has no attribute 'a'"],
    )


@pytest.mark.parametrize(
    "name", ["fastapi_qa_eval.jsonl", "fastapi_qa_train.jsonl", "fastapi_qa_dev.jsonl"]
)
def test_the_dataset_teaches_only_what_exists(name):
    """Also the control of the check: these answers were reviewed, so a finding is news."""
    found = {}
    for line in (DATA / name).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        problems = check_code(extract_code_blocks(row["output"])).problems
        if problems:
            found[row["instruction"]] = problems
    assert found == {}


def test_library_versions_names_every_checked_library():
    assert set(library_versions()) == set(apicheck.CHECKED)
    assert all(version[0].isdigit() for version in library_versions().values())
