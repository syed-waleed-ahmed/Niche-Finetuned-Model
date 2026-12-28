"""The code of the answers: the program in the container, and how it is started."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from fastapi_assistant import sandbox
from fastapi_assistant.__main__ import main
from fastapi_assistant.evaluation import EvalItem, render_markdown
from fastapi_assistant.sandbox import Outcome

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "eval" / "sandbox" / "runner.py"

ROUTE = "@app.get('/items')\ndef read(limit: int = 1):\n    return limit\n"
APP = "from fastapi import FastAPI\napp = FastAPI()\n"


# -- the program in the container (these snippets are ours, so they may run here) --------
@pytest.fixture
def runner(tmp_path):
    def run(code: str, context: str = "") -> Outcome:
        done = subprocess.run(
            [sys.executable, "-I", str(RUNNER)],
            input=json.dumps({"code": code, "context": context}).encode(),
            capture_output=True,
            cwd=tmp_path,
            timeout=60,
            check=True,
        )
        return Outcome(**json.loads(done.stdout))

    return run


def test_code_that_works(runner):
    assert runner(APP + ROUTE + "print('hello')\n") == Outcome("ok")


def test_openapi_finds_what_running_the_file_does_not(runner):
    # The name in the annotation is looked up when FastAPI describes the route.
    code = APP + "@app.get('/')\ndef read() -> 'Missing':\n    return 1\n"
    assert runner(code).status == "error"


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        ("from fastapi import RedirectResponse", "ImportError"),
        (APP + "\nraise ValueError('a | b')", "ValueError: a | b (line 4)"),
        ("def f(:\n    pass", "SyntaxError"),
        ("Depends(1)", "NameError"),
        ("import sys\nsys.exit(3)", "SystemExit: 3 (line 2)"),
        # The variable is missing too, but no value of it makes this work.
        ("import os\nKEY = os.environ['NO_SUCH_KEY_XYZ']\nDepends(1)", "NameError"),
        ("import os\nKEY = os.environ['NO_SUCH_KEY_XYZ']\n(lambda: 1)(a=KEY)", "TypeError"),
    ],
)
def test_code_that_fails(runner, code, reason):
    outcome = runner(code)
    assert outcome.status == "error"
    assert reason in outcome.reason


@pytest.mark.parametrize(
    ("code", "needs"),
    [
        ("import not_a_package_xyz", "the module not_a_package_xyz"),
        ("from main import app", "the module main"),
        (
            "import os\nassert os.environ['NO_SUCH_KEY_XYZ'].startswith('postgresql://')",
            "the environment variable NO_SUCH_KEY_XYZ",
        ),
        ("open('certificate.pem')", "a file"),
        (
            "from fastapi.staticfiles import StaticFiles\nStaticFiles(directory='no/such')",
            "a file",
        ),
        (
            "from pydantic_settings import BaseSettings\n"
            "class Settings(BaseSettings):\n    api_token_xyz: list[int]\nSettings()",
            "the environment variable api_token_xyz",
        ),
        ("raise ConnectionRefusedError()", "the network"),
        ("raise RuntimeError('could not resolve db: Failure in name resolution')", "the network"),
    ],
)
def test_code_that_needs_something_is_not_judged(runner, code, needs):
    assert runner(code) == Outcome("not_scored", f"needs {needs}")


def test_an_answer_may_leave_out_the_app_and_what_the_question_shows(runner):
    assert runner(ROUTE) == Outcome("ok")
    context = "from pydantic import BaseModel\nclass Item(BaseModel):\n    name: str\n"
    code = "@app.post('/items')\ndef create(item: Item):\n    return item\n"
    assert runner(code).status == "error"
    assert runner(code, context) == Outcome("ok")
    # The question itself shows only a part: the answer cannot be blamed for that.
    assert runner(code, "class Item(Base):\n    name: str\n").status == "not_scored"
    # A mistake that has nothing to do with what the question leaves out still counts.
    wrong = "@app.get('/')\ndef read():\n    return 1\napp.no_such_thing()\n"
    outcome = runner(wrong, "class Item(Base):\n    name: str\n")
    assert outcome.status == "error" and "AttributeError" in outcome.reason


def test_a_missing_environment_variable_gets_a_value(runner):
    code = "import os\nfrom pydantic_settings import BaseSettings\n"
    code += "KEY = os.environ['NO_SUCH_KEY_XYZ']\n"
    code += (
        "class Settings(BaseSettings):\n    api_token_xyz: str\n    limit_xyz: int\nSettings()\n"
    )
    assert runner(code) == Outcome("ok")


def test_a_test_may_import_the_app_by_its_file_name(runner):
    code = APP + ROUTE + "from fastapi.testclient import TestClient\nfrom main import app\n"
    assert runner(code + "assert TestClient(app).get('/items').json() == 1\n") == Outcome("ok")


def test_starting_a_server_does_not_block(runner):
    code = APP + "import asyncio, uvicorn\nuvicorn.run(app)\n"
    code += "asyncio.run(uvicorn.Server(uvicorn.Config(app)).serve())\n"
    assert runner(code) == Outcome("ok")


# -- starting it -------------------------------------------------------------------------
def test_the_container_is_closed(monkeypatch):
    seen = {}

    def fake(command, **kwargs):
        seen["command"], seen["input"] = command, kwargs["input"]
        return subprocess.CompletedProcess(command, 0, b'{"status": "ok", "reason": ""}', b"")

    monkeypatch.setattr(subprocess, "run", fake)
    assert sandbox.run_in_container("x = 1", "y = 2", image="img") == Outcome("ok")
    assert json.loads(seen["input"]) == {"code": "x = 1", "context": "y = 2"}
    command = seen["command"]
    assert command[:3] == ["docker", "run", "--rm"] and command[-1] == "img"
    for limit in ("--network=none", "--read-only", "--cap-drop=ALL", "--pids-limit=64"):
        assert limit in command
    assert not [a for a in command if a.startswith(("-v", "--volume", "--mount", "-e", "--env"))]


@pytest.mark.parametrize(("code", "stdout"), [(137, b""), (0, b"not json"), (0, b"{}")])
def test_code_that_ends_the_container_counts_as_failed(monkeypatch, code, stdout):
    done = subprocess.CompletedProcess([], code, stdout, b"")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: done)
    outcome = sandbox.run_in_container("x")
    assert outcome.score == 0.0 and f"exit code {code}" in outcome.reason


def test_a_broken_docker_is_not_the_answers_fault(monkeypatch):
    done = subprocess.CompletedProcess([], 125, b"", b"no such image")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: done)
    with pytest.raises(sandbox.SandboxError, match="no such image"):
        sandbox.run_in_container("x")


ITEMS = [
    EvalItem(id="a", instruction="q", output="```python\ngood\n```"),
    EvalItem(id="b", instruction="q", output="```python\ngood\n```", input="given"),
    EvalItem(id="c", instruction="q", output="no code"),
]


def fake_run(code: str, context: str) -> Outcome:
    if "good" in code:
        return Outcome("ok")
    return Outcome("error", "ValueError: `@x` | y") if "bad" in code else Outcome("not_scored", "z")


def report(*answers: str) -> dict:
    rows = [{"id": i.id, "answer": a} for i, a in zip(ITEMS, answers, strict=True)]
    return {"summary": {}, "by_category": {}, "items": rows}


def test_score_report():
    result = report("```python\ngood\n```\ntext\n```python\nmore\n```", "```\nbad\n```", "no code")
    sandbox.score_report(result, ITEMS, fake_run)
    assert [r["code_runs"] for r in result["items"]] == [1.0, 0.0, None]
    assert result["summary"]["code_runs"] == 0.5
    text = render_markdown(result)
    assert "| b | `ValueError: '@x' \\| y` |" in text
    assert "could not be tried" not in text


def test_the_blocks_of_an_answer_run_together_with_the_context_at_hand():
    seen = []
    answers = [("b", "```python\none\n```\n\n```python\ntwo\n```")]
    sandbox.run_answers(answers, ITEMS, lambda *task: seen.append(task) or Outcome("ok"))
    assert seen == [("one\n\n\ntwo\n", "given")]


def test_references_must_run():
    assert set(sandbox.check_references(ITEMS, fake_run)) == {"a", "b"}
    broken = [*ITEMS, EvalItem(id="d", instruction="q", output="```python\nbad\n```")]
    with pytest.raises(sandbox.SandboxError, match="d: ValueError"):
        sandbox.check_references(broken, fake_run)


def test_run_code_and_gate_commands(tmp_path, monkeypatch, capsys):
    data = tmp_path / "eval.jsonl"
    data.write_text(
        "\n".join(
            json.dumps({"id": i.id, "instruction": i.instruction, "output": i.output})
            for i in ITEMS
        ),
        encoding="utf-8",
    )
    path = tmp_path / "report.json"
    first = report("```python\ngood\n```", "```\nbad\n```", "")
    first["summary"]["score"] = 0.5
    path.write_text(json.dumps(first), encoding="utf-8")
    monkeypatch.setattr(
        sandbox, "run_in_container", lambda code, context, *, image: fake_run(code, context)
    )
    with pytest.raises(SystemExit) as done:
        main(["run-code", str(path), "--data", str(data)])
    assert done.value.code == 0
    assert json.loads(path.read_text(encoding="utf-8"))["summary"]["code_runs"] == 0.5

    for minimum, code in (("0.4", 0), ("0.6", 1)):
        markdown = tmp_path / "report.md"
        with pytest.raises(SystemExit) as done:
            main(["gate", str(path), "--markdown", str(markdown), "--min-score", minimum])
        assert done.value.code == code
        assert "| code_runs | 0.5 | - | - |" in markdown.read_text(encoding="utf-8")
    assert "GATE FAILED" in capsys.readouterr().err

    best = tmp_path / "best.json"
    updated = first | {"meta": {"model_version": "v1"}}
    updated["summary"]["items"] = 3
    path.write_text(json.dumps(updated), encoding="utf-8")
    with pytest.raises(SystemExit) as done:
        main(["gate", str(path), "--best", str(best), "--update-best"])
    assert done.value.code == 0
    assert json.loads(best.read_text(encoding="utf-8"))["model_version"] == "v1"

    monkeypatch.setattr(sandbox, "run_in_container", lambda *a, **k: Outcome("error", "broken"))
    with pytest.raises(SystemExit) as done:
        main(["run-code", str(path), "--data", str(data)])
    assert done.value.code == 1


def test_the_container_has_the_versions_of_production():
    def pins(path: str) -> dict[str, str]:
        text = (ROOT / path).read_text(encoding="utf-8")
        return dict(re.findall(r"^([a-z0-9-]+)==([^ ;]+)", text, re.M))

    production, container = pins("requirements/serve.txt"), pins("eval/sandbox/requirements.txt")
    shared = production.keys() & container.keys()
    assert {"fastapi", "starlette", "pydantic", "httpx", "uvicorn"} <= shared
    assert {n: container[n] for n in shared} == {n: production[n] for n in shared}
