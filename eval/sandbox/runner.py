"""Runs the code of one answer and says whether it works.

This is the program inside the container that ``fastapi-assistant run-code`` starts for
every answer. It reads ``{"code": ..., "context": ...}`` from stdin and writes one JSON
object to stdout, ``{"status": ..., "reason": ...}``, where the status is

* ``ok``: the code runs from top to bottom, and FastAPI can describe every app and router
  in it (``app.openapi()``), which is when it looks at most of the route declarations;
* ``error``: it does not;
* ``not_scored``: it could not be tried, because it needs something that is not part of
  the answer: another package, an environment variable, a file, or the network.

Running is not the same as being right: no request is sent to the app.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
import types
from importlib.util import find_spec

FILENAME = "<answer>"
#: The answer is one file. Its tests import it by the name the FastAPI documentation uses.
MODULE = "main"
#: Folders that examples expect next to the program.
FOLDERS = ("static", "templates", "uploads", "data")
#: What an answer about one route may leave out.
APP = "from fastapi import FastAPI\napp = FastAPI()"


def _subclasses(cls: type) -> set[type]:
    return {cls}.union(*(_subclasses(c) for c in cls.__subclasses__()))


def _missing_settings(exc: BaseException) -> list[str]:
    """The settings without a value, when a ``BaseSettings`` class stopped the code."""
    from pydantic import ValidationError
    from pydantic_settings import BaseSettings

    if not isinstance(exc, ValidationError):
        return []
    if exc.title not in {cls.__name__ for cls in _subclasses(BaseSettings)}:
        return []
    return [str(e["loc"][-1]) for e in exc.errors() if e["type"] == "missing" and e["loc"]]


def _needs(exc: BaseException) -> str | None:
    """What the code needs from its surroundings, when that is why it stopped."""
    if isinstance(exc, ImportError) and exc.name:
        root = exc.name.partition(".")[0]
        if root == MODULE or find_spec(root) is None:
            return f"the module {root}"
    text = str(exc)
    if isinstance(exc, AssertionError) and text.endswith("could not be found."):
        return "an installed package"  # StaticFiles(packages=...)
    if isinstance(exc, KeyError):
        frames = traceback.extract_tb(exc.__traceback__)
        if frames and frames[-1].filename in ("<frozen os>", os.__file__):
            return f"the environment variable {exc.args[0]}"
    if missing := _missing_settings(exc):
        return f"the settings {', '.join(missing)}"
    if isinstance(exc, ConnectionError) or type(exc).__name__ in (
        "ConnectError",
        "ConnectTimeout",
        "ConnectionError",
        "gaierror",
    ):
        return "the network"
    if isinstance(exc, FileNotFoundError):
        return "a file"
    return None


def _describe(namespace: dict) -> None:
    """Let FastAPI build the OpenAPI schema of what the code defines."""
    from fastapi import APIRouter, FastAPI

    values = list(namespace.values())
    apps = [v for v in values if isinstance(v, FastAPI)]
    if not apps:
        app = FastAPI()
        for router in (v for v in values if isinstance(v, APIRouter)):
            app.include_router(router)
        apps = [app]
    for app in apps:
        app.openapi()


def _execute(code: str) -> None:
    module = types.ModuleType(MODULE)
    module.__dict__["__file__"] = os.path.abspath("main.py")
    sys.modules[MODULE] = module  # pydantic looks up names in annotations here
    exec(compile(code, FILENAME, "exec"), module.__dict__)
    _describe(module.__dict__)


def _leaves_out(exc: BaseException) -> bool:
    return isinstance(exc, NameError) or (isinstance(exc, ImportError) and exc.name == MODULE)


def _attempt(code: str, context: str) -> None:
    try:
        _execute(code)
        return
    except Exception as exc:
        # An answer may leave out what the question already shows, and the app itself.
        if not _leaves_out(exc):
            raise
        before = [APP, context] if context else [APP] if getattr(exc, "name", "") == "app" else []
        if not before:
            raise
    _execute("\n\n".join([*before, code]))


def _complete(context: str) -> bool:
    try:
        _execute("\n\n".join([APP, context]))
    except Exception:
        return False
    return True


async def _do_not_serve(*args: object, **kwargs: object) -> None:
    """In place of a server: it would never return."""


def _reason(exc: BaseException) -> str:
    text = " ".join(str(exc).split())[:200]
    lines = [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == FILENAME]
    if isinstance(exc, SyntaxError):
        lines = [exc.lineno]
    return f"{type(exc).__name__}: {text}" + (f" (line {lines[-1]})" if lines else "")


def run(code: str, context: str = "") -> dict[str, str]:
    """The outcome for ``code``; ``context`` is the code that the question gave."""
    import uvicorn

    uvicorn.run = lambda *args, **kwargs: None
    uvicorn.Server.serve = _do_not_serve
    for folder in FOLDERS:
        os.makedirs(folder, exist_ok=True)
    try:
        _attempt(code, context)
    except (Exception, SystemExit) as exc:
        if needs := _needs(exc):
            return {"status": "not_scored", "reason": f"needs {needs}"}
        if context and _leaves_out(exc) and not _complete(context):
            return {"status": "not_scored", "reason": "needs more than the question shows"}
        return {"status": "error", "reason": _reason(exc)}
    return {"status": "ok", "reason": ""}


def main() -> None:
    task = json.load(sys.stdin)
    # What the code prints must not mix with the result.
    result = os.dup(1)
    quiet = os.open(os.devnull, os.O_WRONLY)
    os.dup2(quiet, 1)
    os.dup2(quiet, 2)
    outcome = run(task["code"], task.get("context") or "")
    os.write(result, json.dumps(outcome).encode())
    os._exit(0)  # do not wait for threads that the code started


if __name__ == "__main__":
    main()
