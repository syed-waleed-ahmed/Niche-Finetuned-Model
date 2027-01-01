"""What is reported to Sentry and what a report carries, with the SDK that is installed."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

PRIVATE = (
    "PRIVATE-QUESTION",
    "PRIVATE-PROMPT",
    "PRIVATE-KEY",
    "PRIVATE-COOKIE",
    "PRIVATE-QUERY",
    "203.0.113.7",
)
# The SDK patches the web framework for the life of a process, so it gets one of its own.
# Port 9 takes nothing, and the report is caught before it is sent: none leaves the computer.
REPORTS = """
import json

import sentry_sdk
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import BaseModel

from fastapi_assistant.api import _init_sentry
from fastapi_assistant.config import Settings

_init_sentry(Settings(_env_file=None, sentry_dsn="http://key@127.0.0.1:9/1"))
events = []
sentry_sdk.get_client().options["before_send"] = lambda event, hint: events.append(event)
app = FastAPI()


class Ask(BaseModel):
    question: str


@app.post("/generate")
async def generate(ask: Ask):
    prompt = "PRIVATE-" + "PROMPT " + ask.question
    raise RuntimeError("the engine failed")


@app.post("/raw")
async def raw(request: Request):
    prompt = "PRIVATE-" + "PROMPT " + (await request.json())["question"]
    raise RuntimeError("the engine failed")


client = TestClient(app, raise_server_exceptions=False)
client.cookies.set("visitor", "PRIVATE-COOKIE")
codes = [
    client.post(
        path + "?session=PRIVATE-QUERY",
        json={"question": "PRIVATE-QUESTION"},
        headers={"Authorization": "Bearer PRIVATE-KEY", "X-Forwarded-For": "203.0.113.7"},
    ).status_code
    for path in ("/generate", "/raw")
]
print(json.dumps({"codes": codes, "events": events}, default=str))
"""
# The service itself: first while its model loads, then with a model that fails.
SERVICE = """
import json

import sentry_sdk
from conftest import FakeEngine
from fastapi.testclient import TestClient

from fastapi_assistant.api import create_app
from fastapi_assistant.config import Settings

settings = Settings(
    _env_file=None, warmup_on_startup=False, sentry_dsn="http://key@127.0.0.1:9/1"
)
loading = create_app(settings, engine=FakeEngine(loaded=False))
failing = create_app(settings, engine=FakeEngine(fail_generate=True))
events = []
sentry_sdk.get_client().options["before_send"] = lambda event, hint: events.append(event)
codes = [TestClient(loading).get("/ready").status_code]
counts = [len(events)]
for stream in (False, True):
    ask = {"question": "PRIVATE-QUESTION?", "stream": stream}
    codes.append(TestClient(failing).post("/generate", json=ask).status_code)
    counts.append(len(events))
print(json.dumps({"codes": codes, "counts": counts, "events": events}, default=str))
"""


def run(code: str) -> dict:
    ran = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        cwd=Path(__file__).parent,
    )
    assert ran.returncode == 0, ran.stderr[-2000:]
    return json.loads(ran.stdout.splitlines()[-1])


def test_a_report_has_the_error_and_nothing_of_the_request() -> None:
    pytest.importorskip("sentry_sdk")
    report = run(REPORTS)
    assert report["codes"] == [500, 500]
    # Without a report there would be nothing to look through.
    assert len(report["events"]) == 2
    sent = json.dumps(report["events"])
    assert "RuntimeError" in sent
    assert "the engine failed" in sent
    assert "/generate" in sent
    assert [text for text in PRIVATE if text in sent] == []
    for event in report["events"]:
        assert set(event["request"]) <= {"method", "url", "headers"}
        assert not event["request"].get("headers")
        frames = [
            f for error in event["exception"]["values"] for f in error["stacktrace"]["frames"]
        ]
        assert frames
        assert [frame["function"] for frame in frames if "vars" in frame] == []


def test_a_failure_is_reported_once_and_a_start_not_at_all() -> None:
    pytest.importorskip("sentry_sdk")
    report = run(SERVICE)
    # A stream has begun with a 200 when the model fails.
    assert report["codes"] == [503, 500, 200]
    assert report["counts"] == [0, 1, 2]
    for event in report["events"]:
        sent = json.dumps(event)
        assert "generation exploded" in sent
        assert "PRIVATE-QUESTION" not in sent
