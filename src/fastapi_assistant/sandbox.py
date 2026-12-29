"""Runs the code of evaluated answers, each in a closed container of its own.

The code comes from a model, so nobody has read it. It never runs in this process or on
this machine directly: every answer gets a new Docker container without a network,
privileges, or a file system it can write to, and with limits on memory, processes and
time. ``eval/sandbox`` holds the image and the program inside it, which decides whether
the code works (:mod:`runner <eval.sandbox.runner>`).

:func:`score_report` writes the outcome to the report of ``fastapi-assistant eval``:
``code_runs`` is 1 or 0 for each answer with Python code, and null where the code needs
something the answer does not have, for example another package or a database.
"""

from __future__ import annotations

import json
import os
import subprocess
import uuid
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .code_blocks import extract_code_blocks
from .evaluation import EvalItem, mean

IMAGE = "fastapi-assistant-sandbox"
#: Reference answers are right, so nearly all of them have to run. If they do not, the
#: container is broken, and what it says about a model means nothing.
MIN_REFERENCES = 0.95
#: More than the time limit inside the container (its Dockerfile), plus the start.
_TIMEOUT_S = 60.0
#: ``docker run`` could not start the program: no daemon, no image, no such command.
_DOCKER_FAILED = {125, 126, 127}

_LIMITS = (
    "--network=none",
    "--read-only",
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges",
    "--user=65534:65534",
    "--pids-limit=64",
    "--memory=512m",
    "--memory-swap=512m",
    "--cpus=1",
    "--log-driver=none",
    "--tmpfs=/work:rw,noexec,nosuid,nodev,size=16m,mode=1777",
    "--workdir=/work",
)


class SandboxError(RuntimeError):
    """The container could not do its work; this says nothing about the answer."""


@dataclass(frozen=True)
class Outcome:
    status: str  # "ok", "error" or "not_scored"
    reason: str = ""

    @property
    def score(self) -> float | None:
        return None if self.status == "not_scored" else float(self.status == "ok")


Run = Callable[[str, str], Outcome]


def docker_command(image: str, name: str) -> list[str]:
    return ["docker", "run", "--rm", "--interactive", f"--name={name}", *_LIMITS, image]


def run_in_container(code: str, context: str = "", *, image: str = IMAGE) -> Outcome:
    """Run ``code`` in a new container; ``context`` is the code that the question gave."""
    name = f"answer-{uuid.uuid4().hex}"
    try:
        done = subprocess.run(
            docker_command(image, name),
            input=json.dumps({"code": code, "context": context}).encode(),
            capture_output=True,
            timeout=_TIMEOUT_S,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SandboxError("Docker is not installed") from exc
    except subprocess.TimeoutExpired as exc:
        subprocess.run(["docker", "kill", name], capture_output=True, check=False)
        raise SandboxError("the container did not stop at its own time limit") from exc
    if done.returncode in _DOCKER_FAILED:
        raise SandboxError(done.stderr.decode(errors="replace").strip()[:500])
    try:
        answer = json.loads(done.stdout)
        return Outcome(str(answer["status"]), str(answer["reason"]))
    except (ValueError, KeyError, TypeError):
        # Killed by one of the limits, or the code ended the process itself.
        return Outcome("error", f"stopped without a result (exit code {done.returncode})")


def _code(text: str) -> str:
    """All Python of a text: its blocks belong to one program."""
    return "\n\n".join(extract_code_blocks(text))


def _context(item: EvalItem | None) -> str:
    """The code a question comes with, which usually has no fence around it."""
    if item is None:
        return ""
    return _code(item.input) or item.input


def run_answers(
    answers: Iterable[tuple[str, str]],
    items: Sequence[EvalItem],
    run: Run,
    *,
    workers: int | None = None,
) -> dict[str, Outcome]:
    """The outcome for each ``(item id, answer)`` that has Python code."""
    known = {item.id: item for item in items}
    tasks = {i: (code, _context(known.get(i))) for i, answer in answers if (code := _code(answer))}
    with ThreadPoolExecutor(workers or os.cpu_count() or 1) as pool:
        return dict(zip(tasks, pool.map(lambda task: run(*task), tasks.values()), strict=True))


def check_references(items: Sequence[EvalItem], run: Run) -> dict[str, Outcome]:
    """Run the reference answers. Raises when too few work to trust the container."""
    outcomes = run_answers(((item.id, item.output) for item in items), items, run)
    share = mean([outcome.score for outcome in outcomes.values()])
    if share is None or share < MIN_REFERENCES:
        failed = "; ".join(f"{i}: {o.reason}" for i, o in outcomes.items() if o.score != 1.0)
        raise SandboxError(f"only {share} of the reference answers run ({failed[:2000]})")
    return outcomes


def score_report(report: dict, items: Sequence[EvalItem], run: Run) -> None:
    """Fill in ``code_runs`` and ``run_problem`` for every answer in ``report``."""
    outcomes = run_answers(((i["id"], i["answer"]) for i in report["items"]), items, run)
    for row in report["items"]:
        outcome = outcomes.get(row["id"], Outcome("not_scored"))
        row["code_runs"] = outcome.score
        row["run_problem"] = outcome.reason
    report["summary"]["code_runs"] = mean([row["code_runs"] for row in report["items"]])
