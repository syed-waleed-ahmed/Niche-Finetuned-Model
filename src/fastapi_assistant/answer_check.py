"""What the reader of an answer should know before copying its code.

:func:`check_answer` puts the findings of :mod:`.apicheck` into a form for people: what does
not exist, which names like it do, and the right import where only one can be meant. It also
finds imports that the answer forgot, and code that does not parse.

It finds what is certainly wrong. An answer without a finding can still be wrong, and most
often is not complete: on the 96 development questions, 9 of the 57 answers without a finding
and with code that did not fail were fully right. So nobody may be told that an answer passed.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import inspect
import re
import threading
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache

from .apicheck import UNPARSABLE, Finding, ProblemKind, check_code, library_versions
from .code_blocks import CodeBlock, python_blocks

MISSING_IMPORT = "missing_import"
INVALID_CODE = "invalid_code"

# How many names like the wrong one are shown.
MAX_SIMILAR = 3


@dataclass(frozen=True)
class Problem:
    kind: str  # a ProblemKind, MISSING_IMPORT or INVALID_CODE
    message: str
    similar: list[str] = field(default_factory=list)  # names that exist, the most alike first
    fix: str | None = None  # an import line, only where no other can be meant


@dataclass(frozen=True)
class AnswerCheck:
    fastapi_version: str
    problems: list[Problem]


# check_code silences warnings for the whole process while it runs.
_lock = threading.Lock()


def check_answer(answer: str) -> AnswerCheck | None:
    """Check the Python code in ``answer``. None if it has none."""
    blocks = python_blocks(answer)
    return _check(blocks) if blocks else None


def check_source(code: str, max_problems: int) -> AnswerCheck:
    """Check Python code that no answer is around, and explain at most ``max_problems``."""
    return _check([CodeBlock(code, tagged=True)], max_problems)


def _check(blocks: Sequence[CodeBlock], max_problems: int | None = None) -> AnswerCheck:
    with _lock:
        findings = check_code([block.code for block in blocks]).findings
        problems = [_explain(finding) for finding in findings[:max_problems]]
        problems += _invalid_code(blocks)
        # An import that names something else than it should is reported already.
        known = {finding.name for finding in findings}
        problems += [p for name, p in _missing_imports(blocks).items() if name not in known]
    return AnswerCheck(library_versions()["fastapi"], problems[:max_problems])


# -- what can be imported -------------------------------------------------------------
# Where the documentation imports from, the first place first.
_PUBLIC_MODULES = (
    "fastapi",
    "fastapi.responses",
    "fastapi.security",
    "fastapi.sse",
    "fastapi.encoders",
    "fastapi.exceptions",
    "fastapi.exception_handlers",
    "fastapi.concurrency",
    "fastapi.staticfiles",
    "fastapi.templating",
    "fastapi.testclient",
    "fastapi.routing",
    "fastapi.middleware",
    "fastapi.middleware.cors",
    "fastapi.middleware.gzip",
    "fastapi.middleware.httpsredirect",
    "fastapi.middleware.trustedhost",
    "fastapi.openapi.docs",
    "fastapi.openapi.utils",
    "starlette.middleware.base",
    "pydantic",
    "pydantic_settings",
    "httpx",
)


@lru_cache(maxsize=1)
def _importable() -> dict[str, list[str]]:
    """Every class and function that these modules offer, and where from."""
    found = {
        "status": ["fastapi"],  # a module
        # Needs itsdangerous, which is not installed here.
        "SessionMiddleware": ["starlette.middleware.sessions"],
    }
    for module_name in _PUBLIC_MODULES:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                module = importlib.import_module(module_name)
        except ImportError:  # an optional dependency, or a module of a newer version
            continue
        root = module_name.split(".")[0]
        for name in getattr(module, "__all__", None) or vars(module):
            value = getattr(module, name, None)
            if name.startswith("_") or not (inspect.isclass(value) or inspect.isfunction(value)):
                continue
            home = (getattr(value, "__module__", None) or "").split(".")[0]
            # FastAPI's modules also hold what they import from Pydantic for themselves.
            if home == root or (root == "fastapi" and home == "starlette"):
                found.setdefault(name, []).append(module_name)
    return found


# -- names that are like the wrong one --------------------------------------------------
_NAME_PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
# Two names that share only these have nothing to do with each other.
_COMMON_PARTS = frozenset(
    "add async class default get is max min model on response set to use".split()
)


def _parts(name: str) -> set[str]:
    """``max_request_size`` -> {max, request, size}; ``retries`` and ``retry`` are the same."""
    found = set()
    for part in _NAME_PART.findall(name):
        part = part.lower()
        if part.endswith("ies"):
            part = part[:-3] + "y"
        elif part.endswith("s") and not part.endswith("ss"):
            part = part[:-1]
        found.add(part)
    return found


def _similar(name: str, among: Iterable[str]) -> list[str]:
    """The names in ``among`` that share a telling word with ``name``, or differ by a typo."""
    parts = _parts(name)
    ranked = []
    for other in among:
        ratio = SequenceMatcher(None, name.lower(), other.lower()).ratio()
        shared = parts & _parts(other)
        telling = shared - _COMMON_PARTS or (shared == parts and len(parts) > 1)
        if ratio >= 0.8 or (telling and len(shared) * 2 >= len(parts)):
            ranked.append((-len(shared), -ratio, other))
    return [other for _, _, other in sorted(ranked)[:MAX_SIMILAR]]


def _explain(finding: Finding) -> Problem:
    if finding.kind is not ProblemKind.UNKNOWN_NAME:
        return Problem(finding.kind, finding.message, _similar(finding.name, finding.known))
    if not finding.module:  # a whole module
        return Problem(finding.kind, finding.message)
    places = _importable().get(finding.name)
    if places:
        return Problem(finding.kind, finding.message, fix=_import_line(finding.name, places))
    root = finding.module.split(".")[0]
    among = [n for n, modules in _importable().items() if modules[0].split(".")[0] == root]
    return Problem(finding.kind, finding.message, _similar(finding.name, among))


def _import_line(name: str, places: Sequence[str]) -> str:
    return f"from {places[0]} import {name}"


# -- code that cannot run as it is ------------------------------------------------------
def _invalid_code(blocks: Sequence[CodeBlock]) -> list[Problem]:
    problems = []
    for number, block in enumerate(blocks, start=1):
        if not block.tagged:  # may be a shell command or a listing
            continue
        where = f"Code block {number}" if len(blocks) > 1 else "The code"
        try:
            ast.parse(block.code)
        except SyntaxError as exc:
            line = f" (line {exc.lineno}: {exc.msg})" if exc.lineno else ""
            problems.append(Problem(INVALID_CODE, f"{where} is not valid Python{line}"))
        except UNPARSABLE:
            problems.append(Problem(INVALID_CODE, f"{where} cannot be parsed"))
    return problems


# From the standard library, only names that stand for one thing in a FastAPI answer.
_STANDARD = {
    **dict.fromkeys(("Annotated", "Any", "Literal", "Optional", "Union"), "typing"),
    **dict.fromkeys(("asynccontextmanager", "contextmanager"), "contextlib"),
}
_STANDARD_MODULES = frozenset("asyncio json logging os secrets uuid".split())
# pathlib has a Path too, and the others are likely names for the reader's own classes.
_AMBIGUOUS = frozenset("Client File Headers Path URL".split())
# Clear, unless the answer also uses the library that has the same name.
_AMBIGUOUS_WITH = {"Field": "sqlmodel", "Request": "httpx", "Response": "httpx"}


def _missing_imports(blocks: Sequence[CodeBlock]) -> dict[str, Problem]:
    """What the code uses without an import, where it is clear what is meant."""
    try:
        nodes = [node for block in blocks for node in ast.walk(ast.parse(block.code))]
    except UNPARSABLE:  # the rest could be in the broken block
        return {}
    bound = set(dir(builtins))
    imported = set()
    used: dict[str, None] = {}
    as_module = set()
    for node in nodes:
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                used.setdefault(node.id)
            else:
                bound.add(node.id)
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            as_module.add(node.value.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names]
            if "*" in names:
                return {}
            bound |= {alias.asname or alias.name.split(".")[0] for alias in node.names}
            modules = names if isinstance(node, ast.Import) else [node.module or ""]
            imported |= {module.split(".")[0] for module in modules}
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bound.add(node.rest)
    problems = {}
    for name in used:
        line = None if name in bound else _certain_import(name, imported, name in as_module)
        if line:
            problems[name] = Problem(MISSING_IMPORT, f"{name} is used but not imported", fix=line)
    return problems


def _certain_import(name: str, imported: set[str], as_module: bool) -> str | None:
    if name in _STANDARD:
        return f"from {_STANDARD[name]} import {name}"
    if name in _STANDARD_MODULES or name in ("httpx", "uvicorn"):
        return f"import {name}" if as_module else None
    if name in _AMBIGUOUS or _AMBIGUOUS_WITH.get(name) in imported:
        return None
    places = _importable().get(name)
    # Of HTTPX only the classes: `get`, `request` and `stream` are ordinary words.
    if not places or (places[0] == "httpx" and not name[0].isupper()):
        return None
    return _import_line(name, places)
