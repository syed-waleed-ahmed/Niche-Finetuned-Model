"""The API reference of the installed FastAPI, Starlette, Pydantic, HTTPX and Uvicorn.

The reference pages of the FastAPI documentation are generated on the website, so the
repository that the index is built from does not have them. What they show is in the
installed packages: the description of every argument. This module reads it there, which
also makes it fit the installed version.

An answer often depends on a single argument, such as ``redirect_slashes``, that no example
in the documentation uses. So every documented argument is an entry of its own.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import re
import textwrap
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from typing import Any, is_typeddict

from annotated_doc import Doc

# Where a reader imports from. The first place that has a name counts.
MODULES = (
    "fastapi",
    "fastapi.responses",
    "fastapi.security",
    "fastapi.sse",
    "fastapi.middleware.cors",
    "fastapi.middleware.gzip",
    "fastapi.middleware.httpsredirect",
    "fastapi.middleware.trustedhost",
    "fastapi.staticfiles",
    "fastapi.templating",
    "fastapi.testclient",
    "fastapi.encoders",
    "fastapi.exceptions",
    "fastapi.exception_handlers",
    "fastapi.concurrency",
    "fastapi.routing",
    "fastapi.openapi.utils",
    "fastapi.openapi.docs",
    "starlette.middleware",
    "starlette.middleware.base",
    "starlette.middleware.sessions",
    "starlette.background",
    "starlette.convertors",
    "starlette.datastructures",
    "starlette.exceptions",
    "starlette.websockets",
    "pydantic",
    "pydantic_settings",
    "httpx",
    "uvicorn",
)


@dataclass(frozen=True)
class Reference:
    """One callable, or one argument of it if ``argument`` is set.

    ``owner`` is the import path of the class or function and ``method`` a method of it.
    """

    owner: str
    method: str = ""
    argument: str = ""
    default: str = ""
    description: str = ""

    @cached_property
    def name(self) -> str:
        return self.owner.rpartition(".")[2] + (f".{self.method}" if self.method else "")

    def text(self) -> str:
        """What is searched."""
        return f"{self.name} {self.argument} {self.description}".strip()


def _first_sentences(text: str, limit: int = 200) -> str:
    """The first paragraph on one line, up to about ``limit`` characters."""
    paragraphs = re.split(r"\n\s*\n", inspect.cleandoc(text).strip())
    # Pydantic starts many with a box: '!!! abstract "Usage Documentation"' and a link.
    plain = [p for p in paragraphs if not p.startswith(("!!!", "```", "///"))] or [""]
    line = " ".join(re.sub(r"\[([^\]]+)\](?:\([^)]*\)|\[[^\]]*\])", r"\1", plain[0]).split())
    if len(line) <= limit:
        return line
    end = line.rfind(". ", 0, limit)
    return line[: end + 1] if end > 40 else line[:limit].rsplit(" ", 1)[0] + " ..."


def _annotated(parameter: inspect.Parameter) -> str:
    """FastAPI: ``Annotated[..., Doc("...")]``."""
    for item in getattr(parameter.annotation, "__metadata__", ()):
        if isinstance(item, Doc):
            return _first_sentences(item.documentation)
    return ""


# HTTPX: "* **timeout** - *(optional)* The timeout configuration", and Pydantic: "Args:"
# followed by "    alias: The alias for the field."
_LISTED = re.compile(r"^[ \t]*\* \*\*(?P<name>\w+)\*\* - (?:\*\([^)]*\)\* )?(?P<text>.+)$", re.M)
_ARGS = re.compile(r"^(?:Args|Attributes|Parameters):\n(?P<body>(?:[ \t]+.*\n?|\n)+)", re.M)
_ARG = re.compile(r"^ {4}(?P<name>\w+)(?: \([^)]*\))?: (?P<text>.+(?:\n {5,}.+)*)", re.M)


def _in_docstring(docstring: str) -> dict[str, str]:
    found = {m["name"]: m["text"] for m in _LISTED.finditer(docstring)}
    for section in _ARGS.finditer(docstring):
        found |= {m["name"]: m["text"] for m in _ARG.finditer(section["body"])}
    return {name: _first_sentences(text) for name, text in found.items()}


def _command_line_help() -> dict[str, str]:
    """Uvicorn describes its settings only as options of its command."""
    from uvicorn.main import main

    return {
        str(option.name): _first_sentences(str(option.help))
        for option in main.params
        if getattr(option, "help", None)
    }


def _settings(cls: type) -> dict[str, str]:
    """The keys of a TypedDict such as ConfigDict, which only the source describes."""
    try:
        (tree,) = ast.parse(textwrap.dedent(inspect.getsource(cls))).body
    except (OSError, TypeError, SyntaxError, ValueError):
        return {}
    body = tree.body if isinstance(tree, ast.ClassDef) else []
    found: dict[str, str] = {}
    name = ""
    for node in body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
            found[name] = ""
        elif name and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            found[name] = _first_sentences(str(node.value.value))
            name = ""
    return found


def _default(value: Any) -> str:
    """How a default is written, or nothing if that would not help."""
    if isinstance(value, (bool, int, float, str)) or value is None:
        return repr(value)
    return ""


def _references(owner: str, method: str, target: Any, known: dict[str, str]) -> Iterator[Reference]:
    docstring = inspect.getdoc(target) or ""
    described = known | _in_docstring(docstring)
    summary = _first_sentences(docstring) if docstring else ""
    yield Reference(owner, method, description=summary)
    if is_typeddict(target):
        for base in (target, *getattr(target, "__orig_bases__", ())):
            for name, text in _settings(base).items():
                yield Reference(owner, method, name, description=text)
        return
    try:
        parameters = inspect.signature(target).parameters.values()
    except (TypeError, ValueError):
        return
    for parameter in parameters:
        if parameter.name in ("self", "cls") or parameter.name.startswith("_"):
            continue
        if parameter.kind in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL):
            continue
        if hasattr(target, "__deprecated__") or "deprecated" in str(parameter.annotation)[:4000]:
            continue
        description = _annotated(parameter) or described.get(parameter.name, "")
        if method and not description:  # seen with the method; not worth an entry
            continue
        yield Reference(
            owner,
            method,
            parameter.name,
            _default(parameter.default) if parameter.default is not parameter.empty else "",
            description,
        )


def read_reference() -> list[Reference]:
    """Every public class, function, method and argument, each once."""
    found: dict[int, tuple[str, Any]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in MODULES:
            try:
                module = importlib.import_module(name)
            except ImportError:  # needs a package that is not installed
                continue
            root = name.partition(".")[0]
            for attribute in getattr(module, "__all__", None) or dir(module):
                value = getattr(module, attribute, None)
                if attribute.startswith("_") or not callable(value):
                    continue
                origin = str(getattr(value, "__module__", "")).partition(".")[0]
                # FastAPI passes on what is in Starlette. What else a module has imported
                # for itself is not its API.
                if origin == root or (root == "fastapi" and origin == "starlette"):
                    found.setdefault(id(value), (f"{name}.{attribute}", value))
        uvicorn_help = _command_line_help()
        references: list[Reference] = []
        for path, value in found.values():
            known = uvicorn_help if path.startswith("uvicorn.") else {}
            references += _references(path, "", value, known)
            if inspect.isclass(value):
                for name, member in vars(value).items():
                    if name.startswith("_") or hasattr(member, "__deprecated__"):
                        continue
                    member = getattr(member, "__func__", member)
                    if inspect.isfunction(member):
                        references += _references(path, name, member, {})
                    elif isinstance(member, property):
                        text = _first_sentences(member.__doc__ or "")
                        references.append(Reference(path, name, description=text))
    # get(), post() and the others have the same arguments, and so have Query(), Path() and
    # Header(). One entry stands for all.
    unique: dict[tuple[str, str, str], Reference] = {}
    for reference in references:
        same = reference.description or f"{reference.owner}.{reference.method}"
        of = "" if reference.argument else reference.name
        unique.setdefault((of, reference.argument, same), reference)
    return list(unique.values())
