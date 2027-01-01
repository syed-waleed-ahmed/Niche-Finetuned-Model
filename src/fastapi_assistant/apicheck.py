"""Check an answer's use of FastAPI and its companions against the installed versions.

A small model writes code that parses and reads well but imports a name FastAPI does
not have, or passes an argument that no function takes. :func:`check_code` finds those
places: imports, attributes and call arguments that the installed library would refuse.

The code of an answer is parsed, never executed. Only the libraries in ``CHECKED`` are
looked into, and only where it is certain what a name stands for: a name that is bound
to two different things anywhere in the answer, or to something of the reader's own, is
left alone. So a finding is reliable, while no finding does not prove the code right.
"""

from __future__ import annotations

import ast
import dis
import enum
import importlib
import importlib.metadata
import importlib.util
import inspect
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache, partial
from types import CodeType, FunctionType, ModuleType
from typing import Any

import pydantic

# Import name -> distribution. All of them are dependencies of this package.
CHECKED = {
    "fastapi": "fastapi",
    "starlette": "starlette",
    "pydantic": "pydantic",
    "pydantic_settings": "pydantic-settings",
    "httpx": "httpx",
    "uvicorn": "uvicorn",
}


# What ast.parse raises for code that is not Python, or is too deeply nested to parse.
UNPARSABLE = (SyntaxError, ValueError, RecursionError, MemoryError)


class ProblemKind(enum.StrEnum):
    UNKNOWN_NAME = "unknown_name"
    UNKNOWN_ARGUMENT = "unknown_argument"
    UNKNOWN_ATTRIBUTE = "unknown_attribute"
    WRONG_CALL = "wrong_call"


@dataclass(frozen=True)
class Finding:
    kind: ProblemKind
    message: str
    name: str = ""  # what does not exist: a name, or the dotted name of a module
    module: str = ""  # where the answer imports that name from
    known: frozenset[str] = frozenset()  # the arguments or attributes that do exist


@dataclass
class ApiCheck:
    """``findings`` is empty when nothing wrong was found in the ``blocks`` that parse."""

    blocks: int
    findings: list[Finding] = field(default_factory=list)

    @property
    def problems(self) -> list[str]:
        return [finding.message for finding in self.findings]


def library_versions() -> dict[str, str]:
    """The versions that :func:`check_code` compares with."""
    return {name: importlib.metadata.version(dist) for name, dist in CHECKED.items()}


def check_code(blocks: Sequence[str]) -> ApiCheck:
    """Check the Python code blocks of one answer together, as a reader uses them.

    Blocks that do not parse are skipped. Not for use in several threads at once, because
    it silences the deprecation warnings that looking up old names can cause.
    """
    trees = []
    for block in blocks:
        try:
            trees.append(ast.parse(block))
        except UNPARSABLE:
            continue
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            findings = _Checker(trees).run()
        except RecursionError:  # a()()()... for hundreds of calls
            findings = []
    return ApiCheck(blocks=len(trees), findings=findings)


# -- what the libraries contain -------------------------------------------------------
@dataclass(frozen=True)
class _Known:
    """A module, class or function of a checked library."""

    value: Any


@dataclass(frozen=True)
class _Instance:
    """An object of a class of a checked library."""

    cls: type


@dataclass(frozen=True)
class _Method:
    cls: type
    name: str


_Value = _Known | _Instance | _Method | None  # None: not known, so not checked


class _State(enum.Enum):
    MISSING = "missing"  # the library does not have it
    UNKNOWN = "unknown"  # it is there, or could be, but cannot be looked at


@lru_cache(maxsize=1024)
def _module(name: str) -> ModuleType | _State:
    parts = name.split(".")
    # Importing a __main__ module would run the program.
    if any(part.startswith("__") for part in parts):
        return _State.UNKNOWN
    for end in range(1, len(parts) + 1):
        prefix = ".".join(parts[:end])
        try:
            if importlib.util.find_spec(prefix) is None:
                return _State.MISSING
        except ModuleNotFoundError as exc:
            # The parent is a plain module, so it cannot contain another one.
            parent = prefix.rpartition(".")[0]
            return _State.MISSING if exc.name in (prefix, parent) else _State.UNKNOWN
        except Exception:
            return _State.UNKNOWN
    try:
        return importlib.import_module(name)
    except Exception:  # an optional dependency that is not installed here
        return _State.UNKNOWN


def _member(owner: ModuleType | type, name: str) -> Any:
    """``owner.name``, a submodule of that name, or a :class:`_State`."""
    try:
        return getattr(owner, name)
    except ModuleNotFoundError:
        return _State.UNKNOWN
    except (AttributeError, ImportError):  # pydantic: an ImportError for what V2 removed
        pass
    except Exception:
        return _State.UNKNOWN
    if isinstance(owner, ModuleType):
        return _module(f"{owner.__name__}.{name}") if hasattr(owner, "__path__") else _State.MISSING
    return _State.MISSING


def _attributes_set_in(code: CodeType) -> set[str]:
    names = {i.argval for i in dis.get_instructions(code) if i.opname == "STORE_ATTR"}
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            names |= _attributes_set_in(constant)
    return names


@lru_cache(maxsize=256)
def _instance_attributes(cls: type) -> frozenset[str] | None:
    """Every attribute an object of ``cls`` can have; None when that cannot be told."""
    names = set(dir(cls))
    for base in cls.__mro__:
        if base.__module__ == "builtins":
            continue
        if "__getattr__" in vars(base) or "__getattribute__" in vars(base):
            return None
        names.update(getattr(base, "__annotations__", {}))
        # What the methods set, self.x = ..., is not on the class.
        for member in vars(base).values():
            inner: list[Any] = [
                getattr(member, n, None) for n in ("__func__", "fget", "fset", "func")
            ]
            for function in (member, *inner):  # a function, classmethod, property, ...
                code = getattr(inspect.unwrap(function), "__code__", None)
                if isinstance(code, CodeType):
                    names |= _attributes_set_in(code)
    return frozenset(names)


def _signature(callee: _Known | _Method) -> inspect.Signature | None:
    target: Any
    if isinstance(callee, _Known):
        target = callee.value
        # A model takes the fields it declares, by name or alias; pydantic checks them.
        if isinstance(target, type) and issubclass(target, (pydantic.BaseModel, enum.Enum)):
            return None
    else:
        target = getattr(callee.cls, callee.name)
    try:
        signature = inspect.signature(target)
    except (TypeError, ValueError):
        return None
    if isinstance(callee, _Method) and isinstance(
        inspect.getattr_static(callee.cls, callee.name), FunctionType
    ):
        signature = signature.replace(parameters=list(signature.parameters.values())[1:])
    return signature


def _keywords(signature: inspect.Signature) -> list[str]:
    """The arguments that a call may name, without the deprecated ones."""
    return [
        p.name
        for p in signature.parameters.values()
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        and not any(  # Annotated[..., deprecated("...")]
            type(m).__name__ == "deprecated" for m in getattr(p.annotation, "__metadata__", ())
        )
    ]


def _takes_keyword(target: Any, signature: inspect.Signature, name: str) -> bool:
    parameter = signature.parameters.get(name)
    if parameter is not None and parameter.kind in (
        parameter.POSITIONAL_OR_KEYWORD,
        parameter.KEYWORD_ONLY,
    ):
        return True
    if not any(p.kind == p.VAR_KEYWORD for p in signature.parameters.values()):
        return False
    if target is pydantic.Field:  # takes anything, then refuses what V2 removed
        try:
            pydantic.Field(**{name: "x"})
        except pydantic.PydanticUserError:
            return False
    return True


# -- what the answer does with them -----------------------------------------------------
_Binding = Callable[[], _Value]
# Code that expects the failure is not wrong: `except ImportError` around an import.
# `except Exception` around a route's body does not make an invented method right.
_IMPORT_GUARDS = {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}
_USE_GUARDS = {"AttributeError", "TypeError"}


def _just(value: _Value) -> _Value:
    return value


_unknown = partial(_just, None)


def _guarded_nodes(node: ast.Try) -> set[int]:
    caught = {"BaseException"} if any(h.type is None for h in node.handlers) else set()
    for handler in node.handlers:
        if handler.type is not None:
            caught |= {n.id for n in ast.walk(handler.type) if isinstance(n, ast.Name)}
    guarded = set()
    for inner in ast.walk(node):
        is_import = isinstance(inner, (ast.Import, ast.ImportFrom))
        if caught & (_IMPORT_GUARDS if is_import else _USE_GUARDS):
            guarded.add(id(inner))
    return guarded


class _Checker:
    def __init__(self, trees: Sequence[ast.Module]) -> None:
        self.nodes = [node for tree in trees for node in ast.walk(tree)]
        self.findings: dict[str, Finding] = {}  # by message: in order, each once
        self.bindings: dict[str, list[_Binding]] = {}
        self.values: dict[str, _Value] = {}
        # An answer may set an attribute of its own on app, request.state and so on.
        self.own_attributes = {
            n.attr
            for n in self.nodes
            if isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Load)
        }
        self.guarded: set[int] = set()
        for node in self.nodes:
            if isinstance(node, ast.Try):
                self.guarded |= _guarded_nodes(node)
        self.bound: set[int] = set()  # the Name nodes that _bind_target has seen

    def run(self) -> list[Finding]:
        for node in self.nodes:
            self._bind(node)
        for node in self.nodes:  # for x in, del x, (x, y) = and every other way
            if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                if id(node) not in self.bound:
                    self._add(node.id, _unknown)
        for node in self.nodes:
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                self._check_attribute(node)
            elif isinstance(node, ast.Call):
                self._check_call(node)
        return list(self.findings.values())

    def _report(
        self,
        kind: ProblemKind,
        message: str,
        name: str = "",
        module: str = "",
        known: Iterable[str] = (),
    ) -> None:
        self.findings.setdefault(message, Finding(kind, message, name, module, frozenset(known)))

    def _report_name(self, name: str, module: str = "") -> None:
        dotted = f"{module}.{name}" if module else name
        self._report(ProblemKind.UNKNOWN_NAME, f"{dotted} does not exist", name, module)

    # Names
    def _add(self, name: str, binding: _Binding) -> None:
        self.bindings.setdefault(name, []).append(binding)

    def _bind(self, node: ast.AST) -> None:
        if isinstance(node, ast.Import):
            self._bind_import(node)
        elif isinstance(node, ast.ImportFrom):
            self._bind_import_from(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                self._bind_target(target, partial(self._resolve, node.value))
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            self._bind_target(node.target, partial(self._resolve, node.value))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    self._bind_target(item.optional_vars, partial(self._entered, item.context_expr))
        elif isinstance(node, ast.arg):
            self._add(node.arg, partial(self._annotated, node.annotation))
        elif isinstance(node, ast.ExceptHandler) and node.name:
            self._add(node.name, partial(self._annotated, node.type))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            self._add(node.name, _unknown)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            self._add(node.name, _unknown)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            self._add(node.rest, _unknown)

    def _bind_target(self, target: ast.expr, binding: _Binding) -> None:
        if isinstance(target, ast.Name):
            self.bound.add(id(target))
            self._add(target.id, binding)

    def _bind_import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            value: _Value = None
            if root in CHECKED:
                found = _module(alias.name)
                if found is _State.MISSING and id(node) not in self.guarded:
                    self._report_name(alias.name)
                top = found if alias.asname else _module(root)
                value = None if isinstance(top, _State) else _Known(top)
            self._add(alias.asname or root, partial(_just, value))

    def _bind_import_from(self, node: ast.ImportFrom) -> None:
        module: ModuleType | _State = _State.UNKNOWN
        if node.module and not node.level and node.module.split(".")[0] in CHECKED:
            module = _module(node.module)
            if module is _State.MISSING and id(node) not in self.guarded:
                self._report_name(node.module)
        for alias in node.names:
            if alias.name == "*":
                continue
            found = module if isinstance(module, _State) else _member(module, alias.name)
            if (
                found is _State.MISSING
                and module is not _State.MISSING
                and id(node) not in self.guarded
            ):
                self._report_name(alias.name, node.module or "")
            value = None if isinstance(found, _State) else _Known(found)
            self._add(alias.asname or alias.name, partial(_just, value))

    def _lookup(self, name: str) -> _Value:
        if name not in self.values:
            self.values[name] = None  # while it is worked out: x = x.y
            found = [binding() for binding in self.bindings.get(name, [])]
            if found and all(value == found[0] for value in found):
                self.values[name] = found[0]
        return self.values[name]

    # Values
    def _resolve(self, node: ast.expr) -> _Value:
        if isinstance(node, ast.Name):
            return self._lookup(node.id)
        if isinstance(node, ast.Attribute):
            return self._attribute(self._resolve(node.value), node.attr)
        if isinstance(node, ast.Call):
            callee = self._resolve(node.func)
            if isinstance(callee, _Known) and isinstance(callee.value, type):
                return self._instance(callee.value)
        return None

    @staticmethod
    def _instance(cls: type) -> _Value:
        # The attributes of a model are the fields that its subclass declares.
        return None if issubclass(cls, (pydantic.BaseModel, enum.Enum)) else _Instance(cls)

    @staticmethod
    def _attribute(owner: _Value, name: str) -> _Value:
        if isinstance(owner, _Known) and isinstance(owner.value, (ModuleType, type)):
            found = _member(owner.value, name)
            checked = isinstance(found, (ModuleType, type, FunctionType))
            return _Known(found) if checked and isinstance(owner.value, ModuleType) else None
        if isinstance(owner, _Instance):
            static = inspect.getattr_static(owner.cls, name, None)
            if isinstance(static, (FunctionType, staticmethod, classmethod)):
                return _Method(owner.cls, name)
        return None

    def _entered(self, node: ast.expr) -> _Value:
        """What ``with node as name`` binds. The HTTP clients return themselves."""
        value = self._resolve(node)
        clients = {"TestClient", "Client", "AsyncClient"}
        return value if isinstance(value, _Instance) and value.cls.__name__ in clients else None

    def _annotated(self, node: ast.expr | None) -> _Value:
        """An object of the class that an annotation or an ``except`` clause names."""
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Tuple):
            if isinstance(node.value, (ast.Name, ast.Attribute)):
                name = node.value.id if isinstance(node.value, ast.Name) else node.value.attr
                if name == "Annotated" and node.slice.elts:
                    return self._annotated(node.slice.elts[0])
            return None
        value = self._resolve(node) if isinstance(node, (ast.Name, ast.Attribute)) else None
        if isinstance(value, _Known) and isinstance(value.value, type):
            return self._instance(value.value)
        return None

    # Checks
    def _check_attribute(self, node: ast.Attribute) -> None:
        owner = self._resolve(node.value)
        if node.attr in self.own_attributes or id(node) in self.guarded:
            return
        if isinstance(owner, _Known) and isinstance(owner.value, ModuleType):
            if _member(owner.value, node.attr) is _State.MISSING:
                self._report_name(node.attr, owner.value.__name__)
        elif isinstance(owner, _Instance):
            attributes = _instance_attributes(owner.cls)
            if attributes is not None and node.attr not in attributes:
                self._report(
                    ProblemKind.UNKNOWN_ATTRIBUTE,
                    f"{owner.cls.__name__} has no attribute {node.attr!r}",
                    name=node.attr,
                    known=(a for a in attributes if not a.startswith("_")),
                )

    def _check_call(self, node: ast.Call) -> None:
        callee = self._resolve(node.func)
        if not isinstance(callee, (_Known, _Method)) or id(node) in self.guarded:
            return
        signature = _signature(callee)
        if signature is None:
            return
        target = callee.value if isinstance(callee, _Known) else None
        label = (
            f"{callee.cls.__name__}.{callee.name}"
            if isinstance(callee, _Method)
            else getattr(callee.value, "__name__", "the call")
        )
        keywords = [k.arg for k in node.keywords if k.arg is not None]
        wrong = [k for k in keywords if not _takes_keyword(target, signature, k)]
        for name in wrong:
            self._report(
                ProblemKind.UNKNOWN_ARGUMENT,
                f"{label}() has no argument {name!r}",
                name=name,
                known=_keywords(signature),
            )
        unpacked = len(keywords) < len(node.keywords) or any(
            isinstance(arg, ast.Starred) for arg in node.args
        )
        # FastAPI(...) stands for "the arguments you have".
        elided = any(isinstance(a, ast.Constant) and a.value is ... for a in node.args)
        if wrong or unpacked or elided:
            return
        try:
            signature.bind(*node.args, **dict.fromkeys(keywords))
        except TypeError as exc:
            self._report(ProblemKind.WRONG_CALL, f"{label}(): {exc}")
