"""What can be said about a written answer without running it."""

import ast
import importlib.util
import re
import sys
from itertools import pairwise

from pyflakes import checker, messages

from fastapi_assistant import apicheck
from fastapi_assistant.answer_check import check_answer
from fastapi_assistant.code_blocks import extract_code_blocks
from fastapi_assistant.datasets_tools import MAX_OUTPUT_CHARS, SOFT_OUTPUT_CHARS

# The answer names what it was written from. "The docs" alone are also the pages at /docs.
SOURCE = re.compile(
    r"\b(?:provided|given|above) (?:documentation|docs|context|excerpt|text|passage)\b"
    r"|\b(?:documentation|docs|context|excerpt|passage) (?:provided|given|above)\b"
    r"|\baccording to the (?:documentation|docs)\b"
    r"|\bthe (?:documentation|docs) (?:says?|states?|mentions?|explains?|recommends?|suggests?)\b"
    r"|\bas (?:shown|described|mentioned|stated|explained|noted) in the (?:documentation|docs)\b"
    r"|\b(?:the|this) (?:excerpt|passage)\b"
    r"|\b(?:command|example|code|snippet) from the (?:documentation|docs)\b"
    r"|\b(?:documentation|docs) example\b"
    r"|\bbased on the (?:documentation|docs)\b",
    re.IGNORECASE,
)
# A guess. The documentation hedges too ("you will probably want"): its own words may stay.
GUESS = re.compile(
    r"\b(?:likely|probably|presumably|perhaps|maybe|possibly|supposedly|apparently|it seems"
    r"|seems to be|appears to be|I (?:think|believe|guess|assume|suppose))\b",
    re.IGNORECASE,
)
# Sentences about the example, not about FastAPI: what it lacks, and what it is.
LEFT_OUT = re.compile(
    r"\b(?:the|this) (?:code|example|snippet)(?: above| below)? (?:does not|doesn't) "
    r"(?:show|cover|demonstrate|include|handle)\b"
    r"|\b(?:it|this) (?:does not|doesn't) (?:show|cover|demonstrate) (?:how|what|that|any)\b",
    re.IGNORECASE,
)
AGAIN = re.compile(
    r"\bthis (?:example|code|snippet) (?:demonstrates|shows|illustrates|uses|sets up|defines|"
    r"creates)\b|\bthis fact matters\b",
    re.IGNORECASE,
)
# The last sentence promises something and nothing follows: the documentation had a picture.
ANNOUNCES = re.compile(
    r":$|\b(?:like this|as follows|shown below|the following)\.?$", re.IGNORECASE
)
UNPRINTABLE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
# The documentation shows what a terminal prints with its colours, as HTML.
RECORDING = re.compile(r"</?font\b|<u style=")
FENCE = re.compile(r"^[ \t]*(`{3,})[ \t]*([^\n]*)$")
# What a block that is not Python may be marked as: what the documentation marks its own with.
OTHER_BLOCKS = {
    "console", "bash", "sh", "json", "toml", "yaml", "dockerfile", "jinja", "html", "javascript",
    "css", "http", "text", "txt",
}  # fmt: skip
MIN_WORDS = 40  # characters outside of code: less explains nothing
# Packages that an answer may always import. Others only if the documentation uses them there.
ALWAYS = {"fastapi", "starlette", "pydantic", "typing_extensions"}
# What the examples of the documentation import that is a package. Their other imports are
# files of their own (main, app, .dependencies), which an answer of one block cannot have.
PACKAGES = {
    "jwt", "pwdlib", "pydantic_settings", "sqlmodel", "sqlalchemy", "pytest", "httpx", "httpx2",
    "anyio", "yaml", "orjson", "strawberry", "opentelemetry", "a2wsgi", "flask", "markupsafe",
    "uvicorn", "jinja2",
}  # fmt: skip
PARAMETERS = {"Depends", "Security", "Query", "Path", "Header", "Cookie", "Body", "Form", "File"}
ROUTES = {"get", "post", "put", "delete", "patch", "options", "head", "trace", "websocket"}
# What gives an app something to answer a request with.
SERVES = ROUTES | {
    "api_route", "route", "websocket_route", "include_router", "mount", "host", "router",
    "add_api_route", "add_route", "add_websocket_route", "add_api_websocket_route",
}  # fmt: skip
CLIENTS = {"TestClient", "ASGITransport"}
# FastAPI fills these in from the request only when they are asked for with Depends.
CREDENTIALS = {
    "HTTPBasicCredentials", "HTTPAuthorizationCredentials", "OAuth2PasswordRequestForm",
    "OAuth2PasswordRequestFormStrict",
}  # fmt: skip
NOT_CODE = (SyntaxError, ValueError, RecursionError)
# The examples about security use these two. Where they are installed, check_answer looks up
# their names as well: a model that learned python-jose writes jwt.JWTError, which PyJWT lacks.
for _name, _distribution in (("jwt", "PyJWT"), ("pwdlib", "pwdlib")):
    if importlib.util.find_spec(_name):
        apicheck.CHECKED[_name] = _distribution


LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
BLOCK = re.compile(r"```.*?```", re.DOTALL)
LETTERS = re.compile(r"[A-Za-z]+")
PIECE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")  # OpenTelemetry is open and telemetry
STEM = 5  # two words that begin with the same five letters are taken for one
# A sentence with so many words from nowhere says something of the model's own. With fewer it
# can be the documentation in other words.
BEYOND = 4
# Words that an answer may use wherever it likes: those of plain English, and those of the trade,
# which any part of the documentation could have used.
PLAIN = frozenset(
    """
    a an the and or but if then else when while of to in on at by for with without from into onto
    over under as is are was were be been being am do does did done have has had having will would
    can could should may might must shall not no nor so than that this these those there here it
    its they them their you your yours we our me my which who whom whose what where why how all
    any both each few more most other others some such only own same too very just also about
    above after again against before below between during further once out up down off through
    until because since although though however therefore thus hence instead rather still yet
    even ever never always often one two three first second third next last new many much like
    via per etc yes respectively whereas itself themselves yourself every across along among
    whether either neither another already usually typically generally especially particularly
    specifically simply directly automatically correctly properly explicitly within inside
    outside available additional different certain specific various several multiple single
    entire whole actual current given particular necessary possible able

    use uses used using make makes made making need needs needed want wants get gets got give
    gives take takes let lets see show shows shown showing work works working way ways thing
    things case cases time times part parts kind example examples following follows follow code
    snippet line lines run runs running start starts started provide provides provided providing
    allow allows allowed allowing ensure ensures ensured ensuring require requires required
    requiring contain contains containing mean means meaning return returns returned returning
    declare declares declared declaring define defines defined defining import imports imported
    importing call calls called calling pass passes passed passing set sets setting create
    creates created creating add adds added adding include includes included including specify
    specifies specified specifying handle handles handled handling send sends sent sending
    receive receives received receiving access accesses accessed accessing

    endpoint endpoints route routes router handler handlers client clients server servers request
    requests response responses function functions parameter parameters argument arguments value
    values type types class classes model models method methods object objects instance instances
    application applications app apps default defaults error errors exception exceptions data
    file files string strings list lists dict dictionary header headers cookie cookies query path
    paths body bodies json url urls status http https api apis fastapi pydantic starlette python
    decorator decorators dependency dependencies annotated field fields name names named key keys
    item items user users result results output outputs input inputs
    """.split()
)
MIN_SUPPORT = 15  # characters without blanks; "none" and a word or two support nothing


def flat(text: str) -> str:
    """Without what Markdown adds and without blanks, in small letters: to find a quotation."""
    text = LINK.sub(r"\1", text).translate(str.maketrans("\u201c\u201d\u2018\u2019", "\"\"''"))
    return re.sub(r"[`*\s]", "", text).casefold()


def _has(text: str, quote: str) -> bool:
    """Whether the documentation has that sentence.

    The model may name a sentence and a line of code. Then each of them must be there. A line
    such as ``app = FastAPI()`` is in every part and supports nothing: four words are the least.
    """
    text = flat(text)
    lines = [flat(line).strip(".:,;") for line in quote.splitlines() if not FENCE.match(line)]
    lines = [line for line in lines if line]
    return (
        len(re.findall(r"[A-Za-z_]\w+", quote)) >= 4
        and sum(map(len, lines)) >= MIN_SUPPORT
        and all(line in text for line in lines)
    )


def support(row: dict) -> str:
    """The sentence of the documentation that the answer rests on, as the model named it.

    Asked in two ways, the model may have named two: the first that the documentation has counts.
    """
    verdicts = row.get("verdicts") or {"support": row.get("verdict")}
    named = [
        quote for way in ("support", "steps") if (quote := (verdicts.get(way) or {}).get("support"))
    ]
    return next((quote for quote in named if _has(row["text"], quote)), named[0] if named else "")


def supported(row: dict) -> bool:
    """Whether the documentation of the row has the sentence that the answer rests on."""
    return _has(row["text"], support(row))


def _pieces(text: str) -> list[str]:
    return [piece.lower() for word in LETTERS.findall(text) for piece in PIECE.findall(word)]


def beyond(question: str, given: str, answer: str, text: str) -> list[tuple[str, list[str]]]:
    """Sentences of the answer with words that it has from nowhere, each with those words.

    A word is from somewhere when the documentation that the answer was written from, the
    question, its code or the code of the answer has a word that begins as it does. A reason or a
    benefit that the model adds of its own brings several words from nowhere at once: "helps
    ensure consistency and reduces the risk of typos".
    """
    sources = (text, question, given, "\n".join(BLOCK.findall(answer)))
    known = {piece[:STEM] for source in sources for piece in _pieces(source)}
    found = []
    for sentence in re.split(r"(?<=[.!?:])\s+|\n{2,}", BLOCK.sub("\n\n", answer)):
        words = _pieces(re.sub(r"`[^`]*`", " ", sentence))
        new = {w for w in words if len(w) > 2 and w not in PLAIN and w[:STEM] not in known}
        if new:
            found.append((" ".join(sentence.split()), sorted(new)))
    return found


def _names(tree: ast.Module) -> tuple[list[str], list[str]]:
    """Names that the code uses without having them, and imports that it does not use."""
    found = checker.Checker(tree).messages
    undefined = [m.message_args[0] for m in found if isinstance(m, messages.UndefinedName)]
    unused = [m.message_args[0] for m in found if isinstance(m, messages.UnusedImport)]
    return sorted(set(undefined)), sorted(set(unused))


def _imports(tree: ast.Module) -> tuple[set[str], bool]:
    """What the code imports that is not part of Python, and whether from a file beside it."""
    found: set[str] = set()
    beside = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level:
            beside = True
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return found - sys.stdlib_module_names, beside


def _same(code: str, other: str) -> bool:
    """Whether two pieces of code differ in comments and blanks at most."""
    try:
        return ast.dump(ast.parse(code)) == ast.dump(ast.parse(other))
    except NOT_CODE:
        return code.split() == other.split()


def _name(node: ast.AST | None) -> str | None:
    """Query for both ``Query`` and ``fastapi.Query``."""
    return getattr(node, "id", None) or getattr(node, "attr", None)


def _declared(arg: ast.arg, default: ast.expr | None) -> tuple[str, str, list[str], str]:
    """A parameter as its name, its type, what declares it and its default.

    ``q: str = Query("a", max_length=3)`` and ``q: Annotated[str, Query(max_length=3)] = "a"``
    are the same here.
    """
    kind, markers = arg.annotation, []
    if (
        isinstance(kind, ast.Subscript)
        and _name(kind.value) == "Annotated"
        and isinstance(kind.slice, ast.Tuple)
    ):
        kind, *markers = kind.slice.elts
    if _calls(default, PARAMETERS):
        call, default = default, None
        if _name(call.func) not in {"Depends", "Security"}:  # the others take the default first
            given, keywords = list(call.args), list(call.keywords)
            if given:
                default, given = given[0], given[1:]
            elif named := [keyword for keyword in keywords if keyword.arg == "default"]:
                default = named[0].value
                keywords.remove(named[0])
            if isinstance(default, ast.Constant) and default.value is ...:
                default = None  # required, as without a default
            call = ast.Call(func=call.func, args=given, keywords=keywords)
        markers.append(call)

    def dump(node: ast.AST | None) -> str:
        return ast.dump(node) if node is not None else ""

    return arg.arg, dump(kind), sorted(dump(marker) for marker in markers), dump(default)


def _however_declared(code: str) -> str:
    """The code without the way in which it declares the parameters of its functions."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            spec = node.args
            said = [_declared(arg, default) for arg, default in _parameters(node)]
            rest = [ast.dump(arg) if arg else "" for arg in (spec.vararg, spec.kwarg)]
            node.args = ast.arguments(
                posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]
            )
            node.body = [ast.Expr(ast.Constant(repr((said, rest)))), *node.body]
        elif isinstance(node, ast.ImportFrom) and node.module in {"typing", "typing_extensions"}:
            node.names = [alias for alias in node.names if alias.name != "Annotated"]
    tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom) and not n.names)]
    return ast.dump(tree)


def _declares_otherwise(code: str, other: str) -> bool:
    """Whether two pieces of code differ only in how they declare parameters.

    With Annotated or with a default: FastAPI takes both for the same.
    """
    try:
        return _however_declared(code) == _however_declared(other)
    except NOT_CODE:
        return False


def _calls(node: ast.AST | None, names: set[str]) -> bool:
    return isinstance(node, ast.Call) and _name(node.func) in names


def _parameters(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[tuple[ast.arg, object]]:
    """Each parameter with its default."""
    spec = function.args
    positional = [*spec.posonlyargs, *spec.args]
    defaults = [None] * (len(positional) - len(spec.defaults)) + list(spec.defaults)
    return [
        *zip(positional, defaults, strict=True),
        *zip(spec.kwonlyargs, spec.kw_defaults, strict=True),
    ]


def _idle(tree: ast.Module) -> set[str]:
    """Apps and routers that the code makes without arguments and then leaves alone."""
    nodes = list(ast.walk(tree))
    made = {
        target.id
        for node in nodes
        if isinstance(node, ast.Assign)
        and _calls(node.value, {"FastAPI", "APIRouter"})
        and not node.value.args
        and not node.value.keywords
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    read = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    # uvicorn.run("main:app") names it in a string
    said = " ".join(
        n.value for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, str)
    )
    return {name for name in made - read if not re.search(rf"\b{name}\b", said)}


def _loose(tree: ast.Module) -> set[str]:
    """Functions that declare parameters for FastAPI and that nothing uses."""
    nodes = list(ast.walk(tree))
    read = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    methods = {id(part) for n in nodes if isinstance(n, ast.ClassDef) for part in n.body}
    found = set()
    for node in nodes:
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        if id(node) in methods or node.decorator_list or node.name in read:
            continue
        declared = [part for pair in _parameters(node) for part in (pair[0].annotation, pair[1])]
        if any(_calls(inner, PARAMETERS) for part in declared if part for inner in ast.walk(part)):
            found.add(node.name)
    return found


def _unserved(tree: ast.Module) -> set[str]:
    """Apps that the code makes and tests, and that have nothing to answer a request with."""
    nodes = list(ast.walk(tree))
    made = {
        target.id
        for node in nodes
        if isinstance(node, ast.Assign) and _calls(node.value, {"FastAPI"})
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    served = {
        node.value.id
        for node in nodes
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.attr in SERVES
    }
    tested = {
        value.id
        for node in nodes
        if _calls(node, CLIENTS)
        for value in [*node.args, *(keyword.value for keyword in node.keywords)]
        if isinstance(value, ast.Name)
    }
    return (made & tested) - served


def _swallows(tree: ast.Module) -> set[str]:
    """Dependencies that catch an exception around their yield and do not raise it again."""
    nodes = list(ast.walk(tree))
    depended = {
        _name(node.args[0]) for node in nodes if _calls(node, {"Depends", "Security"}) and node.args
    }
    found = set()
    for node in nodes:
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        if node.decorator_list or node.name not in depended:
            continue  # a context manager or a fixture may end an exception
        for block in ast.walk(node):
            if not isinstance(block, ast.Try):
                continue
            yields = any(
                isinstance(inner, ast.Yield | ast.YieldFrom)
                for part in block.body
                for inner in ast.walk(part)
            )
            silent = any(
                not any(
                    isinstance(inner, ast.Raise)
                    for part in handler.body
                    for inner in ast.walk(part)
                )
                for handler in block.handlers
            )
            if yields and silent:
                found.add(node.name)
    return found


def _examples(text: str | None) -> ast.Module:
    """The Python code of the documentation's examples, as far as it parses."""
    kept = []
    for block in extract_code_blocks(text or ""):
        try:
            ast.parse(block)
        except NOT_CODE:
            continue
        kept.append(block)
    return ast.parse("\n\n".join(kept))


def tags(answer: str) -> list[str]:
    """What each code block of the answer is marked as."""
    found: list[str] = []
    length = 0
    for line in answer.splitlines():
        if fence := FENCE.match(line):
            if not length:
                length = len(fence.group(1))
                found.append((fence.group(2).split() or [""])[0].lower())
            elif len(fence.group(1)) >= length and not fence.group(2).strip():
                length = 0
    return found


def ways(tree: ast.Module) -> tuple[list[str], list[str]]:
    """Ways to write it that are gone or mistaken, and ways that only look old."""
    wrong: set[str] = set()
    style: set[str] = set()
    nodes = list(ast.walk(tree))
    ours = {  # names that the code has from FastAPI: Path is also the one of pathlib
        alias.asname or alias.name
        for node in nodes
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "fastapi"
        for alias in node.names
    }
    has_jwt = any(
        isinstance(node, ast.Import) and any(alias.name == "jwt" for alias in node.names)
        for node in nodes
    )
    depended = {
        _name(node.args[0]) for node in nodes if _calls(node, {"Depends", "Security"}) and node.args
    }
    apps = {  # what the code has made with FastAPI() or APIRouter()
        target.id
        for node in nodes
        if isinstance(node, ast.Assign) and _calls(node.value, {"FastAPI", "APIRouter"})
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    functions = {
        node.name: node
        for node in nodes
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    }
    for node in nodes:
        if _calls(node, {"Depends", "Security"}) and node.args:
            limited = functions.get(_name(node.args[0]) or "")
            if (
                limited
                and any(keyword.arg == "max_concurrency" for keyword in node.keywords)
                and not any(isinstance(n, ast.Yield | ast.YieldFrom) for n in ast.walk(limited))
            ):
                wrong.add(
                    f"{limited.name} returns at once, so max_concurrency limits nothing that "
                    "lasts: let it yield what it opens and close it after the yield"
                )
        body = getattr(node, "body", None)
        for statement, after in pairwise(body) if isinstance(body, list) else ():
            call = statement.value if isinstance(statement, ast.Expr) else None
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr in ROUTES
                and _name(call.func.value) in apps
                and isinstance(after, ast.FunctionDef | ast.AsyncFunctionDef)
            ):
                wrong.add(
                    f"@ is missing before {_name(call.func.value)}.{call.func.attr}(...): the "
                    f"function {after.name} below it is no route"
                )
        if isinstance(node, ast.ImportFrom) and node.module == "typing":
            imported = {alias.name for alias in node.names}
            if imported & {"list", "dict", "set", "tuple"}:
                wrong.add("list and dict need no import")
            if imported & {"Optional", "Union", "List", "Dict", "Tuple", "Set"}:
                style.add("write `str | None` and `list[str]`, not Optional, Union, List or Dict")
        if isinstance(node, ast.Import | ast.ImportFrom):
            modules = [alias.name for alias in node.names]
            if isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            if any(module.split(".")[0] == "passlib" for module in modules):
                style.add("passlib is not maintained: use pwdlib")
            if any(module.split(".")[0] == "jose" for module in modules):
                style.add("use PyJWT (import jwt), not python-jose")
        if isinstance(node, ast.ClassDef):
            if any(
                isinstance(inner, ast.ClassDef) and inner.name == "Config" for inner in node.body
            ):
                wrong.add("class Config is Pydantic 1: use model_config = ConfigDict(...)")
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            for decorator in node.decorator_list:
                called = decorator.func if isinstance(decorator, ast.Call) else decorator
                if _name(called) in {"validator", "root_validator"}:
                    wrong.add("validator is Pydantic 1: use field_validator or model_validator")
        if isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(_name(target) == "orm_mode" for target in targets):
                wrong.add("orm_mode is Pydantic 1: use from_attributes")
        if isinstance(node, ast.Attribute) and node.attr == "asyncio":
            if isinstance(node.value, ast.Attribute) and node.value.attr == "mark":
                wrong.add("pytest.mark.asyncio needs another plugin: use @pytest.mark.anyio")
        if isinstance(node, ast.Subscript) and _name(node.value) == "Annotated":
            inside = node.slice.elts[1:] if isinstance(node.slice, ast.Tuple) else []
            for part in inside:
                if isinstance(part, ast.Name | ast.Attribute) and _name(part) in PARAMETERS:
                    wrong.add(f"{_name(part)} is not called in Annotated[...]: write "
                              f"{_name(part)}(...)")  # fmt: skip
                if isinstance(part, ast.Constant) and part.value is None:
                    wrong.add("None in Annotated[...] declares nothing: leave it out")
        if isinstance(node, ast.arg) and _calls(node.annotation, PARAMETERS):
            name = _name(node.annotation.func)
            wrong.add(
                f"a parameter has {name}(...) in the place of its type: write "
                f"`{node.arg}: Annotated[its type, {name}(...)]`"
            )
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            last = node.body[-1]
            if isinstance(last, ast.Expr) and getattr(last.value, "value", 0) is ...:
                style.add(f"a function has no body: {node.name}")
            route = any(
                isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute)
                and d.func.attr in ROUTES for d in node.decorator_list
            )  # fmt: skip
            for parameter, default in _parameters(node):
                if _calls(default, PARAMETERS) and (
                    isinstance(default.func, ast.Attribute) or default.func.id in ours
                ):
                    style.add("declare parameters with Annotated[...], not with Depends(...) or "
                              "Query(...) as default")  # fmt: skip
                kind = parameter.annotation
                if (
                    (route or node.name in depended)
                    and isinstance(kind, ast.Name | ast.Attribute)
                    and _name(kind) in CREDENTIALS
                    and not _calls(default, {"Depends", "Security"})
                ):
                    wrong.add(f"{_name(kind)} comes from the request only with Depends: write "
                              f"`{parameter.arg}: Annotated[{_name(kind)}, Depends(...)]`")  # fmt: skip
        if not isinstance(node, ast.Call):
            continue
        if any(keyword.arg == "orm_mode" for keyword in node.keywords):
            wrong.add("orm_mode is Pydantic 1: use from_attributes")
        if _name(node.func) in (PARAMETERS | {"Field"}) - {"Depends", "Security"}:
            if any(keyword.arg == "regex" for keyword in node.keywords):
                wrong.add("regex= is gone: use pattern=")
        if not isinstance(node.func, ast.Attribute):
            continue
        method, target = node.func.attr, node.func.value
        if method == "on_event":
            wrong.add("on_event is deprecated: use lifespan")
        if method == "dict" and not node.args:
            wrong.add(".dict() is Pydantic 1: use .model_dump()")
        if method in {"parse_obj", "from_orm"}:
            wrong.add("parse_obj and from_orm are Pydantic 1: use model_validate")
        if method == "utcnow":
            wrong.add("utcnow() is deprecated: use now(timezone.utc)")
        if method == "TemplateResponse":
            first = node.args[0] if node.args else None
            named = {keyword.arg for keyword in node.keywords}
            if (isinstance(first, ast.Constant) and isinstance(first.value, str)) or (
                first is None and not named & {"request", None}
            ):
                wrong.add("TemplateResponse takes the request first: write "
                          "TemplateResponse(request=request, name=..., context=...)")  # fmt: skip
        if has_jwt and _name(target) == "jwt" and method == "decode":
            if len(node.args) < 3 and not any(k.arg in {"algorithms", None} for k in node.keywords):
                wrong.add(
                    "jwt.decode needs the algorithms: jwt.decode(token, key, algorithms=[...])"
                )
        if has_jwt and method == "decode" and isinstance(target, ast.Call):
            if isinstance(target.func, ast.Attribute) and target.func.attr == "encode":
                if _name(target.func.value) == "jwt":
                    wrong.add("jwt.encode returns a str: no .decode() after it")
    return sorted(wrong), sorted(style)


def look_at(
    given: str,
    answer: str,
    packages: list[str] | None = None,
    text: str | None = None,
    question: str | None = None,
) -> tuple[list[str], list[str]]:
    """What is wrong with the answer, and what is only not as it should look.

    ``given`` is the code that came with the question, ``packages`` what the examples import on
    the page of the documentation that the answer was written from, ``text`` the part of that
    page, and ``question`` what was asked. Without the last two, nothing is said about
    sentences that go beyond the documentation.
    """
    wrong: list[str] = []
    style: list[str] = []
    if len(answer) > MAX_OUTPUT_CHARS:
        wrong.append(f"it is too long: {len(answer)} characters, at most {SOFT_OUTPUT_CHARS}")
    elif len(answer) > SOFT_OUTPUT_CHARS:
        style.append(f"it is too long: {len(answer)} characters, at most {SOFT_OUTPUT_CHARS}")
    if answer.count("```") % 2:
        wrong.append("a code block is not closed")
    if UNPRINTABLE.search(answer):
        wrong.append("it has characters that cannot be shown")
    if RECORDING.search(answer):
        wrong.append("it has the markup of a terminal recording (<font ...>): write only the text")
    prose = BLOCK.sub("", answer)
    if len(prose.strip()) < MIN_WORDS:
        wrong.append(
            "it explains nothing: begin with one or two sentences that answer the question"
        )
    if SOURCE.search(prose):
        style.append("it mentions the documentation, which the reader does not see")
    guessed = {found.group(0).casefold() for found in GUESS.finditer(prose)}
    if guessed := sorted(word for word in guessed if word not in (text or "").casefold()):
        wrong.append(
            f"it guesses ({', '.join(guessed)}): say only what the documentation says, as a fact"
        )
    if question is not None and text is not None:
        said = beyond(question, given, answer, text)
        if more := [sentence for sentence, new in said if len(new) >= BEYOND]:
            style.append(
                "a sentence says what the documentation does not: leave it out, or say only what "
                f'the documentation says. The sentence: "{more[0]}"'
            )
    if LEFT_OUT.search(prose):
        style.append("it says what the example leaves out: say only what matters about FastAPI")
    if AGAIN.search(prose):
        style.append("it describes its code again: after the code only a fact that matters")
    if re.search(r"^#{1,6} ", prose, re.MULTILINE):
        style.append("it has headings")
    if ANNOUNCES.search(answer.rsplit("```", 1)[-1].strip()):  # what follows the last block
        style.append(
            "its last sentence announces something and nothing follows: leave the sentence out"
        )
    marks = tags(answer)
    if unknown := sorted({mark for mark in marks if mark != "python" and mark not in OTHER_BLOCKS}):
        style.append(
            f"a code block is marked {' and '.join(repr(mark) for mark in unknown)}: mark Python "
            "code with ```python and another block with what it is, such as console or toml"
        )
    if re.search(r"^[ \t]*~~~", answer, re.MULTILINE):
        style.append("a code block is fenced with ~~~: use ```")
    if check := check_answer(answer):
        wrong += [problem.message for problem in check.problems]
    blocks = extract_code_blocks(answer)
    code = "\n\n".join(blocks)
    try:
        tree = ast.parse(code)
    except NOT_CODE as exc:
        return [*wrong, f"the code does not parse: {exc}"], style
    if blocks and not given.strip() and text is not None and "```python" not in text.lower():
        style.append(
            "the documentation has no Python code for this, so the answer needs none: answer in "
            "words. A command or a file that the documentation shows may be in a block of its kind"
        )
    undefined, unused = _names(tree)
    if undefined:
        wrong.append(
            f"the code uses names that it does not import or define: {', '.join(undefined)}"
        )
    if unused:
        style.append(f"the code imports names that it does not use: {', '.join(unused)}")
    gone, old = ways(tree)
    wrong += gone
    try:
        asked = ast.parse(given)
    except NOT_CODE:
        asked = ast.parse("")
    # A way that only looks old may stay where the question writes it so.
    style += [say for say in old if say not in ways(asked)[1]]
    if code.strip() and given.strip() and _same(code, given):
        wrong.append("the code is the same as in the question: change in it what the answer says")
    elif (
        code.strip()
        and given.strip()
        # Unless that is what was asked for.
        and "annotated" not in (question or "").casefold()
        and _declares_otherwise(code, given)
    ):
        wrong.append(
            "the code changes only how the question's code declares parameters: with Annotated "
            "or with a default, which is the same to FastAPI. Change in it what the answer says"
        )
    imported, beside = _imports(tree)
    if beside:
        wrong.append(
            "the code imports from a file beside it (from . import): put what it needs into the block"
        )
    if packages is not None:
        own = _imports(asked)[0] or set(
            re.findall(r"^[ \t]*(?:from|import)[ \t]+(\w+)", given, re.MULTILINE)
        )
        rest = imported - ALWAYS - own
        if files := sorted(rest & (set(packages) - PACKAGES)):
            wrong.append(
                f"the code imports from a file of its own: {', '.join(files)}. Put what it needs "
                "into the block"
            )
        if foreign := sorted(rest - set(packages)):
            wrong.append(
                "the code imports what the documentation does not use here: "
                f"{', '.join(foreign)}. Answer with FastAPI and with what the documentation shows"
            )
    # What the documentation's own example leaves unused is no finding in an answer.
    examples = _examples(text)
    if unserved := sorted(_unserved(tree) - _unserved(asked) - _unserved(examples)):
        wrong.append(
            f"the test calls {' and '.join(unserved)}, which has no path operation: every request "
            "gets 404. Put the path operation that it tests into the code"
        )
    if swallows := sorted(_swallows(tree) - _swallows(examples)):
        wrong.append(
            f"{' and '.join(swallows)} catches an exception around its yield and does not raise it "
            "again: FastAPI cannot answer the request then. Raise it again in the except block"
        )
    shown = [node for node in tree.body if not isinstance(node, ast.Import | ast.ImportFrom)]
    if blocks and (not shown or (len(shown) == 1 and _bare_app(shown[0]))):
        style.append(
            "the code shows nothing of what the answer says: leave it out or show it in the code"
        )
    elif idle := sorted(_idle(tree) - _idle(asked) - _idle(examples)):
        style.append(
            f"the code makes {' and '.join(idle)} and nothing uses it: show what the answer says "
            "in a path operation of it, or leave it out"
        )
    if loose := sorted(_loose(tree) - _loose(asked) - _loose(examples)):
        style.append(
            f"{' and '.join(loose)} declares parameters for FastAPI and nothing uses it: make it a "
            "path operation, or use it in one with Depends"
        )
    if len(blocks) > 1:
        style.append("it has more than one block of Python code")
    return wrong, style


def _bare_app(node: ast.stmt) -> bool:
    """``app = FastAPI()`` and nothing in it."""
    value = getattr(node, "value", None)
    return _calls(value, {"FastAPI"}) and not value.args and not value.keywords
