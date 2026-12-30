"""What can be said about a written answer without running it."""

import ast
import importlib.util
import re
import sys

from pyflakes import checker, messages

from fastapi_assistant import apicheck
from fastapi_assistant.answer_check import check_answer
from fastapi_assistant.code_blocks import extract_code_blocks
from fastapi_assistant.datasets_tools import MAX_OUTPUT_CHARS, SOFT_OUTPUT_CHARS

# Old ways that still work or did work before Pydantic 2, and what to write today.
OLD = {
    r"\bon_event\(": "on_event is deprecated: use lifespan",
    r"\.dict\(": ".dict() is Pydantic 1: use .model_dump()",
    r"\.parse_obj\(|\.from_orm\(": "parse_obj and from_orm are Pydantic 1: use model_validate",
    r"\borm_mode\b": "orm_mode is Pydantic 1: use from_attributes",
    r"^\s*class Config:": "class Config is Pydantic 1: use model_config = ConfigDict(...)",
    r"@(?:root_)?validator\(": "validator is Pydantic 1: use field_validator or model_validator",
    r"\b(?:Query|Path|Header|Cookie|Body)\([^)]*\bregex=": "regex= is gone: use pattern=",
    r"\butcnow\(": "utcnow() is deprecated: use now(timezone.utc)",
    r"from typing import [^\n]*\b(?:list|dict|set|tuple)\b": "list and dict need no import",
}
OLD_STYLE = {
    # What the documentation of FastAPI uses today.
    r"\bpasslib\b": "passlib is not maintained: use pwdlib",
    r"\bfrom jose\b": "use PyJWT (import jwt), not python-jose",
    r"from typing import [^\n]*\b(?:Optional|Union|List|Dict|Tuple|Set)\b": (
        "write `str | None` and `list[str]`, not Optional, Union, List or Dict"
    ),
    r"=\s*(?:Depends|Security|Query|Path|Header|Cookie|Body|Form|File)\(": (
        "declare parameters with Annotated[...], not with Depends(...) or Query(...) as default"
    ),
}
# The answer names what it was written from. "The docs" alone are also the pages at /docs.
SOURCE = re.compile(
    r"\b(?:provided|given|above) (?:documentation|docs|context|excerpt|text|passage)\b"
    r"|\b(?:documentation|docs|context|excerpt|passage) (?:provided|given|above)\b"
    r"|\baccording to the (?:documentation|docs)\b"
    r"|\bthe (?:documentation|docs) (?:says?|states?|mentions?|explains?|recommends?|suggests?)\b"
    r"|\bas (?:shown|described|mentioned|stated|explained|noted) in the (?:documentation|docs)\b"
    r"|\b(?:the|this) (?:excerpt|passage)\b",
    re.IGNORECASE,
)
# A sentence about the example, not about FastAPI.
LEFT_OUT = re.compile(
    r"\b(?:the|this) (?:code|example|snippet)(?: above| below)? (?:does not|doesn't) "
    r"(?:show|cover|demonstrate|include|handle)\b"
    r"|\b(?:it|this) (?:does not|doesn't) (?:show|cover|demonstrate) (?:how|what|that|any)\b",
    re.IGNORECASE,
)
# Packages that an answer may always import. Others only if the documentation uses them there.
ALWAYS = {"fastapi", "starlette", "pydantic", "typing_extensions"}
PARAMETERS = {"Depends", "Security", "Query", "Path", "Header", "Cookie", "Body", "Form", "File"}
NOT_CODE = (SyntaxError, ValueError, RecursionError)
# The examples about security use these two. Where they are installed, check_answer looks up
# their names as well: a model that learned python-jose writes jwt.JWTError, which PyJWT lacks.
for _name, _distribution in (("jwt", "PyJWT"), ("pwdlib", "pwdlib")):
    if importlib.util.find_spec(_name):
        apicheck.CHECKED[_name] = _distribution


def _names(tree: ast.Module) -> tuple[list[str], list[str]]:
    """Names that the code uses without having them, and imports that it does not use."""
    found = checker.Checker(tree).messages
    undefined = [m.message_args[0] for m in found if isinstance(m, messages.UndefinedName)]
    unused = [m.message_args[0] for m in found if isinstance(m, messages.UnusedImport)]
    return sorted(set(undefined)), sorted(set(unused))


def _packages(tree: ast.Module) -> set[str]:
    """What the code imports that is not part of Python."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module.split(".")[0])
    return found - sys.stdlib_module_names


def _same(code: str, other: str) -> bool:
    """Whether two pieces of code differ in comments and blanks at most."""
    try:
        return ast.dump(ast.parse(code)) == ast.dump(ast.parse(other))
    except NOT_CODE:
        return code.split() == other.split()


def look_at(
    given: str, answer: str, packages: list[str] | None = None
) -> tuple[list[str], list[str]]:
    """What is wrong with the answer, and what is only not as it should look.

    ``given`` is the code that came with the question, ``packages`` what the examples import
    on the page of the documentation that the answer was written from.
    """
    wrong: list[str] = []
    style: list[str] = []
    if len(answer) > MAX_OUTPUT_CHARS:
        wrong.append(f"it is too long: {len(answer)} characters, at most {SOFT_OUTPUT_CHARS}")
    elif len(answer) > SOFT_OUTPUT_CHARS:
        style.append(f"it is too long: {len(answer)} characters, at most {SOFT_OUTPUT_CHARS}")
    if answer.count("```") % 2:
        wrong.append("a code block is not closed")
    prose = re.sub(r"```.*?```", "", answer, flags=re.DOTALL)
    if SOURCE.search(prose):
        style.append("it mentions the documentation, which the reader does not see")
    if LEFT_OUT.search(prose):
        style.append("it says what the example leaves out: say only what matters about FastAPI")
    if re.search(r"^#{1,6} ", prose, re.MULTILINE):
        style.append("it has headings")
    if check := check_answer(answer):
        wrong += [problem.message for problem in check.problems]
    blocks = extract_code_blocks(answer)
    code = "\n\n".join(blocks)
    try:
        tree = ast.parse(code)
    except NOT_CODE as exc:
        return [*wrong, f"the code does not parse: {exc}"], style
    undefined, unused = _names(tree)
    if undefined:
        wrong.append(
            f"the code uses names that it does not import or define: {', '.join(undefined)}"
        )
    if unused:
        style.append(f"the code imports names that it does not use: {', '.join(unused)}")
    wrong += [say for old, say in OLD.items() if re.search(old, code, re.MULTILINE)]
    style += [
        say for old, say in OLD_STYLE.items() if re.search(old, code) and not re.search(old, given)
    ]
    if code.strip() and given.strip() and _same(code, given):
        wrong.append("the code is the same as in the question: change in it what the answer says")
    if packages is not None:
        try:
            own = _packages(ast.parse(given))
        except NOT_CODE:
            own = set(re.findall(r"^[ \t]*(?:from|import)[ \t]+(\w+)", given, re.MULTILINE))
        if foreign := sorted(_packages(tree) - ALWAYS - set(packages) - own):
            wrong.append(
                "the code imports what the documentation does not use here: "
                f"{', '.join(foreign)}. Answer with FastAPI and with what the documentation shows"
            )
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            last = node.body[-1]
            if isinstance(last, ast.Expr) and getattr(last.value, "value", 0) is ...:
                style.append(f"a function has no body: {node.name}")
        if isinstance(node, ast.arg) and isinstance(node.annotation, ast.Call):
            called = node.annotation.func
            name = getattr(called, "id", None) or getattr(called, "attr", None)
            if name in PARAMETERS:
                wrong.append(
                    f"a parameter has {name}(...) in the place of its type: write "
                    f"`{node.arg}: Annotated[its type, {name}(...)]`"
                )
    if len(blocks) > 1:
        style.append("it has more than one block of Python code")
    return wrong, style
