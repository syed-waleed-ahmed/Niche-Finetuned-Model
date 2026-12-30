"""What can be said about a written answer without running it."""

import ast
import re

from pyflakes import checker, messages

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
SOURCE = re.compile(
    r"\b(?:the|this|provided|given) (?:documentation|docs|context|excerpt|section|passage)\b"
    r"|\bdocumentation (?:provided|says|shows|above)\b",
    re.IGNORECASE,
)


def _names(code: str) -> tuple[list[str], list[str]]:
    """Names that the code uses without having them, and imports that it does not use."""
    found = checker.Checker(ast.parse(code)).messages
    undefined = [m.message_args[0] for m in found if isinstance(m, messages.UndefinedName)]
    unused = [m.message_args[0] for m in found if isinstance(m, messages.UnusedImport)]
    return sorted(set(undefined)), sorted(set(unused))


def look_at(question: str, given: str, answer: str) -> tuple[list[str], list[str]]:
    """What is wrong with the answer, and what is only not as it should look.

    ``given`` is the code that came with the question.
    """
    wrong: list[str] = []
    style: list[str] = []
    if len(answer) > MAX_OUTPUT_CHARS:
        wrong.append(f"it is too long: {len(answer)} characters, at most {SOFT_OUTPUT_CHARS}")
    elif len(answer) > SOFT_OUTPUT_CHARS:
        style.append(f"it is too long: {len(answer)} characters, at most {SOFT_OUTPUT_CHARS}")
    if answer.count("```") % 2:
        wrong.append("a code block is not closed")
    if SOURCE.search(answer):
        style.append("it mentions the documentation, which the reader does not see")
    if re.search(r"^#{1,6} ", re.sub(r"```.*?```", "", answer, flags=re.DOTALL), re.MULTILINE):
        style.append("it has headings")
    if check := check_answer(answer):
        wrong += [problem.message for problem in check.problems]
    blocks = extract_code_blocks(answer)
    code = "\n\n".join(blocks)
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [*wrong, f"the code does not parse: {exc.msg}, line {exc.lineno}"], style
    undefined, unused = _names(code)
    if undefined:
        wrong.append(f"the code uses names that it does not import or define: {', '.join(undefined)}")
    if unused:
        style.append(f"the code imports names that it does not use: {', '.join(unused)}")
    wrong += [say for old, say in OLD.items() if re.search(old, code, re.MULTILINE)]
    style += [say for old, say in OLD_STYLE.items() if re.search(old, code) and not re.search(old, given)]
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            last = node.body[-1]
            if isinstance(last, ast.Expr) and getattr(last.value, "value", 0) is ...:
                style.append(f"the function {node.name} has no body")
    if len(blocks) > 1:
        style.append("it has more than one block of Python code")
    return wrong, style
