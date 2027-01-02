"""The code blocks of a Markdown answer."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

_FENCE = re.compile(r"^[ \t]*(`{3,})[ \t]*([^\n]*)$", re.MULTILINE)
_PYTHON_TAGS = {"python", "py"}


@dataclass(frozen=True)
class CodeBlock:
    code: str
    tagged: bool  # the fence says Python; without a tag it can also be a shell command


def _unindent(line: str, width: int) -> str:
    """``line`` without up to ``width`` leading blanks."""
    blanks = len(line) - len(line.lstrip(" \t"))
    return line[min(blanks, width) :]


def _scan(text: str) -> Iterator[tuple[CodeBlock, bool]]:
    """Each Python (or untagged) code block, and whether it has an end."""
    fence_len = 0
    indent = 0
    language = ""
    pending: list[str] = []
    for line in text.splitlines(keepends=True):
        fence = _FENCE.match(line)
        if fence_len == 0:
            if fence:
                fence_len = len(fence.group(1))
                indent = fence.start(1)
                info = fence.group(2).strip()
                language = info.split()[0].lower() if info else ""
                pending = []
            continue
        if fence and len(fence.group(1)) >= fence_len and not fence.group(2).strip():
            code = "".join(pending)
            tagged = language in _PYTHON_TAGS
            if (tagged or not language) and code.strip():
                yield CodeBlock(code, tagged), True
            fence_len = 0
            continue
        pending.append(_unindent(line, indent))
    if fence_len and (language in _PYTHON_TAGS or not language):
        yield CodeBlock("".join(pending), language in _PYTHON_TAGS), False


def python_blocks(text: str) -> list[CodeBlock]:
    """The Python (or untagged) code blocks of a Markdown text, as a reader sees them.

    A block inside a list is indented together with its fence. Markdown removes that
    indentation, so it is not part of the code. A block without an end is left out: the
    answer was cut off there.
    """
    return [block for block, ended in _scan(text) if ended]


def has_python_block(text: str) -> bool:
    """Whether the text has a Python (or untagged) code block, with or without an end."""
    return any(True for _ in _scan(text))


def extract_code_blocks(text: str) -> list[str]:
    """The code of :func:`python_blocks`."""
    return [block.code for block in python_blocks(text)]
