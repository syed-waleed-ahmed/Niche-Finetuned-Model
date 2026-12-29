"""The Python code blocks of a Markdown text: an answer or a documentation passage."""

from __future__ import annotations

import re

_FENCE = re.compile(r"^[ \t]*(`{3,})[ \t]*([^\n]*)$", re.MULTILINE)
_PYTHON_TAGS = {"", "python", "py"}


def _unindent(line: str, width: int) -> str:
    """``line`` without up to ``width`` leading blanks."""
    blanks = len(line) - len(line.lstrip(" \t"))
    return line[min(blanks, width) :]


def extract_code_blocks(text: str) -> list[str]:
    """The Python (or untagged) code blocks of a Markdown text, as a reader sees them.

    A block inside a list is indented together with its fence. Markdown removes that
    indentation, so it is not part of the code.
    """
    blocks: list[str] = []
    fence_len = 0
    indent = 0
    keep = False
    pending: list[str] = []
    for line in text.splitlines(keepends=True):
        fence = _FENCE.match(line)
        if fence_len == 0:
            if fence:
                fence_len = len(fence.group(1))
                indent = fence.start(1)
                info = fence.group(2).strip()
                language = info.split()[0].lower() if info else ""
                keep = language in _PYTHON_TAGS
                pending = []
            continue
        if fence and len(fence.group(1)) >= fence_len and not fence.group(2).strip():
            if keep:
                block = "".join(pending)
                if block.strip():
                    blocks.append(block)
            fence_len = 0
            keep = False
            pending = []
            continue
        pending.append(_unindent(line, indent))
    return blocks
