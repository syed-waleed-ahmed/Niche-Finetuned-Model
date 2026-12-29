"""Short API entries for the prompt: what to import and how it is called.

A small model knows how a FastAPI program looks, but invents names. An entry gives it the
import and one real call, in about 40 characters where a documentation passage needs 1,200.
That matters on a CPU, which reads a prompt at about 26 tokens per second.

The entries come from the example code in the documentation passages that fit the question:
what the best passages use is what the answer will need. So an entry never contains anything
that the documentation does not, and the names are checked against the installed version.
"""

from __future__ import annotations

import ast
import importlib
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from .apicheck import ApiUse, api_uses
from .code_blocks import extract_code_blocks
from .docs_corpus import DocChunk

# A longer call is an example of its own, not a reminder of how the call looks.
MAX_CALL_CHARS = 200
# What more than this share of the examples use, the model knows: FastAPI() and app.get().
COMMON = 0.25


def uses_in(chunks: Mapping[int, DocChunk]) -> dict[int, list[ApiUse]]:
    """What the code in every passage uses, without what is deprecated.

    A long example is spread over several passages and only the first has the imports, so
    those of the whole page explain the names in each of them.
    """
    code = {key: extract_code_blocks(chunk.text) for key, chunk in chunks.items()}
    setup: dict[str, dict[str, None]] = {}
    for key, chunk in chunks.items():
        for block in code[key]:
            setup.setdefault(chunk.url, {}).update(dict.fromkeys(_setup(block)))
    uses = {key: api_uses(code[key], [*setup.get(chunk.url, ())]) for key, chunk in chunks.items()}
    # One thing can be imported from several places, and the docs do: WebSocket is in fastapi
    # and in fastapi.websockets. The place used most stands for all.
    places: dict[int, Counter[str]] = defaultdict(Counter)
    for found in uses.values():
        for use in found:
            places[id(_target(use.name))][use.name] += 1
    return {
        key: [
            replace(use, name=places[id(_target(use.name))].most_common(1)[0][0])
            for use in found
            if not _left_out(use)
        ]
        for key, found in uses.items()
    }


def _setup(block: str) -> list[str]:
    """The imports of an example and lines such as ``app = FastAPI()``."""
    try:
        tree = ast.parse(block)
    except SyntaxError:
        return []
    return [
        ast.unparse(node)
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        or (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call))
    ]


def _target(path: str) -> Any:
    module, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module), name)


def _left_out(use: ApiUse) -> bool:
    """What is deprecated, and the old API that the migration guide shows."""
    target = _target(use.name)
    if use.method:
        target = getattr(target, use.method)
    return hasattr(target, "__deprecated__") or use.name.startswith("pydantic.v1.")


def _keywords(call: str) -> int:
    node = ast.parse(call.removeprefix("@"), mode="eval").body
    return len(node.keywords) if isinstance(node, ast.Call) else 0


class ApiEntries:
    """Chooses the entries for a question from the passages that were found for it."""

    # How many of the best passages have a say.
    DEPTH = 30

    def __init__(self, uses: dict[int, list[ApiUse]]) -> None:
        self._calls: dict[int, dict[tuple[str, str], list[str]]] = {}
        for key, found in uses.items():
            calls: dict[tuple[str, str], list[str]] = {}
            for use in found:
                calls.setdefault((use.name, use.method), [])
                if use.code and len(use.code) <= MAX_CALL_CHARS:
                    calls[use.name, use.method].append(use.code)
            if calls:
                self._calls[key] = calls
        in_passages = Counter(name for calls in self._calls.values() for name in calls)
        self._rarity = {
            name: math.log(1 + len(self._calls) / n)
            for name, n in in_passages.items()
            if n <= max(1, COMMON * len(self._calls))
        }

    def render(self, ranking: Sequence[int], limit: int) -> str:
        """Up to ``limit`` entries as Python code: the imports, then the calls.

        ``ranking`` has the keys of the passages, best first.
        """
        scores: Counter[tuple[str, str]] = Counter()
        calls: dict[tuple[str, str], list[str]] = defaultdict(list)
        for rank, key in enumerate(ranking[: self.DEPTH]):
            for name, code in self._calls.get(key, {}).items():
                if name in self._rarity:
                    scores[name] += self._rarity[name] / (3 + rank)  # type: ignore[assignment]
                    calls[name] += code
        chosen = [name for name, _ in scores.most_common(limit)]
        # Of the calls in the best passages, the one that shows the most arguments.
        examples = [max(calls[name][:4], key=_keywords) for name in chosen if calls[name]]
        return "\n".join([*_imports(chosen), *_without_repeats(examples)])


def _imports(names: Iterable[tuple[str, str]]) -> list[str]:
    modules: dict[str, dict[str, None]] = {}
    for path, _ in names:
        module, _, name = path.rpartition(".")
        modules.setdefault(module, {})[name] = None
    return [f"from {module} import {', '.join(found)}" for module, found in modules.items()]


def _without_repeats(calls: list[str]) -> list[str]:
    """Leave out a call that stands inside another one, such as Depends(get_user)."""
    return [
        call
        for i, call in enumerate(calls)
        if not any(call in other for j, other in enumerate(calls) if j != i and call != other)
        and call not in calls[:i]
    ]
