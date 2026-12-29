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
from collections.abc import Iterable, Sequence

from .apicheck import ApiUse, api_uses
from .code_blocks import extract_code_blocks

# A longer call is an example of its own, not a reminder of how the call looks.
MAX_CALL_CHARS = 200
# What more than this share of the examples use, the model knows: FastAPI() and app.get().
COMMON = 0.25


def uses_in(text: str) -> list[ApiUse]:
    """What the code in a passage uses, without what is deprecated."""
    return [use for use in api_uses(extract_code_blocks(text)) if not _deprecated(use)]


def _deprecated(use: ApiUse) -> bool:
    module, _, name = use.name.rpartition(".")
    target = getattr(importlib.import_module(module), name)
    if use.method:
        target = getattr(target, use.method)
    return hasattr(target, "__deprecated__")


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
