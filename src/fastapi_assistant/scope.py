"""Questions that have nothing to do with FastAPI get a fixed reply instead of an answer.

The system prompt asks the model to say so itself, but it never does: it answered all 16 such
questions of the evaluation, 11 of them with code. The documentation index knows better. A
question that is far from every passage of it is not about FastAPI.

Turning away a real question is worse than answering a strange one. So a question is only
declined if every one of these holds:

* it does not mention FastAPI or what comes with it;
* it reads as English, because the default embedding model knows no other language;
* it is a single paragraph: code or a log below it was not part of the measurement;
* no passage is closer to it than ``OFF_TOPIC_BELOW``;
* in a chat, all of this is true of every question so far.

``fastapi-assistant rag scope`` measures the rule on the questions in ``data/``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

# What the reader sees. It names the way out, because the first condition always lets it pass.
REPLY = (
    "This looks like a question outside FastAPI, and I can only help with FastAPI. "
    "If it is about FastAPI after all, please mention FastAPI in the question and ask again."
)

_OWN_NAMES = re.compile(
    r"fast[\s_-]?api|starlette|pydantic|uvicorn|sqlmodel|swagger|open[\s_-]?api|redoc|asgi",
    re.IGNORECASE,
)

# Everyday words of English. The first group is rare in other languages.
_ENGLISH = frozenset(
    "and any are but can could did does for from have how if it its my not of or should than that "
    "the their them then there these they this those what when where which who why with would you "
    "your".split()
)
_ALSO_ENGLISH = _ENGLISH | frozenset(
    "a about after all am an as at be been before by do has i in into is me no on one only out so "
    "some to up us was we were will".split()
)
_WORD = re.compile(r"[^\W\d_]+")


def _reads_as_english(text: str) -> bool:
    words = _WORD.findall(text.lower())
    common = sum(word in _ALSO_ENGLISH for word in words)
    return len(words) >= 4 and any(w in _ENGLISH for w in words) and common >= len(words) / 4


def is_off_topic(questions: Iterable[str], closeness: Callable[[str], float], below: float) -> bool:
    """Whether every one of ``questions`` is certainly about something else than FastAPI.

    ``closeness`` is the similarity of the passage of the documentation nearest to a text.
    """
    asked = [question.strip() for question in questions if question.strip()]
    return bool(asked) and all(
        not _OWN_NAMES.search(question)
        and "\n" not in question
        and _reads_as_english(question)
        and closeness(question) < below
        for question in reversed(asked)
    )


# -- measuring the rule -------------------------------------------------------------------
def measure(
    files: Sequence[Path], closeness: Callable[[str], float], below: float
) -> tuple[list[str], dict[str, tuple[int, int]]]:
    """The questions about FastAPI in ``files`` that would be declined, and how many of each
    group are declined, as ``{group: (declined, all)}``.

    A row with the category ``off_topic`` is about something else, every other about FastAPI.
    """
    lost: list[str] = []
    groups: dict[str, tuple[int, int]] = {}
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            off_topic = row["category"] == "off_topic"
            text = "\n\n".join(filter(None, (row["instruction"], row.get("input"))))
            declined = is_off_topic([text], closeness, below)
            if declined and not off_topic:
                lost.append(row["id"])
            kind = "off-topic" if off_topic else "FastAPI"
            group = f"{kind}, {path.stem}" + (f", {row['group']}" if "group" in row else "")
            before = groups.get(group, (0, 0))
            groups[group] = (before[0] + declined, before[1] + 1)
    return lost, groups
