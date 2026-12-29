"""Search by words (Okapi BM25) over the documentation passages.

Embeddings find a passage that means the same as the question. They are weak on what
matters most here, the exact names: ``root_path`` and ``allow_origins`` are rare words that
say precisely which passage is needed. BM25 is strong on those, so the two are combined.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_NAME_PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_STOP_WORDS = frozenset(
    "a an and any are as at be been but by can do does for from get has have how i if in into is"
    " it its me my no not of on one only or our should so that the their then there these they"
    " this to use using want was we what when where which who why will with would you your".split()
)


def words(text: str) -> list[str]:
    """The words of ``text`` in lower case. A name also counts as its parts.

    ``CORSMiddleware`` gives corsmiddleware, cors and middleware, and ``allow_origins``
    gives allow_origins, allow, origins and origin, so a question finds a name without
    spelling it.
    """
    found: list[str] = []
    for word in _WORD.findall(text):
        for term in dict.fromkeys([word.lower(), *(p.lower() for p in _NAME_PART.findall(word))]):
            if term in _STOP_WORDS:
                continue
            found.append(term)
            if len(term) > 3 and term.endswith("s") and not term.endswith("ss"):
                found.append(term[:-1])
    return found


class KeywordIndex:
    """BM25 scores of a fixed list of texts, computed in advance for every word."""

    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self._size = len(texts)
        counts = [Counter(words(text)) for text in texts]
        lengths = np.array([sum(c.values()) for c in counts], dtype=np.float64)
        relative = lengths / max(lengths.mean(), 1.0) if texts else lengths
        found: dict[str, list[tuple[int, int]]] = {}
        for i, count in enumerate(counts):
            for word, n in count.items():
                found.setdefault(word, []).append((i, n))
        self._weights: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for word, places in found.items():
            at = np.array([i for i, _ in places])
            times = np.array([n for _, n in places], dtype=np.float64)
            rarity = math.log(1 + (self._size - len(places) + 0.5) / (len(places) + 0.5))
            saturation = times * (k1 + 1) / (times + k1 * (1 - b + b * relative[at]))
            self._weights[word] = (at, rarity * saturation)

    def search(self, query: str, limit: int) -> list[int]:
        """The positions of the best texts, best first. Texts without a match are left out."""
        scores = np.zeros(self._size)
        for word in set(words(query)):
            if word in self._weights:
                at, weight = self._weights[word]
                scores[at] += weight
        best = np.argsort(-scores, kind="stable")[:limit]
        return [int(i) for i in best if scores[i] > 0]
