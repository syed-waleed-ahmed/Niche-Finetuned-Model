"""Search in the API reference: every documented argument is an entry of its own."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "old"))
from api_reference import read_reference  # noqa: E402

from fastapi_assistant.keyword_search import KeywordIndex  # noqa: E402
from fastapi_assistant.retrieval import _merge  # noqa: E402


class ReferenceSearch:
    def __init__(self, embedder):
        entries = {}  # the same argument of get, post, put, ... once
        for ref in read_reference():
            default = f"={ref.default}" if ref.default else ""
            call = f"{ref.name}({ref.argument}{default})" if ref.argument else ref.name
            line = f"- `{call}` ({ref.owner.rpartition('.')[0]}): {ref.description}"
            entries.setdefault((ref.argument or ref.name, ref.description), line)
        self.lines = list(entries.values())
        self._embedder = embedder
        self._vectors = np.asarray(embedder.embed_passages(self.lines))
        self._words = KeywordIndex(self.lines)

    def find(self, question, count):
        by_meaning = np.argsort(-(self._vectors @ self._embedder.embed_query(question)))[:50]
        return [self.lines[i] for i in _merge(by_meaning.tolist(), self._words.search(question, 50))[:count]]
