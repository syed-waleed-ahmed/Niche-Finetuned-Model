"""Retrieval-augmented generation over the FastAPI documentation.

A 1B model cannot memorize an API surface. Retrieval puts the relevant
documentation into the prompt at answer time, through the same ``context`` slot the
training format already uses (see :func:`fastapi_assistant.prompts.build_messages`).

The passages are found by meaning (embeddings) and by words (BM25), and the two orders are
merged. Two interchangeable index backends:

* ``local`` — a NumPy matrix shipped with the model (no database; good for the
  free tier and for a single replica).
* ``pgvector`` — the ``doc_chunks`` table in Postgres (shared by all replicas).
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import asdict, astuple, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .api_entries import ApiEntries, uses_in
from .apicheck import ApiUse
from .config import Settings
from .docs_corpus import DOCS_BASE_URL, DocChunk, is_code, split_blocks
from .keyword_search import KeywordIndex

log = logging.getLogger(__name__)

# What is left of a passage that does not fit says something only from about this length.
MIN_SHORTENED_CHARS = 150


@dataclass(frozen=True)
class Passage:
    url: str
    heading: str
    text: str
    score: float


class Embedder(Protocol):
    dim: int

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[Passage]: ...


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


def _vector_literal(vector: np.ndarray) -> str:
    """How pgvector reads a vector."""
    return "[" + ",".join(f"{x:.6f}" for x in vector) + "]"


class FastEmbedEmbedder:
    """ONNX sentence embeddings via ``fastembed`` (no torch needed)."""

    def __init__(self, model_name: str, cache_dir: Path | None = None) -> None:
        from fastembed import TextEmbedding

        kwargs: dict[str, Any] = {"cache_dir": str(cache_dir)} if cache_dir else {}
        self._model = TextEmbedding(model_name=model_name, **kwargs)
        self.dim = int(self.embed_query("probe").shape[-1])

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        vectors = np.asarray(list(self._model.passage_embed(texts)), dtype=np.float32)
        return _normalize(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        vector = np.asarray(next(iter(self._model.query_embed([text]))), dtype=np.float32)
        return _normalize(vector)


def _text(chunk: DocChunk) -> str:
    """What is searched of a passage."""
    return f"{chunk.heading}\n{chunk.text}"


def _merge(*rankings: list[int]) -> list[int]:
    """One order from several, by reciprocal rank fusion (Cormack et al., 2009).

    It needs only the ranks, because a cosine and a BM25 score do not compare.
    """
    scores: Counter[int] = Counter()
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            scores[key] += 1 / (60 + rank)  # type: ignore[assignment]
    return [key for key, _ in scores.most_common()]


class _Corpus:
    """The passages of an index by their key, an integer, and what is made of their texts."""

    def __init__(self, chunks: dict[int, DocChunk], uses: dict[int, list[ApiUse]]) -> None:
        self.chunks = chunks
        self.api = ApiEntries(uses)
        self._keys = list(chunks)
        self._keywords = KeywordIndex([_text(chunk) for chunk in chunks.values()])

    def by_words(self, query: str, limit: int) -> list[int]:
        return [self._keys[i] for i in self._keywords.search(query, limit)]


class _IndexChangedError(Exception):
    """The index was built again: its passages have other keys than the ones in memory."""


class HybridRetriever(ABC):
    """Search by meaning and by words over the same passages.

    The subclasses say where the passages and their embeddings are.
    """

    # How many passages of each ranking are merged.
    DEPTH = 50

    def __init__(self, embedder: Embedder, min_score: float, api_entries: int) -> None:
        self._embedder = embedder
        self._min_score = min_score
        self._api_entries = api_entries
        self._corpus = _Corpus({}, {})

    @abstractmethod
    def _similarities(self, vector: np.ndarray, also: list[int]) -> dict[int, float]:
        """The cosine similarity of the nearest passages, and of those in ``also``."""

    def retrieve(self, query: str, k: int) -> list[Passage]:
        corpus = self._corpus
        by_words = corpus.by_words(query, self.DEPTH)
        similarity = self._similarities(self._embedder.embed_query(query), by_words)
        if not similarity.keys() <= corpus.chunks.keys():
            raise _IndexChangedError
        by_meaning = sorted(similarity, key=lambda key: -similarity[key])[: self.DEPTH]
        # Words alone do not make a question one about FastAPI: "What is a good response to
        # an apology?" has "response" in it.
        if not by_meaning or similarity[by_meaning[0]] < self._min_score:
            return []
        ranking = _merge(by_meaning, by_words)
        passages: list[Passage] = []
        if api := corpus.api.render(ranking, self._api_entries):
            version = importlib.metadata.version("fastapi")
            passages.append(
                Passage(
                    url=f"{DOCS_BASE_URL}reference/",
                    heading=f"Imports and calls in FastAPI {version}",
                    text=f"```python\n{api}\n```",
                    score=similarity[by_meaning[0]],
                )
            )
            k += 1
        code: set[str] = set()
        for key in ranking:
            if len(passages) == k:
                break
            chunk = corpus.chunks[key]
            # A page repeats its example under several headings.
            blocks = {block for block in split_blocks(chunk.text) if is_code(block)}
            if blocks and blocks <= code:
                continue
            code |= blocks
            passages.append(
                Passage(chunk.url, chunk.heading, chunk.text, score=similarity.get(key, 0.0))
            )
        return passages


class LocalIndexRetriever(HybridRetriever):
    """An index in files, held in memory (fine to ~100k chunks)."""

    def __init__(
        self, index_dir: Path, embedder: Embedder, min_score: float = 0.0, api_entries: int = 0
    ) -> None:
        super().__init__(embedder, min_score, api_entries)
        meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
        self._embeddings = np.load(index_dir / "embeddings.npy")
        with (index_dir / "chunks.jsonl").open(encoding="utf-8") as fh:
            chunks = [DocChunk(**json.loads(line)) for line in fh if line.strip()]
        if len(chunks) != self._embeddings.shape[0]:
            raise ValueError("RAG index is corrupt: chunk and embedding counts differ")
        if meta.get("dim") != embedder.dim:
            raise ValueError(
                f"RAG index dim {meta.get('dim')} does not match embedder dim {embedder.dim}"
            )
        self.meta = meta
        with (index_dir / "api_uses.jsonl").open(encoding="utf-8") as fh:
            uses = [[ApiUse(*use) for use in json.loads(line)] for line in fh]
        self._corpus = _Corpus(dict(enumerate(chunks)), dict(enumerate(uses)))

    def _similarities(self, vector: np.ndarray, also: list[int]) -> dict[int, float]:
        return dict(enumerate((self._embeddings @ vector).tolist()))


class PgVectorRetriever(HybridRetriever):
    """An index in Postgres, which the replicas share. The database compares the embeddings;
    the words are searched here, over a copy of the texts from the first question on."""

    def __init__(
        self,
        database_url: str,
        embedder: Embedder,
        index_version: str,
        min_score: float = 0.0,
        api_entries: int = 0,
    ) -> None:
        from psycopg_pool import ConnectionPool

        super().__init__(embedder, min_score, api_entries)
        self._pool = ConnectionPool(database_url, min_size=0, max_size=2, open=False)
        self._opened = False
        self._version = index_version

    def _load(self) -> None:
        with self._pool.connection(timeout=10.0) as conn:
            rows = conn.execute(
                "SELECT id, url, heading, content FROM doc_chunks"
                " WHERE index_version = %s ORDER BY id",
                (self._version,),
            ).fetchall()
        chunks = {r[0]: DocChunk(url=r[1], heading=r[2], text=r[3]) for r in rows}
        self._corpus = _Corpus(chunks, {key: uses_in(c.text) for key, c in chunks.items()})

    def retrieve(self, query: str, k: int) -> list[Passage]:
        if not self._opened:
            self._pool.open(wait=False)
            self._opened = True
        if not self._corpus.chunks:
            self._load()
        try:
            return super().retrieve(query, k)
        except _IndexChangedError:
            self._load()
            return super().retrieve(query, k)

    def _similarities(self, vector: np.ndarray, also: list[int]) -> dict[int, float]:
        literal = _vector_literal(vector)
        with self._pool.connection(timeout=10.0) as conn:
            rows = conn.execute(
                "(SELECT id, 1 - (embedding <=> %(vector)s::vector) FROM doc_chunks"
                " WHERE index_version = %(version)s"
                " ORDER BY embedding <=> %(vector)s::vector LIMIT %(limit)s)"
                " UNION SELECT id, 1 - (embedding <=> %(vector)s::vector) FROM doc_chunks"
                " WHERE index_version = %(version)s AND id = ANY(%(also)s)",
                {
                    "vector": literal,
                    "version": self._version,
                    "limit": self.DEPTH,
                    "also": also,
                },
            ).fetchall()
        return {int(r[0]): float(r[1]) for r in rows}


def _shortened(text: str, max_chars: int) -> str:
    """The first paragraphs and code blocks of ``text`` that fit. None is cut open."""
    kept = ""
    for block in split_blocks(text):
        longer = f"{kept}\n\n{block}" if kept else block
        if len(longer) > max_chars:
            break
        kept = longer
    return kept if len(kept) >= MIN_SHORTENED_CHARS else ""


def format_context(passages: list[Passage], max_chars: int) -> tuple[str, dict[int, Passage]]:
    """Render passages into the prompt's context block within a character budget.

    Also returns the passages that are in the block, by their number there. One that does
    not fit is shortened, or left out if too little of it would remain. Half a code block
    is never in the prompt, because the model continues what it reads.
    """
    parts: list[str] = []
    included: dict[int, Passage] = {}
    used = 0
    for passage in passages:
        number = len(included) + 1
        header = f"[{number}] {passage.heading}\n"
        room = max_chars - used - len(header)
        text = passage.text if len(passage.text) <= room else _shortened(passage.text, room)
        if not text:
            continue
        parts.append(header + text)
        included[number] = passage
        used += len(parts[-1]) + 2
    return "\n\n".join(parts), included


# -- index building -------------------------------------------------------------
def build_local_index(
    chunks: list[DocChunk], embedder: Embedder, out_dir: Path, meta: dict
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    embeddings = embedder.embed_passages([_text(c) for c in chunks])
    np.save(out_dir / "embeddings.npy", embeddings.astype(np.float32))
    with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    with (out_dir / "api_uses.jsonl").open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            uses = [astuple(use) for use in uses_in(chunk.text)]
            fh.write(json.dumps(uses, ensure_ascii=False) + "\n")
    (out_dir / "meta.json").write_text(
        json.dumps({**meta, "dim": embedder.dim, "count": len(chunks)}, indent=2), encoding="utf-8"
    )
    return out_dir


def build_pgvector_index(
    chunks: list[DocChunk], embedder: Embedder, database_url: str, index_version: str
) -> int:
    import psycopg

    embeddings = embedder.embed_passages([_text(c) for c in chunks])
    with psycopg.connect(database_url, autocommit=False) as conn:
        conn.execute("DELETE FROM doc_chunks WHERE index_version = %s", (index_version,))
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO doc_chunks (index_version, url, heading, content, embedding)"
                " VALUES (%s, %s, %s, %s, %s::vector)",
                [
                    (
                        index_version,
                        c.url,
                        c.heading,
                        c.text,
                        _vector_literal(e),
                    )
                    for c, e in zip(chunks, embeddings, strict=True)
                ],
            )
        conn.commit()
    return len(chunks)


def create_retriever(settings: Settings, embedder: Embedder | None = None) -> Retriever:
    """The retriever for ``RAG_BACKEND``, whether or not ``RAG_ENABLED`` is set.

    ``RAG_ENABLED`` is only the default for requests that do not say ``use_retrieval``.
    """
    embedder = embedder or FastEmbedEmbedder(settings.embedding_model, settings.embedding_cache_dir)
    if settings.rag_backend == "pgvector":
        if not settings.database_url:
            raise ValueError("RAG_BACKEND=pgvector requires DATABASE_URL")
        return PgVectorRetriever(
            settings.database_url,
            embedder,
            settings.rag_index_version,
            settings.rag_min_score,
            settings.rag_api_entries,
        )
    return LocalIndexRetriever(
        settings.rag_index_dir, embedder, settings.rag_min_score, settings.rag_api_entries
    )
