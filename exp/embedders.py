"""Search with another embedding model, other passage lengths and other weights.

    python exp/embedders.py MODEL REPO_WORKDIR

Only training questions: the setting that is chosen here is confirmed on the development
questions afterwards. "names" is the share of the needed API names in a prompt of 1500
characters; "passage" is how often the passage that a question was written from is among the
first ones.
"""

import json
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "exp")
from needs import load

from fastapi_assistant import retrieval
from fastapi_assistant.config import PROJECT_ROOT, get_settings
from fastapi_assistant.docs_corpus import (
    chunk_pages,
    download_fastapi_repo,
    installed_fastapi_ref,
    is_code,
    load_doc_pages,
    split_blocks,
)

model, workdir = sys.argv[1], Path(sys.argv[2])
PREFIXES = {  # question, passage: what the model cards ask for
    "nomic-ai/nomic-embed-text-v1.5-Q": ("search_query: ", "search_document: "),
    "snowflake/snowflake-arctic-embed-s": ("Represent this sentence for searching relevant passages: ", ""),
    "snowflake/snowflake-arctic-embed-m": ("Represent this sentence for searching relevant passages: ", ""),
    "bge-small, with the instruction": ("Represent this sentence for searching relevant passages: ", ""),
}
ask, tell = PREFIXES.get(model, ("", ""))
name = "BAAI/bge-small-en-v1.5" if model.startswith("bge-small") else model


class WithPrefix(retrieval.FastEmbedEmbedder):
    def embed_passages(self, texts):
        return super().embed_passages([tell + text for text in texts])

    def embed_query(self, text):
        return super().embed_query(ask + text)


settings = get_settings()
embedder = WithPrefix(name, settings.embedding_cache_dir)
single = WithPrefix(name, settings.embedding_cache_dir, threads=1)
rows = [json.loads(line) for line in open("exp/rows/new.jsonl", encoding="utf-8")]
new = {row["instruction"] for row in rows}
seen = {}
for item in load(PROJECT_ROOT)[0][: 502 + len(rows)]:
    if item["need"]:
        seen.setdefault(item["q"], item)
groups = {"old": [i for i in seen.values() if i["q"] not in new], "new": [i for i in seen.values() if i["q"] in new]}
start = time.perf_counter()
for item in list(seen.values())[:50]:
    single.embed_query(item["q"])
print(f"RESULT {model}: dim {embedder.dim}, {20 * (time.perf_counter() - start):.0f} ms per question on one thread, questions", {k: len(v) for k, v in groups.items()})


def merge(weight):
    def merged(by_meaning, by_words):
        scores = {}
        for ranking, w in ((by_meaning, weight), (by_words, 1.0)):
            for rank, key in enumerate(ranking, 1):
                scores[key] = scores.get(key, 0.0) + w / (60 + rank)
        return sorted(scores, key=lambda key: -scores[key])

    return merged if weight else lambda by_meaning, by_words: by_meaning


def has(text, name):
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) is not None


pages = load_doc_pages(download_fastapi_repo(installed_fastapi_ref(), workdir))
for size in (1200, 800, 500):
    chunks = chunk_pages(pages, max_chars=size)
    where = Path(tempfile.mkdtemp())
    start = time.perf_counter()
    retrieval.build_local_index(chunks, embedder, where, {})
    took = time.perf_counter() - start
    index = retrieval.LocalIndexRetriever(where, embedder, 0.0)
    print(f"RESULT {model} {size}: {len(chunks)} passages in {took:.0f} s")
    for label, weight in (("equal", 1.0), ("meaning x2", 2.0), ("meaning only", 0.0)):
        retrieval._merge = merge(weight)
        found = {q: index.retrieve(q, 10) for q in [*seen, *new]}
        text = f"RESULT {model} {size} {label:12}"
        for group, items in groups.items():
            for k in (3, 6):
                share = [np.mean([has(retrieval.format_context(found[i["q"]][:k], 1500)[0], n) for n in i["need"]]) for i in items]
                text += f" | {group} top {k}: names {np.mean(share):.3f}"
        if size == 1200:
            places = []
            for row in rows:
                source = chunks[row["passage"]]
                assert source.heading == row["heading"]
                code = {b for b in split_blocks(source.text) if is_code(b)}
                same = [p.text == source.text or bool(code) and all(b in p.text for b in code) for p in found[row["instruction"]]]
                places.append(same.index(True) + 1 if True in same else 99)
            text += " | passage in 1/3/5/10: " + "/".join(f"{np.mean(np.array(places) <= n):.2f}" for n in (1, 3, 5, 10))
        print(text, flush=True)
