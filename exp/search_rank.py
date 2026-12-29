"""At which place the search puts the passage that a training question was written from.

    python exp/search_rank.py exp/rows/new.jsonl

The question names the goal and not the API, as people ask. A passage with the same code
counts as the same one, and "page" counts any passage of its page.
"""

import json
import sys

import numpy as np

from fastapi_assistant.config import get_settings
from fastapi_assistant.docs_corpus import is_code, split_blocks
from fastapi_assistant.retrieval import FastEmbedEmbedder, LocalIndexRetriever, _merge

settings = get_settings()
embedder = FastEmbedEmbedder(settings.embedding_model, settings.embedding_cache_dir)
index = LocalIndexRetriever(settings.rag_index_dir, embedder, 0.0)
chunks = index._corpus.chunks
rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
LIMITS = (1, 3, 5, 10, 20, 50)
code = {key: {b for b in split_blocks(chunk.text) if is_code(b)} for key, chunk in chunks.items()}
ranks: dict[tuple[str, str], list[int]] = {}
for row in rows:
    source = row["passage"]
    assert chunks[source].heading == row["heading"]
    same = {key for key in chunks if key == source or (code[source] and code[source] <= code[key])}
    page = {key for key, chunk in chunks.items() if chunk.url == row["url"]}
    similarity = index._similarities(embedder.embed_query(row["instruction"]), [])
    meaning = sorted(similarity, key=lambda key: -similarity[key])[:50]
    words = index._corpus.by_words(row["instruction"], 50)
    for name, ranking in (("meaning", meaning), ("words", words), ("both (now)", _merge(meaning, words)[:50])):
        for what, wanted in (("passage", same), ("page", page)):
            place = next((n for n, key in enumerate(ranking, 1) if key in wanted), 999)
            ranks.setdefault((what, name), []).append(place)
print("RESULT", len(rows), "questions; share found within the first", *LIMITS)
for (what, name), places in sorted(ranks.items()):
    print(f"RESULT {what:8} {name:12}", *(f"{np.mean(np.array(places) <= limit):.2f}" for limit in LIMITS))
