"""What the API reference adds to the documentation in the prompt, at the same length.

    python exp/reference_search.py

The reference pages of the website are generated, so the index does not have them. Here every
documented argument is an entry of its own, searched like the passages. Settings are chosen on
the training questions; the development questions only confirm.
"""

import json
import re
import sys
from collections.abc import Sequence

import numpy as np

sys.path[:0] = ["exp", "exp/old"]
from api_reference import read_reference
from needs import load

from fastapi_assistant.config import PROJECT_ROOT, get_settings
from fastapi_assistant.evaluation import paired_interval
from fastapi_assistant.keyword_search import KeywordIndex
from fastapi_assistant.retrieval import FastEmbedEmbedder, LocalIndexRetriever, _merge, format_context

settings = get_settings()
embedder = FastEmbedEmbedder(settings.embedding_model, settings.embedding_cache_dir)
passages = LocalIndexRetriever(settings.rag_index_dir, embedder, 0.0)
entries: dict[tuple[str, str], str] = {}  # the same argument of get, post, put, ... once
for ref in read_reference():
    call = f"{ref.name}({ref.argument}{'=' + ref.default if ref.default else ''})" if ref.argument else ref.name
    line = f"- `{call}` ({ref.owner.rpartition('.')[0]}): {ref.description}"
    entries.setdefault((ref.argument or ref.name, ref.description), line)
lines = list(entries.values())
vectors = np.asarray(embedder.embed_passages(lines))
words = KeywordIndex(lines)
print(f"RESULT {len(lines)} entries, median {int(np.median([len(line) for line in lines]))} characters")


def best_entries(question: str, count: int) -> list[str]:
    similarity = vectors @ embedder.embed_query(question)
    ranking = _merge(list(np.argsort(-similarity)[:50]), words.search(question, 50))
    return [lines[i] for i in ranking[:count]]


def has(text: str, name: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) is not None


def coverage(items: Sequence[dict], top_k: int, count: int, chars: int) -> np.ndarray:
    share = []
    for item in items:
        listed = "\n".join(best_entries(item["q"], count)) if count else ""
        found = passages.retrieve(item["q"], top_k) if top_k else []
        text = listed + "\n\n" + format_context(found, max(chars - len(listed), 100))[0]
        share.append(np.mean([has(text, name) for name in item["need"]]))
    return np.array(share)


questions = {json.loads(x)["instruction"] for x in list(open("data/fastapi_qa_train.jsonl", encoding="utf-8"))[:502]}
seen: dict[str, dict] = {}
for item in load(PROJECT_ROOT)[0]:
    if item["need"] and item["q"] in questions:
        seen.setdefault(item["q"], item)
dev = []
for line in open("data/fastapi_qa_dev.jsonl", encoding="utf-8"):
    row = json.loads(line)
    dev.append({"q": row["instruction"], "need": {n for n in row["must_include"] if not has(row["instruction"], n)}})
for label, items in (("training", list(seen.values())), ("development", dev)):
    now = coverage(items, 3, 0, 1500)
    print(f"RESULT {label}: {len(items)} questions, passages only: names {now.mean():.3f}, all names {(now == 1).mean():.3f}")
    for top_k, count, chars in ((3, 2, 1500), (3, 4, 1500), (2, 6, 1500), (1, 8, 1500), (0, 10, 1500), (3, 4, 2200), (3, 8, 3000)):
        got = coverage(items, top_k, count, chars)
        low, high = paired_interval(list(got - now))
        print(f"RESULT   {top_k} passages, {count:2} entries, {chars}: names {got.mean():.3f}, all names {(got == 1).mean():.3f}, {(got - now).mean():+.3f} ({low:+.3f} {high:+.3f})")
