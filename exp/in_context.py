"""How many development questions get every needed name into the prompt, per setting.

    python exp/in_context.py data/fastapi_qa_dev.jsonl OUT

A name that the question already has is not counted. OUT has, per question, the needed names
and which of them the setting of the service brings.
"""

import json
import re
import sys

from fastapi_assistant.config import get_settings
from fastapi_assistant.retrieval import create_retriever, format_context

settings = get_settings()
search = create_retriever(settings)
rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]


def has(text: str, name: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) is not None


needs = {r["id"]: [n for n in r["must_include"] if not has(r["instruction"] + (r.get("input") or ""), n)] for r in rows}
found = {r["id"]: search.retrieve(r["instruction"], 20) for r in rows}
now = (settings.rag_top_k, settings.rag_max_context_chars)
out = {}
print(sum(map(bool, needs.values())), "of", len(rows), "questions need a name that they do not say")
for top_k, chars in (now, (3, 3000), (5, 3000), (5, 6000), (10, 6000), (20, 24000)):
    every, share = 0, []
    for key, names in needs.items():
        if not names:
            continue
        # The first results stay the same with a larger top_k.
        text, _ = format_context(found[key][:top_k], chars)
        there = [name for name in names if has(text, name)]
        every += len(there) == len(names)
        share.append(len(there) / len(names))
        if (top_k, chars) == now:
            out[key] = {"needs": names, "there": there}
    print(f"RESULT top {top_k:2} {chars:5} characters: all names {every} questions, names {sum(share) / len(share):.3f}")
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"))
