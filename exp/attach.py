"""Give training rows the documentation that the service would show for their question.

    python exp/attach.py NEW_ROWS OUT

NEW_ROWS: rows written from one passage each; ``passage`` is its line in chunks.jsonl, and
``url`` and ``heading`` say which one that was. They get the search result with that passage in it:
where the search put it, or at a random place if the search missed it. A part of the rows
that exist gets its plain search result, whether it helps or not.
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

from fastapi_assistant.config import get_settings
from fastapi_assistant.datasets_tools import read_rows
from fastapi_assistant.retrieval import Passage, create_retriever, format_context

OLD_ROWS_WITH_DOCS = 150
settings = get_settings()
search = create_retriever(settings)
chunks = [json.loads(line) for line in (settings.rag_index_dir / "chunks.jsonl").open(encoding="utf-8")]
rng = random.Random(42)
stats: Counter[str] = Counter()
rows = []


def rendered(passages: list[Passage]) -> tuple[str, dict[int, Passage]]:
    return format_context(passages, settings.rag_max_context_chars)


for row in read_rows(Path(sys.argv[1])):
    chunk = chunks[row["passage"]]
    if (chunk["url"], chunk["heading"]) != (row["url"], row["heading"]):
        sys.exit(f"passage {row['passage']} is another one in this index")
    source = Passage(chunk["url"], chunk["heading"], chunk["text"], score=1.0)
    found = search.retrieve(row["instruction"], settings.rag_top_k)
    text, _ = rendered(found)
    place = next((i for i, p in enumerate(found) if p.text == source.text), None)
    stats["new: search " + ("missed it" if place is None else f"put it at {place + 1}")] += 1
    if source.text not in text:
        others = [p for p in found if p.text != source.text][: settings.rag_top_k - 1]
        place = rng.randrange(len(others) + 1)
        while True:
            passages = [*others[:place], source, *others[place:]]
            text, _ = rendered(passages)
            if source.text in text:
                break
            place -= 1
        stats[f"new: put at {place + 1}"] += 1
    rows.append({"instruction": row["instruction"], "input": text, "output": row["output"], "kind": "new"})

old = [row for row in read_rows(settings.train_path) if not row["input"].strip()]
rng.shuffle(old)
taken = 0
for row in old:
    if taken == OLD_ROWS_WITH_DOCS:
        break
    text, included = rendered(search.retrieve(row["instruction"], settings.rag_top_k))
    if not included:
        stats["old: nothing found"] += 1
        continue
    taken += 1
    rows.append({**{k: row[k] for k in ("instruction", "output")}, "input": text, "kind": "old"})

with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as fh:
    fh.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
for name, count in sorted(stats.items()):
    print(f"{count:4} {name}")
sizes = sorted(len(row["input"]) for row in rows)
print(len(rows), "rows; characters of documentation: median", sizes[len(sizes) // 2], "most", sizes[-1])
