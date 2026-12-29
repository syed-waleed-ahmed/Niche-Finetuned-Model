"""Give training rows the documentation that the service would show for their question.

    python exp/attach.py NEW_ROWS OUT

NEW_ROWS: rows written from one passage each; ``passage`` is its line in chunks.jsonl, and
``url`` and ``heading`` say which one that was. They get the search result if it has that
passage. If not, the passage is put into it, not always first: the model must not learn that
the first passage is the right one. A part of the rows that exist gets its plain search
result, whether it helps or not.
"""

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from fastapi_assistant.config import get_settings
from fastapi_assistant.datasets_tools import read_rows
from fastapi_assistant.retrieval import Passage, create_retriever, format_context

OLD_ROWS_WITH_DOCS = 150
DEEPER = 15  # search results to choose the misleading passages from
settings = get_settings()
search = create_retriever(settings)
chunks = [json.loads(line) for line in (settings.rag_index_dir / "chunks.jsonl").open(encoding="utf-8")]
rng = random.Random(42)
stats: Counter[str] = Counter()
rows = []


def rendered(passages: list[Passage]) -> tuple[str, dict[int, Passage]]:
    return format_context(passages, settings.rag_max_context_chars)


def with_source(source: Passage, others: list[Passage], place: int) -> str:
    """The context with ``source`` whole at ``place``, after search results that leave room."""
    size = len(f"[{place + 1}] {source.heading}\n{source.text}") + 2
    before: list[Passage] = []
    for passage in others:
        if len(before) == place:
            break
        text, included = rendered([*before, passage])
        if len(included) == len(before) + 1 and passage.text in text:
            if len(text) + size <= settings.rag_max_context_chars:
                before.append(passage)
    after = [p for p in others if p not in before][: settings.rag_top_k - 1 - len(before)]
    return rendered([*before, source, *after])[0]


for row in read_rows(Path(sys.argv[1])):
    chunk = chunks[row["passage"]]
    if (chunk["url"], chunk["heading"]) != (row["url"], row["heading"]):
        sys.exit(f"passage {row['passage']} is another one in this index")
    source = Passage(chunk["url"], chunk["heading"], chunk["text"], score=1.0)
    text, _ = rendered(search.retrieve(row["instruction"], settings.rag_top_k))
    if source.text in text:
        stats["new: the search result has the passage"] += 1
    else:
        found = search.retrieve(row["instruction"], DEEPER)
        others = [p for p in found if p.text != source.text]
        # As often at each place as the search puts a passage there, when it finds it.
        text = with_source(source, others, rng.choices((0, 1, 2), (5, 4, 1))[0])
        stats["new: put into the search result"] += 1
    if source.text not in text:
        sys.exit(f"passage {row['passage']} is not in its context")
    place = len(re.findall(r"^\[\d\] ", text[: text.index(source.text)], re.MULTILINE))
    stats[f"new: at place {place}"] += 1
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
