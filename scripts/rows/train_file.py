"""Make the training file from the chosen rows:

    python scripts/rows/train_file.py ROWS OUT [FILE]

Every row is one question with its answer. A part of the rows gets the documentation that the
service would show for the question:

* some are there only with it. If the search does not find the passage that the answer was
  written from, the passage is put into the result, not always first: the model must not learn
  that the first passage is the right one;
* some are there a second time with their plain search result, whether it helps or not.

A question that came with code keeps the code in ``input`` and gets no documentation.

The rows of each pass are made by themselves and follow those of the pass before. With FILE,
the training file that there is, its rows are kept as they are and only the questions that it
does not have get rows: the search does not give the same passages on every machine, so a file
that is made again differs in a row or two. That is how a later pass adds rows and changes none.
"""

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from rules import flat, support
from taken import new

from fastapi_assistant.config import get_settings
from fastapi_assistant.datasets_tools import read_rows
from fastapi_assistant.retrieval import Passage, create_retriever, format_context

# Shares of the questions, as in data/fastapi_qa_train.jsonl: 163 and 150 of its 665.
ONLY_WITH_SOURCE = 0.245
ALSO_WITH_SEARCH = 0.226
DEEPER = 15  # search results to choose the misleading passages from
settings = get_settings()
search = create_retriever(settings)
chunks = [
    json.loads(line) for line in (settings.rag_index_dir / "chunks.jsonl").open(encoding="utf-8")
]
stats: Counter[str] = Counter()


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


def source_of(row: dict) -> Passage | None:
    """The passage that has the sentence the answer rests on, if exactly one has it."""
    for number in row["passages"]:
        if chunks[number]["url"] != row["url"] or chunks[number]["text"] not in row["text"]:
            sys.exit(f"passage {number} is another one in this index")
    quote = flat(support(row)).strip(".:,;")
    having = [n for n in row["passages"] if quote and quote in flat(chunks[n]["text"])]
    if len(having) != 1:
        return None
    chunk = chunks[having[0]]
    return Passage(chunk["url"], chunk["heading"], chunk["text"], score=1.0)


def with_documentation(row: dict, rng: random.Random) -> str:
    source = source_of(row)
    text, _ = rendered(search.retrieve(row["question"], settings.rag_top_k))
    if source.text in text:
        stats["with its passage: the search finds it"] += 1
    else:
        found = search.retrieve(row["question"], DEEPER)
        others = [p for p in found if p.text != source.text]
        # As often at each place as the search puts a passage there, when it finds it.
        text = with_source(source, others, rng.choices((0, 1, 2), (5, 4, 1))[0])
        stats["with its passage: put into the search result"] += 1
    if source.text not in text:
        sys.exit(f"the passage of {row['question']!r} is not in its context")
    place = len(re.findall(r"^\[\d\] ", text[: text.index(source.text)], re.MULTILINE))
    stats[f"with its passage: at place {place}"] += 1
    return text


def plain(row: dict) -> dict:
    return {
        "instruction": row["question"],
        "input": row["code"].strip("\n"),
        "output": row["answer"],
    }


def of_pass(rows: list[dict], rng: random.Random) -> list[dict]:
    """The rows of the training file for what one pass gave."""
    free = [row for row in rows if not row["code"].strip()]
    rng.shuffle(free)
    known = [row for row in free if source_of(row)]
    stats["rows whose passage is known"] += len(known)
    only_with_source = known[: round(ONLY_WITH_SOURCE * len(rows))]
    taken = {id(row) for row in only_with_source}
    out = [plain(row) for row in rows if id(row) not in taken]
    stats["as written"] += len(out)
    stats["of these with code in the question"] += sum(bool(row["input"]) for row in out)
    out += [{**plain(row), "input": with_documentation(row, rng)} for row in only_with_source]
    wanted = round(ALSO_WITH_SEARCH * len(rows))
    second = 0
    for row in (row for row in free if id(row) not in taken):
        if second == wanted:
            break
        text, included = rendered(search.retrieve(row["question"], settings.rag_top_k))
        if not included:
            stats["nothing found"] += 1
            continue
        second += 1
        out.append({**plain(row), "input": text})
    stats["a second time, with the search result"] += second
    rng.shuffle(out)
    return out


rows = read_rows(Path(sys.argv[1]))
out = []
if len(sys.argv) > 3:
    out = read_rows(Path(sys.argv[3]))
    rows = new(rows, out)
    print(f"{len(out)} rows are kept as they are, {len(rows)} questions are new")
for number in sorted({row.get("pass", 1) for row in rows}):
    of_this = [row for row in rows if row.get("pass", 1) == number]
    out += of_pass(of_this, random.Random(41 + number))
    print(f"pass {number}: {len(of_this)} questions, {len(out)} rows so far")
with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as fh:
    fh.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in out)
for name, count in stats.items():
    print(f"{count:4} {name}")
sizes = sorted(len(row["input"]) for row in out if row["input"].startswith("[1] "))
print(
    len(out),
    "rows;",
    len(sizes),
    "with documentation, characters: median",
    sizes[len(sizes) // 2],
    "most",
    sizes[-1],
)
