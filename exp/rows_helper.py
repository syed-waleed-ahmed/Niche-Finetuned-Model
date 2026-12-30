"""The side of the project for exp/rows_write.py, which runs in the environment of vLLM.

Reads one JSON object per line and answers with one: the parts of the documentation, which
questions are new, and what is wrong with an answer.
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from rows_rules import look_at

from fastapi_assistant.datasets_tools import content_words, jaccard, question, read_rows
from fastapi_assistant.docs_corpus import (
    chunk_pages,
    download_fastapi_repo,
    installed_fastapi_ref,
    load_doc_pages,
)

out, sys.stdout = sys.stdout, sys.stderr  # only answers go there
# About the project, not about using it.
SKIPPED = ("/alternatives/", "/benchmarks/", "/history-design-future/", "/learn/")
SECTION_CHARS = 2000
# A part needs this much that no earlier part of its page has: pages show an example many times.
NEW_CHARS = 400
# Above this share of words in common a question is not asked again.
SAME = 0.7
HELD_OUT = 0.6  # with the sets that judge the model: sooner
IMPORT = re.compile(
    r"^[ \t]*(?:from[ \t]+([A-Za-z_]\w*)[\w.]*[ \t]+import\b|import[ \t]+([A-Za-z_]\w*))",
    re.MULTILINE,
)

version = installed_fastapi_ref()
repo = download_fastapi_repo(version, Path("/kaggle/tmp/docs"))
# Cut as in the search index, so that a number means the same passage there.
chunks = chunk_pages(load_doc_pages(repo))
held_out = [
    content_words(question(row))
    for name in ("eval", "dev", "behavior")
    for row in read_rows(Path(f"data/fastapi_qa_{name}.jsonl"))
]
asked: list[frozenset[str]] = []


def show(numbers: list[int]) -> str:
    return "\n\n".join(f"# {chunks[i].heading}\n{chunks[i].text}" for i in numbers)


def sections() -> list[dict]:
    """Passages that follow each other on a page, together up to SECTION_CHARS."""
    groups: list[list[int]] = []
    imported: dict[str, set[str]] = defaultdict(set)  # by the examples of a page
    for i, chunk in enumerate(chunks):
        imported[chunk.url] |= {a or b for a, b in IMPORT.findall(chunk.text)}
        if any(part in chunk.url for part in SKIPPED):
            continue
        last = groups[-1] if groups else []
        if last and chunks[last[-1]].url == chunk.url:
            if sum(len(chunks[j].text) for j in last) + len(chunk.text) <= SECTION_CHARS:
                last.append(i)
                continue
        groups.append([i])
    seen: dict[str, set[str]] = defaultdict(set)
    parts = []
    for group in groups:
        url = chunks[group[0]].url
        lines = [line.strip() for i in group for line in chunks[i].text.splitlines()]
        fresh = sum(len(ln) for ln in lines if ln not in seen[url] and not ln.startswith("```"))
        seen[url].update(lines)
        if fresh >= NEW_CHARS:
            parts.append(
                {
                    "passages": group,
                    "url": url,
                    "text": show(group),
                    "packages": sorted(imported[url]),
                }
            )
    return parts


def new(questions: list[dict]) -> list[bool]:
    kept = []
    for item in questions:
        words = content_words(f"{item['question']} {item['code']}")
        only = content_words(item["question"])
        is_new = not any(
            jaccard(w, other) >= HELD_OUT for w in (words, only) for other in held_out
        ) and not any(jaccard(words, other) >= SAME for other in asked)
        if is_new:
            asked.append(words)
        kept.append(is_new)
    return kept


def check(answers: list[dict]) -> list[dict]:
    results = []
    for item in answers:
        try:
            wrong, style = look_at(item["code"], item["answer"], item["packages"])
        except Exception as exc:  # a run of hours must not end here
            print("check failed:", repr(exc), file=sys.stderr, flush=True)
            wrong, style = ["the code could not be checked: write it more simply"], []
        results.append({"wrong": wrong, "style": style})
    return results


DO = {"version": lambda _: version, "sections": lambda _: sections(), "new": new, "check": check}
for line in sys.stdin:
    task, data = json.loads(line)
    print(json.dumps(DO[task](data)), file=out, flush=True)
