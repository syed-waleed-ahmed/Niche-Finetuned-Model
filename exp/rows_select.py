"""Choose the training rows from what was written: python exp/rows_select.py OUT IN...

A row is taken when nothing is wrong with its answer, its code runs, the model that wrote it
finds it right, and neither the question nor the answer is close to one that judges the model.
"""

import json
import sys
from collections import Counter
from pathlib import Path

from fastapi_assistant.datasets_tools import content_words, jaccard, question, read_rows, shingles

MAX_PER_PAGE = 14  # so that a long page does not decide what the model learns
SAME_ANSWER = 0.6
SAME_QUESTION = 0.6

held_out = {
    name: read_rows(Path(f"data/fastapi_qa_{name}.jsonl")) for name in ("eval", "dev", "behavior")
}
asked = [content_words(question(row)) for rows in held_out.values() for row in rows]
answered = [shingles(row["output"]) for rows in held_out.values() for row in rows if row.get("output")]


def close(features: frozenset[str], others: list[frozenset[str]], limit: float) -> bool:
    return any(jaccard(features, other) >= limit for other in others)


def why_not(row: dict) -> str | None:
    if row["wrong"]:
        return "wrong: " + row["wrong"][0].split(":")[0][:60]
    if row["style"]:
        return "style: " + row["style"][0].split(":")[0][:60]
    if not row.get("verdict"):
        return "no verdict"
    if not row["verdict"]["correct"]:
        return "the model finds it wrong"
    ran = row.get("ran")  # an answer without code has none
    if ran and ran["status"] != "ok":
        return "the code does not run" if ran["status"] == "error" else "the code was not tried"
    if close(content_words(f"{row['question']} {row['code']}"), asked, SAME_QUESTION):
        return "the question is close to one that judges the model"
    if close(shingles(row["answer"]), answered, SAME_ANSWER):
        return "the answer is close to one that judges the model"
    return None


rows = [json.loads(line) for path in sys.argv[2:] for line in open(path, encoding="utf-8")]
reasons: Counter[str] = Counter()
pages: Counter[str] = Counter()
taken: list[dict] = []
answers: list[frozenset[str]] = []
for row in rows:
    page = row["url"] or "topic"
    reason = why_not(row)
    if reason is None and close(shingles(row["answer"]), answers, SAME_ANSWER):
        reason = "the answer is close to that of another row"
    if reason is None and row["url"] and pages[page] >= MAX_PER_PAGE:
        reason = "the page has enough rows"
    if reason:
        reasons[reason] += 1
        continue
    pages[page] += 1
    answers.append(shingles(row["answer"]))
    taken.append(row)
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as fh:
    fh.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in taken)
print(f"{len(rows)} answers, {len(taken)} taken")
for reason, n in reasons.most_common():
    print(f"{n:4} {reason}")
sizes = sorted(len(row["answer"]) for row in taken)
print("from a topic:", pages["topic"], "- with code in the question:", sum(bool(r["code"].strip()) for r in taken))
if taken:
    print("pages:", len(pages), "- characters: median", sizes[len(sizes) // 2], "most", sizes[-1])
