"""Choose the training rows from what was written: python exp/rows_select.py OUT IN...

A row is taken when exp/rows_rules.py finds nothing in its answer, its code runs, the model that
wrote it finds it right and names a sentence of the documentation that it rests on, and neither
the question nor the answer is close to one that judges the model or to a row taken before it.
The rules are applied again here, so that a rule that was written after the rows counts too.
"""

import json
import sys
from collections import Counter
from pathlib import Path

from rows_rules import UNPRINTABLE, flat, look_at, support, supported

from fastapi_assistant.code_blocks import extract_code_blocks
from fastapi_assistant.datasets_tools import content_words, jaccard, question, read_rows, shingles

MAX_PER_PAGE = 24  # so that a long page does not decide what the model learns
HELD_OUT = 0.6
SAME_QUESTION = 0.7  # as while writing; runs at the same time do not see each other's questions
SAME_ANSWER = 0.6
SAME_CODE = 0.8  # several questions about one part of the documentation get its example
# The ways of asking the model for its judgement that all have to find the answer right, each
# with the fields of its verdict and what they say when nothing speaks against the answer.
TRUSTED = {
    "support": {},
    "steps": {"shows": ("yes", "no code"), "differs": ("nothing",), "untrue": ("none",)},
}

held_out = {
    name: read_rows(Path(f"data/fastapi_qa_{name}.jsonl")) for name in ("eval", "dev", "behavior")
}
asked = [content_words(question(row)) for rows in held_out.values() for row in rows]
answered = [
    shingles(row["output"]) for rows in held_out.values() for row in rows if row.get("output")
]
shown = [
    features
    for rows in held_out.values()
    for row in rows
    if (features := shingles("\n".join(extract_code_blocks(row.get("output", ""))), 3))
]


def close(features: frozenset[str], others: list[frozenset[str]], limit: float) -> bool:
    return any(jaccard(features, other) >= limit for other in others)


def judged(row: dict) -> str | None:
    """What the model's judgement has against the row."""
    verdicts = row.get("verdicts") or {"support": row.get("verdict")}
    for name, fields in TRUSTED.items():
        if name not in verdicts:
            continue  # rows of a run that did not ask in this way
        verdict = verdicts[name]
        if not verdict:
            return "no verdict"
        said = {field: verdict[field].strip().casefold() for field in fields}
        if not verdict["correct"] or not all(
            said[f].startswith(fine) for f, fine in fields.items()
        ):
            return f"the model finds it wrong ({name})"
    return None


def why_not(row: dict) -> str | None:
    """What keeps the row out, as far as the row alone says it."""
    if not row.get("url"):
        return "it was not written from the documentation"
    if not row["complete"]:
        return "wrong: it was cut off"
    if UNPRINTABLE.search(row["question"] + row["code"]):
        return "wrong: the question has characters that cannot be shown"
    try:
        wrong, style = look_at(row["code"], row["answer"], row.get("packages"), row.get("text"))
    except Exception as exc:  # as while writing
        wrong, style = [f"the code could not be checked: {exc!r}"], []
    if wrong:
        return "wrong: " + wrong[0].split(":")[0][:70]
    if style:
        return "style: " + style[0].split(":")[0][:70]
    if reason := judged(row):
        return reason
    if not supported(row):
        return "the documentation does not have what the model names as its support"
    ran = row.get("ran")  # an answer without code has none
    if extract_code_blocks(row["answer"]) and not ran:
        return "the code was not tried"
    if ran and ran["status"] != "ok":
        return "the code does not run" if ran["status"] == "error" else "the code was not tried"
    if any(close(content_words(text), asked, HELD_OUT) for text in asks(row)):
        return "the question is close to one that judges the model"
    if close(shingles(row["answer"]), answered, HELD_OUT):
        return "the answer is close to one that judges the model"
    return None


def asks(row: dict) -> tuple[str, str]:
    """The question with its code and alone: a row can be in the training file in both ways."""
    return f"{row['question']} {row['code']}", row["question"]


rows = [json.loads(line) for path in sys.argv[2:] for line in open(path, encoding="utf-8")]
reasons: Counter[str] = Counter()
pages: Counter[str] = Counter()
taken: list[dict] = []
questions: list[frozenset[str]] = []
answers: list[frozenset[str]] = []
codes: list[frozenset[str]] = []
rests_on: set[tuple[str, bool]] = set()
for row in rows:
    words = content_words(asks(row)[0])
    code = shingles("\n".join(extract_code_blocks(row["answer"])), 3)
    reason = why_not(row)
    # One question about a sentence of the documentation, and one that comes with code.
    sentence = (flat(support(row)), bool(row["code"].strip()))
    if reason is None and sentence in rests_on:
        reason = "another row rests on the same sentence of the documentation"
    if reason is None and close(words, questions, SAME_QUESTION):
        reason = "the question is close to that of another row"
    if reason is None and close(shingles(row["answer"]), answers, SAME_ANSWER):
        reason = "the answer is close to that of another row"
    if reason is None and code and close(code, codes, SAME_CODE):
        reason = "the code is that of another row"
    if reason is None and pages[row["url"]] >= MAX_PER_PAGE:
        reason = "the page has enough rows"
    if reason:
        reasons[reason] += 1
        continue
    pages[row["url"]] += 1
    questions.append(words)
    answers.append(shingles(row["answer"]))
    codes.append(code)
    rests_on.add(sentence)
    taken.append(row)
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as fh:
    fh.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in taken)
print(f"{len(rows)} answers, {len(taken)} taken")
for reason, n in reasons.most_common():
    print(f"{n:4} {reason}")
sizes = sorted(len(row["answer"]) for row in taken)
if taken:
    print(
        f"with code in the question: {sum(bool(r['code'].strip()) for r in taken)} - "
        f"without Python in the answer: {sum(not extract_code_blocks(r['answer']) for r in taken)}"
        f" - repaired: {sum(r['repaired'] for r in taken)}"
    )
    print(
        f"pages: {len(pages)}, the most rows of one: {max(pages.values())} - characters of an "
        f"answer: median {sizes[len(sizes) // 2]}, most {sizes[-1]}"
    )
    # The documentation's examples are in answers that judge the model too. Such a row stays:
    # its question and its answer as a whole are far from them, as checked above.
    same = sum(bool(code) and close(code, shown, SAME_CODE) for code in codes)
    print(f"with the code of an answer that judges the model: {same}")
