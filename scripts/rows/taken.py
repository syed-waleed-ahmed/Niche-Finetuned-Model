"""The written rows that are in the training file: python scripts/rows/taken.py OUT WRITTEN...

OUT is for scripts/rows/write.py in a later pass: for each such row the passages of the
documentation that it was written from, its question and the code that came with the question.
With --all it is an error if a question of the training file is not among the written rows:
that is how a later pass shows that it took no row away.
"""

import argparse
import json
import sys
from pathlib import Path


def read(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def in_file(train: list[dict]) -> set[tuple[str, str]]:
    """Each question of the training file with the code that came with it.

    A row that has documentation in ``input`` is a question without code.
    """
    return {
        (row["instruction"], "" if row["input"].startswith("[1] ") else row["input"])
        for row in train
    }


def asks(row: dict) -> tuple[str, str]:
    """The question of a written row with its code, as in_file has those of the file."""
    return row["question"], row["code"].strip("\n")


def new(written: list[dict], train: list[dict]) -> list[dict]:
    """The written rows whose question the training file does not have."""
    have = in_file(train)
    return [row for row in written if asks(row) not in have]


def taken(written: list[dict], train: list[dict]) -> list[dict]:
    wanted = in_file(train)
    found: dict[tuple[str, str], dict] = {}
    for row in written:
        key = asks(row)
        if key in wanted and key not in found:
            found[key] = {k: row[k] for k in ("passages", "question", "code")}
    return list(found.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("written", nargs="+")
    parser.add_argument("--train", default="data/fastapi_qa_train.jsonl")
    parser.add_argument("--all", action="store_true", help="every question has to be there")
    args = parser.parse_args()
    rows = [row for path in args.written for row in read(path)]
    train = read(args.train)
    result = taken(rows, train)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    parts = {tuple(row["passages"]) for row in result}
    print(
        f"{len(result)} of the {len(in_file(train))} questions of the training file are among "
        f"{len(rows)} written rows, about {len(parts)} parts of the documentation"
    )
    if args.all and len(result) < len(in_file(train)):
        sys.exit("questions of the training file are missing")
