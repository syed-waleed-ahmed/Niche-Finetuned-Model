"""Paired bootstrap of two evaluation reports over the same items.

    python scripts/paired_bootstrap.py eval/reference/gate1-finetune-qwen.json \
        eval/reference/gate1-base-qwen.json [--rescore]

The first report minus the second, per item: the mean difference and a 95%
interval from 10,000 resamples of the items. The interval covers which items
were sampled, not training variance: every report here comes from one
training run with one seed.

The scores are those stored in the reports, from the scorer of the run that wrote
them. ``--rescore`` scores the stored answers again with the current scorer. The release
gate makes the same comparison (``fastapi-assistant gate``).
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from fastapi_assistant.evaluation import (
    COMPARED,
    load_eval_items,
    paired_interval,
    score_answer,
)

EVAL_SET = Path(__file__).resolve().parents[1] / "data" / "fastapi_qa_eval.jsonl"


def load(path: str, rescore: bool = False) -> dict[str, dict]:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = {item["id"]: item for item in report["items"]}
    if rescore:
        questions = {item.id: item for item in load_eval_items(EVAL_SET)}
        rows = {i: asdict(score_answer(questions[i], r["answer"])) for i, r in rows.items()}
    return rows


def main(first_path: str, second_path: str, rescore: bool = False) -> None:
    first, second = load(first_path, rescore), load(second_path, rescore)
    ids = sorted(set(first) & set(second))
    print(f"{Path(first_path).name} minus {Path(second_path).name}, {len(ids)} shared items")
    for metric in COMPARED:
        pairs = [(first[i].get(metric), second[i].get(metric)) for i in ids]
        deltas = [a - b for a, b in pairs if a is not None and b is not None]
        if not deltas:
            continue
        low, high = paired_interval(deltas)
        better = sum(d > 1e-9 for d in deltas)
        worse = sum(d < -1e-9 for d in deltas)
        means = f"{fmean(a for a, b in pairs if a is not None and b is not None):.4f}"
        means += f" against {fmean(b for a, b in pairs if a is not None and b is not None):.4f}"
        print(
            f"  {metric:<15} n={len(deltas):<4} difference {fmean(deltas):+.4f}  ({means})"
            f"  95% CI [{low:+.4f}, {high:+.4f}]  better {better}, worse {worse}"
        )
    without = [[rows[i].get("no_code") for i in ids] for rows in (first, second)]
    if any(value is not None for values in without for value in values):
        counts = [int(sum(value or 0 for value in values)) for values in without]
        print(f"  answers without Python code: {counts[0]} against {counts[1]}")


if __name__ == "__main__":
    paths = [arg for arg in sys.argv[1:] if arg != "--rescore"]
    if len(paths) != 2:
        sys.exit("usage: python scripts/paired_bootstrap.py FIRST.json SECOND.json [--rescore]")
    main(paths[0], paths[1], rescore="--rescore" in sys.argv[1:])
