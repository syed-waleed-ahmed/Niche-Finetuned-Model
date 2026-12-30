"""Complete evaluations next to the baseline: python exp/eval_compare.py eval/baseline.json DIR"""

import json
import sys
from pathlib import Path

import numpy as np

from fastapi_assistant.evaluation import paired_interval

got = {"released.none": json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))}
got |= {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(Path(sys.argv[2]).glob("*.*.json"))}
rows = {name: {item["id"]: item for item in report["items"]} for name, report in got.items()}


def works(i):
    return float(i["code_valid"] in (None, 1) and i["api_valid"] in (None, 1) and i["code_runs"] != 0)


SCORES = {
    "score": lambda i: i["score"],
    "names": lambda i: i["keyword_recall"],
    "works": works,
    "fully right": lambda i: works(i) * (i["keyword_recall"] in (None, 1)),
}
for name, report in got.items():
    print(f"RESULT {name:14}", *(f"{k} {v}" for k, v in report["summary"].items() if v is not None), f"fully right {sum(map(SCORES['fully right'], rows[name].values())):.0f}")


def against(names, others, label):
    text = f"RESULT {label}:"
    for what, score in SCORES.items():
        keys = [k for k, i in rows["released.none"].items() if score(i) is not None]
        d = [np.mean([score(rows[n][k]) for n in names]) - np.mean([score(rows[o][k]) for o in others]) for k in keys]
        low, high = paired_interval(d) if any(d) else (0, 0)
        text += f" | {what} {np.mean(d):+.3f} ({low:+.3f} {high:+.3f})"
    print(text)


for seed in ("seed-42", "seed-44"):
    against([f"{seed}.none"], ["released.none"], f"{seed} against the live model, no documentation")
    against([f"{seed}.docs"], ["released.docs"], f"{seed} against the live model, both with documentation")
    against([f"{seed}.docs"], ["released.none"], f"{seed} with documentation against the live setup")
    against([f"{seed}.docs"], [f"{seed}.none"], f"{seed}: documentation against none")
against(["released.docs"], ["released.none"], "live model: documentation against none")
for context in ("none", "docs"):
    against([f"seed-42.{context}", f"seed-44.{context}"], [f"released.{context}"], f"mean of the seeds against the live model, {context}")
against(["seed-42.docs", "seed-44.docs"], ["released.none"], "mean of the seeds with documentation against the live setup")
