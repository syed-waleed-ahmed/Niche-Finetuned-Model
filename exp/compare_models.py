"""Models against the released one, question by question: python exp/compare_models.py out/*.json"""

import json
import sys
from pathlib import Path

import numpy as np

from fastapi_assistant.evaluation import paired_interval

got = {Path(p).stem: {i["id"]: i for i in json.load(open(p, encoding="utf-8"))["items"]} for p in sys.argv[1:]}
passes = lambda i: i["code_valid"] in (None, 1) and i["api_valid"] in (None, 1)
works = lambda i: float(passes(i) and i["code_runs"] != 0)
full = lambda i: works(i) * (i["keyword_recall"] == 1)
mean = lambda rows, key: np.mean([i[key] for i in rows.values() if i[key] is not None])
for context in [c for c in ("none", "docs", "names") if f"released.{c}" in got]:
    base = got[f"released.{context}"]
    old = Path(f"eval/reference/dev-{ {'none': 'no-docs', 'docs': 'docs', 'names': 'right-names'}[context] }.json")
    before = {i["id"]: i for i in json.load(open(old, encoding="utf-8"))["items"]}
    same = sum(before[k]["answer"] == base[k]["answer"] for k in base)
    print(f"RESULT == {context} (released model: {same} of {len(base)} answers as in {old.name})")
    for name in sorted((n for n in got if n.endswith("." + context)), key=lambda n: not n.startswith("released")):
        rows = got[name]
        text = f"RESULT {name:18} fully right {int(sum(map(full, rows.values()))):2} works {int(sum(map(works, rows.values()))):2}"
        text += "".join(f" {k} {mean(rows, k):.3f}" for k in ("keyword_recall", "code_valid", "api_valid", "code_runs", "cut_off"))
        text += f" chars {np.mean([len(i['answer']) for i in rows.values()]):.0f} s {np.median([i['latency_s'] for i in rows.values()]):.1f}"
        for label, f in (("full", full), ("works", works), ("names", lambda i: i["keyword_recall"])):
            d = [f(rows[k]) - f(base[k]) for k in base]
            low, high = paired_interval(d) if any(d) else (0, 0)
            text += f" | {label} {np.mean(d):+.3f} ({low:+.3f} {high:+.3f})"
        print(text)
    seeds = [got[n] for n in got if n.startswith("seed-") and n.endswith("." + context)]
    if seeds:  # what the training data does, without the luck of one seed
        d = [np.mean([full(rows[k]) for rows in seeds]) - full(base[k]) for k in base]
        low, high = paired_interval(d) if any(d) else (0, 0)
        print(f"RESULT mean of {len(seeds)} seeds: fully right {np.mean([sum(map(full, r.values())) for r in seeds]):.1f} | full {np.mean(d):+.3f} ({low:+.3f} {high:+.3f})")
