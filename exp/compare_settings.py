"""Prompts against the present one, question by question.

    python exp/compare_settings.py BEFORE_DIR AFTER_DIR

BEFORE_DIR has the reports MODEL.none.json and MODEL.docs.json, AFTER_DIR the parts
MODEL.SETTING.PART.json.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from fastapi_assistant.evaluation import paired_interval

before, after = map(Path, sys.argv[1:])
got = defaultdict(dict)
for path in [*before.glob("*.json"), *after.glob("*.json")]:
    model, setting = path.name.split(".")[:2]
    for item in json.loads(path.read_text(encoding="utf-8"))["items"]:
        assert item["id"] not in got[model, setting]
        got[model, setting][item["id"]] = item


def works(i):
    return float(i["code_valid"] in (None, 1) and i["api_valid"] in (None, 1) and i["code_runs"] != 0)


def full(i):
    return works(i) * (i["keyword_recall"] == 1)


def against(name, other, models, label):
    ids = sorted(got[models[0], name])
    parts = [f"RESULT   {name} against {other}, {label}:"]
    for what, score in (("full", full), ("works", works), ("names", lambda i: i["keyword_recall"])):
        d = [np.mean([score(got[m, name][k]) - score(got[m, other][k]) for m in models]) for k in ids]
        low, high = paired_interval(d) if any(d) else (0, 0)
        parts.append(f"{what} {np.mean(d):+.3f} ({low:+.3f} {high:+.3f})")
    print(*parts)


SETTINGS = ("none", "docs", "near", "wide", "both")
for (model, setting), rows in sorted(got.items(), key=lambda x: (x[0][0], SETTINGS.index(x[0][1]))):
    items = list(rows.values())
    print(
        f"RESULT {model:9}{setting:5} {len(items)} questions, fully right {sum(map(full, items)):.0f}, works {sum(map(works, items)):.0f},"
        f" names {np.mean([i['keyword_recall'] for i in items]):.3f}, cut off {np.mean([i['cut_off'] for i in items]):.3f},"
        f" median {np.median([i['latency_s'] for i in items]):.1f} s"
    )
seeds = sorted({m for m, _ in got if m.startswith("seed-")})
for models, label in ((seeds, "mean of the seeds"), (["released"], "released model")):
    for name, other in (("near", "docs"), ("wide", "docs"), ("both", "docs"), ("both", "wide")):
        if all((m, s) in got and got[m, s].keys() == got[models[0], "docs"].keys() for m in models for s in (name, other)):
            against(name, other, models, label)
