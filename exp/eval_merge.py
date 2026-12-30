"""Parts of an evaluation as one report: python exp/eval_merge.py PARTS_DIR OUT_DIR"""

import json
import sys
from pathlib import Path

from fastapi_assistant.config import get_settings
from fastapi_assistant.evaluation import ItemResult, load_eval_items, summarize

parts, out = map(Path, sys.argv[1:])
out.mkdir(exist_ok=True)
order = [item.id for item in load_eval_items(get_settings().eval_path)]
for name in sorted({".".join(path.name.split(".")[:2]) for path in parts.glob("*.json")}):
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(parts.glob(f"{name}.*.json"))]
    items = {item["id"]: ItemResult(**item) for report in reports for item in report["items"]}
    assert sorted(items) == sorted(order), f"{name}: {len(items)} of {len(order)} answers"
    whole = summarize([items[key] for key in order], reports[0]["meta"])
    for key, value in reports[0].items():  # the questions about the behaviour
        whole.setdefault(key, value)
    whole["summary"] = {**reports[0]["summary"], **whole["summary"]}
    (out / f"{name}.json").write_text(json.dumps(whole, indent=2), encoding="utf-8")
