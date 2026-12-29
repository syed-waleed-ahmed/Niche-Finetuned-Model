"""The same answers with the forgotten imports added. Only the answers that change are kept."""
import json, sys
from pathlib import Path
sys.path.insert(0, "exp")
from imports import add_imports
from fastapi_assistant.evaluation import load_eval_items, score_answer
import dataclasses
items = {i.id: i for i in load_eval_items(Path("data/fastapi_qa_dev.jsonl"))}
Path("out").mkdir(exist_ok=True)
files = {p.stem: p for p in Path("out").glob("*.json")} | {n: Path(f"eval/reference/{n}.json") for n in ("dev-no-docs", "dev-docs")}
for name, p in files.items():
    rows = []
    for i in json.load(open(p, encoding="utf-8"))["items"]:
        a = add_imports(i["answer"])
        if a != i["answer"]: rows.append({**i, **dataclasses.asdict(score_answer(items[i["id"]], a)), "latency_s": i["latency_s"]})
    print(name, "imports added to", len(rows))
    if rows: json.dump({"summary": {}, "items": rows}, open(f"out/{name}+imports.json", "w", encoding="utf-8"))
