"""Run the code of training rows in closed containers: python exp/run_rows.py ROWS"""

import json
import sys

from fastapi_assistant.evaluation import EvalItem
from fastapi_assistant.sandbox import run_answers, run_in_container

rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
outcomes = run_answers(((str(r["passage"]), r["output"]) for r in rows), list[EvalItem](), run_in_container)
bad = {i: o for i, o in outcomes.items() if o.status != "ok"}
print(len(rows), "rows,", len(outcomes), "with code,", len(bad), "do not run")
for i, outcome in bad.items():
    print(f"  {i}: {outcome.status}: {outcome.reason}")
