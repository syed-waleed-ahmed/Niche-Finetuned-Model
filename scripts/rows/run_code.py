"""Run the code of written answers in closed containers: python scripts/rows/run_code.py IN OUT PART/PARTS

All of them, also those in which a rule finds something: scripts/rows/choose.py applies the rules.
OUT has the rows of this part, with the outcome.
"""

import json
import sys
from collections import Counter

from fastapi_assistant.evaluation import EvalItem
from fastapi_assistant.sandbox import run_answers, run_in_container

source, target, share = sys.argv[1:]
part, parts = map(int, share.split("/"))
rows = [json.loads(line) for line in open(source, encoding="utf-8")][part::parts]
answers = {str(i): row["answer"] for i, row in enumerate(rows)}
outcomes = run_answers(answers.items(), list[EvalItem](), run_in_container)
for i, outcome in outcomes.items():
    rows[int(i)]["ran"] = {"status": outcome.status, "reason": outcome.reason}
with open(target, "w", encoding="utf-8", newline="\n") as fh:
    fh.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
print(
    len(rows), "answers,", len(outcomes), "with code,", Counter(o.status for o in outcomes.values())
)
for reason, n in Counter(o.reason for o in outcomes.values() if o.status != "ok").most_common(25):
    print(f"{n:4} {reason[:200]}")
