"""Run the code of training rows in closed containers: python exp/run_rows.py ROWS [CHECKS]

A line of CHECKS is {"passage": number, "check": code}. The check runs right after the code of
its row, in the same program and container, and proves with ``assert`` what the answer says.
"""

import ast
import json
import re
import sys

from fastapi_assistant.code_blocks import extract_code_blocks
from fastapi_assistant.evaluation import EvalItem
from fastapi_assistant.sandbox import run_answers, run_in_container


def read(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def with_values(check: str) -> str:
    """The check, where every comparison that fails also says which value it found."""
    lines = check.splitlines()
    for node in ast.walk(ast.parse(check)):
        if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare) and not node.msg:
            contains = isinstance(node.test.ops[0], ast.In | ast.NotIn)
            found = node.test.comparators[0] if contains else node.test.left
            lines[node.end_lineno - 1] += f", {ast.unparse(found)}"
    return "\n".join(lines)


rows = read(sys.argv[1])
checks = {c["passage"]: c["check"] for c in read(sys.argv[2])} if len(sys.argv) > 2 else {}
answers = {
    str(r["passage"]): r["output"]
    + (f"\n\n```python\n{with_values(checks[r['passage']])}\n```" if r["passage"] in checks else "")
    for r in rows
}
outcomes = run_answers(answers.items(), list[EvalItem](), run_in_container)
bad = {i: o for i, o in outcomes.items() if o.status != "ok"}
unchecked = [r["passage"] for r in rows if checks and r["passage"] not in checks]
print(len(rows), "rows,", len(outcomes), "with code,", len(checks), "checks,", len(bad), "fail")
for i, outcome in bad.items():
    print(f"  {i}: {outcome.status}: {outcome.reason}")
    if line := re.search(r"\(line (\d+)\)$", outcome.reason):
        code = "\n\n".join(extract_code_blocks(answers[i])).splitlines()
        print(f"      {code[int(line[1]) - 1].strip()}")
if unchecked:
    print("  no check for", unchecked)
sys.exit(bool(bad or unchecked))
