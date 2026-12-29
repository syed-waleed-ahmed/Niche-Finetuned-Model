"""The context a perfect search would give: imports and calls of the reference answer, per question.

Run with the sources of commit ac2aa0e, which made ``eval/reference/dev-right-names.json``.
"""

import ast
import json
import sys

from fastapi_assistant.api_entries import _imports
from fastapi_assistant.api_reference import read_reference
from fastapi_assistant.apicheck import api_uses
from fastapi_assistant.code_blocks import extract_code_blocks

data, target = sys.argv[1:]
refs = {}
for r in read_reference():
    refs.setdefault((r.name, r.argument), r)
    refs.setdefault(("", r.argument), r)
    refs.setdefault((r.name.rpartition(".")[2], ""), r)
common = {("fastapi.FastAPI", ""), ("fastapi.FastAPI", "get"), ("fastapi.FastAPI", "post"), ("pydantic.BaseModel", "")}
known = {}
for row in open(data, encoding="utf-8"):
    d = json.loads(row)
    uses = api_uses(extract_code_blocks(d["output"]))
    lines = list(_imports(dict.fromkeys((u.name, u.method) for u in uses)))
    for u in uses:
        if not u.code:
            continue
        node = ast.parse(u.code.lstrip("@"), mode="eval").body
        args = [k.arg for k in node.keywords if k.arg]
        if (u.name, u.method) in common and not args:
            continue
        name = u.name.rpartition(".")[2] + (f".{u.method}" if u.method else "")
        notes, shown = [], []
        for a in args:
            r = refs.get((name, a)) or refs.get(("", a))
            shown.append(f"{a}={r.default}" if r and r.default else f"{a}=...")
            if r and r.description and a in " ".join(d["must_include"]):
                notes.append(r.description[:120])
        line = f"{name}({', '.join(shown)})" + (f"  # {notes[0]}" if notes else "")
        if line not in lines:
            lines.append(line)
    known[d["instruction"]] = "```python\n" + "\n".join(lines) + "\n```"
json.dump(known, open(target, "w", encoding="utf-8"))
print(len(known), "questions;", known[[*known][6]])
