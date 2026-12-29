"""Add the imports that an answer forgot, where it is certain which one is meant."""
import ast, builtins, re, sys
from facts import PUBLIC, places
from fastapi_assistant.evaluation import extract_code_blocks

OWN = {**{n: f"from typing import {n}" for n in ("Annotated", "Any", "Optional", "Union", "Literal")},
       **{n: f"from contextlib import {n}" for n in ("asynccontextmanager", "contextmanager")},
       **{n: f"from collections.abc import {n}" for n in ("AsyncIterator", "AsyncGenerator")},
       **{n: f"import {n}" for n in ("os", "asyncio", "json", "logging", "time", "uuid", "secrets", "io", "sys", "re", "httpx", "uvicorn")}}
UNSURE = {"request", "get", "post", "put", "delete", "stream", "options", "patch", "head", "Path", "File", "URL", "Headers", "State", "Client", "Route", "Router", "Json", "Color", "Scope", "Message", "Config", "Undefined"}


def undefined(blocks):
    """Names that no block binds."""
    trees = []
    for b in blocks:
        try: trees.append(ast.parse(b))
        except (SyntaxError, ValueError): return []
    bound = set(dir(builtins)) | {"__file__", "__name__"}; loaded = {}
    for n in (n for t in trees for n in ast.walk(t)):
        if isinstance(n, ast.Name): loaded.setdefault(n.id) if isinstance(n.ctx, ast.Load) else bound.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): bound.add(n.name)
        elif isinstance(n, ast.arg): bound.add(n.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            if any(a.name == "*" for a in n.names): return []
            bound |= {a.asname or a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ExceptHandler) and n.name: bound.add(n.name)
        elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name: bound.add(n.name)
    return [n for n in loaded if n not in bound]


def missing(blocks):
    """name -> import line"""
    out = {}
    for n in undefined(blocks):
        if n in OWN: out[n] = OWN[n]
        elif n not in UNSURE and n in places() and PUBLIC.match(places()[n][0][0]): out[n] = f"from {places()[n][0][0]} import {n}"
    return out


def add_imports(answer):
    blocks = extract_code_blocks(answer); need = missing(blocks)
    if not need: return answer
    for b in blocks:  # into the first block that uses the name
        names = {n.id for n in ast.walk(ast.parse(b)) if isinstance(n, ast.Name)}
        here = [n for n in need if n in names]
        if not here or b.strip() not in answer: continue
        by = {}
        for n in here:
            line = need.pop(n); mod, _, _ = line.partition(" import "); by.setdefault(mod, []).append(n) if " import " in line else by.setdefault(line, [])
        lines = [f"{m} import {', '.join(sorted(v))}" if v else m for m, v in by.items()]
        answer = answer.replace(b.strip(), "\n".join(lines) + "\n" + ("" if re.match(r"(from|import) ", b.strip()) else "\n\n") + b.strip(), 1)
    return answer


if __name__ == "__main__":
    import json
    for i in json.load(open(sys.argv[1], encoding="utf-8"))["items"]:
        m = missing(extract_code_blocks(i["answer"])); u = [n for n in undefined(extract_code_blocks(i["answer"])) if n not in m]
        if m or u: print(i["id"], "runs" if i["code_runs"] else "FAILS" if i["code_runs"] == 0 else "not tried", m, "| not known:", u)
