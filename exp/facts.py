"""What the installed libraries have instead of something an answer invented."""
import ast, difflib, functools, importlib, inspect, pkgutil, re, warnings
from fastapi_assistant import apicheck as A
from fastapi_assistant.evaluation import extract_code_blocks

VERSION = A.library_versions()["fastapi"]
PUBLIC = re.compile(r"(fastapi(\.(responses|security|testclient|staticfiles|templating|encoders|exceptions|concurrency|middleware|middleware\.\w+|exception_handlers|websockets|requests))?|pydantic|pydantic_settings|httpx|starlette\.middleware(\.\w+)?)$")
SKIP = re.compile(r"(^|\.)(_|__main__|cli|testclient_|v1|deprecated|mypy|experimental)")


@functools.lru_cache(None)
def places():
    """name -> [(module, object)], the module to import it from first."""
    found = {}
    for root in ("fastapi", "starlette", "pydantic", "pydantic_settings", "httpx"):
        top = importlib.import_module(root)
        names = [root] + [m.name for m in pkgutil.walk_packages(top.__path__, root + ".") if not SKIP.search(m.name)]
        for name in names:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try: module = importlib.import_module(name)
                except Exception: continue
                for n in getattr(module, "__all__", None) or [n for n in vars(module) if not n.startswith("_")]:
                    try: value = getattr(module, n)
                    except Exception: continue
                    if not isinstance(value, type) and not inspect.isfunction(value): continue
                    if (getattr(value, "__module__", "") or "").split(".")[0] in A.CHECKED: found.setdefault(n, []).append((name, value))
    own = ("pydantic", "pydantic_settings", "httpx")  # FastAPI does not offer these for import
    home = lambda v: (getattr(v, "__module__", "") or "").split(".")[0]
    rank = lambda p: (home(p[1]) in own and p[0].split(".")[0] != home(p[1]), not PUBLIC.match(p[0]), p[0].split(".")[0] != "fastapi", p[0].count("."), p[0] in ("fastapi.applications", "fastapi.routing", "fastapi.params"), len(p[0]))
    return {n: sorted(v, key=rank) for n, v in found.items()}


def parts(name): return {p.lower().rstrip("s") for p in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", name)} - {"", "is", "of", "to", "the", "response"}
def near(name, among):
    """``among``, the names most like ``name`` first."""
    score = lambda n: 2 * len(parts(n) & parts(name)) + difflib.SequenceMatcher(None, n.lower(), name.lower()).ratio()
    return sorted(among, key=lambda n: -score(n))


def callee(label):
    head, _, method = label.partition(".")
    for _, value in places().get(head, []):
        if not method: return A._Known(value)
        if isinstance(value, type) and hasattr(value, method): return A._Method(value, method)
    return None


def arguments(label):
    c = callee(label); s = A._signature(c) if c else None
    if s is None: return None
    return [p.name for p in s.parameters.values() if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL) and "deprecated" not in str(p.annotation).lower()[:4000]]


def fact(problem, limit=22):
    if m := re.fullmatch(r"([\w.]+) does not exist", problem):
        module, _, name = m[1].rpartition(".")
        if name in places():
            return f"`{name}` is not in `{module}`. Import it with `from {places()[name][0][0]} import {name}`."
        same = [n for n in places() if places()[n][0][0].split(".")[0] == module.split(".")[0]]
        like = [n for n in near(name, [n for n in same if places()[n][0][0].count(".") < 2 and not n.endswith(("Warning", "Error"))])[:3] if parts(n) & parts(name)]
        return f"There is no `{m[1]}`." + (" There is " + ", ".join(f"`{places()[n][0][0]}.{n}`" for n in like) + "." if like else "")
    if m := re.fullmatch(r"([\w.]+)\(\) has no argument '(\w+)'", problem):
        names = arguments(m[1])
        if not names: return problem + "."
        shown = near(m[2], names)[:limit]
        return f"`{m[1]}()` has no argument `{m[2]}`. Its arguments: " + ", ".join(f"`{n}`" for n in shown) + "."
    if m := re.fullmatch(r"(\w+) has no attribute '(\w+)'", problem):
        c = callee(m[1])
        if c is None: return problem + "."
        names = [n for n in (A._instance_attributes(c.value) or []) if not n.startswith("_")]
        return f"`{m[1]}` has no attribute `{m[2]}`. It has " + ", ".join(f"`{n}`" for n in near(m[2], names)[:limit]) + "."
    if m := re.match(r"([\w.]+)\(\): (.*)", problem):
        names = arguments(m[1])
        return f"`{m[1]}()`: {m[2]}." + (" Its arguments: " + ", ".join(f"`{n}`" for n in names[:limit]) + "." if names else "")
    return problem + "."


def problems(answer):
    """(what is wrong, what is true instead) for one answer; empty when nothing was found."""
    blocks = extract_code_blocks(answer); out = []
    for b in blocks:
        try: ast.parse(b)
        except SyntaxError as e:
            line = (b.splitlines() or [""])[min(len(b.splitlines()), e.lineno or 1) - 1].strip()
            out.append((f"The code is not valid Python: {e.msg}, at `{line[:80]}`.",) * 2)
        except ValueError: pass
    for p in A.check_code(blocks).problems: out.append((p + ".", fact(p)))
    return out


if __name__ == "__main__":
    import json, sys
    for i in json.load(open(sys.argv[1], encoding="utf-8"))["items"]:
        for wrong, true in problems(i["answer"]): print(i["id"], "|", true)
