"""Answer the development questions with one form of context: python exp/answer.py NAME"""
import os, sys
NAME = sys.argv[1]
CONFIG = {  # entries, passages, characters
    "none": None, "old": (0, 3, 1500), "docs3": (0, 3, 1500), "calls8": (8, 0, 1500), "sig8": (8, 0, 1500),
    "calls8-docs1": (8, 1, 1500), "calls14": (14, 0, 1500), "oracle": (8, 0, 1500),
}
c = CONFIG[NAME]
if c:
    os.environ.update(RAG_API_ENTRIES=str(c[0]), RAG_TOP_K=str(c[1]), RAG_MAX_CONTEXT_CHARS=str(c[2]))
if NAME == "sig8":  # signatures instead of calls
    import ast, collections, functools, importlib
    from fastapi_assistant import api_entries as E, apicheck as A
    def kw(code): return [k.arg for k in ast.parse(code.lstrip("@"), mode="eval").body.keywords if k.arg]
    @functools.lru_cache(None)
    def sig(name, method):
        m, _, n = name.rpartition("."); o = getattr(importlib.import_module(m), n)
        s = A._signature(A._Method(o, method) if method else A._Known(o))
        if s is None: return None
        P = list(s.parameters.values())
        return [p.name for p in P if p.default is p.empty and p.kind in (0, 1, 3)], len([p for p in P if p.kind not in (2, 4)])
    def render(self, ranking, limit):
        sc = collections.Counter(); calls = collections.defaultdict(list)
        for r, key in enumerate(ranking[: self.DEPTH]):
            for name, code in self._calls.get(key, {}).items():
                if name in self._rarity: sc[name] += self._rarity[name] / (3 + r); calls[name] += code
        chosen = [n for n, _ in sc.most_common(limit)]; L = E._imports(chosen)
        for name, meth in chosen:
            a = collections.Counter(x for c in calls[name, meth] for x in kw(c)); s = sig(name, meth); cls = name.rpartition(".")[2]
            if s is None: args, more = [x + "=" for x, _ in a.most_common(6)], False
            else:
                args = s[0] + [x + "=" for x, _ in a.most_common(6) if x not in s[0]]; more = s[1] > len(args)
            if args: L.append((cls + "." if meth else "") + (meth or cls) + "(" + ", ".join(args + (["..."] if more else [])) + ")")
        return "\n".join(L)
    E.ApiEntries.render = render
if NAME == "oracle":  # what a perfect search would find: the names of the reference answer
    import ast, collections, json
    from fastapi_assistant import retrieval as R
    from fastapi_assistant.api_entries import _imports
    from fastapi_assistant.api_reference import read_reference
    from fastapi_assistant.apicheck import api_uses
    from fastapi_assistant.code_blocks import extract_code_blocks
    refs = {}
    for r in read_reference():
        refs.setdefault((r.name, r.argument), r); refs.setdefault(("", r.argument), r); refs.setdefault((r.name.rpartition(".")[2], ""), r)
    known = {}
    for l in open("exp/fastapi_qa_dev.jsonl"):
        d = json.loads(l); uses = api_uses(extract_code_blocks(d["output"])); L = []
        common = {("fastapi.FastAPI", ""), ("fastapi.FastAPI", "get"), ("fastapi.FastAPI", "post"), ("pydantic.BaseModel", "")}
        L += _imports(dict.fromkeys((u.name, u.method) for u in uses))
        for u in uses:
            if not u.code: continue
            node = ast.parse(u.code.lstrip("@"), mode="eval").body; args = [k.arg for k in node.keywords if k.arg]
            if (u.name, u.method) in common and not args: continue
            name = u.name.rpartition(".")[2] + (f".{u.method}" if u.method else ""); notes = []; shown = []
            for a in args:
                r = refs.get((name, a)) or refs.get(("", a))
                shown.append(f"{a}={r.default}" if r and r.default else f"{a}=...")
                if r and r.description and a in " ".join(d["must_include"]): notes.append(r.description[:120])
            line = f"{name}({', '.join(shown)})" + (f"  # {notes[0]}" if notes else "")
            if line not in L: L.append(line)
        known[d["instruction"]] = "```python\n" + "\n".join(L) + "\n```"
    class Oracle:
        def retrieve(self, q, k): return [R.Passage("", "Imports and calls in FastAPI", known[q], 1.0)]
    R.create_retriever = lambda *_: Oracle()
    print(known[[*known][49]]); print(known[[*known][6]])
from fastapi_assistant.__main__ import main
main(["eval", "--data", "exp/fastapi_qa_dev.jsonl", "--report", f"out/{NAME}.json", *(["--rag"] if c else [])])
