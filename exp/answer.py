"""Answer the development questions with one form of context: python exp/answer.py NAME"""
import os, sys
NAME = sys.argv[1]
CONFIG = {  # entries, passages, characters
    "none": None, "old": (0, 3, 1500), "docs3": (0, 3, 1500), "calls8": (8, 0, 1500), "sig8": (8, 0, 1500),
    "calls8-docs1": (8, 1, 1500), "calls14": (14, 0, 1500), "calls8-docs1-short": (8, 1, 1000),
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
from fastapi_assistant.__main__ import main
main(["eval", "--data", "exp/fastapi_qa_dev.jsonl", "--report", f"out/{NAME}.json", *(["--rag"] if c else [])])
