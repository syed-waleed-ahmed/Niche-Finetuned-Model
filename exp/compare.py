"""Every way to use the check against the plain answer, question by question."""
import json, sys
from pathlib import Path
import numpy as np
from fastapi_assistant.evaluation import paired_interval
L = lambda p: {i["id"]: i for i in json.load(open(p, encoding="utf-8"))["items"]}
none, docs = L("eval/reference/dev-no-docs.json"), L("eval/reference/dev-docs.json")
out = {p.stem: L(p) for p in Path("out").glob("*.json")}
passes = lambda i: bool(i["code_valid"] in (None, 1)) and i["api_valid"] in (None, 1)
works = lambda i: float(passes(i) and i["code_runs"] != 0)
full = lambda i: works(i) * (i["keyword_recall"] == 1)
def show(name, rows, base=none):
    text = f"{name:46}"
    for f in (works, full, lambda i: i["keyword_recall"]):
        d = [f(rows[k]) - f(base[k]) for k in base]; lo, hi = paired_interval(d) if any(d) else (0, 0)
        text += f" | {np.mean([f(rows[k]) for k in base]):.3f} {np.mean(d):+.3f} ({lo:+.3f} {hi:+.3f})"
    print(text)
imp = lambda name, rows: {k: out.get(name + "+imports", {}).get(k, v) for k, v in rows.items()}
print(f"{'':46} | works | fully right | names    (change against the plain answer, 95%)")
show("plain", none); show("plain + imports", imp("dev-no-docs", none)); show("docs", docs); show("docs + imports", imp("dev-docs", docs))
D = {k: docs[k] if not passes(none[k]) else none[k] for k in none}; show("docs if the check fails", D)
di = imp("dev-docs", docs); ni = imp("dev-no-docs", none)
show("docs if the check fails + imports", {k: di[k] if not passes(none[k]) else ni[k] for k in none})
for name in sorted(n for n in out if "+" not in n and "." in n and not n.startswith("dev-")):
    form, drafts, n = name.split("."); base = none if drafts == "dev-no-docs" else docs; bi = ni if base is none else di
    fixed = out[name]; fi = {k: out.get(name + "+imports", {}).get(k, v) for k, v in fixed.items()}
    show(f"{form} on {drafts[4:]}, {n} round", {**base, **fixed})
    show(f"  + imports", {**bi, **fi})
    show(f"  + imports, kept only if it passes", {**bi, **{k: v for k, v in fi.items() if passes(v)}})
    v = list(fixed.values()); print(f"      {sum(map(passes, v))} of {len(v)} pass, {np.mean([i['latency_s'] for i in v]):.1f} s, prompt {np.mean([i['prompt_tokens'] for i in v]):.0f} and answer {np.mean([i['completion_tokens'] for i in v]):.0f} tokens")
