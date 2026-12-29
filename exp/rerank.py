"""Does a cross-encoder put the needed names into the prompt more often? python exp/rerank.py MODEL"""
import json, re, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "exp")
from fastembed.rerank.cross_encoder import TextCrossEncoder
from needs import load
from fastapi_assistant.config import get_settings
from fastapi_assistant.evaluation import extract_code_blocks, paired_interval
from fastapi_assistant.retrieval import FastEmbedEmbedder, LocalIndexRetriever, format_context
name = sys.argv[1]; s = get_settings()
print([(m["model"], m["license"], m["size_in_GB"]) for m in TextCrossEncoder.list_supported_models()])
r = LocalIndexRetriever(s.rag_index_dir, FastEmbedEmbedder(s.embedding_model, s.embedding_cache_dir), 0.0)
model = TextCrossEncoder(name, threads=2)
train = [dict(q=x["q"], need=x["need"]) for x in load(Path("."))[0] if x["need"]][::2]  # every second one: enough, and a minute less
drafts = {i["id"]: i["answer"] for i in json.load(open("eval/reference/dev-no-docs.json", encoding="utf-8"))["items"]}
dev = [json.loads(l) for l in open("data/fastapi_qa_dev.jsonl", encoding="utf-8")]
code = lambda a: " ".join(dict.fromkeys(re.findall(r"[A-Za-z_]{4,}", " ".join(extract_code_blocks(a)))))[:400]
dev = [dict(q=d["instruction"], need={n.strip("(=.:}") for n in d["must_include"]}, draft=code(drafts[d["id"]])) for d in dev]
has = lambda n, c: re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", c) is not None
def cover(items, ctx): return np.array([sum(has(n, c) for n in x["need"]) / len(x["need"]) for x, c in zip(items, ctx)])
probe = r.retrieve(train[0]["q"], 20); texts = [f"{p.heading}\n{p.text}" for p in probe]; list(model.rerank("warm up", texts))
t = time.time(); [list(model.rerank(x["q"], texts)) for x in train[:5]]; print(f"{name}: {(time.time() - t) / 5:.2f} s for 20 passages with 2 threads")
for label, items in (("TRAINING", train), ("DEVELOPMENT", dev)):
    pools = [r.retrieve(x["q"], 30) for x in items]
    scores = [np.array(list(model.rerank(x["q"], [f"{p.heading}\n{p.text}" for p in ps]))) for x, ps in zip(items, pools)]
    base = None; print(f"\n{label} {len(items)}")
    def report(what, ctx):
        global base
        c = cover(items, ctx); base = c if base is None else base; lo, hi = paired_interval(list(c - base)) if any(c - base) else (0, 0)
        print(f"  {what:44} {c.mean():.3f} {np.mean(c - base):+.3f} ({lo:+.3f} {hi:+.3f}) any {np.mean(c > 0):.2f} chars {np.mean([len(x) for x in ctx]):.0f}", flush=True)
    for k, chars in ((3, 1500), (1, 1200), (2, 1500)): report(f"today, {k} passages {chars}", [format_context(p[:k], chars)[0] for p in pools])
    for n in (10, 20, 30):
        for k, chars in ((3, 1500), (1, 1200)): report(f"best {k} of {n} by the model, {chars}", [format_context([p[i] for i in np.argsort(-v[:n], kind="stable")[:k]], chars)[0] for p, v in zip(pools, scores)])
    mix = [np.argsort(np.arange(len(v)) + np.argsort(np.argsort(-v)), kind="stable") for v in scores]
    report("both orders together, 3 passages 1500", [format_context([p[i] for i in m[:3]], 1500)[0] for p, m in zip(pools, mix)])
    if label == "DEVELOPMENT": report("question and draft, today's search", [format_context(r.retrieve(x["q"] + " " + x["draft"], 3), 1500)[0] for x in items])
    # does its score say whether the passage helps?
    best = np.array([v.max() for v in scores]); hit = cover(items, [format_context([p[int(v.argmax())]], 1200)[0] for p, v in zip(pools, scores)]) > 0
    for q in (0, .25, .5, .75): th = np.quantile(best, q); print(f"    score >= {th:6.2f}: {np.mean(best >= th):.2f} of the questions, {hit[best >= th].mean():.2f} of them with a needed name")
for q in ("How do I run code when the application starts and stops?", "How do I reject uploads above a size?", "What does root_path do behind a proxy?", "How do I keep basil fresh for a week?"):
    ps = r.retrieve(q, 30); v = np.array(list(model.rerank(q, [f"{p.heading}\n{p.text}" for p in ps]))); print(q, "\n   today", [p.heading[:50] for p in ps[:3]], "\n   model", [(ps[i].heading[:50], round(float(v[i]), 2)) for i in np.argsort(-v)[:3]])
