"""Which settings bring the names that training answers need into the prompt (production embedder)."""
import collections, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "exp")
from needs import load
from fastapi_assistant.config import get_settings
from fastapi_assistant.retrieval import FastEmbedEmbedder, LocalIndexRetriever, format_context, _merge
import fastapi_assistant.retrieval as R, re
s = get_settings()
print(json.dumps(json.load(open(s.rag_index_dir / "meta.json"))))
chunks = [json.loads(l) for l in open(s.rag_index_dir / "chunks.jsonl")]
print("chunks", len(chunks), "longest", max(len(c["text"]) for c in chunks), "odd fences", sum(c["text"].count("```") % 2 for c in chunks), "pages", len({c["url"] for c in chunks}))
t = time.time(); real = FastEmbedEmbedder(s.embedding_model, s.embedding_cache_dir); print("embedder", round(time.time() - t, 1), "s")
class Cached:
    dim = real.dim
    def __init__(self): self.seen = {}
    def embed_query(self, q):
        if q not in self.seen: self.seen[q] = real.embed_query(q)
        return self.seen[q]
emb = Cached()
t = time.time(); r = LocalIndexRetriever(s.rag_index_dir, emb, 0.0, 8); print("load", round(time.time() - t, 2), "s")
items, _ = load(Path(".")); items = [x for x in items if x["need"]]
t = time.time(); [emb.embed_query(x["q"]) for x in items]; print("query embedding", round(1000 * (time.time() - t) / len(items), 1), "ms each")
has = lambda n, c: re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", c) is not None
base = None
def report(name, ctx):
    global base
    cov = np.array([sum(has(n, c) for n in x["need"]) / len(x["need"]) for x, c in zip(items, ctx)])
    h = [cov[[x["half"] == k for x in items]].mean() for k in (0, 1)]
    if base is None: base = cov
    d = cov - base; rng = np.random.default_rng(0); b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print(f"{name:46} cover {cov.mean():.3f} (halves {h[0]:.3f} {h[1]:.3f}) change {d.mean():+.3f} ({np.quantile(b,.025):+.3f} to {np.quantile(b,.975):+.3f})  chars {np.mean([len(c) for c in ctx]):5.0f}", flush=True)
def go(entries, k, chars): r._api_entries = entries; return [format_context(r.retrieve(x["q"], k), chars)[0] for x in items]
merge = R._merge
R._merge = lambda a, b: a + [x for x in b if x not in a]; report("meaning only, 3 passages, 1500", go(0, 3, 1500))
R._merge = lambda a, b: b + [x for x in a if x not in b]; report("words only, 3 passages, 1500", go(0, 3, 1500))
R._merge = merge
for e, k, c in [(0,3,1500),(0,3,2400),(6,0,1500),(8,0,1500),(10,0,1500),(14,0,1500),(8,1,1000),(8,1,1500),(8,1,2000),(8,2,2000),(8,3,3000),(10,1,1500)]:
    report(f"{e} entries, {k} passages, {c} chars", go(e, k, c))
for depth in (10, 20, 50):
    type(r._corpus.api).DEPTH = depth; report(f"8 entries from the best {depth}", go(8, 0, 1500))
# the threshold: questions about FastAPI (training rows) against questions from elsewhere
OFF = [l.strip() for l in open("exp/off_topic.txt") if l.strip()]
sim = lambda q: float((r._embeddings @ emb.embed_query(q)).max())
on = np.array([sim(x["q"]) for x in load(Path("."))[0]]); off = sorted(((sim(q), q) for q in OFF), reverse=True)
print("on topic: lowest", np.round(np.sort(on)[:12], 3), "quantiles 1,2,5,10,50%", np.round(np.quantile(on, [.01, .02, .05, .1, .5]), 3))
for v, q in off: print(f"  {v:.3f} {q}")
for th in np.arange(.40, .80, .025): print(f"threshold {th:.3f}: keeps {np.mean(on >= th):.3f} of the FastAPI questions, stops {np.mean([v < th for v, _ in off]):.3f} of the others")
for i in (3, 77, 150, 222, 300): r._api_entries = 8; print("\n##", items[i]["q"][:200], "->", sorted(items[i]["need"])); print(format_context(r.retrieve(items[i]["q"], 1), 1500)[0][:1600])
