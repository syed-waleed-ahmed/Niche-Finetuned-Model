"""Embeddings and similarities of on-topic and off-topic questions, to be analysed elsewhere."""
import json, sys, time
from pathlib import Path
import numpy as np
from fastapi_assistant.config import get_settings
from fastapi_assistant.retrieval import FastEmbedEmbedder, LocalIndexRetriever
s = get_settings(); emb = FastEmbedEmbedder(s.embedding_model, s.embedding_cache_dir); r = LocalIndexRetriever(s.rag_index_dir, emb, 0.0)
J = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
rows = [dict(q=x["instruction"], label="on", group="train") for x in J("data/fastapi_qa_train.jsonl")]
rows += [dict(q=x["instruction"], label="on", group="dev") for x in J("data/fastapi_qa_dev.jsonl")]
rows += [dict(q=x["question"], label=x["label"], group=x["group"]) for x in J("exp/topic_questions.jsonl")]
t = time.time(); E = np.array([emb.embed_query(x["q"]) for x in rows], dtype=np.float32); print(len(rows), f"{1000 * (time.time() - t) / len(rows):.1f} ms each")
D = E @ r._embeddings.T; top = np.sort(D, axis=1)[:, ::-1][:, :5]
kw = r._corpus._keywords
def bm25(q):
    from fastapi_assistant.keyword_search import words
    v = np.zeros(kw._size)
    for w in set(words(q)):
        if w in kw._weights: at, x = kw._weights[w]; v[at] += x
    return float(v.max())
Path("out").mkdir(exist_ok=True)
np.savez_compressed("out/topic.npz", E=E, top=top, bm25=np.array([bm25(x["q"]) for x in rows]), docs=r._embeddings.astype(np.float32))
json.dump(rows, open("out/topic.json", "w", encoding="utf-8"), ensure_ascii=False)
for g in dict.fromkeys(x["group"] for x in rows):
    v = np.array([top[i, 0] for i, x in enumerate(rows) if x["group"] == g]); print(f"{g:20} {len(v):4} min {v.min():.3f} 5% {np.quantile(v, .05):.3f} median {np.median(v):.3f} 95% {np.quantile(v, .95):.3f} max {v.max():.3f}")
