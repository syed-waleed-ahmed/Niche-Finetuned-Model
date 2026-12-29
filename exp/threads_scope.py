"""Whether the number of threads, or the CPU, moves the similarity of a question."""

import json
from pathlib import Path

import numpy as np

from fastapi_assistant.config import get_settings
from fastapi_assistant.retrieval import FastEmbedEmbedder, create_retriever

LIMIT = 0.59
settings = get_settings()
cpu = next(line for line in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in line)
flags = Path("/proc/cpuinfo").read_text()
print("RESULT CPU", cpu.split(":")[1].strip(), "vnni" if "avx512_vnni" in flags or "avx_vnni" in flags else "no vnni")
texts = []
for name in ("scope_questions", "fastapi_qa_eval", "fastapi_qa_dev"):
    for line in Path(f"data/{name}.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        texts.append(row["instruction"])
found = {}
for label, threads in (("default", None), ("default again", None), ("one", 1), ("two", 2), ("four", 4)):
    embedder = FastEmbedEmbedder(settings.embedding_model, settings.embedding_cache_dir, threads=threads)
    retriever = create_retriever(settings, embedder)
    found[label] = np.array([retriever.closeness(text) for text in texts])
for label, values in found.items():
    moved = np.abs(values - found["default"])
    sides = [(t, round(float(a), 5), round(float(b), 5)) for t, a, b in zip(texts, found["default"], values) if (a < LIMIT) != (b < LIMIT)]
    print(f"RESULT {label:14} below the limit {int((values < LIMIT).sum())}, largest move {moved.max():.6f}, other side {sides}")
near = sorted((round(float(v), 5), t[:60]) for t, v in zip(texts, found["one"]) if abs(v - LIMIT) < 0.004)
print("RESULT near", near)
print("RESULT nearest of the evaluation set", round(float(found["one"][300:574].min()), 5))
