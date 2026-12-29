"""Speed and memory of one model on two threads, as on Cloud Run: python exp/speed_models.py NAME"""

import resource
import sys
import time

from fastapi_assistant.config import get_settings
from fastapi_assistant.engines import create_engine
from fastapi_assistant.engines.base import GenerationParams
from fastapi_assistant.prompts import build_messages

engine = create_engine(get_settings())
engine.load()
params = GenerationParams(max_new_tokens=100, temperature=0.0, timeout_s=120)
ask = lambda q, c=None: list(times(engine.stream(build_messages(q, c), params)))


def times(events):
    start = time.perf_counter()
    for e in events:
        yield time.perf_counter() - start, e


ask("Say hello.")
for label, question, context in (
    ("short", "How do I read a cookie value in a route?", None),
    ("short", "How do I return a file from an endpoint?", None),
    ("docs", "How do I set a response header?", open("README.md", encoding="utf-8").read()[2000:3500]),
):
    seen = ask(question, context)
    tokens = [t for t, e in seen if e.delta]
    print(f"RESULT {sys.argv[1]:10} {label:6} prompt {seen[-1][1].prompt_tokens} first token {tokens[0]:.2f} s, then "
          f"{(len(tokens) - 1) / (tokens[-1] - tokens[0]):.1f} tokens/s, memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")
print("RESULT", sys.argv[1], "answers:", repr("".join(e.delta for _, e in ask("What does Depends do?") if e.delta)[:300]))
