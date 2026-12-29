"""CPU time that each thread of the process uses in the second after a question was embedded."""

import os
import threading
import time
from pathlib import Path

from fastapi_assistant.config import get_settings
from fastapi_assistant.retrieval import create_retriever

TICK = os.sysconf("SC_CLK_TCK")


def used():
    found = {}
    for task in Path("/proc/self/task").iterdir():
        fields = (task / "stat").read_text().rsplit(")", 1)[1].split()
        found[int(task.name)] = (int(fields[11]) + int(fields[12])) / TICK
    return found


retriever = create_retriever(get_settings())
retriever.closeness("warm up")
time.sleep(1)
main = threading.get_native_id()
for question in ("How do I boil an egg?", "How do I read a cookie in a route?"):
    before = used()
    start = time.perf_counter()
    retriever.closeness(question)
    took = time.perf_counter() - start
    time.sleep(1)
    after = used()
    others = [round(after[t] - before.get(t, 0), 2) for t in sorted(after) if t != main]
    print(f"RESULT {os.environ['LABEL']:22} {len(after)} threads, embedded in {took * 1000:.0f} ms, "
          f"CPU of the other threads afterwards {others} s")
