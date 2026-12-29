"""Time to the first token of uncached answers, one after another."""
import json, sys, time
import httpx
Q = ["How do I return a 204 without a body?", "How do I read a cookie in a route?", "How do I add a summary to a path operation?", "How do I hide a route from the docs?", "How do I set a default value for a query parameter?", "How do I return plain text?"]
first, speed = [], []
with httpx.Client(http1=False, http2=True, base_url="http://127.0.0.1:8080", timeout=90, trust_env=False, headers={"x-api-key": "ci"}) as c:
    for q in Q:
        t = time.time(); m = []; event = ""
        with c.stream("POST", "/generate", json={"question": q, "stream": True, "max_new_tokens": 40}) as r:
            for line in r.iter_lines():
                if line.startswith("event:"): event = line[6:].strip()
                elif line.startswith("data:") and event == "token": m.append(time.time() - t)
        first.append(round(m[0], 2)); speed.append(round((len(m) - 1) / (m[-1] - m[0]), 1)); time.sleep(.5)
print(f"RESULT {sys.argv[1]:42} first token {first} s   tokens/s {speed}")
