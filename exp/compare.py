"""Every form of context against none, question by question."""
import json, sys
from pathlib import Path
from fastapi_assistant.evaluation import paired_interval
R = {Path(p).stem: json.load(open(p)) for p in sys.argv[1:]}
rows = {n: {i["id"]: i for i in r["items"]} for n, r in R.items()}
base = rows["none"]
def both_right(i):  # no invented API and the code runs
    return None if i["api_valid"] is None else float(i["api_valid"] == 1 and i["code_runs"] != 0)
for metric in ("keyword_recall", "code_valid", "api_valid", "code_runs", "right"):
    print("\n" + metric)
    for n, r in sorted(rows.items(), key=lambda x: x[0] != "none"):
        get = (lambda i: both_right(i)) if metric == "right" else (lambda i: i[metric])
        v = [get(i) for i in r.values() if get(i) is not None]
        d = [get(i) - get(base[k]) for k, i in r.items() if get(i) is not None and get(base[k]) is not None]
        lo, hi = paired_interval(d) if any(d) else (0, 0)
        print(f"  {n:14} {sum(v) / max(1, len(v)):.3f} of {len(v):3}   change {sum(d) / max(1, len(d)):+.3f} ({lo:+.3f} to {hi:+.3f})")
print("\nseconds per answer", {n: round(sum(i["latency_s"] for i in r.values()) / len(r), 1) for n, r in rows.items()})
