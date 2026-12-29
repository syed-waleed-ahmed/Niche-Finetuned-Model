"""Answer again where the draft uses something that does not exist: python exp/repair.py FORM DRAFTS"""
import dataclasses, json, re, sys, time
from pathlib import Path
sys.path.insert(0, "exp")
from facts import VERSION, problems
from fastapi_assistant.config import get_settings
from fastapi_assistant.engines import create_engine
from fastapi_assistant.engines.base import GenerationParams
from fastapi_assistant.evaluation import extract_code_blocks, load_eval_items, score_answer
from fastapi_assistant.prompts import build_messages
from fastapi_assistant.retrieval import create_retriever, format_context

FORM, DRAFTS = sys.argv[1:3]
s = get_settings(); engine = create_engine(s); engine.load()
params = GenerationParams(max_new_tokens=s.model_max_new_tokens, temperature=0.0, top_p=1.0)
retriever = create_retriever(s) if "docs" in FORM or DRAFTS == "dev-docs" else None
items = {i.id: i for i in load_eval_items(Path("data/fastapi_qa_dev.jsonl"))}
drafts = json.load(open(f"eval/reference/{DRAFTS}.json", encoding="utf-8"))["items"]
docs = lambda q, k, chars: format_context(retriever.retrieve(q, k), chars)[0]


def messages(item, first, answer):
    """``first``: the messages that gave the draft."""
    found = problems(answer)
    wrong = "\n".join(f"- {w}" for w, _ in found); true = "\n".join(f"- {t}" for _, t in found)
    again = lambda text: [*first, {"role": "assistant", "content": answer}, {"role": "user", "content": text}]
    names = " ".join(re.findall(r"`(\w+)`", true)[:8])
    if FORM == "note": return build_messages(item.instruction, f"In FastAPI {VERSION}:\n{wrong}")
    if FORM == "facts": return build_messages(item.instruction, f"In FastAPI {VERSION}:\n{true}")
    if FORM == "chat-note": return again(f"This does not work with FastAPI {VERSION}:\n{wrong}\nCorrect the answer.")
    if FORM == "chat-facts": return again(f"This does not work with FastAPI {VERSION}:\n{true}\nCorrect the answer.")
    if FORM == "facts-docs":
        return build_messages(item.instruction, f"In FastAPI {VERSION}:\n{true}\n\n" + docs(f"{item.instruction} {names}", 1, 1000))
    if FORM == "docs-names":
        used = " ".join(dict.fromkeys(re.findall(r"[A-Za-z_]{4,}", " ".join(extract_code_blocks(answer)))))
        return build_messages(item.instruction, docs(f"{item.instruction} {used[:400]}", 3, 1500))
    raise SystemExit(FORM)


rounds = [[], []]; same = 0; t0 = time.time()
for d in drafts:
    if not problems(d["answer"]): continue
    item = items[d["id"]]
    first = build_messages(item.instruction, docs(item.instruction, 3, 1500) if DRAFTS == "dev-docs" else None)
    draft = engine.generate(first, params).text; same += draft == d["answer"]  # as live: the draft is in the engine's cache
    answer = d["answer"]
    for n in (0, 1):
        t = time.time(); g = engine.generate(messages(item, first, answer), params)
        r = score_answer(item, g.text); r.latency_s = round(time.time() - t, 2); r.cut_off = float(g.finish_reason == "length")
        rounds[n].append(dict(dataclasses.asdict(r), prompt_tokens=g.prompt_tokens, completion_tokens=g.completion_tokens))
        answer = g.text
        left = problems(answer)
        if not left or n: 
            if n == 0: rounds[1].append(rounds[0][-1])
            print(f"\n{'ok ' if not left else 'BAD'} {item.id} round {n + 1} {item.instruction[:90]}\n   was  {problems(d['answer'])[0][0]}\n   now  {[w for w, _ in left][:2]} missing {r.missing}", flush=True)
            break
Path("out").mkdir(exist_ok=True)
for n, rows in enumerate(rounds, 1):
    json.dump({"summary": {}, "items": rows}, open(f"out/{FORM}.{DRAFTS}.{n}.json", "w", encoding="utf-8"))
print(f"{len(rounds[0])} repaired, same drafts {same}, {time.time() - t0:.0f} s; seconds each {sum(r['latency_s'] for r in rounds[0]) / len(rounds[0]):.1f}")
