"""In place of vLLM: canned text, to try scripts/rows/write.py without a GPU. Not a row source."""

import itertools
import json
import re
from types import SimpleNamespace

from .sampling_params import SamplingParams

__all__ = ["LLM", "SamplingParams"]
_n = itertools.count()
FAULTY = "Do it so, and it works with every version that matters here.\n\n```python\nimport os\n\nfrom fastapi import FastAPI\n\napp = FastAPI()\nx = uuid.uuid4()\n```"
GOOD = 'Do it so, and it works with every version that matters here.\n\n```python\nfrom fastapi import FastAPI\n\napp = FastAPI(title="Dry")\n```'
# What says "nothing against it" in each field of a verdict.
FINE = {"mistake": "none", "shows": "yes", "differs": "nothing", "untrue": "none", "fault": "none"}


class LLM:
    def __init__(self, model, seed, **options):
        print("dry run instead of", model, options)
        self.seed = seed

    def chat(self, chats, params, use_tqdm):
        return [self._one(chat, params) for chat in chats]

    def _one(self, chat, params):
        assert [m["role"] for m in chat[:2]] == ["system", "user"], chat
        form = params.structured_outputs.json["properties"] if params.structured_outputs else {}
        asked = chat[1]["content"]
        if "questions" in form:
            text = json.dumps({"questions": [
                {"question": f"alpha{self.seed}x{next(_n)} beta{next(_n)}?", "code": code}
                for code in ("", "x = 1")
            ]})  # fmt: skip
        elif "correct" in form:
            verdict = {name: FINE[name] for name in form if name in FINE}
            if "support" in form:  # a line of the documentation, as the model is asked to copy
                lines = asked.split("</documentation>")[0].splitlines()
                long = [line for line in lines if len(re.findall(r"[A-Za-z]\w+", line)) > 5]
                verdict["support"] = long[0] if long else "none"
            text = json.dumps({**verdict, "correct": next(_n) % 3 > 0})
        elif next(_n) % 9 == 0:
            text = "NO ANSWER"
        else:
            text = GOOD if len(chat) > 2 or next(_n) % 2 else FAULTY
        output = SimpleNamespace(text=text, finish_reason="stop", token_ids=text.split())
        return SimpleNamespace(prompt_token_ids=chat[-1]["content"].split(), outputs=[output])
