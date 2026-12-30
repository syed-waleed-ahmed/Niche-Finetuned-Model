"""In place of vLLM: canned text, to try exp/rows_write.py without a GPU. Not a row source."""

import itertools
import json
from types import SimpleNamespace

from .sampling_params import SamplingParams

__all__ = ["LLM", "SamplingParams"]
_n = itertools.count()
FAULTY = "Do it so.\n\n```python\nimport os\n\nfrom fastapi import FastAPI\n\napp = FastAPI()\nx = uuid.uuid4()\n```"
GOOD = "Do it so.\n\n```python\nfrom fastapi import FastAPI\n\napp = FastAPI()\n```"


class LLM:
    def __init__(self, model, **options):
        print("dry run instead of", model, options)

    def chat(self, chats, params, use_tqdm):
        return [self._one(chat, params) for chat in chats]

    def _one(self, chat, params):
        assert [m["role"] for m in chat[:2]] == ["system", "user"], chat
        form = params.structured_outputs.json["properties"] if params.structured_outputs else {}
        if "questions" in form:
            text = json.dumps({"questions": [
                {"question": f"alpha{next(_n)} beta{next(_n)}?", "code": code} for code in ("", "x = 1")
            ]})  # fmt: skip
        elif "topics" in form:
            text = json.dumps({"topics": [f"topic {next(_n)}" for _ in range(5)]})
        elif "check" in form:
            text = json.dumps({"check": "Nothing.", "correct": next(_n) % 3 > 0})
        elif next(_n) % 9 == 0:
            text = "NO ANSWER"
        else:
            text = GOOD if len(chat) > 2 or next(_n) % 2 else FAULTY
        output = SimpleNamespace(text=text, finish_reason="stop", token_ids=text.split())
        return SimpleNamespace(prompt_token_ids=chat[-1]["content"].split(), outputs=[output])
