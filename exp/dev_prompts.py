"""The documentation that each setting puts into the prompt: python exp/dev_prompts.py OUT.json"""

import json
import sys

from answer_dev import SETTINGS
from reference import ReferenceSearch

from fastapi_assistant.config import get_settings
from fastapi_assistant.retrieval import Passage, create_retriever, format_context

docs = create_retriever(get_settings())
reference = ReferenceSearch(docs._embedder)
rows = []
for line in open("data/fastapi_qa_dev.jsonl", encoding="utf-8"):
    row = json.loads(line)
    prompts = {}
    for name, (passages, entries, chars) in SETTINGS.items():
        found = docs.retrieve(row["instruction"], passages) if passages else []
        if entries:
            listed = "\n".join(reference.find(row["instruction"], entries))
            found = [Passage("", "API reference", listed, 1.0), *found]
        prompts[name] = format_context(found, chars)[0]
    rows.append({"question": row["instruction"], "names": row["must_include"], "prompts": prompts})
json.dump(rows, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
