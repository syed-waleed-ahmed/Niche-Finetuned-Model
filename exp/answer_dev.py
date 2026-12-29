"""Answer the development questions: python exp/answer_dev.py REPORT none|docs|names"""

import json
import sys

from fastapi_assistant import retrieval
from fastapi_assistant.__main__ import main

report, context = sys.argv[1:]
if context == "names":
    known = json.load(open("/tmp/rag/names.json", encoding="utf-8"))

    class RightNames:
        def retrieve(self, query, top_k):
            return [retrieval.Passage("", "Imports and calls in FastAPI", known[query], 1.0)]

    retrieval.create_retriever = lambda *_: RightNames()
sys.exit(main(["eval", "--data", "data/fastapi_qa_dev.jsonl", "--report", report, *([] if context == "none" else ["--rag"])]))
