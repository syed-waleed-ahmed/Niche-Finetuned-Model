"""Answer the development questions: python exp/answer_dev.py REPORT SETTING [SHARD OF]

none      no documentation
docs      what the service does: 3 passages in 1500 characters
near      2 passages and 6 entries of the API reference in 1500 characters
wide      5 passages in 3000 characters
both      3 passages and 8 entries of the API reference in 3000 characters

``near`` and ``both`` were chosen on the training questions (exp/reference_search.py); ``wide``
shows what the length alone does.
"""

import os
import sys
import tempfile
from pathlib import Path

SETTINGS = {"none": (0, 0, 1500), "docs": (3, 0, 1500), "near": (2, 6, 1500), "wide": (5, 0, 3000), "both": (3, 8, 3000)}
if __name__ == "__main__":
    report, name, *shard = sys.argv[1:]
    passages, entries, chars = SETTINGS[name]
    if passages:
        os.environ.update(RAG_TOP_K=str(passages), RAG_MAX_CONTEXT_CHARS=str(chars))

    from reference import ReferenceSearch  # noqa: E402

    from fastapi_assistant import retrieval  # noqa: E402
    from fastapi_assistant.__main__ import main  # noqa: E402

    if entries:
        create = retrieval.create_retriever

        class WithReference:
            def __init__(self, settings):
                self.docs = create(settings)
                self.reference = ReferenceSearch(self.docs._embedder)

            def retrieve(self, query, k):
                found = self.docs.retrieve(query, k)
                listed = "\n".join(self.reference.find(query, entries))
                return [retrieval.Passage("", "API reference", listed, 1.0), *found]

        retrieval.create_retriever = WithReference

    data = Path("data/fastapi_qa_dev.jsonl")
    if shard:
        part, of = map(int, shard)
        lines = data.read_text(encoding="utf-8").splitlines(keepends=True)
        data = Path(tempfile.mkdtemp()) / data.name
        data.write_text("".join(lines[part::of]), encoding="utf-8")
    sys.exit(main(["eval", "--data", str(data), "--report", report, *(["--rag"] if passages else [])]))
