"""Tokens of training rows as the trainer sees them: python scripts/rows/lengths.py FILE..."""

import json
import sys

from transformers import AutoTokenizer

from fastapi_assistant.prompts import build_messages, encode_chat

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct")
for path in sys.argv[1:]:
    sizes = []
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        messages = build_messages(row["instruction"], row["input"] or None)
        messages.append({"role": "assistant", "content": row["output"]})
        sizes.append(len(encode_chat(tokenizer, messages, add_generation_prompt=False)))
    sizes.sort()
    print(
        path,
        len(sizes),
        "rows: median",
        sizes[len(sizes) // 2],
        "95%",
        sizes[int(0.95 * len(sizes))],
        "most",
        sizes[-1],
    )
    print(
        "  longer than",
        {limit: sum(size > limit for size in sizes) for limit in (512, 768, 1024, 1280)},
    )
