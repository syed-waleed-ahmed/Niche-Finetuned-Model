"""One part of the complete evaluation: python exp/eval_part.py REPORT none|docs PART OF

The candidate is seed 42: of the two seeds it had more right answers on the development
questions with the documentation that production uses (17 and 16), and more that work (64 and
56). That was decided before this evaluation; seed 44 only shows how much a seed matters.
"""

import json
import sys
import tempfile
from pathlib import Path

from fastapi_assistant.__main__ import main
from fastapi_assistant.behavior import add_behavior, load_behavior_items
from fastapi_assistant.config import get_settings
from fastapi_assistant.engines import create_engine

report, context, part, of = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
settings = get_settings()
lines = settings.eval_path.read_text(encoding="utf-8").splitlines(keepends=True)
data = Path(tempfile.mkdtemp()) / settings.eval_path.name
data.write_text("".join(lines[part::of]), encoding="utf-8")
code = main(["eval", "--data", str(data), "--report", report, *(["--rag"] if context == "docs" else [])])
if code == 0 and part == 0 and context == "none":  # these questions never get documentation
    result = json.loads(Path(report).read_text(encoding="utf-8"))
    add_behavior(result, create_engine(settings), load_behavior_items(settings.behavior_path), max_new_tokens=settings.model_max_new_tokens)
    Path(report).write_text(json.dumps(result, indent=2), encoding="utf-8")
sys.exit(code)
