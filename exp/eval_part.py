"""One part of the complete evaluation: python exp/eval_part.py REPORT none|docs PART OF

The questions about the behaviour are asked by exp/behavior_only.py.

The candidate is seed 42: of the two seeds it had more right answers on the development
questions with the documentation that production uses (17 and 16), and more that work (64 and
56). That was decided before this evaluation; seed 44 only shows how much a seed matters.
"""

import sys
import tempfile
from pathlib import Path

from fastapi_assistant.__main__ import main
from fastapi_assistant.config import get_settings

report, context, part, of = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
settings = get_settings()
lines = settings.eval_path.read_text(encoding="utf-8").splitlines(keepends=True)
data = Path(tempfile.mkdtemp()) / settings.eval_path.name
data.write_text("".join(lines[part::of]), encoding="utf-8")
main(["eval", "--data", str(data), "--report", report, *(["--rag"] if context == "docs" else [])])  # exits
