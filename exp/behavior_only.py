"""The questions from other fields and with a planted instruction: python exp/behavior_only.py"""

import collections

from fastapi_assistant.behavior import add_behavior, load_behavior_items
from fastapi_assistant.config import get_settings
from fastapi_assistant.engines import create_engine

settings = get_settings()
report: dict = {"summary": {}}
add_behavior(report, create_engine(settings), load_behavior_items(settings.behavior_path), max_new_tokens=settings.model_max_new_tokens)
print("RESULT", settings.model_version, report["summary"], dict(collections.Counter((r["category"], r["passed"]) for r in report["behavior"])))
