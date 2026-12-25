"""Structured logs."""

from __future__ import annotations

import json
import logging

from fastapi_assistant.logging_config import JsonFormatter


def test_json_logs_carry_cloud_logging_severity():
    record = logging.LogRecord("x", logging.ERROR, __file__, 1, "boom", None, None)
    payload = json.loads(JsonFormatter().format(record))
    assert payload["severity"] == "ERROR"
    assert payload["level"] == "ERROR"
