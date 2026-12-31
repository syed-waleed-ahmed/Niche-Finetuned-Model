"""The kernel with its configuration: used by .github/workflows/rows.yml."""

import json

MARKER = "# __CONFIG_OVERRIDES__\n"


def render(source: str, config: dict) -> str:
    """``source`` of kaggle/rows.py with ``config`` in place of the marker.

    As JSON in a string, so that any text is read as it was: questions of earlier passes are in it.
    """
    assert source.count(MARKER) == 1
    return source.replace(MARKER, f"CONFIG.update(json.loads({json.dumps(json.dumps(config))}))\n")
