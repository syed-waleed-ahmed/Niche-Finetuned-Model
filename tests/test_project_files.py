"""Files that must agree with each other: the version, and the license audit."""

from __future__ import annotations

import re
from pathlib import Path

import fastapi_assistant

ROOT = Path(__file__).resolve().parent.parent


def test_version_is_consistent_across_package_metadata():
    # tomllib is 3.11+, and CI also runs 3.10, so read the field with a regex.
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version = "([^"]+)"', pyproject, re.M).group(1)
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert fastapi_assistant.__version__ == version
    assert re.search(rf"^version: {re.escape(version)}$", citation, re.M)
    assert f"## [{version}]" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def test_license_audit_lists_every_package_of_the_image():
    """A new serving dependency needs its license checked before it ships.

    Versions are left out on purpose: they move every week, a license hardly ever does.
    """
    lock = (ROOT / "requirements" / "serve.txt").read_text(encoding="utf-8")
    audit = (ROOT / "docs" / "legal" / "LICENSE_AUDIT.md").read_text(encoding="utf-8")
    section = audit.split("\n## Python dependencies in the container image")[1].split("\n## ")[0]
    pinned = set(re.findall(r"^([a-z0-9-]+)==", lock, re.M))
    listed = set(re.findall(r"^\| ([a-z0-9-]+) \|", section, re.M))
    assert pinned and not pinned - listed, f"check the license of {sorted(pinned - listed)}"
