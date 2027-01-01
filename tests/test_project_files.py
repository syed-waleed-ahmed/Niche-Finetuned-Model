"""Files that must agree with each other: the version, the license audit, the secrets."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import fastapi_assistant
from fastapi_assistant.prompts import SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parent.parent


def test_version_is_consistent_across_package_metadata():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = pyproject["project"]["version"]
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


def test_the_backup_model_of_the_edge_gets_the_same_system_prompt():
    source = (ROOT / "deploy/cloudflare-worker/src/backup.ts").read_text(encoding="utf-8")
    assert SYSTEM_PROMPT in re.sub(r'"\s*\+\s*"', "", source)


def test_every_secret_of_the_service_has_its_access_granted():
    """The deployer and the service reach only the secrets that secret_access.sh names."""
    script = (ROOT / "deploy" / "gcp" / "secret_access.sh").read_text(encoding="utf-8")
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    services = [
        (ROOT / "deploy" / "cloudrun" / name).read_text(encoding="utf-8")
        for name in ("service.yaml", "tools.yaml")
    ]
    granted = set(re.search(r"^SECRETS=\((.+)\)$", script, re.M)[1].split())
    written = set(re.findall(r"^ +sync ([a-z-]+) ", release, re.M))
    for service in services:
        read = set(re.findall(r"secretKeyRef: \{ name: ([a-z-]+),", service))
        assert granted == written == read
