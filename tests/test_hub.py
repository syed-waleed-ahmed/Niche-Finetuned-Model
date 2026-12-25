"""Where the weights come from: a local adapter, a pinned GGUF, or its mirror."""

from __future__ import annotations

import hashlib
import io
import types

import huggingface_hub
import pytest

from fastapi_assistant.config import Settings
from fastapi_assistant.hub import (
    latest_checkpoint_with_adapter,
    resolve_adapter_dir,
    resolve_gguf_path,
    sha256_file,
    verify_sha256,
)

# -- adapter -----------------------------------------------------------------------


def _adapter(path):
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text("{}", encoding="utf-8")


def test_adapter_prefers_final_then_latest_checkpoint(tmp_path):
    out = tmp_path / "out"
    _adapter(out / "checkpoint-12")
    _adapter(out / "checkpoint-30")
    (out / "checkpoint-99").mkdir()  # no adapter inside: ignored
    settings = Settings(_env_file=None, output_dir=out)
    assert latest_checkpoint_with_adapter(out).name == "checkpoint-30"
    assert resolve_adapter_dir(settings) == out / "checkpoint-30"
    (out / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert resolve_adapter_dir(settings) == out
    assert resolve_adapter_dir(settings.model_copy(update={"use_adapter": False})) is None


def test_no_adapter(tmp_path):
    assert resolve_adapter_dir(Settings(_env_file=None, output_dir=tmp_path / "none")) is None


# -- checksum ----------------------------------------------------------------------


def test_sha256_verification_accepts_matching_file(tmp_path):
    f = tmp_path / "model.gguf"
    f.write_bytes(b"weights")
    verify_sha256(f, sha256_file(f))  # no exception
    verify_sha256(f, None)  # unset: skipped


def test_sha256_mismatch_fails_closed(tmp_path):
    f = tmp_path / "model.gguf"
    f.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_sha256(f, "0" * 64)


def test_local_gguf_path_is_verified(tmp_path, make_settings):
    f = tmp_path / "model.gguf"
    f.write_bytes(b"weights")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        resolve_gguf_path(make_settings(gguf_path=f, gguf_sha256="a" * 64))


# -- mirror ------------------------------------------------------------------------


@pytest.fixture
def weights(monkeypatch, tmp_path):
    """A fake mirror and a fake Hub, both serving the same few bytes as the GGUF."""
    state = types.SimpleNamespace(body=b"weights", mirror_calls=0, hub_calls=0)
    state.sha256 = hashlib.sha256(state.body).hexdigest()
    state.home = tmp_path / "hf"

    def fake_urlopen(url, timeout):
        state.mirror_calls += 1
        if isinstance(state.body, Exception):
            raise state.body
        return io.BytesIO(state.body)

    def fake_hub_download(repo_id, filename, revision=None):
        state.hub_calls += 1
        path = tmp_path / filename
        path.write_bytes(b"weights")
        return str(path)

    monkeypatch.setattr("huggingface_hub.constants.HF_HOME", str(state.home))
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hub_download)
    state.settings = {
        "gguf_repo_id": "owner/repo",
        "gguf_filename": "model.gguf",
        "gguf_sha256": state.sha256,
        "gguf_mirror_url": "https://example.com/model.gguf",
    }
    return state


def test_gguf_comes_from_the_mirror_once(weights, make_settings):
    settings = make_settings(**weights.settings)
    assert resolve_gguf_path(settings).read_bytes() == b"weights"
    assert resolve_gguf_path(settings).read_bytes() == b"weights"
    assert (weights.mirror_calls, weights.hub_calls) == (1, 0)


@pytest.mark.parametrize("body", [b"tampered", b"", OSError("unreachable")])
def test_bad_mirror_falls_back_to_the_hub(weights, make_settings, body):
    weights.body = body
    assert resolve_gguf_path(make_settings(**weights.settings)).read_bytes() == b"weights"
    assert (weights.mirror_calls, weights.hub_calls) == (1, 1)
    # Nothing is left behind: Cloud Run keeps files in memory.
    assert [p for p in weights.home.rglob("*") if p.is_file()] == []


def test_mirror_needs_a_checksum_and_https(weights, make_settings):
    resolve_gguf_path(make_settings(**{**weights.settings, "gguf_sha256": None}))
    assert (weights.mirror_calls, weights.hub_calls) == (0, 1)
    assert make_settings(gguf_mirror_url="").gguf_mirror_url is None
    with pytest.raises(ValueError):
        make_settings(gguf_mirror_url="http://example.com/model.gguf")
