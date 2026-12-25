"""Tests for typed configuration."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from fastapi_assistant.config import Settings


def test_defaults():
    settings = Settings(_env_file=None)
    assert settings.base_model_name.startswith("Qwen/")
    assert settings.api_port == 8000
    assert settings.model_temperature == pytest.approx(0.4)
    assert settings.lora_target_modules[:4] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert settings.engine_backend == "transformers"
    assert settings.api_key is None and settings.database_url is None


def test_env_override(monkeypatch):
    monkeypatch.setenv("API_PORT", "9001")
    monkeypatch.setenv("MODEL_MAX_NEW_TOKENS", "128")
    monkeypatch.setenv("API_KEY", "secret")
    settings = Settings(_env_file=None)
    assert settings.api_port == 9001
    assert settings.model_max_new_tokens == 128
    assert settings.api_key == "secret"


def test_out_of_range_rejected(monkeypatch):
    monkeypatch.setenv("MODEL_TOP_P", "5")  # must be <= 1
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_derived_paths():
    settings = Settings(_env_file=None)
    assert settings.train_path.name == "fastapi_qa_train.jsonl"
    assert settings.eval_path.name == "fastapi_qa_eval.jsonl"
    assert settings.train_path.parent == settings.data_dir


def test_sentry_placeholder_does_not_initialize(monkeypatch):
    """The Cloud Run spec always mounts sentry-dsn; a non-URL value keeps Sentry off."""
    import sys
    import types

    from fastapi_assistant.api import _init_sentry

    calls = []
    # sentry-sdk is an optional extra; a stand-in module keeps the test hermetic.
    fake = types.ModuleType("sentry_sdk")
    fake.init = lambda **kw: calls.append(kw)
    monkeypatch.setitem(sys.modules, "sentry_sdk", fake)
    for value in (None, "", "disabled"):
        _init_sentry(Settings(_env_file=None, sentry_dsn=value))
    assert calls == []
    _init_sentry(Settings(_env_file=None, sentry_dsn="https://key@o1.ingest.sentry.io/1"))
    assert len(calls) == 1


def test_optional_secret_placeholders_mean_unset():
    for value in ("disabled", "", "None", " null "):
        # API_KEY is deliberately excluded: a placeholder there is rejected rather than
        # read as "unset", because that would switch authentication off silently.
        settings = Settings(_env_file=None, database_url=value, sentry_dsn=value, api_key="k")
        assert settings.database_url is None
        assert settings.sentry_dsn is None
        assert settings.api_key == "k"
    real = Settings(_env_file=None, database_url="postgresql://u:p@h/db")
    assert real.database_url == "postgresql://u:p@h/db"


def test_env_example_documents_every_setting():
    """`.env.example` is the reference for operators: every setting must appear there."""
    import re
    from pathlib import Path

    env = (Path(__file__).resolve().parent.parent / ".env.example").read_text(encoding="utf-8")
    documented = set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", env, re.M))
    missing = sorted(
        name.upper() for name in Settings.model_fields if name.upper() not in documented
    )
    assert not missing, f"add these settings to .env.example: {missing}"


def test_env_example_values_are_valid():
    """The uncommented values in `.env.example` load without validation errors."""
    from pathlib import Path

    Settings(_env_file=Path(__file__).resolve().parent.parent / ".env.example")


def test_env_example_names_the_default_base_model():
    """A copied `.env.example` must not bring back the model of an earlier release."""
    from pathlib import Path

    example = Settings(_env_file=Path(__file__).resolve().parent.parent / ".env.example")
    assert example.base_model_name == Settings(_env_file=None).base_model_name
