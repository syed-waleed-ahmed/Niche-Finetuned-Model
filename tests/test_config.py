"""Tests for typed configuration."""

from __future__ import annotations

import re
import sys
import types
from pathlib import Path

import pytest
from dotenv import dotenv_values
from pydantic import ValidationError

from fastapi_assistant.api import _init_sentry
from fastapi_assistant.config import Settings

ENV_EXAMPLE = Path(__file__).resolve().parent.parent / ".env.example"


def test_defaults():
    settings = Settings(_env_file=None)
    assert settings.base_model_name.startswith("Qwen/")
    assert settings.api_port == 8000
    assert settings.model_temperature == 0.0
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
    calls = []
    # sentry-sdk is an optional extra; stand-in modules keep the test hermetic.
    integrations = "sentry_sdk.integrations"
    for name, member, value in (
        ("sentry_sdk", "init", lambda **kw: calls.append(kw)),
        (integrations, "__path__", []),
        (f"{integrations}.logging", "LoggingIntegration", dict),
        (f"{integrations}.starlette", "StarletteIntegration", dict),
    ):
        fake = types.ModuleType(name)
        setattr(fake, member, value)
        monkeypatch.setitem(sys.modules, name, fake)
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
    env = ENV_EXAMPLE.read_text(encoding="utf-8")
    documented = set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", env, re.M))
    missing = sorted(
        name.upper() for name in Settings.model_fields if name.upper() not in documented
    )
    assert not missing, f"add these settings to .env.example: {missing}"


def test_env_example_values_are_valid():
    """The uncommented values in `.env.example` load without validation errors."""
    Settings(_env_file=ENV_EXAMPLE)


def test_env_example_values_are_the_defaults(monkeypatch):
    """Copying `.env.example` must not change a setting: every active value is the default.

    An example value that differs on purpose belongs in a comment there, or in an exception
    here that gives the reason.
    """
    names = [name.lower() for name in dotenv_values(ENV_EXAMPLE)]
    unknown = sorted(set(names) - set(Settings.model_fields))
    assert names and not unknown, f"not settings of config.py: {unknown}"
    for name in names:
        monkeypatch.delenv(name.upper(), raising=False)  # it would win over the file
    example, default = Settings(_env_file=ENV_EXAMPLE), Settings(_env_file=None)
    different = {
        name.upper(): (getattr(example, name), getattr(default, name))
        for name in names
        if getattr(example, name) != getattr(default, name)
    }
    assert not different, f"(.env.example, config.py) differ: {different}"


@pytest.mark.parametrize("bad", ["abc", "z" * 64, "a" * 63])
def test_gguf_sha256_setting_is_validated(make_settings, bad):
    with pytest.raises(ValueError):
        make_settings(gguf_sha256=bad)


def test_gguf_sha256_setting_is_normalised(make_settings):
    assert make_settings(gguf_sha256="A" * 64).gguf_sha256 == "a" * 64
    assert make_settings(gguf_sha256="").gguf_sha256 is None


@pytest.mark.parametrize("placeholder", ["disabled", "None", "null", "change-me"])
def test_api_key_placeholder_is_rejected_not_silently_disabled(make_settings, placeholder):
    with pytest.raises(ValueError, match="placeholder"):
        make_settings(api_key=placeholder)


def test_empty_api_key_means_unset(make_settings):
    assert make_settings(api_key="").api_key is None
