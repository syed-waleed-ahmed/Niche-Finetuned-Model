"""The release manifest and the model card of a published release."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fastapi_assistant.config import Settings
from fastapi_assistant.export import manifest_env, release_manifest, write_model_card
from fastapi_assistant.prompts import STOP_SEQUENCES, SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parent.parent


# -- manifest ----------------------------------------------------------------------


def test_release_manifest_to_env():
    manifest = release_manifest(
        version="v2026.11.12",
        base_model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        adapter_repo="me/fastapi-assistant-lora",
        gguf_repo="me/fastapi-assistant-gguf",
        gguf_filename="model-Q4_K_M.gguf",
        eval_report={"summary": {"score": 0.61}},
    )
    env = manifest_env(manifest)
    assert env["ENGINE_BACKEND"] == "llamacpp"
    assert env["GGUF_REVISION"] == "v2026.11.12"
    assert env["ADAPTER_REVISION"] == "v2026.11.12"
    assert env["MODEL_VERSION"] == "v2026.11.12"
    assert manifest["eval"]["score"] == 0.61


def test_shipped_release_manifest_is_loadable():
    env = manifest_env(json.loads((ROOT / "model-release.json").read_text(encoding="utf-8")))
    assert env["ENGINE_BACKEND"] == "llamacpp"
    assert env["GGUF_FILENAME"].endswith(".gguf")
    assert len(env["GGUF_SHA256"]) == 64


# -- model card --------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["adapter", "gguf"])
def test_published_model_card_carries_apache_attribution(tmp_path, make_settings, kind):
    card = write_model_card(tmp_path, settings=make_settings(), version="v1", kind=kind)
    text = card.read_text(encoding="utf-8")
    assert "license: apache-2.0" in text
    assert "Apache License 2.0" in text and "modified work" in text
    notice = (tmp_path / "NOTICE").read_text(encoding="utf-8")
    assert "Qwen/Qwen2.5-Coder-1.5B-Instruct" in notice
    assert "Modifications:" in notice


@pytest.mark.parametrize("kind", ["adapter", "gguf"])
def test_published_model_card_shows_usage_comparison_and_limits(tmp_path, make_settings, kind):
    (tmp_path / "model-Q4_K_M.gguf").write_bytes(b"")
    report = {
        "meta": {"backend": "transformers"},
        "summary": {"items": 108, "score": 0.538, "code_valid": 0.8365, "code_runs": None},
    }
    base = {"summary": {"items": 108, "score": 0.3834, "code_valid": 0.4}}
    card = write_model_card(
        tmp_path,
        settings=make_settings(),
        version="v2026.11.13-abc",
        kind=kind,
        eval_report=report,
        base_report=base,
        repo_id="someone/fastapi-assistant-x",
    ).read_text(encoding="utf-8")

    # The usage example pins this release and stops at the template's role markers.
    assert '"someone/fastapi-assistant-x"' in card and 'revision="v2026.11.13-abc"' in card
    assert ("model-Q4_K_M.gguf" in card) == (kind == "gguf")
    assert ("PeftModel.from_pretrained" in card) == (kind == "adapter")
    assert SYSTEM_PROMPT in card
    assert all(marker in card for marker in STOP_SEQUENCES)
    # It allows answers as long as the service does by default, so that none is cut off early.
    limit = Settings.model_fields["model_max_new_tokens"].default
    assert ("max_tokens" if kind == "gguf" else "max_new_tokens") + f"={limit}," in card
    # Both models, scored on the same set, side by side; unmeasured metrics are left out.
    assert "| Metric | This release | Base model |" in card
    assert "| Composite score | 0.538 | 0.383 |" in card
    assert "code_runs" not in card and "Code runs" not in card
    assert "unquantized model on the training GPU" in card
    assert "Latency" not in card
    assert "often wrong" in card and "/blob/main/MODEL_CARD.md" in card


def test_published_model_card_takes_its_sizes_from_the_model(tmp_path, make_settings):
    def card(base_model: str) -> str:
        settings = make_settings(base_model_name=base_model)
        path = write_model_card(tmp_path, settings=settings, version="v1", kind="gguf")
        return path.read_text(encoding="utf-8")

    assert "RAM for the weights" not in card("someone/a-model")
    with (tmp_path / "model-Q4_K_M.gguf").open("wb") as gguf:
        gguf.truncate(100_000_000)
    assert "about 0.1 GB of RAM for the weights" in card("someone/a-model")

    assert "A model of this size is often wrong" in card("someone/a-model")
    assert "A model with 0.5B parameters is often wrong" in card("Qwen/Qwen2.5-Coder-0.5B-Instruct")


def test_published_model_card_without_reports_has_no_evaluation(tmp_path, make_settings):
    card = write_model_card(tmp_path, settings=make_settings(), version="v1", kind="gguf")
    text = card.read_text(encoding="utf-8")
    assert "## Evaluation" not in text
    assert "## Usage" in text and "<namespace>/fastapi-assistant-gguf" in text
