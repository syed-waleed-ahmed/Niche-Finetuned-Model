"""Drafting training data: the checks of a draft, and what a request asks for."""

from __future__ import annotations

import json
from types import SimpleNamespace

from fastapi_assistant.config import get_settings
from fastapi_assistant.datagen import DraftPair, check_draft, generate_dataset
from fastapi_assistant.datasets_tools import read_rows
from fastapi_assistant.docs_corpus import DocChunk


def _pair(**kw) -> DraftPair:
    base = {
        "instruction": "How do I use Depends?",
        "input": "",
        "output": "Use `Depends`:\n\n```python\nfrom fastapi import Depends\n```",
        "must_include": ["Depends"],
    }
    return DraftPair(**{**base, **kw})


def test_check_draft():
    assert check_draft(_pair()) is None
    assert "too long" in check_draft(_pair(output="Depends " * 300))
    assert "does not parse" in check_draft(_pair(output="Depends\n```python\ndef f(:\n```"))
    assert "lacks" in check_draft(_pair(must_include=["Security"]))
    assert check_draft(_pair(must_include=[])) == "no must_include identifiers"


class FakeClaude:
    """Stands in for anthropic.Anthropic; records requests, returns canned JSON."""

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        payload = self.payloads.pop(0)
        if payload == "refusal":
            return SimpleNamespace(stop_reason="refusal", content=[])
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[
                SimpleNamespace(type="thinking"),
                SimpleNamespace(type="text", text=json.dumps(payload)),
            ],
        )


def test_generate_dataset_filters_and_writes(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))  # no existing rows to dedupe against
    get_settings.cache_clear()
    good = _pair().model_dump()
    bad = _pair(must_include=["NotThere"]).model_dump()
    client = FakeClaude([{"items": [good, bad, good]}, "refusal"])
    chunks = [
        DocChunk("https://d/a/", "A", "```python\nx\n```"),
        DocChunk("https://d/b/", "B", "```python\ny\n```"),
    ]
    out = tmp_path / "drafts.jsonl"
    out.write_text('{"instruction": "from an earlier run"}', encoding="utf-8")  # no newline
    try:
        n = generate_dataset(out_path=out, n_chunks=2, per_chunk=3, client=client, chunks=chunks)
    finally:
        get_settings.cache_clear()
    assert n == 1  # one good, one failed its own keywords, one duplicate; second chunk refused
    earlier, row = read_rows(out)
    assert earlier == {"instruction": "from an earlier run"}
    assert row["source_url"].startswith("https://d/")
    req = client.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert req["fallbacks"] == "default"
