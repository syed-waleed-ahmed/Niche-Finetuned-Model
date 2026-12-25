"""The command line."""

from __future__ import annotations

import pytest

from fastapi_assistant import storage
from fastapi_assistant.__main__ import _db, build_parser


def test_cli_parser():
    parser = build_parser()
    assert parser.parse_args(["--serve"]).serve
    args = parser.parse_args(["eval", "--limit", "5", "--no-adapter", "--min-score", "0.3"])
    assert (args.command, args.limit, args.no_adapter, args.min_score) == ("eval", 5, True, 0.3)
    assert parser.parse_args(["keys", "create", "alice"]).name == "alice"
    assert (
        parser.parse_args(["export", "env", "model-release.json", "--format", "gcloud"]).format
        == "gcloud"
    )


def test_a_failed_migration_closes_the_store(monkeypatch, make_settings):
    class Store:
        closed = False

        def migrate(self):
            raise RuntimeError("relation already exists")

        def close(self):
            self.closed = True

    store = Store()
    monkeypatch.setattr(storage, "create_store", lambda settings: store)
    with pytest.raises(RuntimeError, match="already exists"):
        _db(None, make_settings())
    assert store.closed
