"""The score tables of the documents, generated from eval/baseline.json."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("sync_scores", ROOT / "scripts" / "sync_scores.py")
sync_scores = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sync_scores)

SUMMARY = {
    "items": 300,
    "score": 0.6,
    "keyword_recall": 0.7123,
    "code_valid": 0.9,
    "no_code": 0.0389,
    "api_valid": 0.8152,
    "code_runs": 0.5,
    "rouge_l": 0.4488,
    "cut_off": 0.1,
    "latency_p50_s": 5.72,
    "latency_p95_s": 8.887,
}


def report(**changes) -> dict:
    return {
        "meta": {"model_version": "v1"},
        "summary": {**SUMMARY, **changes},
        "items": [{"id": "q-1"}, {"id": "q-2"}],
    }


@pytest.fixture
def repo(tmp_path):
    """A repository whose documents have an empty score table each."""
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "baseline.json").write_text(json.dumps(report()), encoding="utf-8")
    for name in sync_scores.DOCUMENTS:
        text = f"0.1234 in 2025.\n\n{sync_scores.BEGIN}\n{sync_scores.END}\n\nAfter.\n"
        (tmp_path / name).write_text(text, encoding="utf-8")
    for folder in ("docs", sync_scores.MODELS, sync_scores.REPORTS):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / sync_scores.BENCHMARK).write_text(
        f"{sync_scores.BENCHMARK_BEGIN}\n{sync_scores.BENCHMARK_END}\n", encoding="utf-8"
    )
    return tmp_path


def add_model(repo: Path, name: str, measured: dict) -> None:
    manifest = {"model_version": name, "base_model": f"maker/{name}"}
    (repo / sync_scores.MODELS / f"{name}.json").write_text(json.dumps(manifest), encoding="utf-8")
    (repo / sync_scores.REPORTS / f"{name}.json").write_text(json.dumps(measured), encoding="utf-8")


def test_every_metric_of_the_report_is_in_the_table():
    assert sync_scores.render(report()).splitlines() == [
        "| Metric | `v1` (deployed) |",
        "| --- | --- |",
        "| Held-out questions | 300 |",
        "| Composite score (`score`) | 0.6000 |",
        "| Keyword recall (`keyword_recall`) | 0.7123 |",
        "| Code validity (`code_valid`) | 0.9000 |",
        "| Answers without Python code (`no_code`) | 0.0389 |",
        "| API validity (`api_valid`) | 0.8152 |",
        "| Code that runs (`code_runs`) | 0.5000 |",
        "| ROUGE-L (`rouge_l`) | 0.4488 |",
        "| Answers cut off at the token limit (`cut_off`) | 0.1000 |",
        "| Latency p50 in seconds (`latency_p50_s`) | 5.720 |",
        "| Latency p95 in seconds (`latency_p95_s`) | 8.887 |",
    ]


def test_a_metric_that_is_null_or_absent_gets_no_row():
    measured = report(code_runs=None)
    del measured["summary"]["api_valid"]
    table = sync_scores.render(measured)
    assert "code_runs" not in table and "api_valid" not in table and "None" not in table
    # Zero is a result, not a missing one.
    assert "(`code_runs`) | 0.0000 |" in sync_scores.render(report(code_runs=0.0))


def test_only_the_table_is_rewritten(repo, capsys):
    assert sync_scores.main([], repo) == 0
    text = (repo / "README.md").read_text(encoding="utf-8")
    table = sync_scores.render(report())
    assert text == (
        f"0.1234 in 2025.\n\n{sync_scores.BEGIN}\n\n{table}\n\n{sync_scores.END}\n\nAfter.\n"
    )
    assert "README.md: score table updated" in capsys.readouterr().out
    # The second run has nothing to do.
    assert sync_scores.main([], repo) == 0
    assert capsys.readouterr().out == ""
    assert sync_scores.main(["--check"], repo) == 0


def test_check_fails_on_drift_and_changes_nothing(repo, capsys):
    sync_scores.main([], repo)
    path = repo / "MODEL_CARD.md"
    drifted = path.read_text(encoding="utf-8").replace("0.7123", "0.7321")
    path.write_text(drifted, encoding="utf-8")
    capsys.readouterr()
    assert sync_scores.main(["--check"], repo) == 1
    message = capsys.readouterr().err
    assert message.startswith("MODEL_CARD.md: ") and "README.md" not in message
    assert "python scripts/sync_scores.py" in message
    assert path.read_text(encoding="utf-8") == drifted


@pytest.mark.parametrize("arguments", [[], ["--check"]])
@pytest.mark.parametrize(
    "markers",
    [
        "",
        sync_scores.BEGIN,
        sync_scores.END,
        f"{sync_scores.END}\n{sync_scores.BEGIN}",
        f"{sync_scores.BEGIN}\n{sync_scores.END}\n" * 2,
    ],
    ids=["none", "no end", "no begin", "wrong order", "twice"],
)
def test_a_document_without_its_markers_is_an_error(repo, capsys, markers, arguments):
    (repo / "README.md").write_text(f"Scores\n\n{markers}\n", encoding="utf-8")
    assert sync_scores.main(arguments, repo) == 1
    message = capsys.readouterr().err
    assert "README.md: " in message and sync_scores.BEGIN in message
    assert (repo / "README.md").read_text(encoding="utf-8") == f"Scores\n\n{markers}\n"


def test_the_documents_of_this_repository_show_the_baseline():
    assert sync_scores.main(["--check"]) == 0, f"run: {sync_scores.COMMAND}"
    summary = json.loads((ROOT / sync_scores.BASELINE).read_text(encoding="utf-8"))["summary"]
    labels = {label: field for field, label, _ in sync_scores.ROWS}
    for name in sync_scores.DOCUMENTS:
        text = (ROOT / name).read_text(encoding="utf-8")
        table = text.split(sync_scores.BEGIN)[1].split(sync_scores.END)[0]
        rows = [line.strip("| ").split(" | ") for line in table.strip().splitlines()[2:]]
        shown = {labels[label]: float(value) for label, value in rows}
        # Formatting must not round: each number is exactly the one in the report.
        assert shown == {field: summary[field] for field in shown}
        assert {"items", "score", "keyword_recall", "code_valid", "rouge_l"} <= shown.keys()


def test_the_benchmark_has_every_measured_model_with_most_right_names_first(repo):
    add_model(repo, "small", report(keyword_recall=0.25))
    add_model(repo, "large", report(keyword_recall=0.75))
    assert sync_scores.main([], repo) == 0
    table = (repo / sync_scores.BENCHMARK).read_text(encoding="utf-8").splitlines()[2:-2]
    assert table == [
        "| Model | Right names | Valid API use | Code runs | Code parses | ROUGE-L | Composite "
        "| Cut off |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        "| [large](https://huggingface.co/maker/large) | 0.750 | 0.815 | 0.500 | 0.900 | 0.449 "
        "| 0.600 | 0.100 |",
        "| **This project**, `v1` | 0.712 | 0.815 | 0.500 | 0.900 | 0.449 | 0.600 | 0.100 |",
        "| [small](https://huggingface.co/maker/small) | 0.250 | 0.815 | 0.500 | 0.900 | 0.449 "
        "| 0.600 | 0.100 |",
    ]
    assert sync_scores.main(["--check"], repo) == 0


def test_a_benchmark_report_on_other_questions_is_an_error(repo, capsys):
    add_model(repo, "old", {**report(), "items": [{"id": "q-1"}]})
    assert sync_scores.main([], repo) == 1
    assert "eval/benchmark/reports/old.json has other questions" in capsys.readouterr().err
