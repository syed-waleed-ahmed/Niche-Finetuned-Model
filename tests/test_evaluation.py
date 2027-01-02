"""Evaluation metrics, harness, and release gate."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from fastapi_assistant.code_blocks import has_python_block
from fastapi_assistant.engines.base import StreamEvent
from fastapi_assistant.evaluation import (
    EvalItem,
    better_of,
    code_validity,
    compare,
    extract_code_blocks,
    gate,
    keyword_recall,
    load_eval_items,
    render_markdown,
    rouge_l,
    run_eval,
    score_answer,
)
from fastapi_assistant.retrieval import Passage
from tests.conftest import FakeEngine

REFERENCE = (
    "Raise `HTTPException`:\n\n```python\nfrom fastapi import FastAPI, HTTPException\n\n"
    "app = FastAPI()\n\n@app.get('/items/{item_id}')\ndef read(item_id: int):\n"
    "    raise HTTPException(status_code=404, detail='Not found')\n```\n"
)


def test_extract_code_blocks():
    assert len(extract_code_blocks(REFERENCE)) == 1
    assert extract_code_blocks("no code") == []
    assert extract_code_blocks("```py\nx = 1\n```\n```\ny = 2\n```") == ["x = 1\n", "y = 2\n"]


def test_extract_code_blocks_skips_other_languages():
    answer = (
        "Install the dependency:\n\n```bash\npip install python-multipart\n```\n\n"
        "Then the endpoint:\n\n```python\nx = 1\n```\n"
    )
    assert extract_code_blocks(answer) == ["x = 1\n"]


def test_extract_code_blocks_non_python_block_alone():
    assert extract_code_blocks("```toml\n[project]\nname = 'x'\n```") == []


def test_extract_code_blocks_keeps_untagged_block():
    assert extract_code_blocks("```\ny = 2\n```") == ["y = 2\n"]


def test_extract_code_blocks_ignores_fence_inside_string():
    answer = "```python\ns = '``` not a fence'\nx = 1\n```"
    assert extract_code_blocks(answer) == ["s = '``` not a fence'\nx = 1\n"]


def test_code_validity_ignores_shell_blocks():
    answer = "```bash\npip install python-multipart\n```\n\n```python\nx = 1\n```\n"
    assert code_validity(answer) == 1.0


def test_keyword_recall_is_case_insensitive():
    recall, missing = keyword_recall(
        "use httpexception with STATUS_CODE=404", ["HTTPException", "status_code=404", "Depends"]
    )
    assert recall == pytest.approx(2 / 3)
    assert missing == ["Depends"]
    assert keyword_recall("anything", []) == (None, [])


def test_code_validity():
    assert code_validity(REFERENCE) == 1.0
    assert code_validity("```python\ndef broken(:\n```") == 0.0
    assert code_validity("prose only") == 0.0


def test_rouge_l_bounds():
    assert rouge_l(REFERENCE, REFERENCE) == pytest.approx(1.0)
    assert rouge_l("completely unrelated words", REFERENCE) < 0.1
    assert rouge_l("", REFERENCE) == 0.0
    partial = rouge_l("raise HTTPException(status_code=404)", REFERENCE)
    assert 0.0 < partial < 1.0


def test_score_answer_perfect_and_poor():
    item = EvalItem(
        id="x", instruction="q", output=REFERENCE, must_include=["HTTPException", "status_code=404"]
    )
    perfect = score_answer(item, REFERENCE)
    assert perfect.score == pytest.approx(1.0)
    poor = score_answer(item, "I am not sure.")
    assert poor.score < 0.2
    assert poor.code_valid == 0.0
    assert poor.missing == ["HTTPException", "status_code=404"]


def test_load_and_run_eval(tmp_path):
    path = tmp_path / "eval.jsonl"
    rows = [
        {
            "id": "a",
            "category": "errors",
            "instruction": "q1",
            "input": "",
            "output": "echo: q1",
            "must_include": ["echo"],
        },
        {"instruction": "q2", "output": "something else", "must_include": ["missing"]},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    items = load_eval_items(path)
    assert [i.id for i in items] == ["a", "item-0001"]
    assert load_eval_items(path, limit=1)[0].id == "a"

    seen = []
    report = run_eval(FakeEngine(), items, progress=lambda i, n, r: seen.append(i))
    assert seen == [1, 2]
    assert report["summary"]["items"] == 2
    assert report["items"][0]["score"] == pytest.approx(1.0)
    assert report["by_category"]["errors"]["items"] == 1
    assert report["meta"]["backend"] == "fake"
    assert "| score |" in render_markdown(report)


def test_markdown_compares_each_category_with_the_baseline():
    report = {
        "summary": {"score": 0.6},
        "by_category": {
            "security": {"items": 2, "score": 0.5},
            "routing": {"items": 1, "score": 0.8},
        },
    }
    baseline = {
        "summary": {"score": 0.55},
        "by_category": {"security": {"items": 2, "score": 0.6}, "gone": {"items": 1, "score": 1}},
    }
    lines = render_markdown(report, baseline).splitlines()
    assert "| category | items | score | baseline | change |" in lines
    # Sorted by name; a topic that got worse shows a negative change.
    rows = [line for line in lines if line.startswith(("| routing", "| security"))]
    assert rows == ["| routing | 1 | 0.8 | - | - |", "| security | 2 | 0.5 | 0.6 | -0.100 |"]
    # Categories only in the baseline are not listed.
    assert not any(line.startswith("| gone") for line in lines)
    # Without a baseline every comparison is "-".
    assert "| security | 2 | 0.5 | - | - |" in render_markdown(report).splitlines()


def test_eval_uses_greedy_decoding(tmp_path):
    engine = FakeEngine()
    run_eval(engine, [EvalItem(id="a", instruction="q", output="r")])
    assert engine.calls[0]["params"].temperature == 0.0


def _report(score: float) -> dict:
    return {"summary": {"items": 1, "score": score}, "by_category": {}}


def _items(metric: str, *values: float | None) -> list[dict]:
    return [{"id": str(n), metric: value} for n, value in enumerate(values)]


def test_compare_pairs_the_questions():
    before = _report(0.5) | {"items": _items("score", 0.1, 0.9, 0.5, 0.4)}
    after = _report(0.5) | {"items": _items("score", 0.2, 1.0, 0.6, 0.5)}
    change = compare(after, before)["score"]
    assert change.items == 4
    # Each question is 0.1 better, although the questions themselves differ a lot.
    assert [round(v, 6) for v in (change.mean, change.low, change.high)] == [0.1, 0.1, 0.1]
    assert str(change) == "+0.100 (+0.100 to +0.100)"
    assert "| score | 0.5 | 0.5 | +0.100 (+0.100 to +0.100) |" in render_markdown(after, before)


def test_compare_leaves_out_what_one_side_did_not_measure():
    before = _report(0.5) | {"items": _items("code_runs", 1.0, None, 1.0)}
    after = _report(0.5) | {"items": _items("code_runs", 1.0, 1.0, None)}
    assert compare(after, before)["code_runs"].items == 1
    assert compare(after, _report(0.5)) == {}


@pytest.mark.parametrize("metric", ["score", "api_valid", "code_runs"])
def test_gate_refuses_what_is_worse_beyond_chance(metric):
    before = _report(0.5) | {"items": _items(metric, *[1.0] * 40)}
    worse = _report(0.5) | {"items": _items(metric, *[1.0] * 30, *[0.0] * 10)}
    result = gate(worse, before)
    assert not result.passed and result.reasons[0].startswith(f"{metric} is worse")
    # One answer in forty can be chance, and an improvement is no reason to refuse.
    assert gate(_report(0.5) | {"items": _items(metric, *[1.0] * 39, 0.0)}, before).passed
    assert gate(before, worse).passed


def test_gate_does_not_judge_the_parts_of_the_score_alone():
    before = _report(0.5) | {"items": _items("rouge_l", *[1.0] * 40)}
    after = _report(0.5) | {"items": _items("rouge_l", *[0.0] * 40)}
    assert gate(after, before).passed


def test_small_losses_cannot_add_up():
    best = {"model_version": "v1", "items": 1, "score": 0.52}
    second, third = _report(0.505), _report(0.49)
    assert gate(second, _report(0.52), best=best).passed
    assert gate(third, second).passed
    refused = gate(third, second, best=best)
    assert not refused.passed and "v1 with 0.5200" in refused.reasons[0]


def test_the_best_release_is_kept_until_a_better_one_or_other_questions():
    first = _report(0.5) | {"meta": {"model_version": "v1"}}
    record = better_of(first, None)
    assert record == {"model_version": "v1", "items": 1, "score": 0.5}
    lower = _report(0.49) | {"meta": {"model_version": "v2"}}
    assert better_of(lower, record) == record
    assert better_of(_report(0.6) | {"meta": {"model_version": "v3"}}, record)["score"] == 0.6
    other = record | {"items": 99, "score": 0.9}
    assert better_of(lower, other)["model_version"] == "v2"
    assert "update it" in gate(lower, best=other).reasons[0]


def test_the_best_release_was_scored_on_the_questions_of_the_baseline():
    """Otherwise the gate refuses every pull request, until eval/best.json is updated."""
    folder = Path(__file__).resolve().parents[1] / "eval"
    best = json.loads((folder / "best.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "baseline.json").read_text(encoding="utf-8"))["summary"]
    assert best["items"] == summary["items"]
    assert best["score"] >= summary["score"]


def test_gate():
    assert gate(_report(0.5)).passed
    assert not gate(_report(0.5), min_score=0.6).passed
    assert gate(_report(0.49), _report(0.5), max_regression=0.02).passed
    failed = gate(_report(0.40), _report(0.5), max_regression=0.02)
    assert not failed.passed and "regressed" in failed.reasons[0]


def test_eval_with_retrieval_attaches_docs_like_serving():
    class OneDoc:
        def retrieve(self, query, k):
            return [Passage("https://d/x/", "Status codes", "Use status_code=201.", 0.9)]

    engine = FakeEngine()
    item = EvalItem(id="a", instruction="q?", output="r", input="code ctx")
    report = run_eval(engine, [item], retriever=OneDoc())
    user = engine.calls[0]["messages"][-1]["content"]
    assert user == "q?\n\nContext:\ncode ctx\n\n[1] Status codes\nUse status_code=201."
    assert report["meta"]["retrieval"] is True


def test_code_in_a_list_is_read_as_markdown_shows_it():
    # The base model numbers its steps and indents their code; rendered, the block
    # starts at the margin.
    answer = (
        "1. Create the app:\n\n   ```python\n   app = FastAPI()\n   if app:\n       run()\n   ```"
    )
    assert extract_code_blocks(answer) == ["app = FastAPI()\nif app:\n    run()\n"]
    assert code_validity(answer) == 1.0


def test_only_the_indentation_of_the_fence_is_removed():
    # Pasted from the page, this block is still an IndentationError.
    assert code_validity("```python\n    x = 1\n```") == 0.0
    # A line with less indentation than its fence keeps all of its text.
    assert extract_code_blocks("   ```\n x = 1\n   y = 2\n   ```") == ["x = 1\ny = 2\n"]


def test_paired_bootstrap_can_score_the_stored_answers_again(tmp_path, capsys):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "paired_bootstrap", root / "scripts" / "paired_bootstrap.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    items = load_eval_items(root / "data" / "fastapi_qa_eval.jsonl", limit=2)
    # The scores in the file are those of the scorer that wrote it.
    paths = []
    for name, answer in (("good", None), ("bad", "no idea")):
        rows = [
            {**asdict(score_answer(item, answer or item.output)), "score": 0.5} for item in items
        ]
        paths.append(tmp_path / f"{name}.json")
        paths[-1].write_text(json.dumps({"items": rows}), encoding="utf-8")
    script.main(str(paths[0]), str(paths[1]))
    assert "score           n=2    difference +0.0000" in capsys.readouterr().out
    script.main(str(paths[0]), str(paths[1]), rescore=True)
    out = capsys.readouterr().out
    assert "better 2, worse 0" in out.split("score", 1)[1].splitlines()[0]


INVENTED = "```python\nfrom fastapi import RedirectResponse\n```"


def test_invented_apis_are_reported_and_leave_the_score_alone():
    item = EvalItem(id="a", instruction="q", output=REFERENCE, must_include=["RedirectResponse"])
    result = score_answer(item, INVENTED)
    assert result.api_valid == 0.0
    assert result.api_problems == ["fastapi.RedirectResponse does not exist"]
    assert result.score == pytest.approx((1.0 + 1.0 + result.rouge_l) / 3)
    assert score_answer(item, REFERENCE).api_valid == 1.0
    # Nothing to check: no code, or none that parses.
    assert score_answer(item, "prose only").api_valid is None
    assert score_answer(item, "```python\ndef broken(:\n```").api_valid is None


class CutOffEngine(FakeEngine):
    def stream(self, messages, params, cancel=None):
        yield StreamEvent(delta=INVENTED)
        yield StreamEvent(finish_reason="length", prompt_tokens=7, completion_tokens=256)


def test_report_names_invented_apis_and_cut_off_answers():
    report = run_eval(CutOffEngine(), [EvalItem(id="a", instruction="q", output=REFERENCE)])
    assert report["summary"]["api_valid"] == 0.0
    assert report["summary"]["cut_off"] == 1.0
    assert report["meta"]["libraries"]["fastapi"]
    markdown = render_markdown(report, {"summary": {"score": 0.5}, "by_category": {}})
    assert "| api_valid | 0.0 | - |" in markdown
    assert "| a | fastapi.RedirectResponse does not exist |" in markdown


@pytest.mark.parametrize(
    ("answer", "has_code"),
    [
        ("prose only", False),
        ("```bash\npip install fastapi\n```", False),
        ("```bash\npip install", False),
        ("```python\n```", False),
        ("```python\nx = 1\n```", True),
        ("```\nx = 1\n```", True),
        ("```python\nx = 1", True),  # cut off in its code
        ("```python", True),
        ("```bash\nls\n```\n\n```py\nx =", True),
    ],
)
def test_a_block_that_was_cut_off_is_still_a_python_block(answer, has_code):
    assert has_python_block(answer) is has_code


def test_answers_without_code_are_counted_apart_from_code_that_does_not_parse():
    item = EvalItem(id="a", instruction="q", output=REFERENCE)
    prose, broken, cut_off = (
        score_answer(item, answer)
        for answer in ("prose only", "```python\ndef broken(:\n```", "```python\nx = 1")
    )
    assert [r.code_valid for r in (prose, broken, cut_off)] == [0.0, 0.0, 0.0]
    assert [r.no_code for r in (prose, broken, cut_off)] == [1.0, 0.0, 0.0]
    # Where the reference has no code, an answer without code misses nothing.
    assert score_answer(EvalItem(id="b", instruction="q", output="Yes."), "No.").no_code is None


def test_report_names_the_answers_without_code():
    questions = [
        EvalItem(id="a", instruction="q1", output=REFERENCE),
        EvalItem(id="b", instruction="q2", output="Yes."),
    ]
    report = run_eval(FakeEngine(), questions)
    assert report["summary"]["no_code"] == 1.0
    lines = render_markdown(report).splitlines()
    assert "| no_code | 1.0 | - | - |" in lines
    assert "Answers without Python code: a" in lines


def test_the_stored_answers_of_gate_1_without_code():
    """Three of each model. The answers that end inside a code block are not among them."""
    root = Path(__file__).resolve().parents[1]
    questions = {i.id: i for i in load_eval_items(root / "data" / "fastapi_qa_eval.jsonl")}
    for name, failed in (("finetune", 15), ("base", 23)):
        path = root / "eval" / "reference" / f"gate1-{name}-qwen.json"
        rows = json.loads(path.read_text(encoding="utf-8"))["items"]
        results = [score_answer(questions[row["id"]], row["answer"]) for row in rows]
        assert sum(r.code_valid == 0.0 for r in results) == failed
        assert sum(r.no_code == 1.0 for r in results) == 3
