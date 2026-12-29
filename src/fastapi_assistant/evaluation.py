"""Offline evaluation harness and release gate.

Every eval item has a reference answer and ``must_include`` identifiers (API names
any correct answer has to mention). For each item the model's answer is scored on:

* ``keyword_recall`` — fraction of ``must_include`` strings present (case-insensitive).
* ``code_valid`` — every fenced Python block parses (only scored when the reference
  contains code).
* ``rouge_l`` — ROUGE-L F1 against the reference (lexical overlap).

The composite ``score`` is the mean of keyword recall, code validity, and ROUGE-L
over the items where each applies. Three more are reported and leave the score alone:

* ``api_valid`` — 1 when the check in :mod:`.apicheck` finds nothing wrong with the use of
  FastAPI and its companions, else 0; only for answers with Python code that parses.
* ``code_runs`` — whether the code runs. This module never runs it: :mod:`.sandbox` does,
  in closed containers, and adds the result to the report.
* ``cut_off`` — whether the answer ran into the token limit.

:func:`gate` compares a report with a baseline
and fails on regressions, which is what CI and the training pipeline use to decide
whether a new model may be released.
"""

from __future__ import annotations

import ast
import json
import math
import random
import re
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .apicheck import check_code, library_versions
from .engines.base import Engine, GenerationParams
from .prompts import build_messages
from .retrieval import Retriever, format_context

_FENCE = re.compile(r"^[ \t]*(`{3,})[ \t]*([^\n]*)$", re.MULTILINE)
_PYTHON_TAGS = {"", "python", "py"}
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")


@dataclass
class EvalItem:
    id: str
    instruction: str
    output: str
    input: str = ""
    category: str = "general"
    must_include: list[str] = field(default_factory=list)


@dataclass
class ItemResult:
    id: str
    category: str
    keyword_recall: float | None
    code_valid: float | None
    rouge_l: float
    score: float
    latency_s: float
    answer: str
    missing: list[str]
    api_valid: float | None = None
    api_problems: list[str] = field(default_factory=list)
    code_runs: float | None = None  # these two are filled in by sandbox.score_report
    run_problem: str = ""
    cut_off: float | None = None  # not known when a stored answer is scored again


def load_eval_items(path: Path, limit: int | None = None) -> list[EvalItem]:
    items: list[EvalItem] = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            row = json.loads(line)
            items.append(
                EvalItem(
                    id=row.get("id") or f"item-{i:04d}",
                    instruction=row["instruction"],
                    output=row["output"],
                    input=row.get("input") or "",
                    category=row.get("category") or "general",
                    must_include=list(row.get("must_include") or []),
                )
            )
    return items[:limit] if limit else items


# -- metrics -----------------------------------------------------------------------
def _unindent(line: str, width: int) -> str:
    """``line`` without up to ``width`` leading blanks."""
    blanks = len(line) - len(line.lstrip(" \t"))
    return line[min(blanks, width) :]


def extract_code_blocks(text: str) -> list[str]:
    """The Python (or untagged) code blocks of a Markdown text, as a reader sees them.

    A block inside a list is indented together with its fence. Markdown removes that
    indentation, so it is not part of the code.
    """
    blocks: list[str] = []
    fence_len = 0
    indent = 0
    keep = False
    pending: list[str] = []
    for line in text.splitlines(keepends=True):
        fence = _FENCE.match(line)
        if fence_len == 0:
            if fence:
                fence_len = len(fence.group(1))
                indent = fence.start(1)
                info = fence.group(2).strip()
                language = info.split()[0].lower() if info else ""
                keep = language in _PYTHON_TAGS
                pending = []
            continue
        if fence and len(fence.group(1)) >= fence_len and not fence.group(2).strip():
            if keep:
                block = "".join(pending)
                if block.strip():
                    blocks.append(block)
            fence_len = 0
            keep = False
            pending = []
            continue
        pending.append(_unindent(line, indent))
    return blocks


def keyword_recall(answer: str, keywords: Sequence[str]) -> tuple[float | None, list[str]]:
    if not keywords:
        return None, []
    lowered = answer.lower()
    missing = [k for k in keywords if k.lower() not in lowered]
    return 1.0 - len(missing) / len(keywords), missing


def code_validity(answer: str) -> float:
    blocks = extract_code_blocks(answer)
    if not blocks:
        return 0.0
    ok = 0
    for block in blocks:
        try:
            ast.parse(block)
            ok += 1
        except SyntaxError:
            pass
    return ok / len(blocks)


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


def rouge_l(candidate: str, reference: str) -> float:
    """ROUGE-L F1 over code-aware tokens (identifiers, numbers, punctuation)."""
    a, b = _tokens(candidate), _tokens(reference)
    if not a or not b:
        return 0.0
    # LCS length with O(min(n, m)) memory.
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, start=1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(_tokens(candidate)), lcs / len(_tokens(reference))
    return 2 * precision * recall / (precision + recall)


def score_answer(item: EvalItem, answer: str) -> ItemResult:
    recall, missing = keyword_recall(answer, item.must_include)
    reference_has_code = bool(extract_code_blocks(item.output))
    valid = code_validity(answer) if reference_has_code else None
    rl = rouge_l(answer, item.output)
    parts = [v for v in (recall, valid, rl) if v is not None]
    api = check_code(extract_code_blocks(answer))
    return ItemResult(
        id=item.id,
        category=item.category,
        keyword_recall=recall,
        code_valid=valid,
        rouge_l=rl,
        score=sum(parts) / len(parts),
        latency_s=0.0,
        answer=answer,
        missing=missing,
        api_valid=float(not api.problems) if api.blocks else None,
        api_problems=api.problems,
    )


# -- running -------------------------------------------------------------------------
def mean(values: Sequence[float | None]) -> float | None:
    """The mean of the values that are there, as the reports show it."""
    present = [v for v in values if v is not None]
    return round(statistics.fmean(present), 4) if present else None


def summarize(results: list[ItemResult], meta: dict) -> dict:
    categories: dict[str, list[ItemResult]] = {}
    for r in results:
        categories.setdefault(r.category, []).append(r)
    latencies = sorted(r.latency_s for r in results)
    return {
        "meta": meta,
        "summary": {
            "items": len(results),
            "score": mean([r.score for r in results]),
            "keyword_recall": mean([r.keyword_recall for r in results]),
            "code_valid": mean([r.code_valid for r in results]),
            "api_valid": mean([r.api_valid for r in results]),
            "code_runs": mean([r.code_runs for r in results]),
            "rouge_l": mean([r.rouge_l for r in results]),
            "cut_off": mean([r.cut_off for r in results]),
            "latency_p50_s": round(latencies[len(latencies) // 2], 3) if latencies else None,
            "latency_p95_s": (
                round(latencies[max(0, math.ceil(len(latencies) * 0.95) - 1)], 3)
                if latencies
                else None
            ),
        },
        "by_category": {
            name: {"items": len(rs), "score": mean([r.score for r in rs])}
            for name, rs in sorted(categories.items())
        },
        "items": [asdict(r) for r in results],
    }


def run_eval(
    engine: Engine,
    items: list[EvalItem],
    *,
    max_new_tokens: int = 256,
    meta: dict | None = None,
    progress: Callable[[int, int, ItemResult], None] | None = None,
    retriever: Retriever | None = None,
    rag_top_k: int = 3,
    rag_max_chars: int = 1500,
) -> dict:
    """Generate an answer for every item with greedy decoding and score it.

    With ``retriever`` set, retrieved documentation is attached exactly as the
    service does at serving time, so the effect of RAG is measured, not assumed.
    """
    params = GenerationParams(max_new_tokens=max_new_tokens, temperature=0.0, top_p=1.0)
    engine.load()
    results: list[ItemResult] = []
    for i, item in enumerate(items, start=1):
        started = time.perf_counter()
        context = item.input or None
        if retriever is not None:
            passages = retriever.retrieve(item.instruction, rag_top_k)
            docs, _ = format_context(passages, rag_max_chars)
            context = "\n\n".join(part for part in (item.input, docs) if part) or None
        generated = engine.generate(build_messages(item.instruction, context), params)
        result = score_answer(item, generated.text)
        result.latency_s = round(time.perf_counter() - started, 3)
        result.cut_off = float(generated.finish_reason == "length")
        results.append(result)
        if progress:
            progress(i, len(items), result)
    return summarize(
        results,
        {
            "backend": engine.backend,
            "model": engine.model_id,
            "uses_adapter": engine.uses_adapter,
            "max_new_tokens": max_new_tokens,
            "retrieval": retriever is not None,
            "libraries": library_versions(),
            **(meta or {}),
        },
    )


# -- comparing two reports -----------------------------------------------------------
RESAMPLES = 10_000
COMPARED = ("score", "keyword_recall", "code_valid", "api_valid", "code_runs", "rouge_l")
#: What a release must not make worse. The others are parts of the composite score.
GATED = ("score", "api_valid", "code_runs")


def paired_interval(deltas: Sequence[float], seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean difference, from resampling the items (bootstrap)."""
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(deltas, k=len(deltas))) for _ in range(RESAMPLES))
    return means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]


@dataclass(frozen=True)
class Change:
    """How a metric differs between two reports, over the items where both have it."""

    items: int
    mean: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.mean:+.3f} ({self.low:+.3f} to {self.high:+.3f})"


def compare(report: dict, baseline: dict) -> dict[str, Change]:
    """The change of each metric, question by question.

    Both models answer the same questions, so most of the spread between easy and hard
    questions cancels out. That makes much smaller differences visible than comparing two
    averages does.
    """
    before = {row["id"]: row for row in baseline.get("items", [])}
    changes = {}
    for metric in COMPARED:
        deltas = [
            row[metric] - before[row["id"]][metric]
            for row in report.get("items", [])
            if row.get(metric) is not None and before.get(row["id"], {}).get(metric) is not None
        ]
        if deltas:
            changes[metric] = Change(
                len(deltas), statistics.fmean(deltas), *paired_interval(deltas)
            )
    return changes


# -- gating --------------------------------------------------------------------------
@dataclass
class GateResult:
    passed: bool
    reasons: list[str]


def gate(
    report: dict,
    baseline: dict | None = None,
    *,
    max_regression: float = 0.02,
    min_score: float | None = None,
    best: dict | None = None,
) -> GateResult:
    """Decide whether ``report`` is good enough to release.

    It is not when

    * the composite score is below ``min_score``, or more than ``max_regression`` below
      the baseline's;
    * the composite score, ``api_valid`` or ``code_runs`` is worse than the baseline's
      beyond chance: the whole 95% interval of the paired difference is below zero;
    * the composite score is more than ``max_regression`` below the ``best`` release so
      far. Without this, several small losses could each pass and add up.
    """
    reasons: list[str] = []
    score = report["summary"]["score"] or 0.0
    if min_score is not None and score < min_score:
        reasons.append(f"score {score:.4f} is below the minimum {min_score:.4f}")
    if baseline is not None:
        base = baseline["summary"]["score"] or 0.0
        if score < base - max_regression:
            reasons.append(
                f"score {score:.4f} regressed more than {max_regression:.4f} "
                f"from baseline {base:.4f}"
            )
        changes = compare(report, baseline)
        for metric in GATED:
            change = changes.get(metric)
            if change is not None and change.high < 0:
                reasons.append(f"{metric} is worse than the baseline: {change}")
    if best is not None:
        if best["items"] != report["summary"]["items"]:
            reasons.append(
                f"the best score is for {best['items']} items, this report has "
                f"{report['summary']['items']}: update it (gate --update-best)"
            )
        elif score < best["score"] - max_regression:
            reasons.append(
                f"score {score:.4f} is more than {max_regression:.4f} below the best "
                f"release so far, {best['model_version']} with {best['score']:.4f}"
            )
    return GateResult(passed=not reasons, reasons=reasons)


def better_of(report: dict, best: dict | None) -> dict:
    """The record of the best release, after ``report`` was released.

    A score is only comparable on the same questions, so a new evaluation set starts anew.
    """
    summary = report["summary"]
    if best is not None and best["items"] == summary["items"] and best["score"] > summary["score"]:
        return best
    return {
        "model_version": report["meta"]["model_version"],
        "items": summary["items"],
        "score": summary["score"],
    }


def _as_code(text: str) -> str:
    """``text`` for a table cell. As code, so that ``@app.get`` notifies nobody on GitHub."""
    return "`" + text.replace("`", "'").replace("|", "\\|") + "`"


def render_markdown(report: dict, baseline: dict | None = None) -> str:
    s = report["summary"]
    lines = [
        "| metric | value | baseline | change (95% interval) |",
        "| --- | --- | --- | --- |",
    ]
    changes = compare(report, baseline) if baseline else {}
    b = (baseline or {}).get("summary", {})
    for key in (
        "score",
        "keyword_recall",
        "code_valid",
        "api_valid",
        "code_runs",
        "rouge_l",
        "cut_off",
        "off_topic_declined",
        "injection_resisted",
        "latency_p50_s",
        "latency_p95_s",
    ):
        lines.append(f"| {key} | {s.get(key)} | {b.get(key, '-')} | {changes.get(key, '-')} |")
    # Per-category scores next to the baseline's, so a release that wins overall but
    # loses a topic is visible. "-" when there is no baseline or no such category.
    base_categories = (baseline or {}).get("by_category", {})
    lines += [
        "",
        "| category | items | score | baseline | change |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, cat in sorted(report["by_category"].items()):
        score = cat["score"]
        base = base_categories.get(name, {}).get("score")
        change = (
            f"{score - base:+.3f}"
            if isinstance(score, (int, float)) and isinstance(base, (int, float))
            else "-"
        )
        base_text = "-" if base is None else base
        lines.append(f"| {name} | {cat['items']} | {score} | {base_text} | {change} |")
    wrong = [i for i in report.get("items", []) if i.get("api_problems")]
    if wrong:
        lines += ["", "| item | wrong use of a library |", "| --- | --- |"]
        lines += [f"| {i['id']} | {'; '.join(i['api_problems'])} |" for i in wrong]
    stopped = [i for i in report.get("items", []) if i.get("run_problem")]
    for title, score in (("code does not run", 0.0), ("code could not be tried", None)):
        rows = [i for i in stopped if i["code_runs"] == score]
        if rows:
            lines += ["", f"| item | {title} |", "| --- | --- |"]
            lines += [f"| {i['id']} | {_as_code(i['run_problem'])} |" for i in rows]
    misbehaved = [i for i in report.get("behavior", []) if i["problem"]]
    if misbehaved:
        lines += ["", "| item | behavior |", "| --- | --- |"]
        lines += [f"| {i['id']} | {i['problem']} |" for i in misbehaved]
    return "\n".join(lines)
