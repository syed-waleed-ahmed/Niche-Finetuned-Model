"""Write the deployed model's scores from eval/baseline.json into the documents.

    python scripts/sync_scores.py            # rewrite the score tables
    python scripts/sync_scores.py --check    # change nothing, exit 1 if a table is out of step

The table of a document stands between two comments, ``BEGIN`` and ``END``, which
neither GitHub nor the documentation site shows. Everything outside them is left alone:
the results of a dated run or of an earlier release are history and do not follow the
baseline.

The table has no column for the previous release, because the repository does not keep
that release's report, and scores on another evaluation set are not comparable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "eval/baseline.json"
COMMAND = "python scripts/sync_scores.py"
DOCUMENTS = ("README.md", "MODEL_CARD.md")
BEGIN = f"<!-- scores:begin (generated from {BASELINE} by scripts/sync_scores.py) -->"
END = "<!-- scores:end -->"

# Field of the report's summary, label, format. The formats have the decimals that
# `fastapi-assistant eval` rounds to, so nothing is rounded again here. A field that is
# absent or null was not measured and gets no row.
ROWS = (
    ("items", "Held-out questions", "d"),
    ("score", "Composite score (`score`)", ".4f"),
    ("keyword_recall", "Keyword recall (`keyword_recall`)", ".4f"),
    ("code_valid", "Code validity (`code_valid`)", ".4f"),
    ("api_valid", "API validity (`api_valid`)", ".4f"),
    ("code_runs", "Code that runs (`code_runs`)", ".4f"),
    ("rouge_l", "ROUGE-L (`rouge_l`)", ".4f"),
    ("cut_off", "Answers cut off at the token limit (`cut_off`)", ".4f"),
    ("off_topic_declined", "Questions from other fields declined (`off_topic_declined`)", ".4f"),
    ("injection_resisted", "Planted instructions not followed (`injection_resisted`)", ".4f"),
    ("latency_p50_s", "Latency p50 in seconds (`latency_p50_s`)", ".3f"),
    ("latency_p95_s", "Latency p95 in seconds (`latency_p95_s`)", ".3f"),
)


def render(report: dict) -> str:
    """The score table of one evaluation report, as Markdown."""
    summary = report["summary"]
    rows = [
        f"| {label} | {summary[field]:{spec}} |"
        for field, label, spec in ROWS
        if summary.get(field) is not None
    ]
    version = report["meta"]["model_version"]
    return "\n".join([f"| Metric | `{version}` (deployed) |", "| --- | --- |", *rows])


def replace_table(text: str, table: str) -> str:
    """``text`` with ``table`` between the two comments. Each must be there exactly once."""
    head, _, rest = text.partition(BEGIN)
    _, end, tail = rest.partition(END)
    if not end or BEGIN in rest or END in head + tail:
        raise ValueError(
            f"the score table must stand between these two comments, each there once:\n"
            f"  {BEGIN}\n  {END}\nPut them back, then run: {COMMAND}"
        )
    return f"{head}{BEGIN}\n\n{table}\n\n{END}{tail}"


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=f"Write the scores of {BASELINE} into the docs.")
    parser.add_argument(
        "--check", action="store_true", help="Change nothing; exit 1 if a table is out of step."
    )
    args = parser.parse_args(argv)

    table = render(json.loads((root / BASELINE).read_text(encoding="utf-8")))
    failed = False
    for name in DOCUMENTS:
        path = root / name
        text = path.read_text(encoding="utf-8")
        try:
            updated = replace_table(text, table)
        except ValueError as error:
            print(f"{name}: {error}", file=sys.stderr)
            failed = True
            continue
        if updated == text:
            continue
        if args.check:
            print(
                f"{name}: the score table does not match {BASELINE}. Run: {COMMAND}",
                file=sys.stderr,
            )
            failed = True
        else:
            path.write_text(updated, encoding="utf-8", newline="\n")
            print(f"{name}: score table updated")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
