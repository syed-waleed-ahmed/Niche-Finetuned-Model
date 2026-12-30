"""The model's judgement alone, on answers that are written: python exp/rows_judge.py IN OUT

To choose between the ways of asking for it in exp/rows_write.py. IN has rows with their
question, code and answer and with the documentation that they were written from. OUT has the
name of each row and what the model said about it in each way.
"""

import json
import sys

from rows_write import JUDGES, Helper, Writer, judge


def main() -> None:
    source, target = sys.argv[1:]
    rows = [json.loads(line) for line in open(source, encoding="utf-8")]
    version = Helper()("version")
    writer = Writer(version)
    judge(writer, version, rows)
    with open(target, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(
            json.dumps({"row": row["row"], "verdicts": row["verdicts"]}, ensure_ascii=False) + "\n"
            for row in rows
        )
    read, wrote = writer.tokens
    print(
        len(rows), "answers judged in", len(JUDGES), "ways:", read, "tokens read,", wrote, "written"
    )
    for name in JUDGES:
        verdicts = [row["verdicts"][name] for row in rows]
        print(
            f"  {name}: {sum(bool(v and v['correct']) for v in verdicts)} right, "
            f"{sum(bool(v and not v['correct']) for v in verdicts)} not, "
            f"{verdicts.count(None)} without a verdict"
        )


# vLLM starts its workers as new processes that import this file again.
if __name__ == "__main__":
    main()
