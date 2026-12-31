"""Qwen2.5-Coder-32B-Instruct (Apache-2.0) writes questions and answers about FastAPI.

    python scripts/rows/write.py OUT [--sections N] [--hours H] [--part I/N]

Every word of a row comes from this model. It sees the documentation (MIT) of the FastAPI
version that the project uses, and no row of the project. Each part of the documentation that
shows code goes through the same steps: questions, answers, one repair of an answer in which
scripts/rows/rules.py finds something, and the model's own judgement. Every answer is written down,
also a rejected one, and with it the documentation that the model saw. A file beside OUT says
for each part how many answers it gave, or why none.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

MODEL = "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ"
REVISION = "1ed0a6145da0ce550c628e8e8b678f51e695995d"
AT_ONCE = 24  # documentation parts in one round; their prompts share the documentation
# Questions for a part, by what it shows. A part with neither is left out: the model would make
# up the code of its answers, and that code was wrong in half of them.
PER_SECTION = {"python": 4, "other": 2}
CODE_EVERY = 3  # of the parts with Python, this one in so many asks one question with code
OTHER_BLOCKS = ("```console", "```bash", "```sh", "```toml", "```dockerfile", "```jinja")
NO_ANSWER = "NO ANSWER"

QUESTIONS = """\
Write {n} different questions that developers would ask an expert for FastAPI and that this \
documentation answers.

- Each question is about another point. Do not ask the same thing twice in other words.
- Each question is about one concrete thing and has one or two sentences: how to do something, \
what happens in a certain case, what the difference between two things is, what an error means. \
Ask why something is so only where the documentation gives the reason.
- What a question takes for granted must be what the documentation says. Do not ask why FastAPI \
requires, forbids or does something unless the documentation says that it does.
- Ask what a developer needs in order to write, test or run an application. Do not ask who \
makes, sponsors or recommends something, what a thing is called, or about the history of FastAPI.
- A few sentences and one short example must be enough to answer it. Do not ask for best \
practices in general or for a complete system.
- Write them the way people ask, each in another way. Do not start two of them with the same words.
- Each question must be clear on its own. The reader sees no documentation, so do not mention \
it, and do not say "this example" or "the code above".
- {code}
- If there is not enough to ask about, write fewer."""
WITH_CODE = """\
Exactly one of them comes with code: 5 to 20 lines of valid Python with FastAPI that the \
developer wrote, with one mistake in it or with one thing missing that this documentation \
explains. Put the code into "code" and ask about it in "question". The question must fit the \
code: say what happens only if you are certain that this code does that, and do not ask why the \
code does something that it does not do. Do not mark the mistake with a comment. For all others \
"code" is empty."""
WITHOUT_CODE = 'No question comes with code: "code" is empty in all of them.'

ANSWER = """\
Question of a developer:

{question}

Answer it.

- Begin with one or two sentences that answer the question directly. Do not repeat the question.
- {code}
- No headings, no lists, no greeting, at most 1200 characters with the code. The reader does not \
see the documentation, so do not mention it.
- The versions are FastAPI {version}, Pydantic 2 and Python 3.11. Declare parameters and \
dependencies with Annotated, write `str | None`, use lifespan instead of on_event, model_dump, \
ConfigDict and field_validator.
- Use only names of FastAPI that the documentation shows or that you know for certain.
- Say only what the documentation says or what its code shows. Add no reason, no benefit and no \
advice of your own.
- If you cannot answer the question for certain, write only: NO ANSWER"""
# How an answer shows code, by what the part of the documentation shows.
SHOWS = {
    "python": """\
Then give one complete example in one ```python block, at most 30 lines. Where the \
documentation has an example for this, take it and change only what the question needs: call, \
declare and import everything the way the documentation does. The code must show the very \
thing that the question asks about. If the question asks what goes wrong or what is not \
allowed, the code shows the right way and a sentence says what goes wrong. It must run as it \
is: import every name it uses and define everything it needs. Leave out every route, field and \
comment that the answer does not need, and do not start a server in it. If the thing that was \
asked about is not Python, show it in a block of its own kind, such as ```jinja or ```toml, or \
say it in words.
- After the code, at most one or two short sentences with a fact from the documentation that \
matters when using it. Do not describe the code again, and do not say what the example leaves \
out. Often nothing is needed there.""",
    "other": """\
The documentation has no Python code for this, so write none. Answer in two to five sentences, \
and show the command or the file that the documentation shows for it in a block of its own \
kind, such as ```console, ```toml or ```dockerfile. Take it from the documentation and change \
only what the question needs.""",
}

REPAIR = """\
There is something to correct in your answer:

{problems}

Write the whole answer again without that. The same rules apply. Do not say what you changed."""

JUDGE = """\
Question of a developer:

{question}

Somebody answered:

<answer>
{answer}
</answer>

"""


def asks_for(**properties: dict) -> StructuredOutputsParams:
    return StructuredOutputsParams(
        json={
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }
    )


TEXT = {"type": "string"}
YES_NO = {"type": "boolean"}
QUESTION_FORM = asks_for(
    questions={
        "type": "array",
        "items": {
            "type": "object",
            "properties": {"question": TEXT, "code": TEXT},
            "required": ["question", "code"],
            "additionalProperties": False,
        },
    }
)
# Ways to ask the model for its judgement: what it is asked, the form of its answer, and how
# many tokens that may take. scripts/rows/choose.py decides what to make of the answers.
JUDGES = {
    "support": (
        """\
First copy into "support" the one sentence or line of code of the documentation, word for word, \
that says the main thing this answer says. If the documentation does not say it, write "none".

Then: does this answer have a mistake that would mislead the developer, for FastAPI {version}? \
That is a sentence that is not true, also if the question says the same; code that does \
something else than what the question asks for; an answer to another question; or an answer \
that goes another way although the documentation says how to do this. A program has already \
checked that the code is valid and that its imports and names exist, so do not doubt these. It \
is no mistake if more could be said, if names and details of the code differ from the \
documentation, or if the wording could be better. Write the mistake into "mistake" in one \
sentence, or "none". Then say in "correct" whether the answer is right.""",
        asks_for(support=TEXT, mistake=TEXT, correct=YES_NO),
        400,
    ),
    "steps": (
        """\
Check this answer against the documentation for FastAPI {version}, one point after the other.

"support": the one sentence or line of code of the documentation, word for word, that says the \
main thing this answer says. If the documentation does not say it: "none".
"shows": does the code of the answer show the very thing that the question asks about? "yes", \
or one sentence about what it shows instead. If the answer has no Python code: "no code".
"differs": compare how the code of the answer calls, declares and imports things with how the \
code of the documentation does the same thing. One sentence about what the answer does in \
another way: other arguments or another order of them, another decorator, function or package. \
Other names of variables, routes and values do not count. If it does nothing in another way, or \
if the documentation has no code for this: "nothing".
"untrue": the sentence of the answer or of the question that is not true according to the \
documentation, word for word. If there is none: "none".
"correct": false if one of these points speaks against the answer, otherwise true.""",
        asks_for(support=TEXT, shows=TEXT, differs=TEXT, untrue=TEXT, correct=YES_NO),
        500,
    ),
    "faults": (
        """\
Answers like this one often have one of these faults. Look for each of them, for FastAPI \
{version}:

a) the code has nothing to do with the question, or does not show the thing that was asked about;
b) the code calls, declares or imports something in an older or another way than the code of \
the documentation does;
c) a sentence says more than the documentation says, or something that it does not say;
d) the question says something about its code that is not true, and the answer goes along with it;
e) the answer explains something else than what was asked.

Other names of variables, routes and values are no fault, and neither is an answer that could \
say more. Write into "fault" the letter of the first fault that you find and one sentence about \
it, or "none". Then say in "correct" whether the answer is free of these faults.""",
        asks_for(fault=TEXT, correct=YES_NO),
        250,
    ),
}


class Helper:
    """scripts/rows/helper.py in the environment of the project."""

    def __init__(self) -> None:
        self._process = subprocess.Popen(
            [os.environ["HELPER_PYTHON"], "scripts/rows/helper.py"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
        )  # fmt: skip

    def __call__(self, task: str, data: object = None):
        self._process.stdin.write(json.dumps([task, data]) + "\n")
        self._process.stdin.flush()
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError("the helper stopped")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(f"the helper could not do {task!r}: {reply['error']}")
        return reply["result"]


class Writer:
    def __init__(self, version: str) -> None:
        self.llm = LLM(
            MODEL,
            revision=REVISION,
            tokenizer_revision=REVISION,
            dtype="float16",  # a T4 has no bfloat16
            tensor_parallel_size=2,
            max_model_len=4096,
            max_num_seqs=32,
            max_num_batched_tokens=2048,  # less memory for a step, more for the conversations
            gpu_memory_utilization=0.95,
            enforce_eager=True,
            enable_prefix_caching=True,
            seed=7,
        )
        self.system = (
            f"You are a senior Python engineer. You know the web framework FastAPI, version "
            f"{version}, and its documentation very well."
        )
        self.tokens = [0, 0]

    def ask(self, turns: list[list[str]], **sampling) -> list[tuple[str, bool]]:
        """The next message of each conversation, and whether it is complete."""
        if not turns:
            return []
        roles = ("user", "assistant")
        chats = [
            [{"role": "system", "content": self.system}]
            + [{"role": roles[i % 2], "content": text} for i, text in enumerate(turn)]
            for turn in turns
        ]
        done = self.llm.chat(chats, SamplingParams(**sampling), use_tqdm=False)
        self.tokens[0] += sum(len(d.prompt_token_ids) for d in done)
        self.tokens[1] += sum(len(d.outputs[0].token_ids) for d in done)
        return [(d.outputs[0].text.strip(), d.outputs[0].finish_reason == "stop") for d in done]

    def ask_json(self, turns: list[list[str]], form, **sampling) -> list[dict | None]:
        answers = []
        for text, complete in self.ask(turns, structured_outputs=form, **sampling):
            try:
                answer = json.loads(text) if complete else None
                json.dumps(answer, ensure_ascii=False).encode()  # half an emoji cannot be kept
            except ValueError:
                answer = None
            answers.append(answer)
        return answers


def documentation(text: str) -> str:
    return f"<documentation>\n{text}\n</documentation>\n\n"


def with_code(item: dict) -> str:
    code = item["code"].strip("\n")
    return f"{item['question']}\n\n```python\n{code}\n```" if code.strip() else item["question"]


def kind(text: str) -> str | None:
    """What a part of the documentation shows: Python code, a command or a file, or neither."""
    lower = text.lower()
    if "```python" in lower:
        return "python"
    return "other" if any(mark in lower for mark in OTHER_BLOCKS) else None


def judge(writer: Writer, version: str, rows: list[dict]) -> None:
    """The model's judgement of each answer, asked for in every way of JUDGES."""
    for name, (asked, form, tokens) in JUDGES.items():
        prompts = [
            [
                documentation(row["text"])
                + (JUDGE + asked).format(
                    question=with_code(row), answer=row["answer"], version=version
                )
            ]
            for row in rows
        ]
        verdicts = writer.ask_json(prompts, form, temperature=0.0, max_tokens=tokens)
        for row, verdict in zip(rows, verdicts, strict=True):
            row.setdefault("verdicts", {})[name] = verdict


def one_round(
    writer: Writer, helper: Helper, version: str, units: list[dict]
) -> tuple[list[dict], Counter]:
    """The answers for some parts of the documentation, and what happened on the way."""
    notes: Counter[str] = Counter()
    prompts = [
        [
            documentation(unit["text"])
            + QUESTIONS.format(
                n=unit["questions"], code=WITH_CODE if unit["asks_code"] else WITHOUT_CODE
            )
        ]
        for unit in units
    ]
    rows = []
    found = writer.ask_json(prompts, QUESTION_FORM, temperature=0.8, top_p=0.95, max_tokens=1000)
    for unit, answer in zip(units, found, strict=True):
        if answer is None:
            notes["parts whose questions could not be read"] += 1
        for item in (answer or {"questions": []})["questions"][: unit["questions"] + 1]:
            code = item["code"].strip("\n") if item["code"].strip() else ""
            if not item["question"].strip():
                notes["questions that are empty"] += 1
            elif code and not unit["asks_code"]:
                # Its question is about code that nobody should have written.
                notes["questions with code that was not asked for"] += 1
            else:
                kept = {k: unit[k] for k in ("url", "passages", "packages", "text")}
                rows.append({"question": item["question"].strip(), "code": code, **kept})
    reasons = helper("new", [{k: r[k] for k in ("question", "code")} for r in rows])
    notes.update(f"questions left out: {reason}" for reason in reasons if reason)
    rows = [row for row, reason in zip(rows, reasons, strict=True) if not reason]

    def look(some: list[dict]) -> None:
        keys = ("question", "code", "answer", "packages", "text")
        data = [{k: row[k] for k in keys} for row in some]
        for row, result in zip(some, helper("check", data), strict=True):
            row.update(result)
            if not row["complete"]:
                row["wrong"].append("it is too long and was cut off")

    first = {
        id(row): documentation(row["text"])
        + ANSWER.format(question=with_code(row), version=version, code=SHOWS[kind(row["text"])])
        for row in rows
    }
    answers = writer.ask(
        [[first[id(row)]] for row in rows], temperature=0.2, top_p=0.9, max_tokens=600
    )
    for row, (text, complete) in zip(rows, answers, strict=True):
        row.update(answer=text, complete=complete, repaired=False)
    notes["questions without an answer"] = sum(NO_ANSWER in row["answer"] for row in rows)
    rows = [row for row in rows if NO_ANSWER not in row["answer"]]
    look(rows)

    faulty = [row for row in rows if row["wrong"] or row["style"]]
    again = [
        [first[id(row)], row["answer"],
         REPAIR.format(problems="\n".join(f"- {p}" for p in row["wrong"] + row["style"]))]
        for row in faulty
    ]  # fmt: skip
    for row, (text, complete) in zip(
        faulty, writer.ask(again, temperature=0.2, top_p=0.9, max_tokens=600), strict=True
    ):
        before = {k: row[k] for k in ("answer", "complete", "wrong", "style")}
        row.update(answer=text, complete=complete)
        look([row])
        after = {k: row[k] for k in before}
        # A repair that gives up or that makes it worse is none.
        worse = NO_ANSWER in text or [len(after[k]) for k in ("wrong", "style")] > [
            len(before[k]) for k in ("wrong", "style")
        ]
        row.update(before if worse else after, repaired=not worse, other=after if worse else before)
    judge(writer, version, [row for row in rows if row["complete"]])
    notes["answers"] = len(rows)
    notes["answers with a finding at first"] = len(faulty)
    notes["answers with a finding after the repair"] = sum(
        bool(row["wrong"] or row["style"]) for row in rows
    )
    return rows, notes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--sections", type=int, default=10_000)
    parser.add_argument("--hours", type=float, default=3.0)
    parser.add_argument("--part", default="0/1", help="this run does part I of N")
    args = parser.parse_args()
    helper = Helper()
    version = helper("version")
    units = [unit for unit in helper("sections") if kind(unit["text"])]
    print("FastAPI", version, "-", len(units), "parts of the documentation show code", flush=True)
    random.Random(7).shuffle(units)  # so that a run that is stopped has a part of everything
    part, parts = map(int, args.part.split("/"))
    units = units[part::parts][: args.sections]
    with_python = [unit for unit in units if kind(unit["text"]) == "python"]
    for unit in units:
        unit["questions"] = PER_SECTION[kind(unit["text"])]
        unit["asks_code"] = any(unit is other for other in with_python[::CODE_EVERY])
    writer = Writer(version)
    start = time.monotonic()
    longest = 0.0
    rounds = [units[at : at + AT_ONCE] for at in range(0, len(units), AT_ONCE)]
    waiting = list(range(len(rounds)))
    tries: Counter[int] = Counter()
    failed = 0  # rounds one after the other
    lost: dict[int, str] = {}
    total = 0
    with (
        open(args.out, "w", encoding="utf-8", newline="\n") as out,
        open(Path(args.out).with_name("parts.jsonl"), "w", encoding="utf-8", newline="\n") as log,
    ):

        def note(number: int, **what) -> None:
            for unit in rounds[number]:
                log.write(json.dumps({"passages": unit["passages"], "url": unit["url"], **what}))
                log.write("\n")
            log.flush()

        while waiting and failed < 3:
            began = time.monotonic()
            if began - start + longest > args.hours * 3600:
                print("no time left for more", flush=True)
                break
            number = waiting.pop(0)
            tries[number] += 1
            try:
                rows, notes = one_round(writer, helper, version, rounds[number])
                lines = [json.dumps(row, ensure_ascii=False) + "\n" for row in rows]
                "".join(lines).encode()  # what cannot be written is found here, not in the file
            except Exception:
                # One round is lost, not the hours before it. It is tried once more at the end.
                # Three one after the other: something is broken.
                traceback.print_exc()
                failed += 1
                if tries[number] < 2:
                    waiting.append(number)
                else:
                    lost[number] = "its round failed twice"
                continue
            failed = 0
            out.writelines(lines)
            out.flush()
            answers = Counter(tuple(row["passages"]) for row in rows)
            for unit in rounds[number]:
                log.write(json.dumps({"passages": unit["passages"], "url": unit["url"],
                                      "answers": answers[tuple(unit["passages"])]}) + "\n")  # fmt: skip
            log.flush()
            total += len(rows)
            now = time.monotonic()
            longest = max(longest, now - began)
            read, wrote = writer.tokens
            print("  " + ", ".join(f"{count} {what}" for what, count in notes.items()), flush=True)
            print(
                f"round {number + 1} of {len(rounds)}, {(now - start) / 60:.0f} min, {total} "
                f"answers, {read} tokens read, {wrote} written, {wrote / (now - start):.0f} a second",
                flush=True,
            )
        for number in waiting:
            lost[number] = "its round failed" if tries[number] else "its round was not reached"
        for number, why in sorted(lost.items()):
            note(number, answers=None, why=why)
    print(
        f"{len(rounds) - len(lost)} of {len(rounds)} rounds are written, {total} answers.",
        *(f"{count} rounds: {why}." for why, count in Counter(lost.values()).items()),
        flush=True,
    )
    if failed == 3:
        sys.exit("three rounds failed one after the other")


if __name__ == "__main__":
    main()
