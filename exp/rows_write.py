"""Qwen2.5-Coder-32B-Instruct (Apache-2.0) writes questions and answers about FastAPI.

    python exp/rows_write.py OUT [--sections N] [--topics N] [--hours H]

Every word of a row comes from this model. It sees the documentation (MIT) of the FastAPI
version that the project uses, and no row of the project. Each part of the documentation, and
each topic that the model names itself, goes through the same steps: questions, answers, one
repair of an answer in which exp/rows_rules.py finds something, and the model's own judgement.
Everything is written down, also what was rejected.
"""

import argparse
import json
import os
import random
import subprocess
import time

from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

MODEL = "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ"
REVISION = "1ed0a6145da0ce550c628e8e8b678f51e695995d"
AT_ONCE = 24  # documentation parts in one round; their prompts share the documentation
PER_SECTION = 4
PER_TOPIC = 4
NO_ANSWER = "NO ANSWER"

QUESTIONS = """\
Write {n} different questions that developers would ask an expert for FastAPI{about}.

- Each question is about one concrete thing and has one or two sentences: how to do something, \
why something happens, what the difference between two things is, what an error means.
- A few sentences and one short example must be enough to answer it. Do not ask for best \
practices in general or for a complete system.
- Write them the way people ask, each in another way. Do not start two of them with the same words.
- Each question must be clear on its own. The reader sees no documentation, so do not mention \
it, and do not say "this example" or "the code above".
- Exactly one of them comes with code: 5 to 20 lines of Python with FastAPI that the developer wrote, with a \
mistake in it or with something missing that the answer is about. Put the code into "code" and \
ask about it in "question". Do not mark the mistake with a comment. For all others "code" is empty.
- If there is not enough to ask about, write fewer."""

ANSWER = """\
Question of a developer:

{question}

Answer it.

- Begin with one or two sentences that answer the question directly. Do not repeat the question.
- If code helps, give one complete example in one ```python block, at most 30 lines. It must run \
as it is: import every name it uses and define everything it needs. Leave out every route, field \
and comment that the answer does not need, and do not start a server in it.
- After the code write one or two short sentences only about something important that the code \
does not show. Do not describe the code. Often nothing is needed there.
- No headings, no lists, no greeting, at most 1200 characters with the code. The reader does not \
see the documentation, so do not mention it.
- The versions are FastAPI {version}, Pydantic 2 and Python 3.11. Declare parameters and \
dependencies with Annotated, write `str | None`, use lifespan instead of on_event, model_dump, \
ConfigDict and field_validator.
- Use only names of FastAPI that the documentation shows or that you know for certain.
- If you cannot answer the question for certain, write only: NO ANSWER"""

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

Does this answer have a mistake that would mislead the developer, for FastAPI {version}? That \
is a sentence that is not true, code that does something else than what the question asks for, \
or an answer to another question. A program has already checked that the code is valid and that \
its imports and names exist, so do not doubt these. It is no mistake if more could be said, if \
the code is written in another way than in the documentation, or if the wording could be better. \
Write the mistake into "mistake" in one sentence, or "none". Then say in "correct" whether the \
answer is right."""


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
TOPIC_FORM = asks_for(topics={"type": "array", "items": TEXT})
JUDGE_FORM = asks_for(mistake=TEXT, correct={"type": "boolean"})


class Helper:
    """exp/rows_helper.py in the environment of the project."""

    def __init__(self) -> None:
        self._process = subprocess.Popen(
            [os.environ["HELPER_PYTHON"], "exp/rows_helper.py"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
        )  # fmt: skip

    def __call__(self, task: str, data: object = None):
        self._process.stdin.write(json.dumps([task, data]) + "\n")
        self._process.stdin.flush()
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError("the helper stopped")
        return json.loads(line)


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
                answers.append(json.loads(text) if complete else None)
            except ValueError:
                answers.append(None)
        return answers


def documentation(text: str) -> str:
    return f"<documentation>\n{text}\n</documentation>\n\n" if text else ""


def with_code(item: dict) -> str:
    code = item["code"].strip("\n")
    return f"{item['question']}\n\n```python\n{code}\n```" if code else item["question"]


def topics(writer: Writer, wanted: int) -> list[dict]:
    prompt = (
        "List 50 different things that developers need help with when they build, secure, test "
        "and run web APIs with FastAPI. Name each in 3 to 12 words, and be specific. Take them "
        "from the whole range, from the first steps to large applications, and also from the "
        "libraries and tools that are used together with FastAPI."
    )
    lists = writer.ask_json([[prompt]] * 6, TOPIC_FORM, temperature=1.0, top_p=0.95, max_tokens=1500)
    names = {name.strip().lower(): name.strip() for found in lists if found for name in found["topics"]}
    print(len(names), "topics", flush=True)
    chosen = random.Random(7).sample(sorted(names), min(wanted, len(names)))
    return [{"topic": names[key], "text": "", "passages": []} for key in chosen]


def one_round(writer: Writer, helper: Helper, version: str, units: list[dict]) -> list[dict]:
    prompts = []
    for unit in units:
        topic = unit.get("topic")
        about = f' about this: "{topic}"' if topic else " and that this documentation answers"
        n = PER_TOPIC if topic else PER_SECTION
        prompts.append([documentation(unit["text"]) + QUESTIONS.format(n=n, about=about)])
    rows = []
    found = writer.ask_json(prompts, QUESTION_FORM, temperature=0.8, top_p=0.95, max_tokens=1000)
    for unit, answer in zip(units, found, strict=True):
        for item in (answer or {"questions": []})["questions"][:6]:
            if item["question"].strip():
                rows.append({**item, "url": unit.get("url"), "topic": unit.get("topic"),
                             "passages": unit["passages"], "text": unit["text"]})  # fmt: skip
    kept = helper("new", [{k: r[k] for k in ("question", "code")} for r in rows])
    repeated = kept.count(False)
    rows = [row for row, is_new in zip(rows, kept, strict=True) if is_new]
    # Nothing was given for a topic: search for every question, as the service does.
    alone = [row for row in rows if row["topic"]]
    for row, result in zip(alone, helper("search", [r["question"] for r in alone]), strict=True):
        row.update(result)

    def look(some: list[dict]) -> None:
        data = [{k: row[k] for k in ("question", "code", "answer")} for row in some]
        for row, result in zip(some, helper("check", data), strict=True):
            row.update(result)
            if not row["complete"]:
                row["wrong"].append("it is too long and was cut off")

    first = {
        id(row): documentation(row["text"]) + ANSWER.format(question=with_code(row), version=version)
        for row in rows
    }
    answers = writer.ask([[first[id(row)]] for row in rows], temperature=0.2, top_p=0.9, max_tokens=600)
    for row, (text, complete) in zip(rows, answers, strict=True):
        row.update(answer=text, complete=complete, repaired=False)
    declined = [row for row in rows if NO_ANSWER in row["answer"]]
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
        row.update(answer=text, complete=complete, repaired=True)
        look([row])
        # A repair that makes it worse is none.
        if (len(row["wrong"]), len(row["style"])) > (len(before["wrong"]), len(before["style"])):
            row.update(before)

    good = [row for row in rows if not row["wrong"]]
    judged = writer.ask_json(
        [[documentation(row["text"])
          + JUDGE.format(question=with_code(row), answer=row["answer"], version=version)]
         for row in good],
        JUDGE_FORM, temperature=0.0, max_tokens=250,
    )  # fmt: skip
    for row, verdict in zip(good, judged, strict=True):
        row["verdict"] = verdict
    fine = sum(bool(r.get("verdict") and r["verdict"]["correct"]) for r in rows)
    print(
        f"  {len(rows)} answers, {repeated} questions asked before, {len(declined)} without an "
        f"answer, {len(faulty)} repaired, {len(rows) - len(good)} still wrong, {fine} fine",
        flush=True,
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--sections", type=int, default=10_000)
    parser.add_argument("--topics", type=int, default=120)
    parser.add_argument("--hours", type=float, default=4.5)
    args = parser.parse_args()
    helper = Helper()
    version = helper("version")
    rng = random.Random(7)
    units = helper("sections")
    print("FastAPI", version, "-", len(units), "parts of the documentation", flush=True)
    rng.shuffle(units)
    writer = Writer(version)
    start = time.monotonic()
    units = units[: args.sections] + topics(writer, args.topics)
    rng.shuffle(units)  # so that a run that is stopped has a part of everything
    longest = 0.0
    with open(args.out, "w", encoding="utf-8", newline="\n") as out:
        for at in range(0, len(units), AT_ONCE):
            began = time.monotonic()
            if began - start + longest > args.hours * 3600:
                print("no time left for more", flush=True)
                break
            for row in one_round(writer, helper, version, units[at : at + AT_ONCE]):
                row.pop("text")
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            now = time.monotonic()
            longest = max(longest, now - began)
            read, wrote = writer.tokens
            print(
                f"{min(at + AT_ONCE, len(units))}/{len(units)} parts, {(now - start) / 60:.0f} min, "
                f"{read} tokens read, {wrote} written, {wrote / (now - start):.0f} a second",
                flush=True,
            )


if __name__ == "__main__":
    main()
