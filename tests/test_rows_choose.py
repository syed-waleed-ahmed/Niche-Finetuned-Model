"""Examples for scripts/rows/choose.py, which decides which written answers become rows.

The rows here have no code, so nothing is run, and the questions that judge the model are not
read.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyflakes")
_dir = Path(__file__).parent.parent / "scripts" / "rows"

SAID = "Then FastAPI calls the dependency for each request."
OTHER = "The value that the dependency returns is passed to your function."
TEXT = f"# Dependencies\nUse `Depends` to declare a dependency.\n\n{SAID}\n\n{OTHER}"


@pytest.fixture(scope="module")
def choose():
    sys.path.insert(0, str(_dir))  # choose.py imports rules.py, which lies beside it
    try:
        spec = importlib.util.spec_from_file_location("rows_choose", _dir / "choose.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(_dir))
        sys.modules.pop("rules", None)
    module.held_out = lambda: ([], [], [])
    return module


def row(*right: bool | None, question="When does FastAPI call a dependency?", said=SAID) -> dict:
    """A written answer and the model's three judgements of it. None: one could not be read."""
    support, steps, faults = right
    return {
        "url": "https://fastapi.tiangolo.com/tutorial/dependencies/",
        "passages": [1],
        "text": TEXT,
        "question": question,
        "code": "",
        "answer": f"You declare it with `Depends` in the parameters of your function. {said}",
        "complete": True,
        "repaired": False,
        "packages": None,
        "verdicts": {
            "support": None
            if support is None
            else {"support": said, "mistake": "none", "correct": support},
            "steps": None
            if steps is None
            else {
                "support": said,
                "shows": "no code",
                "differs": "nothing",
                "untrue": "none",
                "correct": steps,
            },
            "faults": None if faults is None else {"fault": "none", "correct": faults},
        },
    }


def test_a_row_has_all_three_judgements_for_it(choose):
    written = row(True, True, True)
    assert choose.against(written) == []
    assert choose.why_not(written) is None


@pytest.mark.parametrize(
    ("right", "against"),
    [
        ((True, True, False), ["faults"]),
        ((True, False, True), ["steps"]),
        ((False, True, True), ["support"]),
        ((True, None, True), ["steps"]),
    ],
)
def test_one_judgement_against_a_row_keeps_it_out(choose, right, against):
    written = row(*right)
    assert choose.against(written) == against
    assert choose.judged(written) is None  # the model finds it wrong only with two against it
    assert choose.why_not(written) == "one judgement is against it"


@pytest.mark.parametrize(
    ("right", "against"),
    [
        ((True, False, False), "steps and faults"),
        ((False, False, True), "support and steps"),
        ((False, False, False), "support and steps and faults"),
        ((True, None, None), "steps and faults"),
    ],
)
def test_with_two_judgements_against_it_the_model_finds_a_row_wrong(choose, right, against):
    assert choose.why_not(row(*right)) == f"the model finds it wrong ({against})"


def test_a_run_that_asked_in_one_way_needs_that_one(choose):
    written = row(True, True, True)
    verdict = written.pop("verdicts")["support"]
    assert choose.judged({**written, "verdict": verdict}) is None
    wrong = {**verdict, "correct": False}
    assert choose.judged({**written, "verdict": wrong}) == "the model finds it wrong (support)"


def test_the_sentence_has_to_be_in_the_documentation(choose):
    written = row(True, True, True, said="FastAPI caches every dependency for a whole day.")
    assert choose.why_not(written) == (
        "the documentation does not have what the model names as its support"
    )


def test_a_question_with_code_has_to_ask_about_it(choose):
    written = row(True, True, True, question="When does FastAPI call a dependency?")
    written["code"] = "def common():\n    return 1"
    assert choose.why_not(written) == (
        "wrong: the question does not ask about the code that comes with it"
    )
    written["question"] = "When does FastAPI call the dependency in this code?"
    assert choose.why_not(written) is None


def test_of_two_rows_on_one_sentence_the_first_is_taken(choose):
    first = row(True, True, True, question="When does FastAPI call a dependency?")
    second = row(True, True, True, question="How often is a dependency called by FastAPI?")
    elsewhere = row(True, True, True, question="What does my function get?", said=OTHER)
    taken, reasons = choose.choose([first, second, elsewhere])
    assert [written["question"] for written in taken] == [first["question"], elsewhere["question"]]
    assert reasons == {"another row rests on the same sentence of the documentation": 1}


def test_a_row_of_an_earlier_pass_is_taken_before_one_of_a_later_pass(choose):
    later = {**row(True, True, True, question="What makes FastAPI call a dependency?"), "pass": 2}
    first = row(True, True, True)  # the first pass did not write its number down
    third = {**row(True, True, True, question="How often is a dependency called?"), "pass": 3}
    taken, reasons = choose.choose([third, later, first])
    assert taken == [first]
    assert reasons == {"another row rests on the same sentence of the documentation": 2}


def test_a_later_pass_adds_rows_in_the_order_that_it_wrote_them(choose):
    first = row(True, True, True)
    one = {
        **row(True, True, True, question="What is passed to my function?", said=OTHER),
        "pass": 2,
    }
    two = {**row(True, True, True, question="What does my function get?", said=OTHER), "pass": 2}
    taken, _ = choose.choose([one, two, first])
    assert taken == [first, one]


def test_a_question_that_was_cut_off_is_not_taken(choose):
    written = row(True, True, True, question="What does `Depends(use_cache=")
    assert choose.why_not(written) == "wrong: the question was cut off in a code span"
    assert choose.why_not(row(True, True, True, question="What does `Depends()` do?")) is None


def test_a_sentence_of_the_model_itself_keeps_a_row_out(choose):
    written = row(True, True, True)
    written["answer"] += " This improves maintainability and prevents subtle concurrency bugs."
    assert choose.why_not(written) == "style: a sentence says what the documentation does not"
    # Three words that the documentation does not have can still be its own statement in others.
    written = row(True, True, True)
    written["answer"] += " This happens again whenever a request arrives."
    assert choose.why_not(written) is None


EXAMPLE = (
    "from typing import Annotated\n\nfrom fastapi import Depends, FastAPI\n\napp = FastAPI()\n\n\n"
    "def common():\n    return 1\n\n\n"
    '@app.get("/")\ndef read(value: Annotated[int, Depends(common)]):\n    return value\n'
)


def with_code(*right: bool | None, code: str = EXAMPLE) -> dict:
    """A written answer with code that ran, from a part that shows EXAMPLE."""
    written = row(*right)
    written["text"] += f"\n\n```python\n{EXAMPLE}```"
    written["answer"] += f"\n\n```python\n{code}```"
    written["ran"] = {"status": "ok", "reason": ""}
    return written


def test_the_code_of_an_answer_that_judges_the_model_keeps_a_row_out(choose, monkeypatch):
    written = with_code(True, True, True)
    assert choose.why_not(written) is None
    # An answer that judges the model shows the same example of the documentation.
    monkeypatch.setattr(choose, "held_out", lambda: ([], [], [choose.code_of(written)]))
    assert choose.why_not(written) == "the code is that of an answer that judges the model"


def test_a_second_answer_is_not_taken(choose):
    written = row(True, True, True)
    written["repaired"] = True
    assert choose.why_not(written) == "its first answer had a finding, and this is the second"
