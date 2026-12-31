"""Examples for a later pass of written rows: what it is told of the earlier ones.

scripts/rows/taken.py finds the written rows that are in the training file, and
scripts/rows/render.py puts them into the kernel that writes the next pass.
"""

import importlib.util
import json
from pathlib import Path

_root = Path(__file__).parent.parent


def load(name: str):
    spec = importlib.util.spec_from_file_location(
        f"rows_{name}", _root / "scripts/rows" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


taken = load("taken")
render = load("render")

WRITTEN = [
    {"passages": [4, 5], "question": "How do I declare a header?", "code": "", "answer": "a"},
    {"passages": [4, 5], "question": "Why does this fail?", "code": "x = 1\n", "answer": "b"},
    {"passages": [9], "question": "What does a path parameter do?", "code": "", "answer": "c"},
    {"passages": [9], "question": "How do I declare a header?", "code": "", "answer": "d"},
]


def test_a_written_row_of_the_training_file_is_taken_with_its_passages():
    train = [
        {"instruction": "How do I declare a header?", "input": "", "output": "a"},
        {"instruction": "Why does this fail?", "input": "x = 1", "output": "b"},
    ]
    assert taken.taken(WRITTEN, train) == [
        {"passages": [4, 5], "question": "How do I declare a header?", "code": ""},
        {"passages": [4, 5], "question": "Why does this fail?", "code": "x = 1\n"},
    ]


def test_a_row_with_documentation_is_a_question_without_code():
    train = [
        {"instruction": "What does a path parameter do?", "input": "[1] Path\nText", "output": "c"},
        {"instruction": "What does a path parameter do?", "input": "", "output": "c"},
    ]
    assert taken.in_file(train) == {("What does a path parameter do?", "")}
    assert [row["passages"] for row in taken.taken(WRITTEN, train)] == [[9]]


def test_a_question_that_was_written_with_code_is_not_the_one_without():
    train = [{"instruction": "Why does this fail?", "input": "", "output": "b"}]
    assert taken.taken(WRITTEN, train) == []


def test_only_a_question_that_the_file_does_not_have_gets_new_rows():
    train = [
        {"instruction": "How do I declare a header?", "input": "[1] Header\nText", "output": "a"},
        {"instruction": "Why does this fail?", "input": "x = 1", "output": "b"},
    ]
    assert [row["answer"] for row in taken.new(WRITTEN, train)] == ["c"]


def test_the_kernel_reads_the_questions_as_they_were_written():
    questions = [
        {"passages": [1], "question": 'Is "\U0001f600" with a \\n kept?', "code": "x = '''1'''"},
        {"passages": [2, 3], "question": "Und `größer`?", "code": ""},
    ]
    config = {"repo": "r", "ref": "s", "command": "c --taken f", "minutes": 1, "taken": questions}
    source = render.render((_root / "kaggle/rows.py").read_text(encoding="utf-8"), config)
    scope: dict = {}
    exec(source[: source.index("TMP = ")], scope)  # the kernel up to where it starts to work
    assert scope["CONFIG"] == config
    # What the kernel says about itself in its output leaves the questions out.
    assert 'if key != "taken"' in source
    json.dumps(scope["CONFIG"]["taken"], ensure_ascii=False).encode()


def test_a_kernel_without_earlier_passes_has_no_questions():
    config = {"repo": "r", "ref": "s", "command": "c", "minutes": 1}
    source = render.render((_root / "kaggle/rows.py").read_text(encoding="utf-8"), config)
    scope: dict = {}
    exec(source[: source.index("TMP = ")], scope)
    assert scope["CONFIG"] == {**config, "taken": []}
